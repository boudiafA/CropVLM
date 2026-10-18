"""Instance arbitration using frozen, cached proposals and global crop evidence.

This module consumes no ground truth. All grouping and feature rules are fixed.
"""
import numpy as np
from scipy.special import softmax, expit

PARAMETERS = dict(group_iou=.7,
                  final_nms_iou=.5,
                  max_before_nms=300,
                  semantic_temperature=100.,
                  extra_semantic_classes=3,
                  calibration_l2=.001,
                  calibration_maxiter=400,
                  seed=20260916,
                  bootstrap_replicates=1000)

FEATURES = [
    'common_cosine', 'cosine_gap', 'common_probability', 'common_margin', 'common_entropy',
    'common_available', 'rcnn_vlm_score', 'dino_score', 'native_score', 'rcnn_label_support',
    'dino_label_support', 'native_label_support', 'mask_quality', 'raw_refined_iou',
    'relative_area', 'log_aspect', 'cross_stream_iou', 'has_rcnn', 'has_dino'
]
SCORE_FEATURES = [
    'rcnn_vlm_score', 'dino_score', 'native_score', 'rcnn_label_support', 'dino_label_support',
    'native_label_support', 'mask_quality'
]
LOCATION_FEATURES = [
    'mask_quality', 'raw_refined_iou', 'relative_area', 'log_aspect', 'cross_stream_iou',
    'has_rcnn', 'has_dino'
]
NO_DINO_FEATURES = [
    k for k in FEATURES
    if k not in ('dino_score', 'dino_label_support', 'cross_stream_iou', 'has_dino')
]
SEMANTIC_FEATURES = [
    k for k in FEATURES
    if k not in ('mask_quality', 'raw_refined_iou', 'relative_area', 'log_aspect')
]
METHODS = [
    'group_legacy_score', 'group_semantic_only', 'group_fixed_fusion', 'calibrated_scores',
    'calibrated_full', 'calibrated_no_dino_scores', 'factorized_full'
]
PRIMARY = 'factorized_full'


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    intersection = np.maximum(
        0,
        np.minimum(a[:, None, 2:], b[None, :, 2:]) -
        np.maximum(a[:, None, :2], b[None, :, :2])).prod(-1)
    aa = np.maximum(0, a[:, 2:] - a[:, :2]).prod(-1)
    bb = np.maximum(0, b[:, 2:] - b[:, :2]).prod(-1)
    return intersection / np.maximum(aa[:, None] + bb[None, :] - intersection, 1e-12)


def groups_for(boxes, quality, threshold=.7):
    """Exact-box dedup then greedy complete-link groups; no transitive chaining.

    Highest class-agnostic mask quality seeds a group. Geometric ties are lexical.
    Repeated box/class rows cannot increase a group's support or change its seed.
    """
    boxes, quality = np.asarray(boxes, float), np.asarray(quality, float)
    valid = np.flatnonzero(
        np.isfinite(boxes).all(1) & np.isfinite(quality) & (boxes[:, 2:] > boxes[:, :2]).all(1))
    if not len(valid):
        return []
    unique, inverse = np.unique(boxes[valid], axis=0, return_inverse=True)
    members = [valid[inverse == j] for j in range(len(unique))]
    q = np.asarray([quality[m].max() for m in members])
    order = np.argsort(-q, kind='stable')
    overlaps = iou_matrix(unique, unique)
    available = np.ones(len(unique), bool)
    groups = []
    for seed in order:
        if not available[seed]:
            continue
        chosen = [int(seed)]
        for other in order[available[order] & (overlaps[seed, order] >= threshold)]:
            if other != seed and np.all(overlaps[other, chosen] >= threshold):
                chosen.append(int(other))
        available[chosen] = False
        group = np.concatenate([members[j] for j in chosen])
        representative = members[seed][np.argmax(quality[members[seed]])]
        groups.append((group, int(representative)))
    return groups


def feature_table(stage, similarities, native_labels, image_size, groups, legacy_scores):
    """One shared R-CNN crop readout per group, applied to all label hypotheses.

    DINO-only groups use source evidence, marked common_available=0. No new
    embeddings, category names, ground truth or candidate-count votes are used.
    """
    boxes = np.asarray(stage['refined_boxes'], float)
    raw = np.asarray(stage['boxes'], float)
    quality = np.asarray(stage['quality'], float).clip(0, 1)
    labels, scores = stage['labels'], stage['semantic']
    n, classes = int(stage['rcnn_count']), similarities.shape[1]
    X, labels_out, group_out, boxes_out, legacy, common_rows = [], [], [], [], [], []
    group_sizes, representatives, crop_representatives = [], [], []
    for gid, (members, rep) in enumerate(groups):
        rcnn, dino = members[members < n], members[members >= n]
        common = -1
        if len(rcnn):
            # Closest original crop geometry first; no class/confidence-dependent choice.
            fit = iou_matrix(raw[rcnn], boxes[[rep]])[:, 0]
            order = np.lexsort((rcnn, -quality[rcnn], -fit))
            common = int(rcnn[order[0]])
            cosine = similarities[common].astype(float)
            probability = softmax(PARAMETERS['semantic_temperature'] * cosine)
            top = np.argsort(-probability, kind='stable')
            margin = probability[top[0]] - probability[top[1]]
            entropy = -(probability *
                        np.log(np.maximum(probability, 1e-12))).sum() / np.log(classes)
        else:
            cosine, probability = np.zeros(classes), np.zeros(classes)
            top, margin, entropy = np.array([], int), 0., 0.
        candidates = set(int(c) for c in labels[members] if 0 <= c < classes)
        candidates.update(int(c) for c in native_labels[rcnn] if 0 <= c < classes)
        candidates.update(top[:PARAMETERS['extra_semantic_classes']].tolist())
        q = quality[rep]
        cross = float(iou_matrix(boxes[rcnn], boxes[dino]).max()) if len(rcnn) and len(dino) else 0.
        w, h = boxes[rep, 2:] - boxes[rep, :2]
        geometry = [
            q,
            float(iou_matrix(raw[[rep]], boxes[[rep]])[0, 0]),
            float(w * h / (image_size[0] * image_size[1])),
            float(np.log(w / h)), cross,
            float(len(rcnn) > 0),
            float(len(dino) > 0)
        ]
        for c in sorted(candidates):
            rm, dm = rcnn[labels[rcnn] == c], dino[labels[dino] == c]
            nm = rcnn[native_labels[rcnn] == c]
            rs = float(scores[rm].max()) if len(rm) else 0.
            ds = float(scores[dm].max()) if len(dm) else 0.
            ns = float(stage['rcnn_native_scores'][nm].max()) if len(nm) else 0.
            X.append([
                cosine[c], cosine[c] - cosine.max(), probability[c], margin, entropy,
                float(common >= 0), rs, ds, ns,
                float(len(rm) > 0),
                float(len(dm) > 0),
                float(len(nm) > 0)
            ] + geometry)
            labels_out.append(c)
            group_out.append(gid)
            boxes_out.append(boxes[rep])
            support = members[labels[members] == c]
            legacy.append(float(legacy_scores[support].max()) if len(support) else 0.)
            common_rows.append(common)
        group_sizes.append(len(members))
        representatives.append(rep)
        crop_representatives.append(common)
    return dict(X=np.asarray(X, np.float32).reshape(-1, len(FEATURES)),
                labels=np.asarray(labels_out, np.int16),
                groups=np.asarray(group_out, np.int32),
                boxes=np.asarray(boxes_out, np.float32).reshape(-1, 4),
                legacy=np.asarray(legacy, np.float32),
                common_rows=np.asarray(common_rows, np.int32),
                group_sizes=np.asarray(group_sizes, np.int32),
                representatives=np.asarray(representatives, np.int32),
                crop_representatives=np.asarray(crop_representatives, np.int32))


def scores_for(table, method, models=None):
    x = table['X']
    if method == 'group_legacy_score':
        return table['legacy']
    p, available, q = x[:, 2], x[:, 5], x[:, 12]
    support = x[:, [6, 7, 8]].max(1)
    semantic = np.where(available > 0, p, support)
    if method == 'group_semantic_only':
        return q * semantic
    if method == 'group_fixed_fusion':
        return q * np.sqrt(np.maximum(0, semantic * (.5 + .5 * support)))
    if method == 'factorized_full':
        return predict(x, models['location']) * predict(x, models['semantic'])
    return predict(x, models[method])


def predict(x, model):
    ids = [FEATURES.index(n) for n in model['features']]
    return expit(((x[:, ids] - np.asarray(model['mean'])) /
                  np.asarray(model['scale'])) @ np.asarray(model['coef']) + model['intercept'])


def select(table, scores):
    """One class per group, then ordinary class-agnostic NMS across groups."""
    scores = np.asarray(scores, float)
    if not len(scores):
        return np.array([], int)
    assert np.isfinite(scores).all()
    chosen = []
    for gid in np.unique(table['groups']):
        ids = np.flatnonzero(table['groups'] == gid)
        chosen.append(int(ids[np.argmax(scores[ids])]))
    chosen = np.asarray(chosen)
    order = chosen[np.argsort(-scores[chosen], kind='stable')[:PARAMETERS['max_before_nms']]]
    kept = []
    while len(order):
        winner, rest = order[0], order[1:]
        kept.append(int(winner))
        ious = iou_matrix(table['boxes'][[winner]], table['boxes'][rest])[0]
        order = rest[ious <= PARAMETERS['final_nms_iou']]
    return np.asarray(kept, int)


def export(table, scores, classes, digits=2):
    selected = select(table, scores)
    return [
        f'{classes[table["labels"][i]]} {scores[i]:.{digits}f} ' +
        ' '.join(f'{v:.2f}' for v in table['boxes'][i]) for i in selected
    ]
