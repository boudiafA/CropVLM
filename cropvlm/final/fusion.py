"""Label-free component interventions on the frozen HOS procedure.

Source removal precedes grouping. No-SAM never reads refined boxes/quality.
All prediction selection uses the same stable top300 / class-agnostic NMS.
"""
import copy
import numpy as np
from scipy.special import softmax, expit
from . import semantics


def source():
    return semantics


VARIANTS = ('full', 'rcnn_only', 'dino_only', 'no_sam', 'no_fusion', 'no_region_semantics',
            'legacy_crop')
FEATURE_NAMES = [
    'rcnn_vlm_score', 'dino_score', 'native_score', 'rcnn_label_support', 'dino_label_support',
    'native_label_support', 'mask_quality', 'region_margin', 'region_std', 'region_top1',
    'region_available'
]


def array(x):
    return x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)


def intervene(stage, variant):
    assert variant in VARIANTS
    n = int(stage['rcnn_count'])
    total = len(stage['boxes'])
    ids = np.arange(n) if variant == 'rcnn_only' else np.arange(
        n, total) if variant == 'dino_only' else np.arange(total)
    local = {k: array(stage[k])[ids].copy() for k in ('boxes', 'labels', 'semantic')}
    if variant == 'no_sam':
        local['refined_boxes'] = local['boxes'].copy()
        # Constant geometry-only ordering; this quality is not used by the head.
        local['quality'] = np.ones(len(ids), np.float32)
    else:
        local.update({k: array(stage[k])[ids].copy() for k in ('refined_boxes', 'quality')})
    local['rcnn_count'] = 0 if variant == 'dino_only' else n
    for k in ('rcnn_native_classes', 'rcnn_native_scores'):
        local[k] = array(stage[k])[:local['rcnn_count']].copy()
    return local


def table(stage, arrays, variant, vocabulary, size):
    local = intervene(stage, variant)
    n = int(local['rcnn_count'])
    if not len(local['boxes']):
        return source().core().feature_table(local, arrays['legacy_cosines'][:n],
                                             np.empty(n, dtype=np.int64), size, [],
                                             np.empty(0, np.float32))
    return source().build_table(local, arrays['legacy_cosines'][:n], arrays['rcnn_labels'][:n],
                                arrays['rcnn_scores'][:n], vocabulary, size)


def semantic_features(t, cosine, available):
    cosine = np.asarray(cosine, np.float64)
    winners = cosine.argmax(1)
    largest = cosine[np.arange(len(cosine)), winners]
    second = np.partition(cosine, -2, axis=1)[:, -2]
    other = np.broadcast_to(largest[:, None], cosine.shape).copy()
    other[np.arange(len(cosine)), winners] = second
    groups, labels = t['groups'].astype(np.int64), t['labels'].astype(np.int64)
    active = available[groups]
    x = np.zeros((len(groups), 4), np.float32)
    x[active, 0] = (cosine - other)[groups[active], labels[active]]
    x[active, 2] = (winners[groups[active]] == labels[active])
    x[active, 3] = 1
    return x


def features(t, cosine, available, variant):
    core = source().core()
    cols = [core.FEATURES.index(n) for n in core.SCORE_FEATURES]
    x = np.column_stack((t['X'][:, cols], semantic_features(t, cosine, available)))
    # Disabled inputs are completely removed from scoring, not set to a value
    # which can retain a learned missingness/standardization effect.
    keep = np.arange(11)
    if variant == 'no_sam': keep = keep[keep != 6]
    if variant == 'no_region_semantics': keep = np.arange(7)
    return x, keep


def fixed_scores(t, cosine, available, variant, head):
    if variant == 'no_fusion':
        probability = softmax(100 * np.asarray(cosine, np.float64), axis=1)
        g, l = t['groups'].astype(int), t['labels'].astype(int)
        # One semantic score where available; otherwise one maximum source
        # score. No SAM multiplication, logistic fusion or score averaging.
        support = t['X'][:, [6, 7, 8]].max(1) if len(g) else np.array([])
        return np.where(available[g], probability[g, l], support)
    x, keep = features(t, cosine, available, variant)
    if len(keep) == 11:
        # Preserve the reference C-order matmul path bit for bit. Fancy column
        # indexing changes strides and can alter the last floating-point bit.
        return expit(((x - head['mean']) / head['scale']) @ np.asarray(head['coef']) +
                     head['intercept'])
    return expit(((x[:, keep] - np.asarray(head['mean'])[keep]) /
                  np.asarray(head['scale'])[keep]) @ np.asarray(head['coef'])[keep] +
                 head['intercept'])


def export(t, scores, classes):
    ids = source().core().select(t, scores)
    return [
        f'{classes[int(t["labels"][i])]} {scores[i]:.17g} ' + ' '.join(f'{v:.2f}'
                                                                       for v in t['boxes'][i])
        for i in ids
    ]


def cfm_table(stage, values, vocabulary):
    n = int(stage['rcnn_count'])
    labels = array(stage['labels']).copy()
    scores = array(stage['semantic']).astype(np.float32).copy()
    native = array(stage['rcnn_native_classes'])
    known = np.flatnonzero(native != 80)
    unknown = np.flatnonzero(native == 80)
    assert np.array_equal(values['unknown_rows'], unknown)
    labels[unknown] = values['labels']
    scores[unknown] = values['scores']
    mapping = np.array([vocabulary.index(c) for c in source().COCO80])
    labels[known] = mapping[native[known]]
    scores[known] = array(stage['rcnn_native_scores'])[known]
    kind = np.full(len(scores), 2, int)
    kind[:n] = 1
    kind[known] = 0
    x = np.zeros((len(scores), 7), np.float32)
    x[np.arange(len(x)), kind] = scores
    x[np.arange(len(x)), kind + 3] = 1
    x[:, 6] = array(stage['quality']).clip(0, 1)
    t = dict(X=x,
             labels=labels,
             boxes=array(stage['refined_boxes']).astype(np.float32),
             groups=np.arange(len(x)),
             source_scores=scores,
             quality=array(stage['quality']).copy())
    return t


def cfm_scores(t):

    def norm(x):
        x = np.asarray(x, np.float64)
        return (x - x.min()) / (x.max() -
                                x.min()) if len(x) and x.max() > x.min() else np.zeros_like(x)

    return norm(t['source_scores']) * norm(t['quality'])


def target_only(t):
    ids = np.flatnonzero(t['labels'] < 23)
    return {k: v[ids] for k, v in t.items()}, ids
