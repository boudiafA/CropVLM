"""Final grouped HOS semantic extraction, without experiment-directory dependencies."""
import numpy as np
import hashlib
from . import grouping, cropping

COCO80 = ('person,bicycle,car,motorcycle,airplane,bus,train,truck,boat,traffic_light,'
          'fire_hydrant,stop_sign,parking_meter,bench,bird,cat,dog,horse,sheep,cow,'
          'elephant,bear,zebra,giraffe,backpack,umbrella,handbag,tie,suitcase,frisbee,'
          'skis,snowboard,sports_ball,kite,baseball_bat,baseball_glove,skateboard,'
          'surfboard,tennis_racket,bottle,wine_glass,cup,fork,knife,spoon,bowl,'
          'banana,apple,sandwich,orange,broccoli,carrot,hot_dog,pizza,donut,cake,'
          'chair,couch,potted_plant,bed,dining_table,toilet,tv,laptop,mouse,remote,'
          'keyboard,cell_phone,microwave,oven,toaster,sink,refrigerator,book,clock,'
          'vase,scissors,teddy_bear,hair_drier,toothbrush').split(',')


def core():
    return grouping


def native_full(stage, vocabulary):
    n = int(stage['rcnn_count'])
    native = np.asarray(stage['rcnn_native_classes'], dtype=np.int64)
    assert native.shape == (n, ) and ((native >= 0) & (native <= 80)).all()
    mapping = np.asarray([vocabulary.index(name) for name in COCO80], np.int64)
    result = np.full(n, -1, np.int64)
    known = native != 80
    result[known] = mapping[native[known]]
    return result


def build_table(stage, legacy_cosines, labels, scores, vocabulary, size):
    """Rebuild the unchanged inference table with fresh encoder-dependent values."""
    from sklearn.preprocessing import MinMaxScaler
    local = {k: v.detach().cpu().numpy() if hasattr(v, 'detach') else v for k, v in stage.items()}
    n = int(stage['rcnn_count'])
    assert legacy_cosines.shape == (n, 23)
    assert np.asarray(labels).shape == np.asarray(scores).shape == (n, )
    local['labels'] = np.asarray(local['labels']).copy()
    local['semantic'] = np.asarray(local['semantic']).copy()
    local['labels'][:n] = labels
    local['semantic'][:n] = scores
    groups = core().groups_for(local['refined_boxes'], local['quality'],
                               core().PARAMETERS['group_iou'])

    def norm(values):
        return MinMaxScaler().fit_transform(np.asarray(values).reshape(-1, 1)).ravel().astype(
            np.float32)

    table = core().feature_table(local, legacy_cosines, native_full(stage, vocabulary), size,
                                 groups,
                                 norm(local['semantic']) * norm(local['quality']))
    assert np.isfinite(table['X']).all()
    return table


def validate_arrays(arrays, n, groups):
    expected = {
        'legacy_cosines': ((n, 23), np.float32),
        'rcnn_scores': ((n, ), np.float32),
        'rcnn_labels': ((n, ), np.int64),
        'padded_cosines': ((groups, 23), np.float32),
        'common_rows': ((groups, ), np.int64),
        'representatives': ((groups, ), np.int64),
        'available': ((groups, ), np.bool_)
    }
    for key, (shape, dtype) in expected.items():
        assert arrays[key].shape == shape and arrays[key].dtype == dtype, (key, arrays[key].shape,
                                                                           arrays[key].dtype)
        assert np.isfinite(arrays[key]).all(), key
    assert ((arrays['rcnn_labels'] >= 0) & (arrays['rcnn_labels'] < 23)).all()
    assert ((arrays['rcnn_scores'] >= 0) & (arrays['rcnn_scores'] <= 1)).all()
    assert np.array_equal(arrays['available'], arrays['common_rows'] >= 0)
    assert ((arrays['common_rows'] >= -1) & (arrays['common_rows'] < n)).all()
    assert np.count_nonzero(arrays['padded_cosines'][~arrays['available']]) == 0


def extract(row, geometry, original_info, stage, model, half_text, full_text, preprocess, payload,
            vocabulary):
    import torch
    import torch.nn.functional as F
    from PIL import Image
    crop = cropping
    n = int(stage['rcnn_count'])
    rectangles = np.asarray(geometry['unique_rects'],
                            np.int64)[np.asarray(geometry['inverse'], np.int64)]
    assert rectangles.shape == (n, 4) and n == geometry['rcnn_count']
    with Image.open(geometry['prepared_image']) as image:
        assert image.mode == 'RGB'
        prepared = image.copy()
    with Image.open(original_info['original_png']) as image:
        assert image.mode == 'RGB'
        original = image.copy()
    pixel = hashlib.sha256(f'RGB:{original.width}:{original.height}:'.encode())
    pixel.update(original.tobytes())
    assert pixel.hexdigest() == row['pixel_sha256']
    assert original.size == (row['width'], row['height'])
    cosines = np.zeros((n, 23), np.float32)
    labels = np.zeros(n, np.int64)
    scores = np.zeros(n, np.float32)
    with torch.inference_mode():
        for first in range(0, n, payload['batch_size']):
            rects = rectangles[first:first + payload['batch_size']]
            tensors = []
            for rect in rects:
                bounds = crop._prepared_bounds(rect, prepared.size)
                tensors.append(preprocess(prepared.crop(bounds)))
            batch = torch.stack(tensors).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                raw = model.encode_image(batch)
                half = F.normalize(raw, dim=-1)
                probability = (100. * half @ half_text.T).softmax(dim=-1)
                values, choices = probability.topk(1)
                full = F.normalize(raw.float(), dim=-1)
            stop = first + len(rects)
            cosines[first:stop] = (full @ full_text.T).cpu().numpy()
            scores[first:stop] = values[:, 0].float().cpu().numpy()
            labels[first:stop] = choices[:, 0].cpu().numpy()
        table = build_table(stage, cosines, labels, scores, vocabulary, original.size)
        common = table['crop_representatives'].astype(np.int64)
        representatives = table['representatives'].astype(np.int64)
        available = common >= 0
        padded = np.zeros((len(common), 23), np.float32)
        eligible = np.flatnonzero(available)
        for first in range(0, len(eligible), payload['batch_size']):
            ids = eligible[first:first + payload['batch_size']]
            tensors = []
            for group in ids:
                bounds = crop.bounds_for_box(
                    np.asarray(stage['refined_boxes'][representatives[group]]), original.size)
                tensors.append(preprocess(crop.square_pad(original.crop(bounds))))
            batch = torch.stack(tensors).cuda()
            with torch.autocast('cuda', dtype=torch.float16):
                full = F.normalize(model.encode_image(batch).float(), dim=-1)
            padded[ids] = (full @ full_text.T).cpu().numpy()
    arrays = dict(legacy_cosines=cosines,
                  rcnn_labels=labels,
                  rcnn_scores=scores,
                  padded_cosines=padded,
                  common_rows=common,
                  representatives=representatives,
                  available=available)
    validate_arrays(arrays, n, len(common))
    return arrays
