"""Portable HOS scoring and VOC/COCO evaluation. Cached replay requires no GPU."""
import argparse
from pathlib import Path
import numpy as np
from .runtime import REPO, read, save, sha
from . import fusion, semantics
from cropvlm.detection.evaluation import read_records, evaluate_records


def load_stage(path):
    import torch
    return torch.load(path, map_location='cpu', weights_only=True)


def score(stage, arrays, dataset, size):
    classes = read(REPO / 'configs/final/detection_classes.json')
    vocabulary = classes + [c for c in semantics.COCO80 if c not in classes]
    table = fusion.table(stage, arrays, 'full', vocabulary, size)
    np.testing.assert_array_equal(table['representatives'], arrays['representatives'])
    np.testing.assert_array_equal(table['crop_representatives'], arrays['common_rows'])
    head = read(REPO / f'configs/final/heads/dataset{dataset}.json')['model']
    scores = fusion.fixed_scores(table, arrays['padded_cosines'], arrays['available'], 'full', head)
    return fusion.export(table, scores, classes)


def parse_predictions(outputs):
    return {
        key: [
            dict(image_id=key,
                 **{'class': parts[0]},
                 score=float(parts[1]),
                 bbox=list(map(float, parts[2:]))) for parts in map(str.split, lines)
        ]
        for key, lines in outputs.items()
    }


def metrics(gt, outputs):
    from .metrics import coco_metrics
    if set(gt) != set(outputs):
        raise ValueError('Image IDs differ between predictions and ground truth')
    dt = parse_predictions(outputs)
    coco = coco_metrics(gt, dt)
    coco.pop('evaluator_output', None)
    voc = []
    for threshold in (.5, .75):
        value = evaluate_records(gt, dt, threshold)
        value.pop('curves', None)
        voc.append(value)
    return dict(images=len(gt), coco=coco, voc=voc)


def summarize_datasets(results):
    seen = set(read(REPO / 'configs/final/training.json')['classes'])
    grouped = {}
    for key, result in results.items():
        pc = result['coco']['per_class_AP']
        groups = {
            label: [
                v for name, v in pc.items()
                if (name in seen if label == 'seen' else name not in seen and name != 'unknown')
            ]
            for label in ('seen', 'unseen')
        }
        grouped[key] = dict(AP=result['coco']['AP'],
                            **{
                                label: float(np.mean(values)) if values else None
                                for label, values in groups.items()
                            })

    def mean(keys, field):
        values = [grouped[k][field] for k in keys if grouped[k][field] is not None]
        return float(np.mean(values)) if values else None

    return dict(
        datasets=grouped,
        dataset_mean={field: mean(list(grouped), field)
                      for field in ('AP', 'seen', 'unseen')},
        D1_D4_mean={
            field: mean([k for k in grouped if int(k) <= 4], field)
            for field in ('AP', 'seen', 'unseen')
        })


def replay(assets, datasets, output):
    manifest = read(assets / 'manifest.json')
    all_results = {}
    for dataset in datasets:
        rows = [r for r in manifest['images'] if r['dataset'] == dataset]
        outputs = {}
        if not rows: raise ValueError('No recorded images for requested dataset')
        for row in rows:
            for k in ('stage', 'features'):
                if sha(assets / row[k]) != row[k + '_sha256']:
                    raise ValueError('Changed asset: ' + row[k])
            with np.load(assets / row['features'], allow_pickle=False) as f:
                arrays = {
                    k: f[k]
                    for k in ('legacy_cosines', 'rcnn_labels', 'rcnn_scores', 'padded_cosines',
                              'common_rows', 'representatives', 'available')
                }
            outputs[row['image_id']] = score(load_stage(assets / row['stage']), arrays, dataset,
                                             (row['width'], row['height']))
        save(output / f'dataset{dataset}/predictions.json', outputs)
        gt = read_records(REPO / f'reproducibility/detection/ground_truth/dataset{dataset}')
        result = metrics(gt, outputs)
        all_results[str(dataset)] = result
        save(output / f'dataset{dataset}/results.json', result)
        print('D' + str(dataset), result['coco'], result['voc'])
    save(output / 'results.json', all_results)
    save(output / 'summary.json', summarize_datasets(all_results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    r = sub.add_parser('replay')
    r.add_argument('--assets', type=Path, required=True)
    r.add_argument('--datasets', type=int, nargs='+', default=[1, 2, 3, 4, 5])
    r.add_argument('--output', type=Path, required=True)
    e = sub.add_parser('evaluate')
    e.add_argument('--predictions', type=Path, required=True)
    e.add_argument('--dataset', type=int, choices=range(1, 6), required=True)
    e.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.command == 'replay': replay(a.assets, a.datasets, a.output)
    else:
        save(
            a.output,
            metrics(
                read_records(REPO / f'reproducibility/detection/ground_truth/dataset{a.dataset}'),
                read(a.predictions)))
