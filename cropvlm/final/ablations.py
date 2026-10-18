"""Recorded HOS component and CFM-policy ablations on shared proposal stages."""
import argparse
from pathlib import Path
import numpy as np
from scipy.special import expit
from .runtime import REPO, read, save, sha
from .detection import load_stage, metrics, summarize_datasets
from . import fusion, semantics
from cropvlm.detection.evaluation import read_records


def run(assets, controls, variant, refit, datasets, output, heads_dir=None):
    heads_dir = heads_dir or REPO / 'configs/final/refitted_heads'
    classes = read(REPO / 'configs/final/detection_classes.json')
    vocabulary = classes + [c for c in semantics.COCO80 if c not in classes]
    bykey = {(r['dataset'], r['image_id']): r for r in read(controls / 'manifest.json')['images']}
    results = {}
    for d in datasets:
        predictions = {}
        head = read((heads_dir / f'{variant}_heldout{d}.json') if refit else REPO /
                    f'configs/final/heads/dataset{d}.json')['model']
        for r in read(assets / 'manifest.json')['images']:
            if r['dataset'] != d: continue
            c = bykey[d, r['image_id']]
            for p, h in [(assets / r['stage'], r['stage_sha256']),
                         (assets / r['features'], r['features_sha256']),
                         (controls / c['path'], c['sha256'])]:
                assert sha(p) == h
            stage = load_stage(assets / r['stage'])
            with np.load(assets / r['features']) as z:
                arrays = {k: z[k] for k in z.files if k != 'metadata'}
            with np.load(controls / c['path']) as z:
                extra = {k: z[k] for k in z.files if k != 'metadata'}
            if variant == 'cfm_policy':
                t = fusion.cfm_table(
                    stage, {k: extra['cfm__' + k]
                            for k in ['unknown_rows', 'labels', 'scores']}, vocabulary)
                scores = fusion.cfm_scores(t) if not refit else expit((
                    (t['X'] - head['mean']) / head['scale']) @ np.asarray(head['coef']) +
                                                                      head['intercept'])
                t, ids = fusion.target_only(t)
                scores = scores[ids]
            else:
                t = fusion.table(stage, arrays, variant, vocabulary, (r['width'], r['height']))
                if variant in ('rcnn_only', 'no_sam'):
                    cosine = extra[variant + '__cosines']
                    available = extra[variant + '__available']
                    np.testing.assert_array_equal(t['representatives'],
                                                  extra[variant + '__representatives'])
                    np.testing.assert_array_equal(t['crop_representatives'],
                                                  extra[variant + '__common_rows'])
                elif variant == 'dino_only':
                    cosine = np.zeros((len(t['representatives']), 23), np.float32)
                    available = np.zeros(len(cosine), bool)
                else:
                    cosine = arrays['padded_cosines']
                    available = arrays['available']
                    if variant == 'legacy_crop':
                        cosine = np.zeros_like(cosine)
                        cosine[available] = arrays['legacy_cosines'][arrays['common_rows']
                                                                     [available]]
                if refit:
                    x, keep = fusion.features(t, cosine, available, variant)
                    x = x[:, keep]
                    scores = expit(((x - head['mean']) / head['scale']) @ np.asarray(head['coef']) +
                                   head['intercept'])
                else:
                    scores = fusion.fixed_scores(t, cosine, available, variant, head)
            predictions[r['image_id']] = fusion.export(t, scores, classes)
        save(output / f'dataset{d}/predictions.json', predictions)
        results[str(d)] = metrics(
            read_records(REPO / f'reproducibility/detection/ground_truth/dataset{d}'), predictions)
        save(output / f'dataset{d}/results.json', results[str(d)])
    save(output / 'summary.json', summarize_datasets(results))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--controls', type=Path, required=True)
    p.add_argument('--variant', choices=list(fusion.VARIANTS) + ['cfm_policy'], required=True)
    p.add_argument('--refit', action='store_true')
    p.add_argument('--heads-dir', type=Path)
    p.add_argument('--datasets', type=int, nargs='+', choices=range(1, 5), default=[1, 2, 3, 4])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    run(a.assets, a.controls, a.variant, a.refit, a.datasets, a.output, a.heads_dir)
