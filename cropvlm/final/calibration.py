"""Rebuild frozen reference heads from released candidate arrays and eligible folds."""
import argparse
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from .runtime import REPO, read, save, sha
from .grouping import PARAMETERS, SCORE_FEATURES

NAMES = SCORE_FEATURES + ['signed_margin_mean', 'signed_margin_std', 'top1_fraction', 'available']


def fit(x, y, weights):
    x, y, w = x.astype(float), y.astype(float), weights.astype(float)
    assert set(np.unique(y)) == {0., 1.} and np.isfinite(x).all()
    w /= w.sum()
    mean = np.sum(x * w[:, None], axis=0)
    scale = np.sqrt(np.sum((x - mean)**2 * w[:, None], axis=0)).clip(1e-5)
    x = (x - mean) / scale
    penalty = PARAMETERS['calibration_l2']

    def objective(theta):
        z = x @ theta[:-1] + theta[-1]
        err = w * (expit(z) - y)
        return (np.dot(w,
                       np.logaddexp(0, z) - y * z) + penalty * np.dot(theta[:-1], theta[:-1]) / 2,
                np.r_[x.T @ err + penalty * theta[:-1], err.sum()])

    prevalence = np.dot(w, y)
    initial = np.r_[np.zeros(x.shape[1]), np.log(prevalence / (1 - prevalence))]
    result = minimize(objective,
                      initial,
                      jac=True,
                      method='L-BFGS-B',
                      options={
                          'maxiter': 400,
                          'ftol': 1e-10,
                          'gtol': 1e-6
                      })
    if not result.success:
        raise RuntimeError(str(result.message))
    return dict(features=NAMES,
                mean=mean.tolist(),
                scale=scale.tolist(),
                coef=result.x[:-1].tolist(),
                intercept=float(result.x[-1]),
                training_candidates=len(y),
                iterations=int(result.nit),
                objective=float(result.fun),
                converged=True)


def rebuild(assets, dataset, output):
    rows = read(assets / 'manifest.json')['images']
    target = read(REPO / f'reproducibility/detection/dataset{dataset}.json')['images']
    forbidden = {r['pixel_sha256'] for r in target}
    train = [r for r in rows if r['dataset'] != dataset and r['pixel_sha256'] not in forbidden]
    copies = Counter((r['dataset'], r['pixel_sha256']) for r in train)
    domains = Counter(d for d, p in copies)
    xs = []
    ys = []
    ws = []
    for r in train:
        path = assets / r['path']
        assert sha(path) == r['sha256']
        with np.load(path) as z:
            xs.append(z['X'])
            ys.append(z['valid'])
            ws.append(z['weights'] /
                      (domains[r['dataset']] * copies[r['dataset'], r['pixel_sha256']]))
    model = fit(np.concatenate(xs), np.concatenate(ys), np.concatenate(ws))
    reference = read(REPO / f'configs/final/heads/dataset{dataset}.json')['model']
    error = max(
        np.max(np.abs(np.asarray(model[k]) - np.asarray(reference[k])))
        for k in ['mean', 'scale', 'coef'])
    error = max(error, abs(model['intercept'] - reference['intercept']))
    save(
        output,
        dict(model=model,
             reference_max_abs_error=float(error),
             training_images=len(train),
             heldout_dataset=dataset))
    if error > 1e-6:
        raise ValueError(
            'Reference head differs, retain supplied head and inspect numerical environment')
    print('Reference head reproduced', dataset, error, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--dataset', type=int, choices=range(1, 6), required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    rebuild(a.assets, a.dataset, a.output)
