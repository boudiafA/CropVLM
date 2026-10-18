"""Download public D1-D4 using the Kaggle CLI, then verify exact image identities.

Requires an authenticated local Kaggle installation. No credentials are read or stored here.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cropvlm.final.infer import match_images

DATASETS = {
    1: 'andrewmvd/fruit-detection',
    2: 'mbkinaci/fruit-images-for-object-detection',
    3: 'eunpyohong/fruit-object-detection',
    4: 'afsananadia/fruits-images-dataset-object-detection'
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--datasets', type=int, nargs='+', choices=range(1, 5), default=[1, 2, 3, 4])
    p.add_argument('--verify-only', action='store_true')
    a = p.parse_args()
    for d in a.datasets:
        folder = a.output / f'D{d}'
        folder.mkdir(parents=True, exist_ok=True)
        if not a.verify_only:
            subprocess.run(
                ['kaggle', 'datasets', 'download', '-d', DATASETS[d], '-p',
                 str(folder), '--unzip'],
                check=True)
        matched = match_images(folder, d)
        print(f'D{d}: verified {len(matched)} exact image files', flush=True)


if __name__ == '__main__': main()
