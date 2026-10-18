"""Reproduce D1-D4 HOS scores using CPU replay or fresh image inference."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from cropvlm.final.runtime import read, save
from cropvlm.final.detection import summarize_datasets


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['replay', 'fresh'], default='replay')
    p.add_argument('--assets', type=Path)
    p.add_argument('--data-root', type=Path)
    p.add_argument('--config', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--datasets', type=int, nargs='+', choices=range(1, 6), default=[1, 2, 3, 4])
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    env = dict(os.environ)
    env['PYTHONPATH'] = str(REPO) + (os.pathsep +
                                     env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env.setdefault('HF_HOME', str(a.output.resolve().parent / 'cache/huggingface'))
    env.setdefault('TORCH_HOME', str(a.output.resolve().parent / 'cache/torch'))
    env.setdefault('TMPDIR', str(a.output.resolve().parent / 'tmp'))
    Path(env['TMPDIR']).mkdir(parents=True, exist_ok=True)

    def run(args):
        subprocess.run([sys.executable, *map(str, args)], cwd=REPO, env=env, check=True)

    if a.mode == 'replay':
        if a.assets is None: p.error('--assets is required for replay')
        run([
            '-m', 'cropvlm.final.detection', 'replay', '--assets',
            a.assets.resolve(), '--datasets', *a.datasets, '--output',
            a.output.resolve()
        ])
    else:
        if any(v is None for v in [a.data_root, a.config, a.checkpoint]):
            p.error('fresh mode requires --data-root, --config and --checkpoint')
        results = {}
        for d in a.datasets:
            output = a.output.resolve() / f'dataset{d}'
            run([
                '-m', 'cropvlm.final.infer', 'propose', '--dataset', d, '--images',
                a.data_root.resolve() / f'D{d}', '--config',
                a.config.resolve(), '--output', output
            ])
            run([
                '-m', 'cropvlm.final.infer', 'semantic', '--dataset', d, '--checkpoint',
                a.checkpoint.resolve(), '--output', output
            ])
            results[str(d)] = read(output / 'results.json')
        save(a.output / 'results.json', results)
        save(a.output / 'summary.json', summarize_datasets(results))


if __name__ == '__main__': main()
