"""Prepare teacher features, then train full FT20 + both-encoder LoRA20, with retries.

Run data preparation first. Completed epochs/checkpoints are reused after identity checks.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir', type=Path, required=True)
    p.add_argument('--regime', choices=['full37', 'disjoint'], required=True)
    p.add_argument('--budget-gb', type=float, default=22.5)
    p.add_argument('--retries', type=int, default=8)
    a = p.parse_args()
    run = a.run_dir.expanduser().resolve()
    assert (run / 'protocol.json').is_file(), 'Prepare image/caption data first'
    env = dict(os.environ,
               CROPVLM_RUN_DIR=str(run),
               NOVELTY_CUDA_BUDGET_BYTES=str(int(a.budget_gb * 1e9)))
    env['PYTHONPATH'] = str(REPO) + (os.pathsep +
                                     env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
    env.setdefault('HF_HOME', str(run / 'cache/huggingface'))
    env.setdefault('TORCH_HOME', str(run / 'cache/torch'))
    env.setdefault('TMPDIR', str(run / 'tmp'))
    Path(env['TMPDIR']).mkdir(parents=True, exist_ok=True)
    commands = [['-m', 'cropvlm.final.features', '--mode', 'teacher', '--regime', a.regime]]
    commands += [[
        '-m', 'cropvlm.final.train', '--regime', a.regime, '--arm', 'staged', '--phase', phase,
        '--until-epoch', '20'
    ] for phase in ['full', 'lora']]
    logs = run / 'logs'
    logs.mkdir(exist_ok=True)
    for i, command in enumerate(commands):
        for attempt in range(a.retries + 1):
            if shutil.disk_usage(run).free < 30 * 1024**3:
                raise RuntimeError('Less than 30 GiB free on run volume, training left resumable')
            with (logs / f'phase{i}_attempt{attempt}.log').open('a') as log:
                result = subprocess.run([sys.executable, *command],
                                        cwd=REPO,
                                        env=env,
                                        stdout=log,
                                        stderr=subprocess.STDOUT)
            if result.returncode == 0: break
            if attempt == a.retries:
                raise SystemExit(
                    'Retry limit reached. Inspect logs and rerun the same command to resume.')
            print('Worker interrupted. Retrying from committed progress in 30 seconds.', flush=True)
            time.sleep(30)


if __name__ == '__main__': main()
