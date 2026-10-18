"""Verify release metadata, complete split membership, and optional source images."""
import argparse
import collections
import csv
import gzip
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cropvlm.final.runtime import REPO, read, sha, save
from cropvlm.final.data import csv_rows, identities, safe_path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fruit-root', type=Path)
    p.add_argument('--detection-root', type=Path)
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    folder = REPO / 'reproducibility/records'
    checks = read(folder / 'checksums.json')
    for name, digest in checks.items():
        if sha(folder / name) != digest: raise ValueError('Record changed: ' + name)
    identity = identities()
    members = csv_rows('experiment_split_membership.csv.gz')
    counts = collections.Counter(r['full_vocabulary_split'] for r in members)
    assert counts == {'train': 36610, 'validation': 4067, 'test_available': 7399}
    assert len({r['image_id'] for r in members}) == len(members)
    assert all(r['image_id'] in identity for r in members)
    ordered = read(folder / 'experiment_order.json')
    for split, ids in ordered.items():
        assert set(ids) == {r['image_id']
                            for r in members
                            if r['full_vocabulary_split'] == split} and len(ids) == counts[split]
    pools = {
        split: {
            identity[r['image_id']]['pixel_sha256']
            for r in members if r['full_vocabulary_split'] == split
        }
        for split in counts
    }
    assert not pools['train'] & pools['validation'] and not pools['train'] & pools['test_available']
    detection = csv_rows('detection_evaluation_membership.csv.gz')
    dc = collections.Counter(int(r['dataset']) for r in detection)
    assert dc == {1: 200, 2: 300, 3: 639, 4: 345, 5: 1227}
    verified = 0
    roots = {'FruitDataset': a.fruit_root, 'FruitDetection': a.detection_root}
    for row in identity.values():
        root = roots.get(row['source_root'])
        if root is None: continue
        path = safe_path(root, row['relative_filename'])
        if sha(path) != row['file_sha256']:
            raise ValueError('Image byte mismatch: ' + row['relative_filename'])
        verified += 1
    result = dict(status='passed',
                  record_files=len(checks),
                  identity_images=len(identity),
                  split_counts=dict(counts),
                  detection_counts=dict(dc),
                  source_files_verified=verified,
                  source_images_checked=bool(verified),
                  historical_47688_5299_manifest_reconstructed=False)
    print(json.dumps(result, indent=2))
    if a.output: save(a.output, result)


if __name__ == '__main__': main()
