"""Convert original annotation JSON exports into exact reviewer-ID caption mappings."""
import argparse
from pathlib import Path
import hashlib
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cropvlm.final.data import identities
from cropvlm.final.runtime import read, save


def pairs(value):
    if isinstance(value, dict):
        # Original exports are commonly image-path -> caption strings.
        for key, item in value.items():
            if isinstance(item, str): yield key, item
            elif isinstance(item, dict):
                name = item.get(
                    'image_path',
                    item.get('path', item.get('image', item.get('filename', item.get('name',
                                                                                     key)))))
                text = item.get('caption_dense', item.get('caption', item.get('text')))
                if isinstance(text, str): yield name, text
                else: yield from pairs(item)
            else: yield from pairs(item)
    elif isinstance(value, list):
        for row in value:
            if not isinstance(row, dict): continue
            name = row.get('image_path',
                           row.get('path', row.get('image', row.get('filename', row.get('name')))))
            text = row.get('caption_dense', row.get('caption', row.get('text')))
            if name and isinstance(text, str): yield name, text
            else: yield from pairs(row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--annotations', type=Path, nargs='+', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    found = {}
    for path in a.annotations:
        for name, text in pairs(read(path)):
            digest = hashlib.sha256(text.encode()).hexdigest()
            key = (Path(name.replace('\\', '/')).name, digest)
            found.setdefault(key, set()).add(text)
    output = {}
    for uid, row in identities().items():
        if not row['caption_sha256']: continue
        key = (Path(row['relative_filename']).name, row['caption_sha256'])
        matches = found.get(key, set())
        if len(matches) != 1: raise ValueError('Missing exact caption: ' + row['relative_filename'])
        output[uid] = next(iter(matches))
    save(a.output, output)
    print('Verified caption strings:', len(output))


if __name__ == '__main__': main()
