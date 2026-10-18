"""Portable split binding and native image/caption caches for both adaptation stages."""
import argparse
import csv
import gzip
import json
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image
from .runtime import HERE, REPO, native, read, sha, save, records
from .chunks import chunk_captions

RECORDS = REPO / 'reproducibility/records'


def csv_rows(name):
    path = RECORDS / name
    with (gzip.open(path, 'rt') if path.suffix == '.gz' else path.open()) as f:
        return list(csv.DictReader(f))


def identities():
    return {r['image_id']: r for r in csv_rows('image_identities.csv.gz')}


def safe_path(root, relative):
    root = Path(root).resolve()
    result = (root / relative).resolve()
    if not result.is_relative_to(root): raise ValueError('Filename escapes data root: ' + relative)
    return result


def prepare(root, captions, caption_condition='dense', subset='full'):
    """Captions: JSON object mapping reviewer stable image IDs to exact caption strings."""
    HERE.mkdir(parents=True, exist_ok=True)
    out = HERE / 'data'
    out.mkdir(exist_ok=True)
    p = read(REPO / 'configs/final/training.json')
    p['native'] = native().metadata()
    p['source_sha256'] = {
        str(f.relative_to(REPO)): sha(f)
        for f in sorted((REPO / 'cropvlm/final').glob('*.py'))
    }
    identity = identities()
    caption_map = read(captions)
    splitrows = csv_rows('experiment_split_membership.csv.gz')
    p.update(caption_condition=caption_condition, training_subset=subset)
    request = dict(root=str(Path(root).resolve()),
                   captions_sha256=sha(captions),
                   caption_condition=caption_condition,
                   subset=subset,
                   config_sha256=sha(REPO / 'configs/final/training.json'),
                   aliases_sha256=sha(REPO / 'configs/final/caption_aliases.json'),
                   membership_sha256=sha(RECORDS / 'experiment_split_membership.csv.gz'),
                   order_sha256=sha(RECORDS / 'experiment_order.json'),
                   source_sha256=p['source_sha256'])
    identity_path = HERE / 'preparation_identity.json'
    if identity_path.exists():
        if read(identity_path) != request:
            raise ValueError('Preparation inputs changed, use a new run directory')
    elif (HERE / 'protocol.json').exists():
        raise ValueError('Unrecognized existing run directory, use a new directory')
    else:
        save(identity_path, request)
    from .masking import masker, mask_caption
    aliases = read(REPO / 'configs/final/caption_aliases.json')
    pattern = masker(aliases)
    for split in ('train', 'validation', 'test_available'):
        rows = []
        for member in splitrows:
            if member['full_vocabulary_split'] != split: continue
            if subset == 'quarter' and split == 'train' and member['caption_subset_member'] != '1':
                continue
            row = identity[member['image_id']]
            path = safe_path(root, row['relative_filename'])
            if sha(path) != row['file_sha256']:
                raise ValueError('Source bytes differ: ' + str(path))
            text = caption_map[row['image_id']]
            if hashlib.sha256(text.encode()).hexdigest() != row['caption_sha256']:
                raise ValueError('Caption differs: ' + row['image_id'])
            if split == 'train':
                if caption_condition == 'short':
                    text = 'a photo of ' + ('an ' if row['crop_class'][0] in 'aeiou' else
                                            'a ') + row['crop_class'].replace('_', ' ') + '.'
                elif caption_condition == 'masked':
                    text = mask_caption(text, row['crop_class'], aliases, pattern)[0]
            rows.append(
                dict(path=str(path),
                     image_id=row['image_id'],
                     **{'class': row['crop_class']},
                     file_sha256=row['file_sha256'],
                     pixel_sha256=row['pixel_sha256'],
                     caption_dense=text,
                     class_disjoint_eligible=member['class_disjoint_member'] == '1'))
        # Replay recorded order, which controls the sampler and exact retrieval ties.
        order = read(REPO / 'reproducibility/records/experiment_order.json')[split]
        by_id = {r['image_id']: r for r in rows}
        rows = [by_id[i] for i in order if i in by_id]
        for i, r in enumerate(rows):
            r['cache_index'] = i
        for regime in ('full37', 'disjoint'):
            selected = rows if regime == 'full37' or split == 'test_available' else [
                r for r in rows if r['class_disjoint_eligible']
            ]
            save(out / f'{regime}_{split}.json', selected)
            if split != 'test_available':
                p['regimes'][regime]['training_images' if split ==
                                     'train' else 'validation_images'] = len(selected)
    if (HERE / 'protocol.json').exists():
        if read(HERE / 'protocol.json') != p:
            raise ValueError('Existing run protocol differs, use a new run directory')
    else:
        save(HERE / 'protocol.json', p)
    token = native().tokenizer()
    for split in ('train', 'validation', 'test_available'):
        rows = records('full37', split)
        names = [r['caption_dense'] for r in rows]
        chunks = chunk_captions(names, token)
        flat = [t for group in chunks for t in group]
        np.save(
            out / f'{split}_tokens.npy',
            np.concatenate(
                [token(flat[s:s + 512], truncate=False).numpy() for s in range(0, len(flat), 512)]))
        np.save(out / f'{split}_offsets.npy',
                np.cumsum([0] + list(map(len, chunks))).astype(np.int64))
        np.save(out / f'{split}_native_tokens.npy', token(names).numpy())
        image_path = out / f'{split}_images.npy'
        binding = out / f'{split}_image_progress.json'
        input_digest = sha(out / f'full37_{split}.json')
        progress = read(binding) if binding.exists() else dict(completed=0,
                                                               input_sha256=input_digest)
        assert progress['input_sha256'] == input_digest
        image = np.load(image_path,
                        mmap_mode='r+') if image_path.exists() else np.lib.format.open_memmap(
                            image_path, mode='w+', dtype=np.uint8, shape=(len(rows), 224, 224, 3))
        assert image.shape == (len(rows), 224, 224, 3)
        for start in range(progress['completed'], len(rows), 128):
            for i in range(start, min(start + 128, len(rows))):
                with Image.open(rows[i]['path']) as im:
                    image[i] = np.asarray(
                        im.convert('RGB').resize((224, 224), Image.Resampling.BICUBIC))
            image.flush()
            save(binding, dict(completed=min(start + 128, len(rows)), input_sha256=input_digest))
        del image
    save(
        out / 'manifest.json',
        dict(status='complete',
             counts={
                 s: len(records('full37', s))
                 for s in ('train', 'validation', 'test_available')
             }))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--captions', type=Path, required=True)
    p.add_argument('--caption-condition', choices=['dense', 'short', 'masked'], default='dense')
    p.add_argument('--subset', choices=['full', 'quarter'], default='full')
    a = p.parse_args()
    prepare(a.root, a.captions, a.caption_condition, a.subset)
