"""Fresh proposal generation and final semantic inference for one detection dataset.

Separate processes release proposal models before loading the final encoder.
Images are matched to the exact published roster by bytes, with decoded-pixel checks.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from .runtime import REPO, read, save, sha


def index_images(folder):
    result = {}
    for p in folder.rglob('*'):
        if p.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}:
            continue
        digest = sha(p)
        result.setdefault(digest, []).append(p)
    return result


def match_images(folder, dataset):
    indexed = index_images(folder)
    roster = read(REPO / f'reproducibility/detection/dataset{dataset}.json')['images']
    selected = []
    for row in roster:
        matches = indexed.get(row['file_sha256'], [])
        if not matches:
            raise ValueError('Missing exact source image ' + row['relative_filename'] +
                             '. Check downloaded version, do not resize/reencode.')
        # Identical-byte duplicate files are equivalent. Lexical choice is deterministic.
        selected.append((row, sorted(matches)[0]))
    return selected


def propose(dataset, images, config, output):
    import torch, cv2
    from .proposals import StageDetector
    from .adapters import configure
    configure()
    cfg = read(config)
    catalog = read(REPO / 'reproducibility/checkpoints.json')['proposal']
    for k, path in cfg['checkpoints'].items():
        if sha(path) != catalog[k]['sha256']: raise ValueError('Proposal checkpoint differs: ' + k)
    assert cfg['classes'] == read(REPO / 'configs/final/detection_classes.json')
    chosen = match_images(images, dataset)
    identity = dict(dataset=dataset,
                    checkpoints={k: catalog[k]['sha256']
                                 for k in cfg['checkpoints']},
                    sam_batch_size=cfg['sam_batch_size'])
    identity.update(
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        source_sha256={
            str(f.relative_to(REPO)): sha(f)
            for f in [
                Path(__file__), REPO /
                'cropvlm/final/proposals.py', *sorted((REPO / 'cropvlm/detection').glob('*.py'))
            ]
        })
    if (output / 'proposal_identity.json').exists():
        assert read(output / 'proposal_identity.json') == identity
    else:
        save(output / 'proposal_identity.json', identity)
    det = StageDetector(cfg)
    entries = []
    for i, (row, path) in enumerate(chosen):
        key = row['image_id']
        dest = output / 'stages' / f'{key}.pt'
        meta = output / 'stages' / f'{key}.json'
        if meta.exists():
            old = read(meta)
            assert sha(dest) == old['stage_sha256']
            entries.append(old)
            continue
        stage, prepared, w, h = det.stage(path)
        assert (w, h) == (row['width'], row['height'])
        pp = output / 'inputs' / f'{key}_prepared.png'
        op = output / 'inputs' / f'{key}_original.png'
        pp.parent.mkdir(parents=True, exist_ok=True)
        assert cv2.imwrite(str(pp), prepared, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im).convert('RGB')
            im.save(op, compress_level=1)
            pixel = hashlib.sha256(f'RGB:{w}:{h}:'.encode() + im.tobytes()).hexdigest()
        if pixel != row['pixel_sha256']:
            raise ValueError('Decoded pixel/orientation mismatch: ' + key)
        rh, rw = prepared.shape[:2]
        rect = []
        for x1, y1, x2, y2 in stage['boxes'][:stage['rcnn_count']].tolist():
            a, b, _ = slice(int(x1 * rw / w), int(x2 * rw / w)).indices(rw)
            c, d, _ = slice(int(y1 * rh / h), int(y2 * rh / h)).indices(rh)
            assert b > a and d > c
            rect.append((a, c, b, d))
        unique, inverse = np.unique(np.asarray(rect, dtype=np.int64).reshape(-1, 4),
                                    axis=0,
                                    return_inverse=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        temporary = dest.with_suffix('.pending')
        torch.save(stage, temporary)
        temporary.replace(dest)
        item = dict(row,
                    stage=str(dest.resolve()),
                    stage_sha256=sha(dest),
                    prepared_image=str(pp.resolve()),
                    prepared_image_sha256=sha(pp),
                    original_png=str(op.resolve()),
                    original_png_sha256=sha(op),
                    unique_rects=unique.tolist(),
                    inverse=inverse.tolist(),
                    rcnn_count=int(stage['rcnn_count']))
        save(meta, item)
        entries.append(item)
        print('PROPOSALS', i + 1, len(chosen), key, flush=True)
    save(output / 'stages.json', dict(dataset=dataset, images=entries))


def semantic(dataset, checkpoint, output):
    import torch
    import torch.nn.functional as F
    from .adapters import load, configure
    from .prompts import prompt_map
    from . import semantics
    from .detection import score, load_stage, metrics
    from cropvlm.detection.evaluation import read_records
    configure()
    torch.manual_seed(20260926)
    from .runtime import native
    digest = sha(checkpoint) if checkpoint else native().metadata()['checkpoint_sha256']
    identity = dict(dataset=dataset, checkpoint_sha256=digest, prompt='clear_photo', batch_size=32)
    identity.update(torch=str(torch.__version__),
                    cuda=torch.version.cuda,
                    head_sha256=sha(REPO / f'configs/final/heads/dataset{dataset}.json'),
                    source_sha256={
                        str(f.relative_to(REPO)): sha(f)
                        for f in sorted((REPO / 'cropvlm/final').glob('*.py'))
                    })
    if (output / 'semantic_identity.json').exists():
        assert read(output / 'semantic_identity.json') == identity
    else:
        save(output / 'semantic_identity.json', identity)
    model, token, preprocess, context = load(checkpoint, device='cuda')
    classes = read(REPO / 'configs/final/detection_classes.json')
    values = []
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
        for label, strings in prompt_map(classes).items():
            x = model.encode_text(token(strings, truncate=False).cuda()).half()
            x /= x.norm(dim=-1, keepdim=True)
            x = x.mean(0)
            x /= x.norm()
            x = torch.stack([x]).mean(0)
            x /= x.norm()
            values.append(x)
    half = torch.stack(values)
    full = F.normalize(half.float(), dim=-1)

    class HalfReader:

        def encode_image(self, images):
            return model.encode_image(images).half()

    vocabulary = classes + [c for c in semantics.COCO80 if c not in classes]
    outputs = {}
    for row in read(output / 'stages.json')['images']:
        for key in ('prepared_image', 'original_png'):
            if sha(row[key]) != row[key + '_sha256']:
                raise ValueError('Changed cached image: ' + row[key])
        stage = load_stage(row['stage'])
        assert sha(row['stage']) == row['stage_sha256']
        dest = output / 'features' / (row['image_id'] + '.npz')
        binding = dest.with_suffix('.json')
        if binding.exists():
            previous = read(binding)
            assert previous['identity'] == identity and previous['stage_sha256'] == row[
                'stage_sha256'] and previous['sha256'] == sha(dest)
            with np.load(dest, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        else:
            arrays = semantics.extract(row, row, row, stage, HalfReader(), half, full, preprocess,
                                       dict(batch_size=32), vocabulary)
            dest.parent.mkdir(exist_ok=True, parents=True)
            temp = dest.with_suffix('.pending')
            with temp.open('wb') as f:
                np.savez_compressed(f, **arrays)
            temp.replace(dest)
            save(binding, dict(identity=identity,
                               stage_sha256=row['stage_sha256'],
                               sha256=sha(dest)))
        outputs[row['image_id']] = score(stage, arrays, dataset, (row['width'], row['height']))
        print('SEMANTICS', len(outputs), row['image_id'], flush=True)
    save(output / 'predictions.json', outputs)
    save(
        output / 'results.json',
        metrics(read_records(REPO / f'reproducibility/detection/ground_truth/dataset{dataset}'),
                outputs))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('propose')
    a.add_argument('--config', type=Path, required=True)
    a.add_argument('--images', type=Path, required=True)
    b = sub.add_parser('semantic')
    choice = b.add_mutually_exclusive_group(required=True)
    choice.add_argument('--checkpoint', type=Path)
    choice.add_argument('--baseline', action='store_true')
    for s in [a, b]:
        s.add_argument('--dataset', type=int, choices=range(1, 6), required=True)
        s.add_argument('--output', type=Path, required=True)
    x = p.parse_args()
    if x.command == 'propose': propose(x.dataset, x.images, x.config, x.output)
    else: semantic(x.dataset, x.checkpoint, x.output)
