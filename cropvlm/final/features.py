"""Resumable original-SigLIP teacher features and native/chunk-pooled evaluation."""
import argparse
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize
from .runtime import *
from .adapters import load, configure, images_to_gpu


def input_arrays(regime, split):
    selected = records(regime, split)
    pixels = np.load(HERE / f'data/{split}_images.npy', mmap_mode='r')
    tokens = np.load(HERE / f'data/{split}_tokens.npy', mmap_mode='r')
    offsets = np.load(HERE / f'data/{split}_offsets.npy', mmap_mode='r')
    native_tokens = np.load(HERE / f'data/{split}_native_tokens.npy', mmap_mode='r')
    ids = np.array([r['cache_index'] for r in selected], np.int64)
    pieces = [np.asarray(tokens[offsets[i]:offsets[i + 1]]) for i in ids]
    own_offsets = np.cumsum([0] + [len(t) for t in pieces]).astype(np.int64)
    return selected, pixels, ids, np.concatenate(pieces), own_offsets, np.asarray(
        native_tokens[ids])


@torch.no_grad()
def encode_batches(model, kind, inputs, batch=32, dtype=torch.float16, heartbeat=None):
    result = []
    for start in range(0, len(inputs), batch):
        x = torch.from_numpy(np.array(inputs[start:start + batch], copy=True))
        x = images_to_gpu(x) if kind == 'image' else x.cuda()
        with parametrize.cached(), torch.autocast('cuda', dtype=dtype):
            raw = model.encode_image(x) if kind == 'image' else model.encode_text(x)
        value = F.normalize(raw.float(), dim=-1).cpu()
        assert torch.isfinite(value).all()
        result.append(value)
        if heartbeat: heartbeat(kind, min(start + batch, len(inputs)), len(inputs))
    return torch.cat(result)


def pooled(chunks, offsets):
    return F.normalize(torch.stack(
        [chunks[int(offsets[i]):int(offsets[i + 1])].mean(0) for i in range(len(offsets) - 1)]),
                       dim=-1)


def checkpoint_spec(name):
    if name == 'baseline':
        return dict(name=name,
                    path=None,
                    sha256=native().metadata('siglip')['checkpoint_sha256'],
                    epoch=0,
                    exposure='foundation pretraining only')
    # Names identify immutable phase-local epoch exports; stages are not renamed.
    regime, arm, phase, epoch_text = name.split('__')
    folder = HERE / f'runs/{regime}/{arm}/{phase}'
    record = read(folder / f'epoch{int(epoch_text):03d}.json')
    assert sha(record['path']) == record['sha256']
    assert record['metadata']['regime'] == regime and record['metadata']['phase'] == phase
    assert record['metadata']['protocol_sha256'] == sha(
        HERE / 'protocol.json') and not record['metadata']['pilot']
    assert record['step'] == record['epoch'] * record['metadata']['steps_per_epoch']
    return dict(name=name, **record)


@torch.no_grad()
def teacher(regime):
    p = plan()
    folder = HERE / f'teacher/{regime}'
    folder.mkdir(parents=True, exist_ok=True)
    if check_completion(folder): return
    rows, pixels, ids, tokens, offsets, _ = input_arrays(regime, 'train')
    classes = p['regimes'][regime]['classes']
    assert set(r['class'] for r in rows) == set(classes)
    if regime == 'disjoint': assert not set(classes) & set(p['withheld_classes'])
    identity = dict(protocol_sha256=sha(HERE / 'protocol.json'),
                    regime=regime,
                    checkpoint_sha256=p['native']['checkpoint_sha256'],
                    rows_sha256=sha(HERE / f'data/{regime}_train.json'),
                    dtype='BF16 autocast; FP32 normalization; native teacher remains unadapted',
                    classes=classes)
    if (folder / 'identity.json').exists(): assert read(folder / 'identity.json') == identity
    else: save(folder / 'identity.json', identity)
    configure(int(os.environ['NOVELTY_CUDA_BUDGET_BYTES']), training=True)
    model, token, _, _ = load(device='cuda')
    class_tokens = token(['a photo of a ' + c.replace('_', ' ') + '.' for c in classes],
                         truncate=False).numpy()
    bindings = {}
    for kind, count, shape in [('image', len(rows), (len(rows), 1152)),
                               ('text', len(tokens), (len(tokens), 1152))]:
        path = folder / f'{kind}.npy'
        status_path = folder / f'{kind}_progress.json'
        state = read(status_path) if status_path.exists() else dict(
            completed=0, identity_sha256=canonical(identity))
        assert state['identity_sha256'] == canonical(identity)
        array = np.load(path, mmap_mode='r+') if path.exists() else np.lib.format.open_memmap(
            path, mode='w+', dtype=np.float32, shape=shape)
        assert array.shape == shape
        for start in range(state['completed'], count, 32):
            end = min(count, start + 32)
            values = pixels[ids[start:end]] if kind == 'image' else tokens[start:end]
            array[start:end] = encode_batches(model, kind, values, dtype=torch.bfloat16).numpy()
            array.flush()
            save(status_path, dict(completed=end, identity_sha256=canonical(identity)))
            save(
                folder / 'status.json',
                dict(status='encoding_teacher',
                     kind=kind,
                     completed=end,
                     requested=count,
                     updated_utc=utc()))
        del array
        bindings[path.name] = sha(path)
    class_features = encode_batches(model, 'text', class_tokens, dtype=torch.bfloat16)
    save_torch(
        folder / 'text_data.pt',
        dict(tokens=torch.from_numpy(tokens),
             offsets=torch.from_numpy(offsets),
             class_tokens=torch.from_numpy(class_tokens),
             class_features=class_features))
    bindings.update({
        'text_data.pt': sha(folder / 'text_data.pt'),
        'identity.json': sha(folder / 'identity.json')
    })
    save(folder / 'completion.json',
         dict(status='complete', identity=identity, artifacts=bindings, completed_utc=utc()))
    print('TEACHER COMPLETE', regime, len(rows), len(tokens), flush=True)


@torch.no_grad()
def evaluation(name):
    p = plan()
    folder = HERE / 'evaluation' / name
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'embedding_completion.json').exists():
        done = read(folder / 'embedding_completion.json')
        for file, digest in done['artifacts'].items():
            assert sha(folder / file) == digest
        return
    spec = checkpoint_spec(name)
    identity = dict(
        name=name,
        checkpoint=spec,
        protocol_sha256=sha(HERE / 'protocol.json'),
        classes=p['classes'],
        images=7399,
        input_sha256=sha(HERE / 'data/full37_test_available.json'),
        native_text='Native truncation to16 tokens',
        chunk_text=
        'Unit-normalized mean of unit-normalized chunk vectors per original caption; same7399gallery'
    )
    if (folder / 'identity.json').exists(): assert read(folder / 'identity.json') == identity
    else: save(folder / 'identity.json', identity)
    configure(int(os.environ['NOVELTY_CUDA_BUDGET_BYTES']))
    model, token, _, provenance = load(spec['path'], device='cuda')
    rows, pixels, ids, tokens, offsets, native_tokens = input_arrays('full37', 'test_available')
    outputs = {}
    for kind, count in [('image', len(ids)), ('chunks', len(tokens)),
                        ('native_text', len(native_tokens))]:
        path = folder / f'{kind}.npy'
        status_path = folder / f'{kind}_progress.json'
        state = read(status_path) if status_path.exists() else dict(
            completed=0, identity_sha256=canonical(identity))
        assert state['identity_sha256'] == canonical(identity)
        array = np.load(path, mmap_mode='r+') if path.exists() else np.lib.format.open_memmap(
            path, mode='w+', dtype=np.float32, shape=(count, 1152))
        for start in range(state['completed'], count, 32):
            end = min(count, start + 32)
            values = pixels[ids[start:end]] if kind == 'image' else tokens[
                start:end] if kind == 'chunks' else native_tokens[start:end]
            array[start:end] = encode_batches(model, 'image' if kind == 'image' else 'text',
                                              values).numpy()
            array.flush()
            save(status_path, dict(completed=end, identity_sha256=canonical(identity)))
            save(
                folder / 'status.json',
                dict(status='encoding',
                     kind=kind,
                     completed=end,
                     requested=count,
                     updated_utc=utc()))
        outputs[kind] = torch.from_numpy(np.array(array))
        del array
    class_tokens = token(['a photo of a ' + c.replace('_', ' ') + '.' for c in p['classes']],
                         truncate=False).numpy()
    class_features = encode_batches(model, 'text', class_tokens)
    payload = dict(image=outputs['image'],
                   text=pooled(outputs['chunks'], offsets),
                   native_text=outputs['native_text'],
                   classes=class_features,
                   labels=torch.tensor([p['classes'].index(r['class']) for r in rows]))
    save_torch(folder / 'embeddings.pt', payload)
    save(folder / 'model.json', provenance)
    files = [
        'identity.json', 'embeddings.pt', 'model.json', 'image.npy', 'chunks.npy', 'native_text.npy'
    ]
    save(
        folder / 'embedding_completion.json',
        dict(status='complete',
             identity=identity,
             artifacts={f: sha(folder / f)
                        for f in files},
             peak_allocated_bytes=torch.cuda.max_memory_allocated(),
             peak_reserved_bytes=torch.cuda.max_memory_reserved(),
             completed_utc=utc()))
    print('EVALUATION EMBEDDINGS COMPLETE', name, flush=True)


@torch.no_grad()
def validation(model, regime, heartbeat=None):
    p = plan(False)
    rows, pixels, ids, tokens, offsets, _ = input_arrays(regime, 'validation')
    classes = p['regimes'][regime]['classes']
    class_tokens = native().tokenizer('siglip')(
        ['a photo of a ' + c.replace('_', ' ') + '.' for c in classes], truncate=False).numpy()
    image = torch.cat([
        encode_batches(model, 'image', pixels[ids[s:s + 32]], heartbeat=heartbeat)
        for s in range(0, len(ids), 32)
    ])
    text = pooled(encode_batches(model, 'text', tokens, heartbeat=heartbeat), offsets)
    features = encode_batches(model, 'text', class_tokens)
    labels = torch.tensor([classes.index(r['class']) for r in rows])
    accuracy = 100 * float(((image @ features.T).argmax(-1) == labels).float().mean())
    rates = []
    for q, gallery in ((image, text), (text, image)):
        top = torch.cat([
            torch.argsort(q[s:s + 256] @ gallery.T, descending=True, stable=True)[:, :10]
            for s in range(0, len(q), 256)
        ])
        correct = top == torch.arange(len(q))[:, None]
        rates.append(
            {str(k): 100 * float(correct[:, :k].any(-1).float().mean())
             for k in (1, 5, 10)})
    return dict(classification=accuracy,
                **{f'R{k}': (rates[0][str(k)] + rates[1][str(k)]) / 2
                   for k in (1, 5, 10)},
                images=len(rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['teacher', 'evaluation'], required=True)
    parser.add_argument('--regime', choices=['disjoint', 'full37'])
    parser.add_argument('--name')
    args = parser.parse_args()
    if args.mode == 'teacher': teacher(args.regime)
    else: evaluation(args.name)
