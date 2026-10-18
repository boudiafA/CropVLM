"""Classification and bidirectional exact-pair retrieval on the recorded full gallery."""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from .runtime import read, save, sha, plan, records
from .adapters import load, configure
from .features import input_arrays, encode_batches, pooled
from .prompts import phrase


def rates(values, mask):
    return 100. * int(values[mask].sum()) / int(mask.sum()) if mask.any() else None


def summarize(rows, names, withheld, image, native_text, chunk_text, class_features, regime):
    labels = torch.tensor([names.index(r['class']) for r in rows])
    correct = (image @ class_features.T).argmax(1) == labels
    unseen = torch.tensor([r['class'] in withheld for r in rows
                           ]) if regime == 'disjoint' else torch.zeros(len(rows), dtype=torch.bool)
    cohorts = {
        'overall': torch.ones(len(rows), dtype=torch.bool),
        'seen': ~unseen,
        'unseen': unseen
    }
    result = dict(images=len(rows), candidate_classes=len(names), classification={}, retrieval={})
    for cohort, mask in cohorts.items():
        perclass = [
            rates(correct, (labels == c) & mask) for c in range(len(names))
            if ((labels == c) & mask).any()
        ]
        result['classification'][cohort] = dict(
            images=int(mask.sum()),
            accuracy=rates(correct, mask),
            macro_accuracy=float(np.mean(perclass)) if perclass else None)
    for condition, text in [('native', native_text), ('chunk_pooled', chunk_text)]:
        directions = {}
        for direction, query, gallery in [('image_to_text', image, text),
                                          ('text_to_image', text, image)]:
            top = torch.cat([
                torch.argsort(query[s:s + 256] @ gallery.T, descending=True, stable=True)[:, :10]
                for s in range(0, len(query), 256)
            ])
            hits = top == torch.arange(len(query))[:, None]
            directions[direction] = {
                cohort: {
                    f'R@{k}': rates(hits[:, :k].any(1), mask)
                    for k in (1, 5, 10)
                }
                for cohort, mask in cohorts.items()
            }
        directions['mean'] = {
            c: {
                f'R@{k}':
                None if not cohorts[c].any() else sum(directions[d][c][f'R@{k}']
                                                      for d in ('image_to_text', 'text_to_image')) /
                2
                for k in (1, 5, 10)
            }
            for c in cohorts
        }
        result['retrieval'][condition] = directions
    return result


def evaluate(checkpoint, regime, prompt, output):
    configure()
    p = plan()
    output.mkdir(parents=True, exist_ok=True)
    identity = dict(
        checkpoint_sha256=sha(checkpoint) if checkpoint else p['native']['checkpoint_sha256'],
        regime=regime,
        prompt=prompt,
        protocol=p,
        torch=str(torch.__version__))
    if (output / 'identity.json').exists():
        if read(output / 'identity.json') != identity:
            raise ValueError('Evaluation identity changed, use a new output directory')
    else:
        save(output / 'identity.json', identity)
    model, token, _, provenance = load(checkpoint, device='cuda')
    if checkpoint is not None and provenance['adaptation']['regime'] != regime:
        raise ValueError('Checkpoint adaptation regime does not match --regime')
    rows, pixels, ids, tokens, offsets, native_tokens = input_arrays('full37', 'test_available')
    vectors = {}
    for kind, values in [('image', ids), ('chunks', tokens), ('native_text', native_tokens)]:
        dest = output / (kind + '.npy')
        progress = output / (kind + '_progress.json')
        start = read(progress)['completed'] if progress.exists() else 0
        array = np.load(dest, mmap_mode='r+') if dest.exists() else np.lib.format.open_memmap(
            dest, mode='w+', dtype=np.float32, shape=(len(values), 1152))
        for first in range(start, len(values), 32):
            last = min(first + 32, len(values))
            part = pixels[values[first:last]] if kind == 'image' else values[first:last]
            array[first:last] = encode_batches(model, 'image' if kind == 'image' else 'text',
                                               part).numpy()
            array.flush()
            save(progress, dict(completed=last))
        vectors[kind] = torch.from_numpy(np.array(array))
        del array
    names = p['classes']
    strings = [
        ('a farming photo of ' + c.replace('_', ' ') +
         '.') if prompt == 'farming' else phrase(c) if prompt == 'clear' else 'a photo of a ' +
        c.replace('_', ' ') + '.' for c in names
    ]
    classes = encode_batches(model, 'text', token(strings, truncate=False).numpy())
    result = summarize(rows, names, p['withheld_classes'], vectors['image'], vectors['native_text'],
                       pooled(vectors['chunks'], offsets), classes, regime)
    result.update(prompt_strings=strings, model=provenance)
    save(output / 'results.json', result)
    print(result['classification'])
    print({k: v['mean'] for k, v in result['retrieval'].items()})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--regime', choices=['full37', 'disjoint'], required=True)
    p.add_argument('--prompt', choices=['farming', 'clear', 'photo'], default='farming')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    evaluate(a.checkpoint, a.regime, a.prompt, a.output)
