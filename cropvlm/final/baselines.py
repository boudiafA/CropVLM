"""Matched external-encoder classification and retrieval using native preprocessing.

These commands execute fresh evaluations. They do not replace recorded scores.
"""
import argparse
import importlib.util
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .runtime import REPO, read, save, sha, plan, records, Tokenizer
from .chunks import chunk_captions
from .prompts import phrase
from .evaluate import summarize
from .adapters import configure

NAMES = ('clip_b32', 'clip_b16', 'openclip_b32', 'metaclip_b32', 'longclip_b16', 'bioclip')


def load_baseline(name, checkpoint=None, longclip_root=None):
    import open_clip
    if name in ('clip_b32', 'clip_b16'):
        import clip
        from clip.model import build_model
        if checkpoint is None:
            architecture = 'ViT-B/32' if name == 'clip_b32' else 'ViT-B/16'
            download = clip.clip._download(clip.clip._MODELS[architecture],
                                           str(Path.home() / '.cache/clip'))
            checkpoint = Path(download)
        saved = torch.jit.load(str(checkpoint), map_location='cpu')
        state = {
            k: v
            for k, v in saved.state_dict().items()
            if k not in ('input_resolution', 'context_length', 'vocab_size')
        }
        model = build_model(dict(state)).float()
        model.load_state_dict(state, strict=True)
        preprocess = clip.clip._transform(224)
        token = lambda texts: clip.tokenize(texts, context_length=77, truncate=True)
        length = lambda texts: [len(clip.clip._tokenizer.encode(t)) + 2 for t in texts]
        context = 77
    elif name == 'longclip_b16':
        if checkpoint is None or longclip_root is None:
            raise ValueError('LongCLIP requires --checkpoint and --longclip-root')
        sys.path.insert(0, str(longclip_root))
        from model import longclip
        # Match the recorded loader: restore original FP32 tensors after native construction.
        state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
        model = longclip.build_model(dict(state), load_from_clip=False).float()
        model.load_state_dict(state, strict=True)
        preprocess = longclip._transform(224)
        token = lambda x: longclip.tokenize(x, context_length=248, truncate=True)
        length = lambda x: [len(longclip._tokenizer.encode(t)) + 2 for t in x]
        context = 248
    else:
        if name.startswith('bioclip'):
            model_id = 'hf-hub:imageomics/bioclip'
            model, preprocess = open_clip.create_model_from_pretrained(model_id,
                                                                       device='cpu',
                                                                       precision='fp32')
            token = open_clip.get_tokenizer(model_id)
        else:
            architecture = 'ViT-B-16' if name == 'clip_b16' else 'ViT-B-32-quickgelu' if name == 'metaclip_b32' else 'ViT-B-32'
            pretrained = 'openai' if name.startswith(
                'clip_') else 'laion2b_s34b_b79k' if name == 'openclip_b32' else 'metaclip_fullcc'
            # Explicit local checkpoint overrides the download tag.
            model, _, preprocess = open_clip.create_model_and_transforms(
                architecture,
                pretrained=None if checkpoint else pretrained,
                device='cpu',
                precision='fp32')
            if checkpoint:
                if checkpoint.suffix == '.safetensors':
                    from safetensors.torch import load_file
                    state = load_file(str(checkpoint), device='cpu')
                else:
                    # The pinned MetaCLIP file includes benign NumPy scalar metadata.
                    allowed = [(np.core.multiarray.scalar, 'numpy.core.multiarray.scalar'),
                               np.dtype,
                               type(np.dtype('float64')),
                               type(np.dtype('float32'))]
                    with torch.serialization.safe_globals(allowed):
                        state = torch.load(checkpoint,
                                           map_location='cpu',
                                           weights_only=True,
                                           mmap=True)
                    if 'state_dict' in state: state = state['state_dict']
                    state = {k.removeprefix('module.'): v for k, v in state.items()}
                model.float()
                model.load_state_dict(state, strict=True)
            token = open_clip.get_tokenizer(architecture)
        context = 77
        from open_clip.tokenizer import _tokenizer
        length = lambda x: [len(_tokenizer.encode(t)) + 2 for t in x]

    class ChunkTokenizer:
        context_length = context

        def token_lengths(self, texts):
            return length(texts)

    return model.cuda().eval().requires_grad_(False), token, preprocess, ChunkTokenizer()


def main(a):
    configure()
    a.output.mkdir(parents=True, exist_ok=True)
    p = plan()
    rows = records('full37', 'test_available')
    identity = dict(model=a.model,
                    checkpoint_sha256=sha(a.checkpoint) if a.checkpoint else None,
                    prompt=a.prompt,
                    regime=a.regime,
                    input_sha256=sha(
                        Path(__import__('os').environ['CROPVLM_RUN_DIR']) /
                        'data/full37_test_available.json'))
    if (a.output / 'identity.json').exists(): assert read(a.output / 'identity.json') == identity
    else: save(a.output / 'identity.json', identity)
    model, token, preprocess, chunk_token = load_baseline(a.model, a.checkpoint, a.longclip_root)

    def encode(kind, items):
        values = []
        with torch.inference_mode():
            for first in range(0, len(items), 32):
                subset = items[first:first + 32]
                if kind == 'image':
                    tensors = []
                    for row in subset:
                        if sha(row['path']) != row['file_sha256']:
                            raise ValueError('Source image changed')
                        with Image.open(row['path']) as im:
                            tensors.append(preprocess(im.convert('RGB')))
                    x = torch.stack(tensors).cuda()
                else:
                    x = token(subset).cuda()
                with torch.autocast('cuda', dtype=torch.float16):
                    raw = model.encode_image(x) if kind == 'image' else model.encode_text(x)
                values.append(F.normalize(raw.float(), dim=-1).cpu())
        return torch.cat(values)

    captions = [r['caption_dense'] for r in rows]
    chunks = chunk_captions(captions, chunk_token)
    flat = [s for group in chunks for s in group]
    offsets = np.cumsum([0] + list(map(len, chunks)))
    chunk_vectors = encode('text', flat)
    pooled = F.normalize(torch.stack(
        [chunk_vectors[offsets[i]:offsets[i + 1]].mean(0) for i in range(len(rows))]),
                         dim=-1)
    names = p['classes']
    strings = [
        'a farming photo of ' + c.replace('_', ' ') +
        '.' if a.prompt == 'farming' else phrase(c) if a.prompt == 'clear' else 'a photo of a ' +
        c.replace('_', ' ') + '.' for c in names
    ]
    result = summarize(rows, names, p['withheld_classes'], encode('image', rows),
                       encode('text', captions), pooled, encode('text', strings), a.regime)
    result.update(identity=identity, prompt_strings=strings, preprocess=str(preprocess))
    save(a.output / 'results.json', result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', choices=NAMES, required=True)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--longclip-root', type=Path)
    p.add_argument('--regime', choices=['disjoint', 'full37'], required=True)
    p.add_argument('--prompt', choices=['farming', 'clear', 'photo'], default='farming')
    p.add_argument('--output', type=Path, required=True)
    main(p.parse_args())
