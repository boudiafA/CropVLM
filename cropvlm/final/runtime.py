"""Portable run directories, native SigLIP loading, and atomic recovery records."""
import hashlib
import json
import os
from pathlib import Path
from datetime import datetime, timezone

REPO = Path(__file__).resolve().parents[2]
HERE = Path(os.environ.get('CROPVLM_RUN_DIR', REPO / 'outputs/final')).expanduser().resolve()


def utc():
    return datetime.now(timezone.utc).isoformat()


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(',', ':'),
                   allow_nan=False).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def save_torch(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with temporary.open('wb') as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def plan(check=True):
    p = read(HERE / 'protocol.json')
    if check:
        for path, digest in p['source_sha256'].items():
            q = Path(path)
            q = q if q.is_absolute() else REPO / q
            assert sha(q) == digest, ('Frozen dependency changed', path)
    return p


def records(regime, split):
    return read(HERE / f'data/{regime}_{split}.json')


def data_info():
    return read(HERE / 'data/manifest.json')


def check_completion(folder):
    path = Path(folder) / 'completion.json'
    if not path.exists(): return False
    done = read(path)
    assert done['status'] == 'complete'
    for name, digest in done.get('artifacts', {}).items():
        q = Path(name)
        q = q if q.is_absolute() else Path(folder) / q
        assert sha(q) == digest, ('Completed artifact changed', q)
    return done


class Tokenizer:
    context_length = 16

    def __init__(self, value):
        self.value = value

    def token_lengths(self, texts):
        cleaned = [self.value.clean_fn(t) for t in texts]
        return [
            len(ids) for ids in self.value.tokenizer(cleaned,
                                                     add_special_tokens=True,
                                                     truncation=False,
                                                     padding=False,
                                                     return_attention_mask=False)['input_ids']
        ]

    def __call__(self, texts, truncate=True, context_length=None):
        if isinstance(texts, str): texts = [texts]
        if context_length is not None and context_length != 16:
            raise ValueError('Native SigLIP context is 16')
        if not truncate and any(n > 16 for n in self.token_lengths(texts)):
            raise ValueError('Prompt exceeds native context')
        return self.value(texts, context_length=16)


class Native:

    def metadata(self, name='siglip'):
        checkpoint = Path(os.environ['CROPVLM_BASE_CHECKPOINT']).expanduser().resolve()
        digest = sha(checkpoint)
        expected = '19d5c4b9a50a301af4de8e51383abf4c8b0315196969efd646a3e51c1f929ffd'
        if digest != expected:
            raise ValueError('Expected the recorded official CFM SigLIP initialization: ' +
                             expected)
        return dict(checkpoint=str(checkpoint),
                    checkpoint_sha256=digest,
                    architecture='ViT-SO400M-14-SigLIP',
                    context_length=16)

    def tokenizer(self, name='siglip'):
        from open_clip.tokenizer import HFTokenizer
        binding = read(REPO / 'reproducibility/tokenizer.json')
        path = os.environ.get('CROPVLM_TOKENIZER')
        if path is None:
            from huggingface_hub import snapshot_download
            path = snapshot_download(binding['repository'],
                                     revision=binding['revision'],
                                     allow_patterns=list(binding['files']))
        path = Path(path).expanduser()
        for name, digest in binding['files'].items():
            if sha(path / name) != digest:
                raise ValueError('Native tokenizer file differs: ' + name)
        return Tokenizer(HFTokenizer(str(path), context_length=16, clean='canonicalize'))

    def construct(self):
        import open_clip
        config = open_clip.get_pretrained_cfg('ViT-SO400M-14-SigLIP', 'webli')
        model, _, preprocess = open_clip.create_model_and_transforms(
            'ViT-SO400M-14-SigLIP',
            pretrained=None,
            device='cpu',
            precision='fp32',
            image_mean=config['mean'],
            image_std=config['std'],
            image_interpolation=config['interpolation'],
            image_resize_mode=config['resize_mode'])
        return model.float(), self.tokenizer(), preprocess

    def load(self, name='siglip', device='cpu'):
        import torch
        p = self.metadata()
        model, token, preprocess = self.construct()
        state = torch.load(p['checkpoint'], map_location='cpu', weights_only=True, mmap=True)
        model.load_state_dict(state, strict=True)
        assert all(torch.equal(v, state[k].to(v.dtype)) for k, v in model.state_dict().items())
        assert model.context_length == 16
        return model.to(device).eval().requires_grad_(False), token, preprocess, p


def native():
    return Native()
