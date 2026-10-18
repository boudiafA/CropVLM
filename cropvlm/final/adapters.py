"""Native SigLIP, Q/V LoRA in both towers and attention pooling, lossless exports."""
import math
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn.utils import parametrize
from .runtime import native, sha, read, save_torch, canonical


class SliceLoRA(nn.Module):

    def __init__(self, weight, spans, rank=8, alpha=16):
        super().__init__()
        self.spans = tuple(spans)
        self.rank = rank
        self.alpha = alpha
        for i, (start, stop) in enumerate(self.spans):
            self.register_parameter(f'A{i}', nn.Parameter(weight.new_empty(rank, weight.shape[1])))
            self.register_parameter(f'B{i}', nn.Parameter(weight.new_zeros(stop - start, rank)))
            nn.init.kaiming_uniform_(getattr(self, f'A{i}'), a=math.sqrt(5))

    def forward(self, weight):
        pieces = []
        cursor = 0
        for i, (start, stop) in enumerate(self.spans):
            if start > cursor: pieces.append(weight[cursor:start])
            # Keep adapter composition identical in training, inference and FP32 exports.
            with torch.autocast(weight.device.type, enabled=False):
                delta = (getattr(self, f'B{i}').float() @ getattr(self, f'A{i}').float()) * (
                    self.alpha / self.rank)
            pieces.append(weight[start:stop] + delta.to(weight.dtype))
            cursor = stop
        if cursor < len(weight): pieces.append(weight[cursor:])
        return torch.cat(pieces)


def inject(model, rank=8, alpha=16):
    targets = []
    for name, value in model.named_modules():
        if name.startswith('visual.trunk.blocks.') and name.endswith('.attn.qkv'):
            width = value.weight.shape[1]
            assert value.weight.shape == (3 * width, width)
            targets.append((name, value, 'weight', [(0, width), (2 * width, 3 * width)]))
        elif name.startswith('text.transformer.resblocks.') and isinstance(
                value, nn.MultiheadAttention):
            width = value.embed_dim
            assert value.in_proj_weight.shape == (3 * width, width)
            targets.append((name, value, 'in_proj_weight', [(0, width), (2 * width, 3 * width)]))
        elif name == 'visual.trunk.attn_pool.q':
            targets.append((name, value, 'weight', [(0, value.weight.shape[0])]))
        elif name == 'visual.trunk.attn_pool.kv':
            width = value.weight.shape[1]
            assert value.weight.shape == (2 * width, width)
            targets.append((name, value, 'weight', [(width, 2 * width)]))
    assert len(targets) == 56, ('Unexpected native SigLIP attention layout', len(targets))
    assert sum(name.startswith('text.') for name, *_ in targets) == 27
    assert not any(parametrize.is_parametrized(m, key) for _, m, key, _ in targets)
    model.requires_grad_(False)
    for _, value, key, spans in targets:
        parametrize.register_parametrization(value, key,
                                             SliceLoRA(getattr(value, key), spans, rank, alpha))
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2_027_520
    return [dict(name=n, weight=k, spans=s) for n, _, k, s in targets]


def adapter_state(model):
    return {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}


def restore_adapters(model, state):
    selected = {name: p for name, p in model.named_parameters() if p.requires_grad}
    assert selected.keys() == state.keys()
    with torch.no_grad():
        for key, value in state.items():
            selected[key].copy_(value)


def merged_state(model):
    # Build CPU tensors without removing adapters from the live training model.
    result = {}
    for name, value in model.state_dict().items():
        if '.parametrizations.' not in name: result[name] = value.detach().cpu()
    with torch.no_grad():
        for name, layer in model.named_modules():
            if hasattr(layer, 'parametrizations'):
                for key in layer.parametrizations:
                    result[name + '.' + key] = getattr(layer, key).detach().float().cpu()
    return result


def load(checkpoint=None, device='cpu'):
    if checkpoint is None:
        model, token, preprocess, provenance = native().load('siglip', device='cpu')
    else:
        model, token, preprocess = native().construct()
        provenance = dict(architecture='ViT-SO400M-14-SigLIP', context_length=16)
    if checkpoint is not None:
        state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
        assert state['kind'] == 'native_siglip_merged'
        model.load_state_dict(state['model'], strict=True)
        provenance.update(adapted_checkpoint_sha256=sha(checkpoint), adaptation=state['metadata'])
        del state
    return model.to(device).eval().requires_grad_(False), token, preprocess, provenance


def setup_training(model, kind, rank=8, alpha=16):
    assert kind in ('full', 'lora')
    targets = inject(model, rank, alpha) if kind == 'lora' else []
    if kind == 'full':
        model.requires_grad_(True)
        model.logit_scale.requires_grad_(False)
        model.logit_bias.requires_grad_(False)
    model.eval()  # Native architecture has no stochastic dropout; identical cache/replay behavior.
    return targets


def configure(device_budget=None, training=False):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if training:
        # MHA no-grad fastpath differs from grad-enabled replay; use the same path for both.
        torch.backends.mha.set_fastpath_enabled(False)
        assert torch.cuda.is_bf16_supported(), 'BF16 training requires supported CUDA device'
    if device_budget:
        torch.cuda.set_per_process_memory_fraction(
            min(.95, device_budget / torch.cuda.get_device_properties(0).total_memory))


def images_to_gpu(pixels):
    # Same operation order as native ToTensor and Normalize(mean=.5,std=.5).
    return pixels.cuda(non_blocking=True).permute(
        0, 3, 1, 2).contiguous().float().div_(255).sub_(.5).div_(.5)
