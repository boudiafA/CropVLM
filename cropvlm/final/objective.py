"""Native sigmoid pairs, class supervision and original-SigLIP preservation."""
import torch
import torch.nn.functional as F
from torch.nn.utils import parametrize


def positive_pairs(tokens):
    # Identical text cannot be a positive for one paired image and a negative for its duplicate.
    _, groups = torch.unique(tokens, dim=0, return_inverse=True)
    return groups[:, None] == groups[None, :]


def relation_kl(student, teacher, temperature=2.):
    return F.kl_div(F.log_softmax(student / temperature, -1),
                    F.softmax(teacher / temperature, -1),
                    reduction='batchmean') * temperature**2


def loss(image, text, classes, teacher, labels, tokens, scale, bias, weights):
    logits = scale * image @ text.T + bias
    signs = positive_pairs(tokens).to(logits.dtype).mul(2).sub(1)
    caption = -F.logsigmoid(signs * logits).sum() / len(image)
    class_logits = scale * image @ classes.T
    classification = F.cross_entropy(class_logits, labels)
    image_preservation = (1 - (image * teacher['image']).sum(-1)).mean()
    text_preservation = (1 - (text * teacher['text']).sum(-1)).mean()
    class_preservation = (1 - (classes * teacher['classes']).sum(-1)).mean()
    relationships = .5 * (
        relation_kl(class_logits, scale * teacher['image'] @ teacher['classes'].T) +
        relation_kl(scale * image @ text.T, scale * teacher['image'] @ teacher['text'].T))
    parts = dict(caption=caption,
                 classification=classification,
                 image_preservation=image_preservation,
                 text_preservation=text_preservation,
                 class_preservation=class_preservation,
                 relationships=relationships)
    total = sum(weights[k] * value for k, value in parts.items())
    return total, parts


def encode(model, kind, inputs, dtype=torch.bfloat16):
    with parametrize.cached(), torch.autocast('cuda', dtype=dtype):
        value = model.encode_image(inputs) if kind == 'image' else model.encode_text(inputs)
        return F.normalize(value.float(), dim=-1)


def gradient_cache(model,
                   images,
                   tokens,
                   class_tokens,
                   teacher,
                   labels,
                   micro_batch,
                   weights,
                   check_replay=False):
    """Exact global-pair loss gradients through microbatches, not gradient accumulation's smaller negative pools."""
    cached = {}
    collections = {'image': images, 'text': tokens, 'classes': class_tokens}
    with torch.no_grad():
        for kind, inputs in collections.items():
            cached[kind] = torch.cat([
                encode(model, 'image' if kind == 'image' else 'text', inputs[s:s + micro_batch])
                for s in range(0, len(inputs), micro_batch)
            ])
    leaves = {k: value.detach().requires_grad_(True) for k, value in cached.items()}
    total, parts = loss(leaves['image'], leaves['text'], leaves['classes'], teacher, labels, tokens,
                        model.logit_scale.exp().detach(), model.logit_bias.detach(), weights)
    assert torch.isfinite(total), 'Nonfinite objective'
    total.backward()
    max_difference = 0.
    for kind, inputs in collections.items():
        gradient = leaves[kind].grad.detach()
        assert torch.isfinite(gradient).all(), ('Nonfinite representation gradient', kind)
        for start in range(0, len(inputs), micro_batch):
            with parametrize.cached():
                value = encode(model, 'image' if kind == 'image' else 'text',
                               inputs[start:start + micro_batch])
                if check_replay:
                    difference = (value.detach() -
                                  cached[kind][start:start + micro_batch]).abs().max().item()
                    max_difference = max(max_difference, difference)
                    assert difference < 2e-5, ('Representation replay mismatch', kind, difference)
                (value * gradient[start:start + micro_batch]).sum().backward()
    return {
        **{
            key: float(value.detach())
            for key, value in parts.items()
        }, 'loss': float(total.detach()),
        'maximum_replay_difference': max_difference
    }
