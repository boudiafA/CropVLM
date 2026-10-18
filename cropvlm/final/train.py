"""Matched SigLIP strategies with global gradient caching and atomic exact resume."""
import argparse
import hashlib
import math
import os
import random
import time
import numpy as np
import torch
from .runtime import *
from .adapters import load, configure, setup_training, adapter_state, restore_adapters, merged_state, images_to_gpu
from .objective import gradient_cache
from .features import validation


def frozen_digest(model):
    h = hashlib.sha256()
    for name, value in model.named_parameters():
        if not value.requires_grad:
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def lr_at(step, updates, peak, floor, warmup):
    if step < warmup: return peak * (step + 1) / warmup
    progress = min(1., (step - warmup) / max(1, updates - warmup - 1))
    return floor + .5 * (peak - floor) * (1 + math.cos(math.pi * progress))


def save_resume(folder, model, optimizer, step, metadata, validations, frozen_hash):
    # Save directly from GPU tensors; torch serializes one storage at a time.
    payload = dict(model=model.state_dict() if metadata['kind'] == 'full' else adapter_state(model),
                   optimizer=optimizer.state_dict(),
                   step=step,
                   metadata=metadata,
                   validations=validations,
                   frozen_hash=frozen_hash,
                   torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all(),
                   numpy_rng=np.random.get_state(),
                   python_rng=random.getstate())
    path = folder / 'resume.pt'
    previous = folder / 'resume.previous.pt'
    if path.exists():
        # Hard link retains the last committed inode without copying gigabytes.
        temporary = folder / 'resume.previous.pending'
        if temporary.exists(): temporary.unlink()
        os.link(path, temporary)
        temporary.replace(previous)
    save_torch(path, payload)
    save(
        folder / 'resume.json',
        dict(step=step,
             path=str(path),
             sha256=sha(path),
             metadata_sha256=canonical(metadata),
             utc=utc()))


def load_resume(folder, expected):
    path = folder / 'resume.pt'
    if not path.exists(): return None
    info = read(folder / 'resume.json') if (folder / 'resume.json').exists() else None
    # An atomic tensor rename may precede its sidecar if interrupted. Validate the
    # embedded metadata in either case, then regenerate the sidecar after load.
    state = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    assert state['metadata'] == expected, 'Resume protocol or initialization mismatch'
    assert 0 <= state['step'] <= expected['updates']
    if info and info['step'] == state['step']: assert sha(path) == info['sha256']
    return state


def initialization(p, regime, arm, phase):
    if arm == 'staged' and phase == 'lora':
        record = read(HERE / f'runs/{regime}/staged/full/epoch{p["stage_epochs"]:03d}.json')
        assert sha(record['path']) == record['sha256']
        assert record['metadata']['kind'] == 'full' and record['epoch'] == p['stage_epochs']
        return record['path'], record['sha256']
    return None, p['native']['checkpoint_sha256']


def main(regime, arm, phase, until_epoch, output=None, pilot_updates=0, stop_after=0):
    p = plan()
    assert arm == 'staged' or phase == 'lora'
    cfg = p['training']
    epochs = p['total_epochs'] if arm == 'direct' else p['stage_epochs']
    assert 0 < until_epoch <= epochs
    folder = Path(output) if output else HERE / f'runs/{regime}/{arm}/{phase}'
    folder.mkdir(parents=True, exist_ok=True)
    kind = 'full' if phase == 'full' else 'lora'
    init, init_sha = initialization(p, regime, arm, phase)
    selected = records(regime, 'train')
    count = len(selected)
    batch_size = cfg['batch_size']
    steps_per_epoch = count // batch_size
    updates = pilot_updates or epochs * steps_per_epoch
    epoch_offset = p['stage_epochs'] if arm == 'staged' and phase == 'lora' else 0
    metadata = dict(regime=regime,
                    arm=arm,
                    phase=phase,
                    kind=kind,
                    seed=p['seed'],
                    epochs=epochs,
                    updates=updates,
                    steps_per_epoch=steps_per_epoch,
                    global_epoch_offset=epoch_offset,
                    initialization=init,
                    initialization_sha256=init_sha,
                    protocol_sha256=sha(HERE / 'protocol.json'),
                    pilot=bool(pilot_updates),
                    training=cfg)
    teacher_folder = HERE / f'teacher/{regime}'
    assert check_completion(teacher_folder), 'Teacher features must finish first'
    tdata = torch.load(teacher_folder / 'text_data.pt', map_location='cpu', weights_only=True)
    teacher_image = np.load(teacher_folder / 'image.npy', mmap_mode='r')
    teacher_text = np.load(teacher_folder / 'text.npy', mmap_mode='r')
    pixels = np.load(HERE / 'data/train_images.npy', mmap_mode='r')
    ids = np.array([r['cache_index'] for r in selected], np.int64)
    classes = p['regimes'][regime]['classes']
    labels = torch.tensor([classes.index(r['class']) for r in selected])
    assert teacher_image.shape == (count, 1152)
    torch.manual_seed(p['seed'])
    np.random.seed(p['seed'])
    random.seed(p['seed'])
    configure(int(os.environ['NOVELTY_CUDA_BUDGET_BYTES']), training=True)
    model, _, _, _ = load(init, device='cuda')
    targets = setup_training(model, kind, cfg['rank'], cfg['alpha'])
    parameters = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(parameters,
                                  lr=cfg['lr'][kind],
                                  betas=(.9, .98),
                                  eps=1e-6,
                                  weight_decay=cfg['weight_decay'],
                                  foreach=False)
    state = load_resume(folder, metadata)
    validations = {}
    step = 0
    if state is not None:
        if kind == 'full': model.load_state_dict(state['model'], strict=True)
        else: restore_adapters(model, state['model'])
        optimizer.load_state_dict(state['optimizer'])
        step = state['step']
        validations = state['validations']
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state_all(state['cuda_rng'])
        np.random.set_state(state['numpy_rng'])
        random.setstate(state['python_rng'])
        frozen_hash = state['frozen_hash']
        del state
        assert frozen_digest(model) == frozen_hash
    else:
        frozen_hash = frozen_digest(model)
        save(
            folder / 'run.json',
            dict(metadata=metadata,
                 adapter_targets=targets,
                 trainable_parameters=sum(v.numel() for v in parameters),
                 frozen_sha256=frozen_hash))
    history = folder / 'loss.jsonl'
    if history.exists():
        kept = [
            line for line in history.read_text().splitlines()
            if __import__('json').loads(line)['step'] <= step
        ]
        history.write_text('\n'.join(kept) + ('\n' if kept else ''))
    target = min(updates, stop_after if stop_after else until_epoch * steps_per_epoch)
    class_tokens = tdata['class_tokens'].cuda()
    teacher_classes = tdata['class_features'].cuda()
    offsets = tdata['offsets']
    tokens_all = tdata['tokens']
    began = time.monotonic()
    initial_step = step
    loss_rows = []

    def heartbeat(kind, done, total):
        save(
            folder / 'status.json',
            dict(status='validating',
                 step=step,
                 kind=kind,
                 completed=done,
                 requested=total,
                 updated_utc=utc()))

    def export(epoch):
        name = f'epoch{epoch:03d}'
        path = folder / (name + '.pt')
        # Always regenerate an export after a replay from an earlier committed state.
        save_torch(
            path,
            dict(kind='native_siglip_merged',
                 model=merged_state(model),
                 metadata=dict(metadata, step=step, epoch=epoch)))
        record = dict(path=str(path),
                      sha256=sha(path),
                      epoch=epoch,
                      global_epoch=epoch + epoch_offset,
                      step=step,
                      metadata=metadata)
        save(folder / (name + '.json'), record)
        return record

    while step < target:
        epoch, position = divmod(step, steps_per_epoch)
        global_epoch = epoch + epoch_offset
        order = torch.randperm(count,
                               generator=torch.Generator().manual_seed(p['seed'] +
                                                                       global_epoch)).numpy()
        index = order[position * batch_size:(position + 1) * batch_size]
        chunk = offsets[index] + ((torch.from_numpy(index) * 104729 + p['seed'] + global_epoch) %
                                  (offsets[index + 1] - offsets[index]))
        x = images_to_gpu(torch.from_numpy(np.array(pixels[ids[index]], copy=True)))
        caption_tokens = tokens_all[chunk].cuda()
        teacher = dict(image=torch.from_numpy(np.array(teacher_image[index], copy=True)).cuda(),
                       text=torch.from_numpy(np.array(teacher_text[chunk.numpy()],
                                                      copy=True)).cuda(),
                       classes=teacher_classes)
        optimizer.zero_grad(set_to_none=True)
        rate = lr_at(step, updates, cfg['lr'][kind], cfg['lr'][kind] / 10, cfg['warmup_updates'])
        for group in optimizer.param_groups:
            group['lr'] = rate
        tick = time.monotonic()
        loss_row = gradient_cache(model,
                                  x,
                                  caption_tokens,
                                  class_tokens,
                                  teacher,
                                  labels[index].cuda(),
                                  cfg['micro_batch'],
                                  cfg['weights'],
                                  check_replay=pilot_updates > 0 or step == 0)
        norm = torch.nn.utils.clip_grad_norm_(parameters,
                                              cfg['clip_norm'],
                                              error_if_nonfinite=True,
                                              foreach=False)
        optimizer.step()
        step += 1
        torch.cuda.synchronize()
        loss_row.update(step=step,
                        epoch=epoch + 1,
                        global_epoch=global_epoch + 1,
                        lr=rate,
                        gradient_norm=float(norm),
                        seconds=time.monotonic() - tick)
        loss_rows.append(loss_row)
        with (folder / 'loss.jsonl').open('a') as f:
            f.write(__import__('json').dumps(loss_row) + '\n')
        save(
            folder / 'status.json',
            dict(status='training',
                 step=step,
                 updates=updates,
                 target=target,
                 epoch=epoch + 1,
                 global_epoch=global_epoch + 1,
                 seconds=time.monotonic() - began,
                 current_attempt_initial_step=initial_step,
                 latest=loss_row,
                 peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                 updated_utc=utc()))
        if step % 10 == 0 or pilot_updates:
            print(regime, arm, phase, step, updates, loss_row, flush=True)
        end_epoch = step % steps_per_epoch == 0
        if end_epoch and not pilot_updates:
            ep = step // steps_per_epoch
            optimizer.zero_grad(set_to_none=True)
            validations[str(ep)] = validation(model, regime, heartbeat)
            save(folder / 'validation.json', validations)
            if ep in p['endpoints'][arm][phase]: export(ep)
        if step % cfg['checkpoint_every'] == 0 or end_epoch or step == target:
            save(folder / 'status.json',
                 dict(status='checkpointing', step=step, updates=updates, updated_utc=utc()))
            save_resume(folder, model, optimizer, step, metadata, validations, frozen_hash)
        del x, caption_tokens, teacher
    assert frozen_digest(model) == frozen_hash, 'Frozen parameters changed'
    result = dict(status='complete' if step == updates else 'checkpoint_ready',
                  step=step,
                  updates=updates,
                  metadata=metadata,
                  frozen_parameters_unchanged=True,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                  seconds=time.monotonic() - began,
                  initial_step=initial_step,
                  validations=validations,
                  completed_utc=utc())
    save(folder / 'summary.json', result)
    save(folder / 'status.json', result)
    if step == updates:
        save(
            folder / 'completion.json',
            dict(status='complete',
                 metadata=metadata,
                 artifacts={
                     'summary.json': sha(folder / 'summary.json'),
                     'resume.json': sha(folder / 'resume.json')
                 },
                 completed_utc=utc()))
    print('TRAIN EXIT',
          regime,
          arm,
          phase,
          step,
          updates,
          'peak',
          result['peak_reserved_bytes'],
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--regime', choices=['disjoint', 'full37'], required=True)
    parser.add_argument('--arm', choices=['direct', 'staged'], required=True)
    parser.add_argument('--phase', choices=['full', 'lora'], required=True)
    parser.add_argument('--until-epoch', type=int, required=True)
    parser.add_argument('--output')
    parser.add_argument('--pilot-updates', type=int, default=0)
    parser.add_argument('--stop-after', type=int, default=0)
    a = parser.parse_args()
    main(a.regime, a.arm, a.phase, a.until_epoch, a.output, a.pilot_updates, a.stop_after)
