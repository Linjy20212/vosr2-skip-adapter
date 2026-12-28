import os
os.environ.setdefault('TORCH_COMPILE_DISABLE', '1')
import argparse
import json
from pathlib import Path
import math
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from PIL import Image

from data import Pairs, ManifestPairs
from network import load_models

B13_REPO = '/home/l50064673/VOSR-main'
DISTS_WEIGHT = 0.01


def arguments(argv=None):
    p = argparse.ArgumentParser(description='VOSR2 SkipAdapter training')
    p.add_argument('--mode', required=True, choices=['adapter', 'decoder'])
    p.add_argument('--repo', default='../VOSR')
    p.add_argument('--weights')
    p.add_argument('--dino-repo')
    p.add_argument('--gt')
    source = p.add_mutually_exclusive_group()
    source.add_argument('--lq')
    source.add_argument('--synthetic-scale', type=int)
    p.add_argument('--manifest')
    p.add_argument('--val-manifest')
    p.add_argument('--lq-suffix', default='')
    p.add_argument('--val-gt')
    p.add_argument('--val-lq')
    p.add_argument('--crop', type=int, default=512)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--decoder-lr', type=float, default=1e-5)
    p.add_argument('--precision', choices=['fp32', 'bf16'], default='bf16')
    p.add_argument('--device', default='cuda')
    p.add_argument('--no-checkpoint', action='store_true')
    p.add_argument('--out', default='runs')
    p.add_argument('--resume')
    p.add_argument('--init-from')
    p.add_argument('--log-every', type=int, default=10)
    p.add_argument('--limit-batches', type=int, default=0)
    p.add_argument('--save-every', type=int, default=0)
    p.add_argument('--keep-n', type=int, default=3)
    p.add_argument('--max-steps', type=int, default=0)
    p.add_argument('--check-data', action='store_true')
    a = p.parse_args(argv)
    if min(a.batch, a.epochs, a.lr, a.decoder_lr, a.log_every) <= 0 or min(a.workers, a.limit_batches, a.save_every, a.keep_n, a.max_steps) < 0:
        p.error('请检查 batch、epochs、学习率、workers、log-every、limit-batches、save-every、keep-n 和 max-steps')
    if a.resume and a.init_from:
        p.error('--resume 与 --init-from 互斥')
    if a.val_lq and not a.val_gt:
        p.error('val-lq 需要 val-gt')
    if a.val_gt and not a.val_lq and not a.synthetic_scale:
        p.error('配对验证集需要同时提供 val-gt 和 val-lq')
    if a.manifest:
        if a.gt or a.lq or a.synthetic_scale:
            p.error('--manifest 与 --gt/--lq/--synthetic-scale 互斥')
        if a.val_gt or a.val_lq:
            p.error('--val-manifest 与 --val-gt/--val-lq 互斥')
    elif not a.gt or bool(a.lq) == bool(a.synthetic_scale):
        p.error('需要 --gt 配合 --lq 或 --synthetic-scale，或使用 --manifest')
    return a


def seed_for(seed, epoch, batch):
    return (seed + 1000000007 * epoch + batch) % (2**63 - 1)


def loader(ds, a, epoch):
    ds.epoch = epoch
    return DataLoader(ds, batch_size=a.batch if ds.train else 1, shuffle=ds.train,
                      num_workers=a.workers, pin_memory=a.device.startswith('cuda'),
                      generator=torch.Generator().manual_seed(a.seed + epoch))


def predict(model, lq, a, seed):
    b, _, h, w = lq.shape
    gen = torch.Generator(device=lq.device).manual_seed(seed)
    noise = torch.randn(b, 16, h // 8, w // 8, device=lq.device, generator=gen)
    with torch.autocast(lq.device.type, dtype=torch.bfloat16, enabled=a.precision == 'bf16'):
        return model(lq, noise)


def mse(pred, gt):
    return F.mse_loss((pred.float() + 1) * .5, (gt.float() + 1) * .5)


def preview(lq, pred, gt, path):
    strip = torch.cat([lq[0], pred[0], gt[0]], dim=2).permute(1, 2, 0)
    arr = ((strip.detach().cpu() + 1) * 127.5).round().clamp(0, 255).byte().numpy()
    Image.fromarray(arr).save(path)


@torch.no_grad()
def validate(model, ds, a, path):
    model.eval()
    total = 0.
    for i, batch in enumerate(loader(ds, a, 0)):
        lq, gt = batch[0].to(a.device), batch[1].to(a.device)
        pred = predict(model, lq, a, seed_for(a.seed, 0, i))
        total += mse(pred, gt).item()
        if i == 0:
            preview(lq, pred, gt, path)
    score = total / len(ds)
    if not math.isfinite(score):
        raise FloatingPointError('验证 MSE 非有限值')
    return {'mse': score, 'psnr_db': -10 * math.log10(max(score, 1e-15)), 'n': len(ds)}


def clone_state(state):
    return {g: {k: v.detach().clone() for k, v in sd.items()} for g, sd in state.items()}


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = clone_state(model.export())

    def update(self, model, step):
        d = min(self.decay, (1 + step) / (10 + step))
        with torch.no_grad():
            cur = model.export()
            for g, sd in cur.items():
                dst = self.shadow[g]
                for k, v in sd.items():
                    if v.is_floating_point():
                        dst[k].mul_(d).add_(v.detach().float(), alpha=1 - d)
                    else:
                        dst[k].copy_(v)
        return d

    def export(self):
        return clone_state(self.shadow)

    def restore(self, state):
        if set(state) != set(self.shadow):
            raise ValueError('EMA 状态与实验模式不符')
        out = {}
        for g, sd in state.items():
            device = next(iter(self.shadow[g].values())).device
            out[g] = {k: (v.detach().to(device=device, dtype=torch.float32)
                          if v.is_floating_point() else v.detach().clone())
                      for k, v in sd.items()}
        self.shadow = out


def save_atomic(payload, path):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    tmp.replace(path)


def read_ckpt(path, a):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['mode'] != a.mode:
        raise ValueError(f"该权重属于 --mode {ck['mode']}")
    return ck


def fit(model, train, val, a, out):
    groups = [dict(params=model.adapters.parameters(), lr=a.lr)]
    if model.tune_decoder:
        groups.append(dict(params=model.vae.decoder.parameters(), lr=a.decoder_lr))
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    params = [p for p in model.parameters() if p.requires_grad]
    ema = EMA(model)
    if B13_REPO not in sys.path:
        sys.path.insert(0, B13_REPO)
    from L2P_VOSR.losses.dists_strict import DISTSStrict
    dists_fn = DISTSStrict(a.device).eval()
    for p in dists_fn.parameters():
        p.requires_grad_(False)
    print('Trainable parameters:', sum(p.numel() for p in params), flush=True)
    print('Loss: mse + 0.01 * DISTS', flush=True)
    start, step, best, best_ema = 0, 0, float('inf'), float('inf')
    if a.resume:
        ck = read_ckpt(a.resume, a)
        for k in ('seed', 'batch', 'crop', 'lr', 'decoder_lr', 'precision', 'limit_batches',
                  'gt', 'lq', 'lq_suffix', 'synthetic_scale', 'val_gt', 'val_lq',
                  'manifest', 'val_manifest'):
            if ck['config'].get(k) != vars(a)[k]:
                raise ValueError(f'续训时请保持 {k}={ck["config"].get(k)}')
        model.restore(ck['model'])
        if 'ema_model' not in ck:
            raise ValueError('续训 checkpoint 缺少 EMA 状态')
        ema.restore(ck['ema_model'])
        opt.load_state_dict(ck['optimizer'])
        start, step, best, best_ema = ck['epoch'], ck['step'], ck['best'], ck.get('best_ema', float('inf'))
        del ck
    if a.max_steps <= 0 and a.epochs <= start:
        raise ValueError('epochs 需大于已完成的轮数')
    (out / 'config.json').write_text(json.dumps(vars(a), indent=2, ensure_ascii=False), encoding='utf-8')
    epoch = start
    while True:
        epoch += 1
        if a.max_steps <= 0 and epoch > a.epochs:
            break
        if a.max_steps > 0 and step >= a.max_steps:
            break
        model.train()
        total = seen = 0
        sum_loss = sum_dists = 0.0
        for i, batch in enumerate(loader(train, a, epoch)):
            lq, gt = batch[0].to(a.device), batch[1].to(a.device)
            opt.zero_grad(set_to_none=True)
            pred = predict(model, lq, a, seed_for(a.seed, epoch, i))
            loss_mse = mse(pred, gt)
            with torch.autocast(lq.device.type, dtype=torch.bfloat16, enabled=a.precision == 'bf16'):
                loss_dists = dists_fn(
                    (pred.float() * 0.5 + 0.5).clamp(0, 1),
                    (gt.float() * 0.5 + 0.5)).mean()
            loss = loss_mse + DISTS_WEIGHT * loss_dists
            if not torch.isfinite(loss) or not torch.isfinite(loss_mse):
                raise FloatingPointError(f'Loss 非有限值 epoch={epoch}, batch={i}')
            loss.backward()
            if i == 0 and epoch == 1:
                if any(m.res.weight.grad is None or m.res.weight.grad.abs().max().item() == 0
                       for m in model.adapters):
                    raise RuntimeError('首步有 adapter 梯度缺失或全零，请检查数据和权重')
                if model.tune_decoder:
                    for mod in (model.vae.decoder.conv_in, model.vae.decoder.conv_out):
                        if mod.weight.grad is None or mod.weight.grad.abs().max().item() == 0:
                            raise RuntimeError('首步有 decoder 模块梯度缺失或全零，请检查数据和权重')
                preview(lq, pred, gt, out / 'initial.png')
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            step += 1
            ema_decay = ema.update(model, step)
            if a.save_every and step % a.save_every == 0:
                normal_export = model.export()
                ema_export = ema.export()
                payload = dict(mode=a.mode, config=vars(a), epoch=epoch, step=step,
                               best=best, best_ema=best_ema,
                               model=normal_export, ema_model=ema_export, optimizer=opt.state_dict())
                ema_payload = dict(mode=a.mode, config=vars(a), epoch=epoch, step=step,
                                   best=best, best_ema=best_ema, model=ema_export)
                save_atomic(payload, out / f'step_{step:06d}.pt')
                save_atomic(ema_payload, out / f'ema_step_{step:06d}.pt')
                if a.keep_n > 0:
                    steps = sorted(int(p.stem.split('_')[1]) for p in out.glob('step_*.pt')
                                   if p.stem[5:].isdigit())
                    for old_step in steps[:-a.keep_n]:
                        for name in (f'step_{old_step:06d}.pt', f'ema_step_{old_step:06d}.pt'):
                            fp = out / name
                            if fp.exists():
                                fp.unlink()
                print(f'[ckpt] step={step} saved (keep_n={a.keep_n})', flush=True)
            total += loss_mse.item() * len(lq)
            sum_loss += loss.item() * len(lq)
            sum_dists += loss_dists.item() * len(lq)
            seen += len(lq)
            if i == 0 or step % a.log_every == 0:
                print(f'{a.mode} epoch={epoch} step={step} mse={loss_mse.item():.7f} '
                      f'loss={loss.item():.5f} dists={loss_dists.item():.5f} '
                      f'grad={norm.item():.5g}', flush=True)
            if a.limit_batches and i + 1 >= a.limit_batches:
                break
            if a.max_steps and step >= a.max_steps:
                break
        row = {'epoch': epoch, 'step': step, 'train_mse': total / seen,
               'train_loss': sum_loss / seen, 'dists': sum_dists / seen, 'ema_decay': ema_decay}
        improved_ema = False
        if val is not None:
            normal_state = clone_state(model.export())
            row['val'] = validate(model, val, a, out / f'val_{epoch:04d}.png')
            model.restore(ema.export())
            row['val_ema'] = validate(model, val, a, out / f'val_{epoch:04d}_ema.png')
            model.restore(normal_state)
        value = row['val']['mse'] if val is not None else row['train_mse']
        improved = value < best
        best = min(value, best)
        if val is not None:
            ema_value = row['val_ema']['mse']
            improved_ema = ema_value < best_ema
            best_ema = min(ema_value, best_ema)
        normal_export = model.export()
        ema_export = ema.export()
        payload = dict(mode=a.mode, config=vars(a), epoch=epoch, step=step,
                       best=best, best_ema=best_ema,
                       model=normal_export, ema_model=ema_export, optimizer=opt.state_dict())
        ema_payload = dict(payload, model=ema_export)
        save_atomic(payload, out / 'last.pt')
        save_atomic(ema_payload, out / 'ema_last.pt')
        if improved:
            save_atomic(payload, out / 'best.pt')
        if improved_ema:
            save_atomic(ema_payload, out / 'ema_best.pt')
        with (out / 'metrics.jsonl').open('a', encoding='utf-8') as f:
            print(json.dumps(row), file=f)
        print(row, flush=True)
        if a.max_steps > 0 and step >= a.max_steps:
            break


def main(a):
    if a.manifest:
        ds = ManifestPairs(a.manifest, a.crop, a.seed, True)
        val = ManifestPairs(a.val_manifest, a.crop, a.seed, False) if a.val_manifest else None
    else:
        ds = Pairs(a.gt, a.lq, a.synthetic_scale, a.crop, a.seed, True, a.lq_suffix)
        val = None
        if a.val_gt:
            val = Pairs(a.val_gt, a.val_lq, None if a.val_lq else a.synthetic_scale,
                        a.crop, a.seed, False, a.lq_suffix)
    for name, data in [('input', ds), ('validation', val)]:
        if data is not None:
            if a.check_data:
                for i in range(len(data)):
                    data[i]
            else:
                data[0]
            print(name, len(data), 'images')
    if a.check_data:
        return
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('没有检测到 CUDA。数据检查可直接用 --check-data')
    if a.precision == 'bf16' and a.device.startswith('cuda') and not torch.cuda.is_bf16_supported():
        raise ValueError('当前 GPU 不支持 bf16，请改用 --precision fp32')
    out = Path(a.out) / a.mode
    if (out / 'last.pt').exists():
        if not a.resume or Path(a.resume).resolve() != (out / 'last.pt').resolve():
            raise FileExistsError(f'{out} 已有训练结果，请换 --out 或用 --resume 恢复对应 last.pt')
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    model = load_models(a).to(a.device)
    if a.init_from:
        ck = torch.load(a.init_from, map_location='cpu', weights_only=True)
        if ck['mode'] != a.mode:
            raise ValueError(f'init-from mode={ck["mode"]} 与 --mode {a.mode} 不符')
        model.restore(ck['model'])
        print('Init from:', a.init_from, flush=True)
        del ck
    fit(model, ds, val, a, out)


if __name__ == '__main__':
    main(arguments())
