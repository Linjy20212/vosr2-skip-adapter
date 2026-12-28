import json
import sys
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def upstream(repo):
    repo = Path(repo).resolve()
    if not (repo / 'models/qwenimage_vae2d.py').is_file():
        raise FileNotFoundError(f'请用 --repo 指向含 models/qwenimage_vae2d.py 的 VOSR 仓库，目前为 {repo}')
    sys.path.insert(0, str(repo))
    from models.qwenimage_vae2d import AutoencoderKLQwenImage2D
    from models.lightningdit import LightningDiT
    return AutoencoderKLQwenImage2D, LightningDiT


def build_dit(cls, a):
    return cls(input_size=a['resolution'] // 8, patch_size=a['patch_size'],
               in_channels=32, out_channels=16, hidden_size=a['dim'], depth=a['depth'],
               num_heads=a['num_heads'], mlp_ratio=a['mlp_ratio'], z_dims=a['enc_dim'],
               encdim_ratio=a['encdim_ratio'], auxiliary_time_cond=a['auxiliary_time_cond'],
               use_qknorm=a['use_qknorm'], use_swiglu=a['use_swiglu'], use_rope=a['use_rope'],
               use_rmsnorm=a['use_rmsnorm'], wo_shift=a['wo_shift'],
               num_fused_layers=len(a['layer_dinov2b_list']))


def load_models(args):
    from safetensors.torch import load_file
    VAE, DiT = upstream(args.repo)
    root = Path(args.weights or Path(args.repo) / 'preset/ckpts').resolve()
    ckpt = root / 'VOSR2'
    a = json.loads((ckpt / 'args.json').read_text(encoding='utf-8'))
    if (a['ae_type'], a['depth'], a['dim'], a['enc_type'], a['distill_type']) != (
            'qwen', 36, 1536, 'dinov2l', 'onestep') or a['layer_dinov2b_list'] != [17]:
        raise ValueError('需要 VOSR2 1.4B One-Step 原版 args.json')
    vae_dir = root / 'Qwen-Image-vae-2d'
    cfg = json.loads((vae_dir / 'config.json').read_text(encoding='utf-8'))
    vae = VAE.from_config(cfg)
    vae.load_state_dict(load_file(str(vae_dir / 'diffusion_pytorch_model.safetensors')))
    dit = build_dit(DiT, a)
    state = load_file(str(ckpt / 'checkpoints/ema_model.safetensors'))
    missing, extra = dit.load_state_dict(state, strict=False, assign=True)
    del state
    if set(missing) - {'feat_rope.freqs_cos', 'feat_rope.freqs_sin'}:
        raise ValueError(f'DiT 缺少权重 {missing[:8]}')
    if extra:
        print('未使用的 DiT 键', extra[:8])
    torch.hub.set_dir(str(root / 'torch_cache'))
    local = Path(args.dino_repo) if getattr(args, 'dino_repo', None) else root / 'torch_cache/facebookresearch_dinov2_main'
    if getattr(args, 'dino_repo', None) or (local / 'hubconf.py').exists():
        dino = torch.hub.load(str(local), 'dinov2_vitl14', source='local')
    else:
        dino = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14', trust_repo=True)
    return SkipSR(vae, dit, dino, a, args.mode, not getattr(args, 'no_checkpoint', False))


class SkipAdapter(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(2 * c, c, 3, padding=1)
        self.act = nn.SiLU()
        self.res = nn.Conv2d(c, c, 1)
        nn.init.zeros_(self.res.weight)
        nn.init.zeros_(self.res.bias)

    def forward(self, enc, dec):
        x = torch.cat([enc, dec], dim=1)
        return dec + self.res(self.act(self.conv(x)))


class SkipSR(nn.Module):
    def __init__(self, vae, dit, dino, cfg, mode, recompute=True):
        super().__init__()
        if mode not in ('adapter', 'decoder'):
            raise ValueError(mode)
        self.tune_decoder = mode == 'decoder'
        self.recompute = recompute
        self.vae = vae.requires_grad_(False).eval()
        self.vae.decoder.requires_grad_(self.tune_decoder)
        self.dit = dit.requires_grad_(False).eval()
        self.dino = dino.requires_grad_(False).eval()
        self.size = cfg['dinov2_size']
        self.layer = cfg['layer_dinov2b_list'][0]
        self.register_buffer('mu', torch.tensor(vae.latents_mean).view(1, 16, 1, 1))
        self.register_buffer('std', torch.tensor(vae.latents_std).view(1, 16, 1, 1))
        channels = [vae.encoder.dim * k for k in vae.encoder.dim_mult]
        self.adapters = nn.ModuleList(SkipAdapter(c) for c in channels)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.dit.eval()
        self.dino.eval()
        self.vae.eval()
        self.vae.decoder.train(mode and self.tune_decoder)
        return self

    def block(self, fn, x):
        if self.recompute and torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(fn, x, use_reentrant=False)
        return fn(x)

    @torch.no_grad()
    def condition(self, lq):
        x = F.interpolate(lq.float() * .5 + .5, size=self.size,
                          mode='bicubic', align_corners=False).clamp(0, 1)
        mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
        std = x.new_tensor([.229, .224, .225])[None, :, None, None]
        x = self.dino.prepare_tokens_with_masks((x - mean) / std, None)
        for i, layer in enumerate(self.dino.blocks):
            x = layer(x)
            if i == self.layer:
                if i == len(self.dino.blocks) - 1:
                    x = self.dino.norm(x)
                return [x[:, 1:]]
        raise RuntimeError('DINOv2 缺少指定的条件层')

    @torch.no_grad()
    def encode(self, lq):
        e = self.vae.encoder
        x = e.conv_in(lq)
        skips = []
        for layer in e.down_blocks:
            if getattr(layer, 'mode', None) == 'downsample2d':
                skips.append(x)
            x = self.block(layer, x)
        skips.append(x)
        if len(skips) != 4:
            raise RuntimeError('VAE 下采样结构与官方 Qwen-Image-vae-2d 不符')
        x = self.block(e.mid_block, x)
        x = e.conv_out(e.nonlinearity(e.norm_out(x)))
        z = self.vae.quant_conv(x).chunk(2, dim=1)[0].float()
        return (z - self.mu) / self.std, skips

    def decode(self, z, skips, strength=1.0):
        d = self.vae.decoder
        x = self.vae.post_quant_conv(z.float() * self.std + self.mu)
        x = self.block(d.mid_block, d.conv_in(x))
        for i, up in enumerate(d.up_blocks):
            for res in up.resnets:
                x = self.block(res, x)
            j = 3 - i
            if x.shape != skips[j].shape:
                raise ValueError(f'Skip {j}: {x.shape} vs {skips[j].shape}')
            x = self.adapters[j](skips[j], x)
            if up.upsamplers is not None:
                x = self.block(up.upsamplers[0], x)
        return d.conv_out(d.nonlinearity(d.norm_out(x))).float().clamp(-1, 1)

    def forward(self, lq, noise, strength=1.0):
        with torch.no_grad():
            features = self.condition(lq)
            z, skips = self.encode(lq)
            if noise.shape != z.shape:
                raise ValueError(f'noise {noise.shape} vs latent {z.shape}')
            self.dit.use_checkpoint = False
            t = z.new_ones(len(z))
            u = self.dit.forward_flexible(torch.cat([z, noise], 1), t, t * 0, features)
            sr = noise - u.float()
        return self.decode(sr, skips, strength)

    def export(self):
        state = {'adapters': self.adapters.state_dict()}
        if self.tune_decoder:
            state['decoder'] = self.vae.decoder.state_dict()
        return state

    def restore(self, state):
        expected = {'adapters', 'decoder'} if self.tune_decoder else {'adapters'}
        if set(state) != expected:
            raise ValueError('实验模式与 checkpoint 不符')
        self.adapters.load_state_dict(state['adapters'])
        if self.tune_decoder:
            self.vae.decoder.load_state_dict(state['decoder'])
