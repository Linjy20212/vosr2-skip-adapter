# VOSR2 SkipAdapter (zero_residual, MSE + 0.01 DISTS)

Single architecture, single loss, fixed default learning rates.

- Adapter: `dec + ZeroConv1x1(SiLU(Conv3x3(2c -> c, cat([enc, dec]))))`
- Loss: `MSE_01(pred, gt) + 0.01 * DISTS(pred01, gt01)`
- Default lr: adapter `1e-4`, decoder `1e-5`
- Frozen: VAE encoder, quant_conv, post_quant_conv, DiT, DINOv2-L
- Trainable: 4 SkipAdapters; in `decoder` mode also `vae.decoder`

## Usage

```bash
python train.py --mode decoder \
  --repo /home/l50064673/vosr2_adapter_run/VOSR \
  --weights /home/l50064673/vosr2_adapter_run/VOSR/preset/ckpts \
  --manifest /home/l50064673/vosr2_skip_decoder/data/b13_train.json \
  --precision bf16 --batch 4 --crop 512 --seed 42 \
  --lr 1e-4 --decoder-lr 1e-5 \
  --max-steps 20000 --save-every 1000 --keep-n 3 \
  --out runs
```

`--init-from CHECKPOINT` loads weights only and starts fresh optimizer/EMA/step.
`--resume OUT/mode/last.pt` resumes the same run.
Validation is optional via `--val-manifest`.
