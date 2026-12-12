#!/usr/bin/env python3
"""Save the clean-image guess x0_hat at every reverse DDPM step (for a few images).

At each reverse step t the sampler predicts the noise eps_hat = model(x_t, t),
turns it into a guess of the clean image
    x0_hat = clip( sqrt(1/abar_t) * x_t - sqrt(1/abar_t - 1) * eps_hat , -1, 1 )
and moves x_t a little towards that guess (plus fresh noise). This script runs
exactly that sampler (same code, seed handling and batch order as
transient_covarince_cifar10_ddpm_save.py) and stores x0_hat (and optionally x_t
and eps_hat) of the first --num_images images at the saved steps.

Same --seed and --batch_size as a covariance run => image k here is the SAME
trajectory as <k>.png of that run (its final image is identical). The defaults
match the CIFAR runs (seed 1234, batch 256); use --batch_size 128 for CelebA 64.
Only the first --num_images of each batch are stored, but whole batches are
sampled (needed to reproduce the same random numbers), so one CIFAR batch of 256
takes ~5 min, a CelebA 64 batch of 128 ~8 min.

    python save_x0_trajectory.py \
        --ckpt ddim_cifar10/logs/ddim_iso_0.0/ckpt_508300.pth --config configs/cifar10.yml \
        --outdir ddim_cifar10/logs/ddim_iso_0.0/x0_trajectory_ckpt_508300 \
        --num_images 16 --batch_size 256 --device cuda:0

Outputs in --outdir (steps are MODEL timesteps: 999 = first reverse step, 0 = last;
the covariance runs call model step 999 "t1000"):
  steps.npy            int64 [S]                 saved model timesteps, in sampling order
  x0_hat.npy           float16 [S, K, C, H, W]   x0_hat (clipped, as the sampler uses it), in [-1, 1]
  x_t.npy              (--save_xt)  the noisy image x_t given to the model at that step
  eps_hat.npy          (--save_eps) the predicted noise eps_hat at that step
  final/<k>.png        final generated images (identical to <k>.png of a matching covariance run)
  x0_grid.png          rows = images, columns = selected steps: how the guess sharpens
  xt_grid.png          (--save_xt) the same for x_t
  x0_convergence.csv   per step: mean/std/median over images of MSE(x0_hat(t), final image)
  x0_convergence.png   that curve: when does the guess stop changing?
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from transient_covarince_cifar10_ddpm_save import (  # noqa: E402
    build_betas, compute_alpha, load_config, load_model_from_checkpoint, select_device, set_seed, str2bool)

GRID_STEPS = [999, 900, 800, 700, 600, 500, 400, 300, 200, 100, 50, 20, 0]


def parse_steps(every: int, steps: str | None, T: int) -> list[int]:
    if steps:
        chosen = {int(s) for s in steps.split(',') if s.strip()}
        if any(s < 0 or s >= T for s in chosen):
            raise ValueError(f'--steps must be model timesteps in [0, {T - 1}]')
    else:
        chosen = {i for i in range(T) if i % every == 0} | {T - 1, 0}
    return sorted(chosen, reverse=True)          # sampling order: T-1 first, 0 last


def save_grid(arr: np.ndarray, steps: list[int], path: Path, title: str, cfg):
    """arr [S,K,C,H,W] in [-1,1]; rows = images, columns = GRID_STEPS present in steps."""
    import torchvision.utils as tvu
    from datasets import inverse_data_transform
    cols = []
    for g in GRID_STEPS:                         # nearest saved step to each grid step, no repeats
        s = min(range(len(steps)), key=lambda j: abs(steps[j] - g))
        if s not in cols:
            cols.append(s)
    K = arr.shape[1]
    tiles = [inverse_data_transform(cfg, torch.from_numpy(arr[s, k].astype(np.float32)))
             for k in range(K) for s in cols]
    grid = tvu.make_grid(torch.stack(tiles), nrow=len(cols), padding=2, pad_value=1.0)
    H = arr.shape[-1]
    fig_w = max(6.0, len(cols) * max(H, 32) / 40)
    fig_h = max(3.0, K * max(H, 32) / 40)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(grid.permute(1, 2, 0).numpy(), interpolation='nearest')
    ax.set_xticks([(H + 2) * c + H / 2 + 2 for c in range(len(cols))])
    ax.set_xticklabels([f't={steps[s]}' for s in cols], fontsize=8)
    ax.tick_params(axis='x', labeltop=True)          # column labels also on top (tall grids)
    ax.set_yticks([(H + 2) * k + H / 2 + 2 for k in range(K)])
    ax.set_yticklabels([str(k) for k in range(K)], fontsize=7)
    ax.set_ylabel('image')
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150 if arr.shape[1] <= 16 else 80, bbox_inches='tight')   # big grids: smaller dpi
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--config', required=True, help='The config the checkpoint was trained with')
    p.add_argument('--outdir', required=True)
    p.add_argument('--num_images', type=int, default=16, help='How many images to follow (first K of the run)')
    p.add_argument('--batch_size', type=int, default=256,
                   help='Use the SAME value as the covariance run to get the same images (CIFAR 256, CelebA 128)')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--every', type=int, default=1, help='Save every N-th step (1 = all 1000 steps)')
    p.add_argument('--steps', default=None, help='Instead of --every: comma-separated model timesteps, e.g. 999,500,100,0')
    p.add_argument('--save_xt', action='store_true', help='Also save the noisy x_t at the saved steps')
    p.add_argument('--save_eps', action='store_true', help='Also save the predicted noise eps_hat at the saved steps')
    p.add_argument('--dtype', choices=('float16', 'float32'), default='float16', help='Storage type of the arrays')
    p.add_argument('--grid_images', type=int, default=16, help='How many images (rows) to draw in x0_grid.png / xt_grid.png')
    p.add_argument('--use_ema', type=str2bool, default=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--overwrite', action='store_true')
    a = p.parse_args()

    out = Path(a.outdir)
    if out.exists() and any(out.iterdir()) and not a.overwrite:
        p.error(f'Output directory is not empty: {out}. Use --overwrite.')
    (out / 'final').mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)
    device = select_device(a.device)
    model = load_model_from_checkpoint(cfg, a.ckpt, device, a.use_ema)
    betas = build_betas(cfg, device)
    T = len(betas)
    steps = parse_steps(a.every, a.steps, T)
    row_of = {s: r for r, s in enumerate(steps)}
    C, H = int(cfg.data.channels), int(cfg.data.image_size)
    K, bs = a.num_images, a.batch_size
    if K < 1 or bs < 1 or a.every < 1:
        p.error('Invalid counts')
    dtype = np.float16 if a.dtype == 'float16' else np.float32
    n_arrays = 1 + a.save_xt + a.save_eps
    size_gb = n_arrays * len(steps) * K * C * H * H * np.dtype(dtype).itemsize / 1e9
    print(f'[INFO] {K} images x {len(steps)} steps x {C}x{H}x{H} -> {size_gb:.2f} GB on disk')

    arrays = {'x0_hat': np.lib.format.open_memmap(out / 'x0_hat.npy', mode='w+', dtype=dtype,
                                                 shape=(len(steps), K, C, H, H))}
    if a.save_xt:
        arrays['x_t'] = np.lib.format.open_memmap(out / 'x_t.npy', mode='w+', dtype=dtype, shape=(len(steps), K, C, H, H))
    if a.save_eps:
        arrays['eps_hat'] = np.lib.format.open_memmap(out / 'eps_hat.npy', mode='w+', dtype=dtype, shape=(len(steps), K, C, H, H))
    np.save(out / 'steps.npy', np.array(steps, dtype=np.int64))
    (out / 'settings.json').write_text(json.dumps(
        {'ckpt': str(Path(a.ckpt).resolve()), 'config': str(Path(a.config).resolve()), 'seed': a.seed,
         'batch_size': bs, 'num_images': K, 'use_ema': a.use_ema, 'num_saved_steps': len(steps),
         'steps': 'model timesteps (999 = first reverse step, 0 = last)', 'dtype': a.dtype,
         'x0_hat': 'clip(sqrt(1/abar_t) x_t - sqrt(1/abar_t - 1) eps_hat, -1, 1), as used by the sampler'}, indent=2))

    import torchvision.utils as tvu
    from datasets import inverse_data_transform
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False     # as in the covariance script
    # Same order as the covariance script: model loaded, then seed, then batches of bs.
    set_seed(a.seed, device)
    seq = list(range(T))
    seq_next = [-1] + seq[:-1]
    final = torch.empty(K, C, H, H)
    done = 0
    with torch.no_grad():
        for b in range(math.ceil(K / bs)):
            n = bs                                     # full batches, like the covariance run
            keep = min(K - done, n)
            x = torch.randn(n, C, H, H, device=device)
            for i, j in tqdm(list(zip(reversed(seq), reversed(seq_next))), desc=f'batch {b + 1}: reverse steps'):
                t = torch.full((n,), i, device=device, dtype=torch.long)
                next_t = torch.full((n,), j, device=device, dtype=torch.long)
                at = compute_alpha(betas, t)
                atm1 = compute_alpha(betas, next_t)
                beta_t = 1 - at / atm1
                eps_theta = model(x, t.float())
                x0_from_e = (1.0 / at).sqrt() * x - (1.0 / at - 1.0).sqrt() * eps_theta
                x0_from_e = torch.clamp(x0_from_e, -1.0, 1.0)
                if i in row_of:
                    r = row_of[i]
                    arrays['x0_hat'][r, done:done + keep] = x0_from_e[:keep].cpu().numpy().astype(dtype)
                    if a.save_xt:
                        arrays['x_t'][r, done:done + keep] = x[:keep].cpu().numpy().astype(dtype)
                    if a.save_eps:
                        arrays['eps_hat'][r, done:done + keep] = eps_theta[:keep].cpu().numpy().astype(dtype)
                mean_eps = (atm1.sqrt() * beta_t * x0_from_e +
                            ((1.0 - beta_t).sqrt() * (1.0 - atm1)) * x) / (1.0 - at)
                noise = torch.randn_like(x)  # also drawn at t=0, as in the covariance script
                mask = (t != 0).float().view(-1, 1, 1, 1)
                x = mean_eps + mask * torch.exp(.5 * beta_t.log()) * noise
            imgs = inverse_data_transform(cfg, x)
            for k in range(keep):
                tvu.save_image(imgs[k], str(out / 'final' / f'{done + k}.png'))
            final[done:done + keep] = x[:keep].float().cpu()
            done += keep
    for arr in arrays.values():
        arr.flush()

    # How fast does the guess converge to the final image?
    x0 = arrays['x0_hat']
    rows = []
    for r, s in enumerate(steps):
        mse = ((torch.from_numpy(np.asarray(x0[r], dtype=np.float32)) - final) ** 2).flatten(1).mean(1).numpy()
        rows.append({'model_timestep': s, 'mse_to_final_mean': float(mse.mean()),
                     'mse_to_final_std': float(mse.std()), 'mse_to_final_median': float(np.median(mse))})
    with (out / 'x0_convergence.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    # Plot without t=0: there the guess IS the final image (MSE ~0), which only stretches the log axis.
    rows_plot = [r for r in rows if r['model_timestep'] > 0] or rows
    ts = np.array([r['model_timestep'] for r in rows_plot])
    m = np.array([r['mse_to_final_mean'] for r in rows_plot])
    sd = np.array([r['mse_to_final_std'] for r in rows_plot])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(ts, m, lw=1.5, label='mean over images')
    ax.fill_between(ts, np.maximum(m - sd, 1e-8), m + sd, alpha=.25, label='± 1 std')
    ax.set_yscale('log')
    ax.invert_xaxis()
    ax.set(xlabel='model timestep (sampling runs left to right)', ylabel='MSE( x0_hat(t), final image )',
           title='How far the clean-image guess still is from the final image')
    ax.grid(alpha=.3, which='both')
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'x0_convergence.png', dpi=160)
    plt.close(fig)

    show = min(K, a.grid_images)
    save_grid(np.asarray(x0[:, :show]), steps, out / 'x0_grid.png', 'clean-image guess x0_hat at each step', cfg)
    if a.save_xt:
        save_grid(np.asarray(arrays['x_t'][:, :show]), steps, out / 'xt_grid.png', 'noisy image x_t at each step', cfg)
    print(f'[DONE] {K} trajectories, {len(steps)} steps each -> {out.resolve()}')


if __name__ == '__main__':
    main()
