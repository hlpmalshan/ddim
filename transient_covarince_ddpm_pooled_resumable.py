#!/usr/bin/env python3
"""Resumable predicted-noise covariance for HIGH-RESOLUTION data (e.g. CelebA-HQ 256),
measured on the average-pooled predicted noise.

A full covariance of 3x256x256 predicted noise is 196,608 x 196,608 (309 GB per
timestep), which cannot be stored or computed here. This script runs the same
full-resolution reverse DDPM sampler as transient_covarince_ddpm_resumable.py
(same random numbers, same full-size PNGs for FID), but before recording eps_theta
at each selected timestep it average-pools it k x k down to --pool_to x --pool_to
(default 64x64) and multiplies by k:

    eps_pooled = k * avg_pool2d(eps_theta, k),     k = image_size / pool_to

The factor k keeps ideal isotropic noise isotropic with variance 1 (the mean of
k^2 independent unit-variance values has variance 1/k^2), so the metrics, the
Gaussian reference N(0, I_d) and the plots mean the same as for CIFAR / CelebA 64.
With --pool_to 64 the covariance is 12288 x 12288 (1.2 GB per timestep), the same
size as CelebA 64, so CelebA-HQ and CelebA 64 results can be compared directly.
It is the exact full covariance of the pooled noise (= P Sigma P^T for the
pooling matrix P), not an approximation of it, but it only sees structure at
scales of k pixels and larger. Use N > d (e.g. 27,000 images for d = 12,288).

Resume after a reboot, checkpoints and output files work exactly as in
transient_covarince_ddpm_resumable.py (see its docstring); its helpers are
imported from there. --pool_to equal to the image size disables pooling and
gives exactly that script's results.

    python transient_covarince_ddpm_pooled_resumable.py \
        --ckpt ddim_celebahq/logs/ddim_iso_0.0/ckpt_<step>.pth --config configs/celebahq.yml \
        --outdir ddim_celebahq/logs/ddim_iso_0.0/covariance_ckpt_<step>_n27000_pool64 \
        --save_images_dir ddim_celebahq/image_samples/celebahq_iso_0.0_s<step>_cov_n27000 \
        --num_images_per_t 27000 --batch_size 16 --pool_to 64 --label reg=0.0 \
        --device cuda:0 --overwrite
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Formulas, metrics and plots: unchanged from the original script.
from transient_covarince_cifar10_ddpm_save import (  # noqa: E402
    FullCovarianceAccumulator, build_betas, compare_runs, compute_alpha, covariance_metrics,
    load_config, load_model_from_checkpoint, parse_timestamps, plot_single_matrix, plot_summary,
    save_csv, select_device, self_test, set_seed, str2bool)
# Crash-safe state handling: unchanged from the resumable script.
from transient_covarince_ddpm_resumable import (  # noqa: E402
    SAMPLER, STATE_FORMAT, _crash_point, acc_path, atomic_json, atomic_write, clear_previous_results,
    committed_batches, config_sections_sha256, finalize, fsync_path, get_rng, read_json, set_rng)


def pooled_noise(eps: torch.Tensor, k: int) -> torch.Tensor:
    """k x k average pooling times k (keeps unit variance of i.i.d. noise); k=1: unchanged."""
    if k == 1:
        return eps
    return F.avg_pool2d(eps, kernel_size=k, stride=k) * k


# ---------------------------------------------------------------- phase 1: sampling
# Same as run_sampling() in transient_covarince_ddpm_resumable.py, except that the
# recorded predicted noise is pooled_noise(eps_theta, k) (sampling itself is unchanged).
def run_sampling(model, cfg, betas, labels, actual_to_label, dims, k, N, bs, mm_dtype, device,
                 state: Path, imgdir: Path | None, seed: int, checkpoint_minutes: float):
    channels, size, d = dims          # size = full image size; d = pooled dimension
    T = len(betas)
    n_batches = math.ceil(N / bs)

    def batch_n(b):
        return min(bs, N - b * bs)

    for f in state.glob('*.tmp'):
        f.unlink()
    nb = {label: committed_batches(state, label) for label in labels}   # batches already in each sum
    rng_path = state / 'rng_states.pt'
    rng_states = torch.load(rng_path, weights_only=True) if rng_path.is_file() else {}

    start = min(nb.values())
    if imgdir is not None and start > 0:
        sizes = {e.name: e.stat().st_size for e in os.scandir(imgdir) if e.name.endswith('.png')}
        for b in range(start):
            if any(sizes.get(f'{i}.png', 0) == 0 for i in range(b * bs, b * bs + batch_n(b))):
                print(f'[RESUME] PNGs of batch {b} are missing; regenerating them (covariance is not re-added).')
                start = b
                break

    set_seed(seed, device)
    if start > 0:
        if start not in rng_states:
            raise RuntimeError(f'No saved RNG state for batch {start} in {rng_path}; cannot resume exactly.')
        set_rng(device, rng_states[start])
    if any(nb.values()) or start > 0:
        print(f'[RESUME] batches already in the sums: {min(nb.values())}..{max(nb.values())} of {n_batches} '
              f'(per timestep); continuing at batch {start} (image {start * bs}).', flush=True)

    seq = list(range(T))
    seq_next = [-1] + seq[:-1]
    if imgdir is not None:
        import torchvision.utils as tvu
        from datasets import inverse_data_transform

    def commit(c, rng_snapshot, batches, pngs):
        t0 = time.monotonic()
        with torch.no_grad():
            for f in pngs:
                fsync_path(f)
            if pngs:
                fsync_path(imgdir)
            atomic_write(rng_path, lambda f: torch.save(rng_snapshot, f))
            for li, label in enumerate(labels):
                items = batches[label]
                if nb[label] >= c:
                    if items:
                        raise RuntimeError(f'internal error: t={label} buffered a batch it already has')
                    continue
                got = [b for b, _, _ in items]
                if got != list(range(nb[label], c)):
                    raise RuntimeError(f'internal error: t={label} has batches {got}, expected {nb[label]}..{c - 1}')
                path = acc_path(state, label)
                if nb[label] == 0:
                    outer = np.zeros((d, d), dtype=np.float64)
                    s = np.zeros(d, dtype=np.float64)
                    n_seen = 0
                else:
                    with np.load(path) as z:
                        outer, s, n_seen = z['outer'], z['sum'], int(z['n'])
                for _, e, esum in items:
                    s += esum
                    g = e.to(device).to(mm_dtype)
                    outer += (g.T @ g).to(torch.float64).cpu().numpy()
                    n_seen += e.shape[0]
                atomic_write(path, lambda f: np.savez(f, outer=outer, sum=s, n=np.int64(n_seen), nb=np.int64(c)))
                nb[label] = c
                batches[label] = []
                del outer, items
                _crash_point(f'commit:{c}:{li}')
        tqdm.write(f'[CKPT] {c}/{n_batches} batches ({min(c * bs, N)} images) saved in {time.monotonic() - t0:.0f} s')

    pending = {label: [] for label in labels}
    new_pngs: list[Path] = []
    pool = ThreadPoolExecutor(max_workers=1)
    job = None
    last_commit = time.monotonic()
    try:
        with torch.no_grad():
            for b in tqdm(range(start, n_batches), initial=start, total=n_batches,
                          desc='R02/R03 native reverse sampling'):
                st = get_rng(device)
                if b in rng_states:
                    if not all(torch.equal(st[key], rng_states[b][key]) for key in st):
                        warnings.warn(f'RNG state at batch {b} differs from the saved one.')
                else:
                    rng_states[b] = st
                n = batch_n(b)
                x = torch.randn(n, channels, size, size, device=device)
                for i, j in zip(reversed(seq), reversed(seq_next)):
                    t = torch.full((n,), i, device=device, dtype=torch.long)
                    next_t = torch.full((n,), j, device=device, dtype=torch.long)
                    at = compute_alpha(betas, t)
                    atm1 = compute_alpha(betas, next_t)
                    beta_t = 1 - at / atm1
                    eps_theta = model(x, t.float())
                    label = actual_to_label.get(i)
                    if label is not None and nb[label] <= b:
                        e = pooled_noise(eps_theta.detach(), k).reshape(n, -1)
                        if e.shape[1] != d:
                            raise ValueError(f'Expected vector dimension {d}, got {e.shape[1]}')
                        if not torch.isfinite(e).all():
                            raise FloatingPointError('Nonfinite predicted noise; check model/checkpoint.')
                        pending[label].append((b, e.cpu(), e.to(torch.float64).sum(0).cpu().numpy()))
                    x0_from_e = (1.0 / at).sqrt() * x - (1.0 / at - 1.0).sqrt() * eps_theta
                    x0_from_e = torch.clamp(x0_from_e, -1.0, 1.0)
                    mean_eps = (atm1.sqrt() * beta_t * x0_from_e +
                                ((1.0 - beta_t).sqrt() * (1.0 - atm1)) * x) / (1.0 - at)
                    noise = torch.randn_like(x)  # also drawn at t=0, as in the original
                    mask = (t != 0).float().view(-1, 1, 1, 1)
                    x = mean_eps + mask * torch.exp(.5 * beta_t.log()) * noise
                if imgdir is not None:
                    imgs = inverse_data_transform(cfg, x)
                    for kk in range(n):
                        png = imgdir / f'{b * bs + kk}.png'
                        tvu.save_image(imgs[kk], str(png))
                        new_pngs.append(png)
                _crash_point(f'after_batch:{b}')
                if b + 1 == n_batches or time.monotonic() - last_commit >= checkpoint_minutes * 60:
                    if job is not None:
                        job.result()
                    c = b + 1
                    rng_states[c] = get_rng(device)
                    job = pool.submit(commit, c, dict(rng_states), pending, new_pngs)
                    pending = {label: [] for label in labels}
                    new_pngs = []
                    last_commit = time.monotonic()
        if job is not None:
            job.result()
    finally:
        pool.shutdown(wait=True)

    if any(v != n_batches for v in nb.values()):
        raise RuntimeError(f'internal error: batches per timestep {nb} != {n_batches}')
    atomic_json(state / 'sampling_complete.json', {'batches': n_batches, 'images': N})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=False, help='Original repository checkpoint (.pth)')
    p.add_argument('--outdir', required=False, help='Output directory for this model')
    p.add_argument('--config', default=None, help='Required: the config the checkpoint was trained with')
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--batch_size', type=int, default=16)
    p.add_argument('--num_images_per_t', type=int, default=27000)
    p.add_argument('--pool_to', type=int, default=64,
                   help='Covariance of the predicted noise average-pooled to this size (default 64 -> d=3*64*64); '
                        'image size = no pooling')
    p.add_argument('--timestamps', default='auto', help='auto or comma-separated: 1000,900,...,0')
    p.add_argument('--use_ema', type=str2bool, default=True)
    p.add_argument('--label', default='Model', help='Display label, e.g. DDPM or EnDiff')
    p.add_argument('--cov-matmul-dtype', choices=('float32', 'float64'), default='float32',
                   help='float64 for more precise products; substantially slower on GPUs with weak FP64')
    p.add_argument('--skip-eigenvalues', action='store_true', help='Skip expensive full eigen decompositions')
    p.add_argument('--heatmap-timestamps', default='auto', help='auto or comma-separated saved labels, e.g. 1000,500,100,0')
    p.add_argument('--compare-outdir', type=Path, default=None, help='Earlier model output to compare to (e.g. DDPM)')
    p.add_argument('--compare-heatmaps', type=int, default=4, help='Number of pairwise matrix heatmaps')
    p.add_argument('--overwrite', action='store_true',
                   help='Allow a non-empty output/image folder (old results deleted); a matching resumable state is still resumed')
    p.add_argument('--no-gaussian-reference', action='store_true', help='Skip finite-sample Gaussian null covariance')
    p.add_argument('--self-test', action='store_true', help='Check formulas without loading repository modules')
    p.add_argument('--save_images_dir', type=Path, default=None,
                   help='Also save the final sample of every trajectory here as <i>.png (for FID/PRDC)')
    p.add_argument('--checkpoint_minutes', type=float, default=30.0,
                   help='Save a resume checkpoint at least this often (0 = after every batch)')
    p.add_argument('--no-resume', action='store_true',
                   help='Discard an existing resumable state and start over (needs --overwrite)')
    a = p.parse_args()
    if a.self_test:
        return self_test()
    if not a.ckpt or not a.outdir or not a.config:
        p.error('--ckpt, --outdir and --config are required unless --self-test')
    if a.batch_size < 1 or a.num_images_per_t < 2 or a.compare_heatmaps < 0 or a.checkpoint_minutes < 0:
        p.error('Invalid counts')
    if not Path(a.ckpt).is_file():
        p.error(f'Checkpoint not found: {a.ckpt}')
    if not Path(a.config).is_file():
        p.error(f'--config not found: {a.config}')

    out = Path(a.outdir)
    state = out / 'resume_state'
    covdir, eigdir, figdir = out / 'covariances', out / 'eigenvalues', out / 'matrix_figures'
    imgdir = a.save_images_dir
    cfgpath = a.config
    cfg = load_config(cfgpath)
    device = select_device(a.device)
    betas = build_betas(cfg, device)
    T = len(betas)
    labels = parse_timestamps(a.timestamps, T)
    actual_to_label = {T - 1 if label == T else label: label for label in labels}
    channels = int(cfg.data.channels)
    size = int(cfg.data.image_size)
    ps = min(a.pool_to, size)
    if ps < 1 or size % ps:
        p.error(f'--pool_to {a.pool_to} must divide the image size {size}')
    k = size // ps
    d = channels * ps * ps
    N, bs = a.num_images_per_t, a.batch_size
    if N <= d:
        warnings.warn(f'N={N} <= d={d}: sample covariance cannot have full rank.')
    if a.heatmap_timestamps.lower() == 'auto':
        requested = [T, round(.5 * T), round(.1 * T), 0]
        heatmap_labels = [x for x in requested if x in labels]
        if not heatmap_labels:
            heatmap_labels = [labels[0], labels[-1]]
    else:
        heatmap_labels = [int(x.strip()) for x in a.heatmap_timestamps.split(',') if x.strip()]
        if set(heatmap_labels) - set(labels):
            p.error('Heatmap labels must be included in --timestamps.')
    mm_dtype = torch.float64 if a.cov_matmul_dtype == 'float64' else torch.float32
    if device.type == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = False

    # ---- resume or fresh start
    ck = Path(a.ckpt).resolve()
    ckst = ck.stat()
    identity = {'state_format': STATE_FORMAT, 'ckpt': str(ck), 'ckpt_bytes': ckst.st_size,
                'ckpt_mtime_ns': ckst.st_mtime_ns,
                'config_data_model_diffusion_sha256': config_sections_sha256(cfgpath),
                'seed': a.seed, 'batch_size': bs, 'num_images_per_t': N, 'timestamps': labels,
                'image_dimensions': [channels, size, size], 'pool_to': ps, 'use_ema': a.use_ema,
                'cov_matmul_dtype': a.cov_matmul_dtype,
                'save_images_dir': str(imgdir.resolve()) if imgdir is not None else None}
    old = None if a.no_resume else read_json(state / 'run_identity.json')
    if old is not None:
        if old != identity:
            diff = sorted(key for key in set(identity) | set(old) if identity.get(key) != old.get(key))
            p.error(f'{state} holds an unfinished run made with different settings ({", ".join(diff)}). '
                    'Re-run with the original settings to resume it, or add --no-resume --overwrite to '
                    'delete it and start over.')
        print(f'[RESUME] Found an unfinished run in {out}; resuming it.', flush=True)
    else:
        if out.exists() and any(out.iterdir()) and not a.overwrite:
            p.error(f'Output directory is not empty: {out}. Choose another path or use --overwrite.')
        if imgdir is not None and imgdir.is_dir() and any(imgdir.glob('*.png')) and not a.overwrite:
            p.error(f'Image directory is not empty: {imgdir}. Use --overwrite to replace its PNGs.')
        out.mkdir(parents=True, exist_ok=True)
        clear_previous_results(out, imgdir)
        state.mkdir(parents=True)
        atomic_json(state / 'run_identity.json', identity)
    for q in (covdir, eigdir, figdir):
        q.mkdir(parents=True, exist_ok=True)
    if imgdir is not None:
        imgdir.mkdir(parents=True, exist_ok=True)

    if k == 1:
        cov_desc = 'sample centered, denominator N-1, full dimension; no projection'
    else:
        cov_desc = (f'sample centered, denominator N-1, full covariance of the {k}x{k} average-pooled '
                    f'predicted noise times {k} ({channels}x{ps}x{ps}); no further projection')
    settings = {'script': Path(__file__).name, 'ckpt': str(ck),
                'config': str(Path(cfgpath).resolve()), 'label': a.label, 'num_images_per_t': N,
                'batch_size': bs, 'seed': a.seed, 'use_ema': a.use_ema,
                'sampler': SAMPLER,
                'num_timesteps': T, 'image_dimensions': [channels, size, size],
                'covariance_dimensions': [channels, ps, ps], 'pool_factor': k,
                'timestamps': labels, 'model_timestep_for_label': {str(v): int(kk) for kk, v in actual_to_label.items()},
                'covariance': cov_desc,
                'matmul_dtype': a.cov_matmul_dtype,
                'covariance_storage_dtype': 'float64',
                'centered_population': 'across generated images at each native reverse state',
                'selected_heatmaps': heatmap_labels,
                'saved_images_dir': str(imgdir.resolve()) if imgdir is not None else None,
                'resumable': True, 'checkpoint_minutes': a.checkpoint_minutes}
    atomic_json(out / 'analysis_settings.json', settings)
    print(f'[INFO] model={a.ckpt} | device={device} | N={N} | images {channels}x{size}x{size} | '
          f'covariance of {k}x{k}-pooled noise: {channels}x{ps}x{ps}, d={d}')
    print(f'[INFO] snapshot labels={labels} | matrix storage: approx {len(labels) * 8 * d * d / 2**30:.2f} GiB '
          f'(+1 matrix while a checkpoint is written)')

    # ---- phase 1: sampling + running sums (resumable per batch)
    if not (state / 'sampling_complete.json').is_file():
        model = load_model_from_checkpoint(cfg, a.ckpt, device, a.use_ema)
        run_sampling(model, cfg, betas, labels, actual_to_label, (channels, size, d), k, N, bs, mm_dtype,
                     device, state, imgdir, a.seed, a.checkpoint_minutes)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # ---- phase 2: centering (resumable per timestep)
    print('[INFO] All predictions collected; finalizing centered sample covariance matrices...')
    finalize(state, covdir, labels, N, d)

    # ---- phase 3: Gaussian reference N(0, I_d) (pooled i.i.d. noise times k is exactly this)
    gaussian_metrics = None
    if not a.no_gaussian_reference:
        gjson = out / 'gaussian_reference_metrics.json'
        gaussian_metrics = read_json(gjson)
        if gaussian_metrics is None:
            print('[INFO] Computing one finite-sample N(0,I) covariance reference...')
            gen = torch.Generator(device='cpu').manual_seed(a.seed + 9001)
            gacc = FullCovarianceAccumulator(out / 'gaussian_reference_covariance.npy', d, mm_dtype)
            for st in range(0, N, bs):
                n = min(bs, N - st)
                gacc.update(torch.randn((n, d), generator=gen).to(device))
            gacc.finish()
            gaussian_metrics = covariance_metrics(out / 'gaussian_reference_covariance.npy', N,
                                                  compute_eigen=not a.skip_eigenvalues, spectrum_dir=None)
            atomic_json(gjson, gaussian_metrics)

    # ---- phase 4: metrics (resumable per timestep)
    rows = []
    for li, label in enumerate(labels):
        rpath = state / f'metrics_t{label}.json'
        r = read_json(rpath)
        if r is None:
            path = covdir / f'covariance_t{label}.npy'
            ms = covariance_metrics(path, N, not a.skip_eigenvalues, eigdir)
            r = {'timestep_label': label, 'model_timestep': T - 1 if label == T else label, **ms}
            if label in heatmap_labels:
                plot_single_matrix(path, figdir, a.label, channels, ps)
            for f in list(eigdir.glob(f'eigenvalues_t{label}.npy')) + list(figdir.glob(f'covariance_t{label}_*.png')):
                fsync_path(f)
            atomic_json(rpath, r)
            _crash_point(f'metrics:{li}')
        rows.append(r)
        print(f'[OK] t={label}: trace/d={r["cov_mean_variance"]:.5f} '
              f'sphericity={r["spectral_sphericity"]:.5f} corr_RMS={r["corr_offdiag_rms"]:.5f}', flush=True)
    plot_summary(rows, out, a.label, gaussian_metrics)
    tmp = out / 'covariance_summary.csv.tmp'
    save_csv(tmp, rows)
    fsync_path(tmp)
    os.replace(tmp, out / 'covariance_summary.csv')
    fsync_path(out)
    if a.compare_outdir is not None:
        compare_runs(out, a.compare_outdir, a.label, a.compare_heatmaps)
    (state / 'run_identity.json').unlink()
    import shutil
    shutil.rmtree(state)
    print(f'[DONE] R02/R03 results in {out.resolve()}')


if __name__ == '__main__':
    main()
