#!/usr/bin/env python3
"""Resumable copy of transient_covarince_cifar10_ddpm_save.py (any dataset/config).

Same reverse DDPM sampler, same covariance math, same output files and PNGs as
transient_covarince_cifar10_ddpm_save.py; the formulas, metrics and plots are
imported from that file (which is not modified). What is new: if the run is
stopped (server reboot, kill, Ctrl+C, disk full), run the SAME command again and
it continues from its last checkpoint instead of starting from zero.

    python transient_covarince_ddpm_resumable.py \
        --ckpt ddim_celeba/logs/ddim_iso_0.0/ckpt_500000.pth \
        --config configs/celeba.yml \
        --outdir ddim_celeba/logs/ddim_iso_0.0/covariance_ckpt_500000_n50000 \
        --save_images_dir ddim_celeba/image_samples/celeba_iso_0.0_s500000_cov_n50000 \
        --num_images_per_t 50000 --batch_size 128 --label reg=0.0 --device cuda:0 --overwrite

How resuming works
  * The running sums of every timestep (sum of eps and sum of eps eps^T, float64)
    are kept in <outdir>/resume_state/acc_t<label>.npz together with the number
    of batches they contain. A checkpoint rewrites each file as
    temporary file -> fsync -> atomic rename, so after a crash every file is
    either the old or the new version, never half-written.
  * Between checkpoints the predicted noise of the new batches waits in RAM
    (batch x d float32 per timestep). A checkpoint is written every
    --checkpoint_minutes (default 30) and at the end, in a background thread
    while sampling continues. A crash loses at most about that much sampling.
  * The RNG state at the start of every batch is saved, so lost batches are
    regenerated with the same random numbers (same trajectories, same PNGs).
    A batch is added only to the timesteps that do not already contain it, so
    nothing is ever counted twice.
  * The PNGs of a batch are fsynced before its checkpoint is written.
  * Finalizing (centering), the Gaussian reference and the per-timestep metrics
    are resumable as well. resume_state/ is deleted when everything is done.

Disk: while sampling, resume_state/ holds one float64 d x d matrix per timestep
(3x32x32: 72 MiB each, 3x64x64: 1.2 GB each) plus one temporary copy while a
checkpoint is written; the final covariances then replace them one by one, so
the peak is about (timesteps + 1) matrices, as for the original script.

--overwrite keeps its meaning (allow a non-empty --outdir / --save_images_dir;
their old results are deleted), but a resumable state made with the same
settings is always resumed, never deleted. --no-resume discards that state and
starts over (needs --overwrite). If the settings differ from those the state
was made with, the script stops instead of mixing two different runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Formulas, metrics and plots come unchanged from the original script.
from transient_covarince_cifar10_ddpm_save import (  # noqa: E402
    FullCovarianceAccumulator, build_betas, compare_runs, compute_alpha, covariance_metrics,
    load_config, load_model_from_checkpoint, parse_timestamps, plot_single_matrix, plot_summary,
    save_csv, select_device, self_test, set_seed, str2bool)

# Same sampler string as the original, so --compare-outdir works across both scripts.
SAMPLER = 'original_transient_r_theta_cifar10_ddpm_ancestral'
STATE_FORMAT = 1

# Testing only: COV_RESUME_TEST_CRASH=<point> kills the process at that point
# (after_batch:<b>, commit:<c>:<i>, finalize:<i>, metrics:<i>).
_CRASH_AT = os.environ.get('COV_RESUME_TEST_CRASH', '')


def _crash_point(name: str):
    if _CRASH_AT and name == _CRASH_AT:
        print(f'\n[TEST] simulated crash at {name}', flush=True)
        os._exit(99)


# ---------------------------------------------------------------- file helpers
def fsync_path(path: Path):
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path: Path, write_fn):
    """Write via path.tmp, fsync, then rename over path (all-or-nothing)."""
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        write_fn(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fsync_path(path.parent)


def atomic_json(path: Path, obj):
    atomic_write(path, lambda f: f.write(json.dumps(obj, indent=2).encode('utf-8')))


def read_json(path: Path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else None


def config_sections_sha256(cfgpath: str) -> str:
    """Hash only the config sections that change the samples (not e.g. sampling.batch_size)."""
    with open(cfgpath, 'r', encoding='utf-8') as f:
        raw = yaml.safe_load(f)
    relevant = {k: raw.get(k) for k in ('data', 'model', 'diffusion')}
    return hashlib.sha256(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()


def acc_path(state: Path, label: int) -> Path:
    return state / f'acc_t{label}.npz'


def committed_batches(state: Path, label: int) -> int:
    path = acc_path(state, label)
    if not path.is_file():
        return 0
    with np.load(path) as z:
        return int(z['nb'])


def get_rng(device: torch.device) -> dict:
    st = {'cpu': torch.get_rng_state()}
    if device.type == 'cuda':
        st['cuda'] = torch.cuda.get_rng_state(device)
    return st


def set_rng(device: torch.device, st: dict):
    torch.set_rng_state(st['cpu'])
    if device.type == 'cuda':
        torch.cuda.set_rng_state(st['cuda'], device)


def clear_previous_results(out: Path, imgdir: Path | None):
    """Fresh start: remove what the original script (re)creates, plus our state."""
    shutil.rmtree(out / 'resume_state', ignore_errors=True)
    for sub, pattern in [('covariances', '*.npy'), ('eigenvalues', '*.npy'), ('matrix_figures', '*.png')]:
        for f in (out / sub).glob(pattern):
            f.unlink()
    for name in ['covariance_summary.csv', 'analysis_settings.json', 'gaussian_reference_covariance.npy',
                 'gaussian_reference_metrics.json', 'R02_R03_all_metrics.png', 'R03_extreme_eigenvalues.png',
                 'R03_eigenvalue_spectra.png']:
        (out / name).unlink(missing_ok=True)
    for f in list(out.glob('*.tmp')) + list(out.glob('*/*.tmp')):
        f.unlink()
    if imgdir is not None and imgdir.is_dir():
        for f in imgdir.glob('*.png'):
            f.unlink()


# ---------------------------------------------------------------- phase 1: sampling
def run_sampling(model, cfg, betas, labels, actual_to_label, dims, N, bs, mm_dtype, device,
                 state: Path, imgdir: Path | None, seed: int, checkpoint_minutes: float):
    channels, size, d = dims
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
        # PNGs of committed batches were fsynced; regenerate from the first missing one if any.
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
        """Make batches < c durable: PNGs, RNG states, then each timestep's sums."""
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
                # Same arithmetic, same order as FullCovarianceAccumulator.update().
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
                    if not all(torch.equal(st[k], rng_states[b][k]) for k in st):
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
                        e = eps_theta.detach().reshape(n, -1)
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
                    for k in range(n):
                        png = imgdir / f'{b * bs + k}.png'
                        tvu.save_image(imgs[k], str(png))
                        new_pngs.append(png)
                _crash_point(f'after_batch:{b}')
                if b + 1 == n_batches or time.monotonic() - last_commit >= checkpoint_minutes * 60:
                    if job is not None:
                        job.result()          # one checkpoint at a time; re-raises its errors
                    c = b + 1
                    rng_states[c] = get_rng(device)
                    job = pool.submit(commit, c, dict(rng_states), pending, new_pngs)
                    pending = {label: [] for label in labels}
                    new_pngs = []
                    last_commit = time.monotonic()
        if job is not None:
            job.result()
    finally:
        pool.shutdown(wait=True)   # a running checkpoint always finishes (also on Ctrl+C)

    if any(v != n_batches for v in nb.values()):
        raise RuntimeError(f'internal error: batches per timestep {nb} != {n_batches}')
    atomic_json(state / 'sampling_complete.json', {'batches': n_batches, 'images': N})


# ---------------------------------------------------------------- phase 2: centering
def finalize(state: Path, covdir: Path, labels, N: int, d: int):
    for li, label in enumerate(labels):
        final = covdir / f'covariance_t{label}.npy'
        src = acc_path(state, label)
        if final.is_file():               # done before an interruption
            if src.is_file():
                src.unlink()
                fsync_path(state)
            continue
        with np.load(src) as z:
            C, s, n = z['outer'], z['sum'], int(z['n'])
        if n != N:
            raise RuntimeError(f't={label}: collected {n} instead of {N}.')
        # Same in-place centering as FullCovarianceAccumulator.finish().
        mu = s / n
        for st in range(0, d, 128):
            en = min(st + 128, d)
            C[st:en, :] -= s[st:en, None] * mu[None, :]
            C[st:en, :] /= (n - 1)
        atomic_write(final, lambda f: np.save(f, C))
        del C
        src.unlink()
        fsync_path(state)
        _crash_point(f'finalize:{li}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', required=False, help='Original repository checkpoint (.pth)')
    p.add_argument('--outdir', required=False, help='Output directory for this model')
    p.add_argument('--config', default=None, help='Required: the config the checkpoint was trained with')
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--batch_size', type=int, default=256)
    p.add_argument('--num_images_per_t', type=int, default=10000)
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
    d = channels * size * size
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
                'image_dimensions': [channels, size, size], 'use_ema': a.use_ema,
                'cov_matmul_dtype': a.cov_matmul_dtype,
                'save_images_dir': str(imgdir.resolve()) if imgdir is not None else None}
    old = None if a.no_resume else read_json(state / 'run_identity.json')
    if old is not None:
        if old != identity:
            diff = sorted(k for k in set(identity) | set(old) if identity.get(k) != old.get(k))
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

    settings = {'script': Path(__file__).name, 'ckpt': str(ck),
                'config': str(Path(cfgpath).resolve()), 'label': a.label, 'num_images_per_t': N,
                'batch_size': bs, 'seed': a.seed, 'use_ema': a.use_ema,
                'sampler': SAMPLER,
                'num_timesteps': T, 'image_dimensions': [channels, size, size],
                'timestamps': labels, 'model_timestep_for_label': {str(v): int(k) for k, v in actual_to_label.items()},
                'covariance': 'sample centered, denominator N-1, full dimension; no projection',
                'matmul_dtype': a.cov_matmul_dtype,
                'covariance_storage_dtype': 'float64',
                'centered_population': 'across generated images at each native reverse state',
                'selected_heatmaps': heatmap_labels,
                'saved_images_dir': str(imgdir.resolve()) if imgdir is not None else None,
                'resumable': True, 'checkpoint_minutes': a.checkpoint_minutes}
    atomic_json(out / 'analysis_settings.json', settings)
    print(f'[INFO] model={a.ckpt} | device={device} | N={N} | d={d}')
    print(f'[INFO] snapshot labels={labels} | matrix storage: approx {len(labels) * 8 * d * d / 2**30:.2f} GiB '
          f'(+1 matrix while a checkpoint is written)')

    # ---- phase 1: sampling + running sums (resumable per batch)
    if not (state / 'sampling_complete.json').is_file():
        model = load_model_from_checkpoint(cfg, a.ckpt, device, a.use_ema)
        run_sampling(model, cfg, betas, labels, actual_to_label, (channels, size, d), N, bs, mm_dtype,
                     device, state, imgdir, a.seed, a.checkpoint_minutes)
        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # ---- phase 2: centering (resumable per timestep)
    print('[INFO] All predictions collected; finalizing centered sample covariance matrices...')
    finalize(state, covdir, labels, N, d)

    # ---- phase 3: Gaussian reference (redone as a whole if interrupted)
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
                plot_single_matrix(path, figdir, a.label, channels, size)
            for f in list(eigdir.glob(f'eigenvalues_t{label}.npy')) + list(figdir.glob(f'covariance_t{label}_*.png')):
                fsync_path(f)
            atomic_json(rpath, r)
            _crash_point(f'metrics:{li}')
        rows.append(r)
        print(f'[OK] t={label}: trace/d={r["cov_mean_variance"]:.5f} '
              f'sphericity={r["spectral_sphericity"]:.5f} corr_RMS={r["corr_offdiag_rms"]:.5f}', flush=True)
    plot_summary(rows, out, a.label, gaussian_metrics)
    # The summary CSV marks the run as complete (the sampling .sh scripts check it), so write it last, atomically.
    tmp = out / 'covariance_summary.csv.tmp'
    save_csv(tmp, rows)
    fsync_path(tmp)
    os.replace(tmp, out / 'covariance_summary.csv')
    fsync_path(out)
    if a.compare_outdir is not None:
        compare_runs(out, a.compare_outdir, a.label, a.compare_heatmaps)
    (state / 'run_identity.json').unlink()
    shutil.rmtree(state)
    print(f'[DONE] R02/R03 results in {out.resolve()}')


if __name__ == '__main__':
    main()
