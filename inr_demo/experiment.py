"""Train, score and cache runs; the tables the notebooks show.

    lab = Lab(vol)                                          # runs/R22.00/
    run = lab.train('fully3d', reg='tv_opt')                # or reuse a complete run of the same spec
    res = lab.analyze(run)                                  # every number and image the figures need

A run trains its networks while Snapshots keeps the in-brain volume every `interval` epochs; every
snapshot is then scored, and only the SSIM-peak and last volumes are kept (~30 MB a run):

    runs/R<R>/<reg>/<method>_e<epochs>_s<seed>/
        metrics.npz    epochs, per-slice per-TI SSIM / PSNR, whole-volume curves, gains
        volumes.npz    in-brain magnitudes at the peak and the last epoch, float16
        planes.npz     the centre planes at the peak and the last epoch
        history.npz    data term and regularizer per network and epoch
        run.json       the spec, the peak, timing and memory; written last (= complete)
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import evaluate as ev
from .recon import METHODS, reconstruct

REPO = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get('INR_DEMO_RUNS', REPO / 'runs'))
VERSION = 1

REGS = {'noreg': 0.0, 'tv_low': 1e-4, 'tv_opt': 3e-4}
REG_LABEL = {'noreg': 'no regularizer', 'tv_low': 'TV 1e-4', 'tv_opt': 'TV 3e-4'}


def _short(path):
    """A run's path relative to the run root's parent, for printing."""
    path = Path(path)
    try:
        return path.relative_to(RUNS.parent if path.is_relative_to(RUNS) else path.parents[3])
    except (ValueError, IndexError):
        return path


def reg_spec(reg):
    """'noreg' | 'tv_low' | 'tv_opt' | a TV weight -> (key, weight, label)."""
    if isinstance(reg, str):
        if reg not in REGS:
            raise ValueError(f"reg must be one of {list(REGS)} or a number, got {reg!r}")
        return reg, REGS[reg], REG_LABEL[reg]
    w = float(reg)
    for k, v in REGS.items():
        if v == w:
            return k, v, REG_LABEL[k]
    return f'tv{w:g}', w, f'TV {w:g}'


class Lab:
    """The volume, its scorer and the run cache of one undersampling."""

    def __init__(self, vol, root=None):
        self.vol = vol
        self.scorer = ev.Scorer(vol)
        self.root = Path(root or RUNS) / f'R{vol.R:.2f}'
        X, n_ti = vol.shape[:2]
        self.snapshot_bytes = n_ti * int(vol.brain.sum()) * 2

    def run_dir(self, method, reg, epochs, seed) -> Path:
        return self.root / reg_spec(reg)[0] / f'{method}_e{int(epochs)}_s{int(seed)}'

    def spec(self, method, reg, epochs, seed, interval):
        key, w, _ = reg_spec(reg)
        return dict(method=method, reg=key, reg_weight=w, tv=METHODS[method].tv if w else None,
                    epochs=int(epochs), seed=int(seed), interval=int(interval),
                    mask=self.vol.mask_file, R=self.vol.R, version=VERSION)

    @staticmethod
    def info(run) -> dict:
        p = Path(run) / 'run.json'
        return json.loads(p.read_text()) if p.exists() else None

    def train(self, method, reg='tv_opt', epochs=1000, seed=35, interval=10, chunk='auto',
              retrain=False, verbose=True) -> Path:
        """Train `method` (or reuse its complete run), score every snapshot, keep the peak."""
        run = self.run_dir(method, reg, epochs, seed)
        spec = self.spec(method, reg, epochs, seed, interval)
        info = self.info(run)
        if not retrain and info is not None and info['spec'] == spec:
            if verbose:
                print(f"[{method}] reusing {_short(run)}")
            return run
        if run.exists():
            shutil.rmtree(run)
        run.mkdir(parents=True)
        grid = ev.epoch_grid(int(epochs), int(interval))
        need = 1.1 * len(grid) * self.snapshot_bytes
        free = shutil.disk_usage(run).free
        if free < need:
            raise RuntimeError(f"{run} needs ~{need / 1e9:.1f} GB for {len(grid)} snapshots while "
                               f"training, {free / 1e9:.1f} GB free: raise interval, or point "
                               f"INR_DEMO_RUNS / Lab(root=...) somewhere roomier")

        snaps = ev.Snapshots(self.vol, grid, run / 'snapshots.npy')
        t0 = time.time()
        hist = reconstruct(self.vol, method, int(epochs), spec['reg_weight'], int(seed), chunk,
                           recorder=snaps, wants=snaps.wants, verbose=verbose)
        t_train = time.time() - t0

        sc = self.scorer
        E = len(grid)
        ssim = np.empty((E, *sc.shape[:2]))
        psnr = np.empty((E, *sc.shape[:2]))
        gain = np.empty(E)
        for i in range(E):
            out = sc.score(snaps.data[i])
            ssim[i], psnr[i], gain[i] = out['ssim'], out['psnr'], out['gain']
        vol_ssim = np.array([sc.volume_value(s) for s in ssim])
        vol_psnr = np.array([sc.volume_value(p) for p in psnr])
        ip = int(np.nanargmax(vol_ssim))
        keep = {'peak': ip, 'last': E - 1}
        np.savez(run / 'metrics.npz', epochs=np.asarray(grid), ssim=ssim, psnr=psnr, gain=gain,
                 vol_ssim=vol_ssim, vol_psnr=vol_psnr, nvox=sc.nvox)
        np.savez(run / 'volumes.npz', **{k: np.asarray(snaps.data[i]) for k, i in keep.items()},
                 epochs=np.array([grid[ip], grid[-1]]))
        np.savez(run / 'planes.npz', **{f'{k}_{ax}': snaps.planes[ax][i]
                                       for k, i in keep.items() for ax in 'xyz'},
                 centre=np.array([snaps.centre[a] for a in 'xyz']))
        np.savez(run / 'history.npz', dc=hist['dc'], reg=hist['reg'])
        del snaps
        (run / 'snapshots.npy').unlink()
        info = dict(spec=spec, peak_epoch=int(grid[ip]), peak_ssim=float(vol_ssim[ip]),
                    peak_psnr=float(vol_psnr[ip]), final_ssim=float(vol_ssim[-1]),
                    train_s=t_train, total_s=time.time() - t0, peak_gb=hist['peak_gb'],
                    chunks=sorted(set(c for c in hist['chunks'] if c)) or None,
                    n_networks=hist['n_networks'],
                    gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
        (run / 'run.json').write_text(json.dumps(info, indent=2))
        if verbose:
            print(f"[{method}] in-brain SSIM peak {info['peak_ssim']:.4f} at epoch {info['peak_epoch']}; "
                  f"trained in {t_train / 60:.1f} min, scored in {info['total_s'] - t_train:.0f} s")
        return run

    def analyze(self, run, tol=0.005) -> dict:
        """Every number and image of one run that the tables and figures use."""
        run = Path(run)
        info = self.info(run)
        if info is None:
            raise FileNotFoundError(f"{run} is not a complete run")
        m = np.load(run / 'metrics.npz')
        v = np.load(run / 'volumes.npz')
        p = np.load(run / 'planes.npz')
        h = np.load(run / 'history.npz')
        near = ev.near_peak(m['epochs'], m['ssim'], m['nvox'], m['vol_ssim'], tol)
        method = info['spec']['method']
        _, _, reg_label = reg_spec(info['spec']['reg'] if info['spec']['reg'] in REGS
                                   else info['spec']['reg_weight'])
        return dict(run=run, info=info, method=method, label=METHODS[method].label,
                    reg=info['spec']['reg'], reg_label=reg_label,
                    slices_per_net=METHODS[method].slices_per_net,
                    epochs=m['epochs'], ssim=m['vol_ssim'], psnr=m['vol_psnr'], near=near, tol=tol,
                    tv_peak=self.scorer.tv_excess(v['peak']), tv_last=self.scorer.tv_excess(v['last']),
                    planes={ax: p[f'peak_{ax}'].astype(np.float32) for ax in 'xyz'},
                    centre=dict(zip('xyz', p['centre'].tolist())),
                    dc=h['dc'], reg_hist=h['reg'])

    def runs(self, epochs=None, seed=None) -> list:
        """Every complete run under this lab's root."""
        out = []
        for j in sorted(self.root.glob('*/*/run.json')):
            s = json.loads(j.read_text())['spec']
            if (epochs is None or s['epochs'] == epochs) and (seed is None or s['seed'] == seed):
                out.append(j.parent)
        return out


# ------------------------------------------------------------------------ tables

def summary_table(results):
    import pandas as pd
    rows = []
    for r in results.values():
        n = r['near']
        i = list(r['epochs']).index(n['t_star'])
        rows.append({'arm': r['label'], 'regularizer': r['reg_label'],
                     'peak SSIM': round(n['peak'], 4), 'peak epoch': n['t_star'],
                     'PSNR @ peak [dB]': round(float(r['psnr'][i]), 2),
                     'final SSIM': round(float(r['ssim'][-1]), 4),
                     'near-peak slices @ peak': f"{int(n['near'].sum())}/{len(n['near'])}",
                     'TV excess x @ peak [%]': round(r['tv_peak']['whole']['x'], 1),
                     'TV excess in-plane @ peak [%]': round(r['tv_peak']['whole']['in'], 1),
                     'train [min]': round(r['info']['train_s'] / 60, 1),
                     'peak GPU [GB]': round(r['info']['peak_gb'], 1)})
    return pd.DataFrame(rows).set_index('arm')


def near_peak_table(results):
    import pandas as pd
    rows = []
    for r in results.values():
        n = r['near']
        width = np.nan_to_num(n['hi'] - n['lo'])
        q1, q3 = np.percentile(n['best'], [25, 75])
        rows.append({'arm': r['label'], 'volume peak epoch': n['t_star'], 'slices': len(n['planes']),
                     'near-peak @ volume peak': f"{int(n['near'].sum())} ({100 * n['near'].mean():.0f} %)",
                     'median regret @ peak [%]': round(100 * float(np.median(n['regret'])), 2),
                     'p95 regret @ peak [%]': round(100 * float(np.percentile(n['regret'], 95)), 2),
                     'worst regret @ peak [%]': round(100 * float(n['regret'].max()), 2),
                     'best epoch, median (IQR)': f"{np.median(n['best']):.0f} ({q1:.0f}-{q3:.0f})",
                     'median window [epochs]': round(float(np.median(width)), 0),
                     'p95 stop window [epochs]': f"{n['W']:.0f}{'+' if n['W_open'] else ''}",
                     'windows open at the end': int(n['open'].sum())})
    return pd.DataFrame(rows).set_index('arm')


def tv_table(results):
    import pandas as pd
    rows = []
    for r in results.values():
        row = {'arm': r['label']}
        for when, tv in (('peak', r['tv_peak']), ('last', r['tv_last'])):
            for ax, name in (('x', 'x (through)'), ('y', 'Vy'), ('z', 'Vz'), ('in', 'in-plane')):
                row[f'{name} @ {when}'] = round(tv['whole'][ax], 1)
        per = r['slices_per_net']
        row['seam bump @ peak [pp]'] = (round(ev.seam_bump(r['tv_peak']['profile']['x'], per), 1)
                                        if per and per > 1 else None)
        rows.append(row)
    return pd.DataFrame(rows).set_index('arm')


def regularization_table(lab, epochs=None, seed=None, tol=0.005):
    """One row per complete run of the lab: method x regularization."""
    import pandas as pd
    rows = []
    for run in lab.runs(epochs, seed):
        r = lab.analyze(run, tol)
        n = r['near']
        rows.append({'method': r['label'], 'regularizer': r['reg_label'],
                     'weight': r['info']['spec']['reg_weight'], 'epochs': r['info']['spec']['epochs'],
                     'seed': r['info']['spec']['seed'], 'peak SSIM': round(n['peak'], 4),
                     'peak epoch': n['t_star'], 'final SSIM': round(float(r['ssim'][-1]), 4),
                     'drop after peak': round(n['peak'] - float(r['ssim'][-1]), 4),
                     'near-peak @ peak': f"{int(n['near'].sum())}/{len(n['near'])}",
                     'TV x @ peak [%]': round(r['tv_peak']['whole']['x'], 1),
                     'TV in-plane @ peak [%]': round(r['tv_peak']['whole']['in'], 1)})
    if not rows:
        return pd.DataFrame()
    order = {m.label: i for i, m in enumerate(METHODS.values())}
    df = pd.DataFrame(rows)
    df = df.sort_values(['method', 'weight'], key=lambda c: c.map(order) if c.name == 'method' else c)
    return df.set_index(['method', 'regularizer'])
