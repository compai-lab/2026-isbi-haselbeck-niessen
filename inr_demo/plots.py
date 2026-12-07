"""The notebooks' figures. Colours are Okabe & Ito (colour-blind safe); every method keeps its colour,
line style and marker in every figure.

Method comparison   plot_curves, plot_images, plot_near_peak, plot_tv_excess
Regularization      plot_reg_curves, plot_reg_summary, plot_reg_images
Accumulation        plot_chunk_sweep, plot_accumulation_curves

`results` is {method: Lab.analyze(run)}; the regularization figures take {method: {reg: ...}}.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .evaluate import seam_bump  # noqa: F401  (re-exported for the notebooks)
from .experiment import REGS

C = {'slicewise': '#0072B2', 'blockwise': '#E69F00', 'fully3d': '#009E73'}
LS = {'slicewise': '-', 'blockwise': '--', 'fully3d': '-.'}
MK = {'slicewise': 'o', 'blockwise': 's', 'fully3d': '^'}
INK, MUTED, GRID = '#1a1a1a', '#6b6b6b', '#d8d8d8'
LIGHT = '#c4c4c4'                     # slices whose window misses the volume peak
REG_SHORT = {'noreg': 'none', 'tv_low': 'TV 1e-4', 'tv_opt': 'TV 3e-4'}
REG_TINT = {'noreg': 0.62, 'tv_low': 0.32, 'tv_opt': 0.0}     # stronger TV, deeper colour

# BrainWeb stores x from the neck up: reversing the rows of the coronal and sagittal cuts puts
# superior at the top.
SUPERIOR_LAST = True
X_LABEL = 'x slice (inferior → superior)'


def setup_style():
    plt.rcParams.update({
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'axes.edgecolor': GRID, 'axes.linewidth': 0.8, 'axes.labelcolor': INK,
        'axes.titlesize': 10.5, 'axes.labelsize': 9.5, 'axes.titleweight': 'medium',
        'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
        'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False,
        'legend.fontsize': 8.5, 'font.size': 9.5, 'grid.color': GRID, 'grid.linewidth': 0.6,
        'text.color': INK, 'figure.dpi': 110, 'savefig.dpi': 150})


def recess(ax, y=True, x=False):
    ax.grid(axis='both' if (x and y) else ('y' if y else 'x'), alpha=0.55, zorder=0)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)


def tint(hex_color, t=0.5):
    from matplotlib.colors import to_rgb
    c = np.array(to_rgb(hex_color))
    return tuple(c + (1 - c) * t)


# ------------------------------------------------------------------------ images

def _ref_planes(scorer, centre, ti):
    r = scorer.ref
    return {'x': r[centre['x'], ti], 'y': r[:, ti, centre['y'], :], 'z': r[:, ti, :, centre['z']]}


def _brain_planes(scorer, centre):
    b = scorer.brain
    return {'x': b[centre['x']], 'y': b[:, centre['y'], :], 'z': b[:, :, centre['z']]}


def _orient(img, axis):
    return img[::-1] if SUPERIOR_LAST and axis != 'x' else img


def _show(ax, img, vmax, label=None, title=None):
    ax.imshow(img, cmap='gray', vmin=0, vmax=vmax, interpolation='nearest')
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title)
    if label:
        ax.set_ylabel(label, fontsize=8.5)


def _plane_names(centre):
    return {'x': f"axial (x = {centre['x']})", 'y': f"coronal (y = {centre['y']})",
            'z': f"sagittal (z = {centre['z']})"}


def _error_scale(errs):
    return float(np.percentile(np.concatenate([e.ravel() for e in errs]), 99))


def plot_images(results, scorer, ti=7, error=False):
    """The reference and every method at its SSIM peak: the three orthogonal planes through the
    brain's centre, superior up, each method on the reference's scale (the gain SSIM applies).
    `error=True` shows |recon - reference| inside the brain, where it is scored, on one grey
    scale shared by every method (white: the 99th percentile of their errors)."""
    r0 = next(iter(results.values()))
    centre = r0['centre']
    ref = _ref_planes(scorer, centre, ti)
    inb = _brain_planes(scorer, centre)
    vmax = float(np.percentile(scorer.ref[:, ti][scorer.brain], 99.5))
    rows = [('Reference', ref)]
    for r in results.values():
        g = r['tv_peak']['gain']
        rows.append((f"{r['label']}\nepoch {r['near']['t_star']}, SSIM {r['near']['peak']:.3f}",
                     {ax: r['planes'][ax][ti] * g for ax in 'xyz'}))
    top = {ax: vmax for ax in 'xyz'}
    if error:
        errs = [np.abs(v[ax] - ref[ax])[inb[ax]] for _, v in rows[1:] for ax in 'xyz']
        emax = _error_scale(errs)
    X, _, vy, vz = scorer.shape
    fig, axes = plt.subplots(len(rows), 3, figsize=(9.5, 2.55 * len(rows)),
                             gridspec_kw=dict(width_ratios=[vz, vz, vy]))
    names = _plane_names(centre)
    for i, (label, planes) in enumerate(rows):
        for j, ax_name in enumerate('xyz'):
            img, vm = planes[ax_name], top[ax_name]
            if error and i > 0:
                img, vm = np.abs(img - ref[ax_name]) * inb[ax_name], emax
            _show(axes[i, j], _orient(img, ax_name), vm, label if j == 0 else None,
                  names[ax_name] if i == 0 else None)
    fig.suptitle(f"TI {ti + 1} at each method's SSIM peak" +
                 (f" — |error| in the brain, one grey scale (white = {100 * emax / vmax:.0f} % of the "
                  f"reference's bright end)" if error else ''), x=0.01, ha='left')
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------ method comparison

def plot_curves(results):
    """Whole-volume in-brain SSIM and PSNR against epoch; the marker is each method's SSIM peak."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, key, name in ((axes[0], 'ssim', 'SSIM (brain)'), (axes[1], 'psnr', 'PSNR (brain) [dB]')):
        for m, r in results.items():
            x, y = r['epochs'], r[key]
            ax.plot(x, y, color=C[m], ls=LS[m], lw=1.6, label=r['label'])
            i = int(np.nanargmax(r['ssim']))
            ax.plot(x[i], y[i], marker=MK[m], ms=7, color=C[m], mec='white', mew=1.2, zorder=4)
        ax.set_xlabel('epoch')
        ax.set_ylabel(name)
        recess(ax)
    _ssim_ylim(axes[0], [r['ssim'] for r in results.values()])
    axes[0].legend(loc='lower right')
    fig.suptitle('Whole-volume quality against epoch (marker: the SSIM peak)', x=0.01, ha='left')
    fig.tight_layout()
    return fig


def _ssim_ylim(ax, curves):
    lo = min(np.nanmin(c[len(c) // 20:]) for c in curves)
    hi = max(np.nanmax(c) for c in curves)
    ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))


def plot_near_peak(results, tol=0.005):
    """Top: one panel per method, every in-brain x-slice's near-peak window (bar: the epochs at
    which its SSIM is >= (1 - tol) of its own best; dot: its best epoch); dashed: the whole-volume
    peak, the one epoch the volume stops at. Coloured bars are near-peak there, grey ones are not;
    a caret marks a window still open at the last epoch.
    Bottom: what stopping at the volume peak costs each slice, against x."""
    n = len(results)
    fig = plt.figure(figsize=(max(11, 3.6 * n), 7.8))
    gs = fig.add_gridspec(2, n, height_ratios=[1.35, 1], hspace=0.45, wspace=0.08, top=0.83)
    top = [fig.add_subplot(gs[0, j]) for j in range(n)]
    for ax in top[1:]:
        ax.sharey(top[0])
    emax = max(r['near']['epochs'][-1] for r in results.values())
    for ax, (m, res) in zip(top, results.items()):
        r = res['near']
        x, near = r['planes'], r['near']
        ax.vlines(x[~near], r['lo'][~near], r['hi'][~near], color=LIGHT, lw=1.5)
        ax.vlines(x[near], r['lo'][near], r['hi'][near], color=C[m], lw=1.5)
        ax.scatter(x, r['best'], s=8, color=INK, zorder=3, linewidths=0)
        if r['open'].any():
            ax.scatter(x[r['open']], r['hi'][r['open']], marker='^', s=14, color=MUTED, zorder=3)
        ax.axhline(r['t_star'], color=INK, ls='--', lw=1)
        ax.set_title(f"{res['label']}\n{int(near.sum())}/{len(near)} slices near-peak at epoch {r['t_star']}")
        ax.set_xlabel(X_LABEL)
        recess(ax)
        if ax is not top[0]:
            plt.setp(ax.get_yticklabels(), visible=False)
    top[0].set_ylabel('epoch')
    elo = min(min(np.nanmin(r['near']['lo']), r['near']['best'].min(), r['near']['t_star'])
              for r in results.values())
    pad = 0.05 * (emax - elo or 1)
    top[0].set_ylim(max(elo - pad, -pad), emax + pad)
    handles = [Line2D([], [], color=MUTED, lw=1.5, label=f"window: SSIM >= {100 * (1 - tol):g} % of the slice's best"),
               Line2D([], [], color=LIGHT, lw=1.5, label='window misses the volume peak'),
               Line2D([], [], color=INK, marker='o', ls='', ms=3.5, label="slice's best epoch"),
               Line2D([], [], color=INK, ls='--', lw=1, label='whole-volume SSIM peak'),
               Line2D([], [], color=MUTED, marker='^', ls='', ms=4, label='still near-peak at the last epoch')]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 0.955), ncol=5, fontsize=8)

    bot = fig.add_subplot(gs[1, :])
    for m, res in results.items():
        r = res['near']
        bot.plot(r['planes'], 100 * r['regret'], color=C[m], ls=LS[m], lw=1.4, marker=MK[m],
                 ms=3, markevery=6, label=f"{res['label']} (epoch {r['t_star']})")
    bot.axhline(100 * tol, color=MUTED, lw=1, ls=':')
    bot.annotate(f'near-peak: below {100 * tol:g} %', (0.005, 100 * tol), xycoords=('axes fraction', 'data'),
                 ha='left', va='bottom', fontsize=7.5, color=MUTED)
    bot.set_xlabel(X_LABEL)
    bot.set_ylabel("below the slice's own best\nat the volume peak [%]")
    bot.set_ylim(bottom=0)
    bot.legend(loc='upper center', ncol=min(n, 3))
    recess(bot)
    fig.suptitle('Near-peak per slice: which slices are close to their own best when the whole '
                 'volume stops at its peak', x=0.01, ha='left', y=0.99)
    return fig


def _rough_smooth(ax, right=False):
    x, dx, ha = (1, -4, 'right') if right else (0, 4, 'left')
    ax.annotate('rough', (x, 1), xycoords='axes fraction', xytext=(dx, -4), textcoords='offset points',
                ha=ha, va='top', fontsize=7, color=MUTED)
    ax.annotate('smooth', (x, 0), xycoords='axes fraction', xytext=(dx, 4), textcoords='offset points',
                ha=ha, va='bottom', fontsize=7, color=MUTED)


def plot_tv_excess(results):
    """Left: whole-volume TV excess at each method's SSIM peak, through-plane (x) and in-plane
    (mean of Vy and Vz). Right: the excess against x at
    the SSIM peak, through-plane (one value per slice boundary) and in-plane; dotted verticals: the
    block seams of the block-wise fit."""
    fig = plt.figure(figsize=(12, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.6], hspace=0.35, wspace=0.22)
    bar = fig.add_subplot(gs[:, 0])
    px = fig.add_subplot(gs[0, 1])
    pin = fig.add_subplot(gs[1, 1], sharex=px, sharey=px)
    w = 0.38
    vals = []
    for i, (m, r) in enumerate(results.items()):
        for kind, off in (('x', -w / 2), ('in', w / 2)):
            v = r['tv_peak']['whole'][kind]
            bar.bar(i + off, v, width=w - 0.04, color=C[m] if kind == 'x' else tint(C[m], 0.5), linewidth=0)
            vals.append(v)
    bar.axhline(0, color=INK, lw=0.8)
    bar.set_xticks(range(len(results)), [r['label'].replace(' (', '\n(') for r in results.values()],
                   fontsize=7.5)
    bar.set_ylabel('TV excess, recon over reference [%]')
    bar.set_title('whole volume')
    bar.legend(handles=[Patch(color=MUTED, label='through-plane (x)'),
                        Patch(color=tint(MUTED, 0.5), label='in-plane (Vy, Vz)')],
               loc='best', fontsize=7.5)
    recess(bar)
    for ax, kind, title, off in ((px, 'x', 'through-plane (x), per slice boundary', 0.5),
                                 (pin, 'in', 'in-plane (mean of Vy and Vz), per slice', 0.0)):
        for m, r in results.items():
            p = r['tv_peak']['profile'][kind]
            ax.plot(np.arange(len(p)) + off, p, color=C[m], ls=LS[m], lw=1.3, label=r['label'])
            vals.append(p[np.isfinite(p)])
            per = r['slices_per_net']
            fin = np.flatnonzero(np.isfinite(p))
            if per and per > 1 and fin.size:
                for s in range(per, len(p) + 1, per):          # seams where the profile exists
                    if fin[0] <= s - 0.5 <= fin[-1] + 1:
                        ax.axvline(s - 0.5, color=C[m], lw=0.7, ls=':', alpha=0.6, zorder=0)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(title)
        ax.set_ylabel('TV excess [%]')
        recess(ax)
    pin.set_xlabel(X_LABEL)
    px.legend(loc='best', fontsize=7.5, ncol=min(3, len(results)))
    v = np.concatenate([np.atleast_1d(np.asarray(x, float)) for x in vals])
    v = v[np.isfinite(v)]
    lo, hi = min(v.min(), 0), max(v.max(), 0)
    pad = 0.08 * (hi - lo or 1)
    for ax in (bar, px):
        ax.set_ylim(lo - pad, hi + pad)
    for ax in (bar, px, pin):
        _rough_smooth(ax)
    fig.suptitle('TV excess at the SSIM peak: positive = roughness the fit invented, negative = '
                 'detail it smoothed away', x=0.01, ha='left')
    return fig


# ------------------------------------------------------------------------ regularization

def _regs(by_reg):
    return [k for k in REGS if k in by_reg]


def plot_reg_curves(res):
    """One panel per method: whole-volume SSIM against epoch for every regularization trained,
    peak marked. Without TV the fit peaks and then fits the noise; TV flattens the decline."""
    n = len(res)
    fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 3.6), sharey=True, squeeze=False)
    axes = axes[0]
    curves = []
    for ax, (m, by_reg) in zip(axes, res.items()):
        for reg in _regs(by_reg):
            r = by_reg[reg]
            col = tint(C[m], REG_TINT[reg])
            ax.plot(r['epochs'], r['ssim'], color=col, lw=1.6, label=REG_SHORT[reg])
            i = int(np.nanargmax(r['ssim']))
            ax.plot(r['epochs'][i], r['ssim'][i], marker=MK[m], ms=7, color=col, mec='white', mew=1.2, zorder=4)
            curves.append(r['ssim'])
        ax.set_title(next(iter(by_reg.values()))['label'])
        ax.set_xlabel('epoch')
        ax.legend(loc='lower right', title='regularizer', title_fontsize=8)
        recess(ax)
    axes[0].set_ylabel('SSIM (brain)')
    _ssim_ylim(axes[0], curves)
    fig.suptitle('Whole-volume SSIM against epoch per regularization (marker: the peak)', x=0.01, ha='left')
    fig.tight_layout()
    return fig


def plot_reg_summary(res):
    """Against the TV weight, one line per method: the peak SSIM, how much SSIM the run loses
    from its peak to its last epoch, and the TV excess at the peak (through-plane and in-plane)."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    regs = [k for k in REGS if any(k in b for b in res.values())]
    xs = np.arange(len(regs))
    panels = [('peak SSIM', lambda r: r['near']['peak']),
              ('SSIM lost, peak to last epoch', lambda r: r['near']['peak'] - float(r['ssim'][-1])),
              ('TV excess through-plane (x) @ peak [%]', lambda r: r['tv_peak']['whole']['x']),
              ('TV excess in-plane @ peak [%]', lambda r: r['tv_peak']['whole']['in'])]
    for ax, (title, f) in zip(axes, panels):
        for m, by_reg in res.items():
            y = [f(by_reg[k]) if k in by_reg else np.nan for k in regs]
            ax.plot(xs, y, color=C[m], ls=LS[m], marker=MK[m], ms=6, lw=1.5,
                    label=next(iter(by_reg.values()))['label'])
        ax.set_xticks(xs, [REG_SHORT[k] for k in regs])
        ax.set_title(title, fontsize=9.5)
        if 'TV' in title:
            ax.axhline(0, color=INK, lw=0.8)
            _rough_smooth(ax, right=True)
        recess(ax)
    axes[0].legend(loc='best', fontsize=8)
    fig.suptitle('What TV buys each method', x=0.01, ha='left')
    fig.tight_layout()
    return fig


def plot_reg_images(res, scorer, ti=7, plane='y', error=False):
    """One plane (default coronal: it cuts across the x-slices) at every run's SSIM peak, a row
    per method and a column per regularization, the reference first."""
    regs = [k for k in REGS if any(k in b for b in res.values())]
    r0 = next(iter(next(iter(res.values())).values()))
    centre = r0['centre']
    ref = _orient(_ref_planes(scorer, centre, ti)[plane], plane)
    inb = _orient(_brain_planes(scorer, centre)[plane], plane)
    vmax = float(np.percentile(scorer.ref[:, ti][scorer.brain], 99.5))
    grid = {(m, k): _orient(b[k]['planes'][plane][ti] * b[k]['tv_peak']['gain'], plane)
            for m, b in res.items() for k in regs if k in b}
    emax = _error_scale([np.abs(v - ref)[inb] for v in grid.values()]) if error else None
    h, w = ref.shape
    n_r, n_c = len(res), len(regs) + 1
    fig, axes = plt.subplots(n_r, n_c, figsize=(2.3 * n_c * w / h + 0.6, 2.3 * n_r + 0.5), squeeze=False)
    for i, (m, by_reg) in enumerate(res.items()):
        _show(axes[i, 0], ref if i == 0 else np.zeros_like(ref), vmax,
              next(iter(by_reg.values()))['label'], 'Reference' if i == 0 else None)
        if i > 0:
            axes[i, 0].set_facecolor('white')
            axes[i, 0].images[0].set_visible(False)
        for j, k in enumerate(regs, 1):
            ax = axes[i, j]
            if (m, k) not in grid:
                ax.axis('off')
                continue
            img = np.abs(grid[m, k] - ref) * inb if error else grid[m, k]
            _show(ax, img, emax if error else vmax, None, REG_SHORT[k] if i == 0 else None)
            r = by_reg[k]
            ax.text(0.03, 0.03, f"SSIM {r['near']['peak']:.3f}", transform=ax.transAxes, fontsize=7,
                    color='white', va='bottom', ha='left',
                    bbox=dict(facecolor='black', alpha=0.65, pad=1.5, linewidth=0))
    fig.suptitle(f"{_plane_names(centre)[plane]}, TI {ti + 1}, at each run's SSIM peak" +
                 (f" — |error| in the brain (white = {100 * emax / vmax:.0f} % of the reference's bright end)"
                  if error else ''), x=0.01, ha='left')
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------ gradient accumulation

def plot_chunk_sweep(df, model=None):
    """Measured peak GPU memory and time per epoch against the chunk size (slices per
    forward/backward). `model` = Reconstructor.chunk_info: draws the auto-chunk's linear memory
    model and, when it is on the scale, its budget. `df` has columns chunk, peak_gb, s_per_epoch
    (NaN where out of memory)."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    ok = df['peak_gb'].notna()
    a.plot(df['chunk'][ok], df['peak_gb'][ok], color=C['fully3d'], marker='^', lw=0, ms=7,
           label='measured', zorder=4)
    top = float(df['peak_gb'].max())
    if model is not None and model.get('source') == 'auto':
        c = np.linspace(1, df['chunk'].max(), 200)
        a.plot(c, model['resident_gb'] + model['adam_gb'] + model['per_slice_gb'] * c, color=MUTED,
               ls=':', lw=1.4, label='model from two probes')
        if model['budget_gb'] < 1.5 * top:
            a.axhline(model['budget_gb'], color=INK, ls='--', lw=1, label=f"budget ({model['budget_gb']:.0f} GB)")
        else:
            a.annotate(f"budget {model['budget_gb']:.0f} GB: everything fits", (0.98, 0.04),
                       xycoords='axes fraction', ha='right', fontsize=8, color=MUTED)
    if (~ok).any():
        a.scatter(df['chunk'][~ok], np.full((~ok).sum(), top), marker='x', color=INK,
                  label='out of memory', zorder=4)
    a.set_xlabel('chunk [slices]')
    a.set_ylabel('peak GPU memory [GB]')
    a.set_ylim(bottom=0)
    a.legend(loc='upper left', fontsize=8)
    recess(a)
    b.plot(df['chunk'][ok], df['s_per_epoch'][ok], color=C['fully3d'], marker='^', lw=1.6)
    b.set_xscale('log', base=2)
    b.set_xticks(df['chunk'], [str(int(c)) for c in df['chunk']])
    b.set_xlabel('chunk [slices]')
    b.set_ylabel('time per epoch [s]')
    b.set_ylim(bottom=0)
    recess(b)
    fig.suptitle('Memory against time: the chunk size changes only these, never the gradient',
                 x=0.01, ha='left')
    fig.tight_layout()
    return fig


def plot_accumulation_curves(histories, ref='full batch'):
    """Left: the loss (data term + weighted TV) per epoch of every run in `histories`
    {label: loss (E,)}. Right: each run's relative difference from `ref`. tiny-cuda-nn's backward
    sums with atomics in no fixed order, so even two full-batch runs drift apart from round-off:
    a chunked run matches only as closely as that."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.6))
    base = np.asarray(histories[ref])
    cols = [INK, C['fully3d'], C['blockwise'], C['slicewise'], MUTED]
    styles = ['-', '--', '-.', ':', '-']
    for (label, h), col, ls in zip(histories.items(), cols, styles):
        h = np.asarray(h)
        a.plot(h, color=col, ls=ls, lw=1.4, label=label)
        if label != ref:
            b.plot(np.abs(h - base) / base, color=col, ls=ls, lw=1.2, label=label)
    a.set_yscale('log')
    a.set_xlabel('epoch')
    a.set_ylabel('loss')
    a.legend(loc='upper right', fontsize=8)
    recess(a)
    b.set_yscale('log')
    b.set_ylim(1e-9, 3)                  # exact agreement (0) is off the bottom
    b.set_xlabel('epoch')
    b.set_ylabel(f'|loss - loss({ref})| / loss({ref})')
    b.legend(loc='lower right', fontsize=8)
    recess(b)
    fig.suptitle('Training with and without gradient accumulation', x=0.01, ha='left')
    fig.tight_layout()
    return fig
