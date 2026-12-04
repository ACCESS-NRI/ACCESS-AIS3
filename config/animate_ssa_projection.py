"""Animated Antarctic map of one SSA projection run, 2019-2300: ice speed, grounding line, collapsing
ice shelves and the sea-level curve.

  python animate_ssa_projection.py [--exp ssp585_cesm2_ref_ref_collapse] [--sub 3] [--fps 30] [--test]
  python animate_ssa_projection.py --set scenarios     SSP1-2.6 vs SSP5-8.5 + collapse, ice speed
  python animate_ssa_projection.py --set attribution   SSP5-8.5 ocean-only / SMB-only / both, thickness change

Stages (one batch job, launch_animate_ssa_projection.pbs):
  1. regrid  barycentric weights from the SSA mesh to a 2.5 km grid, then per integer year the
             log10 speed, ice presence and ocean levelset on that grid (float16 memmaps in WORK)
  2. frames  PNGs (1920x1080) in parallel, --sub frames per model year, fields linear in time
             between years (so collapsing shelves fade out over one year)
  3. encode  ffmpeg/libx264 -> docs/figures/anim_ssa_<exp|set>.mp4 and _poster.png (refuses to overwrite)

--test regrids only a few years and writes stills to WORK_test/ (no video).

Data: annual history files models/AIS3_proj_ssa_<exp>_<t0>-<t1>_history.npz, integer years only
(collapse runs also hold Y.1 samples, skipped). Year 2019 uses the first sample (2019.1).
Ice presence = inside the fixed 2019 ice front and not yet removed (cumulative `collapsed_at` over
chunks, for collapse runs). Sea level: models/proj_ssa_sle_series.csv (ISMIP-convention VAF, mm,
+ = rise), plotted minus ctrl. Floating area: the history scalar.
"""
import os
import re
import sys
import glob
import argparse
import subprocess
import multiprocessing as mp
import numpy as np

ROOT = '/g/data/au88/jh7060/ACCESS-AIS3'
MODEL_DIR = f'{ROOT}/models'
FIG_DIR = f'{ROOT}/docs/figures'
SLE_CSV = f'{MODEL_DIR}/proj_ssa_sle_series.csv'
RENDER_TAG = 'v2'   # bump when the look changes: frames are cached per tag
WORK_ROOT = os.environ.get('AIS3_ANIM_WORK', '/scratch/au88/jh7060/ais3_anim')

XLIM, YLIM, DX = (-2750.0, 2800.0), (-2300.0, 2350.0), 2.5     # km
W, H, DPI = 1920, 1080, 100
LOGV = (0.0, 3.5)                                                # 1 .. ~3200 m/yr

# palette (dark)
BG = '#060a12'          # page and open ocean
INK = '#eef2f7'
INK2 = '#8b97a8'
INK3 = '#4a5668'
GHOST = '#34486a'       # 2019 ice-front outline
REMOVED = '#3a2244'     # ice inside the 2019 front that the run has removed (collapse runs)
GL = '#ffb454'          # grounding line, sea-level curve
SPEED = ['#14223a', '#1b3557', '#1d4f7e', '#1f71a3', '#2a9bb8', '#5cc8d2', '#a6ebe6', '#e6fbf6', '#ffffff']

LABELS = {
    'ssp585_cesm2_ref_ref_collapse': ('SSP5-8.5 with ice-shelf collapse',
                                      'CESM2-WACCM ocean and SMB forcing, ISMIP7 collapse masks'),
    'ssp585_cesm2_ref_ref': ('SSP5-8.5', 'CESM2-WACCM ocean and SMB forcing'),
    'ssp126_cesm2_ref_ref': ('SSP1-2.6', 'CESM2-WACCM ocean and SMB forcing'),
    'ssp585_cesm2_high_ref': ('SSP5-8.5, high melt', 'CESM2-WACCM ocean and SMB forcing'),
    'ssp585_cesm2_ref_ref_collapse_coupledN_p3_hm4000': ('SSP5-8.5 with ice-shelf collapse',
                                                         'CESM2-WACCM ocean and SMB forcing, ISMIP7 collapse masks'),
}
NOTE_COLLAPSE = ('Fixed calving front; shelves removed where the ISMIP7 mask says, and any ice\n'
                 'cut off from grounded ice with them. Sea level from volume above flotation.')
NOTES = {   # footer for runs that need more than NOTE_COLLAPSE
    'ssp585_cesm2_ref_ref_collapse_coupledN_p3_hm4000': (
        'Fixed calving front; shelves removed where the ISMIP7 mask says, and any ice cut off\n'
        'from grounded ice with them. Sea level from volume above flotation. The run ends in\n'
        '2199, when Denman Glacier\'s grounding line runs away numerically in its deep trough.'),
}


def sle_series(exp, years):
    """Sea level (mm, + = rise) minus the run's control at integer years; NaN past the run's end.
    October runs: models/proj_ssa_sle_series.csv (ISMIP-convention VAF). Others (v2 set): ISSM
    IceVolumeAboveFloatation from the history scalars, minus the control that proj_v2_sle_table.py pairs
    with the run, exactly as plot_proj_v2.py draws them."""
    import pandas as pd
    s = pd.read_csv(SLE_CSV).set_index('year')
    if exp in s:
        return (s[exp] - s['ctrl']).reindex(years).values
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    argv, sys.argv = sys.argv, sys.argv[:1]     # the module parses sys.argv at import
    try:
        import proj_v2_sle_table as T
    finally:
        sys.argv = argv
    ctrl = {run: c for _, run, c in T.ROWS}.get(exp)
    if ctrl is None:
        ctrl = {run.replace('_collapse', ''): c for _, run, c in T.ROWS}.get(exp.replace('_collapse', ''))
    a, b = T.series(exp), (T.series(ctrl) if ctrl else None)
    if a is None or b is None:
        return np.full(len(years), np.nan)
    (ta, va), (tb, vb) = a, b
    sa = -(va - va[0]) * T.K
    sb = -(vb - vb[0]) * T.K
    yrs = np.asarray(years, dtype=float)
    out = np.interp(yrs, ta, sa) - np.interp(yrs, tb, sb)
    out[(yrs > ta[-1] + 1e-6) | (yrs > tb[-1] + 1e-6)] = np.nan
    return out


# ------------------------------------------------------------------------------------------- regrid
def history_files(exp):
    out = []
    for f in glob.glob(f'{MODEL_DIR}/AIS3_proj_ssa_{exp}_*_history.npz'):
        m = re.fullmatch(rf'AIS3_proj_ssa_{re.escape(exp)}_(\d+)-(\d+)_history\.npz', os.path.basename(f))
        if m and int(m.group(2)) > int(m.group(1)):
            out.append((int(m.group(1)), int(m.group(2)), f))
    out.sort()
    for (a0, a1, _), (b0, _, _) in zip(out, out[1:]):
        assert a1 == b0, f'gap/overlap in history chunks: {a0}-{a1} then {b0}'
    return out


def grid():
    gx = np.arange(XLIM[0], XLIM[1] + DX / 2, DX)
    gy = np.arange(YLIM[0], YLIM[1] + DX / 2, DX)
    return gx, gy


def weights(work):
    # mesh -> grid weights are the same for every run: one file under WORK_ROOT (older per-run
    # copies in <work>/weights.npz are used if present)
    f = f'{work}/weights.npz'
    if not os.path.exists(f):
        f = f'{WORK_ROOT}/weights_dx{DX:g}.npz'
    if os.path.exists(f):
        d = np.load(f)
        return d['idx'], d['w'], d['il0']
    import netCDF4
    import matplotlib.tri as mtri
    nc = netCDF4.Dataset(f'{MODEL_DIR}/AIS3_proj_ssa_init.nc')
    x = np.asarray(nc['mesh']['x'][:], dtype=float).ravel() / 1e3
    y = np.asarray(nc['mesh']['y'][:], dtype=float).ravel() / 1e3
    el = np.asarray(nc['mesh']['elements'][:]).astype(np.int64) - 1
    il0 = np.asarray(nc['mask']['ice_levelset'][:], dtype=float).ravel()
    nc.close()
    gx, gy = grid()
    GX, GY = np.meshgrid(gx, gy)
    print(f'trifinder: {len(el)} triangles, {GX.size} grid points', flush=True)
    ti = mtri.Triangulation(x, y, el).get_trifinder()(GX.ravel(), GY.ravel())
    inside = ti >= 0
    v = el[np.where(inside, ti, 0)]
    x1, x2, x3 = x[v[:, 0]], x[v[:, 1]], x[v[:, 2]]
    y1, y2, y3 = y[v[:, 0]], y[v[:, 1]], y[v[:, 2]]
    px, py = GX.ravel(), GY.ravel()
    det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    l1 = ((y2 - y3) * (px - x3) + (x3 - x2) * (py - y3)) / det
    l2 = ((y3 - y1) * (px - x3) + (x1 - x3) * (py - y3)) / det
    w = np.stack([l1, l2, 1 - l1 - l2], axis=1).astype(np.float32)
    w[~inside] = np.nan
    tmp = f'{f[:-4]}.{os.getpid()}.tmp.npz'
    np.savez(tmp, idx=v.astype(np.int32), w=w, il0=il0)
    os.replace(tmp, f)    # atomic: two jobs may build it at once
    print(f'weights: {inside.mean():.1%} of grid inside the mesh', flush=True)
    return v.astype(np.int32), w, il0


def to_grid(vals, idx, w, shape):
    return (vals[idx] * w).sum(axis=1).reshape(shape)


FIELDS = ('logv', 'ice', 'ol', 'dH')


def regrid(exp, work, years_wanted=None, fields=('logv', 'ice', 'ol')):
    """Write per-field memmaps (n_years, ny, nx) float16 and meta.npz (years, floating area, sea level).
    Only fields whose .npy is missing are computed, so adding a field later reuses the rest.
    dH = thickness minus the 2019 thickness (first sample), differenced on the mesh before regridding."""
    meta_f = f'{work}/meta.npz'
    todo = [k for k in fields if not os.path.exists(f'{work}/{k}.npy')]
    if os.path.exists(meta_f) and not todo:
        return
    if os.path.exists(meta_f):
        years = [int(y) for y in np.load(meta_f)['years']]
    idx, w, il0 = weights(work)
    gx, gy = grid()
    shape = (len(gy), len(gx))
    files = history_files(exp)
    assert files and files[0][0] == 2019, files[:1]
    # cumulative removal time over all chunks (collapse runs); inf = never removed
    removed = np.full(il0.shape, np.inf)
    for _, _, f in files:
        d = np.load(f)
        if 'collapsed_at' in d.files:
            c = d['collapsed_at'].astype(float)
            m = np.isfinite(c)
            removed[m] = np.minimum(removed[m], c[m])
    if not os.path.exists(meta_f):
        years = list(range(2019, files[-1][1] + 1))
        if years_wanted:
            years = [y for y in years if y in years_wanted]
        todo = list(fields)
    n = len(years)
    mm = {k: np.lib.format.open_memmap(f'{work}/{k}.tmp.npy', mode='w+', dtype=np.float16, shape=(n,) + shape)
          for k in todo}
    farea = np.full(n, np.nan)
    H0 = np.load(files[0][2])['thickness'][0].astype(float) if 'dH' in todo else None
    done = set()
    for t0, t1, f in files:
        need = [y for y in years if (t0 <= y <= t1) and y not in done]
        if not need:
            continue
        d = np.load(f)
        t = d['times']
        arr = {'logv': d['vel'] if 'logv' in todo else None,
               'ol': d['ocean_levelset'] if 'ol' in todo else None,
               'dH': d['thickness'] if 'dH' in todo else None}
        fa = d['scalar_FloatingArea']
        for y in need:
            k = 0 if y == 2019 else int(np.argmin(np.abs(t - y)))
            if y != 2019 and abs(t[k] - y) > 1e-6:
                continue          # first year of a chunk lives in the previous file
            i = years.index(y)
            if 'logv' in todo:
                mm['logv'][i] = to_grid(np.log10(np.clip(arr['logv'][k].astype(float), 1.0, 1e5)), idx, w, shape)
            if 'ice' in todo:
                present = ((il0 < 0) & ~(removed <= y + 1e-6)).astype(float)
                mm['ice'][i] = to_grid(present, idx, w, shape)
            if 'ol' in todo:
                mm['ol'][i] = np.clip(to_grid(arr['ol'][k].astype(float), idx, w, shape), -6e4, 6e4)
            if 'dH' in todo:
                mm['dH'][i] = np.clip(to_grid(arr['dH'][k].astype(float) - H0, idx, w, shape), -6e4, 6e4)
            farea[i] = fa[k]
            done.add(y)
        print(f'regrid {exp} {os.path.basename(f)} {todo}: {len(done)}/{n} years', flush=True)
    missing = [y for y in years if y not in done]
    assert not missing, f'years missing from history: {missing[:10]}'
    for k, a in mm.items():
        a.flush()
        del a
        os.replace(f'{work}/{k}.tmp.npy', f'{work}/{k}.npy')     # complete files only
    if os.path.exists(meta_f):
        return
    syears = np.arange(2019, files[-1][1] + 1)
    sle = sle_series(exp, syears)
    comp = exp.replace('_collapse', '') if '_collapse' in exp else None
    sle_comp = sle_series(comp, syears) if comp else np.full(len(syears), np.nan)
    assert np.isfinite(sle).all(), f'{exp}: sea-level series has gaps'
    np.savez(meta_f, years=np.array(years), farea=farea, syears=syears, sle=sle, sle_comp=sle_comp)


# ------------------------------------------------------------------------------------------- frames
class Renderer:
    def __init__(self, exp, work):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.patches, matplotlib.colors
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.collections import LineCollection
        import contourpy
        self.plt, self.LineCollection, self.contourpy = plt, LineCollection, contourpy
        plt.rcParams.update({'font.family': 'Nimbus Sans', 'text.color': INK, 'axes.edgecolor': INK3,
                             'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2})
        self.cmap = LinearSegmentedColormap.from_list('speed', SPEED)
        self.mm = {k: np.load(f'{work}/{k}.npy', mmap_mode='r') for k in ('logv', 'ice', 'ol')}
        meta = np.load(f'{work}/meta.npz')
        self.years, self.farea = meta['years'].astype(float), meta['farea']
        self.syears, self.sle, self.sle_comp = meta['syears'].astype(float), meta['sle'], meta['sle_comp']
        self.gx, self.gy = grid()
        self.cg_kw = dict(x=self.gx, y=self.gy, line_type='Separate')
        title, sub = LABELS.get(exp, (exp, ''))

        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
        self.fig = fig
        # map
        ax = fig.add_axes([0.0, 0.0, 0.645, 1.0])
        ax.set_facecolor(BG)
        ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_aspect('equal'); ax.axis('off')
        self.ax = ax
        ext = (XLIM[0] - DX / 2, XLIM[1] + DX / 2, YLIM[0] - DX / 2, YLIM[1] + DX / 2)
        blank = np.zeros((len(self.gy), len(self.gx), 4))
        # removed ice gets its own tint so collapse holes read as imposed, not as open ocean
        self.collapse = '_collapse' in exp
        self.rem_img = ax.imshow(blank.copy(), origin='lower', extent=ext, interpolation='antialiased',
                                 interpolation_stage='rgba', zorder=0.5)
        self.img = ax.imshow(blank, origin='lower', extent=ext,
                             interpolation='antialiased', interpolation_stage='rgba', zorder=1)
        ice0 = np.nan_to_num(np.asarray(self.mm['ice'][0], dtype=float))   # 2019: nothing removed yet
        self.ice0 = ice0.astype(np.float32)
        self.rem_rgba = np.zeros(blank.shape, dtype=np.float32)
        self.rem_rgba[..., :3] = matplotlib.colors.to_rgb(REMOVED)
        ghost = contourpy.contour_generator(z=ice0, **self.cg_kw).lines(0.5)
        ax.add_collection(LineCollection(ghost, colors=GHOST, linewidths=0.7, zorder=2))
        self.gl_glow = LineCollection([], colors=GL, linewidths=3.2, alpha=0.16, zorder=3)
        self.gl = LineCollection([], colors=GL, linewidths=0.85, zorder=4)
        ax.add_collection(self.gl_glow); ax.add_collection(self.gl)

        # speed colourbar + legend, bottom-left of the map (open ocean)
        cax = fig.add_axes([0.035, 0.075, 0.17, 0.014])
        cb = np.linspace(0, 1, 256)[None, :]
        cax.imshow(cb, aspect='auto', cmap=self.cmap, extent=(LOGV[0], LOGV[1], 0, 1))
        cax.set_yticks([])
        cax.set_xticks([0, 1, 2, 3]); cax.set_xticklabels(['1', '10', '100', '1000'], fontsize=10)
        cax.tick_params(length=0, pad=5)
        for s in cax.spines.values():
            s.set_visible(False)
        fig.text(0.035, 0.1, 'Ice speed (m/yr)', fontsize=11, color=INK2)
        lx, ly = 0.035, 0.17
        fig.add_artist(self.plt.Line2D([lx, lx + 0.02], [ly, ly], color=GL, lw=1.4))
        fig.text(lx + 0.027, ly, 'Grounding line', fontsize=11, color=INK2, va='center')
        fig.add_artist(self.plt.Line2D([lx, lx + 0.02], [ly - 0.035, ly - 0.035], color=GHOST, lw=1.4))
        fig.text(lx + 0.027, ly - 0.035, 'Ice-shelf front in 2019', fontsize=11, color=INK2, va='center')
        if self.collapse:
            fig.add_artist(matplotlib.patches.Rectangle((lx, ly + 0.035 - 0.008), 0.02, 0.016, color=REMOVED,
                                                        transform=fig.transFigure))
            fig.text(lx + 0.027, ly + 0.035, 'Ice removed by shelf collapse', fontsize=11, color=INK2, va='center')

        # right column
        X0 = 0.665
        fig.text(X0, 0.925, 'ACCESS-AIS3  ·  ISSM SHALLOW-SHELF MODEL', fontsize=11, color=INK2,
                 fontweight='bold')
        y_end = int(self.syears[-1])
        fig.text(X0, 0.865, f'Antarctica, 2019–{y_end}', fontsize=30, color=INK, fontweight='bold')
        fig.text(X0, 0.825, title, fontsize=17, color=INK)
        fig.text(X0, 0.793, sub, fontsize=12.5, color=INK2)
        self.year = fig.text(X0 - 0.004, 0.625, '2019', fontsize=104, color=INK, fontweight='bold')

        # stat tiles
        fig.text(X0, 0.575, 'SEA-LEVEL CONTRIBUTION', fontsize=10.5, color=INK2, fontweight='bold')
        fig.text(X0, 0.55, 'relative to control', fontsize=10.5, color=INK3)
        self.t_sle = fig.text(X0, 0.49, '', fontsize=34, color=GL, fontweight='bold')
        X1 = X0 + 0.165
        fig.text(X1, 0.575, 'FLOATING ICE', fontsize=10.5, color=INK2, fontweight='bold')
        fig.text(X1, 0.55, 'ice-shelf area', fontsize=10.5, color=INK3)
        self.t_fa = fig.text(X1, 0.49, '', fontsize=34, color=INK, fontweight='bold')
        self.t_fa2 = fig.text(X1, 0.462, '', fontsize=11.5, color=INK2)

        # sea-level curve
        ax2 = fig.add_axes([X0 + 0.035, 0.15, 0.215, 0.255])
        ax2.set_facecolor(BG)
        allv = np.concatenate([self.sle[np.isfinite(self.sle)], self.sle_comp[np.isfinite(self.sle_comp)], [0]])
        lo, hi = allv.min(), allv.max()
        pad = 0.08 * (hi - lo)
        x_end = int(np.ceil(self.syears[-1] / 50) * 50)
        ax2.set_xlim(2019, x_end); ax2.set_ylim(lo - pad, hi + pad)
        for s in ('top', 'right'):
            ax2.spines[s].set_visible(False)
        ax2.spines['left'].set_color(INK3); ax2.spines['bottom'].set_color(INK3)
        ax2.tick_params(labelsize=10.5, length=3, color=INK3)
        step = 25 if x_end - 2019 <= 200 else 50
        ax2.set_xticks(np.arange(2050 if step == 50 else 2025, x_end + 1, step))
        ax2.axhline(0, color=INK3, lw=0.8, zorder=0)
        ax2.set_ylabel('mm', fontsize=10.5, rotation=0, ha='right', va='center', labelpad=6)
        self.l_comp, = ax2.plot([], [], color=INK2, lw=1.4, alpha=0.75, solid_capstyle='round')
        self.l_glow, = ax2.plot([], [], color=GL, lw=6, alpha=0.15, solid_capstyle='round')
        self.l_sle, = ax2.plot([], [], color=GL, lw=2.0, solid_capstyle='round')
        self.dot, = ax2.plot([], [], 'o', color=GL, ms=6, mec=BG, mew=1.2, clip_on=False, zorder=5)
        self.lab_comp = ax2.text(0, 0, '', fontsize=10.5, color=INK2, va='center', clip_on=False)
        self.lab_sle = ax2.text(0, 0, '', fontsize=10.5, color=GL, va='center', clip_on=False)
        self.has_comp = np.isfinite(self.sle_comp).any()
        self.ax2 = ax2

        fig.text(X0, 0.035, NOTES.get(exp, NOTE_COLLAPSE), fontsize=9.5, color=INK3, linespacing=1.4)
        fig.text(0.975, 0.925, 'Justin Hew  ·  ACCESS-NRI', fontsize=11, color=INK2, ha='right')

    def field(self, t):
        """Grid fields at time t, linear between the two bracketing stored years."""
        pos = float(np.interp(t, self.years, np.arange(len(self.years))))
        i0 = int(np.floor(pos + 1e-9)); i1 = min(i0 + 1, len(self.years) - 1); a = pos - i0
        out = {}
        for k, m in self.mm.items():
            f0 = np.asarray(m[i0], dtype=np.float32)
            out[k] = f0 if (a < 1e-9 or i1 == i0) else (1 - a) * f0 + a * np.asarray(m[i1], dtype=np.float32)
        return out, i0, i1, a

    def upto(self, series, t):
        keep = self.syears <= t + 1e-9
        xs, ys = self.syears[keep], series[keep]
        if xs[-1] < t - 1e-9:
            xs = np.append(xs, t); ys = np.append(ys, np.interp(t, self.syears, series))
        return xs, ys

    def draw(self, t, path):
        f, i0, i1, a = self.field(t)
        logv, ice, ol = f['logv'], f['ice'], f['ol']
        ice = np.nan_to_num(ice)
        rgba = self.cmap(np.clip((np.nan_to_num(logv) - LOGV[0]) / (LOGV[1] - LOGV[0]), 0, 1))
        rgba[..., 3] = np.clip((ice - 0.3) / 0.4, 0, 1)
        self.img.set_data(rgba)
        if self.collapse:
            self.rem_rgba[..., 3] = np.clip((self.ice0 - ice - 0.3) / 0.4, 0, 1)
            self.rem_img.set_data(self.rem_rgba)
        z = np.ma.masked_where((ice < 0.5) | ~np.isfinite(ol), ol)
        segs = [s for s in self.contourpy.contour_generator(z=z, **self.cg_kw).lines(0.0) if len(s) > 3]
        self.gl.set_segments(segs); self.gl_glow.set_segments(segs)

        self.year.set_text(f'{int(np.floor(t + 1e-6))}')
        xs, ys = self.upto(self.sle, t)
        self.l_sle.set_data(xs, ys); self.l_glow.set_data(xs, ys); self.dot.set_data([xs[-1]], [ys[-1]])
        if self.has_comp:
            # end labels to the right of the two line heads, once the lines have separated
            xc, yc = self.upto(self.sle_comp, t)
            self.l_comp.set_data(xc, yc)
            span = np.diff(self.ax2.get_ylim())[0]
            sep = abs(ys[-1] - yc[-1]) / span
            al = float(np.clip((sep - 0.05) / 0.04, 0, 1))
            dy = max(0.0, 0.055 - sep) * span / 2 * np.sign(ys[-1] - yc[-1] + 1e-9)
            self.lab_sle.set_text('with collapse'); self.lab_comp.set_text('without collapse')
            self.lab_sle.set_position((xs[-1] + 5, ys[-1] + dy)); self.lab_comp.set_position((xc[-1] + 5, yc[-1] - dy))
            self.lab_sle.set_alpha(al); self.lab_comp.set_alpha(al)
        v = ys[-1]
        self.t_sle.set_text(f'{v:+.0f} mm' if abs(v) >= 0.5 else '0 mm')
        fa = (1 - a) * self.farea[i0] + a * self.farea[i1]
        self.t_fa.set_text(f'{fa / 1e12:.2f}M km²')
        ch = 100 * (fa / self.farea[0] - 1)
        self.t_fa2.set_text(f'{ch:+.0f}% since 2019' if abs(ch) >= 0.5 else 'as in 2019')
        self.fig.savefig(path, dpi=DPI, facecolor=BG)


# ------------------------------------------------------------------------------------- multi-panel
# categorical slots 1-3 of the dataviz reference palette, dark steps; validated together on BG
# (validate_palette.js --mode dark --surface #060a12 --pairs all: all checks pass)
SLOTS = ['#3987e5', '#d95926', '#199e70']
# diverging thickness change: red = thinning, blue = thickening, neutral grey midpoint (dark step);
# lightness grows with |dH| so large change stands out on the dark page
DH_CMAP = ['#fbd9d5', '#f2a09a', '#e66767', '#a83232', '#5a2b2b', '#383835',
           '#1c3f6e', '#1c5cab', '#3987e5', '#86b6ef', '#cde2fb']
DH_LIM, DH_LIN = 1000.0, 5.0

PRESETS = {
    'scenarios': dict(
        field='speed',
        panels=[('ssp126_cesm2_ref_ref', 'SSP1-2.6'),
                ('ssp585_cesm2_ref_ref_collapse', 'SSP5-8.5 with ice-shelf collapse')],
        context=[('ssp585_cesm2_ref_ref', 'SSP5-8.5 without collapse')],
        title='Antarctica under two futures, 2019–2300',
        sub='ACCESS-AIS3 (ISSM, shallow-shelf), CESM2-WACCM ocean and surface mass balance forcing',
        note='Fixed calving front. Collapse: ISMIP7 masks remove floating ice, and any ice cut off from grounded ice. '
             'Sea level from volume above flotation, relative to the control run.'),
    'attribution': dict(
        field='dH',
        panels=[('ssp585_cesm2_ref_oceanonly', 'Ocean forcing only'),
                ('ssp585_cesm2_ref_smbonly', 'Surface mass balance only'),
                ('ssp585_cesm2_ref_ref', 'Ocean + surface mass balance')],
        context=[],
        minus='ctrl',      # thickness change relative to the control run in the same year (removes model drift)
        title='What drives Antarctica’s SSP5-8.5 response?',
        sub='Ice-thickness change relative to the control run. ACCESS-AIS3 (ISSM, shallow-shelf), CESM2-WACCM '
            'forcing, no ice-shelf collapse',
        note='Fixed calving front. Thickness: each run minus the control run in the same year (both since 2019). '
             'Sea level from volume above flotation, relative to the control run.'),
}


class MultiRenderer:
    """N maps side by side (speed or thickness change), one year counter, one sea-level chart."""

    def __init__(self, preset, works):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.patches, matplotlib.colors
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
        from matplotlib.collections import LineCollection
        import contourpy
        import pandas as pd
        self.contourpy = contourpy
        plt.rcParams.update({'font.family': 'Nimbus Sans', 'text.color': INK, 'axes.edgecolor': INK3,
                             'xtick.color': INK2, 'ytick.color': INK2, 'axes.labelcolor': INK2})
        P = PRESETS[preset]
        self.kind = P['field']
        if self.kind == 'speed':
            self.cmap = LinearSegmentedColormap.from_list('speed', SPEED)
            self.gl_color = GL
        else:
            self.cmap = LinearSegmentedColormap.from_list('dH', DH_CMAP)
            self.norm = SymLogNorm(linthresh=DH_LIN, linscale=0.6, vmin=-DH_LIM, vmax=DH_LIM, base=10)
            self.gl_color = '#f4f1e8'
        self.gx, self.gy = grid()
        self.cg_kw = dict(x=self.gx, y=self.gy, line_type='Separate')
        fkey = 'logv' if self.kind == 'speed' else 'dH'
        self.panels = []
        for (exp, label), work in zip(P['panels'], works):
            meta = np.load(f'{work}/meta.npz')
            self.panels.append(dict(exp=exp, label=label, collapse='_collapse' in exp,
                                    mm={k: np.load(f'{work}/{k}.npy', mmap_mode='r') for k in (fkey, 'ice', 'ol')},
                                    years=meta['years'].astype(float)))
        self.fkey = fkey
        self.minus = None
        if P.get('minus'):
            mw = works[len(P['panels'])]
            self.minus = dict(mm=np.load(f'{mw}/dH.npy', mmap_mode='r'),
                              years=np.load(f'{mw}/meta.npz')['years'].astype(float))
        s = pd.read_csv(SLE_CSV).set_index('year')
        self.syears = np.arange(2019, 2301).astype(float)
        sle = lambda e: (s[e] - s['ctrl']).reindex(self.syears.astype(int)).values
        for p in self.panels:
            p['sle'] = sle(p['exp'])
        self.context = [(label, sle(e)) for e, label in P['context']]

        fig = plt.figure(figsize=(W / DPI, H / DPI), dpi=DPI, facecolor=BG)
        self.fig = fig
        n = len(self.panels)
        ext = (XLIM[0] - DX / 2, XLIM[1] + DX / 2, YLIM[0] - DX / 2, YLIM[1] + DX / 2)
        blank = np.zeros((len(self.gy), len(self.gx), 4), dtype=np.float32)
        x0, x1, y0, y1 = 0.015, 0.985, 0.30, 0.835
        gap = 0.01
        wp = (x1 - x0 - gap * (n - 1)) / n
        for k, p in enumerate(self.panels):
            ax = fig.add_axes([x0 + k * (wp + gap), y0, wp, y1 - y0])
            ax.set_facecolor(BG); ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_aspect('equal'); ax.axis('off')
            ice0 = np.nan_to_num(np.asarray(p['mm']['ice'][0], dtype=np.float32))
            p['ice0'] = ice0
            if p['collapse']:
                p['rem_rgba'] = blank.copy()
                p['rem_rgba'][..., :3] = matplotlib.colors.to_rgb(REMOVED)
                p['rem_img'] = ax.imshow(blank.copy(), origin='lower', extent=ext, interpolation='antialiased',
                                         interpolation_stage='rgba', zorder=0.5)
            p['img'] = ax.imshow(blank.copy(), origin='lower', extent=ext, interpolation='antialiased',
                                 interpolation_stage='rgba', zorder=1)
            ghost = contourpy.contour_generator(z=ice0, **self.cg_kw).lines(0.5)
            ax.add_collection(LineCollection(ghost, colors=GHOST, linewidths=0.6, zorder=2))
            p['gl_glow'] = LineCollection([], colors=self.gl_color, linewidths=2.6, alpha=0.16, zorder=3)
            p['gl'] = LineCollection([], colors=self.gl_color, linewidths=0.7, zorder=4)
            ax.add_collection(p['gl_glow']); ax.add_collection(p['gl'])
            # panel header: colour key (the chart's line colour) + name, live sea level on the right
            bb = ax.get_position()
            cx = bb.x0 + 0.012
            fig.add_artist(plt.Line2D([cx, cx + 0.018], [0.857, 0.857], color=SLOTS[k], lw=3,
                                      solid_capstyle='round'))
            fig.text(cx + 0.025, 0.857, p['label'], fontsize=15, color=INK, fontweight='bold', va='center')
            p['t_sle'] = fig.text(bb.x1 - 0.01, 0.857, '', fontsize=15, color=INK2, va='center', ha='right')

        fig.text(0.015, 0.95, P['title'], fontsize=26, color=INK, fontweight='bold', va='center')
        fig.text(0.015, 0.908, P['sub'], fontsize=12.5, color=INK2, va='center')
        self.year = fig.text(0.985, 0.928, '2019', fontsize=60, color=INK, fontweight='bold',
                             ha='right', va='center')

        # bottom-left: colour scale + map legend
        lx = 0.025
        cax = fig.add_axes([lx, 0.07, 0.2, 0.014])
        cax.set_yticks([])
        for sp in cax.spines.values():
            sp.set_visible(False)
        cax.tick_params(length=0, pad=5)
        if self.kind == 'speed':
            cax.imshow(np.linspace(0, 1, 256)[None, :], aspect='auto', cmap=self.cmap, extent=(LOGV[0], LOGV[1], 0, 1))
            cax.set_xticks([0, 1, 2, 3]); cax.set_xticklabels(['1', '10', '100', '1000'], fontsize=10)
            fig.text(lx, 0.097, 'Ice speed (m/yr)', fontsize=11, color=INK2)
        else:
            vals = np.concatenate([-np.logspace(np.log10(DH_LIM), np.log10(DH_LIN), 200),
                                   np.linspace(-DH_LIN, DH_LIN, 50), np.logspace(np.log10(DH_LIN), np.log10(DH_LIM), 200)])
            cax.imshow(self.norm(vals)[None, :], aspect='auto', cmap=self.cmap, vmin=0, vmax=1,
                       extent=(0, 1, 0, 1))
            ticks = [-1000, -100, -10, 0, 10, 100, 1000]
            pos = [float(np.interp(t, vals, np.linspace(0, 1, len(vals)))) for t in ticks]
            cax.set_xticks(pos); cax.set_xticklabels([f'{t:+d}' if t else '0' for t in ticks], fontsize=10)
            fig.text(lx, 0.097, ('Ice-thickness change minus control (m)' if self.minus else
                                 'Ice-thickness change since 2019 (m)') + '   red = thinning', fontsize=11, color=INK2)
        ly = 0.235
        fig.add_artist(plt.Line2D([lx, lx + 0.02], [ly, ly], color=self.gl_color, lw=1.4))
        fig.text(lx + 0.027, ly, 'Grounding line', fontsize=11, color=INK2, va='center')
        fig.add_artist(plt.Line2D([lx, lx + 0.02], [ly - 0.032, ly - 0.032], color=GHOST, lw=1.4))
        fig.text(lx + 0.027, ly - 0.032, 'Ice-shelf front in 2019', fontsize=11, color=INK2, va='center')
        if any(p['collapse'] for p in self.panels):
            fig.add_artist(matplotlib.patches.Rectangle((lx, ly - 0.064 - 0.008), 0.02, 0.016, color=REMOVED,
                                                        transform=fig.transFigure))
            fig.text(lx + 0.027, ly - 0.064, 'Ice removed by shelf collapse', fontsize=11, color=INK2, va='center')

        # bottom-centre: sea-level chart
        ax2 = fig.add_axes([0.335, 0.075, 0.44, 0.185])
        ax2.set_facecolor(BG)
        allv = np.concatenate([p['sle'] for p in self.panels] + [c for _, c in self.context] + [[0]])
        lo, hi = np.nanmin(allv), np.nanmax(allv)
        pad = 0.08 * (hi - lo)
        ax2.set_xlim(2019, 2300); ax2.set_ylim(lo - pad, hi + pad)
        for sp in ('top', 'right'):
            ax2.spines[sp].set_visible(False)
        ax2.spines['left'].set_color(INK3); ax2.spines['bottom'].set_color(INK3)
        ax2.tick_params(labelsize=10, length=3, color=INK3)
        ax2.set_xticks([2050, 2100, 2150, 2200, 2250, 2300])
        ax2.axhline(0, color=INK3, lw=0.8, zorder=0)
        ax2.set_title('Sea-level contribution relative to control (mm)', fontsize=11, color=INK2, loc='left',
                      pad=6)
        self.ax2 = ax2
        self.ctx_lines = []
        for label, c in self.context:
            ln, = ax2.plot([], [], color=INK2, lw=1.2, alpha=0.7, solid_capstyle='round')
            lab = ax2.text(0, 0, label, fontsize=10, color=INK2, va='center', clip_on=False)
            self.ctx_lines.append((ln, lab, c))
        for k, p in enumerate(self.panels):
            p['line'], = ax2.plot([], [], color=SLOTS[k], lw=2.0, solid_capstyle='round', zorder=3 + k)
            p['dot'], = ax2.plot([], [], 'o', color=SLOTS[k], ms=6, mec=BG, mew=1.2, clip_on=False, zorder=10)
            p['lab'] = ax2.text(0, 0, p['label'], fontsize=10, color=INK, va='center', clip_on=False)

        fig.text(0.015, 0.018, P['note'], fontsize=9, color=INK3)
        fig.text(0.985, 0.018, 'Justin Hew  ·  ACCESS-NRI', fontsize=10.5, color=INK2, ha='right')

    def upto(self, series, t):
        keep = self.syears <= t + 1e-9
        xs, ys = self.syears[keep], series[keep]
        if xs[-1] < t - 1e-9:
            xs = np.append(xs, t); ys = np.append(ys, np.interp(t, self.syears, series))
        return xs, ys

    @staticmethod
    def at(m, years, t):
        pos = float(np.interp(t, years, np.arange(len(years))))
        i0 = int(np.floor(pos + 1e-9)); i1 = min(i0 + 1, len(years) - 1); a = pos - i0
        f0 = np.asarray(m[i0], dtype=np.float32)
        return f0 if (a < 1e-9 or i1 == i0) else (1 - a) * f0 + a * np.asarray(m[i1], dtype=np.float32)

    def draw(self, t, path):
        ref = np.nan_to_num(self.at(self.minus['mm'], self.minus['years'], t)) if self.minus else None
        for p in self.panels:
            pos = float(np.interp(t, p['years'], np.arange(len(p['years']))))
            i0 = int(np.floor(pos + 1e-9)); i1 = min(i0 + 1, len(p['years']) - 1); a = pos - i0
            f = {}
            for k, m in p['mm'].items():
                f0 = np.asarray(m[i0], dtype=np.float32)
                f[k] = f0 if (a < 1e-9 or i1 == i0) else (1 - a) * f0 + a * np.asarray(m[i1], dtype=np.float32)
            ice = np.nan_to_num(f['ice'])
            v = np.nan_to_num(f[self.fkey])
            if ref is not None:
                v = v - ref
            if self.kind == 'speed':
                rgba = self.cmap(np.clip((v - LOGV[0]) / (LOGV[1] - LOGV[0]), 0, 1))
            else:
                rgba = self.cmap(np.clip(self.norm(v), 0, 1))
            rgba[..., 3] = np.clip((ice - 0.3) / 0.4, 0, 1)
            p['img'].set_data(rgba)
            if p['collapse']:
                p['rem_rgba'][..., 3] = np.clip((p['ice0'] - ice - 0.3) / 0.4, 0, 1)
                p['rem_img'].set_data(p['rem_rgba'])
            ol = f['ol']
            z = np.ma.masked_where((ice < 0.5) | ~np.isfinite(ol), ol)
            segs = [sg for sg in self.contourpy.contour_generator(z=z, **self.cg_kw).lines(0.0) if len(sg) > 3]
            p['gl'].set_segments(segs); p['gl_glow'].set_segments(segs)

        self.year.set_text(f'{int(np.floor(t + 1e-6))}')
        # line heads + end labels; labels pushed apart vertically so they never overlap
        heads = []
        for ln, lab, c in self.ctx_lines:
            xs, ys = self.upto(c, t)
            ln.set_data(xs, ys)
            heads.append((ys[-1], lab, xs[-1]))
        for p in self.panels:
            xs, ys = self.upto(p['sle'], t)
            p['line'].set_data(xs, ys); p['dot'].set_data([xs[-1]], [ys[-1]])
            heads.append((ys[-1], p['lab'], xs[-1]))
            v = ys[-1]
            p['t_sle'].set_text(f'{v:+.0f} mm' if abs(v) >= 0.5 else '0 mm')
        span = np.diff(self.ax2.get_ylim())[0]
        gapy = 0.12 * span
        heads.sort(key=lambda h: h[0])
        ys = [h[0] for h in heads]
        for k in range(1, len(ys)):
            ys[k] = max(ys[k], ys[k - 1] + gapy)
        shift = max(0.0, ys[-1] - (self.ax2.get_ylim()[1] + 0.05 * span))
        for (y0, lab, x), y in zip(heads, ys):
            lab.set_position((x + 4, y - shift))
        self.fig.savefig(path, dpi=DPI, facecolor=BG)


_R = None


def _init(exp, work):
    global _R
    _R = MultiRenderer(exp, work) if exp in PRESETS else Renderer(exp, work)


def _draw(job):
    t, path = job
    if not os.path.exists(path):
        _R.draw(t, path)
    return path


def render(exp, work, times, outdir, nproc):
    os.makedirs(outdir, exist_ok=True)
    jobs = [(t, f'{outdir}/u_{k:05d}.png') for k, t in enumerate(times)]
    with mp.get_context('fork').Pool(nproc, initializer=_init, initargs=(exp, work)) as pool:
        for k, _ in enumerate(pool.imap(_draw, jobs, chunksize=4)):
            if k % 50 == 0:
                print(f'frame {k}/{len(jobs)}', flush=True)
    return [p for _, p in jobs]


# ------------------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', default='ssp585_cesm2_ref_ref_collapse', help='single-run animation')
    ap.add_argument('--set', choices=sorted(PRESETS), help='multi-panel animation (overrides --exp)')
    ap.add_argument('--sub', type=int, default=3, help='frames per model year')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--hold-start', type=float, default=1.5, help='seconds')
    ap.add_argument('--hold-end', type=float, default=4.0, help='seconds')
    ap.add_argument('--nproc', type=int, default=int(os.environ.get('PBS_NCPUS', os.cpu_count())))
    ap.add_argument('--test', action='store_true')
    a = ap.parse_args()

    tag = '_test' if a.test else ''
    test_years = [2019, 2100, 2150, 2180, 2199, 2213, 2214, 2250, 2300]
    if a.set:
        P = PRESETS[a.set]
        fields = ('logv' if P['field'] == 'speed' else 'dH', 'ice', 'ol')
        works = []
        runs = [(e, fields) for e, _ in P['panels']] + ([(P['minus'], ('dH',))] if P.get('minus') else [])
        for exp, fields in runs:
            w = f'{WORK_ROOT}/{exp}{tag}'
            os.makedirs(w, exist_ok=True)
            regrid(exp, w, years_wanted=set(test_years) if a.test else None, fields=fields)
            works.append(w)
        key, arg, work = a.set, works, f'{WORK_ROOT}/set_{a.set}{tag}'
        years = np.load(f'{works[0]}/meta.npz')['years']
        os.makedirs(work, exist_ok=True)
    else:
        work = f'{WORK_ROOT}/{a.exp}{tag}'
        os.makedirs(work, exist_ok=True)
        regrid(a.exp, work, years_wanted=set(test_years) if a.test else None)
        key, arg = a.exp, work
        years = np.load(f'{work}/meta.npz')['years']
    if a.test:
        r = MultiRenderer(key, arg) if a.set else Renderer(key, arg)
        for y in [y for y in test_years if y in set(int(v) for v in years)]:
            r.draw(float(y), f'{work}/test_{y}.png')
            print('wrote', f'{work}/test_{y}.png', flush=True)
        return
    times = np.linspace(years[0], years[-1], (len(years) - 1) * a.sub + 1)
    frames = render(key, arg, times, f'{work}/frames_{RENDER_TAG}', a.nproc)
    seq = [frames[0]] * int(a.hold_start * a.fps) + frames + [frames[-1]] * int(a.hold_end * a.fps)
    sdir = f'{work}/seq'
    os.makedirs(sdir, exist_ok=True)
    for f in glob.glob(f'{sdir}/s_*.png'):
        os.unlink(f)          # symlinks to frames/, rebuilt each run
    for k, f in enumerate(seq):
        os.symlink(f, f'{sdir}/s_{k:05d}.png')
    os.makedirs(FIG_DIR, exist_ok=True)
    out = f'{FIG_DIR}/anim_ssa_{key}.mp4'
    for f in (out, out.replace('.mp4', '_poster.png')):
        assert not os.path.exists(f), f'{f} exists: archive it first (mv -n to a _vN name)'
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(a.fps), '-i', f'{sdir}/s_%05d.png',
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '17', '-pix_fmt', 'yuv420p',
                    '-movflags', '+faststart', out], check=True)
    subprocess.run(['cp', frames[-1], out.replace('.mp4', '_poster.png')], check=True)
    print(f'wrote {out} ({len(seq)} frames, {len(seq) / a.fps:.1f} s)')
    print('DONE')


if __name__ == '__main__':
    main()
