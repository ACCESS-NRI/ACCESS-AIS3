"""Figures 1-4 of the ACCESS-AIS3 v1.0 paper (docs/paper/access_ais3_v1.tex): mesh, inversion fit, melt calibration.

  Fig. 1  element size of the SSA mesh: continent and the Amundsen Sea Embayment
  Fig. 2  observed (MEaSUREs v2) speed, modelled speed and model - observed, for the inverted state the model runs from
          (models/AIS3_SSA_inverted.nc: Budd p=q=1 friction, observed thickness restored after the inversion's 100 m
          floor, velocity re-solved)
  Fig. 3  history matching of gamma_0 (models/melt_history_match.json): implausibility of the four terms and the
          pseudo-posterior
  Fig. 4  historical run the projections start from (hm4000), 2003-2019 (after the start-up transient): CPOM mean dH/dt, modelled
          dH/dt (grounded) and modelled speed change

Vertex fields are drawn on a regular grid by nearest vertex (login node friendly; 3.2 M elements), masked to ice.
usage: python plot_paper_figs_init.py [1] [2] [3] [4]  (default: all; writes docs/figures/paper_fig{1,2,3,4}_*.png)
"""
import json
import sys
import numpy as np
import netCDF4
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from scipy.spatial import cKDTree

ROOT = '/g/data/au88/jh7060/ACCESS-AIS3'
OUT = f'{ROOT}/docs/figures'
INV = f'{ROOT}/models/AIS3_SSA_inverted.nc'
HM = f'{ROOT}/models/melt_history_match.json'
INK, INK2, MUTED, GRID, SURF = '#0b0b0b', '#52514e', '#8a8984', '#e4e3df', '#fcfcfb'
C = dict(blue='#2a78d6', orange='#eb6834', aqua='#1baf7a', yellow='#eda100')  # validated order (plot_proj_v2.py)
SEQ = LinearSegmentedColormap.from_list('seq_blue', ['#d6e4f5', '#9fc1ec', '#2a78d6', '#0d3a73'])
DIV = LinearSegmentedColormap.from_list('div', ['#1f5fae', '#8fb3e3', '#e9e8e4', '#f0a585', '#c4441c'])
plt.rcParams.update({'font.size': 8.5, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'text.color': INK, 'figure.facecolor': 'white', 'savefig.dpi': 300})
ASE = (-1900e3, -1250e3, -800e3, -50e3)   # Amundsen Sea Embayment box (x0, x1, y0, y1), EPSG:3031


def load_mesh():
    nc = netCDF4.Dataset(INV)
    g = lambda k: np.ma.filled(nc[k][:].astype(float), np.nan)
    d = dict(x=g('mesh/x').ravel(), y=g('mesh/y').ravel(), el=nc['mesh/elements'][:].astype(int) - 1,
             il=g('mask/ice_levelset').ravel(), ol=g('mask/ocean_levelset').ravel(),
             vel=g('results/StressbalanceSolution/Vel').ravel(), vo=g('inversion/vel_obs').ravel())
    nc.close()
    return d


def vertex_size(d):
    """Mean equivalent edge length sqrt(2 x area) of the elements around each vertex (m)."""
    x, y, el = d['x'], d['y'], d['el']
    ex, ey = x[el], y[el]
    a = 0.5 * np.abs((ex[:, 1] - ex[:, 0]) * (ey[:, 2] - ey[:, 0]) - (ex[:, 2] - ex[:, 0]) * (ey[:, 1] - ey[:, 0]))
    h = np.sqrt(2 * a)
    s, n = np.zeros(x.size), np.zeros(x.size)
    for k in range(3):
        np.add.at(s, el[:, k], h)
        np.add.at(n, el[:, k], 1)
    return s / np.maximum(n, 1), h


def grid(d, box, res):
    x0, x1, y0, y1 = box
    gx, gy = np.meshgrid(np.arange(x0, x1, res) + res / 2, np.arange(y0, y1, res) + res / 2)
    tree = cKDTree(np.column_stack([d['x'], d['y']]))
    dist, idx = tree.query(np.column_stack([gx.ravel(), gy.ravel()]), workers=4)
    return gx, gy, idx.reshape(gx.shape), dist.reshape(gx.shape)


def draw(ax, gx, gy, idx, field, ice, d, **kw):
    f = field[idx].astype(float)
    f[~ice[idx]] = np.nan
    ext = [gx.min() / 1e3, gx.max() / 1e3, gy.min() / 1e3, gy.max() / 1e3]
    im = ax.imshow(np.ma.masked_invalid(f), origin='lower', extent=ext, interpolation='nearest', **kw)
    gl = np.where(ice[idx], d['ol'][idx], np.nan)       # grounding line: ocean level set = 0 on ice
    ax.contour(gx / 1e3, gy / 1e3, gl, levels=[0], colors=INK, linewidths=0.35)
    ax.contour(gx / 1e3, gy / 1e3, d['il'][idx], levels=[0], colors=INK2, linewidths=0.35)  # ice front
    ax.set_aspect('equal')
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def scalebar(ax, km, x, y):
    ax.plot([x, x + km], [y, y], color=INK, lw=1.5, solid_capstyle='butt')
    ax.text(x + km / 2, y + 0.012 * (ax.get_ylim()[1] - ax.get_ylim()[0]), f'{km:g} km', ha='center', va='bottom',
            fontsize=7.5, color=INK)


def label(ax, s):
    ax.text(0.01, 0.99, s, transform=ax.transAxes, ha='left', va='top', fontsize=10, fontweight='bold', color=INK)


def fig1(d):
    hv, h = vertex_size(d)
    ice = d['il'] < 0
    print(f'  element size (sqrt(2A)) all elements: p5 {np.percentile(h, 5) / 1e3:.2f}, median '
          f'{np.median(h) / 1e3:.2f}, p95 {np.percentile(h, 95) / 1e3:.2f} km; vertices {d["x"].size}, '
          f'elements {d["el"].shape[0]}, ice vertices {int(ice.sum())}')
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.9), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.04))
    norm = LogNorm(0.4, 30)
    gx, gy, idx, _ = grid(d, (-2800e3, 2800e3, -2400e3, 2400e3), 2.5e3)
    im = draw(axs[0], gx, gy, idx, hv / 1e3, ice, d, cmap=SEQ.reversed(), norm=norm)
    x0, x1, y0, y1 = [v / 1e3 for v in ASE]
    axs[0].plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], color=C['orange'], lw=1.0)
    scalebar(axs[0], 1000, 1300, -2300)
    label(axs[0], 'a')
    gx, gy, idx, _ = grid(d, ASE, 0.25e3)
    draw(axs[1], gx, gy, idx, hv / 1e3, ice, d, cmap=SEQ.reversed(), norm=norm)
    scalebar(axs[1], 100, x1 - 160, y0 + 30)
    label(axs[1], 'b')
    axs[1].text(0.99, 0.99, 'Amundsen Sea Embayment', transform=axs[1].transAxes, ha='right', va='top',
                fontsize=7.5, color=INK2)
    cb = fig.colorbar(im, ax=axs, orientation='horizontal', fraction=0.05, pad=0.03, aspect=45)
    cb.set_label('Element size (km)')
    cb.set_ticks([0.5, 1, 2, 5, 10, 20])
    cb.set_ticklabels(['0.5', '1', '2', '5', '10', '20'])
    cb.outline.set_visible(False)
    f = f'{OUT}/paper_fig1_mesh.png'
    fig.savefig(f, bbox_inches='tight')
    print('saved', f)


def fig2(d):
    ice = d['il'] < 0
    vo = np.where(d['vo'] > 0, d['vo'], np.nan)
    vel, dv = d['vel'], d['vel'] - vo
    gr = ice & (d['ol'] >= 0) & np.isfinite(vo)
    fl = ice & (d['ol'] < 0) & np.isfinite(vo)
    for nm, m in (('grounded', gr), ('floating', fl)):
        print(f'  {nm}: n {int(m.sum())}, RMSE {np.sqrt(np.mean(dv[m] ** 2)):.1f} m/yr, median |dv| '
              f'{np.median(np.abs(dv[m])):.1f}, mean dv {np.mean(dv[m]):+.1f}')
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.95), gridspec_kw=dict(wspace=0.03))
    gx, gy, idx, _ = grid(d, (-2800e3, 2800e3, -2400e3, 2400e3), 3e3)
    norm = LogNorm(1, 3000)
    im0 = draw(axs[0], gx, gy, idx, vo, ice, d, cmap=SEQ, norm=norm)
    draw(axs[1], gx, gy, idx, vel, ice, d, cmap=SEQ, norm=norm)
    im2 = draw(axs[2], gx, gy, idx, np.clip(dv, -300, 300), ice, d, cmap=DIV, norm=TwoSlopeNorm(0, -300, 300))
    for ax, s, t in zip(axs, 'abc', ('Observed', 'Modelled', 'Modelled - observed')):
        label(ax, s)
        ax.set_title(t, fontsize=8.5, color=INK2, pad=2)
    cb = fig.colorbar(im0, ax=axs[:2], orientation='horizontal', fraction=0.06, pad=0.03, aspect=40)
    cb.set_label('Speed (m yr$^{-1}$)')
    cb.outline.set_visible(False)
    cb2 = fig.colorbar(im2, ax=axs[2], orientation='horizontal', fraction=0.06, pad=0.03, aspect=20,
                       ticks=[-300, -150, 0, 150, 300], extend='both')
    cb2.set_label('Speed difference (m yr$^{-1}$)')
    cb2.outline.set_visible(False)
    f = f'{OUT}/paper_fig2_inversion.png'
    fig.savefig(f, bbox_inches='tight')
    print('saved', f)


def fig3():
    h = json.load(open(HM))
    g = np.array(h['gamma'])
    rr = h['runs']['refit']
    terms = ('J1', 'J2', 'J3', 'J4')
    names = {'J1': 'J1 basin melt', 'J2': 'J2 melt by draft bin', 'J3': 'J3 warm$-$cold change',
             'J4': 'J4 Pine Island/Dotson years'}
    cols = dict(zip(terms, (C['blue'], C['orange'], C['aqua'], C['yellow'])))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=0.32))
    ax = axs[0]
    I = {k: np.array([r['I']['0.3'][k] for r in rr]) for k in terms}
    nroy = np.all(np.column_stack([I[k] for k in terms]) <= h['cut'], axis=1)
    ax.axvspan(g[nroy].min(), g[nroy].max(), color=GRID, lw=0, zorder=0)
    ax.axhline(h['cut'], color=INK2, lw=0.8, ls=(0, (4, 2)))
    ax.text(g[0] * 1.03, h['cut'] + 0.12, 'cut-off', fontsize=7.5, color=INK2, va='bottom')
    for k in terms:
        ax.plot(g, I[k], color=cols[k], lw=1.6, label=names[k])
    # J1 is ~0 by construction after the per-basin refit; with the +-2 degC cap it shows where the cap binds
    I1c = np.array([r['I']['0.3']['J1'] for r in h['runs']['capped']])
    ax.plot(g, I1c, color=cols['J1'], lw=1.2, ls=(0, (4, 2)), label=r'J1, $\delta T_k$ capped at $\pm2\,^{\circ}$C')
    ax.set_xscale('log')
    ax.set_ylim(0, 6)
    ax.set_xlim(g.min(), g.max())
    ax.set_xlabel(r'$\gamma_0$ (m yr$^{-1}$)')
    ax.set_ylabel(r'Implausibility $I$ ($\delta = 0.3$)')
    ax.legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(0.05, 1.0), handlelength=1.6)
    ax.grid(axis='y', color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    label(ax, 'a')
    ax = axs[1]
    lg = np.log(g)
    styles = {'0.1': dict(color=MUTED, lw=1.2, ls=(0, (1, 1.5))), '0.3': dict(color=C['blue'], lw=2.0),
              '0.5': dict(color=INK2, lw=1.2, ls=(0, (4, 2)))}
    for dl, st in styles.items():
        Ik = np.array([[r['I'][dl][k] for k in terms] for r in rr])
        lp = -0.5 * (Ik ** 2).sum(axis=1)
        w = np.exp(lp - lp.max())
        w /= w.sum()
        dens = w / np.gradient(lg)            # per unit ln(gamma_0)
        ax.plot(g, dens / dens.max(), label=rf'$\delta = {dl}$', **st)
    s = h['summary']['refit_delta0.3']
    p05, p50, p95 = s['posterior_p05_p50_p95']
    ax.axvspan(p05, p95, color=GRID, lw=0, zorder=0)
    ax.axvline(p50, color=C['blue'], lw=0.8)
    for gm, txt in ((1000, '1000'), (4000, '4000'), (8000, '8000')):
        ax.plot([gm], [1.06], marker='v', ms=6, color=INK, clip_on=False)
        ax.text(gm, 1.11, txt, ha='center', va='bottom', fontsize=7, color=INK)
    ax.plot([300], [1.06], marker='v', ms=6, mfc='white', mec=INK, clip_on=False)
    ax.text(300, 1.11, '300', ha='center', va='bottom', fontsize=7, color=INK2)
    ax.set_xscale('log')
    ax.set_xlim(g.min(), g.max())
    ax.set_ylim(0, 1.0)
    ax.set_xlabel(r'$\gamma_0$ (m yr$^{-1}$)')
    ax.set_ylabel('Pseudo-posterior (scaled)')
    ax.legend(frameon=False, fontsize=7, loc='center right')
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    label(ax, 'b')
    print(f'  NROY (delta 0.3, refit): {g[nroy].min():.0f}-{g[nroy].max():.0f}; posterior 5/50/95 '
          f'{p05:.0f}/{p50:.0f}/{p95:.0f}; MAP {s["map"]:.0f}')
    f = f'{OUT}/paper_fig3_calibration.png'
    fig.savefig(f, bbox_inches='tight')
    print('saved', f)


HIST_TAG = 'hm4000'   # the historical run the projections start from (gamma_0 4000, Budd p = 1, prescribed N; the
                      # projections switch to p = 3 with flotation N at 2019)
T_MID = 2003.0                 # comparison window starts here, after the 1995-2001 start-up transient (Sect. 4)
MIPKIT = '/g/data/au88/ismip6/2300/forcings/ISMIP7/AIS/obs/mipkit/AntarcticaObsISMIP7-v1.2.nc'
YTS = 365.0 * 24 * 3600


def hist_fields(tag=HIST_TAG):
    """Thickness/Vel at the first output, at the output nearest T_MID and at the last output, and the last ocean mask,
    from the historical run's outbin (streamed; cached in models/paper_fig4_fields_<tag>_v2.npz). The outbin holds
    raw SI values: Vel in m/s (converted here to m/yr)."""
    cache = f'{ROOT}/models/paper_fig4_fields_{tag}_v2.npz'
    try:
        z = np.load(cache)
        return {k: (float(z[k]) if z[k].ndim == 0 else z[k]) for k in z.files}
    except OSError:
        pass
    p = f'{ROOT}/execution_SSA/AIS3_historical_1995_2019_SSA_{tag}/AIS3_historical_1995_2019_SSA_{tag}.outbin'
    want = {'Thickness', 'Vel', 'MaskOceanLevelset'}
    out, last = {}, {}
    with open(p, 'rb') as f:
        while True:
            b = f.read(4)
            if len(b) < 4:
                break
            name = f.read(int(np.frombuffer(b, '<i4')[0])).rstrip(b'\x00').decode()
            t = float(np.frombuffer(f.read(8), '<f8')[0]) / YTS
            f.read(4)
            typ = int(np.frombuffer(f.read(4), '<i4')[0])
            M = int(np.frombuffer(f.read(4), '<i4')[0])
            N = int(np.frombuffer(f.read(4), '<i4')[0]) if typ in (3, 4) else 1
            size = M * N * (1 if typ == 2 else (4 if typ == 4 else 8))
            if name in want and typ in (1, 3):
                a = np.frombuffer(f.read(size), '<f8').copy()
                if name == 'Vel':
                    a = a * YTS
                if f'{name}_0' not in out:
                    out[f'{name}_0'], out[f'{name}_t0'] = a, t
                if abs(t - T_MID) < abs(out.get(f'{name}_tm', -1e9) - T_MID):
                    out[f'{name}_m'], out[f'{name}_tm'] = a, t
                last[name], last[f'{name}_t'] = a, t
            else:
                f.seek(size, 1)
    for k in want:
        out[f'{k}_1'], out[f'{k}_t1'] = last[k], last[f'{k}_t']
    np.savez(cache, **out)
    return out


def cpom_mean_on_mesh(x, y, y0=1995, y1=2018):
    """Mean of CPOM's annual dH/dt slices y0..y1 (nan-mean; nan where fewer than half the years have data), sampled at
    the vertices from the 1 km grid by nearest cell."""
    ds = netCDF4.Dataset(MIPKIT)
    gx, gy = ds['x1km'][:].astype(float), ds['y1km'][:].astype(float)
    ix = np.clip(np.rint((x - gx[0]) / (gx[1] - gx[0])).astype(int), 0, gx.size - 1)
    iy = np.clip(np.rint((y - gy[0]) / (gy[1] - gy[0])).astype(int), 0, gy.size - 1)
    tv = netCDF4.num2date(ds['cpom_dhdt_time'][:], ds['cpom_dhdt_time'].units)
    s, n = np.zeros(x.size), np.zeros(x.size)
    for k, tt in enumerate(tv):
        if y0 <= tt.year <= y1:
            v = np.ma.filled(ds['dhdt_cpom'][k, :, :].astype(float), np.nan)[iy, ix]
            ok = np.isfinite(v)
            s[ok] += v[ok]
            n[ok] += 1
    ds.close()
    nyr = y1 - y0 + 1
    return np.where(n >= nyr / 2, s / np.maximum(n, 1), np.nan)


def fig4(d):
    h = hist_fields()
    nv = d['x'].size
    assert h['Thickness_0'].size == nv, 'historical run is not on the inverted mesh'
    yrs = h['Thickness_t1'] - h['Thickness_tm']
    dhdt = (h['Thickness_1'] - h['Thickness_m']) / yrs
    dhdt_all = (h['Thickness_1'] - h['Thickness_0']) / (h['Thickness_t1'] - h['Thickness_t0'])
    dv = h['Vel_1'] - h['Vel_m']
    ice = d['il'] < 0
    gr = ice & (h['MaskOceanLevelset_1'] > 0)
    obs_all = cpom_mean_on_mesh(d['x'], d['y'], 1995, 2018)
    ok = gr & np.isfinite(obs_all)
    print(f'  1995.1-2019.0 vs CPOM 1995-2018: grounded n {int(ok.sum())} of {int(gr.sum())}; RMSE '
          f'{np.sqrt(np.mean((dhdt_all[ok] - obs_all[ok]) ** 2)):.3f} m/yr, bias {np.mean(dhdt_all[ok] - obs_all[ok]):+.3f},'
          f' correlation {np.corrcoef(dhdt_all[ok], obs_all[ok])[0, 1]:.2f}')
    obs = cpom_mean_on_mesh(d['x'], d['y'], int(round(h['Thickness_tm'])), 2018)
    ok = gr & np.isfinite(obs)
    print(f'  {h["Thickness_tm"]:.2f}-{h["Thickness_t1"]:.2f} vs CPOM {int(round(h["Thickness_tm"]))}-2018: grounded n '
          f'{int(ok.sum())}; RMSE {np.sqrt(np.mean((dhdt[ok] - obs[ok]) ** 2)):.3f} m/yr, bias '
          f'{np.mean(dhdt[ok] - obs[ok]):+.3f}, correlation {np.corrcoef(dhdt[ok], obs[ok])[0, 1]:.2f}')
    fast = ice & (h['Vel_m'] > 100)
    print(f'  speed change {h["Vel_tm"]:.2f}-{h["Vel_t1"]:.2f}: ice faster than 100 m/yr at the start: median '
          f'{np.median(dv[fast]):+.1f} m/yr; max {np.max(dv[ice]):+.0f}, min {np.min(dv[ice]):+.0f}')
    ase = gr & (d['x'] > ASE[0]) & (d['x'] < ASE[1]) & (d['y'] > ASE[2]) & (d['y'] < ASE[3])
    oka = ase & np.isfinite(obs)
    print(f'  ASE grounded: mean dH/dt model {np.mean(dhdt[oka]):+.3f}, CPOM {np.mean(obs[oka]):+.3f} m/yr; '
          f'model min {np.min(dhdt[ase]):.2f}, CPOM min {np.nanmin(obs[ase]):.2f}')
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.95), gridspec_kw=dict(wspace=0.03))
    gx, gy, idx, _ = grid(d, (-2800e3, 2800e3, -2400e3, 2400e3), 3e3)
    dnorm = TwoSlopeNorm(0, -1.0, 1.0)
    im0 = draw(axs[0], gx, gy, idx, np.clip(np.where(gr, obs, np.nan), -1, 1), ice, d, cmap=DIV.reversed(),
               norm=dnorm)
    draw(axs[1], gx, gy, idx, np.clip(np.where(gr, dhdt, np.nan), -1, 1), ice, d, cmap=DIV.reversed(), norm=dnorm)
    im2 = draw(axs[2], gx, gy, idx, np.clip(dv, -200, 200), ice, d, cmap=DIV, norm=TwoSlopeNorm(0, -200, 200))
    for ax, s, t in zip(axs, 'abc', ('Observed d$H$/d$t$ (CPOM)', 'Modelled d$H$/d$t$', 'Modelled speed change')):
        label(ax, s)
        ax.set_title(t, fontsize=8.5, color=INK2, pad=2)
    cb = fig.colorbar(im0, ax=axs[:2], orientation='horizontal', fraction=0.06, pad=0.03, aspect=40,
                      ticks=[-1, -0.5, 0, 0.5, 1], extend='both')
    cb.set_label('Thickness change 2003$-$2019, grounded ice (m yr$^{-1}$)')
    cb.outline.set_visible(False)
    cb2 = fig.colorbar(im2, ax=axs[2], orientation='horizontal', fraction=0.06, pad=0.03, aspect=20,
                       ticks=[-200, -100, 0, 100, 200], extend='both')
    cb2.set_label('2019 $-$ 2003 (m yr$^{-1}$)')
    cb2.outline.set_visible(False)
    f = f'{OUT}/paper_fig4_historical.png'
    fig.savefig(f, bbox_inches='tight')
    print('saved', f)


if __name__ == '__main__':
    which = sys.argv[1:] or ['1', '2', '3', '4']
    if {'1', '2', '4'} & set(which):
        d = load_mesh()
        if '1' in which:
            fig1(d)
        if '2' in which:
            fig2(d)
        if '4' in which:
            fig4(d)
    if '3' in which:
        fig3()
