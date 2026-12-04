"""Check the animation's ice mask (animate_ssa_projection.py) against the model state in the history files.

For each saved integer year of an SSA collapse run: vertices the animation hides (inside the 2019 ice front,
cumulative collapsed_at <= year) should hold min_thickness ice; vertices it shows should not be at
min_thickness. Prints counts per decade, and where hidden-but-thick vertices are (grounded or floating).
"""
import re, os, glob, sys
import numpy as np, netCDF4
ROOT = '/g/data/au88/jh7060/ACCESS-AIS3'
exp = sys.argv[1] if len(sys.argv) > 1 else 'ssp585_cesm2_ref_ref_collapse'
nc = netCDF4.Dataset(f'{ROOT}/models/AIS3_proj_ssa_init.nc')
il0 = np.asarray(nc['mask']['ice_levelset'][:], float).ravel()
hmin = 1.0   # ISSM default md.masstransport.min_thickness (not set in ais_0.1_SSA.py, not in the netCDF)
nc.close()
files = []
for f in glob.glob(f'{ROOT}/models/AIS3_proj_ssa_{exp}_*_history.npz'):
    m = re.fullmatch(rf'AIS3_proj_ssa_{re.escape(exp)}_(\d+)-(\d+)_history\.npz', os.path.basename(f))
    if m and int(m.group(2)) > int(m.group(1)):
        files.append((int(m.group(1)), f))
files.sort()
removed = np.full(il0.shape, np.inf)
for _, f in files:
    c = np.load(f)['collapsed_at'].astype(float); m = np.isfinite(c)
    removed[m] = np.minimum(removed[m], c[m])
print(f'min_thickness {hmin}; vertices ever removed {np.isfinite(removed).sum()}; '
      f'removal-time range {np.nanmin(np.where(np.isfinite(removed), removed, np.nan))} - {removed[np.isfinite(removed)].max()}')
print('year  hidden  hidden&H>hmin+1  (grounded)  shown&H<=hmin+0.01  (grounded)  hidden&H>hmin+1 p50/p99 H')
for t0, f in files:
    d = np.load(f); t = d['times']
    for k in np.where(np.isclose(t, np.round(t)) & (np.round(t) % 10 == 0))[0]:
        y = t[k]; H = d['thickness'][k].astype(float); ol = d['ocean_levelset'][k].astype(float)
        hid = (il0 < 0) & (removed <= y + 1e-6); shw = (il0 < 0) & ~hid
        bad1 = hid & (H > hmin + 1); bad2 = shw & (H <= hmin + 0.01)
        q = np.percentile(H[bad1], [50, 99]).round(1) if bad1.any() else '-'
        print(f'{y:.0f}  {hid.sum():7d}  {bad1.sum():7d}  ({(bad1 & (ol > 0)).sum():6d})  '
              f'{bad2.sum():7d}  ({(bad2 & (ol > 0)).sum():6d})  {q}', flush=True)
