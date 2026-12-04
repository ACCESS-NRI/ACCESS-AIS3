"""SEM1 vs v2 floating-ice melt by basin through the ssp585 CESM2-WACCM projections (paper Sect. 6.2 TODO).

SEM1 (sub-element melt on partly floating elements) refits deltaT_k so that present-day melt matches the same basin
targets as v2. The paper's proposed mechanism for SEM1 giving slightly *less* loss under ssp585: the refit lowers
deltaT_k, so melt under the large shelves is lower, which outweighs the extra melt at the grounding line. This compares
basin melt (Gt/yr, floating vertices, lumped vertex areas) at selected years in the two runs, and splits each basin's
melt into vertices within 5 km of the grounding line and the rest (the shelf interior).

Basins: the 16 IMBIE2-based ISMIP6 basins in basalforcings.basin_id (per element); a vertex takes the basin of the
first element listing it. Each basin is described by the area-weighted longitude of its floating ice.
usage: python check_sem1_basin_melt.py      (reads models/*_history.npz; login node)
"""
import glob
import json
import numpy as np
import netCDF4
from scipy.spatial import cKDTree

ROOT = '/g/data/au88/jh7060/ACCESS-AIS3'
M = f'{ROOT}/models'
RUNS = {'v2': 'ssp585_cesm2_ref_ref_coupledN_p3_hm4000', 'SEM1': 'ssp585_cesm2_ref_ref_coupledN_p3_hm4000sem1'}
YEARS = [2019.1, 2050.0, 2100.0, 2150.0, 2200.0, 2250.0, 2300.0]
RHO_I = 917.0

nc = netCDF4.Dataset(f'{M}/AIS3_proj_ssa_{RUNS["v2"]}_2050.nc')
x, y = nc['mesh/x'][:].astype(float), nc['mesh/y'][:].astype(float)
el = nc['mesh/elements'][:].astype(int) - 1
bid_el = np.asarray(nc['basalforcings/basin_id'][:]).astype(int).ravel()
nc.close()
ex, ey = x[el], y[el]
a_el = 0.5 * np.abs((ex[:, 1] - ex[:, 0]) * (ey[:, 2] - ey[:, 0]) - (ex[:, 2] - ex[:, 0]) * (ey[:, 1] - ey[:, 0]))
va = np.zeros(x.size)
bid = np.zeros(x.size, int)
for k in range(3):
    np.add.at(va, el[:, k], a_el / 3)
    bid[el[:, k]] = bid_el
basins = np.unique(bid_el)
lon = np.degrees(np.arctan2(x, y))
target = json.load(open(f'{M}/melt_calibration_hm.json'))['target_gt_per_yr']


def state(run, year):
    for f in sorted(glob.glob(f'{M}/AIS3_proj_ssa_{run}_*-*_history.npz')):
        if 'smoke' in f:
            continue
        z = np.load(f)
        t = z['times']
        i = int(np.argmin(np.abs(t - year)))
        if abs(t[i] - year) < 0.06:
            # floating ICE: ocean side of the grounding line AND thicker than the 1 m minimum (open-ocean vertices
            # inside the fixed front carry a melt rate but no ice)
            fl = (np.asarray(z['ocean_levelset'][i], float) < 0) & (np.asarray(z['thickness'][i], float) > 1.01)
            return np.asarray(z['melt'][i], float), np.where(fl, -1.0, 1.0)
    return None, None


rows = {}
for name, run in RUNS.items():
    for yr in YEARS:
        m, ol = state(run, yr)
        if m is None:
            continue
        fl = ol < 0
        gl = cKDTree(np.column_stack([x[~fl], y[~fl]]))
        near = np.zeros(x.size, bool)
        d, _ = gl.query(np.column_stack([x[fl], y[fl]]), distance_upper_bound=5e3, workers=4)
        near[np.flatnonzero(fl)[np.isfinite(d)]] = True
        g = m * va * RHO_I / 1e12                       # Gt/yr per vertex (melt in m ice/yr)
        rows[(name, yr)] = {b: (g[fl & (bid == b)].sum(), g[fl & near & (bid == b)].sum()) for b in basins}

fl0 = state(RUNS['v2'], 2019.1)[1] < 0
print('basin  lon(floating)  target   ' + '  '.join(f'{yr:>17.0f}' for yr in YEARS))
print('                       Gt/yr   ' + '  '.join(f'{"v2  SEM1-v2":>17s}' for _ in YEARS))
for b in basins:
    w = va * (fl0 & (bid == b))
    lb = np.degrees(np.arctan2((np.sin(np.radians(lon)) * w).sum(), (np.cos(np.radians(lon)) * w).sum()))
    s = f'{b:5d}  {lb:8.0f}  {target[b - 1]:10.1f}   '
    for yr in YEARS:
        if ('v2', yr) in rows and ('SEM1', yr) in rows:
            v, e = rows[('v2', yr)][b][0], rows[('SEM1', yr)][b][0]
            s += f'{v:8.1f} {e - v:+8.1f}  '
    print(s)
print('\ntotals (Gt/yr): all floating ice, and within 5 km of the grounding line')
for yr in YEARS:
    if ('v2', yr) in rows and ('SEM1', yr) in rows:
        v = rows[('v2', yr)]
        e = rows[('SEM1', yr)]
        tv, te = sum(a for a, _ in v.values()), sum(a for a, _ in e.values())
        nv, ne = sum(c for _, c in v.values()), sum(c for _, c in e.values())
        print(f'{yr:7.1f}  all: v2 {tv:8.1f}  SEM1 {te:8.1f} ({te - tv:+7.1f})   <5 km of GL: v2 {nv:7.1f}  SEM1 {ne:7.1f} '
              f'({ne - nv:+6.1f})   interior: {tv - nv:8.1f} vs {te - ne:8.1f} ({(te - ne) - (tv - nv):+7.1f})')
