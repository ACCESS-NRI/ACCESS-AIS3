"""Locate the post-collapse speed spikes and the thickness runaway in the v2 collapse run (worklog 6.35).

Reads the sub-solve outbins of one collapse chunk (execution_SSA/<run>_sub<year>.0/, two outputs each: step 1 and
the year end) and the mesh/state of the chunk's start checkpoint (netCDF4 only: the full model does not fit on a
login node). Per output: max speed and where, count of vertices > 1e5 m/yr, max thickness, and the distance from
the fast vertices to the vertices removed at that sub-solve's start (ice-free = thickness at min_thickness in the
first output but not at the end of the previous sub-solve), and to the 84-vertex runaway cluster (x 2490, y -411 km).

usage: python check_collapse_blowup.py [exp] [chunk start] [first year] [last year] [run-dir suffix]
       (defaults: ssp585_cesm2_ref_ref_collapse_coupledN_p3_hm4000 2175 2175 2182 _runaway_20261125; '' for live dirs)
"""
import os
import sys
import numpy as np
import netCDF4
import pyissm
import pyissm.model.execute as ex

ROOT = '/g/data/au88/jh7060/ACCESS-AIS3'
exp = sys.argv[1] if len(sys.argv) > 1 else 'ssp585_cesm2_ref_ref_collapse_coupledN_p3_hm4000'
c0 = int(sys.argv[2]) if len(sys.argv) > 2 else 2175
y0 = int(sys.argv[3]) if len(sys.argv) > 3 else 2175
y1 = int(sys.argv[4]) if len(sys.argv) > 4 else 2182
c1 = c0 + 25
SUFFIX = sys.argv[5] if len(sys.argv) > 5 else '_runaway_20261125'  # run dirs archived after the 2180 blow-up

nc = netCDF4.Dataset(f'{ROOT}/models/AIS3_proj_ssa_{exp}_{c0}.nc')
x = nc['mesh']['x'][:].astype(float)
y = nc['mesh']['y'][:].astype(float)
el = nc['mesh']['elements'][:].astype(int) - 1
bed = nc['geometry']['bed'][:].astype(float)
fric = nc['friction']['coefficient'][:].astype(float).ravel() if 'friction' in nc.groups else None
H0 = nc['geometry']['thickness'][:].astype(float)
il0 = nc['mask']['ice_levelset'][:].astype(float)
nc.close()
nv = x.size
HMIN = 1.0
clus = np.hypot(x - 2490e3, y + 411e3) < 15e3



def ring(mask):
    out = mask.copy()
    out[el[np.any(mask[el], axis=1)].ravel()] = True
    return out


def outputs(year):
    n = f'AIS3_proj_ssa_{exp}_{c0}-{c1}_sub{year:.1f}'
    r = ex.parse_results_from_disk(pyissm.model.Model(), f'{ROOT}/execution_SSA/{n}{SUFFIX}/{n}.outbin')
    steps = list(r.steps) if hasattr(r, 'steps') else [r]
    return [(float(s.time), np.asarray(s.Vel, float).ravel(), np.asarray(s.Thickness, float).ravel(),
             np.asarray(s.MaskOceanLevelset, float).ravel()) for s in steps]


H_prev = H0
print(f'{exp}, chunk {c0}; {int(clus.sum())} vertices within 15 km of the runaway cluster; '
      f'{int((il0 < 0).sum())} ice vertices at {c0}')
for yr in range(y0, y1 + 1):
    outs = outputs(yr)
    t, v, H, oln = outs[0]
    removed = (np.abs(H - HMIN) < 1e-6) & (H_prev > HMIN + 1e-6)
    near = ring(ring(removed))
    for t, v, H, oln in outs:
        fast = v > 1e5
        i = int(np.argmax(v))
        j = int(np.argmax(H))
        if fast.any() and removed.any():
            from scipy.spatial import cKDTree
            dist = cKDTree(np.column_stack([x[removed], y[removed]])).query(np.column_stack([x[fast], y[fast]]))[0]
            dtxt = f'fast->removed median {np.median(dist) / 1e3:6.1f} km, {int((fast & near).sum())} within 2 rings'
        else:
            dtxt = ''
        print(f'{t:8.2f}  removed {int(removed.sum()):5d}  max vel {v[i]:9.3e} at ({x[i] / 1e3:7.1f},{y[i] / 1e3:7.1f}) '
              f'gr={oln[i] > 0} bed {bed[i]:6.0f}  n>1e5 {int(fast.sum()):5d} (cluster {int((fast & clus).sum()):3d})  '
              f'max H {H[j]:9.3e} at ({x[j] / 1e3:7.1f},{y[j] / 1e3:7.1f}); cluster max H {H[clus].max():8.1f} '
              f'vel {v[clus].max():9.3e}  {dtxt}')
    H_prev = outs[-1][2]
