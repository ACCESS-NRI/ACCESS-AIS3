"""Thickness/speed history near the West Ice Shelf coast hot spot (x 2443-2490, y -399..-411 km) in several runs
(worklog 6.35, collapse blow-up). Reads the stitched chunk histories (thickness, vel) and the mesh (netCDF4).
usage: python check_wis_thickening.py
"""
import glob, os, re
import numpy as np
import netCDF4
M = '/g/data/au88/jh7060/ACCESS-AIS3/models'
nc = netCDF4.Dataset(f'{M}/AIS3_proj_ssa_ssp585_cesm2_ref_ref_collapse_coupledN_p3_hm4000_2175.nc')
x = nc['mesh']['x'][:].astype(float); y = nc['mesh']['y'][:].astype(float); bed = nc['geometry']['bed'][:].astype(float)
nc.close()
box = (x > 2400e3) & (x < 2520e3) & (y > -450e3) & (y < -360e3)
print(f'{int(box.sum())} vertices in box; bed range {bed[box].min():.0f}..{bed[box].max():.0f}')
V2 = '_coupledN_p3_hm4000'
for exp in ('ctrl' + V2, 'ssp585_cesm2_ref_ref' + V2, 'ssp585_cesm2_ref_ref_collapse' + V2, 'ctrl',
            'ssp585_cesm2_ref_ref_collapse'):
    pat = re.compile(rf'^AIS3_proj_ssa_{re.escape(exp)}_(\d{{4}})-(\d{{4}})_history\.npz$')
    fs = sorted((int(m.group(1)), f) for f in glob.glob(f'{M}/AIS3_proj_ssa_{glob.escape(exp)}_*_history.npz')
                if (m := pat.match(os.path.basename(f))))
    print(f'== {exp}')
    for t0, f in fs:
        h = np.load(f)
        t = h['times']; H = h['thickness'][:, box]; v = h['vel'][:, box]
        for k in sorted(set([0, len(t) - 1])):
            i = int(np.argmax(H[k]))
            print(f'  {t[k]:8.2f}  box max H {H[k].max():7.0f} (bed {bed[box][i]:5.0f}, at {x[box][i]/1e3:.0f},{y[box][i]/1e3:.0f})'
                  f'  n(H>2000) {int((H[k] > 2000).sum()):5d}  max vel {v[k].max():8.0f}')
