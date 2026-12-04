"""Speed, thickness and Courant-limited step of a collapse-run solve's outputs (worklog 6.35, 2026-12-02).

For each output in an outbin: max ice speed and thickness on the whole sheet and within 60 km of the 2199 Denman
grounding-line runaway (x 2458, y -405 km), and the CFL-1 time step min(h / |u|) over ice elements, with h = 2 x area
/ longest edge (an element's smallest height) and |u| the largest vertex speed of the element.

usage: python check_collapse_step.py <outbin> [checkpoint .nc for the mesh and ice mask]
  (default checkpoint: models/AIS3_proj_ssa_ssp585_cesm2_ref_ref_collapse_coupledN_p3_hm4000_2199.nc)
"""
import sys
import numpy as np
import netCDF4
import pyissm
import pyissm.model.execute as ex

ROOT = '/g/data/au88/jh7060/ACCESS-AIS3'
outbin = sys.argv[1]
ckpt = sys.argv[2] if len(sys.argv) > 2 else \
    f'{ROOT}/models/AIS3_proj_ssa_ssp585_cesm2_ref_ref_collapse_coupledN_p3_hm4000_2199.nc'
nc = netCDF4.Dataset(ckpt)
x = nc['mesh/x'][:].astype(float)
y = nc['mesh/y'][:].astype(float)
el = nc['mesh/elements'][:].astype(int) - 1
il = nc['mask/ice_levelset'][:].astype(float)
v_start = nc['initialization/vel'][:].astype(float)
nc.close()
ex_, ey_ = x[el], y[el]
area = 0.5 * np.abs((ex_[:, 1] - ex_[:, 0]) * (ey_[:, 2] - ey_[:, 0]) - (ex_[:, 2] - ex_[:, 0]) * (ey_[:, 1] - ey_[:, 0]))
edge = np.stack([np.hypot(ex_[:, i] - ex_[:, (i + 1) % 3], ey_[:, i] - ey_[:, (i + 1) % 3]) for i in range(3)], 1)
h = 2 * area / edge.max(1)
ice = il < 0
ice_el = np.all(ice[el], axis=1)
near = np.hypot(x - 2458e3, y + 405e3) < 60e3


def cfl(v):
    ve = v[el].max(1)
    t = np.where(ice_el & (ve > 1), h / ve, np.inf)
    return t.min()


print(f'start (checkpoint): max speed near site {v_start[ice & near].max():9.0f} m/yr; CFL-1 step {cfl(v_start):.5f} yr')
r = ex.parse_results_from_disk(pyissm.model.Model(), outbin)
for s in (list(r.steps) if hasattr(r, 'steps') else [r]):
    H = np.asarray(s.Thickness, float).ravel()
    v = np.asarray(s.Vel, float).ravel()
    print(f't={float(s.time):8.3f}: max speed {v[ice].max():.3e} (near site {v[ice & near].max():.3e}); max H {H[ice].max():9.0f} '
          f'(near site {H[ice & near].max():8.0f}); CFL-1 step {cfl(v):.5f} yr; ice faster than 10 km/yr: '
          f'{int((ice & (v > 1e4)).sum())} vertices')
