import pyissm
import ccdtools as ccdtools
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import geopandas as gpd
import pandas as pd
import xarray as xr
import os
import glob
import copy
import sys
from pathlib import Path

# Site settings (paths, NCI project, ISSM build): edit config/site.env, not this file. Found
# from this script's folder, or from the working directory upwards in a generated notebook.
_here = Path(globals().get('__file__', Path.cwd() / '_')).resolve().parent
sys.path[:0] = [str(p) for p in (_here, *_here.parents) if (p / 'ais3_site.py').exists()][:1]
import ais3_site as site


def racmo_mean_smb(md, y0, y1):
    """Time-mean RACMO2.4p1 smbgl over calendar years y0..y1 on md's mesh, in m ice eq/yr.

    Same unit handling as historical_dhdt_tuning (monthly kg/m^2 summed, divided by rho_ice),
    averaged over the years. Uses the module-level `catalog`.
    """
    data = catalog.load_dataset('racmo2.4p1_monthly_11km_1979-2023')
    smbgl = data['smbgl']
    rx, ry = pyissm.tools.general.ll_to_xy(data['lat'].values, data['lon'].values, -1)
    sel = smbgl.sel(time=(smbgl['time.year'] >= y0) & (smbgl['time.year'] <= y1))
    n_years = y1 - y0 + 1
    assert sel.sizes['time'] == 12 * n_years, f"expected {12 * n_years} months, got {sel.sizes['time']}"
    mean_myr = (sel.sum('time') / n_years / md.materials.rho_ice).squeeze('height').to_numpy()
    out = pyissm.data.interp.points_to_mesh(rx, ry, mean_myr, md.mesh.x, md.mesh.y)
    n_nan = int(np.isnan(out).sum())
    print(f"   RACMO {y0}-{y1} mean SMB: mesh-mean {np.nanmean(out):.3f} m ice eq/yr, "
          f"{n_nan} vertices outside RACMO coverage set to 0")
    return np.nan_to_num(out, nan=0.0)


def sync_mesh_z(md):
    """Recompute the extruded mesh's vertex z from the current geometry (base + sigma*H).

    Keeps each column's relative layer spacing (sigma from the existing z), so it works even if
    md.mesh.z is stale -- e.g. after geometry was edited without touching z, as the thickness
    restoration (restore_floored_thickness.py) and the historical chunk resume did.
    """
    nv = md.mesh.numberofvertices
    nvb = int(md.mesh.numberofvertices2d)
    n_layers = nv // nvb
    assert n_layers * nvb == nv
    assert np.asarray(md.mesh.vertexonbase).astype(bool).ravel()[:nvb].all()
    assert np.asarray(md.mesh.vertexonsurface).astype(bool).ravel()[-nvb:].all()
    z = np.asarray(md.mesh.z, dtype=float).ravel().reshape(n_layers, nvb)
    span = z[-1] - z[0]
    safe = np.abs(span) > 1e-9
    sigma = np.where(safe[None, :], (z - z[0]) / np.where(safe, span, 1.0)[None, :],
                     np.linspace(0.0, 1.0, n_layers)[:, None])
    base = np.asarray(md.geometry.base, dtype=float).ravel()[:nvb]
    thick = np.asarray(md.geometry.thickness, dtype=float).ravel()[:nvb]
    d_base = np.abs(z[0] - base)
    d_surf = np.abs(z[-1] - (base + thick))
    print(f"   mesh.z vs geometry before sync: base max {d_base.max():.3f} m ({int((d_base > 0.01).sum())} "
          f"columns off by >1 cm), surface max {d_surf.max():.3f} m ({int((d_surf > 0.01).sum())} columns)")
    md.mesh.z = (base[None, :] + sigma * thick[None, :]).ravel()


def use_ssa_budd_friction_no_pins(md):
    """Swap the HO model's Schoof friction and velocity pins for the SSA track's friction.

    The HO Schoof field cannot run without its ~176k pinned columns (spcvx/spcvy = observed
    velocity): released on the 1995 state it reaches 2e8 m/yr, and the pinned columns themselves
    thicken by up to ~3 km over the historical run (worklog 6.21, 6.23). The SSA track's Budd p=q=1
    field (coefficient and Ehrenfeucht N, coupling 3, limit 0.07) runs pin-free on the same 1995
    state, max 5.5 km/yr (worklog 6.27). Copied up every column from models/AIS3_proj_ssa_init.nc,
    whose 2D mesh is the HO base layer (checked).
    """
    import netCDF4
    nv = md.mesh.numberofvertices
    nvb = int(md.mesh.numberofvertices2d)
    nl = nv // nvb
    s = netCDF4.Dataset(f'{model_dir}/AIS3_proj_ssa_init.nc')
    assert np.allclose(np.asarray(s['mesh'].variables['x'][:]), np.asarray(md.mesh.x)[:nvb])
    assert np.allclose(np.asarray(s['mesh'].variables['y'][:]), np.asarray(md.mesh.y)[:nvb])
    sf = s['friction']
    assert sf.getncattr('classtype') == 'friction.default' and int(sf.getncattr('coupling')) == 3
    assert np.all(np.asarray(sf.variables['p'][:]) == 1) and np.all(np.asarray(sf.variables['q'][:]) == 1)
    C2 = np.asarray(sf.variables['coefficient'][:], dtype=float).ravel()
    if HIST_FRICTION_C:
        _f, _k = HIST_FRICTION_C.rsplit(':', 1)
        _C = np.asarray(np.load(_f)[_k], dtype=float).ravel()
        assert _C.size == nvb, (_C.size, nvb)
        print(f"-- Friction coefficient from {HIST_FRICTION_C}: changed at {int((np.abs(_C - C2) > 1e-9).sum())} "
              f"vertices (factor median {np.median((_C / np.where(C2 > 0, C2, 1))[np.abs(_C - C2) > 1e-9]):.3f})")
        C2 = _C
    N2 = np.asarray(sf.variables['effective_pressure'][:], dtype=float).ravel()
    lim = float(sf.getncattr('effective_pressure_limit'))
    s.close()
    print(f"-- Friction: {type(md.friction).__name__} -> SSA Budd p=q=1 (coupling 3, limit {lim}); "
          f"grounded C median {np.median(C2[(np.asarray(md.mask.ocean_levelset).ravel()[:nvb] > 0)]):.0f}")
    md.friction = pyissm.model.classes.friction.default()
    md.friction.coefficient = np.tile(C2, nl)
    md.friction.p = np.ones(md.mesh.numberofelements)
    md.friction.q = np.ones(md.mesh.numberofelements)
    md.friction.coupling = 3
    md.friction.linearize = 0
    md.friction.effective_pressure = np.tile(N2, nl)
    md.friction.effective_pressure_limit = lim
    pinned = np.isfinite(np.asarray(md.stressbalance.spcvx, dtype=float).ravel())
    print(f"-- Releasing all velocity pins: {int(pinned.sum())} vertices "
          f"({int(pinned[:nvb].sum())} columns)")
    md.stressbalance.spcvx = np.full(nv, np.nan)
    md.stressbalance.spcvy = np.full(nv, np.nan)
    md.stressbalance.spcvz = np.full(nv, np.nan)


def adopt_final_state(md):
    """Make the transient's last step the model's own state before save_model.

    solve() fills md.results only, so without this save_model writes the transient's INPUT
    geometry -- the reason neither relaxation ever reached downstream steps (worklog 4y).
    Carries Thickness and MaskOceanLevelset; base/surface are recomputed from them with the
    hydrostatic-floating/bed-grounded formula (raw output Base can sit below bed at newly
    grounded vertices, worklog 4o); velocities go to md.initialization when saved.
    """
    ts = md.results.TransientSolution
    nv = md.mesh.numberofvertices

    def last(field):
        if isinstance(ts, list):
            return np.asarray(getattr(ts[-1], field), dtype=float).ravel().copy()
        raw = np.asarray(getattr(ts, field), dtype=float).ravel()
        return raw.reshape(raw.size // nv, nv)[-1].copy()

    thick = last('Thickness')
    ol = last('MaskOceanLevelset')
    bed = np.asarray(md.geometry.bed, dtype=float).ravel()
    ri = float(md.materials.rho_ice)
    rw = float(md.materials.rho_water)
    base = np.maximum(np.where(ol >= 0, bed, -thick * ri / rw), bed)
    old_thick = np.asarray(md.geometry.thickness, dtype=float).ravel()
    old_ol = np.asarray(md.mask.ocean_levelset, dtype=float).ravel()
    md.geometry.thickness = thick
    md.geometry.base = base
    md.geometry.surface = base + thick
    md.mask.ocean_levelset = ol
    set_vel = []
    for field in ('Vx', 'Vy', 'Vz', 'Vel'):
        try:
            setattr(md.initialization, field.lower(), last(field))
            set_vel.append(field)
        except (AttributeError, ValueError):
            pass
    d = thick - old_thick
    print(f"   adopted final transient state: mean|dH| {np.abs(d).mean():.3f} m, max|dH| "
          f"{np.abs(d).max():.2f} m; grounded/floating changed at "
          f"{100 * np.mean((ol >= 0) != (old_ol >= 0)):.3f}% of vertices; initialization set: {set_vel}")


def rescale_rheology_B_d2(md, B_ref_2d):
    """Rescale md's 3D rheology_B column by column to a 2D reference B, keeping the vertical
    profile ("D2", worklog 5c).

    Grounded columns match the deformation-weighted column B, B_eff = (sum w B^-n / sum w)^(-1/n)
    with w = (1 - sigma)^(n+1) (sigma 0 at the bed), so the soft basal layers count as they do for
    shear flow; floating columns match the plain column mean (plug flow). HO's steady-state
    temperature makes its basal ice much softer than the reference, which made HO flow ~9% too
    fast; with this rescale a diagnostic solve gave grounded surface speed / observed median 1.00.
    Idempotent: a column already matching the reference gets scale 1.
    """
    nv = md.mesh.numberofvertices
    nvb = int(md.mesh.numberofvertices2d)
    nl = nv // nvb
    B_ref_2d = np.asarray(B_ref_2d, dtype=float).ravel()
    assert B_ref_2d.size == nvb, f'reference B has {B_ref_2d.size} values, base layer has {nvb}'
    z = np.asarray(md.mesh.z, dtype=float).ravel().reshape(nl, nvb)
    span = z[-1] - z[0]
    sig = (z - z[0]) / np.where(np.abs(span) > 1e-9, span, 1.0)[None, :]
    w = np.diff(sig, axis=0)
    wsum = w.sum(axis=0)
    Bh = np.asarray(md.materials.rheology_B, dtype=float).ravel().reshape(nl, nvb)
    n = float(np.unique(np.asarray(md.materials.rheology_n).ravel())[0])
    B_mean = (0.5 * (Bh[1:] + Bh[:-1]) * w).sum(axis=0) / np.maximum(wsum, 1e-12)
    wdef = (1.0 - sig) ** (n + 1.0)
    wd = 0.5 * (wdef[1:] + wdef[:-1]) * w
    A_mid = 0.5 * (Bh[1:] ** -n + Bh[:-1] ** -n)
    B_eff = ((wd * A_mid).sum(axis=0) / np.maximum(wd.sum(axis=0), 1e-30)) ** (-1.0 / n)
    grounded = np.asarray(md.mask.ocean_levelset).ravel()[:nvb] > 0
    scale = np.where(grounded, B_ref_2d / B_eff, B_ref_2d / B_mean)
    scale = np.where(wsum > 0, scale, 1.0)
    md.materials.rheology_B = (Bh * scale[None, :]).ravel()
    print(f"   D2 rheology rescale: grounded median {np.median(scale[grounded]):.3f} "
          f"(p10 {np.percentile(scale[grounded], 10):.3f}, p90 {np.percentile(scale[grounded], 90):.3f}), "
          f"floating median {np.median(scale[~grounded]):.3f}")


def friction_law_info(md):
    """Return (control_parameter, field_attr, min_bound, max_bound) for md's friction law.

    Schoof (regularized Coulomb) inverts 'FrictionC' (field md.friction.C); Budd/Weertman (the
    'default' class) inverts 'FrictionCoefficient' (field md.friction.coefficient). The saved
    friction class (set by friction_law in ais_0.1_param.py) is the single source of truth.
    """
    if type(md.friction).__name__ == 'default':   # Budd / Weertman power law
        # VALIDATED bounds [0.05, 900] for p=q=1 (grounded RMSE 61.4 unregularised / 60.4 with
        # cf501=0.0001, see ais_0.1_param.py). The earlier [0.1, 10] bounds were tuned for the
        # superseded p=q=3 law (u ~ C^-6, `friconly_nfix`, RMSE 98.9) -- under p=q=1 (u ~ C^-2)
        # fast ice needs a much larger C for the same resisting stress, and that ceiling pinned
        # 41% of the domain at C=10 the first time p=1 was tried with it.
        return 'FrictionCoefficient', 'coefficient', 0.05, 900
    # Schoof (regularized Coulomb): tested directly for the Siple Coast trunk deficit and ruled
    # out on physics grounds, not just numerics -- see docs/inversion_worklog.md section 5.4.
    # Coupled-domain adjoint inversion of FrictionC is unstable near the Coulomb cap regardless
    # of solver settings, and a forward-only sweep across the full documented Cmax range
    # (0.17-0.84) left the Siple Coast trunk ratio completely unchanged from Budd's. Kept here
    # only so friction_law='schoof' remains loadable; not the recommended path.
    return 'FrictionC', 'C', 0.05, 250 ** 2        # Schoof (regularized Coulomb)


def extract_friction_inversion_domain(md):
    """Extract the friction-inversion subdomain with a floating/grounded ice-front boundary condition.

    Extracts ALL ice (ice_levelset_elements < 1, includes the ice-front elements), so the new
    mesh boundary coincides exactly with the true, contiguous ice margin -- not an arbitrary
    internal cut. extract() imposes Dirichlet (observed velocity) on every new boundary node by
    default (see Model.py: "Boundary conditions: Dirichlets on new boundary"); this is reverted
    to Neumann (NaN spc) at boundary nodes classified as floating (ocean_levelset < 0), i.e. true
    ice-shelf calving fronts, where the natural ocean-pressure BC is physically correct. Boundary
    nodes classified as grounded (ocean_levelset >= 0) -- both marine-terminating (bed below sea
    level, no shelf) and true land-terminating (bed above sea level, no ocean to push back
    against) -- keep extract()'s default Dirichlet, since Neumann has no obvious physical meaning
    there. Classification is per-vertex (mds.mask.ocean_levelset), not per-element, so it follows
    the true ice-front geometry exactly with no fragmentation.

    A prior version anchored only the Ronne-Filchner/Ross fronts (the two largest floating
    regions, found to blow up under pure Neumann at low friction coefficient) and left everything
    else -- including land-terminating margins -- as Neumann. That fixed Ronne-Filchner/Ross but
    left land-terminating margins with a physically meaningless Neumann BC, which was the actual
    cause of a ~1e10 m/yr blowup at coeff=1 (confirmed: switching those margins to Dirichlet here
    brought coeff=1 down to ~1.8e7 m/yr).
    """
    ice_levelset_elements = pyissm.tools.interp.vertex_to_element(md, md.mask.ice_levelset)
    mds = md.extract(ice_levelset_elements < 1)

    bnd = mds.mesh.vertexonboundary.astype(bool)
    ocean_ls = np.asarray(mds.mask.ocean_levelset).ravel()
    floating_bnd = bnd & (ocean_ls < 0)

    mds.stressbalance.spcvx[floating_bnd] = np.nan
    mds.stressbalance.spcvy[floating_bnd] = np.nan
    mds.stressbalance.spcvz[floating_bnd] = np.nan
    mds.mask.ice_levelset[floating_bnd] = 0

    return mds


def exp_contains(exp_file, x, y):
    """True for points (x, y) inside any polygon of an ISSM .exp file (pure Python, no wrappers).

    Gives the same vertex sets as ContourToNodes(..., 2) for constrain_Schoof.exp and
    PIG_Outline.exp on this mesh (checked 2026-11-17).
    """
    from matplotlib.path import Path as _P
    lines = open(exp_file).read().splitlines()
    inside = np.zeros(np.size(x), dtype = bool)
    pts = np.column_stack([np.ravel(x), np.ravel(y)])
    i = 0
    while i < len(lines):
        if lines[i].startswith('## Name'):
            n = int(lines[i + 3].split()[0])
            poly = np.array([[float(v) for v in lines[i + 5 + k].split()[:2]] for k in range(n)])
            inside |= _P(poly).contains_points(pts)
            i += 5 + n
        else:
            i += 1
    return inside


def load_shelf_rheology_B():
    """Floating-ice rheology B from the shelf rheology inversion: (extracted vertex ids, Bbar).

    Reads models/AIS3_ssa_rheology_floating_inv_lcurve/<rheology_lcurve_run>/, the output of the
    ssa_rheology_floating_inv_lcurve step at the chosen point (cf101=1, cf103=10, cf502=1e-17;
    validated grounded RMSE ~60 for the friction inversions warm-started with it). Until
    2026-11-16 this loaded the one-off execution_newB_rheology/run_001_1_10_1e-17 run directly;
    that run is what today's step produces (identical inputs), and finalize_newB_rheology.py
    saved it under run_004_1_10_1e-17. The June 2026 run_004 (before the geometry fixes, RMSE ~114
    when used as a warm start) is kept as run_004_1_10_1e-17.jun30_before_geometry_fixes;
    AIS3_inverted.nc and the existing HO track were built with that June field.
    """
    mr = pyissm.model.io.load_model(
        f'{model_dir}/AIS3_ssa_rheology_floating_inv_lcurve/{rheology_lcurve_run}/{rheology_lcurve_run}.nc')
    return np.asarray(mr.mesh.extractedvertices).ravel(), np.asarray(mr.results.StressbalanceSolution.MaterialsRheologyBbar).ravel()

## ------------------------------------
## Configure options
## ------------------------------------

# Change directory to gdata to prevent storage limits in $HOME
os.chdir(site.ROOT)
os.environ['ISSM_DIR'] = site.ISSM_DIR

# Should plots be generated?
plot = True
diagnostics = True
save = True
inversion_sensitivity = False

# Define execution directory
execution_dir = f'{site.ROOT}/execution'

# Define location to save final models
model_dir = f'{site.ROOT}/models'

# Define domain_file
domain_file = f'{site.ROOT}/assets/ais_domain.exp'

# Define param_file
param_file = f'{site.CONFIG}/ais_0.1_param.py'

# Define cluster requirements
cluster = pyissm.model.classes.cluster.gadi()
cluster.codepath = os.environ['ISSM_DIR']+'/bin'
cluster.executionpath = execution_dir
cluster.storage = site.STORAGE
cluster.moduleuse = ['/g/data/vk83/modules/']
cluster.moduleload = ['access-issm_ad/2026.05.0']  # was access-issm/2025.11.0: executing a
# 2026.05.18 binary under a 2025.11.0 module load -- a stale-module mismatch caught and fixed
# across every scratchpad script this session; production had not been updated to match.
# np/memory: 32 cores / 100GB is under-provisioned -- this mesh needs ~130GB minimum even at
# 32 ranks (see docs/inversion_worklog.md section 8), which is the likely real cause of the
# OOM history noted below on the maxsteps line, not maxsteps itself. 48 cores / 190GB is the
# configuration validated as SU-optimal this session (>96 cores was actively worse).
cluster.np = 48
cluster.memory = 190
cluster.time = 60*48
cluster.login = site.USER
cluster.project = site.PROJECT

# List all steps for clarity
all_steps = [
    'process_domain',
    'mesh',
    'param',
    'ssa_rheology_floating_inv_sensit',
    'ssa_rheology_floating_inv_lcurve',
    # 'ssa_rheology_floating_inv',
    'ssa_friction_forward_check',
    'ssa_friction_forward_check_budd',
    'ssa_friction_inv_sensit',
    'ssa_friction_inv_lcurve',
    'ssa_friction_inv_reg_lcurve',
    'ssa_friction_inv_schoof',
    'ssa_inverted_solve',
    'ssa_relaxation',
    'ho_thermal_steadystate',
    'ho_friction_inv',
    'melt_gamma_tuning',
    'ho_relaxation',
    'historical_dhdt_tuning',
    'projection_ssp',
]

# Define steps to run
# steps = ['process_domain', 'mesh', 'param']
# steps = ['mesh', 'param']
# steps = ['ssa_rheology_floating_inv_sensit']
# steps = ['ssa_rheology_floating_inv_lcurve']
# steps = ['ssa_friction_forward_check']
# steps = ['ssa_friction_forward_check_budd']
# steps = ['param']
# steps = ['ssa_friction_inv_lcurve']
# steps = ['ssa_inverted_solve']
# steps = ['ssa_relaxation']
# steps = ['param']
# steps = ['param']
# steps = ['ssa_inverted_solve']
# steps = ['ssa_relaxation']
steps = ['ho_friction_inv']
# Per-job override via `qsub -v AIS3_STEPS=a,b` -- lets a launcher pick its step without editing
# the shared `steps` above and holding that edit through a multi-day hugemem queue wait.
if os.environ.get('AIS3_STEPS'):
    steps = os.environ['AIS3_STEPS'].split(',')
# Suffix for historical_dhdt_tuning's checkpoint file and execution name, so a rerun
# (e.g. AIS3_HIST_TAG=_chunk1rerun) cannot overwrite the finished AIS3_historical_1995_2019.nc.
HIST_TAG = os.environ.get('AIS3_HIST_TAG', '')
# Friction for a FRESH historical start (ignored on resume: the checkpoint carries it).
#   ''            the HO Schoof field and its ~176k pinned columns, as in AIS3_ho_relaxed.nc
#   'budd_nopins' the SSA track's Budd p=q=1 field and no pins (use_ssa_budd_friction_no_pins;
#                 worklog 6.27). Needs its own AIS3_HIST_TAG.
HIST_FRICTION = os.environ.get('AIS3_HIST_FRICTION', '')
assert HIST_FRICTION in ('', 'budd_nopins'), HIST_FRICTION
assert not HIST_FRICTION or HIST_TAG not in ('', '_relaxfix', '_chunk1rerun'), \
    'AIS3_HIST_FRICTION needs a new AIS3_HIST_TAG'
# Optional refinements of a fresh budd_nopins start (worklog 6.42):
#   AIS3_HIST_FRICTION_C='<npz>:<key>'  base-layer friction coefficient replacing the SSA field, e.g.
#                                       models/ho_friction_fixedpoint_cont.npz:C7 (ho_friction_fixedpoint.py)
#   AIS3_HIST_MELT='hm<gamma_0>'        gamma_0 and per-basin deltaT from models/melt_calibration_hm_ho.json
#                                       (melt_calibration_hm_refit_ho.py), replacing the gamma_0=300 calibration
HIST_FRICTION_C = os.environ.get('AIS3_HIST_FRICTION_C', '')
HIST_MELT = os.environ.get('AIS3_HIST_MELT', '')
assert not (HIST_FRICTION_C or HIST_MELT) or HIST_FRICTION == 'budd_nopins', \
    'AIS3_HIST_FRICTION_C / AIS3_HIST_MELT need AIS3_HIST_FRICTION=budd_nopins'
assert HIST_MELT == '' or HIST_MELT.startswith('hm'), HIST_MELT
# steps = ['ssa_friction_inv_lcurve']
# steps = ['ssa_friction_inv_sensit']

## ------------------------------------
## Chosen inversion runs (update after inspecting sensit / lcurve diagnostics)
## ------------------------------------
# Floating-ice rheology B field taken from the rheology L-curve (cf502 regularisation).
rheology_lcurve_run = 'run_004_1_10_1e-17'

# Preferred 101/103 cost-function coefficients for the friction inversion.
# The cf101=1000/cf103=0.1 choice below (run_021, vel_rmse=960.5) came from a sensit sweep run
# against the C_init=10 dead-zone bug (see ais_0.1_param.py): with u ~ C^-6 and the model stuck
# at zero velocity everywhere, that sweep's vel_rmse was never measuring model skill (it was
# ~equal to RMS(v_obs) itself, i.e. the null model). Every cell in that grid is void.
# VALIDATED instead (grounded RMSE 98.9, `friconly_nfix`): cf101=10, cf103=100 -- log-weighted,
# so the slow interior (which absolute weighting like 1000/0.1 effectively ignores) contributes
# to the fit. 10/100 was carried through every successful run this pipeline is based on.
friction_cf101 = 10
friction_cf103 = 100

# Mirrors friction_law in ais_0.1_param.py -- that flag only lives inside ais_0.1_param.py's
# own exec-scope (set on md.friction when 'param' in steps calls parameterize(), see below),
# so it isn't otherwise visible here at module load time where friction_lcurve_run (needed by
# ssa_inverted_solve) is defined. Keep this in sync with ais_0.1_param.py by hand.
friction_law = 'schoof'  # 'schoof' or 'budd' -- must match ais_0.1_param.py

# Effective-pressure source for the friction law. coupling=2 (ISSM internal "uniform sheet"
# hydrology, clamped >= 0) matched or beat coupling=3 (Ehrenfeucht dataset + manual N floor) in
# the earlier *uniform-coefficient forward-check* sweep -- but the full floating/grounded-BC
# inversion sensit sweep told a different story: coupling=2 has a specific, severe pathology at
# certain coefficient cells (cf101=cf103=10 and cf101=cf103=1000 both spiked to vel_rmse~13,100,
# ~13x every other cell) that the simpler forward-check never happened to probe. coupling=3 was
# clean and outlier-free across the entire 25-cell grid (vel_rmse 962-1385, no spikes). Reverted
# to coupling=3 on the strength of that full-grid evidence. AIS3_param.nc itself is also built
# with friction_coupling=3 (see ais_0.1_param.py), so this now matches the param-file default.
friction_coupling = 3

# m1qn3's relative gradient-norm stopping tolerance (default 1e-4). ROOT CAUSE of every earlier
# p=q=1 "convergence" that silently never fit anything: under p=1's much gentler cost-function
# landscape than p=3's, ||g(X)||/||g(X0)|| falls below 1e-4 by iteration ~16, while the cost is
# still falling fast (not flattening) and the fit is nowhere near done -- a false stop, not a
# real one. Tightened well below anything that can trigger this early, so every successful run
# in this pipeline instead stops on dxmin (step-size), the genuine convergence criterion.
friction_inv_gttol = 1e-8

# Dirichlet-pin two known-unstable regions (Institute/Moller Ice Stream band + an isolated
# cluster near x~350km,y~-1933km) to observed velocity during the friction inversion, instead
# of leaving them free -- mirrors Felicity's own constrain_Budd.exp/constrain_Schoof.exp
# pattern (runme.m: Inversion_Friction_Budd/Schoof). Built from diag_schoof_blowup_v2.py's
# worst-25 grounded vertices (all sat at the 100m thickness floor with driving stress
# exceeding Cmax*N under Schoof -- see docs/inversion_worklog.md). Root cause of that specific
# blowup turned out to be the forced-Newton solver setting (isnewton=2), not geometry, so this
# flag is OFF by default until an actual A/B test shows it changes anything for Budd -- see
# ssa_friction_inv_reg_lcurve below.
use_constrain_regions = False
constrain_exp_file = f'{site.ROOT}/assets/constrain_Budd.exp'

# Grounded-ice friction C field, in two stages (see ssa_friction_inv_lcurve /
# ssa_friction_inv_reg_lcurve below):
#   1. `friction_baseline_run` -- the UNREGULARISED (cf501 effectively off) p=q=1 baseline,
#      grounded RMSE 61.4, used only as the warm-start for stage 2 below (its own C field is
#      usable but ~5x rougher, C-field roughness 0.82 vs the p=q=3 baseline's 0.17).
#   2. `friction_lcurve_run` -- warm-started from (1), light DragCoefficientAbsGradient
#      regularisation (cf501). cf501=0.0001 is the validated corner: it drops the C-field
#      roughness to 0.18 (matching p=q=3) while the RMSE *improves* further, to 60.4 -- not a
#      tradeoff, both axes move the same direction. This is the field `ssa_inverted_solve` uses.
#
# The Budd naming pattern above (run_001_{cf101}_{cf103}_{cf501}) is specific to the Budd
# L-curve sweep; it does not apply to the Schoof m1qn3 continuation run (different control
# parameter, different script, not a cf501 grid point), so this is branched on friction_law
# rather than reused. See friction_law in ais_0.1_param.py for the full rationale for the
# current Schoof choice; ssa_friction_inv_reg_lcurve has never actually been run for Schoof --
# this points at the scratchpad-run tight-restol result saved into this same directory
# structure by finalize_schoof_friction_result.py, not a production-pipeline output.
if friction_law == 'schoof':
    friction_baseline_run = 'schoof_m1qn3_tightrestol_cmax2.0'
    friction_lcurve_run = 'schoof_m1qn3_tightrestol_cmax2.0'
else:
    friction_baseline_run = f'run_001_{friction_cf101}_{friction_cf103}_1e-08'
    friction_lcurve_run = f'run_001_{friction_cf101}_{friction_cf103}_0.0001'

# Schoof friction field for the HO track, built from scratch by ssa_friction_inv_schoof (see the
# step for the method). schoof_budd_run is the Budd p=q=1 field it starts from: the
# ssa_friction_inv_reg_lcurve output, the same field the SSA track uses. schoof_run is the name
# the result is saved under in models/AIS3_ssa_friction_inv_reg_lcurve/; point
# friction_lcurve_run at it (above) to use it downstream.
schoof_budd_run = f'run_001_{friction_cf101}_{friction_cf103}_0.0001'
schoof_run = 'schoof_from_budd_cmax2.0'


## ------------------------------------
## Initialise Data Catalog
## ------------------------------------
catalog = ccdtools.catalog.DataCatalog()
bedmachine_data = catalog.load_dataset('measures_bedmachine_antarctica', version = 'v3')
velocity_data = catalog.load_dataset('measures_insar_based_antarctica_ice_velocity_map', version = 'v2')
measures_coastline = catalog.load_dataset('measures_antarctic_boundaries', subdataset = 'coastline')


## ------------------------------------
## Process domain file
## ------------------------------------
if 'process_domain' in steps:

    print("-------------------------------------------------------------")
    print(f" PROCESSING DOMAIN FILE"                                     )
    print("-------------------------------------------------------------")

    # Buffer coastline polygon by 100 km
    print(f" - Buffering coastline...")
    coastline_100km_buffer = measures_coastline.buffer(100000)

    # Write buffered extent to file for use as model domain
    print(f" - Saving to file...")
    pyissm.tools.exp.gdf_to_exp(coastline_100km_buffer, domain_file)


## ------------------------------------
## Create mesh
## ------------------------------------
if 'mesh' in steps:

    print("-------------------------------------------------------------")
    print(f" GENERATING MESH"                                            )
    print("-------------------------------------------------------------")

    # Create empty model with initial 10e3 resolution mesh
    md = pyissm.model.mesh.triangle(pyissm.model.Model(), domain_file, 10e3)

    # Remesh the model twice to refine based on velocity and bedmachine mask
    for i in range(2):

        print(f"REFINEMENT ITERATION: {i+1}")

        # Interpolate velocities onto mesh
        print(f"\n-- Interpolating MEaSURES v2 Velocities...")
        vx = pyissm.data.interp.xr_to_mesh(velocity_data, 'VX', md.mesh.x, md.mesh.y)
        vy = pyissm.data.interp.xr_to_mesh(velocity_data, 'VY', md.mesh.x, md.mesh.y)
        vel = np.sqrt(vx**2 + vy**2)

        # Interpolate ice mask onto mesh
        print(f"\n-- Interpolating Bedmachine v3 Ice Mask...")
        mask = pyissm.data.interp.xr_to_mesh(bedmachine_data, 'mask', md.mesh.x, md.mesh.y, interpolation_type = 'nearest')

        # Fill NaN values and set to 0 ice-free areas (and ocean, but over-ridden below)
        print(f"\n-- Set Velocity to 0 where NaNs exist or mask < 2...")
        vel[np.isnan(vel) | (mask < 2)] = 0.0

        print(f"\n-- Set Velocity to NaN in ocean areas...")
        vel[(mask < 2)] = np.nan

        if diagnostics:
            print(f"\nVELOCITY DIAGNOSTICS:")
            print(f"    Max velocity: {np.nanmax(vel):.2f} m/yr")
            print(f"    Min velocity: {np.nanmin(vel):.2f} m/yr")

        if plot:
            pyissm.plot.plot_model_field(md, vel, cmap = 'PuOr',show_cbar = True, cbar_kwargs = {'label': 'Velocity (m/a)'}); plt.show(block = False)

        if diagnostics:
            unique_vals, counts = np.unique(mask, return_counts=True)
            print(f"\nMASK DIAGNOSTICS:")
            for val, count in zip(unique_vals, counts):
                print(f"    Value {val}: {count} occurrences")

        if plot:
            pyissm.plot.plot_model_field(md, mask, show_cbar = True, cbar_kwargs = {'label': 'Ice Mask'}); plt.show(block = False)

        # Define min/max vertex lengths in specific regions
        print(f"\n-- Setting min/max vertex dimensions...")
        hmax_v = np.full(md.mesh.numberofvertices, np.nan)
        hmin_v = np.full(md.mesh.numberofvertices, np.nan)

        hmax_v[(vel > 50) & (mask == 2)] = 1500 # Max length on fast-flowing grounded ice
        hmin_v[(mask == 3)] = 500 # Min length on ice shelves
        hmax_v[(mask == 3)] = 5000 # Max length on ice shelves
        hmax_v[(mask == 0)] = 5000 # Max length in ocean

        # Adjust mesh with specified metrics
        print(f"\n-- Remeshing with specified metrics...")
        md = pyissm.model.mesh.bamg(md,
                                    hmin = 50,
                                    hmax = 50e3,
                                    hmaxVertices = hmax_v,
                                    hminVertices = hmin_v,
                                    maxnbv = 2e6,
                                    field = vel,
                                    err = 1,
                                    gradation = 1.2)

        # Remove bamg private data to allow additional remeshes
        md.private.bamg = {}

        if diagnostics:
            print(f"\nMESH DIAGNOSTICS:")
            print(f"   Number of elements: {md.mesh.numberofelements}")
            print(f"   Number of vertices: {md.mesh.numberofvertices}")

    # Set georefernce information
    [md.mesh.lat, md.mesh.long] = pyissm.tools.general.xy_to_ll(md.mesh.x, md.mesh.y, -1)
    md.mesh.epsg = 3031

    print(f"\nFinal mesh: {md.mesh.numberofvertices} nodes; {md.mesh.numberofelements} elements")

    if plot:
        areas = pyissm.model.mesh.get_element_areas_volumes(md.mesh.elements, md.mesh.x, md.mesh.y)
        fig, ax, _trip = pyissm.plot.plot_model_field(md,
                                               np.sqrt(areas*2)/1e3,
                                               show_cbar = True,
                                               vmin = 0.25,
                                               vmax = 10,
                                               plot_data_on='elements',
                                               cmap = 'plasma_r',
                                               cbar_kwargs = {'label': 'Approx. element edge length (km)'})
        ax.set_title('Final Mesh: Velocity-adapted w/ 2 refinement passes')
        plt.show(block = False)

    if save:
        print(f"\nSaving model to {model_dir}/AIS3_mesh.nc")
        pyissm.model.io.save_model(md, f'{model_dir}/AIS3_mesh.nc')


## ------------------------------------
## Parameterise model
## ------------------------------------
if 'param' in steps:

    print("-------------------------------------------------------------")
    print(f" PARAMETERIZING MODEL"                                       )
    print("-------------------------------------------------------------")

    print(f"-- Loading model mesh...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_mesh.nc')

    print(f"-- Parameterising model using {param_file}...")
    md = pyissm.model.param.parameterize(md, param_file)

    print(f"-- Set flow equation to SSA...")
    md = pyissm.model.param.set_flow_equation(md, SSA = 'all')

    print(f"-- Setting Boundary Conditions...")
    # -------- Set Stress Balance BCs --------
    ## Initialize empty fields
    md.stressbalance.spcvx = np.full(md.mesh.numberofvertices, np.nan)
    md.stressbalance.spcvy = np.full(md.mesh.numberofvertices, np.nan)
    md.stressbalance.spcvz = np.full(md.mesh.numberofvertices, np.nan)

    ## Find ice nodes on the edge of the domain  (NOTE: There are none when an ocean buffer is included)
    pos = (md.mask.ice_levelset < 0) & (md.mesh.vertexonboundary.astype(bool))

    ## Set Dirichlet BCs on VX and VY fields based on initial velocities; Set VZ as 0
    md.stressbalance.spcvx[pos] = md.initialization.vx[pos]
    md.stressbalance.spcvy[pos] = md.initialization.vy[pos]
    md.stressbalance.spcvz[pos] = 0 #TODO: Specify this here?

    md.stressbalance.referential = np.nan * np.ones((md.mesh.numberofvertices, 6))
    md.stressbalance.loadingforce = np.zeros((md.mesh.numberofvertices, 3))

    # -------- Set thermal Balance BCs --------
    md.thermal.spctemperature = md.initialization.temperature.copy()

    if diagnostics:
        print(f"\nMASK DIAGNOSTICS:")
        print(f" - Ice Levelset:")
        unique_vals, counts = np.unique(md.mask.ice_levelset, return_counts=True)
        for val, count in zip(unique_vals, counts):
            print(f"    Value {val}: {count} occurrences")

        print(f" Ocean Levelset (Binary):")
        ocean_binary = md.mask.ocean_levelset <= 0
        unique_vals, counts = np.unique(ocean_binary, return_counts=True)
        for val, count in zip(unique_vals, counts):
            print(f"    Value {val}: {count} occurrences")

        print(f"\nGEOMETRY DIAGNOSTICS:")
        print(f" - Surface elevation:")
        print(f"   min = {np.min(md.geometry.surface):.2f} m")
        print(f"   max = {np.max(md.geometry.surface):.2f} m")
        print(f" - Bed elevation:")
        print(f"   min = {np.min(md.geometry.bed):.2f} m")
        print(f"   max = {np.max(md.geometry.bed):.2f} m")
        print(f" - Thickness:")
        print(f"   min = {np.min(md.geometry.thickness):.2f} m")
        print(f"   max = {np.max(md.geometry.thickness):.2f} m")

        print(f"VELOCITY DIAGNOSTICS:")
        print(f"   Min observed vx: {np.min(md.inversion.vx_obs):.2f} m/yr")
        print(f"   Max observed vx: {np.max(md.inversion.vx_obs):.2f} m/yr")
        print(f"   Min observed vy: {np.min(md.inversion.vy_obs):.2f} m/yr")
        print(f"   Max observed vy: {np.max(md.inversion.vy_obs):.2f} m/yr")
        print(f"   Min observed vel: {np.min(md.inversion.vel_obs):.2f} m/yr")
        print(f"   Max observed vel: {np.max(md.inversion.vel_obs):.2f} m/yr")

        print(f"INITIAL PRESSURE DIAGNOSTICS:")
        print(f"   Min initial pressure: {np.min(md.initialization.pressure):.2f} Pa")
        print(f"   Max initial pressure: {np.max(md.initialization.pressure):.2f} Pa")

        print(f"GEOTHERMAL HEAT FLOW DIAGNOSTICS:")
        print(f"   Min geothermal heat flux: {np.min(md.basalforcings.geothermalflux):.7f} mW/m2")
        print(f"   Max geothermal heat flux: {np.max(md.basalforcings.geothermalflux):.7f} mW/m2")

        print(f"INITIAL TEMPERATURE DIAGNOSTICS:")
        print(f"   Min initial temp: {np.min(md.initialization.temperature):.2f} K")
        print(f"   Max initial temp: {np.max(md.initialization.temperature):.2f} K")

    if save:
        print(f"\nSaving model to {model_dir}/AIS3_param.nc")
        pyissm.model.io.save_model(md, f'{model_dir}/AIS3_param.nc')


## ------------------------------------
## SSA Rheology Inversion Sensitivity - Floating Ice
## ------------------------------------
if 'ssa_rheology_floating_inv_sensit' in steps:

    print("-------------------------------------------------------------")
    print(f" SSA RHEOLOGY INVERSION SENSITIVITY - FLOATING ICE"          )
    print("-------------------------------------------------------------")

    print(f"-- Loading parameterized model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_param.nc')

    print(f"-- Define general control parameters...")
    md.inversion.iscontrol = 1
    md.verbose.solution = 0
    md.verbose.qmu = 0
    md.verbose.control = 1

    print(f"-- Defining inversion parameters...")
    md.inversion = pyissm.model.classes.inversion.m1qn3(md.inversion)
    md.inversion.iscontrol = 1
    md.inversion.control_parameters = ['MaterialsRheologyBbar']
    md.inversion.min_parameters = pyissm.tools.materials.cuffey(273.15 - 0) * np.ones((md.mesh.numberofvertices, ))
    md.inversion.max_parameters = pyissm.tools.materials.cuffey(273.15 - 70) * np.ones((md.mesh.numberofvertices, ))
    md.inversion.maxsteps = 500
    md.inversion.maxiter = 200

    # Remove icebergs
    print('-- Removing icebergs from ice levelset...')
    md.mask.ice_levelset = pyissm.model.param.kill_icebergs(md)

    print('-- Extracting floating ice only...')
    mask = (md.mask.ocean_levelset < 0) & (md.mask.ice_levelset < 0) # Floating ice
    mds = md.extract(mask)

    print(f"-- Assigning cluster and updating settings...")
    mds.cluster = cluster
    mds.settings.waitonlock = 0

    print(f"-- Setting-up coefficient grid...")
    param_grid = pyissm.inversion.sensitivity.build_parameter_grid(
        {101: [1, 10, 100, 1000],
         103: [1, 10, 100, 1000]})

    print(f"-- Defining mask to exclude 0 velocity...")
    mask = (mds.inversion.vel_obs > 0)

    if save:
        print(f"-- Loading inversion parameter sensitivity...")
        manifest = pyissm.inversion.sensitivity.parameter_sensitivity(
            mds,
            param_grid,
            output_dir = f'{model_dir}/AIS3_ssa_rheology_floating_inv_sensit',
            run = False,
            load_only = True,
            global_mask = mask)

        print(f"-- Processing inversion parameter sensitivity...")
        diagnostics = pyissm.inversion.sensitivity.compute_sensitivity_diagnostics(manifest, output_dir=f'{model_dir}/AIS3_ssa_rheology_floating_inv_sensit/')

        diagnostics_norm = pyissm.inversion.sensitivity.normalize_diagnostics(diagnostics,
                                                                             columns = ['vel_rmse', 'mean_gradient_magnitude'])
        diagnostics_norm['overall'] = diagnostics_norm['vel_rmse_norm'] + diagnostics_norm['mean_gradient_magnitude_norm']

        fig, ((ax1, ax2, ax3), (ax4, ax5, ax6)) = plt.subplots(2, 3, figsize = (15, 8), constrained_layout = True)
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics, x = 'cf101', y = 'cf103', ax = ax1, value = 'vel_rmse')
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics, x = 'cf101', y = 'cf103', ax = ax2, value = 'ratio_101_103')
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics, x = 'cf101', y = 'cf103', ax = ax3, value = 'mean_gradient_magnitude')
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics, x = 'cf101', y = 'cf103', ax = ax4, value = 'cost_total')
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics, x = 'cf101', y = 'cf103', ax = ax5, value = 'positive_residual_fraction')
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics_norm, x = 'cf101', y = 'cf103', ax = ax6, value = 'overall')
        plt.savefig(f'{model_dir}/AIS3_ssa_rheology_floating_inv_sensit/diagnostic_heatmaps.png')

        best_row = diagnostics_norm.loc[diagnostics_norm['overall'].idxmax()]
        print(f"The best run_id is: {best_row['run_id']}. This uses the following coefficient values:")
        print(best_row.filter(regex=r'^cf'))

    else:
        print(f"-- Running inversion parameter sensitivity...")
        manifest = pyissm.inversion.sensitivity.parameter_sensitivity(
            mds,
            param_grid,
            output_dir = f'{model_dir}/AIS3_ssa_rheology_floating_inv_sensit',
            run = True,
            load_only = False,
            global_mask = mask)


## ------------------------------------
## SSA Rheology Inversion L-Curve - Floating Ice
## ------------------------------------
if 'ssa_rheology_floating_inv_lcurve' in steps:

    print("-------------------------------------------------------------")
    print(f" SSA RHEOLOGY INVERSION L-CURVE - FLOATING ICE"              )
    print("-------------------------------------------------------------")

    print(f"-- Loading parameterized model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_param.nc')

    print(f"-- Define general control parameters...")
    md.inversion.iscontrol = 1
    md.verbose.solution = 0
    md.verbose.qmu = 0
    md.verbose.control = 1

    print(f"-- Defining inversion parameters...")
    md.inversion = pyissm.model.classes.inversion.m1qn3(md.inversion)
    md.inversion.iscontrol = 1
    md.inversion.control_parameters = ['MaterialsRheologyBbar']
    md.inversion.min_parameters = pyissm.tools.materials.cuffey(273.15 - 0) * np.ones((md.mesh.numberofvertices, ))
    md.inversion.max_parameters = pyissm.tools.materials.cuffey(273.15 - 70) * np.ones((md.mesh.numberofvertices, ))
    md.inversion.maxsteps = 500
    md.inversion.maxiter = 200

    # Remove icebergs
    print('-- Removing icebergs from ice levelset...')
    md.mask.ice_levelset = pyissm.model.param.kill_icebergs(md)

    print('-- Extracting floating ice only...')
    mask = (md.mask.ocean_levelset < 0) & (md.mask.ice_levelset < 0) # Floating ice
    mds = md.extract(mask)

    print(f"-- Assigning cluster and updating settings...")
    mds.cluster = cluster
    mds.settings.waitonlock = 0

    print(f"-- Setting-up coefficient grid...")
    # Use preferred 101/103 coefficients from sensitivity step
    param_grid = pyissm.inversion.sensitivity.build_parameter_grid(
        {101: [1],
         103: [10],
         502: [1e-20, 1e-19, 1e-18, 1e-17, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12]})

    print(f"-- Defining mask to exclude 0 velocity...")
    mask = (mds.inversion.vel_obs > 0)

    if save:
        print(f"-- Loading inversion parameter sensitivity...")
        # Only mask 101 and 103 -- no mask on regularisation.
        manifest = pyissm.inversion.sensitivity.parameter_sensitivity(
            mds,
            param_grid,
            output_dir = f'{model_dir}/AIS3_ssa_rheology_floating_inv_lcurve',
            run = False,
            load_only = True,
            coeff_masks = {101: mask,
                           103: mask})

        print(f"-- Processing inversion parameter sensitivity...")
        diagnostics = pyissm.inversion.sensitivity.compute_sensitivity_diagnostics(manifest, output_dir=f'{model_dir}/AIS3_ssa_rheology_floating_inv_lcurve/')

        fig, ax = pyissm.inversion.plot.plot_lcurve(diagnostics)
        ax.set_title('Floating ice rheology inversion - L-curve analysis')
        plt.savefig(f'{model_dir}/AIS3_ssa_rheology_floating_inv_lcurve/lcurve.png')

    else:
        print(f"-- Running inversion parameter sensitivity...")
        # Only mask 101 and 103 -- no mask on regularisation.
        manifest = pyissm.inversion.sensitivity.parameter_sensitivity(
            mds,
            param_grid,
            output_dir = f'{model_dir}/AIS3_ssa_rheology_floating_inv_lcurve',
            run = True,
            load_only = False,
            coeff_masks = {101: mask,
                           103: mask})


## ------------------------------------
## SSA Friction Inversion Sensitivity - Grounded Ice
## ------------------------------------
## ------------------------------------
## SSA Forward Convergence Check - Friction Domain (no inversion)
## ------------------------------------
# Diagnostic: reproduce the friction inversion domain/BCs exactly, but disable the
# inversion and impose a uniform, physically-reasonable friction C. Solve a SINGLE
# forward stress balance and inspect whether the non-linear (viscosity) iteration
# converges. If the forward solve diverges here, the friction inversion cannot work
# regardless of the cost coefficients -- fix the forward model (BCs) first.
if 'ssa_friction_forward_check' in steps:

    print("-------------------------------------------------------------")
    print(f" SSA FORWARD CONVERGENCE CHECK - FRICTION DOMAIN"            )
    print("-------------------------------------------------------------")

    print(f"-- Loading parameterized model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_param.nc')

    print(f"-- Loading SSA floating rheology inversion results ({rheology_lcurve_run})...")
    mds = pyissm.model.io.load_model(f'{model_dir}/AIS3_ssa_rheology_floating_inv_lcurve/{rheology_lcurve_run}/{rheology_lcurve_run}.nc')

    print(f"-- Updating rheology field from inversion results...")
    md.materials.rheology_B[mds.mesh.extractedvertices - 1] = mds.results.StressbalanceSolution.MaterialsRheologyBbar # Note: -1 for zero-based indexing

    print('-- Removing icebergs from ice levelset...')
    md.mask.ice_levelset = pyissm.model.param.kill_icebergs(md)

    # Fix negative effective pressure (identical to the inversion setup)
    N = md.friction.effective_pressure.copy()
    N[N < 0] = 0
    md.friction.effective_pressure = N
    md.friction.effective_pressure_limit = 0.07  # match the N floor set in param

    print(f"-- Extracting friction-inversion domain (floating/grounded ice-front BC)...")
    mds = extract_friction_inversion_domain(md)

    print(f"-- Disabling inversion (forward solve only)...")
    mds.inversion.iscontrol = 0
    mds.verbose.solution = 1  # print non-linear convergence to the log

    # Identify purely-floating elements once (these get ~0 friction regardless of the sweep value)
    ocean_elements = mds.mask.ocean_levelset[mds.mesh.elements - 1] # -1 for zero-based indexing
    pos_e = np.where(np.min(ocean_elements, axis=1) < 0)[0]
    flags = np.zeros(mds.mesh.numberofvertices, dtype=bool)
    flags[mds.mesh.elements[pos_e, :] - 1] = True # -1 for zero-based indexing

    mds.transient = pyissm.model.classes.transient.deactivate_all(mds.transient)

    # Same non-linear solver tolerances as the inversion forward solves
    mds.stressbalance.restol = 0.01
    mds.stressbalance.reltol = 0.1
    mds.stressbalance.abstol = np.nan
    mds.settings.solver_residue_threshold = 1e-3

    print(f"-- Assigning cluster and updating settings...")
    mds.cluster = cluster
    mds.settings.waitonlock = 0

    # Sweep a few uniform grounded-ice C values. Basal drag scales like C^2, so this brackets
    # the coefficient magnitude needed to tame the ice by orders of magnitude. If a large enough
    # C brings velocities into the physical range, the fix is to raise the inversion bounds /
    # rescale C; if even the largest value blows up, the friction is not coupling (a real bug).
    forward_check_C_values = [5000]

    for Cval in forward_check_C_values:
        run_name = f'AIS3_friction_forward_check_C{Cval}'
        print(f"\n-- Uniform grounded C = {Cval}  ({run_name}) --")

        mds.friction.C = np.full(mds.mesh.numberofvertices, float(Cval))
        mds.friction.C[flags] = 0.05
        mds.miscellaneous.name = run_name

        if save:
            mdi = pyissm.model.execute.solve(mds, 'Stressbalance', load_only = True, runtime_name = False)
            vel = np.asarray(mdi.results.StressbalanceSolution.Vel).ravel()
            vel_obs = np.asarray(mdi.inversion.vel_obs).ravel()
            grounded = (mdi.mask.ice_levelset < 0) & (mdi.mask.ocean_levelset > 0)
            print(f"   obs max={np.nanmax(vel_obs):.0f} | mod max={np.nanmax(vel):.0f} "
                  f"med={np.nanmedian(vel):.0f} | grounded med={np.nanmedian(vel[grounded]):.0f} "
                  f"| nodes>1e4: {(vel > 1e4).sum()}/{vel.size} ({100*(vel > 1e4).mean():.1f}%)")
        else:
            pyissm.model.execute.solve(mds, 'Stressbalance', load_only = False, runtime_name = False)


## ------------------------------------
## SSA Forward Convergence Check - Friction Domain (BUDD law experiment)
## ------------------------------------
# Same friction domain and BCs as ssa_friction_forward_check, but replaces the Schoof
# (regularized-Coulomb) law with the Budd/Weertman power law, which has NO Coulomb ceiling
# (tau_b = coefficient^2 * Neff^r * |u|^(s-1) * u, r=q/p, s=1/p). Removing the Cmax*N cap
# should eliminate the unfittable Coulomb-failure nodes and the inversion overshoot. Sweeps a
# uniform coefficient to find the magnitude that gives physical velocities; if it does, Budd
# is worth adopting for the friction inversion. Self-contained -- does not touch param or the
# Schoof blocks, so both laws remain available for comparison.
if 'ssa_friction_forward_check_budd' in steps:

    print("-------------------------------------------------------------")
    print(f" SSA FORWARD CHECK (BUDD LAW) - FRICTION DOMAIN"             )
    print("-------------------------------------------------------------")

    print(f"-- Loading parameterized model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_param.nc')

    print(f"-- Loading SSA floating rheology inversion results ({rheology_lcurve_run})...")
    mdr = pyissm.model.io.load_model(f'{model_dir}/AIS3_ssa_rheology_floating_inv_lcurve/{rheology_lcurve_run}/{rheology_lcurve_run}.nc')
    md.materials.rheology_B[mdr.mesh.extractedvertices - 1] = mdr.results.StressbalanceSolution.MaterialsRheologyBbar

    print('-- Removing icebergs from ice levelset...')
    md.mask.ice_levelset = pyissm.model.param.kill_icebergs(md)

    # Fix negative effective pressure (same floored N as the Schoof setup)
    N = md.friction.effective_pressure.copy()
    N[N < 0] = 0
    md.friction.effective_pressure = N
    md.friction.effective_pressure_limit = 0.07

    print(f"-- Extracting friction-inversion domain (floating/grounded ice-front BC)...")
    mds = extract_friction_inversion_domain(md)

    print(f"-- Switching friction law to Budd (default class, no Coulomb ceiling)...")
    # default(other) inherits effective_pressure / limit / coupling from the Schoof friction.
    # p, q are per-element: s = 1/p, r = q/p. p=3, q=3 -> tau_b ~ N*|u|^(1/3) (Budd, linear
    # N-dependence, m=3 sliding). Tune p/q as needed (q=0 -> Weertman, no N-dependence).
    mds.friction = pyissm.model.classes.friction.default(mds.friction)
    mds.friction.p = np.full(mds.mesh.numberofelements, 3.0)
    mds.friction.q = np.full(mds.mesh.numberofelements, 3.0)
    mds.friction.coupling = 3  # use the provided (floored) effective_pressure

    print(f"-- Disabling inversion (forward solve only)...")
    mds.inversion.iscontrol = 0
    mds.verbose.solution = 1

    # Purely-floating elements -> ~0 friction
    ocean_elements = mds.mask.ocean_levelset[mds.mesh.elements - 1]
    pos_e = np.where(np.min(ocean_elements, axis=1) < 0)[0]
    flags = np.zeros(mds.mesh.numberofvertices, dtype=bool)
    flags[mds.mesh.elements[pos_e, :] - 1] = True

    mds.transient = pyissm.model.classes.transient.deactivate_all(mds.transient)
    mds.stressbalance.restol = 0.01
    mds.stressbalance.reltol = 0.1
    mds.stressbalance.abstol = np.nan
    mds.settings.solver_residue_threshold = 1e-3

    print(f"-- Assigning cluster and updating settings...")
    mds.cluster = cluster
    mds.settings.waitonlock = 0

    # Sweep uniform Budd coefficient (magnitude unknown a priori; brackets a few decades).
    budd_coeff_values = [1, 10, 100, 1000]

    for cval in budd_coeff_values:
        run_name = f'AIS3_friction_forward_check_budd_{cval}'
        print(f"\n-- Uniform Budd coefficient = {cval}  ({run_name}) --")
        mds.friction.coefficient = np.full(mds.mesh.numberofvertices, float(cval))
        mds.friction.coefficient[flags] = 0.05
        mds.miscellaneous.name = run_name

        if save:
            mdi = pyissm.model.execute.solve(mds, 'Stressbalance', load_only = True, runtime_name = False)
            vel = np.asarray(mdi.results.StressbalanceSolution.Vel).ravel()
            vel_obs = np.asarray(mdi.inversion.vel_obs).ravel()
            grounded = (mdi.mask.ice_levelset < 0) & (mdi.mask.ocean_levelset > 0)
            print(f"   obs max={np.nanmax(vel_obs):.0f} | mod max={np.nanmax(vel):.0f} "
                  f"med={np.nanmedian(vel):.0f} | grounded med={np.nanmedian(vel[grounded]):.0f} "
                  f"| nodes>1e4: {(vel > 1e4).sum()}/{vel.size} ({100*(vel > 1e4).mean():.1f}%)")
        else:
            pyissm.model.execute.solve(mds, 'Stressbalance', load_only = False, runtime_name = False)


## ------------------------------------
## SSA Friction Inversion Sensitivity - Grounded Ice
## ------------------------------------
if 'ssa_friction_inv_sensit' in steps:

    print("-------------------------------------------------------------")
    print(f" SSA FRICTION INVERSION SENSITIVITY - GROUNDED ICE"          )
    print("-------------------------------------------------------------")

    print(f"-- Loading parameterized model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_param.nc')

    print(f"-- Loading SSA floating rheology inversion results...")
    mds = pyissm.model.io.load_model(f'{model_dir}/AIS3_ssa_rheology_floating_inv_lcurve/run_004_1_10_1e-17/run_004_1_10_1e-17.nc')

    print(f"-- Updating rheology field from inversion results...")
    md.materials.rheology_B[mds.mesh.extractedvertices - 1] = mds.results.StressbalanceSolution.MaterialsRheologyBbar # Note: -1 for zero-based indexing

    print('-- Removing icebergs from ice levelset...')
    md.mask.ice_levelset = pyissm.model.param.kill_icebergs(md)

    print(f"-- Define general control parameters...")
    md.inversion.iscontrol = 1
    md.verbose.solution = 0
    md.verbose.qmu = 0
    md.verbose.control = 1

    # Fix negative effective pressure
    # TODO: Update this in param
    N = md.friction.effective_pressure.copy()
    N[N < 0] = 0
    md.friction.effective_pressure = N
    md.friction.effective_pressure_limit = 0.07  # match the N floor set in param

    print(f"-- Extracting friction-inversion domain (floating/grounded ice-front BC)...")
    mds = extract_friction_inversion_domain(md)

    print(f"-- Overriding friction.coupling = {friction_coupling}...")
    mds.friction.coupling = friction_coupling

    print(f"-- Defining inversion parameters...")
    mds.inversion = pyissm.model.classes.inversion.m1qn3(mds.inversion)
    fric_control, fric_field, fric_min, fric_max = friction_law_info(mds)  # Schoof or Budd
    mds.inversion.control_parameters = [fric_control]
    mds.inversion.min_parameters = np.full(mds.mesh.numberofvertices, fric_min)
    mds.inversion.max_parameters = np.full(mds.mesh.numberofvertices, fric_max)  # bounds fixed above (friction_law_info)
    # The "converges in ~15 steps" premise here was measured against the C_init=10 dead-zone bug
    # (see ais_0.1_param.py): with the model stuck at zero velocity, m1qn3 had nothing to do and
    # "converged" immediately by never moving. VALIDATED (grounded RMSE 98.9, `friconly_nfix`):
    # the real fit needs 192 m1qn3 iterations to reach dxmin, with the cost still improving as
    # late as iteration ~150. 30/50 would cut this run off before the fit has developed at all.
    # The OOM history this comment used to cite is addressed above (cluster.np/memory) -- 100GB
    # was under the ~130GB this mesh needs even at 32 ranks, not a consequence of maxsteps itself.
    mds.inversion.maxsteps = 500
    mds.inversion.maxiter = 500

    print(f"-- Assigning cluster and updating settings...")
    mds.cluster = cluster
    mds.settings.waitonlock = 0

    # No friction on PURELY floating ice elements
    # TODO: Initialise the friction field as a float in param to prevent the need to convert it here to avoid >0 consistency issue
    ocean_elements = mds.mask.ocean_levelset[mds.mesh.elements - 1] # -1 for zero-based indexing
    pos_e = np.where(np.min(ocean_elements, axis=1) < 0)[0]
    flags = np.zeros(mds.mesh.numberofvertices, dtype=bool)
    flags[mds.mesh.elements[pos_e, :] - 1] = True # -1 for zero-based indexing
    _fld = getattr(mds.friction, fric_field).astype(float)
    _fld[flags] = 0.05
    setattr(mds.friction, fric_field, _fld)
    mds.inversion.min_parameters[flags] = 0.0
    mds.inversion.max_parameters[flags] = 0.0

    mds.transient = pyissm.model.classes.transient.deactivate_all(mds.transient)

    mds.stressbalance.restol = 0.01
    mds.stressbalance.reltol = 0.1
    mds.stressbalance.abstol = np.nan
    mds.settings.solver_residue_threshold = 1e-3

    print(f"-- Setting-up coefficient grid...")
    param_grid = pyissm.inversion.sensitivity.build_parameter_grid(
        {101: [0.1, 1, 10, 100, 1000],
         103: [0.1, 1, 10, 100, 1000]})

    # TODO: Fill NaN obs vel with 0, not NN so that these regions can be excluded. Update in Param
    # TODO: Exclude ice-front from inversion as well -- mds.inversion.cost_functions_coefficients(iceFront, 1:2) = 0
    # NOTE: An a-priori Coulomb-failure cost mask (tau_d = rho*g*H*|grad(s)| > Cmax*N) was tried
    # here to drop unfittable nodes, but the static driving-stress proxy did not match the actual
    # dynamic blowup cells (bulk fit unchanged, and it pushed some runs into overshoot). Reverted.
    # VALIDATED FIX: restrict the 101/103 velocity misfit to GROUNDED observed ice. This control
    # (FrictionCoefficient) is frozen at ~0 on floating ice, so shelf model-obs mismatch could
    # never be corrected where it arises -- it pushed through the grounding line and was absorbed
    # by grounded friction instead (in `friconly_nfix`, floating vertices were 16% of the observed
    # misfit before this fix). Shelves stay in the domain and still buttress; they just stop
    # driving the grounded control.
    print(f"-- Defining mask to exclude 0 velocity and restrict to grounded ice...")
    mask = (mds.inversion.vel_obs > 0) & (mds.mask.ocean_levelset >= 0)

    if save:
        print(f"-- Loading inversion parameter sensitivity...")
        manifest = pyissm.inversion.sensitivity.parameter_sensitivity(
            mds,
            param_grid,
            output_dir = f'{model_dir}/AIS3_ssa_friction_inv_sensit',
            run = False,
            load_only = True,
            global_mask = mask)

        print(f"-- Processing inversion parameter sensitivity...")
        diagnostics = pyissm.inversion.sensitivity.compute_sensitivity_diagnostics(manifest, output_dir=f'{model_dir}/AIS3_ssa_friction_inv_sensit/')

        diagnostics_norm = pyissm.inversion.sensitivity.normalize_diagnostics(diagnostics,
                                                                             columns = ['vel_rmse', 'mean_gradient_magnitude'])
        diagnostics_norm['overall'] = diagnostics_norm['vel_rmse_norm'] + diagnostics_norm['mean_gradient_magnitude_norm']

        fig, ((ax1, ax2, ax3), (ax4, ax5, ax6)) = plt.subplots(2, 3, figsize = (15, 8), constrained_layout = True)
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics, x = 'cf101', y = 'cf103', ax = ax1, value = 'vel_rmse')
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics, x = 'cf101', y = 'cf103', ax = ax2, value = 'ratio_101_103')
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics, x = 'cf101', y = 'cf103', ax = ax3, value = 'mean_gradient_magnitude')
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics, x = 'cf101', y = 'cf103', ax = ax4, value = 'cost_total')
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics, x = 'cf101', y = 'cf103', ax = ax5, value = 'positive_residual_fraction')
        pyissm.inversion.plot.plot_sensitivity_heatmap(diagnostics_norm, x = 'cf101', y = 'cf103', ax = ax6, value = 'overall')
        plt.savefig(f'{model_dir}/AIS3_ssa_friction_inv_sensit/diagnostic_heatmaps.png')

        best_row = diagnostics_norm.loc[diagnostics_norm['overall'].idxmax()]
        print(f"The best run_id is: {best_row['run_id']}. This uses the following coefficient values:")
        print(best_row.filter(regex=r'^cf'))

    else:
        print(f"-- Running inversion parameter sensitivity...")
        manifest = pyissm.inversion.sensitivity.parameter_sensitivity(
            mds,
            param_grid,
            output_dir = f'{model_dir}/AIS3_ssa_friction_inv_sensit',
            run = True,
            load_only = False,
            global_mask = mask)


## ------------------------------------
## SSA Friction Inversion L-Curve - Grounded Ice
## ------------------------------------
if 'ssa_friction_inv_lcurve' in steps:

    print("-------------------------------------------------------------")
    print(f" SSA FRICTION INVERSION - UNREGULARISED BASELINE (p=q=1)"    )
    print("-------------------------------------------------------------")

    print(f"-- Loading parameterized model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_param.nc')

    print(f"-- Loading SSA floating rheology inversion results ({rheology_lcurve_run}, see load_shelf_rheology_B)...")
    _ev, _Bshelf = load_shelf_rheology_B()

    print(f"-- Updating rheology field from inversion results...")
    md.materials.rheology_B[_ev - 1] = _Bshelf # Note: -1 for zero-based indexing

    print('-- Removing icebergs from ice levelset...')
    md.mask.ice_levelset = pyissm.model.param.kill_icebergs(md)

    print(f"-- Flooring thin ice at 100m (numerical stability), preserving observed surface...")
    # Production param.py already floors thickness at 10m (ais_0.1_param.py:62), with N
    # consistently floored against that same 10m value at param time -- internally
    # consistent, but 10m proved numerically fragile during this project's own testing (thin,
    # steep-terrain vertices at that thickness were the source of repeated velocity
    # runaways). VALIDATED fix: raise the floor to 100m, but absorb the extra thickness into
    # the BASE only, leaving the OBSERVED surface (hence grad(surface), hence driving
    # stress) untouched. An earlier attempt that instead rebuilt surface as bed+H moved the
    # surface by up to +90m and fabricated driving stress (worst case RMSE 269.6, Transantarctic
    # Mountains). Also re-floor N against the NEW 100m thickness: N was already floored once in
    # param.py, but against the stale 10m value -- left unrefloored, thin-ice vertices carry
    # ~10x too little basal drag for their now-larger overburden, with no C value able to
    # compensate (this was the exact mechanism behind a 14.56x-too-fast runaway group found
    # earlier this project).
    _ri = md.materials.rho_ice; _rw = md.materials.rho_water
    _H = np.asarray(md.geometry.thickness).ravel().copy()
    _ol = np.asarray(md.mask.ocean_levelset).ravel()
    _surf0 = np.asarray(md.geometry.surface).ravel().copy()
    _nfl = int((_H < 100).sum())
    _H = np.maximum(_H, 100.0)
    _flt = _ol < 0
    _base = np.empty_like(_H); _surf = np.empty_like(_H)
    _base[_flt] = -_H[_flt] * _ri / _rw; _surf[_flt] = _H[_flt] * (1.0 - _ri / _rw)
    _surf[~_flt] = _surf0[~_flt]
    _base[~_flt] = _surf0[~_flt] - _H[~_flt]
    md.geometry.thickness = _H; md.geometry.base = _base; md.geometry.surface = _surf
    print(f"   {_nfl} verts floored to 100m; max surface change on grounded ice = "
          f"{np.nanmax(np.abs(_surf[~_flt] - _surf0[~_flt])):.3g} m (should be 0)")

    print(f"-- Re-flooring effective pressure against the updated (100m-floored) thickness...")
    _lim = 0.07
    N = md.friction.effective_pressure.copy()
    N[N < 0] = 0
    _Nfloor = _lim * md.materials.rho_ice * md.constants.g * _H
    _nbad = int(np.sum(N < _Nfloor * 0.999))
    N = np.maximum(N, _Nfloor)
    print(f"   {_nbad} verts raised to the updated N floor")
    md.friction.effective_pressure = N
    md.friction.effective_pressure_limit = _lim

    print(f"-- Define general control parameters...")
    md.inversion.iscontrol = 1
    md.verbose.solution = 0
    md.verbose.qmu = 0
    md.verbose.control = 1

    print(f"-- Extracting friction-inversion domain (floating/grounded ice-front BC)...")
    mds = extract_friction_inversion_domain(md)

    print(f"-- Overriding friction.coupling = {friction_coupling}...")
    mds.friction.coupling = friction_coupling

    print(f"-- Re-flooring N on the extracted domain (sanity check)...")
    _Hs = np.asarray(mds.geometry.thickness).ravel()
    _Ns = mds.friction.effective_pressure.copy(); _Ns[_Ns < 0] = 0
    _Nfs = 0.07 * mds.materials.rho_ice * mds.constants.g * _Hs
    mds.friction.effective_pressure = np.maximum(_Ns, _Nfs)
    mds.friction.effective_pressure_limit = 0.07
    _gr_check = (np.asarray(mds.mask.ice_levelset).ravel() < 0) & (np.asarray(mds.mask.ocean_levelset).ravel() > 0)
    _frac = mds.friction.effective_pressure / np.maximum(mds.materials.rho_ice * mds.constants.g * _Hs, 1e-9)
    assert np.nanmin(_frac[_gr_check]) >= 0.0699, "N still below floor after re-flooring"

    print(f"-- Defining inversion parameters...")
    mds.inversion = pyissm.model.classes.inversion.m1qn3(mds.inversion)
    fric_control, fric_field, fric_min, fric_max = friction_law_info(mds)  # Schoof or Budd
    mds.inversion.control_parameters = [fric_control]
    mds.inversion.min_parameters = np.full(mds.mesh.numberofvertices, fric_min)
    mds.inversion.max_parameters = np.full(mds.mesh.numberofvertices, fric_max)  # bounds fixed above (friction_law_info)
    # See the updated note in ssa_friction_inv_sensit: the "keep budget small" premise was
    # measured against the C_init=10 dead-zone bug and the OOM history is addressed by the
    # cluster.np/memory fix above, not by capping maxsteps. VALIDATED: 500/500 (p=q=1 converges
    # to grounded RMSE 61.4 at 198 iterations, on dxmin -- see friction_inv_gttol below for why
    # that's the criterion that actually has to fire).
    mds.inversion.maxsteps = 500
    mds.inversion.maxiter = 500
    # See friction_inv_gttol definition above: without this, m1qn3's default gttol=1e-4 stops
    # every p=q=1 run by iteration ~16 on a false "converged" signal, before the fit has done
    # anything -- this is the single fix that made p=q=1 (and its RMSE win over p=q=3) visible
    # at all; every earlier p=1 attempt silently never tested it.
    mds.inversion.gttol = friction_inv_gttol

    print(f"-- Assigning cluster and updating settings...")
    mds.cluster = cluster
    mds.settings.waitonlock = 0

    # No friction on floating ice vertices. BUGFIX: was previously element-based
    # (np.min(ocean_elements, axis=1) < 0, i.e. ANY vertex of the element floating), which --
    # despite the "PURELY floating ice elements" comment -- actually zeroed friction bounds on
    # GROUNDED vertices merely adjacent to a floating one along the whole grounding line. The
    # validated script (p1q1_reg_sweep2.py, which produced the actual RMSE 60.4/61.4 result)
    # never used element logic at all -- plain per-vertex floating flags, matching here.
    flags = np.asarray(mds.mask.ocean_levelset).ravel() < 0
    _fld = getattr(mds.friction, fric_field).astype(float)
    _fld[flags] = 0.05
    setattr(mds.friction, fric_field, _fld)
    mds.inversion.min_parameters[flags] = 0.0
    mds.inversion.max_parameters[flags] = 0.0

    mds.transient = pyissm.model.classes.transient.deactivate_all(mds.transient)

    mds.stressbalance.restol = 0.01
    mds.stressbalance.reltol = 0.1
    mds.stressbalance.abstol = np.nan
    mds.settings.solver_residue_threshold = 1e-3

    print(f"-- Setting-up coefficient grid (single unregularised baseline run)...")
    # This step is now ONLY the unregularised p=q=1 baseline (cf501 negligible, effectively
    # off) -- its sole purpose is to be the warm-start source for ssa_friction_inv_reg_lcurve
    # below, which does the actual cf501 (DragCoefficientAbsGradient) L-curve sweep. Folding a
    # 501 grid directly into this step (as the old p=q=3-era code did) doesn't reproduce the
    # validated methodology: each grid point there cold-starts from C_init=1.8 independently,
    # never warm-started from a converged state, which is a different (and unvalidated)
    # experiment. See ssa_friction_inv_reg_lcurve for the real sweep and the p=q=3 -> p=q=1
    # 501-scale note (C's units/magnitude differ completely between the two laws, so the old
    # p=3-tuned 1e-3..3e-1 range is meaningless here -- validated p=1 range is ~1e-4..1e-2).
    param_grid = pyissm.inversion.sensitivity.build_parameter_grid(
        {101: [friction_cf101],
         103: [friction_cf103],
         501: [1e-8]})

    # VALIDATED FIX: restrict 101/103 to grounded observed ice (see the matching fix and
    # rationale in ssa_friction_inv_sensit above).
    print(f"-- Defining mask to exclude 0 velocity and restrict to grounded ice...")
    mask = (mds.inversion.vel_obs > 0) & (mds.mask.ocean_levelset >= 0)

    # VALIDATED FIX: exclude grounding-line-adjacent elements from the 501 regularisation mask.
    # C steps from its grounded value to ~0 across the grounding line (floating C is pinned to
    # a near-zero bound), and coeff_masks are per-vertex weights ISSM integrates element-wise,
    # so a plain grounded mask still weights elements straddling that discontinuity -- and since
    # floating C cannot move, that part of the penalty is irreducible. See section 3.1.
    grounded_mask = np.asarray(mds.mask.ocean_levelset) >= 0
    _elx = np.asarray(mds.mesh.elements).astype(int) - 1
    _float_v = np.asarray(mds.mask.ocean_levelset).ravel() < 0
    _touch_f = _float_v[_elx].any(axis = 1)
    _gladj = np.zeros(mds.mesh.numberofvertices, dtype = bool)
    _gladj[_elx[_touch_f].ravel()] = True
    reg_mask = grounded_mask & ~_gladj

    if save:
        # Single-point baseline, not a sweep -- no L-curve to plot here (see
        # ssa_friction_inv_reg_lcurve for the actual cf501 L-curve). Just load and report
        # grounded RMSE against the validated reference (61.4).
        print(f"-- Loading baseline friction inversion result...")
        mdb = pyissm.model.io.load_model(
            f'{model_dir}/AIS3_ssa_friction_inv_lcurve/{friction_baseline_run}/{friction_baseline_run}.nc')
        vel = np.asarray(mdb.results.StressbalanceSolution.Vel).ravel()
        vo = np.asarray(mdb.inversion.vel_obs).ravel()
        gr = (np.asarray(mdb.mask.ice_levelset).ravel() < 0) & (np.asarray(mdb.mask.ocean_levelset).ravel() > 0)
        rmse = np.sqrt(np.nanmean((vel[gr] - vo[gr]) ** 2))
        print(f"   grounded RMSE = {rmse:.1f} m/yr (validated reference: 61.4)")

    else:
        print(f"-- Running unregularised p=q=1 baseline inversion...")
        manifest = pyissm.inversion.sensitivity.parameter_sensitivity(
            mds,
            param_grid,
            output_dir = f'{model_dir}/AIS3_ssa_friction_inv_lcurve',
            run = True,
            load_only = False,
            coeff_masks = {101: mask,
                           103: mask,
                           501: reg_mask})


## ------------------------------------
## Friction regularisation L-curve, warm-started from the unregularised baseline
## ------------------------------------
if 'ssa_friction_inv_reg_lcurve' in steps:

    print("-------------------------------------------------------------")
    print(f" SSA FRICTION INVERSION L-CURVE - cf501 REGULARISATION (p=q=1)")
    print("-------------------------------------------------------------")

    print(f"-- Loading parameterized model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_param.nc')

    print(f"-- Loading SSA floating rheology inversion results ({rheology_lcurve_run}, see load_shelf_rheology_B)...")
    _ev, _Bshelf = load_shelf_rheology_B()

    print(f"-- Updating rheology field from inversion results...")
    md.materials.rheology_B[_ev - 1] = _Bshelf

    print('-- Removing icebergs from ice levelset...')
    md.mask.ice_levelset = pyissm.model.param.kill_icebergs(md)

    print(f"-- Flooring thin ice at 100m (numerical stability), preserving observed surface...")
    # Same fix as ssa_friction_inv_lcurve above -- must be applied identically here so this
    # step's geometry matches what friction_baseline_run was actually solved against; a
    # mismatch would mean the warm-started C field below gets paired with different driving
    # stress than it was tuned for. See ssa_friction_inv_lcurve for the full rationale.
    _ri = md.materials.rho_ice; _rw = md.materials.rho_water
    _H = np.asarray(md.geometry.thickness).ravel().copy()
    _ol = np.asarray(md.mask.ocean_levelset).ravel()
    _surf0 = np.asarray(md.geometry.surface).ravel().copy()
    _H = np.maximum(_H, 100.0)
    _flt = _ol < 0
    _base = np.empty_like(_H); _surf = np.empty_like(_H)
    _base[_flt] = -_H[_flt] * _ri / _rw; _surf[_flt] = _H[_flt] * (1.0 - _ri / _rw)
    _surf[~_flt] = _surf0[~_flt]
    _base[~_flt] = _surf0[~_flt] - _H[~_flt]
    md.geometry.thickness = _H; md.geometry.base = _base; md.geometry.surface = _surf

    _lim = 0.07
    N = md.friction.effective_pressure.copy()
    N[N < 0] = 0
    _Nfloor = _lim * md.materials.rho_ice * md.constants.g * _H
    N = np.maximum(N, _Nfloor)
    md.friction.effective_pressure = N
    md.friction.effective_pressure_limit = _lim

    print(f"-- Define general control parameters...")
    # BUGFIX: this step was missing this line entirely -- md.inversion.iscontrol defaults to 0
    # on a fresh AIS3_param.nc load, and the m1qn3(mds.inversion) reconstruction below only
    # INHERITS iscontrol from its input (pyissm/model/classes/inversion.py: m1qn3.__init__ ->
    # super().__init__(other)), it doesn't set it. Without this, the step silently runs a
    # single forward stress-balance solve ("computing new velocity" in the outlog) instead of
    # an m1qn3 control inversion -- confirmed by direct A/B test (see docs/inversion_worklog.md):
    # models/AIS3_ssa_friction_inv_reg_lcurve/ doesn't exist on disk, meaning this step has
    # never actually been run since the p=1 restructuring; every "RMSE 60.4, cf501=0.0001"
    # result referenced elsewhere in this project came from an ad-hoc scratchpad script
    # (p1q1_reg_sweep2.py) that set this correctly, not from this production step.
    md.inversion.iscontrol = 1
    md.verbose.solution = 0
    md.verbose.qmu = 0
    md.verbose.control = 1

    print(f"-- Extracting friction-inversion domain (floating/grounded ice-front BC)...")
    mds = extract_friction_inversion_domain(md)

    print(f"-- Overriding friction.coupling = {friction_coupling}...")
    mds.friction.coupling = friction_coupling

    print(f"-- Re-flooring N on the extracted domain (sanity check)...")
    _Hs = np.asarray(mds.geometry.thickness).ravel()
    _Ns = mds.friction.effective_pressure.copy(); _Ns[_Ns < 0] = 0
    _Nfs = 0.07 * mds.materials.rho_ice * mds.constants.g * _Hs
    mds.friction.effective_pressure = np.maximum(_Ns, _Nfs)
    mds.friction.effective_pressure_limit = 0.07

    if use_constrain_regions:
        print(f"-- Constraining velocity to observations inside {constrain_exp_file}...")
        # Mirrors Felicity's Inversion_Friction_Budd pattern (runme.m:624-627): inside the
        # polygon, spcvx/spcvy/spcvz are pinned to observed velocity (Dirichlet) instead of
        # being left free for the inversion, so the solver can't drive velocity away from
        # observations in the two known-unstable clusters this file encodes.
        _cpos = pyissm.tools.wrappers.ContourToNodes(
            np.asarray(mds.mesh.x).ravel(), np.asarray(mds.mesh.y).ravel(),
            constrain_exp_file, 2).astype(bool)
        _vxo = np.asarray(mds.inversion.vx_obs).ravel()
        _vyo = np.asarray(mds.inversion.vy_obs).ravel()
        mds.stressbalance.spcvx[_cpos] = _vxo[_cpos]
        mds.stressbalance.spcvy[_cpos] = _vyo[_cpos]
        mds.stressbalance.spcvz[_cpos] = 0
        print(f"   pinned {int(_cpos.sum())} vertices to observed velocity")

    print(f"-- Warm-starting C from the unregularised baseline ({friction_baseline_run})...")
    # Warm-starting (rather than cold-starting each 501 grid point from C_init=1.8, as the
    # p=q=3-era code did) is the validated methodology: the regularisation sweep only needs
    # to locally smooth an already-converged C field, not re-solve the whole continent per
    # grid point. This also matches how every successful 501 sweep in this project has
    # actually been run.
    mdb = pyissm.model.io.load_model(
        f'{model_dir}/AIS3_ssa_friction_inv_lcurve/{friction_baseline_run}/{friction_baseline_run}.nc')
    C_baseline = np.asarray(mdb.results.StressbalanceSolution.FrictionCoefficient).ravel()

    print(f"-- Defining inversion parameters...")
    mds.inversion = pyissm.model.classes.inversion.m1qn3(mds.inversion)
    fric_control, fric_field, fric_min, fric_max = friction_law_info(mds)
    mds.inversion.control_parameters = [fric_control]
    mds.inversion.min_parameters = np.full(mds.mesh.numberofvertices, fric_min)
    mds.inversion.max_parameters = np.full(mds.mesh.numberofvertices, fric_max)
    mds.inversion.maxsteps = 500
    mds.inversion.maxiter = 500
    mds.inversion.gttol = friction_inv_gttol

    setattr(mds.friction, fric_field, C_baseline.copy())

    print(f"-- Assigning cluster and updating settings...")
    mds.cluster = cluster
    mds.settings.waitonlock = 0

    # No friction on floating ice vertices. BUGFIX: was previously element-based
    # (np.min(ocean_elements, axis=1) < 0, i.e. ANY vertex of the element floating), which --
    # despite the "PURELY floating ice elements" comment -- actually zeroed friction bounds on
    # GROUNDED vertices merely adjacent to a floating one along the whole grounding line. The
    # validated script (p1q1_reg_sweep2.py, which produced the actual RMSE 60.4/61.4 result)
    # never used element logic at all -- plain per-vertex floating flags, matching here.
    flags = np.asarray(mds.mask.ocean_levelset).ravel() < 0
    _fld = getattr(mds.friction, fric_field).astype(float)
    _fld[flags] = 0.05
    setattr(mds.friction, fric_field, _fld)
    mds.inversion.min_parameters[flags] = 0.0
    mds.inversion.max_parameters[flags] = 0.0

    mds.transient = pyissm.model.classes.transient.deactivate_all(mds.transient)

    mds.stressbalance.restol = 0.01
    mds.stressbalance.reltol = 0.1
    mds.stressbalance.abstol = np.nan
    mds.settings.solver_residue_threshold = 1e-3

    print(f"-- Setting-up coefficient grid...")
    # VALIDATED range for p=q=1 (found by direct sweep warm-started from the RMSE-61.4
    # baseline): cf501=0.0001 drops C-field roughness from 0.82 to 0.18 (matching the p=q=3
    # baseline's own 0.17) while RMSE *improves* to 60.4 -- both axes better, not a tradeoff.
    # RMSE degrades fast past that point (70.5 at 0.0003, 307.8 by 0.016), so 0.0001 is the
    # chosen corner (`friction_lcurve_run` above), not just a swept value. This range is NOT
    # comparable to the old p=q=3 1e-3..3e-1 grid -- C's units/magnitude differ completely
    # between the two laws (u ~ C^-6 vs u ~ C^-2), so the two sweeps can't share a scale.
    param_grid = pyissm.inversion.sensitivity.build_parameter_grid(
        {101: [friction_cf101],
         103: [friction_cf103],
         501: [0.0001, 0.0003, 0.001, 0.002, 0.0032]})

    print(f"-- Defining mask to exclude 0 velocity and restrict to grounded ice...")
    mask = (mds.inversion.vel_obs > 0) & (mds.mask.ocean_levelset >= 0)

    # Exclude grounding-line-adjacent elements from the 501 regularisation mask -- see the
    # matching note in ssa_friction_inv_lcurve / docs/inversion_worklog.md section 3.1.
    grounded_mask = np.asarray(mds.mask.ocean_levelset) >= 0
    _elx = np.asarray(mds.mesh.elements).astype(int) - 1
    _float_v = np.asarray(mds.mask.ocean_levelset).ravel() < 0
    _touch_f = _float_v[_elx].any(axis = 1)
    _gladj = np.zeros(mds.mesh.numberofvertices, dtype = bool)
    _gladj[_elx[_touch_f].ravel()] = True
    reg_mask = grounded_mask & ~_gladj

    if save:
        print(f"-- Loading inversion parameter sensitivity...")
        manifest = pyissm.inversion.sensitivity.parameter_sensitivity(
            mds,
            param_grid,
            output_dir = f'{model_dir}/AIS3_ssa_friction_inv_reg_lcurve',
            run = False,
            load_only = True,
            coeff_masks = {101: mask,
                           103: mask,
                           501: reg_mask})

        print(f"-- Processing inversion parameter sensitivity...")
        diagnostics = pyissm.inversion.sensitivity.compute_sensitivity_diagnostics(manifest, output_dir=f'{model_dir}/AIS3_ssa_friction_inv_reg_lcurve/')

        fig, ax = pyissm.inversion.plot.plot_lcurve(diagnostics)
        ax.set_title('Grounded ice friction inversion - cf501 L-curve (p=q=1, warm-started)')
        plt.savefig(f'{model_dir}/AIS3_ssa_friction_inv_reg_lcurve/lcurve.png')

    else:
        print(f"-- Running warm-started cf501 regularisation sweep...")
        manifest = pyissm.inversion.sensitivity.parameter_sensitivity(
            mds,
            param_grid,
            output_dir = f'{model_dir}/AIS3_ssa_friction_inv_reg_lcurve',
            run = True,
            load_only = False,
            coeff_masks = {101: mask,
                           103: mask,
                           501: reg_mask})


## ------------------------------------
## Schoof friction inversion for the HO track, started from the Budd p=q=1 field
## ------------------------------------
# Rebuilds the Schoof (regularised Coulomb) friction field the HO track starts from. The field
# in production (schoof_m1qn3_tightrestol_cmax2.0, 2026-08-16) was made by a script that was
# not kept; its inputs were recovered from the run's own .bin (worklog 2026-11-17) and are
# reproduced here:
#   - geometry, N and the subdomain as in ssa_friction_inv_reg_lcurve (100 m floor keeping the
#     observed surface, N floored at 0.07 of overburden);
#   - ice-shelf B left at AIS3_param.nc's value: the production run did not load an inverted
#     shelf B (its floating B matches AIS3_param.nc exactly, neither shelf inversion);
#   - velocity pinned to observations inside assets/constrain_Schoof.exp;
#   - starting C: the Schoof C that gives the same basal drag, at the observed speed, as the
#     Budd p=q=1 field (tau = C_b^2 N u), with Cmax = 2.0 and m = 1/3. The production start
#     followed this exactly on 97.9% of grounded vertices; on the other 2.1% its drag was
#     lowered by an unrecorded rule (median x0.8), and on 248 of those the Budd drag exceeds
#     the Schoof cap Cmax*N, where no Schoof C matches. Here the drag is capped at
#     schoof_start_cap of Cmax*N instead;
#   - bounds 50..8000 on grounded ice, 0 on floating ice;
#   - cost functions 101 (10, 15 inside assets/PIG_Outline.exp), 103 (23) and 501 (7e-8) on
#     every vertex, no masks;
#   - m1qn3: maxiter 170, maxsteps 800, dxmin 1e-5, dfmin_frac 0.1, gttol 1e-4; stress balance
#     restol 1e-3, reltol 1e-2, maxiter 300.
# The production run took 36.6 h on 48 cores. This step submits the solve and returns; run the
# step again once it has finished to load the result and save it to
# models/AIS3_ssa_friction_inv_reg_lcurve/<schoof_run>/<schoof_run>.nc.
schoof_start_cap = 0.95
if 'ssa_friction_inv_schoof' in steps:

    print("-------------------------------------------------------------")
    print(f" SSA SCHOOF FRICTION INVERSION (HO track), from Budd p=q=1")
    print("-------------------------------------------------------------")

    _out = f'{model_dir}/AIS3_ssa_friction_inv_reg_lcurve/{schoof_run}/{schoof_run}.nc'
    _exe = f'{site.ROOT}/execution_ssa_friction_inv_schoof'
    if os.path.exists(_out):
        raise SystemExit(f'{_out} exists -- move it aside with mv -n to rebuild it')

    print(f"-- Loading parameterized model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_param.nc')
    if type(md.friction).__name__ != 'schoof':
        raise ValueError("ssa_friction_inv_schoof needs AIS3_param.nc built with friction_law='schoof'")

    print(f"-- Keeping AIS3_param.nc's ice-shelf B (as the production Schoof run did)...")

    print('-- Removing icebergs from ice levelset...')
    md.mask.ice_levelset = pyissm.model.param.kill_icebergs(md)

    print(f"-- Flooring thin ice at 100m (numerical stability), preserving observed surface...")
    _ri = md.materials.rho_ice; _rw = md.materials.rho_water
    _H = np.asarray(md.geometry.thickness).ravel().copy()
    _ol = np.asarray(md.mask.ocean_levelset).ravel()
    _surf0 = np.asarray(md.geometry.surface).ravel().copy()
    _H = np.maximum(_H, 100.0)
    _flt = _ol < 0
    _base = np.empty_like(_H); _surf = np.empty_like(_H)
    _base[_flt] = -_H[_flt] * _ri / _rw; _surf[_flt] = _H[_flt] * (1.0 - _ri / _rw)
    _surf[~_flt] = _surf0[~_flt]
    _base[~_flt] = _surf0[~_flt] - _H[~_flt]
    md.geometry.thickness = _H; md.geometry.base = _base; md.geometry.surface = _surf

    _lim = 0.07
    N = md.friction.effective_pressure.copy()
    N[N < 0] = 0
    N = np.maximum(N, _lim * md.materials.rho_ice * md.constants.g * _H)
    md.friction.effective_pressure = N
    md.friction.effective_pressure_limit = _lim

    md.inversion.iscontrol = 1
    md.verbose.solution = 0
    md.verbose.qmu = 0
    md.verbose.control = 1

    print(f"-- Extracting friction-inversion domain (floating/grounded ice-front BC)...")
    mds = extract_friction_inversion_domain(md)
    mds.friction.coupling = friction_coupling
    _Hs = np.asarray(mds.geometry.thickness).ravel()
    _Ns = mds.friction.effective_pressure.copy(); _Ns[_Ns < 0] = 0
    mds.friction.effective_pressure = np.maximum(_Ns, 0.07 * mds.materials.rho_ice * mds.constants.g * _Hs)
    mds.friction.effective_pressure_limit = 0.07

    _x = np.asarray(mds.mesh.x).ravel(); _y = np.asarray(mds.mesh.y).ravel()
    _cpos = exp_contains(f'{site.ROOT}/assets/constrain_Schoof.exp', _x, _y)
    mds.stressbalance.spcvx[_cpos] = np.asarray(mds.inversion.vx_obs).ravel()[_cpos]
    mds.stressbalance.spcvy[_cpos] = np.asarray(mds.inversion.vy_obs).ravel()[_cpos]
    mds.stressbalance.spcvz[_cpos] = 0
    print(f"   pinned {int(_cpos.sum())} vertices inside constrain_Schoof.exp to observed velocity")

    print(f"-- Starting C from the Budd p=q=1 field ({schoof_budd_run})...")
    mdb = pyissm.model.io.load_model(
        f'{model_dir}/AIS3_ssa_friction_inv_reg_lcurve/{schoof_budd_run}/{schoof_budd_run}.nc')
    _full = np.zeros(md.mesh.numberofvertices)
    _full[np.asarray(mdb.mesh.extractedvertices).ravel().astype(int) - 1] = \
        np.asarray(mdb.results.StressbalanceSolution.FrictionCoefficient).ravel()
    Cb = _full[np.asarray(mds.mesh.extractedvertices).ravel().astype(int) - 1]
    _Cmax = 2.0; _m = 1.0 / 3.0
    _N = np.asarray(mds.friction.effective_pressure).ravel()
    _u = np.asarray(mds.inversion.vel_obs).ravel() / md.constants.yts   # m/s, as ISSM evaluates the laws
    _r = np.minimum(Cb**2 * _N * _u / (_Cmax * _N), schoof_start_cap)   # Budd drag / Schoof cap
    with np.errstate(divide = 'ignore', invalid = 'ignore'):
        _C = np.sqrt(_r * _Cmax * _N / (_u**_m * (1.0 - _r**(1.0 / _m))**_m))
    _flt_s = np.asarray(mds.mask.ocean_levelset).ravel() < 0
    _C[_flt_s | ~np.isfinite(_C)] = 0.05
    print(f"   {int(np.sum(~_flt_s & (Cb**2 * _u >= schoof_start_cap * _Cmax)))} grounded vertices capped at "
          f"{schoof_start_cap} of Cmax*N; C {np.min(_C[~_flt_s]):.3g}..{np.max(_C[~_flt_s]):.3g}")
    mds.friction.C = _C
    mds.friction.Cmax = np.full(mds.mesh.numberofvertices, _Cmax)
    mds.friction.m = np.full(np.asarray(mds.friction.m).shape, _m)

    print(f"-- Defining inversion parameters...")
    mds.inversion = pyissm.model.classes.inversion.m1qn3(mds.inversion)
    mds.inversion.control_parameters = ['FrictionC']
    mds.inversion.min_parameters = np.where(_flt_s, 0.0, 50.0)
    mds.inversion.max_parameters = np.where(_flt_s, 0.0, 8000.0)
    mds.inversion.maxiter = 170
    mds.inversion.maxsteps = 800
    mds.inversion.dxmin = 1e-5
    mds.inversion.dfmin_frac = 0.1
    mds.inversion.gttol = 1e-4
    _pig = exp_contains(f'{site.ROOT}/assets/PIG_Outline.exp', _x, _y)
    mds.inversion.cost_functions = [101, 103, 501]
    mds.inversion.cost_functions_coefficients = np.column_stack(
        [np.where(_pig, 15.0, 10.0), np.full(_pig.size, 23.0), np.full(_pig.size, 7e-8)])

    mds.transient = pyissm.model.classes.transient.deactivate_all(mds.transient)
    mds.stressbalance.restol = 0.001
    mds.stressbalance.reltol = 0.01
    mds.stressbalance.maxiter = 300
    mds.stressbalance.abstol = np.nan
    mds.settings.solver_residue_threshold = 1e-3

    mds.cluster = copy.deepcopy(cluster)
    mds.cluster.executionpath = _exe
    mds.settings.waitonlock = 0
    mds.miscellaneous.name = schoof_run

    _done = os.path.exists(f'{_exe}/{schoof_run}/{schoof_run}.outlog') and \
        'Total elapsed time' in open(f'{_exe}/{schoof_run}/{schoof_run}.outlog').read()
    if save and _done:
        print(f"-- Loading the finished solve from {_exe}/{schoof_run}...")
        mds = pyissm.model.execute.solve(mds, 'Stressbalance', runtime_name = False, load_only = True)
        _v = np.asarray(mds.results.StressbalanceSolution.Vel).ravel()
        _vo = np.asarray(mds.inversion.vel_obs).ravel()
        _g = ~_flt_s & (_vo > 0)
        print(f"   grounded RMSE (subdomain): {np.sqrt(np.mean((_v[_g] - _vo[_g])**2)):.2f} m/yr "
              f"(production run: 94.44 on its subdomain, 70.43 after ssa_inverted_solve)")
        os.makedirs(os.path.dirname(_out), exist_ok = True)
        pyissm.model.io.save_model(mds, _out)
        print(f"-- Saved {_out}")
    elif os.path.exists(f'{_exe}/{schoof_run}'):
        raise SystemExit(f'{_exe}/{schoof_run} exists but has not finished -- wait for it, or move it aside with mv -n')
    else:
        print(f"-- Submitting the Schoof inversion ({cluster.np} cores, up to {cluster.time / 60:.0f} h); "
              f"run this step again when it has finished")
        os.makedirs(_exe, exist_ok = True)
        pyissm.model.execute.solve(mds, 'Stressbalance', runtime_name = False)


## ------------------------------------
## Assemble inverted fields and solve stress balance - Full domain
## ------------------------------------
if 'ssa_inverted_solve' in steps:

    print("-------------------------------------------------------------")
    print(f" ASSEMBLING INVERTED MODEL AND SOLVING STRESS BALANCE"       )
    print("-------------------------------------------------------------")

    # Options for comparing friction fields without touching AIS3_inverted.nc:
    # AIS3_INVERTED_FRICTION_RUN picks the friction run (default friction_lcurve_run) and
    # AIS3_INVERTED_TAG is appended to the run name and every output file name.
    _fric_run = os.environ.get('AIS3_INVERTED_FRICTION_RUN', friction_lcurve_run)
    _inv_tag = os.environ.get('AIS3_INVERTED_TAG', '')

    print(f"-- Loading parameterized model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_param.nc')

    print(f"-- Updating rheology B from floating-ice rheology L-curve ({rheology_lcurve_run})...")
    mdr = pyissm.model.io.load_model(f'{model_dir}/AIS3_ssa_rheology_floating_inv_lcurve/{rheology_lcurve_run}/{rheology_lcurve_run}.nc')
    md.materials.rheology_B[mdr.mesh.extractedvertices - 1] = mdr.results.StressbalanceSolution.MaterialsRheologyBbar # Note: -1 for zero-based indexing

    print(f"-- Updating friction field from grounded-ice friction L-curve ({_fric_run})...")
    mdf = pyissm.model.io.load_model(f'{model_dir}/AIS3_ssa_friction_inv_reg_lcurve/{_fric_run}/{_fric_run}.nc')
    fric_control, fric_field, _, _ = friction_law_info(md)  # Schoof: FrictionC / C ; Budd: FrictionCoefficient / coefficient
    _fld = getattr(md.friction, fric_field).astype(float)
    _grafted = np.asarray(getattr(mdf.results.StressbalanceSolution, fric_control)).ravel()
    if fric_control == 'FrictionC':
        # Schoof's saved C has literal 0 on floating ice (clamped there by the inversion's own
        # min/max_parameters=0), which fails check_consistency's "friction.C > 0.0" requirement.
        # Floor to a tiny positive value -- floating ice has N=0 too, so it's physically inert
        # regardless (same fix used throughout this session's scratchpad scripts).
        _grafted = np.maximum(_grafted, 0.01)
    _fld[mdf.mesh.extractedvertices - 1] = _grafted # -1 for zero-based indexing
    setattr(md.friction, fric_field, _fld)

    if fric_control == 'FrictionC':
        # BUGFIX: only the C *field* was being grafted -- md.friction.Cmax was left at
        # ais_0.1_param.py's own default (0.85, set fresh every 'param' run), NOT the Cmax
        # this C field was actually fit under (2.0, the validated tightrestol continuation
        # result). Confirmed as the cause of a second wave of extreme-velocity vertices
        # (up to ~57,000 m/yr) after the thin-ice pin fix resolved the first, catastrophic
        # wave: those vertices all showed Cmax=0.85 with substantial thickness/N, not the
        # thin-ice signature -- i.e. C values calibrated to be safe under a loose Cmax=2.0
        # ceiling suddenly hard-capped at a much tighter 0.85 ceiling they were never tuned
        # for. Set explicitly to match the fitted value.
        md.friction.Cmax = np.full(md.mesh.numberofvertices, 2.0)

    print('-- Removing icebergs from ice levelset...')
    md.mask.ice_levelset = pyissm.model.param.kill_icebergs(md)

    print(f"-- Flooring thin ice at 100m (numerical stability), preserving observed surface...")
    # Must match the geometry ssa_friction_inv_lcurve/ssa_friction_inv_reg_lcurve actually
    # solved against -- otherwise this assembled forward solve pairs the inverted friction
    # field with different driving stress than it was tuned for. See ssa_friction_inv_lcurve
    # for the full rationale.
    _ri = md.materials.rho_ice; _rw = md.materials.rho_water
    _H = np.asarray(md.geometry.thickness).ravel().copy()
    _H_orig = _H.copy()  # pre-floor thickness, used below to identify thin-ice vertices
    _ol = np.asarray(md.mask.ocean_levelset).ravel()
    _surf0 = np.asarray(md.geometry.surface).ravel().copy()
    _bed = np.asarray(md.geometry.bed).ravel()
    _H = np.maximum(_H, 100.0)
    _flt = _ol < 0
    _base = np.empty_like(_H); _surf = np.empty_like(_H)
    _base[_flt] = -_H[_flt] * _ri / _rw; _surf[_flt] = _H[_flt] * (1.0 - _ri / _rw)
    # BUGFIX: hydrostatic floating draft can occasionally sit below the local seafloor
    # (base < bed) -- a second, separate consistency failure caught by the same
    # ssa_relaxation check once the grounded base=bed fix above cleared the first one.
    # Clamp the floating base at bed as a numerical floor; leaves the ocean_levelset
    # floating/grounded classification untouched (not attempting a full grounding-line
    # reclassification here), just prevents the ice keel from being placed underground.
    _base[_flt] = np.maximum(_base[_flt], _bed[_flt])
    # Keep thickness=surface-base self-consistent wherever the clamp above actually moved
    # base (a no-op at every other floating vertex, since surf was already H*(1-ri/rw) there,
    # which equals base+H when base is the unclamped hydrostatic value).
    _surf[_flt] = _base[_flt] + _H[_flt]
    # BUGFIX: grounded base was previously set to (original surface - floored thickness),
    # which is only consistent with the true bed for vertices that weren't actually floored.
    # Anywhere thickness WAS floored (H_orig<100), this pushed base below the real bed by
    # exactly the amount added -- caught by ssa_relaxation's transient/masstransport
    # consistency check ("base < bed", "base=bed on grounded ice violated"), which
    # ssa_inverted_solve's own stress-balance-only solve never exercises. Grounded ice must
    # have base=bed by definition; the original "preserve observed surface" design was
    # actually incompatible with that once thickness is floored (bed is fixed real
    # topography, so raising thickness has to raise the surface instead). Surface only
    # changes from the observed value at the ~85,000 vertices that were already thin/floored;
    # everywhere else this is a no-op (surf0 - H_orig == bed there already).
    _base[~_flt] = _bed[~_flt]
    _surf[~_flt] = _bed[~_flt] + _H[~_flt]
    md.geometry.thickness = _H; md.geometry.base = _base; md.geometry.surface = _surf

    # Fix negative effective pressure (consistent with the inversion setup)
    _lim = 0.07
    N = md.friction.effective_pressure.copy()
    N[N < 0] = 0
    _Nfloor = _lim * md.materials.rho_ice * md.constants.g * _H
    N = np.maximum(N, _Nfloor)
    md.friction.effective_pressure = N
    md.friction.effective_pressure_limit = _lim

    if fric_control == 'FrictionC':
        # Scoped fix for a known, documented Schoof failure mode (docs/inversion_worklog.md
        # 5.4): at the thickness floor, N_floor = 0.07*rho_ice*g*H is weak (~6300 Pa at
        # H=100m), so Schoof's yield ceiling Cmax*N is only ~5000-12600 Pa -- nowhere near
        # enough to hold back driving stress on steep terrain. Unlike Budd (resistance keeps
        # growing, however weakly, with velocity, so Newton always finds a finite
        # equilibrium), Schoof's resistance is hard-capped: once driving stress exceeds the
        # cap there is no equilibrium at any finite velocity. First full-mesh attempt with
        # this Schoof result confirmed this exact signature: all 24 catastrophic-velocity
        # vertices (up to 3e19 m/yr) sat at/near the original (pre-floor) thickness floor,
        # inside the friction-inversion subdomain where this C field was fit. Raising the
        # floor doesn't fix this -- N_floor scales with H, so any floor value has the same
        # weak-yield-ceiling problem somewhere steep enough. Dirichlet-pinning these specific
        # vertices to observed velocity sidesteps the gap without touching the C field
        # elsewhere -- same pattern as this pipeline's existing constrain_Schoof.exp regions
        # and Felicity's own Inversion_Friction_Schoof approach.
        print(f"-- Pinning thin-ice vertices in the Schoof-fitted subdomain to observed velocity (known Coulomb-cap/thin-ice instability, see docs/inversion_worklog.md 5.4)...")
        _in_subdomain = np.zeros(md.mesh.numberofvertices, dtype=bool)
        _in_subdomain[mdf.mesh.extractedvertices - 1] = True
        _thin_orig = _H_orig <= 100.0
        _has_obs = np.asarray(md.inversion.vel_obs).ravel() > 0
        _vxo = np.asarray(md.inversion.vx_obs).ravel()
        _vyo = np.asarray(md.inversion.vy_obs).ravel()
        _pin = _thin_orig & _in_subdomain & _has_obs
        md.stressbalance.spcvx[_pin] = _vxo[_pin]
        md.stressbalance.spcvy[_pin] = _vyo[_pin]
        md.stressbalance.spcvz[_pin] = 0
        print(f"   pinned {int(_pin.sum())} thin-ice vertices ({int((_thin_orig&_in_subdomain).sum())} thin-and-in-subdomain, {int((_thin_orig&_in_subdomain&~_has_obs).sum())} had no observation to pin to)")

        # Second, separate wave of extreme velocities (up to ~57,000 m/yr) survived the
        # thin-ice pin above and the Cmax fix. Investigated directly: not yield-cap-limited
        # (driving stress exceeded the Coulomb ceiling at only 7 of 835 extreme vertices),
        # not a solver-tolerance artifact (identical result at residue_threshold=1e-3 and
        # 1e-5), and not really a sharp bound-clamping discontinuity either (only 2 of 835
        # showed that specific pattern). What the remaining 833 do share: 715 of them sit
        # exactly at the lower C bound (50) -- the inversion wanted less resistance than the
        # bound allowed, over broad contiguous patches, not a localised artifact. Rather than
        # chase the exact numerical mechanism further, extend the same Dirichlet-pin approach
        # (safe by construction: pins to the actual observation, never wrong) to all grounded
        # lower-bound-clamped vertices in the subdomain, not just the ~717 that happened to
        # blow up this time -- the other ~84,700 don't misbehave now, but nothing guarantees
        # that under a different warm-start/Cmax step.
        print(f"-- Pinning grounded lower-bound-clamped (C<=50) vertices in the Schoof-fitted subdomain to observed velocity (second wave of extreme velocities, mechanism not fully isolated -- see comment above)...")
        # BUGFIX: C<=50.01 alone also matched floating ice (floored to C=0.01, correctly, not
        # an instability signature) -- first attempt pinned 310,476 vertices instead of the
        # intended ~85,000 grounded ones, silently replacing floating-shelf physics with
        # observations everywhere. Restricted to grounded (~_flt) to match original intent.
        _at_lower_bound = _fld <= 50.01
        _pin2 = _at_lower_bound & _in_subdomain & _has_obs & (~_pin) & (~_flt)
        md.stressbalance.spcvx[_pin2] = _vxo[_pin2]
        md.stressbalance.spcvy[_pin2] = _vyo[_pin2]
        md.stressbalance.spcvz[_pin2] = 0
        print(f"   pinned {int(_pin2.sum())} additional lower-bound-clamped vertices")

        # Third wave: even after both pins above, the worst remaining offenders (by far the
        # highest velocities, up to ~35,000 m/yr) are overwhelmingly classified ice_levelset
        # >= 0 -- i.e. NOT ice at all. These are ice-front-ring vertices pulled into the
        # friction-inversion subdomain by its element-level ice_levelset_elements<1 inclusion
        # criterion (deliberately includes elements straddling the true margin), which can
        # include individual vertices on the non-ice side of that boundary. They still
        # received a fitted, non-floor C value from the graft, despite there being no real
        # ice there to have meaningful velocity in the first place -- neither the thin-ice nor
        # the lower-bound-C criterion reliably catches them (thickness/C at these vertices
        # doesn't consistently fall in either range). Pin directly on the ice_levelset>=0
        # classification instead.
        print(f"-- Pinning non-ice-classified (ice_levelset>=0) vertices in the Schoof-fitted subdomain to observed velocity (third wave, worst remaining offenders)...")
        _ice_full = np.asarray(md.mask.ice_levelset).ravel()
        _nonice = _ice_full >= 0
        _pin3 = _nonice & _in_subdomain & _has_obs & (~_pin) & (~_pin2)
        md.stressbalance.spcvx[_pin3] = _vxo[_pin3]
        md.stressbalance.spcvy[_pin3] = _vyo[_pin3]
        md.stressbalance.spcvz[_pin3] = 0
        print(f"   pinned {int(_pin3.sum())} additional non-ice-classified vertices")

    print(f"-- Disabling inversion (forward solve only)...")
    md.inversion.iscontrol = 0
    md.verbose.solution = 1

    print(f"-- Assigning cluster and updating settings...")
    md.miscellaneous.name = f'AIS3_inverted{_inv_tag}'
    md.cluster = cluster
    # BUGFIX: this step previously set waitonlock=0 (disables blocking-wait) but then called
    # solve() with load_only=True, which never submits a job -- it only loads results from an
    # already-finished prior run (pyissm/model/execute.py:1078-1082, unconditional early
    # return). There is no earlier load_only=False submission anywhere in this step, so it has
    # never actually completed a real run before (confirmed: "Binary file AIS3_inverted.outbin
    # not found" on the first real attempt). Fixed to the single-call synchronous pattern:
    # load_only=False actually submits, and waitonlock>0 makes solve() block internally,
    # polling for the cluster job's lock file, then auto-load results in the same call.
    md.settings.waitonlock = 120  # minutes
    # Every other step in this pipeline sets this explicitly to 1e-3; ssa_inverted_solve was
    # the one exception, silently left at ISSM's much tighter 1e-6 default. First real attempt
    # hit "solver residue too high! norm(KU-F)/norm(F)=1.09e-06 > 1e-06" (marginal, ~9% over)
    # on the very first linear solve, cascading into "Recovery solver failed" across many MPI
    # ranks. 1e-3 (matching every other step) cleared that crash but is a 1000x loosening for
    # a failure that was only ~9% over the original threshold -- traced as the likely cause of
    # a second-wave problem: after the thin-ice pin and Cmax fixes, ~835 vertices scattered
    # across many unrelated locations (not one cluster) still showed spurious velocities up to
    # ~57,000 m/yr, but only 7 of them actually had driving stress exceeding the Schoof yield
    # ceiling -- ruling out yield-cap physics and pointing at under-converged local solutions
    # slipping through the loosened tolerance instead. Tightened to 1e-5, a much smaller step
    # down from the 1e-6 default, to test whether that's enough to clear the original marginal
    # failure without opening the door this wide.
    md.settings.solver_residue_threshold = 1e-5

    if save:
        print(f"-- Submitting and waiting on stress balance solution...")
        md = pyissm.model.execute.solve(md, 'Stressbalance', load_only = False, runtime_name = False)

        if diagnostics:
            vel = md.results.StressbalanceSolution.Vel
            vel_obs = md.inversion.vel_obs
            residual = vel - vel_obs
            print(f"\nFORWARD SOLVE DIAGNOSTICS:")
            print(f"   Max modelled velocity: {np.nanmax(vel):.2f} m/yr")
            print(f"   Velocity RMSE vs obs:  {np.sqrt(np.nanmean(residual**2)):.2f} m/yr")
            _gr = (np.asarray(md.mask.ocean_levelset).ravel() >= 0) & (np.asarray(md.mask.ice_levelset).ravel() < 0) \
                & (np.asarray(vel_obs).ravel() > 0)
            _res = np.asarray(residual).ravel()
            print(f"   Grounded RMSE vs obs:  {np.sqrt(np.nanmean(_res[_gr]**2)):.2f} m/yr")

        if plot:
            # BUGFIX: plot_model_field returns (fig, ax, trip) when ax isn't passed in
            # (pyissm/plot/plot.py:562), not (fig, ax) as its own docstring claims -- this
            # step never reached this line successfully before to catch it.
            fig, ax, _trip = pyissm.plot.plot_model_field(md, md.results.StressbalanceSolution.Vel,
                                                   show_cbar = True,
                                                   cmap = 'PuOr',
                                                   cbar_kwargs = {'label': 'Modelled velocity (m/a)'})
            ax.set_title('Inverted model - SSA stress balance velocity')
            plt.savefig(f'{model_dir}/AIS3_inverted{_inv_tag}_velocity.png')

        _inv_out = f'{model_dir}/AIS3_inverted{_inv_tag}.nc'
        if _inv_tag and os.path.exists(_inv_out):
            raise SystemExit(f'{_inv_out} exists -- move it aside with mv -n first')
        print(f"\nSaving inverted model to {_inv_out}")
        pyissm.model.io.save_model(md, _inv_out)

    else:
        print(f"-- Submitting stress balance solve...")
        md = pyissm.model.execute.solve(md, 'Stressbalance', load_only = False, runtime_name = False)


## ------------------------------------
## Transient relaxation - Full domain
## ------------------------------------
if 'ssa_relaxation' in steps:

    print("-------------------------------------------------------------")
    print(f" TRANSIENT RELAXATION"                                       )
    print("-------------------------------------------------------------")

    print(f"-- Loading inverted model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_inverted.nc')

    print(f"-- Configuring transient relaxation...")
    md.inversion.iscontrol = 0
    md.verbose.solution = 1

    # Relax the dynamics + free surface to damp initialisation shock.
    # Thermal and SMB are held fixed; grounding line is allowed to migrate.
    md.transient = pyissm.model.classes.transient.deactivate_all(md.transient)
    md.transient.isstressbalance = 1
    md.transient.ismasstransport = 1
    md.transient.issmb = 1
    md.transient.isthermal = 0
    md.transient.isgroundingline = 1
    md.groundingline.migration = 'SubelementMigration'
    md.transient.requested_outputs = ['default', 'Vel', 'Thickness', 'Surface', 'Base', 'MaskOceanLevelset']

    # BUGFIX: masstransport.spcthickness defaults to a bare scalar NaN
    # (pyissm/model/classes/masstransport.py:62), not a properly-shaped per-vertex array --
    # never caught before because ismasstransport was never actually enabled until this step.
    # NaN still means "no constraint" per that class's own convention; just needs the right
    # shape.
    md.masstransport.spcthickness = np.full(md.mesh.numberofvertices, np.nan)

    # TODO: no real SMB dataset is wired into this pipeline anywhere yet (ais_0.1_param.py
    # never sets md.smb.mass_balance) -- issmb was never actually enabled until this step, so
    # this gap was never caught before. Zero SMB is a defensible placeholder for THIS short
    # (20yr) diagnostic relaxation, whose purpose is damping initialisation shock in the
    # dynamics/geometry, not simulating real mass-balance evolution -- but a later stage that
    # needs actual climate forcing (e.g. historical_dhdt_tuning) must not inherit this as-is;
    # see pyissm/model/classes/smb.py's own "not specified -- set to 0" fallback (never fires
    # before this step's own consistency check runs, hence set explicitly here).
    md.smb.mass_balance = np.zeros(md.mesh.numberofvertices)

    # Same NaN-default gap as smb.mass_balance above, this time in basalforcings (also never
    # exercised before ismasstransport was first enabled here): groundedice_melting_rate and
    # floatingice_melting_rate both default to scalar NaN
    # (pyissm/model/classes/basalforcings.py:50-51), causing a marshalling-time crash
    # ("FetchDataToInput ... not found in binary file") rather than the Python-level
    # consistency error the other gaps hit. Zero basal melt is the standard placeholder absent
    # real ocean-forcing data (see melt_gamma_tuning stage below for where that eventually
    # belongs) and matches this class's own "not specified -- set to 0" fallback intent.
    md.basalforcings.groundedice_melting_rate = np.zeros(md.mesh.numberofvertices)
    md.basalforcings.floatingice_melting_rate = np.zeros(md.mesh.numberofvertices)

    # Short relaxation window -- TODO: tune final_time / time_step for your domain.
    md.timestepping.start_time = 0
    md.timestepping.final_time = 20    # years
    md.timestepping.time_step  = 0.05  # years

    print(f"-- Assigning cluster and updating settings...")
    md.miscellaneous.name = 'AIS3_relaxed'
    md.cluster = cluster
    # BUGFIX: same pattern found and fixed in ssa_inverted_solve -- waitonlock=0 disables the
    # blocking wait, but the "if save" branch below calls solve() with load_only=True, which
    # never submits (pyissm/model/execute.py:1078-1082 unconditional early return); it only
    # loads results from an already-finished prior run. The correct load_only=False call
    # already exists in the "else" branch below, just gated behind save=False -- since save is
    # True globally in this script, that branch was unreachable and this step has likely never
    # actually completed. Fixed to the single-call synchronous pattern used in
    # ssa_inverted_solve: load_only=False submits, waitonlock>0 blocks internally polling for
    # the lock file, then auto-loads in the same call. 24h budget for a 400-timestep transient
    # (20yr / 0.05yr step) -- generous given a single forward solve took ~3-5min.
    md.settings.waitonlock = 1440  # minutes
    # Also missing from this step (present in every other step in this pipeline, including the
    # now-fixed ssa_inverted_solve): the tighter default 1e-6 residue threshold caused a
    # marginal-failure crash there ("Recovery solver failed") on the very first linear solve;
    # a 400-timestep transient has far more exposure to that same marginal-residual failure.
    md.settings.solver_residue_threshold = 1e-3

    if save:
        print(f"-- Submitting and waiting on transient relaxation...")
        md = pyissm.model.execute.solve(md, 'Transient', load_only = False, runtime_name = False)

        if diagnostics:
            dH = md.results.TransientSolution.Thickness[-1] - md.geometry.thickness
            print(f"\nRELAXATION DIAGNOSTICS:")
            print(f"   Max |dH| over relaxation: {np.nanmax(np.abs(dH)):.2f} m")
            print(f"   Mean |dH| over relaxation: {np.nanmean(np.abs(dH)):.2f} m")

        print(f"\nSaving relaxed model to {model_dir}/AIS3_relaxed.nc")
        pyissm.model.io.save_model(md, f'{model_dir}/AIS3_relaxed.nc')

    else:
        print(f"-- Submitting transient relaxation...")
        md = pyissm.model.execute.solve(md, 'Transient', load_only = False, runtime_name = False)


## ==================================================================================
## POST-INVERSION EXTENSIONS (new, 2026-08) -- see docs/inversion_worklog.md and
## /home/120/jh7060/.claude/plans/cuddly-finding-creek.md for the full investigation.
##
## Standard practice after a friction inversion: higher-order thermal spin-up (SSA has
## no vertical shear physics, so temperature/rheology can't be solved self-consistently
## -- ais_0.1_param.py's surface-temperature-as-proxy approach is a known, flagged
## caveat), a friction re-inversion under that higher-order physics (SSA-tuned friction
## isn't valid once vertical shear resistance is added), ocean melt-rate calibration, a
## short post-inversion relaxation, and a historical run tuned against observed dH/dt.
##
## Stage 1 (ho_thermal_steadystate) is implemented and ready to test. Stages 2-5 are
## scaffolds: correct model loading / solver setup / save-submit structure, each with an
## explicit TODO marking the science decision that still needs iteration. Do not treat
## their output as validated the way AIS3_inverted.nc / AIS3_relaxed.nc are once stage 1
## has actually been run and checked.
## ==================================================================================

## ------------------------------------
## Stage 1: Higher-order (HO) velocity + single-shot thermal solve
## ------------------------------------
# Solves HO velocity once (frozen), then a single non-coupled thermal solve against that
# frozen field -- replacing ais_0.1_param.py's surface-temperature-as-proxy rheology_B
# with a real depth-resolved one. Originally attempted as MOLHO + a coupled
# SteadystateSolution Picard loop (velocity<->thermal iterated to convergence); MOLHO's
# reduced basal+shear velocity representation and the coupled loop's slow/unstable
# convergence on fast, warm-bedded basins (see PIG/Thwaites small-region test) both proved
# unworkable. Switched to full HO (matches Felicity's actual validated Thermal step,
# runme.m:772-836) and the decoupled solve-once structure instead. See the isenthalpy=0
# comment below for the other major deviation from the original plan.
if 'ho_thermal_steadystate' in steps:

    print("-------------------------------------------------------------")
    print(f" HIGHER-ORDER (HO) VELOCITY + SINGLE-SHOT THERMAL SOLVE"      )
    print("-------------------------------------------------------------")

    print(f"-- Loading inverted model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_inverted.nc')

    # BUGFIX (found via the PIG/Thwaites small-region test): initialization.waterfraction
    # and .watercolumn both default to a bare scalar NaN (pyissm/model/classes/
    # initialization.py:85,89) -- same NaN-default-doesn't-survive-an-operation pattern hit
    # repeatedly earlier in this pipeline (masstransport.spcthickness,
    # basalforcings.*_melting_rate). Model.extrude() calls mesh._project_3d() on these
    # fields to replicate them across layers (initialization.py:142-143), but a bare scalar
    # can't be broadcast correctly there -- it comes out still shape (1,) instead of
    # (numberofvertices3d,), tripping the post-extrude consistency check. Zero (no
    # subglacial water) is the standard placeholder absent real hydrology forcing, same
    # status as the SMB/melt placeholders in ssa_relaxation.
    md.initialization.waterfraction = np.zeros(md.mesh.numberofvertices)
    md.initialization.watercolumn = np.zeros(md.mesh.numberofvertices)

    # BUGFIX (found via the PIG/Thwaites small-region test): same NaN-default gap as
    # ssa_relaxation hit -- basalforcings.{groundedice,floatingice}_melting_rate default to
    # bare scalar NaN and were never exercised on this model before (AIS3_inverted.nc only
    # ever went through a Stressbalance solve). This is a marshalling-time crash
    # ("FetchDataToInput ... not found in binary file"), not caught by the Python
    # consistency check, so it only surfaces once the job actually submits. Zero basal melt
    # is the same placeholder used in ssa_relaxation, pending melt_gamma_tuning.
    md.basalforcings.groundedice_melting_rate = np.zeros(md.mesh.numberofvertices)
    md.basalforcings.floatingice_melting_rate = np.zeros(md.mesh.numberofvertices)

    print('-- Removing icebergs from ice levelset...')
    md.mask.ice_levelset = pyissm.model.param.kill_icebergs(md)

    print(f"-- Extruding mesh (15 layers)...")
    md = md.extrude(num_layers = 15, extrusion_exponent = 1.3)

    print(f"-- Setting flow equation to HO...")
    # SWITCHED from MOLHO to full HO -- matches Felicity's actual validated Thermal step
    # (runme.m:800, `setflowequation(md, 'HO', 'all')`) exactly. The PIG/Thwaites
    # small-region test found MOLHO's reduced basal+shear velocity representation,
    # reconstructed into a full 3D field to drive thermal advection, produced an
    # oscillating/ill-conditioned thermal solve regardless of mesh resolution,
    # stabilization scheme, or residue threshold; full HO (independent velocity DOF at
    # every layer, no reconstruction needed) converged far more cleanly. No MOLHO-specific
    # BC split (set_molho_bc) needed for plain HO.
    md = pyissm.model.param.set_flow_equation(md, HO = 'all')

    print(f"-- Priming a depth-varying initial temperature profile...")
    # ROOT CAUSE found via the PIG/Thwaites small-region test: initialization._extrude()
    # calls mesh._project_3d(..., type='node') with the default layer=0, which REPLICATES
    # the 2D surface air temperature identically at every one of the 15 vertical layers
    # (pyissm/model/mesh.py:2607-2609, layer==0 branch). Real ice columns warm
    # substantially toward the bed (geothermal flux + strain heating), often approaching
    # pressure melting -- starting every layer at cold surface temperature forces the
    # nonlinear solver to build the entire vertical thermal structure from a flat,
    # far-from-equilibrium guess. Priming a linear profile from surface temp (top) to
    # just-below-pressure-melting (bed) is standard ice-sheet thermal-spinup practice.
    _bed3d = np.asarray(md.geometry.bed).ravel()
    _surf3d = np.asarray(md.geometry.surface).ravel()
    _z3d = np.asarray(md.mesh.z).ravel()
    _thickness3d = np.maximum(_surf3d - _bed3d, 1.0)
    _depth_frac = np.clip((_surf3d - _z3d) / _thickness3d, 0.0, 1.0)  # 0 at surface, 1 at bed
    _pressure = md.materials.rho_ice * md.constants.g * np.maximum(_surf3d - _z3d, 0.0)
    _Tpmp = md.materials.meltingpoint - md.materials.beta * _pressure
    _basal_target = np.minimum(_Tpmp, 273.15) - 1.0
    _surf_temp3d = np.asarray(md.initialization.temperature).ravel()
    md.initialization.temperature = _surf_temp3d + _depth_frac * (_basal_target - _surf_temp3d)
    md.initialization.temperature = np.clip(md.initialization.temperature, 220.0, 273.15)

    # Felicity's stabilization trick (runme.m:823-824): pin non-ice vertices to a fixed
    # temperature -- non-ice extruded columns are geometrically degenerate (near-zero real
    # ice thickness there), so their thermal equation is ill-posed without a Dirichlet
    # constraint. CONFIRMED NECESSARY empirically: removing it let the solve finish
    # "cleanly" but produced min temperature -8,399,632 K. Also initializing temperature
    # at those same nodes to match the pin target, so the constraint starts consistent
    # with the initial guess rather than jumping to it (the mismatch was the likely cause
    # of an early large first-solve residual in testing).
    _non_ice = np.asarray(md.mask.ice_levelset).ravel() > 0
    _temp = np.asarray(md.initialization.temperature).ravel().copy()
    _temp[_non_ice] = 250.0
    md.initialization.temperature = _temp

    md.timestepping.time_step = 0
    md.inversion.iscontrol = 0
    md.verbose.solution = 1

    print(f"-- Assigning cluster and updating settings...")
    # BUGFIX: the shared `cluster` object (190GB/normal queue) is correctly tuned for
    # this pipeline's 2D SSA problems, but the full-continental run crashed here with
    # Exit Status 137 (SIGKILL, OOM) at 180.8GB used / 190GB requested -- a 15-layer
    # extruded HO mesh (~23.8M 3D nodes, full independent velocity DOF per layer, unlike
    # MOLHO's reduced basal+shear representation) needs far more memory than the 2D
    # problems this cluster config was tuned for. Using a local override (hugemem queue,
    # ~2900GB/node) rather than changing the shared object other steps rely on.
    md.cluster = pyissm.model.classes.cluster.gadi()
    md.cluster.codepath = cluster.codepath
    md.cluster.executionpath = cluster.executionpath
    md.cluster.storage = cluster.storage
    md.cluster.moduleuse = cluster.moduleuse
    md.cluster.moduleload = cluster.moduleload
    md.cluster.login = cluster.login
    md.cluster.project = cluster.project
    md.cluster.queue = 'hugemem'
    md.cluster.np = 48
    # BUGFIX: 2900GB exceeded hugemem's actual per-node cap -- PBS rejected the qsub
    # outright ("requested more memory per node (2.83TB) than the nodes in queue hugemem
    # can provide"), and pyissm's solve() didn't surface that failure, so the launcher sat
    # forever "waiting for lock file" on a job that was never created. Confirmed via direct
    # qsub testing that 1470-1500GB is accepted; using 1450GB for headroom below whatever
    # the exact ceiling is.
    md.cluster.memory = 1450
    md.cluster.time = 60 * 48
    md.settings.solver_residue_threshold = 1e-3

    # Step 1: solve HO velocity ONCE, then freeze it -- mirrors Felicity's structure
    # exactly (solve HO, save, load, solve thermal against the frozen field), NOT a
    # coupled SteadystateSolution Picard loop. The coupled loop was tried first and made
    # every attempt converge extremely slowly (strong two-way velocity<->temperature
    # feedback on fast, warm-bedded basins) before failing outright; the decoupled
    # structure sidesteps that feedback entirely. maxiter=100 (not Felicity's maxiter=5)
    # after testing showed 5 was too rough for our SSA-inverted friction field's known
    # residual noise -- an under-converged velocity here destabilized the thermal solve.
    print(f"-- Solving HO stress balance (frozen velocity for the thermal solve)...")
    md.stressbalance.maxiter = 100
    md.miscellaneous.name = 'AIS3_thermal_steadystate_velocity'
    md.settings.waitonlock = 1440  # minutes
    md = pyissm.model.execute.solve(md, 'stressbalance', load_only = False, runtime_name = False)

    if diagnostics:
        vel_check = np.asarray(md.results.StressbalanceSolution.Vel).ravel()
        print(f"   velocity solve done; max Vel = {np.nanmax(vel_check):.1f} m/yr")

    md.initialization.vx = md.results.StressbalanceSolution.Vx
    md.initialization.vy = md.results.StressbalanceSolution.Vy
    md.initialization.vz = md.results.StressbalanceSolution.Vz
    md.initialization.vel = md.results.StressbalanceSolution.Vel
    md.initialization.pressure = md.results.StressbalanceSolution.Pressure

    # Step 2: single (non-coupled) thermal solve against that frozen velocity field.
    print(f"-- Configuring and solving single (non-coupled) thermal solve...")
    # isenthalpy=0, NOT Felicity's isenthalpy=1: every attempt with the enthalpy (phase-
    # change) formulation failed -- residue either diverged outright or oscillated after
    # nearly clearing the threshold (0.10 vs 0.1), across every combination of mesh
    # resolution, HO vs MOLHO, stabilization scheme, residue threshold, and penalty_lock
    # tried. The plain temperature formulation converged cleanly on the first attempt
    # after switching. Known caveat: without enthalpy, temperature isn't capped at the
    # pressure-melting point -- ~2% of nodes came out slightly above it in testing (up to
    # +5.5K), fixed by the post-solve clip below rather than by the (much stiffer)
    # phase-change formulation.
    md.thermal.isenthalpy = 0
    md.thermal.maxiter = 100
    md.thermal.reltol = 0.05
    md.miscellaneous.name = 'AIS3_thermal_steadystate_thermal'
    md.settings.waitonlock = 1440  # minutes
    md = pyissm.model.execute.solve(md, 'thermal', load_only = False, runtime_name = False)

    # Post-solve cleanup, found necessary via the full continental run's own diagnostics
    # (not caught by the PIG/Thwaites small-region test): 7.2% of 2D columns came back
    # with catastrophically wrong temperature (<200K, many far below 0K), but 99.87% of
    # those (114,659 of 114,802) are NON-ICE columns -- the ones meant to be held at 250K
    # by the spctemperature pin. ISSM's spc constraints are penalty-based, not exact
    # elimination; the penalty evidently doesn't dominate strongly enough for a large
    # fraction of the ~114K scattered non-ice inclusions (rock outcrops, nunataks) spread
    # across the full continent, even though it held reliably for the much smaller/more
    # homogeneous non-ice population within the single PIG/Thwaites drainage basin. Since
    # non-ice temperature is scientifically meaningless anyway (no real ice column
    # exists there), forcibly overwriting it in Python is more robust than relying on the
    # solver's constraint to hold. Only 143 genuine ICE-covered columns (140 grounded, 3
    # floating -- 0.009% of the domain) were actually bad; velocity there is unremarkable
    # (mean 111.8 m/yr, below the 159.3 m/yr average for good grounded columns), ruling
    # out the fast-flow-instability mechanism suspected from PIG/Thwaites for this
    # residual population -- a floor clip is a defensible patch at this tiny scale.
    # Floor set to 200K, not 220K: diagnostics on the actual run showed nodes<200K
    # (1,606,647) and nodes<100K (1,605,850) are almost the same count (~800 apart) -- the
    # bad population is overwhelmingly catastrophic (deep negative, not gently cold), so a
    # 220K floor was needlessly warming genuine extreme-cold locations too. Real Antarctic
    # interior annual-mean temperatures (Dome A ~214.7K, Vostok ~217.9K) sit comfortably
    # above 200K, so this floor bounds true garbage without touching legitimate extremes.
    _T = np.asarray(md.results.ThermalSolution.Temperature).ravel()
    _non_ice_final = np.asarray(md.mask.ice_levelset).ravel() > 0
    _T[_non_ice_final] = 250.0
    _T = np.clip(_T, 200.0, 273.15)
    md.initialization.temperature = _T

    if diagnostics:
        T = md.initialization.temperature
        print(f"\nTHERMAL STEADY-STATE DIAGNOSTICS:")
        print(f"   Min temperature: {np.nanmin(T):.2f} K")
        print(f"   Max temperature: {np.nanmax(T):.2f} K")
        print(f"   Mean temperature: {np.nanmean(T):.2f} K")

    print(f"-- Recomputing rheology_B from the depth-resolved temperature...")
    # FIX (2026-10-02, worklog 5c): this used to overwrite B everywhere, losing the inverted shelf
    # rheology, and left HO's soft basal ice ~9% too fast. Keep the temperature-based vertical
    # profile but rescale each column to the input model's B (grounded: cuffey of RACMO surface T;
    # floating: inverted shelf B) with the D2 weighting.
    _nvb = int(md.mesh.numberofvertices2d)
    _B_ref_2d = np.asarray(md.materials.rheology_B, dtype=float).ravel()[:_nvb].copy()
    md.materials.rheology_B = pyissm.tools.materials.cuffey(md.initialization.temperature)
    rescale_rheology_B_d2(md, _B_ref_2d)

    if save:
        print(f"\nSaving thermal steady-state model to {model_dir}/AIS3_thermal_steadystate.nc")
        pyissm.model.io.save_model(md, f'{model_dir}/AIS3_thermal_steadystate.nc')


## ------------------------------------
## Stage 2 (SCAFFOLD): Higher-order friction re-inversion
## ------------------------------------
# SSA-tuned friction (from ssa_friction_inv_reg_lcurve) isn't physically valid once HO
# adds vertical-shear resistance to the force balance -- the friction coefficient has to
# absorb a different share of the driving stress. Warm-start from the SSA-inverted C
# (same warm-start pattern validated for every mesh/geometry change this session) rather
# than cold-starting from C_init, and reuse the existing sensitivity-sweep infrastructure,
# which is confirmed to just call a generic Stressbalance solve (respects whatever flow
# equation is already set on md, not SSA-hardcoded) -- but this combination (HO +
# m1qn3 inversion via parameter_sensitivity) has not been tested. Verify on the same small
# test region as stage 1 before trusting continent-wide.
if 'ho_friction_inv' in steps:

    print("-------------------------------------------------------------")
    print(f" HIGHER-ORDER (HO) FRICTION RE-INVERSION"                  )
    print("-------------------------------------------------------------")

    # Chunked warm-restart: the first full-continental attempt (96 cores/24h) made real
    # progress -- m1qn3 cost dropped 3.01e7 -> 3.21e6 (89%) over 12 iterations -- but was
    # killed by NCI's walltime cap mid-iteration-13 with NO checkpoint saved (solve() only
    # writes results after the mpiexec process returns normally; ISSM's m1qn3 loop has no
    # built-in mid-run checkpoint). All 12 iterations of progress were lost. Fix: cap each
    # job's iteration budget well within the 24h wall clock (~2h/iteration observed, so
    # maxsteps=8 -> ~16h with ~8h margin) and have each run resume from its own prior
    # partial output if one exists, so repeated 24h submissions accumulate progress instead
    # of re-doing it. Cost: m1qn3's internal quasi-Newton curvature estimate is NOT
    # preserved across restarts (ISSM has no mechanism to serialize it), so each chunk
    # starts a fresh approximation -- a real but unavoidable overhead of this workaround.
    resume_path = f'{model_dir}/AIS3_ho_friction_inv.nc'
    resuming = os.path.exists(resume_path)
    if resuming:
        print(f"-- Resuming from partial HO friction inversion ({resume_path})...")
        md = pyissm.model.io.load_model(resume_path)
    else:
        print(f"-- Loading thermal steady-state model (no partial inversion found -- fresh start)...")
        md = pyissm.model.io.load_model(f'{model_dir}/AIS3_thermal_steadystate.nc')

    # Warm start is ALREADY carried through, not a separate step: AIS3_inverted.nc has the
    # correctly SSA-solved FrictionCoefficient, ho_thermal_steadystate extrudes it, and
    # Model.extrude() projects every existing 2D field (including friction, via
    # md.friction._extrude(md), confirmed in pyISSM/model/Model.py) onto the new 3D mesh
    # automatically -- so md.friction.coefficient here is already the warm-started field,
    # just replicated up every vertical column rather than defined only at the base.
    fric_control, fric_field, fric_min, fric_max = friction_law_info(md)

    if resuming:
        # BUGFIX (found after chunk 2 silently re-ran chunk 1's exact trajectory --
        # iteration 1's cost matched chunk 1's iteration 1 to 4 significant figures,
        # 3.0065e7 both times): save_model()/load_model() round-trips md.friction.<field>
        # unchanged from whatever it was BEFORE the inversion -- the optimized value only
        # ever lives in md.results.StressbalanceSolution.<fric_control> (same convention
        # ssa_inverted_solve already handles explicitly when grafting a completed
        # inversion elsewhere in this file). Loading a checkpoint without this copy silently
        # restarts from the pre-chunk-1 field every time, burning a full chunk's compute
        # for zero progress.
        print(f"-- Copying the resumed chunk's optimized {fric_control} into the live friction field...")
        _resumed = np.asarray(getattr(md.results.StressbalanceSolution, fric_control)).ravel()
        setattr(md.friction, fric_field, _resumed)

    print(f"-- Restricting friction control to base-layer vertices...")
    # Friction is a basal boundary condition -- only vertexonbase vertices are physically
    # meaningful control points. Pin every non-base vertex's bounds to its current
    # (replicated) value so m1qn3 doesn't spend gradient steps on physically meaningless
    # upper-layer copies of the same nominal field. vertexonbase / numberofvertices2d are
    # both set by Model.extrude() (pyISSM/model/Model.py:819,832).
    nv3d = md.mesh.numberofvertices
    on_base = np.asarray(md.mesh.vertexonbase).astype(bool).ravel()
    print(f"   {int(on_base.sum())} of {nv3d} vertices are on the base layer "
          f"(expect == numberofvertices2d = {md.mesh.numberofvertices2d})")

    _fld = getattr(md.friction, fric_field).astype(float)
    md.inversion = pyissm.model.classes.inversion.m1qn3(md.inversion)
    md.inversion.iscontrol = 1
    md.inversion.control_parameters = [fric_control]
    md.inversion.min_parameters = np.where(on_base, fric_min, _fld)
    md.inversion.max_parameters = np.where(on_base, fric_max, _fld)
    # Per-chunk budget, not the full convergence target -- see the resume/checkpoint note
    # above. Reduced from 8 to 5 (2026-08-30, alongside the restol/maxiter fix just above):
    # chunk 4 was killed at the 24h cap while stuck in a single non-converging nonlinear
    # solve, and now that stressbalance.maxiter is raised to 300, an individual iteration
    # that genuinely needs more nonlinear steps to converge will legitimately take longer
    # than the old ~2h/iteration average -- 5 iterations leaves more margin against that
    # than 8 did. gttol is still the real target: if a chunk reaches it before exhausting
    # maxsteps, m1qn3 stops early and that's the converged answer; otherwise the next
    # submission resumes and keeps going.
    md.inversion.maxsteps = 5
    md.inversion.maxiter = 5
    md.inversion.gttol = friction_inv_gttol
    # FIX (2026-09-02, after chunk 4 failed a THIRD time at the exact same point -- iteration
    # 2's post-restart step, this time exceeding even a raised maxiter=300 without converging,
    # ~2284 SU burned with zero checkpoint saved): dfmin_frac (pyissm's m1qn3 class,
    # inversion.py:306, "expected reduction of cost function during the first step") was never
    # set here, silently defaulting to 1.0 -- i.e. m1qn3 calibrates its very first step
    # assuming it can cut cost by 100%, producing an oversized step. Every chunk restart loses
    # m1qn3's curvature estimate (no serialization mechanism across resubmissions), so this
    # exact miscalibration recurs at EVERY chunk boundary -- consistent with chunks 1 and 3
    # both seeing large iteration-2 cost spikes (12-19x) that happened to recover, and chunk
    # 4 (three separate attempts, different restol/maxiter each time) landing somewhere the
    # forward nonlinear solve genuinely can't converge from. Both prior chunk-4 fixes
    # (restol=0.001, then maxiter=300) only gave the solver more room to fail slowly and both
    # failed -- this instead targets the actual mechanism: a much more conservative expected
    # first-step reduction, so the post-restart step is properly scaled rather than
    # overshooting.
    md.inversion.dfmin_frac = 0.3

    print(f"-- Assigning cluster and updating settings...")
    md.miscellaneous.name = 'AIS3_ho_friction_inv'
    # BUGFIX: same submission-never-happens pattern found and fixed in ssa_inverted_solve,
    # ssa_relaxation, and ho_thermal_steadystate -- waitonlock=0 + load_only=True in the
    # "if save" branch never submits (pyissm/model/execute.py:1078-1082 unconditional
    # early return), it only loads results from an already-finished prior run. Fixed to
    # the same synchronous submit-and-wait pattern used everywhere else in this pipeline.
    # Also applying the hugemem fix proactively (found necessary for ho_thermal_steadystate's
    # plain HO stress balance solve at this same 23.8M-node scale, which OOM-killed at
    # 190GB/normal-queue) -- an m1qn3 inversion adds adjoint/gradient computation on top of
    # the forward solve, so it will need at least as much memory, likely more.
    md.cluster = pyissm.model.classes.cluster.gadi()
    md.cluster.codepath = cluster.codepath
    md.cluster.executionpath = cluster.executionpath
    md.cluster.storage = cluster.storage
    md.cluster.moduleuse = cluster.moduleuse
    md.cluster.moduleload = cluster.moduleload
    md.cluster.login = cluster.login
    md.cluster.project = cluster.project
    # TRIED and REVERTED (2026-08-27): normal queue at 768 cores/3072GB (16 nodes) to
    # dodge hugemem's queue congestion -- OOM'd within 2 minutes (SIGKILL, 2.8TB used of
    # 3.0TB requested; job 177583055). Confirmed via direct qsub testing that this is a
    # dead end on `normal`, not just under-provisioned: (a) memory need is NOT flat with
    # rank count -- it rose from 1.39-1.53TB@96 ranks (hugemem) to >2.8TB@768 ranks
    # (normal), consistent with docs/inversion_worklog.md §8's per-rank-overhead finding;
    # (b) Gadi's PBS ties memory strictly to a fixed ncpus/48-derived node count on
    # `normal` -- a direct qsub test requesting ncpus=768/mem=6144GB (i.e. "same core
    # count, more memory-only nodes") was rejected outright ("384.0GB per node exceeds
    # what normal can provide"), so you cannot decouple node count from core count here.
    # Net: getting more memory on `normal` requires more ranks, but more ranks need even
    # more total memory -- a losing spiral, since `normal`'s 192GB/node ceiling is ~7.5x
    # below hugemem's ~1450GB/node. hugemem's small rank count (96) avoids the
    # rank-overhead growth entirely and comfortably fits the real ~1.4-1.5TB need in its
    # 2900GB budget -- back to hugemem; the queue-wait is the lesser problem.
    md.cluster.queue = 'hugemem'
    md.cluster.np = 96
    md.cluster.memory = 1450 * 2
    md.cluster.time = 60 * 24
    md.settings.waitonlock = 1440  # minutes

    print(f"-- Setting-up cost function coefficients/masks...")
    # Start from the validated SSA values (cf101=10/cf103=100, grounded+observed mask,
    # grounding-line-excluded 501 mask) -- same physical misfit/regularisation this project
    # has used throughout, just re-evaluated under HO's own velocity field. cf501 is kept
    # at the SSA-chosen 0.0001 as a starting point; HO's different force balance could
    # shift the misfit-vs-regularisation tradeoff, so treat this as a prior, not a final
    # value -- worth a small re-sweep (mirroring ssa_friction_inv_reg_lcurve's methodology)
    # once this converges once and a baseline RMSE is in hand.
    # BUGFIX (found via the PIG/Thwaites small-region test): cost functions 101/103 are
    # 'SurfaceAbsVelMisfit'/'SurfaceLogVelMisfit' (pyissm/model/inversions.py:13-14) --
    # velocity misfit against satellite-observed SURFACE speed, evaluated at surface
    # vertices in a 3D model, not basal ones. This scaffold reused on_base (correct for
    # the friction control's own bounds, since friction is a basal parameter) for the
    # cost-function weighting mask too, which put nonzero coefficients at vertices where
    # the misfit is never evaluated -- confirmed by the test showing contributions of
    # exactly 0 for both 101 and 103 in the printed cost table (m1qn3 was optimizing pure
    # regularisation smoothness, never actually fitting observed velocity at all). The 501
    # regularisation term (DragCoefficientAbsGradient) genuinely is a basal-quantity
    # gradient, so its mask correctly stays on_base.
    on_surface = np.asarray(md.mesh.vertexonsurface).astype(bool).ravel()
    vo = np.asarray(md.inversion.vel_obs).ravel()
    ol = np.asarray(md.mask.ocean_levelset).ravel()
    il = np.asarray(md.mask.ice_levelset).ravel()
    mask = (vo > 0) & (ol >= 0) & on_surface
    grounded_mask = (ol >= 0) & on_base
    _elx = np.asarray(md.mesh.elements).astype(int) - 1
    _float_v = ol < 0
    _touch_f = _float_v[_elx].any(axis = 1)
    _gladj = np.zeros(nv3d, dtype = bool)
    _gladj[_elx[_touch_f].ravel()] = True
    reg_mask = grounded_mask & ~_gladj

    cf = np.zeros((nv3d, 3))
    cf[mask, 0] = friction_cf101
    cf[mask, 1] = friction_cf103
    cf[reg_mask, 2] = 0.0001
    md.inversion.cost_functions = [101, 103, 501]
    md.inversion.cost_functions_coefficients = cf

    md.transient = pyissm.model.classes.transient.deactivate_all(md.transient)
    # BUGFIX (2026-08-30, after chunk 4 burned its full 24h budget stuck in the nonlinear
    # solve, hitting "maximum number of nonlinear iterations (100) exceeded" 3x without
    # recovering, zero checkpoint saved). This step never set stressbalance.maxiter, so it
    # silently used ISSM's implicit default of 100 -- exactly the number in the "(100)
    # exceeded" messages. Explicitly raised to 300 so a genuinely-converging-but-slow
    # nonlinear solve has room to actually finish rather than being truncated mid-Newton.
    #
    # REVERTED 2026-08-30, then RE-REVERTED 2026-08-31: also tried tightening restol
    # 0.01->0.001 at the same time, following the exact fix this project's own SSA-era
    # p=q=1 friction inversion work used for a superficially similar symptom
    # (docs/inversion_worklog.md, ais_0.1_ssa_friction_inv notebook: restol=0.01 was "too
    # loose", letting the nonlinear solve settle into different Newton states for identical
    # C and corrupting m1qn3's cost/gradient signal). That precedent was validated on a
    # ~1.6M-vertex 2D SSA mesh; this is a 23.8M-node 3D HO mesh where the linear solve is
    # already ~92% of total runtime (confirmed in earlier chunks' own timing breakdowns) --
    # a 10x tighter tolerance costs far more here per extra Newton iteration. Symptom
    # confirmed the concern directly: with restol=0.001, the retry's iteration 2 ran 21+
    # hours without finishing (vs. the pre-fix chunks' spikes recovering within a handful
    # of iterations inside budget) and was killed with nothing saved -- worse than the
    # original failure this was meant to fix. The original chunk-4 failure is equally
    # explained by simply "needed more than 100 iterations" (fixed by maxiter alone) as by
    # "was converging to a corrupted state" (the SSA-era mechanism) -- no direct evidence
    # here it was the latter. Reverted restol to 0.01; keeping maxiter=300, which is the
    # uncontroversial part of the original fix (pure headroom, no added per-iteration cost).
    md.stressbalance.restol = 0.01
    md.stressbalance.maxiter = 300
    md.stressbalance.reltol = 0.1
    md.stressbalance.abstol = np.nan
    md.settings.solver_residue_threshold = 1e-3

    if save:
        print(f"-- Submitting and waiting on HO friction inversion...")
        md = pyissm.model.execute.solve(md, 'Stressbalance', load_only = False, runtime_name = False)

        if diagnostics:
            vel = np.asarray(md.results.StressbalanceSolution.Vel).ravel()
            # Surface-vs-surface, matching the cost function's own evaluation location and
            # the validated PIG/Thwaites methodology (base-vs-surface differs slightly due
            # to real HO vertical shear, confirmed via verify_rmse_data.py this session).
            gr = (il < 0) & (ol > 0) & on_surface
            print(f"\nHO FRICTION INVERSION DIAGNOSTICS:")
            print(f"   Grounded (surface) RMSE: {np.sqrt(np.nanmean((vel[gr]-vo[gr])**2)):.2f} m/yr")

        print(f"\nSaving to {model_dir}/AIS3_ho_friction_inv.nc")
        pyissm.model.io.save_model(md, f'{model_dir}/AIS3_ho_friction_inv.nc')
    else:
        print(f"-- Submitting HO friction inversion...")
        md = pyissm.model.execute.solve(md, 'Stressbalance', load_only = False, runtime_name = False)


## ------------------------------------
## Stage 3: Ocean basal melt -- apply the validated calibration
## ------------------------------------
# Builds AIS3_melt_gamma_tuning.nc (ho_relaxation's input) from the validated ISMIP6
# quadratic-local melt calibration: gamma_0 = 300 m/yr with per-basin refit deltaT_basin,
# official IMBIE2 basins, Zhou thermal-forcing climatology (worklog 4a-4c). No solve: the
# melt parameterisation is evaluated inside the downstream transients.
#
# The calibration SEARCH is not rerun here. It is a multi-round chain of standalone scripts
# (melt_ismip7_calibration.py -> melt_deltaT_sensitivity_test.py -> melt_deltaT_basin_refit.py
# -> melt_deltaT_refit_recalibrate.py; state in models/deltaT_refit_state.json), and this
# step hard-codes its result. The per-vertex RMSE-vs-ITS_LIVE gamma_0 sweep this step used to
# run was removed: that metric is minimised by turning melt off almost everywhere (worklog 4b).
#
# Also restores real thickness where ssa_inverted_solve's 100 m floor is still baked into the
# geometry (worklog 4i; previously restore_floored_thickness.py, run after the fact).
#
# Friction: md.friction.C is kept as loaded from AIS3_ho_friction_inv.nc, which is the field
# chunk 3 STARTED from (chunk 2's output), not results.StressbalanceSolution.FrictionC (worklog
# 5c). This reproduces the file the current HO runs used; decide the friction source once the
# 5c stress-balance tests are in.
#
# Refuses to overwrite an existing output: archive it first (mv -n) or set AIS3_MELT_TAG.
if 'melt_gamma_tuning' in steps:

    print("-------------------------------------------------------------")
    print(f" OCEAN BASAL-MELT CALIBRATION (VALIDATED: gamma_0=300, REFIT deltaT)")
    print("-------------------------------------------------------------")

    from scipy.interpolate import RegularGridInterpolator, NearestNDInterpolator

    ISMIP7_OCEAN = f'{site.ISMIP_DIR}/ISMIP7/AIS/parameterisations/ocean'
    BASIN_FILE = f'{ISMIP7_OCEAN}/imbie2/basin_numbers_ismip8km_v2.nc'
    ZHOU_TF_FILE = (f'{site.ISMIP_DIR}/ISMIP7/AIS/obs/ocean/climatology/'
                     'zhou_annual_06_nov/tf/v3/tf_AIS_obs_ocean_climatology_zhou_annual_06_nov_v3_1972-2024.nc')
    TIME_SENTINEL = 1e9  # ISSM timeseries convention for a constant (non-time-varying) field
    FLOOR_TOLERANCE = 0.5  # m, identifies vertices sitting at the 100 m thickness floor

    # Validated values: candidate g1 of melt_deltaT_basin_refit.py (converged round 5, run
    # AIS3_deltaT_refit_g1_r5), chosen by melt_deltaT_refit_recalibrate.py (J2 minimum; J1+J2
    # Monte Carlo 5th/50th/95th percentile all 300). delta_t[k] belongs to IMBIE2 basin k+1.
    MELT_GAMMA0 = 300.0
    MELT_DELTA_T = np.array([
        1.846780953928, 2.798224971871375, 2.256190194172076, 4.6025673763394686,
        8.762019817950312, 5.874472507400691, 3.7266944940527127, 0.8694375267133155,
        7.187221144505201, 12.257287349526834, 5.212055474978047, 4.872359182521575,
        2.31606753790678, 3.5290865182230666, 1.23810199931132, 2.250648089251672])

    out_path = f"{model_dir}/AIS3_melt_gamma_tuning{os.environ.get('AIS3_MELT_TAG', '')}.nc"
    if save and os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists -- archive it first (mv -n) or set AIS3_MELT_TAG")

    print(f"-- Loading HO friction-inverted model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_ho_friction_inv.nc')

    print(f"-- Restoring real thickness at the 100 m floor (from AIS3_param.nc)...")
    md_param = pyissm.model.io.load_model(f'{model_dir}/AIS3_param.nc')
    # Nearest (x,y) lookup: AIS3_param.nc is the 2D mesh, and thickness is columnar.
    real_H = NearestNDInterpolator(
        np.column_stack([np.asarray(md_param.mesh.x).ravel(), np.asarray(md_param.mesh.y).ravel()]),
        np.asarray(md_param.geometry.thickness).ravel())(
        np.column_stack([np.asarray(md.mesh.x).ravel(), np.asarray(md.mesh.y).ravel()]))
    del md_param
    H = np.asarray(md.geometry.thickness, dtype=float).ravel().copy()
    floored = np.abs(H - 100.0) < FLOOR_TOLERANCE
    H[floored] = np.maximum(real_H[floored], 1.0)
    ri = float(md.materials.rho_ice)
    rw = float(md.materials.rho_water)
    ol = np.asarray(md.mask.ocean_levelset).ravel()
    bed = np.asarray(md.geometry.bed, dtype=float).ravel()
    base = np.asarray(md.geometry.base, dtype=float).ravel().copy()
    base[floored] = np.where(ol[floored] < 0, np.maximum(-H[floored] * ri / rw, bed[floored]), bed[floored])
    md.geometry.thickness = H
    md.geometry.base = base
    md.geometry.surface = np.where(floored, base + H, np.asarray(md.geometry.surface, dtype=float).ravel())
    print(f"   {int(floored.sum())} vertices ({100 * floored.mean():.2f}%) restored: "
          f"min {H[floored].min():.2f}, mean {H[floored].mean():.2f}, max {H[floored].max():.2f} m")
    sync_mesh_z(md)

    print(f"-- Configuring ISMIP6 basal melt parameterisation (IMBIE2 basins)...")
    md.basalforcings = pyissm.model.classes.basalforcings.ismip6(md.basalforcings)
    ds_basin = xr.open_dataset(BASIN_FILE)
    basin_grid = ds_basin['basinNumber'].values
    bxx, byy = np.meshgrid(ds_basin['x'].values, ds_basin['y'].values)
    num_basins = int(np.nanmax(basin_grid)) + 1
    assert num_basins == MELT_DELTA_T.size, f"{num_basins} basins vs {MELT_DELTA_T.size} delta_t values"
    # basin_id is per element: nearest basin at each 2D element centroid, replicated up the columns.
    elx = np.asarray(md.mesh.elements2d).astype(int) - 1
    vx2d = np.asarray(md.mesh.x2d).ravel()
    vy2d = np.asarray(md.mesh.y2d).ravel()
    ecx = vx2d[elx[:, :3]].mean(axis=1)
    ecy = vy2d[elx[:, :3]].mean(axis=1)
    basin_lookup = NearestNDInterpolator(np.column_stack([bxx.ravel(), byy.ravel()]), basin_grid.ravel())
    basin_id_2d = (basin_lookup(np.column_stack([ecx, ecy])) + 1).astype(float)
    md.basalforcings.basin_id = pyissm.model.mesh._project_3d(md, vector=basin_id_2d, type='element', layer=0)
    md.basalforcings.num_basins = num_basins
    md.basalforcings.islocal = 1
    md.basalforcings.gamma_0 = MELT_GAMMA0
    md.basalforcings.delta_t = MELT_DELTA_T.copy()

    print(f"-- Interpolating Zhou ocean thermal-forcing climatology onto the mesh...")
    ds_tf = xr.open_dataset(ZHOU_TF_FILE)
    tfx, tfy, tfz = ds_tf['x'].values, ds_tf['y'].values, ds_tf['z'].values
    tf_full = ds_tf['tf'].values  # (z, y, x)
    mesh_xy = np.column_stack([np.asarray(md.mesh.y).ravel(), np.asarray(md.mesh.x).ravel()])
    tf_list = []
    for k in range(tfz.size):
        vals = RegularGridInterpolator((tfy, tfx), tf_full[k], method='linear',
                                        bounds_error=False, fill_value=np.nan)(mesh_xy)
        tf_list.append(np.append(np.nan_to_num(vals, nan=0.0), TIME_SENTINEL).reshape(-1, 1))
    md.basalforcings.tf = tf_list
    md.basalforcings.tf_depths = tfz.copy()
    print(f"   {tfz.size} depth layers ({tfz.min():.0f} to {tfz.max():.0f} m)")

    # Forward-run settings the downstream transients inherit (they reset the rest themselves).
    md.inversion.iscontrol = 0
    md.masstransport.spcthickness = np.full(md.mesh.numberofvertices, np.nan)
    md.smb.mass_balance = np.zeros(md.mesh.numberofvertices)

    if save:
        print(f"Saving to {out_path}")
        pyissm.model.io.save_model(md, out_path)


## ------------------------------------
## Stage 4 (SCAFFOLD): Post-calibration relaxation (~1 year)
## ------------------------------------
# Same transient structure as ssa_relaxation above (deactivate_all then re-enable
# isstressbalance/ismasstransport/issmb/isgroundingline), but loading the stage 2/3
# output and with final_time set to ~1 year -- per the user's stated intent, this is
# meant only to damp diagnostic-to-prognostic shock after the HO re-inversion +
# melt-parameter change, NOT to do the historical spin-up itself (that's stage 5). Kept
# as a separate step from ssa_relaxation rather than overwriting it, so the working SSA
# baseline (AIS3_relaxed.nc) stays available for comparison.
if 'ho_relaxation' in steps:

    print("-------------------------------------------------------------")
    print(f" POST-CALIBRATION RELAXATION (~1 YEAR)"                       )
    print("-------------------------------------------------------------")

    print(f"-- Loading melt-calibrated model...")
    md = pyissm.model.io.load_model(f'{model_dir}/AIS3_melt_gamma_tuning.nc')

    # BUGFIX (2026-09-02, found via a real marshalling crash on first run):
    # "basalforcings.tf" is a list of per-depth-layer (nv+1, 1) arrays, built with real numpy
    # arrays wherever it's freshly constructed (melt_ismip7_calibration.py,
    # finalize_melt_calibration.py) -- but save_model/load_model's round-trip through
    # netCDF/HDF5 for this ragged list-of-matrices ("MatArray") field returns each entry as a
    # plain Python list instead, not preserved as ndarray. Marshalling's own scaling step
    # (`yts * data[i][-1, :]`) needs numpy elementwise multiply and crashes on a Python list
    # ("can't multiply sequence by non-int of type 'float'"). Never caught before because no
    # earlier step reloaded a model with `tf` already populated and then re-marshalled it for
    # a fresh solve -- this is the first one. Re-cast to real float arrays here, once, right
    # after loading.
    md.basalforcings.tf = [np.asarray(t, dtype=float) for t in md.basalforcings.tf]

    md.inversion.iscontrol = 0
    md.verbose.solution = 1

    md.transient = pyissm.model.classes.transient.deactivate_all(md.transient)
    md.transient.isstressbalance = 1
    md.transient.ismasstransport = 1
    md.transient.issmb = 1
    md.transient.isthermal = 0
    md.transient.isgroundingline = 1
    md.groundingline.migration = 'SubelementMigration'
    md.transient.requested_outputs = ['default', 'Vel', 'Thickness', 'Surface', 'Base', 'MaskOceanLevelset']

    md.timestepping.start_time = 0
    md.timestepping.final_time = 1     # years -- short shock-damping only, see note above
    md.timestepping.time_step  = 0.02  # years

    # FIX (2026-09-28, worklog 4y/4z): this relaxation previously ran with md.smb.mass_balance
    # = 0 inherited from the melt-tuning model, i.e. no snowfall on grounded ice. Force it with
    # a constant RACMO 1979-1994 mean -- the climate just before the historical run starts in
    # 1995. Ocean melt is the calibrated ismip6 config carried in AIS3_melt_gamma_tuning.nc.
    print(f"-- Relaxation forcing: basalforcings={type(md.basalforcings).__name__} "
          f"(gamma_0={getattr(md.basalforcings, 'gamma_0', None)}), RACMO 1979-1994 mean SMB...")
    md.smb = pyissm.model.classes.smb.default(md.smb)
    md.smb.mass_balance = racmo_mean_smb(md, 1979, 1994)
    sync_mesh_z(md)

    # FIX (2026-10-02, worklog 5c): the melt-tuned model still carries the thermal step's
    # unscaled B (built before the thermal-step fix above). Apply the D2 rescale against the HO
    # track's pre-thermal B (AIS3_inverted.nc); a no-op once the chain is rebuilt with the fix.
    print(f"-- Rescaling rheology_B (D2) to AIS3_inverted.nc's B...")
    _mdi = pyissm.model.io.load_model(f'{model_dir}/AIS3_inverted.nc')
    _nvb = int(md.mesh.numberofvertices2d)
    assert np.allclose(np.asarray(_mdi.mesh.x).ravel(), np.asarray(md.mesh.x).ravel()[:_nvb]), \
        'AIS3_inverted.nc mesh != HO base layer'
    rescale_rheology_B_d2(md, np.asarray(_mdi.materials.rheology_B, dtype=float).ravel())
    del _mdi

    print(f"-- Assigning cluster and updating settings...")
    md.miscellaneous.name = 'AIS3_ho_relaxed'
    # BUGFIX (2026-09-02, found before ever running this step): the shared default `cluster`
    # (48 cores/190GB/normal) is sized for the SSA track's much smaller mesh -- this step
    # still operates on the same ~23.8M-node HO mesh as ho_thermal_steadystate/ho_friction_inv
    # /melt_gamma_tuning, all of which needed the hugemem override after OOM'ing outright at
    # 190GB/normal. Applying the same validated config here rather than waiting to rediscover
    # the same failure.
    md.cluster = pyissm.model.classes.cluster.gadi()
    md.cluster.codepath = cluster.codepath
    md.cluster.executionpath = cluster.executionpath
    md.cluster.storage = cluster.storage
    md.cluster.moduleuse = cluster.moduleuse
    md.cluster.moduleload = cluster.moduleload
    md.cluster.login = cluster.login
    md.cluster.project = cluster.project
    md.cluster.queue = 'hugemem'
    md.cluster.np = 96
    md.cluster.memory = 1450 * 2
    md.cluster.time = 60 * 24
    # BUGFIX (2026-09-02, found before ever running this step -- same pattern already fixed
    # in ssa_inverted_solve/ssa_relaxation/ho_thermal_steadystate): waitonlock=0 disables the
    # blocking wait, but the "if save" branch called solve() with load_only=True, which never
    # submits (pyissm/model/execute.py:1078-1082 unconditional early return) -- it only loads
    # results from an already-finished prior run, which never existed for this step. Fixed to
    # the single synchronous submit-and-wait call used everywhere else in this pipeline.
    # 40h: the wait includes the inner job's hugemem queue time, not just its 24h run (worklog 4p).
    md.settings.waitonlock = 60 * 40  # minutes
    md.settings.solver_residue_threshold = 1e-3

    print(f"-- Submitting and waiting on post-calibration relaxation...")
    md = pyissm.model.execute.solve(md, 'Transient', load_only = False, runtime_name = False)

    if diagnostics:
        dH = md.results.TransientSolution[-1].Thickness - md.geometry.thickness
        print(f"\nRELAXATION DIAGNOSTICS:")
        print(f"   Max |dH| over relaxation: {np.nanmax(np.abs(dH)):.2f} m")
        print(f"   Mean |dH| over relaxation: {np.nanmean(np.abs(dH)):.2f} m")

    # FIX (2026-09-28, worklog 4y): without this the saved file keeps the pre-relaxation geometry.
    adopt_final_state(md)
    sync_mesh_z(md)

    print(f"\nSaving to {model_dir}/AIS3_ho_relaxed.nc")
    pyissm.model.io.save_model(md, f'{model_dir}/AIS3_ho_relaxed.nc')


## ------------------------------------
## Stage 5 (SCAFFOLD): Historical run tuned against observed dH/dt
## ------------------------------------
# Data caveat (state plainly, do not silently substitute): the best available dH/dt
# observational record on this system is MIPKIT's dhdt_cpom
# (/g/data/au88/ismip6/2300/forcings/ISMIP7/AIS/obs/mipkit/AntarcticaObsISMIP7-v1.2.nc),
# annual, 1993-2019 -- there is no dataset here reaching 2025. dhdt_smith in the same file
# is a single static ~2019 epoch, usable as an independent cross-check only. Run
# 1995-2019, not 1995-2025.
if 'historical_dhdt_tuning' in steps:

    print("-------------------------------------------------------------")
    print(f" HISTORICAL RUN (1995-2019) TUNED AGAINST OBSERVED dH/dt"     )
    print("-------------------------------------------------------------")

    # Chunked warm-restart (2026-09-18): the full 240-timestep (1995-2019 @ 0.1yr) transient
    # needs ~36h of compute at 96 cores (observed ~9 min/iteration reaching 160/240 before
    # being killed), but NCI hard-caps 96-cpu hugemem jobs at exactly 24h project-wide --
    # confirmed via direct qsub probe ("Maximum walltime for job requesting 96 CPUs in
    # hugemem queue is 24.0 hours"), a queue policy ceiling, not a walltime-setting issue.
    # Dropping to 48 cpus doubles the cap to 48h but also roughly doubles per-iteration time
    # (fewer ranks on the same 23.8M-node mesh), netting out no better. That first attempt
    # hit the 24h wall with ZERO checkpoint saved -- this step had no resume mechanism, unlike
    # ho_friction_inv's chunked m1qn3 inversion -- losing the full ~24h/6917 SU outright.
    # Fix: mirror ho_friction_inv's pattern, but chunked over wall-clock TIME rather than
    # m1qn3 ITERATIONS -- each submission advances md.timestepping by CHUNK_YEARS years,
    # saving/reloading the SAME AIS3_historical_1995_2019.nc file as both checkpoint and
    # final result (same convention ho_friction_inv uses for AIS3_ho_friction_inv.nc).
    # solve() only writes results after the mpiexec process returns normally (confirmed for
    # ho_friction_inv), so a walltime-killed chunk saves nothing and simply gets resubmitted
    # from the last successfully-completed chunk boundary -- worst-case loss is now ONE
    # chunk, not the full run.
    CHUNK_YEARS = 6.0  # 60 timesteps/chunk @ 0.1yr -- ~9h at the observed rate, comfortable
    # margin under the 24h/96-cpu cap (4 chunks total: 1995-2001-2007-2013-2019).
    FULL_START_TIME = 1995.0
    FULL_END_TIME = 2019.0  # bounded by dhdt_cpom coverage, see note below

    resume_path = f'{model_dir}/AIS3_historical_1995_2019{HIST_TAG}.nc'
    resuming = os.path.exists(resume_path)
    if resuming:
        print(f"-- Resuming historical transient from checkpoint ({resume_path})...")
        md = pyissm.model.io.load_model(resume_path)
        md.basalforcings.tf = [np.asarray(t, dtype=float) for t in md.basalforcings.tf]
        current_time = float(md.timestepping.final_time)
        print(f"   Checkpoint completed through t={current_time} (of {FULL_END_TIME})")
        if HIST_FRICTION == 'budd_nopins':
            assert type(md.friction).__name__ == 'default', f'checkpoint friction {type(md.friction).__name__}'
            assert not np.isfinite(np.asarray(md.stressbalance.spcvx, dtype=float)).any(), 'checkpoint has pins'
        if HIST_MELT:
            assert abs(float(md.basalforcings.gamma_0) - float(HIST_MELT[2:])) < 1e-6, f'checkpoint gamma_0 {md.basalforcings.gamma_0}'

        # Carry the last chunk's final geometry/grounding-line state forward as this chunk's
        # initial condition. ice_levelset is left untouched (calving isn't modelled here --
        # only isgroundingline/ocean_levelset evolves), and friction/rheology/forcing config
        # are unchanged since this is the same md object being resumed, not rebuilt.
        ts = md.results.TransientSolution
        last = ts[-1] if isinstance(ts, list) else ts
        # Defensive against the flattened-bare-object TransientSolution quirk found in
        # check_ho_relaxed.py -- shouldn't trigger for a 60-step chunk (only seen there for a
        # single-entry result), but cheap to guard against.
        nv3d_chk = md.mesh.numberofvertices
        def _last_step(field_name):
            arr = np.asarray(getattr(last, field_name)).ravel()
            return arr if arr.size == nv3d_chk else arr.reshape(-1, nv3d_chk)[-1]

        # BUGFIX (2026-09-22, found via chunk 2's real failure): trusting the raw carried-
        # forward Surface/Base output fields directly crashed chunk 2's pre-solve consistency
        # check with "Model consistency error: base < bed on one or more vertices". Root
        # cause: at vertices whose grounding state just flipped this chunk (484,350 of them
        # went floating->grounded in chunk 1 alone, see the chunk-1 sanity check), the
        # solver's own output Base can still reflect the OLD floating-basis draft depth
        # rather than snapping exactly to bed, so it can end up fractionally below bed even
        # though MaskOceanLevelset already reports the vertex as grounded -- a self-
        # consistency gap in the raw output, not something safe to carry forward verbatim.
        # Fix: carry forward Thickness and MaskOceanLevelset (the real prognostic state) but
        # RECOMPUTE Base/Surface from them via the same hydrostatic-floating/bed-grounded
        # formula used throughout this pipeline (restore_floored_thickness.py), which
        # guarantees base >= bed everywhere by construction instead of trusting solver output.
        H_new = _last_step('Thickness')
        ol_new = _last_step('MaskOceanLevelset')
        bed = np.asarray(md.geometry.bed).ravel()
        ri = float(md.materials.rho_ice)
        rw = float(md.materials.rho_water)
        grounded_new = ol_new >= 0
        base_new = np.where(grounded_new, bed, -H_new * ri / rw)
        base_new = np.maximum(base_new, bed)  # never below bedrock, either regime
        surf_new = base_new + H_new

        md.geometry.thickness = H_new
        md.geometry.base = base_new
        md.geometry.surface = surf_new
        md.mask.ocean_levelset = ol_new
        # The 3D mesh's vertex z must follow the new geometry (2026-09-28): it previously kept the
        # prior chunk's input z while thickness/base/surface moved on.
        sync_mesh_z(md)
        # Free the prior chunk's results before submitting the next one -- same
        # memory-pressure precedent as melt_gamma_tuning_ssa's TransientSolution-stripping fix.
        md.results.TransientSolution = []
    else:
        print(f"-- Loading post-calibration relaxed model (fresh start)...")
        md = pyissm.model.io.load_model(f'{model_dir}/AIS3_ho_relaxed.nc')
        # BUGFIX: same tf round-trip issue as ho_relaxation just above (save_model/load_model
        # returns each basalforcings.tf entry as a plain Python list, not ndarray -- crashes
        # marshalling's numpy-elementwise scaling step). Same fix.
        md.basalforcings.tf = [np.asarray(t, dtype=float) for t in md.basalforcings.tf]
        sync_mesh_z(md)
        # The relaxation's own 50-step history rides along in this file; its end state is already
        # in md.geometry (adopt_final_state, 4z), so drop it before marshalling.
        md.results.TransientSolution = []
        current_time = FULL_START_TIME
        if HIST_FRICTION == 'budd_nopins':
            use_ssa_budd_friction_no_pins(md)
        if HIST_MELT:
            import json as _json
            _mem = _json.load(open(f'{model_dir}/melt_calibration_hm_ho.json'))['members'][HIST_MELT]
            assert type(md.basalforcings).__name__ == 'ismip6', type(md.basalforcings).__name__
            md.basalforcings.gamma_0 = float(_mem['gamma_0'])
            md.basalforcings.delta_t = np.asarray(_mem['delta_t'], dtype=float)
            print(f"-- Melt {HIST_MELT}: gamma_0={md.basalforcings.gamma_0}, deltaT "
                  f"[{md.basalforcings.delta_t.min():.3f}, {md.basalforcings.delta_t.max():.3f}]")

    chunk_final_time = min(current_time + CHUNK_YEARS, FULL_END_TIME)
    print(f"-- This chunk: t={current_time} -> t={chunk_final_time}")

    md.inversion.iscontrol = 0
    md.verbose.solution = 1

    md.transient = pyissm.model.classes.transient.deactivate_all(md.transient)
    md.transient.isstressbalance = 1
    md.transient.ismasstransport = 1
    md.transient.issmb = 1
    md.transient.isthermal = 0  # TODO: consider re-enabling once stage 1/2 are validated
    md.transient.isgroundingline = 1
    md.groundingline.migration = 'SubelementMigration'
    # Needed both to warm-restart the next chunk (Thickness/Surface/Base/MaskOceanLevelset)
    # and for the final dH/dt diagnostic -- same convention as ho_relaxation's requested_outputs.
    md.transient.requested_outputs = ['default', 'Vel', 'Thickness', 'Surface', 'Base', 'MaskOceanLevelset']

    md.timestepping.start_time = current_time
    md.timestepping.final_time = chunk_final_time
    md.timestepping.time_step  = 0.1   # years
    # Annual output (2026-09-30): every analysis of this run uses yearly states, and loading
    # every 0.1-yr 3D step made the driver job need 500-700 GB on hugemem.
    md.settings.output_frequency = 10

    print(f"-- Building time-varying SMB from RACMO 1995-2019 annual means...")
    # smb.arma (pyissm/model/classes/smb.py) is the more sophisticated option (basin-wise
    # piecewise-polynomial trend + AR/MA lag structure) but fitting one honestly requires a
    # real statistical fitting procedure against historical SMB, not hand-picked
    # coefficients -- out of scope to fabricate here. Using smb.default's plain timeseries
    # support instead (confirmed available, smb.py:114) with REAL annual-mean RACMO smbgl
    # data for every year 1995-2019: a completely standard choice (this project's own param
    # step already uses an annual RACMO mean for surface temperature, same convention), just
    # not statistically modelled/extrapolated beyond the observed record.
    smb_years = np.arange(1995, 2020)
    racmo_smb_data = catalog.load_dataset('racmo2.4p1_monthly_11km_1979-2023')
    smbgl = racmo_smb_data['smbgl']  # kg/m^2 per month (glaciated-area surface mass balance)
    [racmo_x, racmo_y] = pyissm.tools.general.ll_to_xy(racmo_smb_data['lat'].values, racmo_smb_data['lon'].values, -1)

    nv = md.mesh.numberofvertices
    mb_arr = np.empty((nv + 1, smb_years.size))
    for i, yr in enumerate(smb_years):
        smb_yr = smbgl.sel(time = smbgl['time.year'] == yr)
        # kg/m^2/month water-equiv mass -> m ice-equiv thickness/yr: divide by rho_ice, sum
        # the 12 months (mass balance accumulates additively), no /12 (already summing
        # monthly totals into one annual total, not averaging a monthly rate).
        # BUGFIX (found on first real run): smbgl carries a singleton 'height' dimension
        # (dims: time, height, rlat, rlon) that survives summing over 'time', leaving a 3D
        # (1, rlat, rlon) array where lat/lon (and hence racmo_x/racmo_y) are 2D (rlat, rlon)
        # -- points_to_mesh requires matching shapes. Squeeze it out.
        smb_yr_myr = (smb_yr.sum('time') / md.materials.rho_ice).squeeze('height').to_numpy()
        mb_arr[:nv, i] = pyissm.data.interp.points_to_mesh(racmo_x, racmo_y, smb_yr_myr, md.mesh.x, md.mesh.y)
        print(f"   {yr}: mesh-mean SMB = {np.nanmean(mb_arr[:nv, i]):.3f} m ice eq/yr")
    mb_arr[nv, :] = smb_years.astype(float)  # ISSM timeseries convention: last row = time (yr)
    md.smb = pyissm.model.classes.smb.default(md.smb)
    md.smb.mass_balance = mb_arr

    print(f"-- Assigning cluster and updating settings...")
    md.miscellaneous.name = f'AIS3_historical_1995_2019{HIST_TAG}'
    # BUGFIX (2026-09-02, found before ever running this step -- same as ho_relaxation just
    # above): shared default `cluster` (48 cores/190GB/normal) is sized for the SSA track;
    # this step still runs on the ~23.8M-node HO mesh, needs the same hugemem override every
    # other HO-scale step uses.
    md.cluster = pyissm.model.classes.cluster.gadi()
    md.cluster.codepath = cluster.codepath
    md.cluster.executionpath = cluster.executionpath
    md.cluster.storage = cluster.storage
    md.cluster.moduleuse = cluster.moduleuse
    md.cluster.moduleload = cluster.moduleload
    md.cluster.login = cluster.login
    md.cluster.project = cluster.project
    md.cluster.queue = 'hugemem'
    md.cluster.np = 96
    md.cluster.memory = 1450 * 2
    # Per-CHUNK budget, not the full run -- see the chunking note above. ~9h observed for a
    # 6-year/60-timestep chunk at this rate; 14h leaves real margin under the 24h/96-cpu cap
    # (which is a hard NCI project ceiling, confirmed via direct qsub probe -- cannot be
    # raised by requesting more walltime here). Raised 14h -> 20h (2026-11-19): the pin-free
    # run (AIS3_HIST_FRICTION=budd_nopins) solves ~12.5 min/step, ~12.5h per chunk (worklog 6.28).
    md.cluster.time = 60 * 20
    # BUGFIX (2026-09-02, same pattern as ho_relaxation just above): waitonlock=0 +
    # load_only=True in the "if save" branch never actually submits -- fixed to the single
    # synchronous submit-and-wait call used everywhere else in this pipeline.
    #
    # BUGFIX (2026-09-23, found via chunk 2's near-miss): the "waiting for lock file" counter
    # this waitonlock bounds includes the inner job's PBS QUEUE wait, not just its actual
    # compute time -- chunk 2 needed 899 of a 900-minute (15h) waitonlock budget to finish,
    # one minute from being abandoned by the outer driver even though the inner job would
    # have completed fine given a little more time. hugemem queue congestion has ranged from
    # a few hours to ~44h across this session's chunks -- 15h has no real margin against
    # that variance. Bumped to 40h (still leaves ~5h for the outer's own
    # setup/load-results/save-checkpoint overhead within its 45h PBS walltime, see the
    # launcher).
    md.settings.waitonlock = 60 * 40  # minutes -- must exceed cluster.time above
    md.settings.solver_residue_threshold = 1e-3

    H_start_for_history = np.asarray(md.geometry.thickness).ravel()[:int(md.mesh.numberofvertices2d)].copy()
    print(f"-- Submitting and waiting on historical transient chunk "
          f"(t={current_time} -> {chunk_final_time})...")
    md = pyissm.model.execute.solve(md, 'Transient', load_only = False, runtime_name = False)

    print(f"\nSaving checkpoint to {resume_path}")
    pyissm.model.io.save_model(md, resume_path)

    # Keep this chunk's per-step history (base layer; thickness is uniform down each column):
    # the checkpoint is overwritten by the next chunk, which is how the 2001/2007 states were
    # lost from the first full run (worklog 4v). ~0.4 GB per field per chunk.
    _ts = md.results.TransientSolution
    _nv = md.mesh.numberofvertices
    _nvb = int(md.mesh.numberofvertices2d)

    def _hist(field):
        if isinstance(_ts, list):
            return np.stack([np.asarray(getattr(t, field)).ravel()[:_nvb] for t in _ts]).astype(np.float32)
        raw = np.asarray(getattr(_ts, field)).ravel()
        return raw.reshape(raw.size // _nv, _nv)[:, :_nvb].astype(np.float32)

    _hist_path = (f'{model_dir}/AIS3_historical_1995_2019{HIST_TAG}_history_'
                  f'{current_time:.0f}-{chunk_final_time:.0f}.npz')
    _thick_hist = _hist('Thickness')
    _times = (np.array([float(t.time) for t in _ts]) if isinstance(_ts, list)
              else np.asarray(getattr(_ts, 'time'), dtype=float).ravel())
    assert _times.size == _thick_hist.shape[0], (_times.size, _thick_hist.shape)
    np.savez(_hist_path,
             times=_times,
             thickness=_thick_hist, ocean_levelset=_hist('MaskOceanLevelset'),
             initial_thickness=H_start_for_history.astype(np.float32))
    print(f"Saved per-step history to {_hist_path}")

    if chunk_final_time < FULL_END_TIME:
        print(f"-- Chunk complete (t={chunk_final_time} of {FULL_END_TIME}). Rerun this step "
              f"again (steps=['historical_dhdt_tuning']) to continue from the checkpoint.")
    else:
        print(f"-- Final chunk complete -- full 1995-2019 run finished. Running dH/dt diagnostics...")
        print(f"-- Comparing simulated dH/dt against MIPKIT's dhdt_cpom (1993-2019)...")
        mipkit = xr.open_dataset(f'{site.ISMIP_DIR}/ISMIP7/AIS/obs/mipkit/AntarcticaObsISMIP7-v1.2.nc')
        # dhdt_cpom is annual 1993-2019 on the 1km grid (y1km, x1km) -- use its LAST available
        # year as the closest match to our run's 2019 endpoint rather than trying to
        # reconstruct a full matching time series from a 27-step coordinate whose exact
        # date alignment to the 0.1yr model timestep should be checked at run time.
        # BUGFIX (2026-09-21, found via check_historical_chunk1.py crashing): xr_to_mesh
        # requires a 2D variable on a rectilinear grid, but mipkit's own dhdt_cpom is 3D
        # (carries cpom_dhdt_time) -- passing the full dataset+var_name through crashes with
        # "must be 2D on a rectilinear grid". Wrap the already-sliced 2D field back into a
        # one-variable Dataset (keeping x1km/y1km coords) instead of passing the un-sliced
        # 3D variable directly.
        dhdt_obs_grid = mipkit[['dhdt_cpom']].isel(cpom_dhdt_time = -1)
        dhdt_obs_mesh = pyissm.data.interp.xr_to_mesh(
            dhdt_obs_grid, 'dhdt_cpom', md.mesh.x, md.mesh.y, x_var = 'x1km', y_var = 'y1km')

        # H0 comes from AIS3_ho_relaxed.nc (the true 1995 starting geometry), NOT this
        # chunk's own TransientSolution[0] -- that only spans the LAST chunk (e.g.
        # 2013-2019), since each chunk's results are checkpointed independently rather than
        # accumulated into one full-history object (see the chunking note above).
        # Taken from chunk 1's history file when present (base layer, tiled up the columns --
        # thickness is uniform down each column) rather than reloading the 139 GB relaxed model.
        _h0_path = f'{model_dir}/AIS3_historical_1995_2019{HIST_TAG}_history_1995-2001.npz'
        if os.path.exists(_h0_path):
            _h0 = np.load(_h0_path)['initial_thickness'].astype(float)
            H0 = np.tile(_h0, md.mesh.numberofvertices // _h0.size)
        else:
            md_start_ref = pyissm.model.io.load_model(f'{model_dir}/AIS3_ho_relaxed.nc')
            H0 = np.asarray(md_start_ref.geometry.thickness).ravel()
        thick_ts = md.results.TransientSolution
        final_step = thick_ts[-1] if isinstance(thick_ts, list) else thick_ts
        H1_raw = np.asarray(final_step.Thickness).ravel()
        nv3d_fin = md.mesh.numberofvertices
        H1 = H1_raw if H1_raw.size == nv3d_fin else H1_raw.reshape(-1, nv3d_fin)[-1]
        years_elapsed = FULL_END_TIME - FULL_START_TIME
        dhdt_sim = (H1 - H0) / years_elapsed

        gr = (np.asarray(md.mask.ice_levelset).ravel() < 0) & (np.asarray(md.mask.ocean_levelset).ravel() > 0)
        mismatch_rmse = np.sqrt(np.nanmean((dhdt_sim[gr] - dhdt_obs_mesh[gr]) ** 2))
        print(f"   Grounded dH/dt mismatch RMSE vs dhdt_cpom = {mismatch_rmse:.3f} m/yr")

        # TODO: actual tuning loop. This step reports the mismatch for ONE (gamma_0,
        # cf501) configuration; turning this into a real calibration means re-running
        # stage 3 (melt_gamma_tuning) and/or ssa_friction_inv_reg_lcurve at a few
        # different values and repeating this comparison, keeping whichever configuration
        # minimises mismatch_rmse -- mirroring the L-curve/sensitivity pattern already used
        # elsewhere in this pipeline (build_parameter_grid over the candidate values,
        # rerun this dH/dt comparison per candidate) rather than a new methodology. Not
        # done automatically here since each candidate requires re-running the full
        # multi-stage chain (friction/melt/relaxation/historical), which is a substantial
        # compute cost to automate blindly rather than direct.
        # NOTE: AIS3_historical_1995_2019.nc was already saved above as this final chunk's
        # checkpoint -- it now holds the completed run, no separate save needed here.


## ------------------------------------
## Stage 6: Future projections (CTRL and SSP-forced), HO mesh
## ------------------------------------
# HO counterpart of ais_0.1_SSA.py's projection_ssp_ssa (same forcing, same experiment names with
# an ho_ prefix on files), for the few HO runs that check the SSA ensemble: ctrl, ssp585 ref and
# optionally ssp585 high melt, to 2100 (docs/projection_experiments.md). One experiment per job
# chain, chosen with qsub -v via launch_projection_ho.pbs:
#
#   AIS3_PROJ_SCENARIO / AIS3_PROJ_GCM / AIS3_PROJ_FORCING / AIS3_PROJ_MELT / AIS3_PROJ_SMOKE
#                       as in the SSA step; AIS3_PROJ_MELT=high is HO refit candidate g7
#                       (gamma_0=15000, models/deltaT_refit_state.json)
#   AIS3_PROJ_END       final year (default 2100)
#   AIS3_PROJ_HIST_TAG  which HO historical run to start from (default _relaxfix, i.e.
#                       AIS3_historical_1995_2019_relaxfix.nc, which must reach 2019)
#   AIS3_PROJ_COLLAPSE  not available on HO yet (SSA step only)
#   AIS3_PROJ_FRICTION=coupledN_p3  as in the SSA step (the v2 main set): from the initial state only,
#                       coupling 3 -> 2 (N from flotation) and Budd p=1 -> p=3 with C rescaled once so the
#                       basal drag is unchanged at the 2019 basal speed (base layer, copied up each column);
#                       checkpoints carry it on. Name gets _coupledN_p3. Needs a Budd (friction.default)
#                       start, e.g. AIS3_PROJ_HIST_TAG=_budd_nopins_hm4000 (worklog 6.44).
#   AIS3_PROJ_SMOKE_MIN  inner time limit of a smoke solve in minutes (default 60);
#   AIS3_PROJ_VERBOSE_CONV=1  log every nonlinear iteration (diagnostics).
#   AIS3_PROJ_CHUNK_YEARS  chunk length (default 10: 2019-2030, then every 10 yr). 5 gives 2019-2025, then
#                       every 5 yr; use it for the pin-free start, whose solves take ~2.1 h per model year.
#
# Forcing: TF0/SMB0 from the HO historical run, anomalies relative to 1995-2014 built on the base
# layer with the SSA step's interpolation and copied up every column (the HO base layer is the
# SSA mesh, checked below), so HO and SSA see identical forcing. GCM climatologies on that mesh are
# shared with the SSA step (models/AIS3_proj_ssa_*clim_*.npy).
#
# Chunks of 10 yr (HO solves ~1.37 h per model year on 96 hugemem cpus, and 96-cpu hugemem jobs
# are capped at 24 h). Output is annual; each chunk writes a new checkpoint
# AIS3_proj_ho_{exp}_{year}.nc and a history npz (base-layer thickness/levelset/melt, base and
# surface speed, scalars), then qsubs the next chunk unless models/AIS3_proj_ho_{exp}.STOP exists.
if 'projection_ssp' in steps:

    print("-------------------------------------------------------------")
    print(" FUTURE PROJECTION, HO (ANOMALY-FORCED, CHUNKED)")
    print("-------------------------------------------------------------")
    import subprocess
    import re
    import json
    import time as _time
    t_wall0 = _time.time()
    import netCDF4
    from scipy.spatial import Delaunay

    FORCING_ROOT = f'{site.ISMIP_DIR}/ISMIP7/AIS'
    SMB_PARAM = 'dEBM2-8000m'
    CLIM_Y0, CLIM_Y1 = 1995, 2014
    START_YEAR = 2019.0
    TIME_STEP = 0.1
    TIME_SENTINEL = 1e9
    CHUNK_YEARS = 10.0
    HO_MIN_PER_YEAR = 82.0  # 96-cpu hugemem solve, historical run (6 yr in 8.1-8.3 h)

    scenario = os.environ.get('AIS3_PROJ_SCENARIO', 'ctrl')
    gcm = os.environ.get('AIS3_PROJ_GCM', '')
    forcing_mode = os.environ.get('AIS3_PROJ_FORCING', 'both')
    melt_choice = os.environ.get('AIS3_PROJ_MELT', 'ref')
    MELT_MEMBERS = {'high': 'g7'}
    end_year = float(os.environ.get('AIS3_PROJ_END', '2100'))
    hist_tag = os.environ.get('AIS3_PROJ_HIST_TAG', '_relaxfix')
    smoke = os.environ.get('AIS3_PROJ_SMOKE', '') == '1'
    assert forcing_mode in ('both', 'ocean', 'smb'), forcing_mode
    if scenario == 'ctrl':
        exp = f'ctrl_{melt_choice}' if melt_choice != 'ref' else 'ctrl'
        use_ocean = use_smb = False
    else:
        assert gcm, 'AIS3_PROJ_GCM is required for an SSP experiment'
        ftag = {'both': 'ref', 'ocean': 'oceanonly', 'smb': 'smbonly'}[forcing_mode]
        exp = f"{scenario}_{gcm.split('-')[0].lower()}_{melt_choice}_{ftag}"
        use_ocean = forcing_mode in ('both', 'ocean')
        use_smb = forcing_mode in ('both', 'smb')
    if os.environ.get('AIS3_PROJ_COLLAPSE', '') == '1':
        # The SSA step's levelset version (sub-solves split at mask changes) is not ported to the
        # prism mesh yet; the extra-melt version tried first was unstable (worklog 6.12).
        raise NotImplementedError('AIS3_PROJ_COLLAPSE: SSA track only for now (ais_0.1_SSA.py)')
    friction_mode = os.environ.get('AIS3_PROJ_FRICTION', '')
    assert friction_mode in ('', 'coupledN_p3'), f'AIS3_PROJ_FRICTION={friction_mode!r} (HO: coupledN_p3 only)'
    if friction_mode:
        exp += f'_{friction_mode}'
    CHUNK_YEARS = float(os.environ.get('AIS3_PROJ_CHUNK_YEARS', CHUNK_YEARS))
    if 'budd_nopins' in hist_tag:
        HO_MIN_PER_YEAR = 130.0  # pin-free historical: 6 yr in 12.3-12.8 h (worklog 6.43)
    print(f"-- Experiment ho_{exp}: scenario={scenario} gcm={gcm or '-'} forcing={forcing_mode} "
          f"melt={melt_choice} end={end_year:.0f} start file tag={hist_tag!r} smoke={smoke}")

    init_path = f'{model_dir}/AIS3_proj_ho{hist_tag}_init.nc'
    baseline_path = f'{model_dir}/AIS3_proj_ho{hist_tag}_baseline.npz'
    stop_path = f'{model_dir}/AIS3_proj_ho{hist_tag}_{exp}.STOP'

    def _interp_weights(src_x, src_y, tgt_x, tgt_y):
        """Same precomputed linear interpolation as ais_0.1_SSA.py (Delaunay + barycentric)."""
        src_xy = np.column_stack([np.asarray(src_x).ravel(), np.asarray(src_y).ravel()])
        tgt_xy = np.column_stack([np.asarray(tgt_x).ravel(), np.asarray(tgt_y).ravel()])
        tri = Delaunay(src_xy)
        simplex = tri.find_simplex(tgt_xy)
        vertices = np.take(tri.simplices, simplex, axis=0)
        temp = np.take(tri.transform, simplex, axis=0)
        bary = np.einsum('njk,nk->nj', temp[:, :2, :], tgt_xy - temp[:, 2])
        return vertices, np.hstack((bary, 1 - bary.sum(axis=1, keepdims=True))), simplex

    def _interp_apply(values, vtx, wts, simplex):
        out = np.einsum('nj,nj->n', np.asarray(values).ravel()[vtx], wts)
        out[simplex == -1] = np.nan
        return out

    # -- Projection initial state, built once from the HO historical run's 2019 end state -------
    if not os.path.exists(init_path):
        hist_path = f'{model_dir}/AIS3_historical_1995_2019{hist_tag}.nc'
        print(f"-- Building HO projection initial state from {hist_path}...")
        md = pyissm.model.io.load_model(hist_path)
        assert abs(float(md.timestepping.final_time) - START_YEAR) < 1e-6, \
            f'{hist_path} only reaches t={md.timestepping.final_time}; finish the historical run first'
        md.basalforcings.tf = [np.asarray(t, dtype=float) for t in md.basalforcings.tf]
        adopt_final_state(md)
        sync_mesh_z(md)
        md.results.TransientSolution = []
        nv = md.mesh.numberofvertices
        nvb = int(md.mesh.numberofvertices2d)
        mb = np.asarray(md.smb.mass_balance, dtype=float)
        mb_years = mb[nv, :]
        sel = (mb_years >= CLIM_Y0) & (mb_years <= CLIM_Y1)
        assert sel.sum() == CLIM_Y1 - CLIM_Y0 + 1, f'historical SMB years {mb_years}'
        smb0_base = np.nan_to_num(mb[:nvb, sel].mean(axis=1), nan=0.0)
        tf0_base = np.stack([np.asarray(t, dtype=float)[:nvb, 0] for t in md.basalforcings.tf])
        tf_depths0 = np.asarray(md.basalforcings.tf_depths, dtype=float).ravel()
        print(f"   SMB0 = RACMO {CLIM_Y0}-{CLIM_Y1} mean: base-layer mean {smb0_base.mean():.4f} m ice eq/yr; "
              f"TF0 {tf0_base.shape}; gamma_0={float(md.basalforcings.gamma_0)}")
        nl = nv // nvb
        md.basalforcings.tf = [np.append(np.tile(tf0_base[k], nl), TIME_SENTINEL).reshape(-1, 1)
                               for k in range(tf0_base.shape[0])]
        md.smb = pyissm.model.classes.smb.default(md.smb)
        md.smb.mass_balance = np.tile(smb0_base, nl)
        md.timestepping.start_time = START_YEAR
        md.timestepping.final_time = START_YEAR
        np.savez(baseline_path + '.tmp.npz', tf0_base=tf0_base, tf_depths=tf_depths0, smb0_base=smb0_base)
        os.replace(baseline_path + '.tmp.npz', baseline_path)
        pyissm.model.io.save_model(md, init_path + '.tmp')
        os.replace(init_path + '.tmp', init_path)
        print(f"   Saved {init_path} and {baseline_path}")
        del md

    base = np.load(baseline_path)
    tf0_base, tf_depths0, smb0_base = base['tf0_base'], base['tf_depths'], base['smb0_base']

    def set_static_forcing(md):
        nl = md.mesh.numberofvertices // tf0_base.shape[1]
        md.basalforcings.tf = [np.append(np.tile(tf0_base[k], nl), TIME_SENTINEL).reshape(-1, 1)
                               for k in range(tf0_base.shape[0])]
        md.basalforcings.tf_depths = tf_depths0.copy()
        md.smb = pyissm.model.classes.smb.default(md.smb)
        md.smb.mass_balance = np.tile(smb0_base, nl)

    # -- Resume from this experiment's latest checkpoint, else the initial state ----------------
    ckpts = []
    for f in glob.glob(f'{model_dir}/AIS3_proj_ho{hist_tag}_{exp}_*.nc'):
        tail = Path(f).stem[len(f'AIS3_proj_ho{hist_tag}_{exp}_'):]
        if tail.isdigit():
            ckpts.append((float(tail), f))
    ckpts.sort()
    current_time, resume_file = (ckpts[-1] if (ckpts and not smoke) else (START_YEAR, init_path))
    if current_time >= end_year:
        raise SystemExit(f"ho_{exp} already complete (checkpoint at {current_time:.0f})")
    # first edge: the first multiple of CHUNK_YEARS after START_YEAR + CHUNK_YEARS/2 (10 -> 2030, 5 -> 2025)
    first_edge = CHUNK_YEARS * np.floor((START_YEAR + CHUNK_YEARS / 2) / CHUNK_YEARS) + CHUNK_YEARS
    edges = [START_YEAR] + [float(e) for e in np.arange(first_edge, end_year, CHUNK_YEARS)] + [end_year]
    t1 = next(e for e in edges if e > current_time)  # 2019->2030->2040->...->end (10-yr chunks)
    if smoke:
        t1 = current_time + 0.2
    print(f"-- Chunk {current_time:.1f} -> {t1:.1f} from {resume_file}")
    md = pyissm.model.io.load_model(resume_file)
    md.results.TransientSolution = []
    nv = md.mesh.numberofvertices
    nvb = int(md.mesh.numberofvertices2d)
    nl = nv // nvb
    assert abs(float(md.timestepping.final_time) - current_time) < 1e-6, \
        f'checkpoint final_time {md.timestepping.final_time} != {current_time}'
    xb = np.asarray(md.mesh.x, dtype=float).ravel()[:nvb]
    yb = np.asarray(md.mesh.y, dtype=float).ravel()[:nvb]

    if friction_mode == 'coupledN_p3':
        assert type(md.friction).__name__ == 'default', f'coupledN_p3 needs Budd friction, got {type(md.friction).__name__}'
        if resume_file == init_path:
            # as ais_0.1_SSA.py: drag C^2 N u (p=q=1, prescribed N) -> C^2 N^(1/3) u^(1/3) (p=3, q=1, N from
            # flotation), equal at the 2019 basal speed u0. Computed on the base layer (where friction acts)
            # and copied up each column.
            assert int(md.friction.coupling) == 3, md.friction.coupling
            assert np.all(np.asarray(md.friction.p) == 1) and np.all(np.asarray(md.friction.q) == 1)
            g_, ri_, rw_ = float(md.constants.g), float(md.materials.rho_ice), float(md.materials.rho_water)
            lim_ = float(md.friction.effective_pressure_limit)
            H_ = np.asarray(md.geometry.thickness, dtype=float).ravel()[:nvb]
            base_ = np.asarray(md.geometry.base, dtype=float).ravel()[:nvb]
            floor_ = lim_ * ri_ * g_ * H_
            N_old = np.maximum(np.maximum(np.asarray(md.friction.effective_pressure, dtype=float).ravel()[:nvb], 0.0), floor_)
            N_new = np.maximum(ri_ * g_ * H_ - rw_ * g_ * np.maximum(-base_, 0.0), floor_)
            u0_ = np.maximum(np.asarray(md.initialization.vel, dtype=float).ravel()[:nvb], 1.0) / float(md.constants.yts)
            ratio = np.sqrt(N_old * u0_ ** (2.0 / 3.0) / np.maximum(N_new, 1e-6) ** (1.0 / 3.0))
            C_old = np.asarray(md.friction.coefficient, dtype=float).ravel()
            assert np.allclose(C_old.reshape(nl, nvb), C_old[:nvb][None, :]), 'friction C not constant up the column'
            md.friction.coefficient = np.tile(C_old[:nvb] * ratio, nl)
            md.friction.p = 3.0 * np.ones_like(np.asarray(md.friction.p, dtype=float))
            md.friction.q = np.ones_like(np.asarray(md.friction.q, dtype=float))
            md.friction.coupling = 2
            gr_ = (np.asarray(md.mask.ocean_levelset).ravel()[:nvb] > 0) & (np.asarray(md.mask.ice_levelset).ravel()[:nvb] < 0)
            q_ = N_new[gr_] / N_old[gr_]
            print(f"   friction coupledN_p3: coupling 3 -> 2, p 1 -> 3, C rescaled once; grounded N_new/N_old median "
                  f"{np.median(q_):.3f} (p5 {np.percentile(q_, 5):.3f}, p95 {np.percentile(q_, 95):.3f}); "
                  f"C factor median {np.median(ratio[gr_]):.3f}")
        else:
            assert int(md.friction.coupling) == 2, f'{resume_file}: coupledN_p3 checkpoint has coupling {md.friction.coupling}'
            assert np.all(np.asarray(md.friction.p) == 3.0), 'friction.p'
            print("   friction coupledN_p3: carried over from the checkpoint (coupling 2, p=3, rescaled C)")

    if melt_choice != 'ref':
        with open(f'{model_dir}/deltaT_refit_state.json') as f:
            cand = json.load(f)['candidates'][MELT_MEMBERS.get(melt_choice, melt_choice).lstrip('g')]
        assert cand['converged'], f'HO refit candidate {melt_choice} did not converge'
        md.basalforcings.gamma_0 = float(cand['gamma_0'])
        md.basalforcings.delta_t = np.asarray(cand['history'][-1]['delta_t'], dtype=float)
    print(f"   melt: gamma_0={float(md.basalforcings.gamma_0)}, deltaT range "
          f"[{np.min(md.basalforcings.delta_t):.3f}, {np.max(md.basalforcings.delta_t):.3f}]")

    # -- Forcing (base layer, then copied up each column) -------------------------------------
    years = np.arange(int(np.floor(current_time)), int(np.ceil(t1)) + 1)
    col_times = years + 0.5

    def _tf_years(f):
        y = Path(f).stem.split('_')[-1].split('-')
        return int(y[0]), int(y[-1])

    def _load_tf(gcm_, scen, y0, y1):
        files = [f for f in sorted(glob.glob(f'{FORCING_ROOT}/{gcm_}/{scen}/ocean/tf/v3/tf_AIS_*.nc'))
                 if _tf_years(f)[1] >= y0 and _tf_years(f)[0] <= y1]
        if not files:
            raise FileNotFoundError(f'no TF files for {gcm_}/{scen} {y0}-{y1}')
        # cftime throughout: proleptic-Gregorian files (MRI-ESM2-0) otherwise decode to pandas timestamps
        # before ~2262 and cftime after, which open_mfdataset cannot combine.
        da = xr.open_mfdataset(files, combine='by_coords',
                               decode_times=xr.coders.CFDatetimeCoder(use_cftime=True))['tf']
        return da.sel(time=(da['time.year'] >= y0) & (da['time.year'] <= y1))

    def _smb_year_myr(gcm_, scen, yr, rho_ice, yts):
        m = glob.glob(f'{FORCING_ROOT}/{gcm_}/{scen}/{SMB_PARAM}/acabf/v*/acabf_AIS_{gcm_}_{scen}_{SMB_PARAM}_v*_{yr}.nc')
        if not m:
            return None
        return (xr.open_dataset(m[0])['acabf'].mean('time') * yts / rho_ice).to_numpy()

    if use_ocean or use_smb:
        # The HO base layer must be the SSA mesh for the shared climatology caches (worklog 4w).
        ssa_nc = netCDF4.Dataset(f'{model_dir}/AIS3_proj_ssa_init.nc')
        assert np.allclose(np.asarray(ssa_nc['mesh']['x'][:]).ravel(), xb) and \
            np.allclose(np.asarray(ssa_nc['mesh']['y'][:]).ravel(), yb), 'HO base layer != SSA mesh'
        ssa_nc.close()
        ref_grid = xr.open_dataset(sorted(glob.glob(f'{FORCING_ROOT}/{gcm}/historical/ocean/tf/v3/*.nc'))[0])
        gxx, gyy = np.meshgrid(ref_grid['x'].values, ref_grid['y'].values)
        vtx, wts, simplex = _interp_weights(gxx, gyy, xb, yb)
        to_mesh = lambda a: _interp_apply(a, vtx, wts, simplex)

    if use_ocean:
        clim_path = f'{model_dir}/AIS3_proj_ssa_tfclim_{gcm}_{CLIM_Y0}-{CLIM_Y1}.npy'
        if not os.path.exists(clim_path):
            clim = _load_tf(gcm, 'historical', CLIM_Y0, CLIM_Y1)
            assert clim.sizes['time'] == CLIM_Y1 - CLIM_Y0 + 1, clim.sizes
            clim = clim.mean('time', skipna=True).to_numpy()
            np.save(clim_path + f'.{os.uname().nodename}.{os.getpid()}.tmp.npy', np.stack([to_mesh(clim[k]) for k in range(clim.shape[0])]))
            os.replace(clim_path + f'.{os.uname().nodename}.{os.getpid()}.tmp.npy', clim_path)
        tf_clim = np.load(clim_path)
        assert tf_clim.shape == tf0_base.shape, (tf_clim.shape, tf0_base.shape)
        tf_da = _load_tf(gcm, scenario, int(years[0]), int(years[-1]))
        tf_years = tf_da['time.year'].values
        assert np.allclose(tf_da['z'].values, tf_depths0), 'TF depth levels differ from TF0'
        tf_base = np.empty((tf0_base.shape[0], nvb, years.size))
        for j, yr in enumerate(years):
            src = yr if yr in tf_years else tf_years[tf_years <= yr].max()
            slab = tf_da.isel(time=int(np.where(tf_years == src)[0][0])).to_numpy()
            for k in range(tf0_base.shape[0]):
                tf_base[k, :, j] = tf0_base[k] + np.nan_to_num(to_mesh(slab[k]) - tf_clim[k], nan=0.0)
        fl = np.asarray(md.mask.ocean_levelset).ravel()[:nvb] < 0
        d = tf_base[:, fl, -1] - tf0_base[:, fl]
        print(f"      TF anomaly {years[-1]} over floating base vertices: mean {d.mean():+.3f} C, "
              f"p95 {np.percentile(d, 95):+.3f}")
        md.basalforcings.tf = []
        for k in range(tf0_base.shape[0]):
            col = np.empty((nv + 1, years.size))
            col[:nv] = np.tile(tf_base[k], (nl, 1))
            col[nv] = col_times
            md.basalforcings.tf.append(col)
        md.basalforcings.tf_depths = tf_depths0.copy()
        del tf_base
    else:
        md.basalforcings.tf = [np.append(np.tile(tf0_base[k], nl), TIME_SENTINEL).reshape(-1, 1)
                               for k in range(tf0_base.shape[0])]
        md.basalforcings.tf_depths = tf_depths0.copy()

    md.smb = pyissm.model.classes.smb.default(md.smb)
    if use_smb:
        rho_ice, yts = float(md.materials.rho_ice), float(md.constants.yts)
        sclim_path = f'{model_dir}/AIS3_proj_ssa_smbclim_{gcm}_{SMB_PARAM}_{CLIM_Y0}-{CLIM_Y1}.npy'
        if not os.path.exists(sclim_path):
            acc = [_smb_year_myr(gcm, 'historical', y, rho_ice, yts) for y in range(CLIM_Y0, CLIM_Y1 + 1)]
            assert all(a is not None for a in acc), 'missing historical acabf years'
            np.save(sclim_path + f'.{os.uname().nodename}.{os.getpid()}.tmp.npy', to_mesh(np.mean(acc, axis=0)))
            os.replace(sclim_path + f'.{os.uname().nodename}.{os.getpid()}.tmp.npy', sclim_path)
        smb_clim = np.load(sclim_path)
        mb = np.empty((nv + 1, years.size))
        last_a = None
        for j, yr in enumerate(years):
            a = _smb_year_myr(gcm, scenario, yr, rho_ice, yts)
            if a is None:
                assert last_a is not None, f'no acabf for {gcm}/{scenario} {yr}'
                a = last_a
            last_a = a
            mb[:nv, j] = np.tile(smb0_base + np.nan_to_num(to_mesh(a) - smb_clim, nan=0.0), nl)
            mb[nv, j] = col_times[j]
        print(f"      SMB anomaly {years[-1]}: base-layer mean {np.mean(mb[:nvb, -1] - smb0_base):+.4f} m ice eq/yr")
        md.smb.mass_balance = mb
    else:
        md.smb.mass_balance = np.tile(smb0_base, nl)

    # -- Solver setup, same physics as historical_dhdt_tuning -----------------------------------
    md.inversion.iscontrol = 0
    md.verbose.solution = 1
    # AIS3_PROJ_VERBOSE_CONV=1: print every nonlinear iteration's residual and velocity change (diagnostics)
    md.verbose.convergence = int(os.environ.get('AIS3_PROJ_VERBOSE_CONV', '0') == '1')
    md.transient = pyissm.model.classes.transient.deactivate_all(md.transient)
    md.transient.isstressbalance = 1
    md.transient.ismasstransport = 1
    md.transient.issmb = 1
    md.transient.isthermal = 0
    md.transient.isgroundingline = 1
    md.groundingline.migration = 'SubelementMigration'
    md.transient.requested_outputs = [
        'Thickness', 'Surface', 'Base', 'MaskOceanLevelset', 'Vx', 'Vy', 'Vz', 'Vel',
        'BasalforcingsFloatingiceMeltingRate', 'SmbMassBalance',
        'IceVolume', 'IceVolumeAboveFloatation', 'GroundedArea', 'FloatingArea',
        'TotalSmb', 'TotalFloatingBmb', 'TotalGroundedBmb', 'GroundinglineMassFlux',
    ]  # no IcefrontMassFlux: ISSM has it for 2D elements only ("not implemented" on prisms, HO smoke test)
    md.timestepping.start_time = current_time
    md.timestepping.final_time = t1
    md.timestepping.time_step = TIME_STEP
    md.settings.output_frequency = 1 if smoke else int(round(1.0 / TIME_STEP))
    md.settings.solver_residue_threshold = 1e-3
    sync_mesh_z(md)

    run_name = f'AIS3_proj_ho{hist_tag}_{exp}_{current_time:.0f}-{t1:.0f}' + ('_smoke' if smoke else '')
    md.miscellaneous.name = run_name
    md.cluster = pyissm.model.classes.cluster.gadi()
    for attr in ('codepath', 'executionpath', 'storage', 'moduleuse', 'moduleload', 'login', 'project'):
        setattr(md.cluster, attr, getattr(cluster, attr))
    md.cluster.queue = 'hugemem'
    md.cluster.np = 96
    md.cluster.memory = 1450 * 2
    # 1.7x the historical run's rate, capped under the 24 h limit for 96-cpu hugemem jobs.
    md.cluster.time = int(os.environ.get('AIS3_PROJ_SMOKE_MIN', '60')) if smoke else int(min(23.5 * 60, np.ceil(1.7 * (t1 - current_time) * HO_MIN_PER_YEAR)))
    wall_min = 45 * 60
    try:
        qs = subprocess.run(['qstat', '-f', os.environ['PBS_JOBID']], capture_output=True, text=True).stdout
        hh, mm, _ = re.search(r'Resource_List.walltime = (\d+):(\d+):(\d+)', qs).groups()
        wall_min = int(hh) * 60 + int(mm)
    except (KeyError, AttributeError):
        pass
    def _budget():
        return max(30, int(wall_min - 120 - (_time.time() - t_wall0) / 60))

    def _solve_watched(md, budget_min):
        """solve() without pyissm's blind lock-file wait, as in ais_0.1_SSA.py: submit, then poll for
        the lock file AND for the end of the inner job (the PBS usage footer in its outlog). A job
        that has ended without writing its lock file has failed; pyissm would wait out the whole
        budget (two SIGBUS kills of ctrl inner solves left the driver idle for 18 h and 43 h,
        2026-10-30/31). Returns (md, ok)."""
        # waitonlock must stay > 0 in the marshalled model -- ISSM writes the lock file only then;
        # batch=True makes solve() return straight after qsub instead of running its own wait.
        md.settings.waitonlock = max(1, int(budget_min))
        # a reused run directory may hold a stale lock (would load old results), a finished outlog
        # (would look like a failure) or a failed attempt's logs and partial outbin. pyissm's launch
        # runs rm -rf on the run directory, so move them to a sibling <run dir>_attempts/ first
        # (renamed, not deleted; a rename inside the run directory was wiped with it)
        rdir0 = f'{md.cluster.executionpath}/{md.miscellaneous.name}'
        stamp = int(_time.time())
        for ext in ('lock', 'outlog', 'errlog', 'outbin'):
            f = f'{rdir0}/{md.miscellaneous.name}.{ext}'
            if os.path.exists(f):
                os.makedirs(f'{rdir0}_attempts', exist_ok=True)
                os.rename(f, f'{rdir0}_attempts/{md.miscellaneous.name}.{ext}.prev{stamp}')
        # core dumps from a crashed attempt (the only SIGBUS diagnostics; worklog 6.22)
        for f in glob.glob(f'{rdir0}/core.*'):
            os.makedirs(f'{rdir0}_attempts', exist_ok=True)
            os.rename(f, f'{rdir0}_attempts/{os.path.basename(f)}.prev{stamp}')
        # pyissm marshals basalforcings.tf (a list of per-depth time series) through a shallow copy and
        # multiplies each array's time row by yts IN PLACE, so a retry with the same md scaled the times
        # again and ISSM held the first column: ocean forcing frozen at the solve's start year (found in
        # the SSA chains 2026-11-30, same fix as ais_0.1_SSA.py). Keep a copy and restore it.
        _tf = getattr(md.basalforcings, 'tf', None)
        tf_keep = [np.array(a, dtype=float, copy=True) for a in _tf] if isinstance(_tf, list) else None
        try:
            md = pyissm.model.execute.solve(md, 'Transient', batch=True, load_only=False, runtime_name=False)
        finally:
            if tf_keep is not None:
                md.basalforcings.tf = tf_keep
        rdir = f'{md.cluster.executionpath}/{md.private.runtimename}'
        lock = f'{rdir}/{md.miscellaneous.name}.lock'
        outlog = f'{rdir}/{md.miscellaneous.name}.outlog'  # PBS appends its usage footer when the job ends
        t_start, ended, missing = _time.time(), 0, 0
        while True:
            _time.sleep(60)
            if os.path.exists(lock):
                break
            try:
                ended = ended + 1 if 'Exit Status:' in open(outlog, errors='replace').read()[-4000:] else 0
            except OSError:
                ended = 0
            if ended >= 2:  # job over for two polls and still no lock file
                print(f"   inner job for {md.miscellaneous.name} ended without a lock file -- failed; see {outlog}")
                return md, False
            # a failed qsub (PBS server unreachable just after maintenance, 2026-11-11) leaves no job
            # and no outlog: three polls with neither means the submission failed
            if not os.path.exists(outlog):
                q = subprocess.run(['qselect', '-u', os.environ.get('USER', ''), '-N', f'{md.miscellaneous.name}.queue'],
                                   capture_output=True, text=True)
                missing = missing + 1 if (q.returncode == 0 and not q.stdout.strip()) else 0
                if missing >= 3:
                    print(f"   no queued or running job for {md.miscellaneous.name} and no outlog -- submission failed?")
                    return md, False
            if (_time.time() - t_start) / 60 > budget_min:
                print(f"   wait budget {budget_min} min used up for {md.miscellaneous.name}")
                return md, False
        return pyissm.model.execute.load_results_from_cluster(md), True

    print(f"   inner solve time {md.cluster.time} min; wait budget {_budget()} min")
    print(f"-- Submitting and waiting on {run_name}...")
    md, ok = _solve_watched(md, _budget())
    # The SIGBUS kills were not reproducible (both ctrl chunks passed on rerun): retry once if the
    # driver has time for another queue wait plus a full inner solve.
    if not ok and _budget() > md.cluster.time + 6 * 60:
        print(f"-- retrying {run_name} once (after 10 min)")
        _time.sleep(600)
        md, ok = _solve_watched(md, _budget())
    if not ok:
        # No time left for a retry in this driver (ssp585 2280-2290 SIGBUS after a 9 h queue wait,
        # 2026-11-12, left the chain idle 22 h): submit a fresh driver for the same chunk instead.
        # It restarts from the same checkpoint. At most one per chunk: AIS3_PROJ_RESUB is passed
        # only here, never to the next-chunk driver.
        n_resub = int(os.environ.get('AIS3_PROJ_RESUB', '0'))
        if not smoke and n_resub < 1 and not os.path.exists(stop_path):
            env = ','.join([f'{k}={os.environ[k]}' for k in
                            ('AIS3_STEPS', 'AIS3_PROJ_SCENARIO', 'AIS3_PROJ_GCM', 'AIS3_PROJ_FORCING',
                             'AIS3_PROJ_MELT', 'AIS3_PROJ_END', 'AIS3_PROJ_HIST_TAG', 'AIS3_PROJ_FRICTION',
                             'AIS3_PROJ_CHUNK_YEARS') if os.environ.get(k)]
                           + [f'AIS3_PROJ_RESUB={n_resub + 1}'])
            log = (f'{site.CONFIG}/logs/'
                   f'proj_ho_{exp}_{current_time:.0f}-resub{n_resub + 1}_{int(_time.time())}')
            out = subprocess.run(['qsub', *site.qsub_args(), '-v', env, '-N', f'ho_{exp}'[:15],
                                  '-o', log + '.out', '-e', log + '.err', f'{site.CONFIG}/launch_projection_ho.pbs'],
                                 capture_output=True, text=True)
            if out.returncode == 0:
                raise SystemExit(f"{run_name}: inner solve failed -- no checkpoint written; resubmitted "
                                 f"driver {out.stdout.strip()} for the same chunk (resub {n_resub + 1})")
            print(f"   resubmit failed: {out.stderr.strip()}")
        raise SystemExit(f"{run_name}: inner solve failed -- no checkpoint written, chain stopped")

    # -- History (annual): base layer, plus surface speed -----------------------------------
    ts = md.results.TransientSolution
    steps_list = list(ts.steps) if hasattr(ts, 'steps') else (ts if isinstance(ts, list) else [ts])
    times = np.array([float(s.time) for s in steps_list])
    # The solve must have reached t1. A solve killed at its walltime leaves a partial outbin that
    # pyissm loads without complaint; adopting its last step and saving it as t1 silently skipped
    # 19, 13 and 4 model years in three runs (worklog 6.10). Stop here instead: no history, no
    # checkpoint, no next chunk.
    if times.size == 0 or abs(times[-1] - t1) > 1e-6:
        raise SystemExit(f"{run_name}: solve ended at t={times[-1] if times.size else 'none'}, not {t1} "
                         f"(inner job killed or failed?) -- no checkpoint written, chain stopped")

    def _stack(field, layer='base'):
        sl = slice(0, nvb) if layer == 'base' else slice(nv - nvb, nv)
        return np.stack([np.asarray(getattr(s, field), dtype=np.float32).ravel()[sl] for s in steps_list])

    scalar_names = ['IceVolume', 'IceVolumeAboveFloatation', 'GroundedArea', 'FloatingArea', 'TotalSmb',
                    'TotalFloatingBmb', 'TotalGroundedBmb', 'GroundinglineMassFlux']
    scalars = {n: np.array([float(np.asarray(getattr(s, n, np.nan)).ravel()[0]) for s in steps_list])
               for n in scalar_names}
    hist_out = f'{model_dir}/{run_name}_history.npz'
    np.savez(hist_out, times=times, thickness=_stack('Thickness'), ocean_levelset=_stack('MaskOceanLevelset'),
             vel=_stack('Vel', 'surface'), vel_base=_stack('Vel'), melt=_stack('BasalforcingsFloatingiceMeltingRate'),
             smb=_stack('SmbMassBalance', 'surface'), **{f'scalar_{n}': v for n, v in scalars.items()})
    vaf = scalars['IceVolumeAboveFloatation']
    print(f"   saved {hist_out} ({times.size} outputs, t={times[0]:.2f}..{times[-1]:.2f})")
    print(f"   VAF change over chunk {vaf[-1] - vaf[0]:+.4e} m^3 "
          f"(= {-(vaf[-1] - vaf[0]) * float(md.materials.rho_ice) / 1028.0 / 3.625e14 * 1000:+.2f} mm SLE)")
    for n in ('GroundedArea', 'TotalSmb', 'TotalFloatingBmb', 'GroundinglineMassFlux'):
        print(f"   {n}: first {scalars[n][0]:.4e}, last {scalars[n][-1]:.4e}")

    if smoke:
        print("-- Smoke test complete (no checkpoint, no chaining).")
    else:
        adopt_final_state(md)
        sync_mesh_z(md)
        md.results.TransientSolution = []
        set_static_forcing(md)
        ckpt = f'{model_dir}/AIS3_proj_ho{hist_tag}_{exp}_{t1:.0f}.nc'
        pyissm.model.io.save_model(md, ckpt + '.tmp')
        os.replace(ckpt + '.tmp', ckpt)
        print(f"   saved checkpoint {ckpt}")
        if t1 < end_year and not os.path.exists(stop_path):
            env = ','.join(f'{k}={os.environ[k]}' for k in
                           ('AIS3_STEPS', 'AIS3_PROJ_SCENARIO', 'AIS3_PROJ_GCM', 'AIS3_PROJ_FORCING',
                            'AIS3_PROJ_MELT', 'AIS3_PROJ_END', 'AIS3_PROJ_HIST_TAG', 'AIS3_PROJ_FRICTION',
                             'AIS3_PROJ_CHUNK_YEARS') if os.environ.get(k))
            log = f'{site.CONFIG}/logs/proj_ho_{exp}_{t1:.0f}-next'
            out = subprocess.run(['qsub', *site.qsub_args(), '-v', env, '-N', f'ho_{exp}'[:15],
                                  '-o', log + '.out', '-e', log + '.err', f'{site.CONFIG}/launch_projection_ho.pbs'],
                                 capture_output=True, text=True)
            print(f"   next chunk submitted: {out.stdout.strip()} {out.stderr.strip()}")
        elif t1 < end_year:
            print(f"   {stop_path} exists -- not submitting the next chunk")
        else:
            print(f"-- ho_{exp} complete through {end_year:.0f}")
