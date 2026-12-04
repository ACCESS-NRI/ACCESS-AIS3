import os, re, sys, glob
M = '/g/data/au88/jh7060/ACCESS-AIS3/models'
SUF = '.frozenTF_20261130'
RUNS = [('ssp585_cesm2_ref_ref_coupledN_p3_hm4000', 2225), ('ssp585_mri_ref_ref_coupledN_p3_hm4000', 2075),
        ('ssp585_cesm2_ref_ref_coupledN_p3_hm8000', 2019), ('ssp585_cesm2_ref_ref_coupledN_p3_hm4000sem1', 2125),
        ('ssp585_cesm2_ref_ref_coupledN_p3_smbfb_hm4000', 2275), ('ssp585_mri_ref_ref_coupledN_p3_smbfb_hm4000', 2100),
        ('ssp585_mri_ref_oceanonly_coupledN_p3_hm4000', 2250), ('ssp585_cesm2_ref_ref_coupledN_p3_driftcorr_hm4000', 2100),
        ('ssp534-over_cesm2_ref_ref_coupledN_p3_hm4000', 2200), ('ssp534-over_mri_ref_ref_coupledN_p3_hm4000', 2075)]
do = '--do' in sys.argv
for exp, y in RUNS:
    hp = re.compile(rf'^AIS3_proj_ssa_{re.escape(exp)}_(\d{{4}})-(\d{{4}})_history\.npz$')
    cp = re.compile(rf'^AIS3_proj_ssa_{re.escape(exp)}_(\d{{4}})\.nc$')
    mv = []
    for f in glob.glob(f'{M}/AIS3_proj_ssa_{glob.escape(exp)}_*'):
        b = os.path.basename(f)
        m = hp.match(b)
        if m and int(m.group(1)) >= y:
            mv.append(f)
        m = cp.match(b)
        if m and int(m.group(1)) > y:
            mv.append(f)
    keep = f'{M}/AIS3_proj_ssa_{exp}_{y}.nc'
    print(f'{exp} from {y}: {len(mv)} files; start {"init" if y == 2019 else ("OK " + os.path.basename(keep)) if os.path.exists(keep) else "MISSING " + keep}')
    for f in sorted(mv):
        print('   ', os.path.basename(f))
        if do:
            assert not os.path.exists(f + SUF), f + SUF
            os.rename(f, f + SUF)
