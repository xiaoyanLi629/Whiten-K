# world definitions shared by the analysis scripts (must equal those in mkjobs.py)
STEEP = {"rho_kind": "knee", "rho_kc": 8.0, "rho_p": 2.0, "rho_min": 0.003, "alpha": 1.5, "beta": 1.0}
W = {
    'P': {},
    'S0': dict(STEEP, couple='rankjit', rj_s=0.0),
    'S2': dict(STEEP, couple='rankjit', rj_s=2.0),
    'Sx': dict(STEEP, couple='shuffle'),
}
W['J2'] = dict(STEEP, couple='jitter', jitter_sd=2.0)
W['J3'] = dict(STEEP, couple='jitter', jitter_sd=3.0)
W['T'] = dict(STEEP, alpha=1.0, couple='rankjit', rj_s=6.0, struct_seed=2002)
