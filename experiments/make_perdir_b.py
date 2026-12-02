# make_perdir_b.py (2026-11-30): creates scripts/omni/an_perdir_b.py from an_perdir.py with (a) the model specs taken from the environment variable PERDIR_SPECS (JSON {"mse":..,"pw":..,"snr":..}),
# (b) the output directory perdir_<PERDIR_TAG>, (c) the headline check against the expected values skipped when PERDIR_SKIP_EXPECTED=1.  The original script is not modified.
import re
P = '${PROJECT}/scripts/omni'
s = open(P + '/an_perdir.py', encoding='utf-8').read()
def rep(old, new):
    global s
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
rep("OUT = PB.ARCH / 'perdir'", "OUT = PB.ARCH / ('perdir_' + os.environ.get('PERDIR_TAG', 'x'))")
rep("    return {'mse': 'ea_mse', 'pw': 'ea_pw12', 'snr': 'em_t' if fold == 5 else 'ea_full'}[model]",
    "    sp = json.loads(os.environ['PERDIR_SPECS'])\n    return sp[model]")
rep("        exp = EXPECTED[m][F]\n", "        exp = head_pb[m]['score'] if os.environ.get('PERDIR_SKIP_EXPECTED') == '1' else EXPECTED[m][F]\n")
open(P + '/an_perdir_b.py', 'w', encoding='utf-8').write(s)
print('written', P + '/an_perdir_b.py')
