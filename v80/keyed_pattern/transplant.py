# transplant.py BASE.mlir DONOR.mlir OUT.mlir mod1,mod2 : BASE with the named hw.module definitions taken verbatim from DONOR
import re, sys
def split(p):
    L = open(p).read().split('\n'); M = {}; i = 0
    while i < len(L):
        m = re.match(r'  hw\.module (?:private )?@([\w$.]+)', L[i])
        if m:
            j = i
            while not L[j].startswith('  }'): j += 1
            M[m.group(1)] = (i, j)
            i = j
        i += 1
    return L, M
B, BM = split(sys.argv[1]); D, DM = split(sys.argv[2]); want = sys.argv[4].split(',')
out = []; i = 0; rep = {BM[n][0]: n for n in want}
while i < len(B):
    if i in rep:
        n = rep[i]; a, b = DM[n]; out += D[a:b + 1]; i = BM[n][1] + 1; continue
    out.append(B[i]); i += 1
open(sys.argv[3], 'w').write('\n'.join(out))
