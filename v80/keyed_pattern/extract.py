# extract.py IN.mlir OUT.mlir mod1,mod2 : the named hw.modules plus hw.module.extern stubs for every module they instantiate
import re, sys
L = open(sys.argv[1]).read().split('\n'); want = sys.argv[3].split(',')
M = {}; i = 0
while i < len(L):
    m = re.match(r'  hw\.module (?:private )?@([\w$.]+)', L[i])
    if m:
        j = i
        while not L[j].startswith('  }'): j += 1
        M[m.group(1)] = (i, j); i = j
    i += 1
body = []; refs = set()
for n in want:
    a, b = M[n]; body += L[a:b + 1]
    for l in L[a:b + 1]:
        for r in re.findall(r'hw\.instance "[^"]*" (?:sym @\S+ )?@([\w$.]+)', l): refs.add(r)
stubs = []
for r in sorted(refs - set(want)):
    h = L[M[r][0]]; assert h.rstrip().endswith('{'), h
    stubs.append(re.sub(r'hw\.module (private )?', 'hw.module.extern ', h.rstrip()[:-1].rstrip()))
head = [l for l in L[:5] if l.startswith('module')]
open(sys.argv[2], 'w').write('\n'.join(['module {'] + stubs + body + ['}']) + '\n')
print(len(refs), 'refs', len(stubs), 'stubs')
