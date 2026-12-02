#!/usr/bin/env python3
"""cone.py OUT.mlir OUTPUT=in1,in2.. ... : the module inputs each hw.output port reads structurally (SSA cone); FAIL if a listed
input is in the cone of that output (a false combinational dependency), else PASS."""
import re, sys
s = open(sys.argv[1]).read()
hdr = re.search(r'hw\.module @\w+\(([^)]*)\)', s).group(1)
ins = re.findall(r'in %(\w+)', hdr); outs = re.findall(r'out (\w+)', hdr)
defs = {}
for l in s.split('\n'):
    m = re.match(r'\s*(%[\w.$-]+) = (.*)', l)
    if m: defs[m.group(1)] = re.findall(r'%[\w.$-]+', m.group(2))
ov = re.findall(r'%[\w.$-]+', re.search(r'hw\.output (.*?) :', s).group(1))
def cone(v, seen):
    if v in seen: return
    seen.add(v)
    for u in defs.get(v, []): cone(u, seen)
ok = True
for spec in sys.argv[2:]:
    o, bad = spec.split('='); seen = set(); cone(ov[outs.index(o)], seen)
    rd = sorted(i for i in ins if '%' + i in seen); hit = [b for b in bad.split(',') if b in rd]
    print('%s reads %s%s' % (o, ','.join(rd), ('  FALSE DEPENDENCY on ' + ','.join(hit)) if hit else ''))
    ok &= not hit
print('PASS' if ok else 'FAIL')
