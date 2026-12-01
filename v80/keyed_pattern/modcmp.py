import re, sys, hashlib, collections
def mods(p):
    M = {}; cur = None; buf = []
    for l in open(p):
        m = re.match(r'  hw\.module (?:private )?@([\w$.]+)', l)
        if m: cur = m.group(1); buf = [l]; continue
        if cur is not None:
            buf.append(l)
            if l.startswith('  }'): M[cur] = hashlib.md5(''.join(buf).encode()).hexdigest(); cur = None
    return M
F = [mods(p) for p in sys.argv[1:]]
names = set().union(*[set(m) for m in F])
for n in sorted(names):
    hs = [m.get(n, '-') for m in F]
    if len(set(hs)) > 1:
        g = {}; print('%-60s %s' % (n, ' '.join(g.setdefault(h, chr(65 + len(g))) if h != '-' else '-' for h in hs)))
print('modules', [len(m) for m in F])
