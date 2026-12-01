#!/usr/bin/env python3
"""mlir_norm.py IN.mlir OUT.mlir : normalise the one nondeterminism seen in circt-verilog stage-1 output: the order of the destination
operands of `llhd.wait ... (observed), ^bbN(dest)` (the previous-value samples of clk / reset) and therefore of ^bbN's block arguments.
Each such wait gets its dest operands in observed-list order; the block arguments keep their names by position and every use inside the
process is renamed accordingly. Two outputs equal after normalisation are the same program up to that alpha-renaming."""
import re, sys
L = open(sys.argv[1]).read().split('\n')
W = re.compile(r'llhd\.wait (?:yield \([^)]*\), )?\(([^:)]*) : [^)]*\), \^(bb\d+)\(([^:)]*) : ([^)]*)\)')
nfix = 0
i = 0
while i < len(L):
    m = W.search(L[i])
    if m:
        obs = [x.strip() for x in m.group(1).split(',')]; bb = m.group(2); dest = [x.strip() for x in m.group(3).split(',')]
        if sorted(dest) == sorted(obs) and dest != obs and len(set(dest)) == len(dest):
            # find the header of ^bb and the end of the process (brace depth from the wait line's enclosing process)
            j = i + 1
            while not L[j].lstrip().startswith('^%s(' % bb): j += 1
            hm = re.match(r'(\s*\^%s\()(.*?)(\):.*)' % bb, L[j]); args = [a.split(':')[0].strip() for a in hm.group(2).split(',')]
            # new dest order = obs; the arg that received dest[k] must now be the arg at position obs.index(dest[k])
            ren = {args[k]: args[obs.index(dest[k])] for k in range(len(dest))}
            k = j + 1; depth = 0
            while True:
                s = L[k]
                if depth == 0 and (re.match(r'\s*\}', s) or re.match(r'\s*\^bb\d+\(', s) and False): break
                depth += s.count('{') - s.count('}')
                if depth < 0: break
                L[k] = re.sub(r'%[\w.$-]+', lambda mm: ren.get(mm.group(0), mm.group(0)), s); k += 1
            L[i] = L[i][:m.start(3)] + ', '.join(obs) + L[i][m.end(3):]
            nfix += 1
    i += 1
open(sys.argv[2], 'w').write('\n'.join(L))
print('normalised waits:', nfix, file=sys.stderr)
