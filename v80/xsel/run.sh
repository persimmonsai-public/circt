#!/bin/bash
# IEEE 1800 11.5.1 x-index write regression (v80, 2026-12-02). usage: run.sh CIRCT_VERILOG -> PASS / FAIL
# A procedural write through a packed bit / part-select whose index has an x or z bit writes nothing. MooreToCore gives the
# drive an "index known" enable `icmp ceq (i | ~i), '1 {v80.xsel}` (the or / icmp keep the tag so the two-state folds leave
# them alone) and Mem2Reg muxes the WHOLE slot on it (a field mux alone still lets the x shift-and-mask spoil every bit).
# xsel.sv: demux / c / w (always_comb) and q (always_ff) must each be a mux selected by a v80.xsel compare whose other
# arm is the unwritten value; V80_NO_XSEL_GUARD=1 must give the plain shift-and-mask (no tag).
set -e; D=$(cd $(dirname $0) && pwd)
OUT=$($1 --ir-hw --top xsel $D/xsel.sv 2>/dev/null)
python3 - "$OUT" <<'PY'
import re, sys
t = sys.argv[1]
g = set(re.findall(r'(%\w+) = comb\.icmp ceq .*\{v80\.xsel\}', t))
mux = [m for m in re.findall(r'(%\w+) = comb\.mux (?:bin )?(%\w+),', t) if m[1] in g]
print('guards %d, whole-value muxes on a guard %d' % (len(g), len(mux)))
sys.exit(0 if len(g) >= 2 and len(mux) >= 4 else 1)
PY
n=$(V80_NO_XSEL_GUARD=1 $1 --ir-hw --top xsel $D/xsel.sv 2>/dev/null | grep -c 'v80.xsel' || true)
echo "with V80_NO_XSEL_GUARD=1: $n tagged ops"; [ "$n" = 0 ] && echo PASS || { echo FAIL; exit 1; }
