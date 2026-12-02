#!/bin/bash
# Memory inference regression (v80, 2026-12-01). usage: run.sh CIRCT_VERILOG -> PASS / FAIL
# Arrays written without a reset must stay seq.firmem:
#   v2: plain enabled write; v4: read-modify-write; v3: read-modify-write with a per-bit for loop (the SRAM emulation model
#   shape, ln04lpp_*_emulation.v). The IEEE if/case change once lost v3 (loop condition wrapped in a case-equality compare).
set -e; D=$(cd $(dirname $0) && pwd); ok=1
for t in v2 v3 v4; do
  n=$($1 --ir-hw $D/$t.sv 2>/dev/null | grep -c 'seq.firmem ' || true)
  echo "$t firmem $n"; [ "$n" = 1 ] || ok=0
done
[ $ok = 1 ] && echo PASS || { echo FAIL; exit 1; }
