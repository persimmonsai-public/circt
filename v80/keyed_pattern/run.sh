#!/bin/bash
# Regression for the slang keyed-pattern fix (slang-keyed-pattern.patch, applied to build/_deps/slang-src on branch
# fix-keyed-packed-pattern): every output of kp3.sv must equal the reference simulator line (xsim, IEEE 1800).
# usage: run.sh [circt-verilog]   ->  PASS / FAIL
D=$(cd $(dirname $0) && pwd); CV=${1:-$D/../../build/bin/circt-verilog}
EXP="RES 42 42 6c df 42 1234 42 42 a 66 aa abc"   # xsim 2025.1 (tb3.sv), 2026-12-01
GOT=$($CV --ir-hw --top kp3 $D/kp3.sv | python3 -c '
import re,sys
t=sys.stdin.read(); m=re.search(r"hw.module @kp3\(.*?hw.output (.*?) :", t, re.S); b=m.group(0)
c={x.group(1):(int(x.group(2))%(1<<int(x.group(3))),int(x.group(3))) for x in re.finditer(r"(%[\w.-]+) = hw.constant (-?\d+) : i(\d+)", b)}
s=re.search(r"hw.module private @kp3_sub.*?hw.constant (-?\d+) : i4", t, re.S); sub="%x" % (int(s.group(1)) % 16)
print("RES", " ".join(("%0*x" % ((c[v.strip()][1]+3)//4, c[v.strip()][0])) if v.strip() in c else sub for v in m.group(1).split(",")))')
echo "$GOT"; [ "$GOT" = "$EXP" ] && echo PASS || { echo "FAIL (expected $EXP)"; exit 1; }
