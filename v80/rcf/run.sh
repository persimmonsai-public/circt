#!/bin/bash
# RemoveControlFlow false-dependency regression (v80 fork, 2026-12-01). usage: run.sh CIRCT_VERILOG -> PASS / FAIL
# rcf1.sv has the l0_to_bypass (snitch_icache) shape: one always_comb, a case over a state, a nested if on a handshake input in
# one arm. Each output may only read the inputs of the arms that assign it: pop = (st==2) & rspv must not read rdy / vin;
# in_valid = (st==1) & !full must not read rdy / vin / rspv; rdy_o must not read any handshake input.
set -e; D=$(cd $(dirname $0) && pwd); T=$(mktemp -d); cd $T
$1 --ir-hw $D/rcf1.sv -o rcf1.mlir
python3 $D/cone.py rcf1.mlir pop=rdy,vin in_valid=rdy,vin,rspv rdy_o=rdy,vin,rspv
