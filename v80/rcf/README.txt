False combinational dependencies from merged blocks in llhd-lower-processes, 2026-12-01
=====================================================================================
Symptom: snitch_icache l0_to_bypass in_valid[i] structurally read in_ready[i] (through the stream_arbiter it feeds), a
combinational loop that does not exist in the RTL; the image model then oscillated (static hazard) and livelocked at clock 562
of the Snitch kernel run on the compute tile.

Cause: LowerProcesses calls simplifyRegions() on the new llhd.combinational body with block merging on. Structurally
identical blocks of different case arms (e.g. "if (rdy) st_d = 2" in one arm, "if (rspv) ... st_d = 3" in another, both
"cond_br %x, ^set, ^join") are merged into one block whose condition becomes a block argument. RemoveControlFlow then
turns that argument into a mux over the arms' conditions, and every value forwarded through the merged block reads all of
them: pop = (st==2) & rspv came out as and(..., mux(st==1&!full, rdy, mux(st==2, rspv, vin)), ...).

Fix: simplifyRegions(..., /*mergeBlocks=*/false) in LowerProcesses.cpp. The canonicalizer that runs before
llhd-remove-control-flow in the pipelines does not merge these blocks in our runs (rcf1 checked with the full pipeline).

Regression: run.sh CIRCT_VERILOG (rcf1.sv, cone.py checks the structural input cone of each output). Before the fix: FAIL
(pop reads rdy, vin); after: PASS. Standalone l0_to_bypass (4 ports, real snitch_icache source): word-level SCC
1 SCC / 59 nets before, 0 after; model vs xsim unchanged (39 differences, all in in_data_o, the known if(x) gap).
