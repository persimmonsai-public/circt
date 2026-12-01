Keyed assignment patterns on descending fixed arrays (slang forFixedArray), 2026-12-01
=======================================================================================
Bug: '{3: a, 0: b} for a [3:0] array put a at index 0 (mirrored). Positional patterns, ascending ranges and unpacked [N] arrays were right;
descending unpacked ([3:0]) arrays were mirrored too. Fix: slang-keyed-pattern.patch (slang branch fix-keyed-packed-pattern in
build/_deps/slang-src). Regression: run.sh (kp3.sv; expected line from xsim 2025.1 running tb3.sv).

Scan of the compute tile (all keyed patterns on descending fixed arrays that slang builds, SLANG_KEYED_SCAN instrumented build):
  compute_tile_inner_narrow.sv:239  bit[3:0][9:0]  axi_xbar Connectivity
  compute_tile_wide_xbars.sv:320    bit[4:0][7:0]  axi_xbar Connectivity
Nothing else in the tile's 559 source files.

Regenerating the tile source with the fix (v80_ct/share3): circt-verilog stage-1 output is not deterministic (order of the clk / reset
previous-value block arguments of llhd.wait, operand order of large variadic comb.or in snitch / snitch_fp_ss). mlir_norm.py removes the
first; modcmp.py compares modules: across 4 unfixed and 2 fixed runs only axi_xbar / axi_xbar_11 differ because of the fix (the other
differences are snitch, snitch_146, snitch_fp_ss, which differ from run to run). So the fixed source = the 2026-11-11 stage-1 output with
those two modules taken from a fixed run (transplant.py), and the 2026-11-11 tile_opt.mlir with the two modules re-run through
llhd_repass.sh on their own (extract.py; the same per-module run of the unfixed modules reproduces tile_opt.mlir's modules byte for byte).
