# differential-verification

verifies numerical agreement of `.sel`-lowered polynomial solvers and bit-exact boolean parity of extracted logic and emitted verilog rtl across all backends.

## flow

1. **compile single-source `.sel` kernels**: `sel2metal` compiles `sel/exactus.sel` into webgpu wgsl compute shaders, javascript reference modules, and native metal/c++ kernels from the same algebraic forward and gradient expressions [not-implemented: webgpu browser workbench].
2. **cross-check polynomial weights & logits**: given identical seeded initial weights, $\pm 1$ truth-table batches, and hyperparameters ($\lambda$, $g_{\max}$, $\tau$, learning rate, epochs), the test harness runs the python/metal reference solver in [walsh-polynomial-solver](../components/walsh-polynomial-solver.md) alongside the `.sel`-lowered javascript and webgpu solvers and asserts `float32` numerical parity (`max_abs_err < 1e-5` per step, identical thresholded $\operatorname{sign}(\hat{y})$ across all $2^n$ rows) [partial: `tests/test_teacher_recovery.py` verifies native teacher recovery; cross-backend `.sel` parity harness is not-implemented: webgpu browser workbench].
3. **verify extracted `DNF` and `ANF` equivalence**: [logic-extractor-and-verilog](../components/logic-extractor-and-verilog.md) evaluates both the quine-mccluskey `DNF` cover and the $GF(2)$ möbius `ANF` polynomial over all $2^n$ inputs and asserts bit-exact equality with the thresholded truth table across canonical benchmarks (`AND2`, `OR2`, `XOR2`, `XNOR2`, `NAND2`, `NOR2`, `MAJ3`, `MUX3`, `PAR3`, `HA`, `FA`, `RA2`, and 10-digit seven-segment `a..g`).
4. **simulate emitted verilog rtl**: `iverilog` compiles the emitted ieee 1364-2005 `.v` module together with its generated self-checking `_tb.v` testbench, runs `vvp` across all $2^n$ input vectors, verifies zero assertion failures, and produces a valid `.vcd` waveform loadable by `owaveform` and compatible with `sel2rtl` [not-implemented: webgpu browser workbench].

## failure modes

- **float32 drift near zero threshold**: if slight `float32` reduction-order differences between wgsl and cpu shift a near-zero weight across $\tau$, soft-thresholding and margin checks fail the parity test unless the training schedule achieves a clean classification margin away from zero.
- **syntactic or non-synthesizable verilog emission**: if port widths, identifier escaping, or combinational `assign` expressions violate ieee 1364-2005, `iverilog -g2005 -Wall` exits nonzero and fails verification [not-implemented: webgpu browser workbench].
- **spurious don't-care mismatch**: if testbench assertions check `'?'` (don't-care) rows against arbitrary `0` placeholders instead of masking them, simulation reports false negatives; the generated `_tb.v` only asserts bit-exactness on specified `'0'` and `'1'` rows [not-implemented: webgpu browser workbench].
