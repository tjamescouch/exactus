# truth-table-to-rtl

recovers verified boolean equations and synthesizable verilog rtl from a partial or noisy truth table.

## flow

1. caller (`tools/export_rtl.mjs`, Python benchmark, or [circuit-workbench](../components/circuit-workbench.md)) supplies `n` input bits, `m` output bits, and a truth table whose cells are labeled `'0'`, `'1'`, or `'?'` (unobserved / don't-care).
2. [walsh-polynomial-solver](../components/walsh-polynomial-solver.md) maps specified rows into `{-1, +1}^n` (or `{0, 1}^{2n}` with complements), optionally applies symmetry-preserving row orbits in offline benchmarks, and computes rank and `sigma_min` on the labeled Walsh design matrix.
3. [walsh-polynomial-solver](../components/walsh-polynomial-solver.md) fits a regularized low-degree Walsh polynomial up to degree `K` on WebGPU, Metal, or CPU, shrinking spurious coefficients via soft-L1 thresholding.
4. [logic-extractor-and-verilog](../components/logic-extractor-and-verilog.md) evaluates the fitted polynomial across all `2^n` hypercube points, thresholds binary predictions, and extracts minimal `DNF` implicants (treating `'?'` cells as don't-cares when free) and exact `GF(2)` `ANF` parity polynomials.
5. [logic-extractor-and-verilog](../components/logic-extractor-and-verilog.md) evaluates the extracted discrete gate formula against every specified `'0'` and `'1'` cell to verify bit-exact agreement before marking recovery `EXACT`.
6. [logic-extractor-and-verilog](../components/logic-extractor-and-verilog.md) emits a combinational IEEE 1364-2005 Verilog module and self-checking `_tb.v` testbench, and [circuit-workbench](../components/circuit-workbench.md) renders the gate schematic, updates the shareable URL hash, and offers `.v` download or one-click launch in `owaveform`.

## failure modes

- rank-deficient partial supervision (`sigma_min == 0`): when too few cells are specified to uniquely determine all degree-`K` monomials, [circuit-workbench](../components/circuit-workbench.md) states explicitly that other circuits also fit the specified cells rather than claiming unique ground-truth recovery.
- degree cap too low or noisy label conflicts: when specified cells cannot be separated without error at degree `K` (such as `XOR2` capped at degree `1`), `wrong > 0` cells are outlined and counted, `EXACT` is withheld, and emitted Verilog includes an explicit mismatch warning comment.
- Pascal `uint32` overflow: if `(D, K)` exceeds 32-bit binomial capacity, Pascal table construction aborts immediately with an overflow error before kernel dispatch.
- WebGPU absent or lost mid-fit: [circuit-workbench](../components/circuit-workbench.md) switches automatically to the `.sel`-lowered JavaScript solver without interrupting circuit recovery.
