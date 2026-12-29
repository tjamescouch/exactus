# truth-table-to-rtl

recovers verified boolean equations and synthesizable verilog rtl from a partial or noisy truth table.

## flow

1. **ingest truth table**: the caller (cli benchmark or [circuit-workbench](../components/circuit-workbench.md)) supplies $n$ input bits, $m$ output bits, and a truth table whose rows are labeled `'0'`, `'1'`, or `'?'` (unobserved / don't-care) [partial: python cli scripts ingest partial and noisy tables; browser `[data-row][data-bit]` grid is not-implemented: webgpu browser workbench].
2. **encode & augment**: [walsh-polynomial-solver](../components/walsh-polynomial-solver.md) maps specified rows into $\{-1, +1\}^n$ (or $\{0, 1\}^{2n}$ with complements), optionally applies task-preserving symmetry orbits, and computes $\sigma_{\min}(\Phi)$ on the labeled design matrix to diagnose identifiability.
3. **fit sparse polynomial**: [walsh-polynomial-solver](../components/walsh-polynomial-solver.md) runs degree-stacked regularized regression across degrees $0 \dots K$ using native metal/cpu kernels or `.sel`-lowered webgpu wgsl shaders, shrinking spurious high-degree weights via soft-L1 thresholding [partial: metal/cpu solver implemented; `.sel` webgpu solver not-implemented: webgpu browser workbench].
4. **threshold & extract logic**: [logic-extractor-and-verilog](../components/logic-extractor-and-verilog.md) evaluates the fitted polynomial over all $2^n$ hypercube points, cuts binary predictions at optimal threshold $t^*$ (or $\operatorname{sign}$), and extracts both exact $GF(2)$ `ANF` via möbius transform and minimal `DNF` implicants via quine-mccluskey (`on_set` from predicted/known `1`s, `dc_set` from `'?'` rows where appropriate).
5. **verify boolean parity**: [logic-extractor-and-verilog](../components/logic-extractor-and-verilog.md) evaluates the extracted discrete boolean formula on every specified row (and against the full $2^n$ oracle in benchmark mode) to confirm bit-exact agreement before marking recovery exact.
6. **emit verilog & handoff**: [logic-extractor-and-verilog](../components/logic-extractor-and-verilog.md) emits a synthesizable ieee 1364-2005 verilog module and self-checking `_tb.v` testbench, and [circuit-workbench](../components/circuit-workbench.md) renders the gate schematic, offers `.v` download, and provides a one-click `owaveform` launch link [not-implemented: webgpu browser workbench].

## failure modes

- **rank-deficient partial supervision ($\sigma_{\min} \to 0$)**: when too few rows are labeled to uniquely identify degree-$K$ monomials, the solver reports low $\sigma_{\min}$ and outputs the lowest-degree regularized completion while flagging held-out ambiguity rather than claiming unique ground-truth recovery.
- **contradictory or noisy labels**: when flipped bits prevent zero-error separation at degree $K$, soft-L1 thresholding suppresses high-degree overfitting, `best_threshold_accuracy` selects the minimum-hamming-error cut, and mismatched rows are highlighted explicitly.
- **pascal `uint32` overflow**: if $(D, K)$ exceeds 32-bit binomial capacity, `build_pascal` aborts immediately with `OverflowError` before dispatching native or gpu kernels.
- **webgpu unavailable**: if the browser lacks webgpu support, [circuit-workbench](../components/circuit-workbench.md) switches transparently to the `.sel`-lowered javascript solver without halting the flow [not-implemented: webgpu browser workbench].
