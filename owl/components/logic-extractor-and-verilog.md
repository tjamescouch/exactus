# logic-extractor-and-verilog

extracts exact boolean formulas from fitted polynomial models, verifies truth-table parity, and emits synthesizable ieee 1364-2005 verilog rtl with self-checking testbenches.

## state

- thresholded truth table: binary predictions $\hat{y} \in \{0, 1\}^{2^n}$ cut at optimal decision threshold $t^*$ (or $\operatorname{sign}(\hat{y})$ in $\pm 1$ encoding), partitioned into `on_set`, `off_set`, and `dc_set` (don't-care rows)
- extracted logic forms:
  - direct thresholded polynomial clauses with idempotent power collapse ($x_j^2 \to x_j$) and contradiction pruning ($x_j \cdot \neg x_j \to 0$)
  - minimal disjunctive normal form (`DNF`) prime implicants and minimal cover from quine-mccluskey and petrick's method
  - exact algebraic normal form (`ANF`) parity monomials over $GF(2)$ from in-place subset möbius transform
- verification report: full $2^n$ accuracy, held-out row accuracy, balanced accuracy, $\sigma_{\min}$ conditioning score, and exact bit-parity pass/fail flag
- emitted hdl bundle: synthesizable ieee 1364-2005 verilog module source, self-checking `_tb.v` testbench source with `$dumpfile` / `$dumpvars` vcd hooks, and gate-level netlist metadata [not-implemented: webgpu browser workbench]

## capabilities

- sweep candidate midpoint cuts across sorted polynomial logits to find the threshold $t^*$ maximizing boolean classification accuracy
- simplify raw polynomial terms into readable literals (`x0`, `¬x0`) by collapsing repeated indices and discarding contradictory products
- compute exact minimal sum-of-products (`DNF`) covers over `on_set` and optional `dc_set` don't-care minterms using quine-mccluskey prime implicant generation and petrick's method (`n <= 8`)
- compute exact `ANF` (`⊕` / xor-sum of positive products) over $GF(2)$ from any $2^n$ binary truth table via the fast binary möbius transform
- evaluate single-output and multi-output circuit benchmarks including elementary gates (`AND2`, `OR2`, `NAND2`, `NOR2`, `XOR2`, `XNOR2`, `MAJ3`, `MUX3`, `PAR3`), compositional adders (`HA`, `FA`, `RA2`), and 4-bit bcd seven-segment decoders (`a..g`)
- verify bit-exact parity against exhaustive $2^n$ truth tables or labeled/held-out truth-table partitions and serialize reproducible `.csv` and `.json` benchmark logs
- emit synthesizable combinational ieee 1364-2005 verilog rtl (`module`, `input`, `output`, `assign`) from minimized `DNF` or `ANF` equations alongside a self-checking verilog testbench compatible with `iverilog`, `sel2rtl`, and `owaveform` [not-implemented: webgpu browser workbench]

## interfaces

exposes:
- `qm_minimize.minimize_to_dnf(n, on_set, dc_set)` and `qm_minimize.literals_to_str(lits)` - exact sum-of-products minimization
- `boolean_validate.extract_dnf(model, tau)` - direct polynomial clause extraction
- `boolean_validate_parity.anf_from_truth_table(y01)` and `anf_terms_from_coeffs(a, n_bits)` - exact $GF(2)$ algebraic normal form extraction
- `bench_logic.py`, `compose_recovery.py`, `seven_segment_recovery.py`, and `boolean_noise_robust.py` - command-line verification and benchmark harnesses
- `emitVerilogModule(spec, logic)` and `emitVerilogTestbench(spec, table)` for browser and cli rtl export [not-implemented: webgpu browser workbench]

depends on:
- [walsh-polynomial-solver](walsh-polynomial-solver.md) for fitted polynomial weights and truth-table logits
- `iverilog` / `vvp` (optional offline verifier) and `owaveform` / `sel2rtl` conventions for rtl simulation and waveform inspection [not-implemented: webgpu browser workbench]

## invariants

- `anf_from_truth_table` is an exact involution over $GF(2)^{2^n}$: evaluating the emitted `ANF` polynomial modulo 2 reproduces every bit of the input binary table
- `minimize_to_dnf` covers 100% of `on_set` minterms and 0% of `off_set` minterms (`{0..2^n-1} \ (on_set ∪ dc_set)`), never choosing prime implicants that cover only `dc_set`
- exact recovery is claimed only when every specified (non-`?`) truth-table row matches bit-for-bit (`acc == 1.0`)
- emitted verilog modules contain purely combinational, synthesizable ieee 1364-2005 constructs with deterministic port ordering (`x[n-1:0]` or named inputs, `y[m-1:0]` or named outputs) and zero inferred latches [not-implemented: webgpu browser workbench]
