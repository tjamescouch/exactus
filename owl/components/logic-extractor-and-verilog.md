# logic-extractor-and-verilog

extracts exact boolean formulas from fitted polynomial models, verifies truth-table parity, and emits synthesizable combinational ieee 1364-2005 verilog rtl with self-checking testbenches.

## state

- thresholded binary predictions over `{0, 1}^{2^n}` cut at optimal decision threshold (or `sign` in `+-1` encoding), partitioned into `on_set`, `off_set`, and `dc_set` (`'?'` don't-care rows)
- extracted per-output discrete logic representations:
  - direct thresholded polynomial clauses with idempotent power collapse (`x_j^2 -> x_j`) and contradiction pruning (`x_j * ~x_j -> 0`)
  - minimal Disjunctive Normal Form (`DNF`) prime implicants and minimal cover via Quine-McCluskey and bounded Petrick/branch-and-bound cover search
  - exact Algebraic Normal Form (`ANF`) XOR-sum parity monomials over `GF(2)` via the fast binary Mobius transform
- verification summary: specified-cell match count, mismatch count, `sigma_min` conditioning score, cover-optimality flag, and exact bit-parity verdict
- emitted hardware bundle: combinational IEEE 1364-2005 Verilog module, self-checking `_tb.v` testbench with VCD dump hooks, and gate-level schematic graph

## capabilities

- sweep candidate midpoint thresholds across sorted polynomial logits to maximize Boolean classification accuracy on specified rows
- compute minimal sum-of-products (`DNF`) covers over `on_set` and optional `dc_set` don't-care minterms (matching `qm_minimize.py` term counts across exhaustive `1..4`-input tests and reporting explicitly if cover search hits its step budget on larger tables)
- compute exact `ANF` (`XOR`-sum of positive products) over `GF(2)` from any completed `2^n` binary truth table via the in-place binary Mobius transform
- evaluate `14` built-in single- and multi-output circuit presets (including `AND2`, `OR2`, `NAND2`, `NOR2`, `XOR2`, `XNOR2`, `MAJ3`, `MUX3`, `PAR3`, `HA`, `FA`, `RA2`, 2-bit ALU, and 4-bit BCD seven-segment `a..g`) across both browser and CLI (`tools/export_rtl.mjs`, `bench_logic.py`)
- emit latch-free combinational IEEE 1364-2005 Verilog RTL (including explicit warning comments when recovered logic has non-zero mismatches on specified cells) paired with a self-checking `_tb.v` testbench that asserts every specified `'0'` and `'1'` cell while leaving `'?'` cells unconstrained
- factor common subexpressions across multiple output columns simultaneously to share internal `AND`/`XOR` gates and minimize joint `LUT4` count [not-implemented: multi-output shared-subexpression logic synthesis minimizing joint LUT4 / gate fan-in across output columns]
- infer state encodings, flip-flop registers, and next-state combinational transition logic from multi-cycle sequential input/output trace tables [not-implemented: sequential finite-state-machine (FSM) synthesis from input/output trace tables]

## interfaces

exposes:
- browser and Node ES modules (`viewer/logic.mjs`, `viewer/verilog.mjs`, `viewer/schematic.mjs`) and CLI exporter (`tools/export_rtl.mjs`)
- Python minimization, `ANF`/`DNF` validation, and partial-supervision benchmark scripts (`qm_minimize.py`, `boolean_validate.py`, `boolean_validate_parity.py`, `bench_logic.py`, `seven_segment_recovery.py`)

depends on:
- [walsh-polynomial-solver](walsh-polynomial-solver.md) for fitted polynomial weights and truth-table predictions
- `iverilog` / `vvp`, `yosys` (optional offline verifiers), and `owaveform` for simulation and VCD waveform inspection

## invariants

- the binary Mobius `ANF` transform is an exact involution over `GF(2)^{2^n}`: evaluating the extracted `ANF` modulo `2` reproduces every bit of the completed binary table
- `DNF` minimization covers `100%` of `on_set` minterms and `0%` of `off_set` minterms, never selecting prime implicants that cover only `dc_set`
- recovery is marked `EXACT` if and only if at least one cell is specified and `100%` of specified (`'0'` and `'1'`) cells match the extracted gate formula (`wrong == 0`)
- emitted Verilog modules compile cleanly with zero warnings under `iverilog -g2005 -Wall` and synthesize with zero inferred latches
