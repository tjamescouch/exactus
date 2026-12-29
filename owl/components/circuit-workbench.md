# circuit-workbench

zero-backend static browser workbench (`viewer/index.html`) for painting partial or noisy truth tables, watching live webgpu walsh-polynomial recovery, inspecting extracted logic gates, and opening synthesized verilog in `owaveform`.

## state

- truth-table grid state: input width `n` (`1 <= n <= 6`), output width `m` (`1 <= m <= 8`), port names, per-row output cells in `{'0', '1', '?'}`, highest polynomial degree cap, deterministic row-masking coverage slider, bit-flip noise slider, and PRNG seed
- preset catalog (`14` one-click circuits spanning elementary gates, `HA`/`FA`/`RA2` adders, 2-bit ALU, and 4-bit BCD seven-segment `a..g` with `10..15` don't-cares)
- live solver telemetry: active compute backend indicator (`WebGPU` or `JS CPU`), epoch counter, residual loss, design-matrix `sigma_min` conditioning score, and live Walsh-Fourier monomial spectrum weights
- recovered hardware views: `DNF` / `ANF` / `Auto` equations per output bit, SVG combinational gate schematic, syntax-highlighted IEEE 1364-2005 Verilog module, self-checking `_tb.v` testbench, and compressed `#tt=` URL hash payload

## capabilities

- edit truth-table cells interactively via pointer click, keyboard navigation (`Space` cycle, arrow keys, `0`, `1`, `?`), or pasted CSV, Markdown, or raw binary tables inside an accessible ARIA grid (`role="gridcell"`, `[data-row]`, `[data-bit]`)
- mask rows randomly to fractional supervision coverage or inject repeatable bit-flip noise to test partial-supervision identifiability and low-degree regularization live
- execute `.sel`-lowered WebGPU WGSL compute passes (falling back automatically to the `.sel`-lowered JavaScript solver when WebGPU is absent or fails mid-fit) while plotting Walsh monomial weights on a phosphor stem scope
- report `sigma_min` conditioning alongside per-cell mismatch outlines and explicit non-uniqueness notices whenever `sigma_min == 0`
- render an inspectable combinational gate schematic (`INV`, `AND`, `OR`, `XOR`) alongside downloadable `.v` and `_tb.v` files, shareable URL hash state, and a one-click link opening both module and testbench in `owaveform` [partial: direct outbound link targets owaveform only because ologic has no published web URL contract yet]

## interfaces

exposes:
- static zero-backend web application at `viewer/index.html` deployable to GitHub Pages
- accessible `[data-row="<int>"][data-bit="<int>"]` ARIA truth-table grid and URL hash state
- outbound `owaveform` simulation bundle handoff

depends on:
- [walsh-polynomial-solver](walsh-polynomial-solver.md)
- [logic-extractor-and-verilog](logic-extractor-and-verilog.md)

## invariants

- runs `100%` client-side as static assets with zero backend servers and zero runtime telemetry
- every truth-table edit or preset switch cancels or supersedes stale in-flight solver frames so the spectrum scope, schematic, and Verilog output always match the visible table
- WebGPU unavailability or mid-fit device loss transitions transparently to the JavaScript solver and produces the exact same verified Boolean formulas and Verilog RTL
- `EXACT` appears only when at least one cell is specified and `100%` of specified (`'0'` and `'1'`) cells match the extracted gates; insufficient degree caps, noisy conflicts, or empty `'?'` tables never display `EXACT`
