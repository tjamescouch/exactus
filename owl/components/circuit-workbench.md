# circuit-workbench

zero-backend static browser workbench (`viewer/index.html`) for painting partial or noisy truth tables, watching live webgpu walsh-polynomial recovery, inspecting extracted logic gates, and opening synthesized verilog in `owaveform`.

## state

- truth-table grid state: input width `n` (`1 <= n <= 6`), output width `m` (`1 <= m <= 8`), port names, per-row output cells in `{'0', '1', '?'}`, highest polynomial degree cap (`0..n`, `n` unless lowered), share of rows kept (`5..100%`), share of bits flipped (`0..30%`), and PRNG seed (`0..999999`)
- preset catalog (`14` one-click circuits spanning elementary gates, `HA`/`FA`/`RA2` adders, 2-bit ALU, and 4-bit BCD seven-segment `a..g` with `10..15` don't-cares)
- live solver telemetry: active compute backend indicator (`WebGPU` or `JS CPU`), epoch counter, residual loss, design-matrix `sigma_min` conditioning score, and live Walsh-Fourier monomial spectrum weights
- recovered hardware views: `DNF` / `ANF` / `Auto` equations per output bit, SVG combinational gate schematic, syntax-highlighted IEEE 1364-2005 Verilog module, self-checking `_tb.v` testbench, and compressed `#tt=` URL hash payload

## capabilities

- edit truth-table cells interactively via pointer click, keyboard navigation (`Space` cycle, arrow keys, `0`, `1`, `?`), or pasted CSV, Markdown, or raw binary tables inside an accessible ARIA grid (`role="gridcell"`, `[data-row]`, `[data-bit]`)
- mask rows randomly to fractional supervision coverage or inject repeatable bit-flip noise to test partial-supervision identifiability and low-degree regularization live. masking hides whole rows and keeps at least one; the same seed repeats the same choice, and a larger share keeps every row a smaller one kept
- execute `.sel`-lowered WebGPU WGSL compute passes (falling back automatically to the `.sel`-lowered JavaScript solver when WebGPU is absent or fails mid-fit) while plotting Walsh monomial weights on a phosphor stem scope
- read a pasted table with inputs first, highest bit first, splitting inputs from outputs by the first rule that applies. the last two are guesses, and the page says how it read the table:
  1. a mark (`|`, `->`, `=>`, `:`, `=`) in every row, unless the table is Markdown
  2. the grid's current widths, if they fit and tell every row apart
  3. the fewest leading columns that tell every row apart
  4. outputs alone for rows `0, 1, 2, ...`, if the number of rows is a power of two
- refuse a pasted table by name, leaving the grid as it was: more than `6` inputs or `8` outputs, rows of unequal length, a cell below the first row that is not `0`, `1` or an open mark (`?`, `x`, `*`, `-`), or an input combination given twice, even with equal outputs. without a mark, `2`, `4`, `8`, ... rows that no leading columns tell apart are outputs alone (rule 4), one digit per output: the four rows `00`, `10`, `10`, `01` are a half adder's outputs, not a row given twice. on a single line, `00 10 10 01` is one output for `8` rows. the page and `tools/export_rtl.mjs` both say so
- report `sigma_min` conditioning alongside per-cell mismatch outlines and explicit non-uniqueness notices whenever `sigma_min == 0`
- work out the gates in a worker, so that the page goes on answering while a search takes seconds; a newer table stops the search for an older one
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
- every truth-table edit or preset switch cancels or supersedes stale in-flight solver frames. until the new fit is done, the previous circuit is dimmed and its downloads and `owaveform` link are disabled; after it, the spectrum scope, schematic, and Verilog output match the visible table
- WebGPU unavailability or mid-fit device loss transitions transparently to the JavaScript solver and produces the exact same verified Boolean formulas and Verilog RTL. every WebGPU fit is repeated in JavaScript; if any recovered cell differs, the page shows the JavaScript result and says so
- `EXACT` appears only when every output has at least one specified cell and `100%` of specified (`'0'` and `'1'`) cells match the extracted gates; insufficient degree caps, noisy conflicts, or empty `'?'` tables never display `EXACT`
