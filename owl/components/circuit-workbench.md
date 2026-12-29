# circuit-workbench

zero-backend static browser workbench (`viewer/index.html`) for painting partial or noisy truth tables, watching live webgpu walsh-polynomial recovery, inspecting extracted logic gates, and opening synthesized verilog in `owaveform`.

## state

- truth-table specification: input bit width $n$ (`1 <= n <= 6`), output bit width $m$ (`1 <= m <= 8`), port names, and per-row output cells in `{'0', '1', '?'}` (where `'?'` marks an unlabeled or don't-care entry) plus optional noise injection rate $\epsilon$
- preset library: one-click truth tables for elementary gates (`AND2`, `XOR2`, `MAJ3`, `MUX3`), arithmetic slices (`HA`, `FA`, `RA2`, 2-bit alu), and the 4-bit bcd seven-segment decoder (`a..g` with digits `10..15` as `'?'` don't-cares)
- live solver telemetry: active compute backend badge (`WebGPU` or `JS CPU`), epoch counter, residual mse, identifiability $\sigma_{\min}$, and current walsh-monomial spectrum weights $w_S$
- extracted circuit artifacts: minimized `DNF` and `ANF` equations per output bit, combinational gate schematic svg, synthesizable verilog rtl string, and self-checking `_tb.v` testbench string

## capabilities

- edit truth-table output cells interactively by clicking, keyboard toggling (`0` -> `1` -> `?`), or pasting csv/markdown/binary tables into an accessible aria grid exposing `[data-row]` and `[data-bit]` attributes
- randomly mask rows to fractional supervision coverage $p \in (0, 1]$ or flip bits at noise rate $\epsilon$ with a deterministic seed to test partial and noisy recovery live
- execute `.sel`-lowered webgpu wgsl compute passes (falling back automatically to pure javascript when `navigator.gpu` is unavailable) and render the evolving walsh-fourier monomial weights on a live phosphor stem scope
- display the design-matrix singular value $\sigma_{\min}$ alongside per-row match/mismatch indicators against the recovered boolean table
- render an inspectable gate-level schematic (`INV`, `AND`, `OR`, `XOR`) and syntax-highlighted ieee 1364-2005 verilog rtl + self-checking testbench
- copy or download `.v` and `_tb.v` files, encode shareable truth tables in the url hash, and launch `owaveform` directly via url hash payload or vcd-ready testbench bundle [partial: there is no link to `ologic`, which has no published page and no url format in code yet]

## interfaces

exposes:
- `viewer/index.html` - static github pages application requiring zero backend servers
- dom contract: `[data-row="<int>"][data-bit="<int>"]` interactive truth-table cells with `role="gridcell"` and aria state labels for keyboard and automated playwright testing
- url hash state `#tt=<encoded>` for deep-linking presets and custom truth tables, plus outbound `owaveform` handoff link

depends on:
- [walsh-polynomial-solver](walsh-polynomial-solver.md) lowered from `sel/exactus.sel` to webgpu wgsl and javascript
- [logic-extractor-and-verilog](logic-extractor-and-verilog.md) in-browser `DNF` / `ANF` extraction and ieee 1364-2005 verilog + testbench emitter

## invariants

- runs 100% client-side as static assets on github pages with zero server round-trips and zero runtime telemetry
- every truth-table edit or preset change cancels or supersedes stale in-flight solver frames so the phosphor stem scope, gate schematic, and verilog pane always reflect the current grid state
- when `navigator.gpu` is absent or adapter creation fails, the workbench falls back to the `.sel`-lowered javascript solver and produces the exact same verified boolean table and verilog output
- the UI never displays an `EXACT` verification badge unless 100% of specified (`'0'` and `'1'`) cells match the extracted gate logic; under-constrained (`\sigma_{\min} == 0`) or noisy conflicts clearly display residual mismatches
