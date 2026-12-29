# constraints

global mathematical, verification, deployment, and scientific honesty rules for exactus.

## single-source `.sel` lowering

> express the browser-targeted `+-1` walsh-polynomial forward pass, regularized loss, and parameter gradients once in `sel/exactus.sel` and lower them via `sel2metal` (`src/live.py`) to WebGPU WGSL, JavaScript fallback, and Metal/C++ rather than hand-maintaining divergent shader math.

- guard all Pascal combinadic tables against `uint32` overflow (`rows >= D + degree`, `cols = degree + 1`) so monomial rank and unrank indices agree identically across Python, C++/Metal, JavaScript, and WebGPU WGSL

## zero-backend static workbench

- deploy `viewer/index.html` as a static site on GitHub Pages with zero backend servers, zero cloud compute dependencies, and zero external runtime telemetry
- render interactive truth-table cells as an accessible ARIA grid with deterministic `[data-row]` and `[data-bit]` attributes and full keyboard navigation (`Space`, arrow keys, `0`, `1`, `?`)
- emit combinational IEEE 1364-2005 (`iverilog -g2005 -Wall`, latch-free in `yosys`) Verilog modules and self-checking `_tb.v` testbenches that open directly in `owaveform` [partial: sel2rtl compiles .sel programs rather than ingesting Verilog, so emitted RTL is verified directly through iverilog, yosys, and owaveform]

## bit-exact boolean verification

- never claim exact circuit recovery from continuous MSE or cosine similarity alone; verify the extracted discrete `DNF`, `ANF`, and Verilog expressions bit-for-bit against every specified (`'0'` and `'1'`) truth-table cell (and exhaustive `2^n` tables in benchmark suites)
- report design-matrix conditioning (`sigma_min`) whenever fitting under partial supervision so under-determined truth tables (`sigma_min == 0`, where multiple circuits fit the specified cells) are distinguished from optimizer or degree-limit mismatches

## experimental archive honesty

- preserve the repository's top-of-README experimental research archive warning: state empirical label coverage, noise rates, bit widths, per-output minimization scope, and `sigma_min` conditioning plainly without overclaiming unproven mathematical guarantees or production EDA signoff
- keep the legacy high-dimensional combinadic and sparse-matrix-vector infrastructure subordinate to Boolean truth-table-to-circuit recovery
- license all source code, `.sel` programs, and specifications under MIT (`LICENSE`)
