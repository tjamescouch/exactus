# constraints

## single-source `.sel` lowering

- express the browser-targeted $\pm 1$ walsh-polynomial forward pass, regularized loss, and parameter gradients once in `sel/exactus.sel` and lower them via `sel2metal` to webgpu wgsl, javascript fallback, and metal/c++ rather than hand-maintaining divergent shader math [not-implemented: webgpu browser workbench]
- guard all pascal combinadic tables against `uint32` overflow (`rows >= D + degree`, `cols = degree + 1`) so monomial rank/unrank indices agree identically across python, c++/metal, javascript, and wgsl

## zero-backend static workbench

- `viewer/index.html` must deploy as a purely static site on github pages with zero backend servers, zero cloud compute dependencies, and zero external runtime telemetry [not-implemented: webgpu browser workbench]
- interactive truth-table cells must use accessible aria grid markup with deterministic `[data-row]` and `[data-bit]` attributes and full keyboard navigation [not-implemented: webgpu browser workbench]
- emitted verilog modules and self-checking testbenches must conform to synthesizable combinational ieee 1364-2005 (`iverilog -g2005`) and interoperate cleanly with `owaveform` and `sel2rtl` [not-implemented: webgpu browser workbench]

## bit-exact boolean verification

- never claim exact circuit recovery from continuous mse or cosine similarity alone; verify the extracted discrete `DNF`, `ANF`, or verilog expression bit-for-bit against every specified truth-table row (and exhaustive $2^n$ tables in benchmark suites)
- report design-matrix conditioning ($\sigma_{\min}$) whenever fitting under partial supervision so under-determined truth tables are distinguished from optimizer failures

## experimental archive honesty

- preserve the repository's experimental research archive framing: state empirical coverage, noise rates, bit widths, and $\sigma_{\min}$ conditioning plainly without overclaiming unproven mathematical guarantees or production eda signoff
- keep the legacy high-dimensional combinadic/spmv infrastructure subordinate to the boolean truth-table-to-circuit recovery story
