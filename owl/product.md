# exactus

recovers minimal logic gates and synthesizable verilog rtl from partial or noisy boolean truth tables using low-degree walsh-fourier polynomials.

## components

- [walsh-polynomial-solver](components/walsh-polynomial-solver.md) - embeds truth tables into $\pm 1$ walsh-pascal monomials and fits sparse low-degree polynomials across metal, cpu, and `.sel`-lowered webgpu kernels
- [logic-extractor-and-verilog](components/logic-extractor-and-verilog.md) - extracts exact thresholded dnf, anf, and quine-mccluskey logic from fitted polynomials, verifies truth-table parity, and emits synthesizable verilog rtl
- [circuit-workbench](components/circuit-workbench.md) - zero-backend browser workbench for painting truth tables, watching live webgpu walsh spectrum fits, and exporting rtl to `owaveform`

## behaviors

- [truth-table-to-rtl](behaviors/truth-table-to-rtl.md) - recovers verified boolean formulas and synthesizable verilog rtl with self-checking testbenches from partial or noisy truth tables
- [differential-verification](behaviors/differential-verification.md) - holds `.sel`-lowered webgpu and js weights, extracted logic, and `iverilog` rtl simulation bit-exact against python and metal reference solvers

## constraints

see [constraints.md](constraints.md)
