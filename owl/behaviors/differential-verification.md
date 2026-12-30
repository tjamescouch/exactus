# differential-verification

verifies numerical parity of `.sel`-lowered polynomial solvers and bit-exact boolean and rtl simulation agreement across all backends.

## flow

1. `src/live.py` lowers `sel/exactus.sel` via `sel2metal` into committed WebGPU WGSL (`viewer/exactus.wgsl.mjs`), JavaScript (`viewer/exactus.sel.mjs`), and Metal/C++ kernels from one algebraic forward and gradient definition, and checks analytical gradients against central finite differences.
2. given identical truth-table batches, learning rates, and regularization hyperparameters, `tests/test_workbench.py` cross-checks the native `mc_network_metal.mm` solver alongside the generated C++, Metal, JavaScript, and headless Chrome WebGPU solvers, asserting `< 1e-5` agreement on every weight and prediction [partial: legacy mc_network_metal.mm initializes weights at zero without soft-L1 tau shrinkage, so zero-init tau=0 runs compare all five solvers while seeded non-zero tau>0 runs compare JavaScript, WebGPU, and generated C++/Metal kernels].
3. across all `14` presets in `auto`, `dnf`, and `anf` modes plus `120` randomized `1..6`-input, `1..8`-output partial tables (up to `90%` `'?'`), verification confirms zero errors on specified cells and confirms `150` `1..4`-input `DNF` covers match `qm_minimize.py` minimal term counts.
4. `iverilog -g2005 -Wall` compiles every `.v` module recovered in step 3 with its generated `_tb.v` testbench with zero warnings, and `vvp` verifies zero simulation assertion failures. flipping any specified cell trips the testbench and flipping a `'?'` cell does not [partial: the suite flips the `16` cells of one 3-input, 2-output table]. `yosys` verifies zero inferred latches in every module [partial: the suite checks `4`: `bcd7seg`, `alu2` as `DNF` and as `ANF`, and one random table].
5. headless Chrome exercises `viewer/index.html` with WebGPU enabled, with WebGPU disabled, and with simulated mid-fit WebGPU failure to verify seamless fallback and UI integrity.
6. for every partial 3-input table and every degree cap, the suite counts the matching circuits by brute force and holds `sigma_min` and the recovered gates to [one-circuit-or-many](one-circuit-or-many.md) [not-implemented: the suite compares `sigma_min` with `numpy` only].

## failure modes

- floating-point drift `>= 1e-5` between WebGPU WGSL, JavaScript, and C++/Metal solvers: differential solver assertions fail immediately and isolate the diverging backend.
- non-synthesizable or warning-emitting Verilog output: any `iverilog -g2005 -Wall` message, or a non-zero exit or latch from `yosys`, fails the test suite.
- missing optional host tool (`iverilog`, `yosys`, Chrome, C++ compiler, or `sel2metal`): `pytest` skips only that named tool check explicitly and never passes silently.
