# walsh-polynomial-solver

embeds boolean truth tables into `+-1` walsh-fourier and pascal-indexed monomials and fits regularized low-degree polynomials across native and browser backends.

## state

- labeled truth-table inputs in `{-1, +1}^{N x D}` (or complement-expanded `{0, 1}^{N x 2n}`) and targets in `{-1, +1}^N` or `{0, 1}^N`
- overflow-checked `uint32` Pascal binomial table `P[r, c] = C(r, c)` (`rows >= D + degree`, `cols = degree + 1`)
- degree-stacked model schedule `K = [d_0, d_1, ...]` with per-degree weight vectors of length `C(D + d - 1, d)` and graded-lexicographic monomial index maps
- solver hyperparameters: learning rate, batch size, epoch count, L2 penalty, L2 gradient clip threshold, and soft-L1 shrinkage threshold
- single-source forward, regularized loss, and gradient specification (`sel/exactus.sel`) lowered to WebGPU WGSL (`viewer/exactus.wgsl.mjs`), JavaScript (`viewer/exactus.sel.mjs`), and Metal/C++

## capabilities

- map binary truth-table bits `{0, 1}` to bipolar `{-1, +1}` features or complement-expanded `{x_j, 1 - x_j}` literals
- decode the `k`-th multiset monomial of degree `d` in `D` variables on the fly without materializing full high-degree design matrices during streaming updates
- fit degree-stacked residual polynomials stage by stage with mini-batch gradient steps, L2 weight decay, L2 gradient norm clipping, and soft-L1 proximal thresholding
- expand partial truth tables in offline benchmarks with label-preserving equivariant orbits including symmetric input permutations, global parity flips, and multiplexer selector-payload swaps `(s, a, b) -> (-s, b, a)`
- compute the matrix rank and smallest singular value `sigma_min` of the labeled Walsh design matrix (matching `numpy.linalg.svd` to `< 1e-6`) as a rank-identifiability diagnostic
- lower `sel/exactus.sel` via `sel2metal` into WebGPU WGSL compute shaders, pure JavaScript fallback kernels, and Metal/C++ kernels agreeing within `1e-5` across weights and predictions
- evaluate implicit polynomial kernel matrix-vector products on Apple Silicon Metal and fit conjugate-gradient kernel ridge regression [partial: Metal kernel_poly.mm implements poly_kernel_mv while Python CMake bindings expose fit and predict without binding kernel_poly_matvec]

## interfaces

exposes:
- native Python/Metal polynomial fitting, prediction, hyperparameter configuration, overflow-checked Pascal table builder, and conjugate-gradient kernel ridge solver
- browser WebGPU and JavaScript solver entrypoints (`viewer/solver.mjs`, `viewer/gpu.mjs`) lowered from `sel/exactus.sel`

depends on:
- Apple Metal framework and `pybind11` for native macOS benchmark builds
- `sel2metal` toolchain (`src/live.py`) when regenerating committed WGSL, JavaScript, and Metal kernels

## invariants

- for inputs in `{-1, +1}^n`, multilinear Walsh monomials form an orthonormal basis over the uniform `2^n` Boolean hypercube
- Pascal table construction raises an explicit overflow error rather than wrapping silently whenever `C(r, c) > 2^32 - 1`
- equivariant row augmentation never fabricates labels that contradict the target Boolean symmetry class
- mini-batch gradient L2 norm never exceeds the configured clipping threshold when clipping is enabled
- forward predictions and per-step parameter gradients match within `1e-5` across WebGPU WGSL, JavaScript, and generated C++/Metal kernels on identical seeded batches
