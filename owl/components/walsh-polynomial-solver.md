# walsh-polynomial-solver

embeds boolean truth tables into $\pm 1$ walsh-fourier and pascal-indexed monomials and fits regularized low-degree polynomials across native and browser backends.

## state

- labeled dataset: input matrix $X$ in $\{-1, +1\}^{N \times D}$ (or complement-expanded $\{0, 1\}^{N \times 2n}$) and target vector $y$ in $\{-1, +1\}^N$ or $\{0, 1\}^N$
- pascal lookup table: `uint32` binomial table $P[r, c] = \binom{r}{c}$ with `rows >= D + degree` and `cols = degree + 1`, guarded against 32-bit overflow
- degree-stacked model: ordered degree schedule $K = [d_0, d_1, \dots]$ with per-degree weight vectors $w_d \in \mathbb{R}^{M_d}$ of length $M_d = \binom{D + d - 1}{d}$ and graded-lexicographic monomial index maps
- solver hyperparameters: learning rate, batch size, epoch schedule, L2 regularization $\lambda$, gradient norm clip $g_{\max}$, and soft-thresholding shrinkage $\tau$
- kernel ridge state: dual coefficients $\alpha \in \mathbb{R}^N$, polynomial degree, and ridge penalty $\lambda$ for $(K + \lambda I)\alpha = y$ where $K_{ij} = (1 + x_i^\top x_j)^d$
- `.sel` program source: single-source loss and gradient specification in `sel/exactus.sel` lowered to webgpu wgsl, javascript fallback, and native metal or cpu kernels [not-implemented: webgpu browser workbench]

## capabilities

- map binary truth-table bits $\{0, 1\}$ to bipolar $\{\pm 1\}$ features or complement-expanded $\{x_j, 1 - x_j\}$ literals
- decode the $k$-th multiset monomial of degree $d$ in $D$ variables without materializing explicit design matrices during streaming sgd
- fit degree-stacked residual polynomials stage by stage with mini-batch sgd, L2 weight decay, L2 gradient clipping, and soft-L1 proximal thresholding
- expand partial truth tables with label-preserving equivariant orbits including symmetric input permutations, global parity flips, and mux selector-payload swaps $(s, a, b) \mapsto (-s, b, a)$
- select rank-aware informative row subsets and compute the smallest singular value $\sigma_{\min}(\Phi)$ of the labeled design matrix as an identifiability diagnostic
- evaluate polynomial kernel matrix-vector products $v = K u$ on apple silicon metal and solve kernel ridge regression via conjugate gradient [partial: `kernel_poly.mm` exposes `poly_kernel_mv` on metal while `bindings.cpp` currently binds `fit` and `predict` without exposing `kernel_poly_matvec` in `CMakeLists.txt`]
- lower `sel/exactus.sel` via `sel2metal` into webgpu wgsl compute shaders, pure javascript reference kernels, and native metal or cpu solvers from one algebraic definition [not-implemented: webgpu browser workbench]

## interfaces

exposes:
- `mc_network.fit(X_flat, y, coefficients_in, learning_rate, epochs, batch_size, degree, pascal_table_np)` - fits single-degree polynomial weights
- `mc_network.predict(X_flat, w, D, degree, pascal_table_np)` - evaluates single-degree polynomial predictions
- `mc_network.set_train_hyperparams(lambda_, gmax)` - sets L2 penalty and gradient clipping threshold
- `gen_pascal.build_pascal_for(D, degree, extra_rows, strict_u32)` - constructs overflow-checked `uint32` pascal tables
- `kernel_ridge.fit_kernel_ridge(X, y, degree, lam, tol, maxit)` - fits conjugate-gradient polynomial kernel ridge models
- `sel/exactus.sel` compiled entrypoints `exactusFitStep` and `exactusPredict` for webgpu wgsl and javascript [not-implemented: webgpu browser workbench]

depends on:
- apple metal framework and `pybind11` for native macOS builds
- `sel2metal` compiler toolchain for `.sel` lowering to wgsl, javascript, and metal [not-implemented: webgpu browser workbench]

## invariants

- for inputs in $\{-1, +1\}^n$, multilinear walsh monomials $\prod_{j \in S} x_j$ form an orthonormal basis over the uniform $2^n$ boolean hypercube
- `build_pascal` raises an overflow error rather than wrapping silently whenever $\binom{r}{c} > 2^{32} - 1$
- equivariant row augmentation never fabricates labels that contradict the target boolean symmetry class
- gradient L2 norm per mini-batch update never exceeds $g_{\max}$ when $g_{\max} > 0$
- forward predictions and per-step parameter gradients produced by webgpu wgsl and javascript kernels lowered from `sel/exactus.sel` match within `float32` tolerance across identical batches [not-implemented: webgpu browser workbench]
