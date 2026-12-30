# Exactus — Learn Digital Circuits from Partial Truth Tables

[![A seven-segment truth table with don't-care rows, its Walsh spectrum, and the gate schematic recovered from it](viewer/hero.png)](https://tjamescouch.github.io/exactus/)

**[Open it in your browser](https://tjamescouch.github.io/exactus/)**

> [!WARNING]
> **Experimental Research Archive — Nothing Is Proven Here.** This repository contains early, exploratory prototypes shared strictly for curiosity and historical context. No mathematical, empirical, or production claims are proven or guaranteed, and the code is not actively maintained.

Exactus recovers **Boolean circuits from partial truth tables** using low‑degree polynomial models in ±1 encoding, trained on Apple Silicon (Metal). It extracts **interpretable logic** (DNF / ANF), verifies against **exhaustive truth tables**, and writes reproducible artifacts.

> Why ±1? Mapping bits to {−1,+1} turns many Boolean functions into **linear or low‑degree polynomials**, so we can learn exact logic with standard regression—no discrete search.

---

## What it does

- **Logic reconstruction from incomplete truth tables.**
- **Interpretable output:** prints minimal DNF‑style terms and ANF (parity/XOR) forms.
- **Partial supervision:** symmetry‑aware augmentation (permutations, global flips, task‑preserving transforms) to get full‑rank training from a few rows.
- **Reproducible artifacts:** CSV/JSON logs for tables, plus plots where relevant.

This repository is focused on **logic recovery**. The high‑dimensional “bitwise/combinadic” engine still exists here as infrastructure but is **not** the product story of Exactus.

---

## Workbench: truth table to Verilog in the browser

`viewer/index.html` is a static page. Paint a truth table with `0`, `1` and `?`, watch its Walsh spectrum being fitted on WebGPU (or in JavaScript where there is none), and take away minimal gates as Verilog with a self‑checking testbench. It needs a web server, because browsers do not load modules from `file://`:

```bash
python3 -m http.server 8000 --directory viewer    # then open http://localhost:8000
```

- **Table.** Up to 6 inputs and 8 outputs. Click a cell or press Space to change it, arrow keys move, `0` `1` `?` set it. Paste CSV, Markdown or bare digits. The two sliders hide rows and flip bits, repeatably for one seed.
- **EXACT** appears only if every cell set to `0` or `1` comes out of the *extracted gates* and no output is left without one. Cells that do not are outlined and counted. The verdict goes on to say whether the gates are the only circuit that matches, the only one of the degree you allow, or one of several. If σ_min is 0, the page says that other circuits fit the same table.
- **Output.** DNF and ANF for each output, a schematic, Verilog, a testbench, and a link that opens both files in [owaveform](https://github.com/tjamescouch/owaveform). The table itself travels in the page's own link.

The same thing without a browser:

```bash
node tools/export_rtl.mjs fa -o out          # a preset, or a CSV file with a heading
iverilog -g2005 -Wall -o out/sim out/fa.v out/fa_tb.v && vvp -n out/sim
```

The arithmetic is stated once, in `sel/exactus.sel`; [sel2metal](https://github.com/tjamescouch/sel2metal) takes the gradients. `python3 src/live.py` writes the WGSL, JavaScript and Metal/C++ kernels, which are committed, so sel2metal is needed only to change them.

### What was checked

```bash
python3 -m pytest tests/test_workbench.py -ra -s
```

- **Logic:** 14 presets in three forms and 120 random tables (1–6 inputs, up to 90% `?`) match on every specified cell. DNF covers have as few terms as `qm_minimize.py` finds for every table of 1–3 inputs and every complete table of 4.
- **Verilog:** every one of those circuits passes its testbench in `iverilog -g2005 -Wall` with no warnings. Each single wrong cell, in every one of them, makes the testbench fail, and an open one does not. `yosys` finds no latches in any.
- **Solvers:** the existing solver in `mc_network_metal.mm`, the generated C++, Metal and JavaScript kernels, and WebGPU agree within 1e‑5 on every weight and prediction. WebGPU was run on an Apple GPU and on Chrome's software adapter. The gradients match finite differences of the loss.
- **Page:** driven in headless Chrome with WebGPU, without it, and with WebGPU made to fail during a fit.

A check whose tool is missing (Chrome, iverilog, yosys, a C++ compiler, sel2metal) is skipped by name. CI has no Mac and no sel2metal, so it skips the Metal run and the check that the generated kernels are up to date.

### Known limits

- With `?` cells, EXACT is about the cells you set. What the open ones become is one completion among many, not a recovered truth.
- DNF is minimal for each output on its own; no gates are shared between outputs. If the search for a smaller cover runs out of steps, the page says so.
- Flipped bits are fitted like any others at full degree. Lowering the highest degree is the only defence, and the page does not choose it for you.
- There is no link to `ologic`: it has no published page to open yet.

---

## Key results

Run the benchmark; it prints accuracy at different label coverages `p` and saves artifacts in `results/`.

```bash
# 1) build Metal core + Python module
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
cd ..

# 2) logic recovery benchmark
python bench_logic.py --out results --timestamp 1
```

Representative output (truth‑table recovery under partial labels):

```
== AND2 (n=2, K=2) ==
  p=10%  train_rows=2→aug= 4  acc_full=100.0%  bAcc=100.0%
  ...

== XOR2 (n=2, K=2) ==
  p=10%  train_rows=2→aug= 8  acc_full=100.0%  bAcc=100.0%
  ...

== MAJ3 (n=3, K=1) ==
  p=50%  train_rows=4→aug=24  acc_full=100.0%  bAcc=100.0%

== MUX3 (n=3, K=2) ==
  p=75%  train_rows=6→aug=12  acc_full=100.0%  bAcc=100.0%
```

### Seven‑segment decoder (digits 0–9)

We model each segment (a–g) as a low‑degree polynomial over 4‑bit BCD inputs.

```bash
# Random 60% of digits labeled
python seven_segment_recovery.py --ps 0.6 --degmax 4

# Full supervision (sanity)
python seven_segment_recovery.py --ps 1.0 --degmax 4
```

Typical behavior on a Mac with Metal backend:

```
Full (10/10): a..g = 100% each, overall 100.00%   (σ_min=4.00)
Random 6/10 : overall ≈ 75–85%                    (σ_min≈5–7)
```

**Interpretation.** With all digits labeled the decoder is exactly recovered. With only 6/10 digits, accuracy depends on **which** digits you labeled. We report the **smallest singular value** σ_min of the labeled design matrix as an identifiability diagnostic: larger σ_min ⇒ better conditioning ⇒ fewer spurious fits.

---

## Quickstart

### Build

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j
cd ..
```

### Benchmarks

```bash
# logic recovery table
python bench_logic.py --out results --timestamp 1

# human‑readable checks
python boolean_validate.py            # prints DNF‑like minimal terms
python boolean_validate_parity.py     # prints ANF (⊕ form)
```

### Optional: teacher‑recovery sanity (tiny real‑valued poly)

```bash
python benchmark_solver.py
python plot_teacher_recovery.py --csv results/teacher_recovery.csv \
  --out results/teacher_recovery_plot.png
```

---

## Logic extraction (DNF / ANF)

**DNF‑style** (from `boolean_validate.py`)

- `AND2` → `x0 · x1`
- `NOR2` → `¬x0 · ¬x1`
- `MUX3(s,a,b)` → `¬s·a ∨ s·b` (appears via degree‑2 terms)

**ANF / parity** (from `boolean_validate_parity.py`)

- `XOR2` → `x0 ⊕ x1`
- `XNOR2` → `1 ⊕ x0 ⊕ x1`
- `PAR3` → `x0 ⊕ x1 ⊕ x2`

Both views are derived from the **same fitted coefficients**, just different logical bases.

---

## Partial supervision (data efficiency)

Fractional coverage `p ∈ {10%, 25%, 50%, 75%}` is evaluated with **equivariant augmentation**:

- **Permutations** of symmetric inputs (e.g., swap inputs for AND/OR/XOR).
- **Global flips** for parity‑invariant tasks (XOR/XNOR in ±1).
- **MUX3 label‑preserving transform:** `(s,a,b) → (−s, b, a)` leaves labels unchanged in ±1 and injects selector×payload terms.

This yields full‑rank, informative training without fabricating labels.

---

## How it works

- **±1 encoding.** Bits → {−1,+1}. Many gates become linear/low‑degree polynomials.
- **Degree stacking.** Fit `[0,1,2]` (or `[0,1]` for MAJ3; `[0,1,2,3,4]` for 7‑seg) sequentially as residuals.
- **Tiny SGD on Metal.** Small stepper with gradient clipping + mild L2. Deterministic and fast for small blocks.
- **Extraction.** Threshold/group coefficients to print DNF or ANF; verify on the full truth table.

> The high‑D combinadic/bitwise feature machinery remains available but is not the focus here.

---

## Reproducibility & artifacts

- `bench_logic.py` → `results/logic_bench_*.{csv,json}`
- `boolean_validate*.py` → prints formulas and verifies accuracy
- `seven_segment_recovery.py` → 7‑seg experiments with σ_min diagnostics
- `benchmark_solver.py` → `results/teacher_recovery.csv`
- `plot_teacher_recovery.py` → `results/teacher_recovery_plot.png`

---

## Roadmap (logic‑first)

- Export learned blocks to **BLIF** (Verilog is done, see the workbench).
- Compose larger modules: half/full adders, ripple adders, ALU slices.
- Robustness: label noise, missing/conflicting labels.
- Batched multi‑block fitting; visualization for failure modes.

---

## Cite

If this code or the logic‑recovery results help you, please cite:

```bibtex
@misc{exactus2025,
  author = {Couch, James},
  title  = {Exactus: Algebraic Logic Reconstruction on Metal},
  year   = {2025},
  howpublished = {\url{https://github.com/tjamescouch/exactus}}
}
```

**Software credits:** Apple Metal; pybind11 for Python bindings.

## License

MIT (see `LICENSE`).

