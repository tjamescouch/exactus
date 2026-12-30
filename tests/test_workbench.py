"""The workbench: the logic matches every specified cell, the Verilog simulates, and every solver agrees.

    python3 -m pytest tests/test_workbench.py -ra

A check whose tool is missing is skipped and named; none is skipped in silence.
"""
import itertools
import json
import os
import pathlib
import platform
import random
import re
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import lru_cache

import pytest

sys.dont_write_bytecode = True    # the repository tracks its .pyc files
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests"), str(ROOT / "src")]
import chrome  # noqa: E402

needs = lambda *tools: pytest.mark.skipif(any(not shutil.which(t) for t in tools), reason=f"needs {' and '.join(tools)}")
needs_chrome = pytest.mark.skipif(not chrome.find(), reason="needs Chrome")
pytestmark = needs("node")
SOFTWARE = bool(os.environ.get("EXACTUS_SOFTWARE_GPU"))


def node(jobs):
    return json.loads(subprocess.run(["node", str(ROOT / "tests" / "run.mjs")], input=json.dumps(jobs), text=True, capture_output=True, check=True).stdout)


@lru_cache
def presets():
    code = "import('./viewer/table.mjs').then(t => console.log(JSON.stringify(Object.values(t.PRESETS).flat())))"
    return {p["name"]: p for p in json.loads(subprocess.run(["node", "-e", code], cwd=ROOT, text=True, capture_output=True, check=True).stdout)}


@lru_cache
def tables():
    """Every preset in every form, and random tables: full, partial, nearly empty, with constants."""
    jobs, rng = {}, random.Random(7)
    for name, p in presets().items():
        for form in ("auto", "dnf", "anf"):
            jobs[f"{name}/{form}"] = {**p, "op": "recover", "n": len(p["inputs"]), "m": len(p["outputs"]), "form": form}
    for k in range(120):
        n, m, hidden = rng.randint(1, 6), rng.randint(1, 8), rng.choice([0, 0, 0.3, 0.6, 0.9])
        ones = rng.choice([0.5, 0.5, 0.15, 1])
        cells = ["".join("?" if rng.random() < hidden else "1" if rng.random() < ones else "0" for _ in range(2 ** n)) for _ in range(m)]
        jobs[f"random{k}"] = {"op": "recover", "n": n, "m": m, "cells": cells, "free": k % 2 == 1, "form": ["auto", "dnf", "anf"][k % 3], "outputs": [f"y{i}" for i in range(m)]}
    return jobs


@lru_cache
def recovered():
    return node(tables())


def specified(cells):
    return [(i, r, v) for i, c in enumerate(cells) for r, v in enumerate(c) if v != "?"]


# ---------- the logic ----------
def test_recovered_logic_matches_every_specified_cell():
    for name, job in tables().items():
        got, want = recovered()[name], specified(job["cells"])
        assert "error" not in got, (name, got)
        assert got["known"] == len(want) and got["wrong"] == 0 and got["exact"] == exact(job["cells"], 0), name
        for form in ("tables", "dnf", "anf"):
            assert all(got[form][i][r] == v for i, r, v in want), (name, form)


def test_dnf_anf_and_the_fit_are_one_function():
    for name, got in recovered().items():
        assert got["dnf"] == got["tables"], name
        if not tables()[name].get("free"):    # with free ? cells each form may complete the table its own way
            assert got["anf"] == got["tables"], name
            assert ["".join("1" if v > 0 else "0" for v in y) for y in got["yhat"]] == got["tables"] or "?" in "".join(tables()[name]["cells"]), name


def test_dnf_is_as_small_as_quine_mccluskey():
    from qm_minimize import minimize_to_dnf
    rng, jobs = random.Random(3), {}
    for k in range(150):
        n = rng.randint(1, 4)
        cells = [rng.choice("01?" if k % 2 else "01") for _ in range(2 ** n)]
        jobs[str(k)] = {"op": "cover", "n": n, "on": [r for r, v in enumerate(cells) if v == "1"], "dc": [r for r, v in enumerate(cells) if v == "?"]}
    for k, got in node(jobs).items():
        j = jobs[k]
        assert got["proven"] and got["count"] == len(minimize_to_dnf(j["n"], j["on"], j["dc"])), j
        assert all((got["table"][r] == "1") == (r in j["on"]) for r in range(2 ** j["n"]) if r not in j["dc"]), j


def anf_masks(f):
    a = [int(v) for v in f]
    for s in (1 << j for j in range(len(f).bit_length() - 1)):
        a = [v ^ a[m ^ s] if m & s else v for m, v in enumerate(a)]
    return [m for m, v in enumerate(a) if v]


def test_free_cells_take_the_smallest_anf():
    """Fewest terms, then fewest literals, against every completion of the table."""
    size = {f: (len(a := anf_masks(f)), sum(m.bit_count() for m in a)) for n in (1, 2, 3, 4) for f in map("".join, itertools.product("01", repeat=2 ** n))}
    best = lambda c: min(size["".join(f)] for f in itertools.product(*("01" if v == "?" else v for v in c)))
    rng = random.Random(8)
    tables = {n: ["".join(c) for c in itertools.product("01?", repeat=2 ** n)] for n in (1, 2, 3)}
    tables[4] = ["".join(rng.choice("01??") for _ in range(16)) for _ in range(300)]
    assert best("100?0000")[0] == 6
    for n, got in node({str(n): {"op": "anf", "n": n, "cells": c} for n, c in tables.items()}).items():
        for c, o in zip(tables[int(n)], got, strict=True):
            assert (o["terms"], o["literals"]) == best(c) and o["proven"] and o["wrong"] == 0 and o["table"] == o["dnf"], (c, o)
    # Six inputs, on both sides of where the search changes method: a sparse circuit bounds what the best can cost.
    hard = []
    for k in range(60):
        terms, share = rng.sample(range(64), rng.randint(1, 5)), rng.choice((0.2, 0.4, 0.6, 0.9))
        f = [sum(m & ~r == 0 for m in terms) % 2 for r in range(64)]
        hard.append(("".join("?" if rng.random() < share else str(v) for v in f), (len(terms), sum(m.bit_count() for m in terms))))
    for (c, bound), o in zip(hard, node({"x": {"op": "anf", "n": 6, "cells": [c for c, _ in hard]}})["x"], strict=True):
        assert o["proven"] and (o["terms"], o["literals"]) <= bound and o["wrong"] == 0 and len(anf_masks(o["table"])) == o["terms"], (c, bound, o)


def test_a_degree_that_is_too_low_is_not_called_exact():
    xor = {"op": "recover", "n": 2, "m": 1, "cells": ["0110"], "degree": 1}
    got = node({"a": xor, "empty": {**xor, "cells": ["????"]}})
    assert not got["a"]["exact"] and got["a"]["wrong"] > 0 and "WARNING" in got["a"]["v"]
    assert not got["empty"]["exact"] and got["empty"]["known"] == 0


def exact(cells, wrong):
    return wrong == 0 and all(set(c) != {"?"} for c in cells)


def test_an_output_with_nothing_specified_withholds_exact():
    got = node({"a": {"op": "recover", "n": 1, "m": 3, "cells": ["01", "??", "??"]}, "b": {"op": "recover", "n": 1, "m": 2, "cells": ["01", "?1"]}})
    assert not got["a"]["exact"] and got["a"]["wrong"] == 0 and got["a"]["unspecified"] == [1, 2] and got["a"]["fits"] is None
    assert got["b"]["exact"] and got["b"]["unspecified"] == []


def walsh_degree(f):
    n = len(f).bit_length() - 1
    return max((m.bit_count() for m in range(2 ** n) if sum((1 if v == "1" else -1) * (-1) ** (m & ~r).bit_count() for r, v in enumerate(f))), default=0)


def test_every_partial_three_input_table_at_every_cap_against_brute_force():
    """owl/behaviors/one-circuit-or-many.md: how many circuits match, what sigma_min says of them, and what the verdict calls the gates."""
    tables = ["".join(c) for c in itertools.product("01?", repeat=8)]
    circuits = {f: walsh_degree(f) for f in ("".join(c) for c in itertools.product("01", repeat=8))}
    match = {}
    for t in tables:
        spots = [r for r, v in enumerate(t) if v == "?"]
        match[t] = ["".join(dict(zip(spots, fill)).get(r, v) for r, v in enumerate(t)) for fill in itertools.product("01", repeat=len(spots))]
    for cap in range(4):
        jobs = {str(k): {"op": "circuits", "n": 3, "m": 8, "degree": cap, "cells": tables[k:k + 8] + ["0" * 8] * (8 - len(tables[k:k + 8]))} for k in range(0, len(tables), 8)}
        for k, got in node(jobs).items():
            for i, t in enumerate(tables[int(k):int(k) + 8]):
                all_, low, o = match[t], [f for f in match[t] if circuits[f] <= cap], got[i]
                gates, where = o["table"], (t, cap, o)
                assert 2 ** o["open"] == len(all_) and o["low"] == min(len(low), 2), where
                if o["sigma"] > 0:
                    assert len(low) <= 1, where
                    if low:
                        assert gates == low[0], where
                right = gates in all_
                assert o["fits"] == (None if not right or t == "?" * 8 else "only" if len(all_) == 1 else "degree" if low == [gates] else "several"), where


def test_a_table_that_fixes_one_circuit_gets_it_whatever_the_fit_left_undecided():
    """Six inputs, degree 2: the fit ends a hair on the wrong side of zero at one open cell of the first table."""
    want = "0011001111111111001100111111111100000000110011000000000011001100"
    jobs = {"seen": {"cells": ["00??00?????1?1??????0????????1???????00?1?0??10?0000??0?11????0?"]}}
    rng, truth = random.Random(21), {"seen": [want]}
    small = [f for f in ("".join(c) for c in itertools.product("01", repeat=16)) if walsh_degree(f) <= 2]
    for k in range(150):
        fs = []
        for _ in range(8):
            f, pick = rng.choice(small), rng.sample(range(6), 4)
            fs.append("".join(f[sum((r >> j & 1) << i for i, j in enumerate(pick))] for r in range(64)))
        kept = set(rng.sample(range(64), rng.randint(22, 40)))
        jobs[str(k)], truth[str(k)] = {"cells": ["".join(v if r in kept else "?" for r, v in enumerate(f)) for f in fs]}, fs
    fixed = 0
    for k, got in node({k: {**j, "op": "circuits", "n": 6, "m": len(j["cells"]), "degree": 2} for k, j in jobs.items()}).items():
        for o, f in zip(got, truth[k], strict=True):
            if o["sigma"] > 0:
                fixed += 1
                assert o["table"] == f and o["fits"] == "degree", (k, o, f)
    assert fixed > 300


def test_sigma_min_is_numpys():
    import numpy as np
    rng = random.Random(5)
    jobs = {str(k): {"op": "recover", "n": 4, "m": 1, "degree": rng.randint(0, 4), "cells": ["".join(rng.choice("01?") for _ in range(16))]} for k in range(20)}
    for k, got in node(jobs).items():
        rows = [r for r, v in enumerate(jobs[k]["cells"][0]) if v != "?"]
        A = np.array([[np.prod([1 if (r >> j) & 1 else -1 for j in range(4) if (m >> j) & 1]) for m in got["masks"]] for r in rows])
        s = np.linalg.svd(A, compute_uv=False)
        assert got["rank"] == [np.linalg.matrix_rank(A)]
        assert got["sigma"][0] == pytest.approx(s[-1] if len(s) == A.shape[1] and got["rank"][0] == A.shape[1] else 0, abs=1e-6)


def compare_covers(tables):
    from qm_minimize import minimize_to_dnf
    split = lambda c, v: [r for r, w in enumerate(c) if w == v]
    jobs = {c: {"op": "cover", "n": len(c).bit_length() - 1, "on": split(c, "1"), "dc": split(c, "?")} for c in tables}
    return [(c, got["count"]) for c, got in node(jobs).items() if not got["proven"] or got["count"] != len(minimize_to_dnf(jobs[c]["n"], jobs[c]["on"], jobs[c]["dc"])) or any(v not in ("?", w) for v, w in zip(c, got["table"], strict=True))]


def test_dnf_is_as_small_as_quine_mccluskey_on_every_small_table():
    """Every table of 1 to 3 inputs, open cells included, and every complete table of 4."""
    every = ["".join(c) for n in (1, 2, 3) for c in itertools.product("01?", repeat=2 ** n)] + ["".join(c) for c in itertools.product("01", repeat=16)]
    assert len(every) == 9 + 81 + 6561 + 65536
    with ProcessPoolExecutor(4) as pool:
        assert [bad for part in pool.map(compare_covers, [every[k::16] for k in range(16)]) for bad in part] == []


# ---------- the Verilog ----------
def simulate(tmp, v, tb):
    (tmp / "dut.v").write_text(v), (tmp / "dut_tb.v").write_text(tb)
    made = subprocess.run(["iverilog", "-g2005", "-Wall", "-o", "sim", "dut.v", "dut_tb.v"], cwd=tmp, text=True, capture_output=True)
    assert made.returncode == 0 and not made.stderr, made.stderr + v
    return subprocess.run(["vvp", "-n", "sim"], cwd=tmp, text=True, capture_output=True, check=True).stdout


@needs("iverilog", "vvp")
def test_generated_verilog_passes_its_testbench(tmp_path):
    for name, job in tables().items():
        got = recovered()[name]
        out = simulate(tmp_path, got["v"], got["tb"])
        assert f"PASS: {2 ** job['n']} rows, {got['known']} specified cells" in out and "FAIL" not in out, (name, out)
    assert any("$enddefinitions" in f.read_text() for f in tmp_path.glob("*.vcd"))


@needs("iverilog", "vvp")
def test_the_testbench_catches_each_wrong_cell_and_no_open_one(tmp_path):
    job = {"op": "recover", "n": 3, "m": 2, "cells": ["01?10?10", "1100?011"]}
    good = node({"a": job})["a"]
    for i in range(2):
        for r in range(8):
            cells = list(good["tables"])
            cells[i] = cells[i][:r] + "10"[int(cells[i][r])] + cells[i][r + 1:]
            out = simulate(tmp_path, node({"a": {**job, "cells": cells}})["a"]["v"], good["tb"])
            assert ("FAILED: 1 of" in out) == (job["cells"][i][r] != "?") and ("PASS" in out) == (job["cells"][i][r] == "?"), (i, r, out)


@needs("iverilog", "vvp")
def test_every_testbench_catches_every_wrong_cell_and_no_open_one(tmp_path):
    """The module gets a fault to order, +flip=64 * output + row; its testbench is left as it is."""
    def flip_each(name):
        job, got, tmp = tables()[name], recovered()[name], tmp_path / name.replace("/", "_")
        n, faulty, outputs = job["n"], got["v"], itertools.count()
        tmp.mkdir()
        inputs = [f"x[{j}]" for j in range(n)] if re.search(r"input  wire \[\d+:0\] x\b", faulty) else job.get("inputs") or [f"x{j}" for j in range(n)]
        row = "{" + ", ".join(reversed(inputs)) + "}"
        faulty = re.sub(r"  assign (\S+) = (.*?);", lambda a: f"  assign {a[1]} = ({a[2]}) ^ (flip == {64 * next(outputs)} + {row});", faulty, flags=re.S)
        faulty = faulty.replace("\n);\n", '\n);\n  integer flip;\n  initial if (!$value$plusargs("flip=%d", flip)) flip = -1;\n', 1)
        assert next(outputs) == job["m"]
        out = simulate(tmp, faulty, got["tb"])
        assert "PASS: " in out, (name, out)    # no fault yet
        cells = [(i, r) for i in range(job["m"]) for r in range(2 ** n)]
        runs = subprocess.run("for k in " + " ".join(str(64 * i + r) for i, r in cells) + "; do echo RUN; vvp -n sim -none +flip=$k; done", shell=True, cwd=tmp, text=True, capture_output=True, check=True).stdout.split("RUN\n")[1:]
        for (i, r), out in zip(cells, runs, strict=True):
            is_open = job["cells"][i][r] == "?"
            assert (f"PASS: {2 ** n} rows" if is_open else f"FAILED: 1 of {2 ** n} rows") in out and ("FAIL" in out) != is_open, (name, i, r, out)
        return len(cells)
    recovered()
    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(flip_each, tables())) == sum(j["m"] * 2 ** j["n"] for j in tables().values())


@needs("yosys")
def test_yosys_finds_only_combinational_logic(tmp_path):
    def check(name):
        tmp = tmp_path / name.replace("/", "_")
        tmp.mkdir()
        (tmp / "dut.v").write_text(recovered()[name]["v"])
        out = subprocess.run(["yosys", "-p", "read_verilog dut.v; hierarchy -auto-top; proc; check -assert; synth; stat"], cwd=tmp, text=True, capture_output=True)
        assert out.returncode == 0 and not re.search(r"\$_?DLATCH|\$_?DFF|\$_?SR_", out.stdout.rsplit("Printing statistics", 1)[-1]), out.stdout[-2000:] + out.stderr
    recovered()
    with ThreadPoolExecutor(4) as pool:
        assert len(list(pool.map(check, tables()))) == len(tables()) == 162


@needs("iverilog", "vvp")
def test_command_line_export(tmp_path):
    (tmp_path / "vote.csv").write_text("a,b,c,y\n0,0,0,0\n0,1,1,1\n1,0,1,1\n1,1,0,1\n1,0,0,0\n0,1,0,0\n")
    done = subprocess.run(["node", str(ROOT / "tools" / "export_rtl.mjs"), "vote.csv", "-o", "rtl"], cwd=tmp_path, text=True, capture_output=True)
    assert done.returncode == 0 and "EXACT · ONE OF SEVERAL\nAll 6 specified cells" in done.stdout, done.stderr
    (tmp_path / "half.csv").write_text("a,y,z\n0,0,?\n1,1,?\n")
    half = subprocess.run(["node", str(ROOT / "tools" / "export_rtl.mjs"), "half.csv", "-o", "rtl"], cwd=tmp_path, text=True, capture_output=True)
    outputs = ",".join(f"y{i}" for i in range(8))
    (tmp_path / "hard.csv").write_text("a,b,c,d,e,f," + outputs + "\n" + "".join(",".join([*f"{r:06b}", *(c[r] for c in hard_table())]) + "\n" for r in range(64)))
    cut = subprocess.run(["node", str(ROOT / "tools" / "export_rtl.mjs"), "hard.csv", "-o", "rtl", "--free", "--form", "anf"], cwd=tmp_path, text=True, capture_output=True)
    assert cut.returncode == 0 and "may not be minimal" in cut.stdout and "minimal" not in done.stdout, cut
    assert half.returncode == 1 and "NOT EXACT: z UNSPECIFIED" in half.stdout and (tmp_path / "rtl/half.v").exists(), half
    assert "PASS: 8 rows, 6 specified cells" in simulate(tmp_path, (tmp_path / "rtl/vote.v").read_text(), (tmp_path / "rtl/vote_tb.v").read_text())
    assert subprocess.run(["node", str(ROOT / "tools" / "export_rtl.mjs"), "nothing"], cwd=tmp_path, capture_output=True).returncode == 2


def test_command_line_refusals_and_guesses(tmp_path):
    def export(text, *more):
        (tmp_path / "t.csv").write_text(text)
        return subprocess.run(["node", str(ROOT / "tools" / "export_rtl.mjs"), "t.csv", *more], cwd=tmp_path, text=True, capture_output=True)
    wide = "\n".join(" ".join(f"{r:07b}") + " | 1" for r in range(3))
    for text, more, why in ((wide, (), "7 inputs"), ("0 0 1\n0 1\n", (), "row 2"), ("", (), "no table"), ("0 0 | 1\n0 0 | 1\n", (), "same inputs"), ("0 | 1\n", ("--nonsense",), "--nonsense")):
        done = export(text, *more)
        assert done.returncode == 2 and why in done.stderr and "    at " not in done.stderr and not list(tmp_path.glob("*.v")), (text, done)
    mux = "0 0 0 0\n0 1 0 1\n1 0 1 1\n"
    assert "read as 2 inputs and 2 outputs" in export(mux).stdout
    assert "names were replaced" in export("a,wire,y\n0,0,0\n0,1,1\n1,0,1\n1,1,1\n").stdout
    assert "outputs only, for rows 0, 1, 2" in export("00\n10\n10\n01\n").stdout
    (tmp_path / "taken").write_text("mine")
    (tmp_path / "sub" / "fa.v").mkdir(parents=True)
    for out in ("taken", "sub"):    # a file where the folder should go, and a folder where the module should go
        done = subprocess.run(["node", str(ROOT / "tools" / "export_rtl.mjs"), "fa", "-o", out], cwd=tmp_path, text=True, capture_output=True)
        assert done.returncode == 2 and len(done.stderr.strip().split("\n")) == 1 and "    at " not in done.stderr, done
    assert (tmp_path / "taken").read_text() == "mine"
    marked = export("0 0 | 0\n0 1 | 1\n1 0 | 1\n1 1 | 1\n")
    assert marked.returncode == 0 and "read as" not in marked.stdout and "replaced" not in marked.stdout


# ---------- tables and links ----------
def test_tables_can_be_read_in_each_format():
    csv = "a,b,y\n0,0,0\n0,1,1\n1,0,1\n1,1,?\n"
    texts = {"csv": csv, "markdown": "| a | b | y |\n|---|:-:|---|\n| 0 | 0 | 0 |\n| 0 | 1 | 1 |\n| 1 | 0 | 1 |", "digits": "00 0\n01 1\n10 1"}
    for name, got in node({k: {"op": "read", "text": t, "n": 2, "m": 1} for k, t in texts.items()}).items():
        assert "error" not in got, (name, got)
        assert got["cells"] == got["again"] == got["link"] == ["011?"], name
        assert len(got["inputs"]) == 2 and len(got["outputs"]) == 1
    for bad in ("", "a,b,y\n0,2,1", "a,b,y\n0,0,1\n0,0,0\n0,1,1", "0 0 1\n0 1"):
        assert "error" in node({"x": {"op": "read", "text": bad, "n": 2, "m": 1}})["x"], bad
    # 2, 4, 8, ... rows with no mark that no leading columns tell apart are outputs alone, whatever the grid's widths, and the note says so.
    sums = {"op": "read", "text": "00\n10\n10\n01"}
    for got in node({"narrow": {**sums, "n": 1, "m": 1}, "wide": {**sums, "n": 3, "m": 1}, "exporter": sums}).values():
        assert got["cells"] == ["0110", "0001"] and "outputs only, for rows 0, 1, 2" in got["note"]
    line = node({"x": {**sums, "text": "00 10 10 01"}})["x"]
    assert line["cells"] == ["00101001"] and "outputs only" in line["note"]
    assert "same inputs" in node({"x": {**sums, "text": "0 0\n1 0\n1 0"}})["x"]["error"] and "same inputs" in node({"x": {**sums, "text": "0 | 0\n1 | 0\n1 | 0\n0 | 1"}})["x"]["error"]


def test_masking_and_noise_are_repeatable():
    cells = ["01" * 32] * 8
    job = {"op": "corrupt", "cells": cells, "p": 0.6, "eps": 0.1, "seed": 4}
    got = node({"a": job, "b": job, "c": {**job, "seed": 5}, "whole": {**job, "p": 1, "eps": 0}})
    assert got["a"] == got["b"] != got["c"] and got["whole"] == cells
    kept = [r for r in range(64) if got["a"][0][r] != "?"]
    assert all((c[r] != "?") == (r in kept) for c in got["a"] for r in range(64)) and 32 <= len(kept) <= 45    # whole rows are hidden
    flips = sum(got["a"][i][r] != cells[i][r] for i in range(8) for r in kept)
    assert 0.04 < flips / (8 * len(kept)) < 0.18


# ---------- one source, five solvers ----------
def test_generated_kernels_are_what_the_sel_file_gives():
    import live
    try:
        live.find_sel2metal()
    except SystemExit as e:
        pytest.skip(str(e))
    for path, text in live.generate().items():
        assert (ROOT / path).read_text() == text, f"{path} is out of date: run python3 src/live.py"


def step_jobs(count=24):
    rng, jobs = random.Random(11), {}
    for k in range(count):
        n = 1 + k % 6
        rows = sorted(rng.sample(range(2 ** n), rng.randint(1, 2 ** n)))
        masks = sorted(rng.sample(range(2 ** n), rng.randint(1, 2 ** n)))
        jobs[str(k)] = {"op": "steps", "n": n, "rows": rows, "target": [rng.choice([-1.0, 1.0]) for _ in rows], "masks": masks, "w0": [rng.uniform(-1, 1) for _ in masks],
                        "epochs": [1, 2, 5, 40][k % 4], "batch": [0, 1, 3][k % 3], "lr": 0.4 / len(masks), "lam": [0, 1e-3, 0.1][k % 3], "gmax": [0, 0.5, 10][k // 3 % 3], "tau": [0, 0.05][k % 2]}
    return jobs


def agree(a, b, where, tol=1e-5):
    worst = max(abs(x - y) for key in ("w", "yhat") for x, y in zip(a[key], b[key], strict=True))
    assert worst < tol, (where, worst)
    assert all((x > 0) == (y > 0) for x, y in zip(a["yhat"], b["yhat"]) if min(abs(x), abs(y)) > tol), where
    return worst


def test_the_step_goes_down_the_gradient_of_the_loss():
    """The derivative the compiler took, against finite differences of the loss itself."""
    for name, j in step_jobs().items():
        phi = lambda r, m: (-1) ** bin(m & ~r).count("1")

        def loss(w):
            e = [sum(a * phi(r, m) for a, m in zip(w, j["masks"])) - y for r, y in zip(j["rows"], j["target"])]
            return sum(v * v for v in e) / len(e) + j["lam"] / 2 * sum(a * a for a in w)
        lr, got = 1e-3, node({"a": {**j, "epochs": 1, "batch": 0, "gmax": 0, "tau": 0, "lr": 1e-3}})["a"]["w"]
        for i, (before, after) in enumerate(zip(j["w0"], got)):
            up, down = ([*j["w0"][:i], before + h, *j["w0"][i + 1:]] for h in (1e-5, -1e-5))
            assert (before - after) / lr == pytest.approx((loss(up) - loss(down)) / 2e-5, abs=1e-6), (name, i)


@pytest.fixture(scope="module")
def cxx(tmp_path_factory):
    tool = shutil.which("c++") or shutil.which("g++")
    if not tool:
        pytest.skip("needs a C++ compiler")
    return tool, tmp_path_factory.mktemp("native")


def test_existing_solver_and_generated_kernels_agree(cxx):
    """mc_network_metal.mm, kernels/exactus.metal as C++, and the JavaScript, after each of the first steps and after many."""
    tool, tmp = cxx
    subprocess.run([tool, "-std=c++17", "-O1", "-w", "-I", str(ROOT / "tests/stubs"), "-I", str(ROOT / "include"), "-x", "c++", str(ROOT / "tests/native.cpp"), "-o", str(tmp / "native")], check=True)
    rng, problems = random.Random(2), []
    for D in range(1, 7):
        for degree in range(0, 4):
            rows = sorted(rng.sample(range(2 ** D), max(1, rng.randint(2 ** D // 2, 2 ** D))))
            y = [rng.choice([-1, 1]) for _ in rows]
            for epochs in (1, 2, 3, 4, 60):
                problems.append((rows, y, D, degree, epochs, rng.choice([1, 4, 64]), rng.choice([0.002, 0.004]), rng.choice([1e-3, 0.1]), rng.choice([0.5, 10])))
    text = "\n".join(f"{len(r)} {D} {k} {e} {b} {lr} {lam} {g}\n{' '.join(map(str, r))}\n{' '.join(map(str, y))}" for r, y, D, k, e, b, lr, lam, g in problems)
    out = subprocess.run([str(tmp / "native")], input=text, text=True, capture_output=True, check=True).stdout.splitlines()
    assert len(out) == 5 * len(problems)
    lines = [[float(v) for v in line.split()] for line in out]
    js = node({str(i): {"op": "steps", "n": D, "rows": r, "target": y, "masks": [int(m) for m in lines[5 * i]], "w0": [0] * len(lines[5 * i]), "epochs": e, "batch": b, "lr": lr, "lam": lam, "gmax": g, "tau": 0} for i, (r, y, D, k, e, b, lr, lam, g) in enumerate(problems)})
    for i, p in enumerate(problems):
        _, w, mine, yhat, out = lines[5 * i:5 * i + 5]
        old = {"w": w, "yhat": yhat}
        agree(old, {"w": mine, "yhat": out}, ("C++", p))
        agree(old, js[str(i)], ("JavaScript", p))


@pytest.mark.skipif(platform.system() != "Darwin", reason="needs a Mac: runs the generated Metal file")
def test_metal_kernels_agree_with_javascript(cxx):
    tool, tmp = cxx
    subprocess.run([tool, "-std=c++17", "-fobjc-arc", str(ROOT / "tests/metal.mm"), "-framework", "Foundation", "-framework", "Metal", "-framework", "CoreGraphics", "-o", str(tmp / "metal")], check=True)
    jobs = step_jobs()
    row = lambda v: " ".join(map(str, v))
    text = "\n".join("\n".join([row([len(j["rows"]), len(j["masks"]), *(j[k] for k in ("epochs", "batch", "lr", "lam", "gmax", "tau", "n"))]), row(j["rows"]), row(j["target"]), row(j["masks"]), row(j["w0"])]) for j in jobs.values())
    done = subprocess.run([str(tmp / "metal"), str(ROOT / "kernels/exactus.metal")], input=text, text=True, capture_output=True)
    if done.returncode == 3:
        pytest.skip("this Mac offers no Metal device")
    assert done.returncode == 0, done.stderr
    lines = [[float(v) for v in line.split()] for line in done.stdout.splitlines()]
    for i, (name, want) in enumerate(node(jobs).items()):
        agree(want, {"w": lines[2 * i], "yhat": lines[2 * i + 1]}, name)


@needs_chrome
def test_webgpu_agrees_with_the_cpu():
    fits = {k: j for k, j in tables().items() if not k.startswith("random") or int(k[6:]) < 40}
    jobs = {**step_jobs(), **fits}
    out = chrome.run(jobs)
    if not out["adapter"]:
        assert not SOFTWARE, "EXACTUS_SOFTWARE_GPU is set, but Chrome offered no adapter"
        pytest.skip("Chrome offers no WebGPU adapter here")
    want, worst = node(jobs), 0
    for name, got in out["results"].items():
        assert "error" not in got, (name, got)
        if jobs[name]["op"] == "steps":
            worst = max(worst, agree(want[name], got, name))
        else:
            assert (got["tables"], got["v"], got["exact"]) == (want[name]["tables"], want[name]["v"], want[name]["exact"]), name
            for i in range(jobs[name]["m"]):
                worst = max(worst, agree({k: want[name][k][i] for k in ("w", "yhat")}, {k: got[k][i] for k in ("w", "yhat")}, name))
    print(f"adapter: {out['adapter']}; largest difference {worst:.1e}")


# ---------- the page ----------
def hard_table():
    rng = random.Random(1)
    return ["".join("?" if rng.random() < 0.4 else rng.choice("01") for _ in range(64)) for _ in range(8)]


def hard_link():
    state = {"name": "hard", "inputs": [f"x{j}" for j in range(6)], "outputs": [f"y{i}" for i in range(8)], "cells": hard_table(), "free": True, "form": "anf"}
    return subprocess.run(["node", "-e", f"import('./viewer/table.mjs').then(t => process.stdout.write(t.writeHash({json.dumps(state)})))"], cwd=ROOT, text=True, capture_output=True, check=True).stdout


@needs_chrome
@pytest.mark.parametrize("no_gpu", [False, True], ids=["as it comes", "without WebGPU"])
def test_the_page(no_gpu):
    r = chrome.run({"noGpu": no_gpu, "kill": True, "hard": hard_link()}, page="ui.html")["results"]
    assert not r["errors"]
    if no_gpu:
        assert r["backend"] == "JS CPU (no WebGPU)"
    print("page ran on", r["backend"])
    start = r["start"]
    assert start["verdict"] == "EXACT · ONE OF SEVERAL" and start["state"] == "several" and "a 64" not in start["why"] and "64 for each output" in start["why"] and start["sigma"] == "0.00" and "other circuits" in start["why"] and r["ink"] > 100 and "weights are not zero" in r["scope"]
    assert start["marks"][:10] == ["✓"] * 10 and start["marks"][10:] == ["open"] * 6
    assert r["grid"]["role"] == "grid" and r["grid"]["cells"] == 112 and r["grid"]["stops"] == 1 and r["grid"]["label"].startswith("a, row 12: not specified, the logic gives")
    assert r["and2"]["verdict"] == "EXACT · THE ONLY CIRCUIT" and "a·b" in r["and2"]["equations"].replace("x1·x0", "a·b") and r["focus"] == "1"
    assert r["dimmed"][0] == "FITTING" and r["dimmed"][1] > 0 and r["dimmed"][2] and not r["dimmed"][3]
    assert [r[k]["cells"] for k in ("or", "open", "keys", "clicks")] == ["0101", "0?01", "0111", "0110"] and [r[k]["verdict"] for k in ("or", "open", "keys", "clicks")] == ["EXACT · " + v for v in ("THE ONLY CIRCUIT", "ONE OF SEVERAL", "THE ONLY CIRCUIT", "THE ONLY CIRCUIT")]
    assert "^" in r["clicks"]["v"] or "~" in r["clicks"]["v"]    # the circuit on show is the last table's, not an earlier one's
    assert re.fullmatch(r"\d OF 4 WRONG", r["wrong"]["verdict"]) and r["wrong"]["bad"] > 0 and r["wrong"]["state"] == "wrong" and "WARNING" in r["wrong"]["v"] and r["right"]["verdict"] == "EXACT · THE ONLY CIRCUIT" and r["right"]["bad"] == 0
    assert "cannot" not in r["wrong"]["why"] and "a higher degree may do better" in r["wrong"]["why"]
    assert r["fixed"]["verdict"] == "EXACT · THE ONLY ONE OF DEGREE ≤ 2" and r["fixed"]["state"] == "degree" and "the only one of degree 2 or less for y" in r["fixed"]["why"]
    assert r["higher"]["cells"] == "??100000" and r["higher"]["sigma"] == "0.00" and r["higher"]["verdict"] == "EXACT · THE ONLY ONE OF DEGREE ≤ 2" and "other circuits, all of higher degree, fit it as well" in r["higher"]["why"] and "circuits fit it" not in r["higher"]["why"]
    assert r["loose"]["verdict"] == "EXACT · ONE OF SEVERAL" and "match the specified cells: 2." in r["loose"]["why"] and "No circuit of degree 1 or less matches y" in r["loose"]["why"]
    assert r["half"]["verdict"] == "carry UNSPECIFIED" and r["half"]["state"] == "wrong" and "carry has no specified cell" in r["half"]["why"]
    assert all(t == ["true", False, 1] for t in r["tabs"].values())
    assert r["schematic"] == {"kinds": "AND AND INV INV OR", "on": "y = 1"} and r["gate"]
    assert "?" in r["masked"]["cells"] and "cells right" in r["truth"] and (r["linked"]["cells"], r["linked"]["v"]) == (r["masked"]["cells"], r["masked"]["v"])
    assert r["pasted"]["cells"] == "0?1??1??" and r["pasted"]["verdict"] == "EXACT · ONE OF SEVERAL" and r["guessed"]["cells"] == "000111??" and "read as 2 inputs and 2 outputs" in r["guessed"]["why"]
    assert r["refused"][0] and r["refused"][1] and r["badName"] and "module picker" in r["named"]["v"] and "output wire q" in r["named"]["v"]
    assert r["empty"]["verdict"] == "NOTHING SPECIFIED" and r["badLink"]["verdict"].startswith("EXACT · ") and "preset" in r["badLink"]["why"]
    print(f"longest the page was busy: {r['hard']['gap']:.0f} ms")
    assert r["hard"]["cells"].count("?") > 150 and r["hard"]["bad"] == 0 and "may not be minimal" in r["hard"]["why"] and r["hard"]["gap"] < 1000
    assert r["overtaken"]["cells"] == "0001" and r["overtaken"]["verdict"] == "EXACT · THE ONLY CIRCUIT"
    if "killed" in r:
        assert r["killed"]["verdict"] == "EXACT · THE ONLY CIRCUIT" and r["killed"]["backend"] == "cpu" and "WebGPU stopped" in r["killed"]["why"]


def test_the_page_asks_no_other_server_for_anything():
    for f in [ROOT / "viewer" / "index.html", *(ROOT / "viewer").glob("*.mjs"), *(ROOT / "viewer").glob("*.svg")]:
        text = f.read_text()
        assert not re.search(r"""\b(src|href)=["']?(https?:)?//|fetch\(|XMLHttpRequest|sendBeacon|WebSocket|from ['"]https?:|import\(['"]https?:|url\(https?:""", text), f.name
