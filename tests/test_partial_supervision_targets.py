"""Target tables of boolean_partial_supervision.py. Nothing is fitted here:
mc_network is replaced by an empty stub, so the native build is not needed."""
import importlib
import os
import sys
import types

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

# Expected 0/1 outputs; row r has input bit i equal to (r >> i) & 1.
EXPECTED = {
    "AND2":  [0, 0, 0, 1],
    "OR2":   [0, 1, 1, 1],
    "XOR2":  [0, 1, 1, 0],
    "XNOR2": [1, 0, 0, 1],
    "MAJ3":  [0, 0, 0, 1, 0, 1, 1, 1],
    "MUX3":  [0, 0, 1, 0, 0, 1, 1, 1],  # inputs (s, a, b): b if s else a
}


@pytest.fixture
def bps(monkeypatch):
    monkeypatch.syspath_prepend(ROOT)
    monkeypatch.setitem(sys.modules, "mc_network", types.ModuleType("mc_network"))
    for name in ("bench_logic", "boolean_partial_supervision"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield importlib.import_module("boolean_partial_supervision")
    for name in ("bench_logic", "boolean_partial_supervision"):
        sys.modules.pop(name, None)


def test_every_task_is_covered(bps):
    assert {t.name for t in bps.TASKS} == set(EXPECTED)


@pytest.mark.parametrize("name", EXPECTED)
def test_target_table(bps, name):
    task = next(t for t in bps.TASKS if t.name == name)
    X, y = bps.build_truth_pm1(task)
    for r, x in enumerate(X):
        assert x.tolist() == [1 if (r >> i) & 1 else -1 for i in range(task.n_bits)]
    assert y.tolist() == [2 * v - 1 for v in EXPECTED[name]]


@pytest.mark.parametrize("name", EXPECTED)
def test_augmented_rows_keep_true_labels(bps, name):
    task = next(t for t in bps.TASKS if t.name == name)
    X, y = bps.build_truth_pm1(task)
    X_aug, y_aug = bps.augment_orbit(X, y, list(range(len(X))), task.perms,
                                     task.allow_global_flip, task.custom_aug)
    assert len(X_aug) == len(y_aug) >= len(X)
    for x, label in zip(X_aug, y_aug):
        row = sum(1 << i for i, v in enumerate(x) if v > 0)
        assert label == 2 * EXPECTED[name][row] - 1
