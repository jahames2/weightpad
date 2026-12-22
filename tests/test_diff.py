# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import json
import math
import subprocess
import sys

import numpy as np
import pytest
import torch

from weightpad import diff
from weightpad.diff import Cancelled, diff_all, difference_blocks, overview_blocks, tensor_diff
from weightpad.model_store import ModelStore

NAN, INF = float("nan"), float("inf")


def plain_store(**tensors):
    """A store around any tensors at all, without a language model."""
    s = ModelStore()
    model = torch.nn.Module()
    for name, t in tensors.items():
        t = t.float().clone() if isinstance(t, torch.Tensor) else torch.tensor(t, dtype=torch.float32)
        model.register_parameter(name, torch.nn.Parameter(t))
    s.attach(model, None, "plain")
    return s


def put(store, name, *cells):
    for row, col, value in cells:
        store.push({"op": "cells", "tensor": name, "mode": "set", "value": value,
                    "ranges": [[row, row + 1, col, col + 1]]})


def raw(store, name, value):
    """Write numbers an edit isn't allowed to contain (NaN, infinity) but a model can end up with."""
    store.params[name].data.copy_(torch.as_tensor(value, dtype=torch.float32))


def test_hand_computed():
    s = plain_store(w=[[3.0, 0.0], [0.0, 4.0]])
    put(s, "w", (0, 0, 6.0), (0, 1, -4.0))
    d = tensor_diff(s, "w")
    assert (d.count, d.changed, d.percent, d.largest, d.nonfinite) == (4, 2, 50.0, 4.0, 0)
    assert d.l2 == 5.0 and d.relative == 1.0  # changes 3 and -4, original 3 and 4
    assert json.loads(json.dumps(d.to_dict()))["l2"] == 5.0


def test_untouched_tensors_are_never_read(store, names, monkeypatch):
    store.push({"op": "scale", "targets": [names["mlp"]], "factor": 1.5})
    read = []
    monkeypatch.setattr(torch.Tensor, "double", lambda t, _f=torch.Tensor.double: (read.append(t.numel()), _f(t))[1])
    result = diff_all(store)
    assert [d.name for d in result] == store.names()
    assert [d.name for d in result if d.changed] == [names["mlp"]]
    assert sum(read) == 2 * store.params[names["mlp"]].numel()


def test_an_edit_that_changes_nothing(store, names):
    store.push({"op": "scale", "targets": [names["mlp"]], "factor": 1.0})
    d = tensor_diff(store, names["mlp"])
    assert (d.changed, d.largest, d.l2, d.relative) == (0, 0.0, 0.0, 0.0)


def test_all_zero_original_has_no_relative_change():
    s = plain_store(w=torch.zeros(5))
    put(s, "w", (0, 2, 2.0))
    d = tensor_diff(s, "w")
    assert (d.changed, d.l2, d.relative) == (1, 2.0, None)


def test_nan_and_infinity():
    s = plain_store(w=[1.0, 2.0, NAN, INF, 5.0, NAN])
    put(s, "w", (0, 0, 1.5))
    raw(s, "w", [NAN, 4.0, NAN, INF, -INF, 1.0])
    d = tensor_diff(s, "w")
    assert d.changed == 4  # NaN stayed NaN and infinity stayed infinity
    assert d.nonfinite == 2
    assert d.largest == d.l2 == 2.0
    assert d.relative == pytest.approx(2 / math.sqrt(1 + 4 + 25))


def test_only_broken_changes_have_no_size():
    s = plain_store(w=[1.0, 2.0])
    put(s, "w", (0, 0, 9.0))
    raw(s, "w", [NAN, INF])
    d = tensor_diff(s, "w")
    assert (d.changed, d.nonfinite, d.largest, d.l2, d.relative) == (2, 2, None, None, None)
    json.dumps(d.to_dict(), allow_nan=False)


@pytest.mark.parametrize("shape", [(1,), (7,), (5, 6), (3, 4, 5), ()])
def test_shapes_match_numpy_in_small_pieces(shape, monkeypatch):
    monkeypatch.setattr(diff, "PIECE", 7)
    torch.manual_seed(1)
    start = torch.randn(shape)
    s = plain_store(w=start)
    s.push({"op": "noise", "targets": ["w"], "strength": 0.3, "seed": 5})
    change = s.params["w"].data.double().numpy() - start.double().numpy()
    d = tensor_diff(s, "w")
    assert d.changed == np.count_nonzero(change)
    assert d.largest == np.abs(change).max()
    assert d.l2 == pytest.approx(np.linalg.norm(change.ravel()), rel=1e-12)
    assert d.relative == pytest.approx(d.l2 / np.linalg.norm(start.double().numpy().ravel()), rel=1e-12)


def test_right_during_compare_and_with_16_bit_originals():
    s = plain_store(w=[[0.5, 1.0], [2.0, 4.0]])
    put(s, "w", (1, 1, 1.0))
    assert s.originals["w"].dtype == torch.bfloat16
    before, blocks = tensor_diff(s, "w"), difference_blocks(s, "w", 2, 2)
    with s.original_weights():
        assert tensor_diff(s, "w") == before and before.largest == 3.0
        assert difference_blocks(s, "w", 2, 2) == blocks
        assert overview_blocks(s, "w", 2, 2).values == [[0.5, 1.0], [2.0, 1.0]]
        assert overview_blocks(s, "w", 2, 2, original=True).values == [[0.5, 1.0], [2.0, 4.0]]


def test_progress_and_cancel(store, names):
    store.push({"op": "fill", "targets": [names["mlp"], names["norm"]], "value": 0.0})
    seen = []
    diff_all(store, progress=lambda *a: seen.append(a))
    assert [a[:2] for a in seen] == [(0, 2), (1, 2), (2, 2)]
    with pytest.raises(Cancelled):
        diff_all(store, cancel=lambda: True)

    class Mine(Exception):
        pass

    def stop():
        raise Mine

    with pytest.raises(Mine):  # Job.check raises its own exception
        tensor_diff(store, names["mlp"], stop)


# ------------------------------------------------------------------------- blocks
def brute(table, rows, cols):
    table = np.asarray(table, dtype=np.float64)
    r = [i * table.shape[0] // rows for i in range(rows + 1)]
    c = [i * table.shape[1] // cols for i in range(cols + 1)]
    out = []
    for i in range(rows):
        out.append([])
        for j in range(cols):
            block = table[r[i]:r[i + 1], c[j]:c[j + 1]]
            high, low = block.max(), block.min()
            out[-1].append(float(high if high >= -low else low))
    return out


@pytest.mark.parametrize("piece", [1, 5, 13, 1 << 20])
@pytest.mark.parametrize("shape,rows,cols", [((9, 11), 4, 3), ((1, 23), 6, 5), ((8, 8), 8, 8), ((3, 50), 2, 7)])
def test_blocks_match_brute_force(monkeypatch, piece, shape, rows, cols):
    monkeypatch.setattr(diff, "PIECE", piece)
    torch.manual_seed(2)
    start = torch.randn(shape)
    s = plain_store(w=start)
    s.push({"op": "random_zero", "targets": ["w"], "fraction": 0.4, "seed": 1})
    now = s.params["w"].data
    grid = difference_blocks(s, "w", rows, cols)
    rows = min(rows, shape[0])
    assert (grid.rows, grid.cols) == (rows, cols)
    assert grid.values == brute(now.double().numpy() - start.double().numpy(), rows, cols)
    assert overview_blocks(s, "w", rows, cols).values == brute(now, rows, cols)
    assert overview_blocks(s, "w", rows, cols, original=True).values == brute(start, rows, cols)


def test_blocks_lead_back_to_their_cells():
    s = plain_store(w=torch.zeros(10, 7))
    put(s, "w", (6, 5, -2.0))
    grid = difference_blocks(s, "w", 3, 4)
    found = [(r, c) for r in range(3) for c in range(4) if grid.values[r][c]]
    assert len(found) == 1 and grid.largest == 2.0
    r0, r1, c0, c1 = grid.cell_range(*found[0])
    assert r0 <= 6 < r1 and c0 <= 5 < c1
    assert grid.cell_range(2, 3)[1::2] == (10, 7)


def test_blocks_with_broken_numbers():
    s = plain_store(w=[1.0, NAN, INF, 2.0])
    put(s, "w", (0, 0, 3.0))
    raw(s, "w", [3.0, NAN, INF, NAN])
    grid = difference_blocks(s, "w", 1, 4)
    assert grid.values == [[2.0, 0.0, 0.0, None]]  # NaN that was already there isn't a difference
    assert overview_blocks(s, "w", 1, 4).values == [[3.0, None, None, None]]
    json.dumps(grid.to_dict(), allow_nan=False)


def test_blocks_of_untouched_empty_and_extreme_tensors():
    s = plain_store(w=torch.ones(3, 3), none=torch.zeros(0, 4), huge=[3e38, 0.0])
    assert difference_blocks(s, "w", 2, 2).values == [[0.0, 0.0], [0.0, 0.0]]
    assert difference_blocks(s, "none", 2, 2).values == []
    put(s, "huge", (0, 0, -3e38))
    assert difference_blocks(s, "huge", 1, 1).values[0][0] == pytest.approx(-6e38)
    assert tensor_diff(s, "none").percent == 0.0
    with pytest.raises(ValueError):
        overview_blocks(s, "w", 0, 3)


def test_analysis_modules_need_no_qt():
    code = ("import sys\nfrom weightpad import diff, stats, scoring, sweep, importance\n"
            "assert not [m for m in sys.modules if m.startswith('PySide6')]")
    subprocess.run([sys.executable, "-c", code], check=True, cwd=str(__import__("pathlib").Path(__file__).parents[1]))
