# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import json

import numpy as np
import pytest
import torch
from test_diff import INF, NAN, plain_store, put, raw

from weightpad import stats
from weightpad.diff import Cancelled
from weightpad.stats import explain, tensor_stats


def test_hand_computed():
    s = tensor_stats(plain_store(w=[[-2.0, 0.0], [0.0, 2.0]]), "w", bins=4)
    assert (s.count, s.shape, s.mean, s.minimum, s.maximum) == (4, [2, 2], 0.0, -2.0, 2.0)
    assert s.std == pytest.approx(2 ** 0.5)
    assert (s.zeros, s.percent_zeros, s.nonfinite) == (2, 50.0, 0)
    assert s.kurtosis == pytest.approx(8 / 4 - 3)  # fourth powers average 8, variance is 2
    assert s.edges == [-2.0, -1.0, 0.0, 1.0, 2.0]
    assert s.histogram == [1, 0, 2, 1]


@pytest.mark.parametrize("shape", [(5000,), (40, 70), (6, 20, 30)])
def test_matches_numpy_in_small_pieces(shape, monkeypatch):
    monkeypatch.setattr(stats, "PIECE", 999)
    torch.manual_seed(3)
    x = torch.randn(shape) * 0.2 + 0.05
    s = tensor_stats(plain_store(w=x), "w")
    x = x.double().numpy().ravel()
    assert s.mean == pytest.approx(x.mean(), rel=1e-12) and s.std == pytest.approx(x.std(), rel=1e-12)
    d = x - x.mean()
    assert s.kurtosis == pytest.approx((d ** 4).mean() / (d ** 2).mean() ** 2 - 3, rel=1e-9)
    assert (s.minimum, s.maximum) == (x.min(), x.max())
    assert s.histogram == np.histogram(x, bins=np.array(s.edges))[0].tolist()
    assert s.below == (x < s.edges[0]).sum() and s.above == (x > s.edges[-1]).sum()
    assert sum(s.histogram) + s.below + s.above == s.count
    assert s.edges[0] == -s.edges[-1] and len(s.edges) == 102


@pytest.mark.parametrize("value", [0.0, 0.1, -7.5, 1e-40, 3e38])
def test_constant_and_single(value):
    for x in ([value], [value] * 1000):
        s = tensor_stats(plain_store(w=x), "w")
        exact = float(np.float32(value))
        assert (s.mean, s.std, s.minimum, s.maximum, s.kurtosis) == (exact, 0.0, exact, exact, None)
        assert sum(s.histogram) == len(x) and max(s.histogram) == len(x)
        assert s.edges == sorted(set(s.edges))
        json.dumps(s.to_dict(), allow_nan=False)


def test_nan_and_infinity_are_counted_and_left_out():
    s = tensor_stats(plain_store(w=[1.0, NAN, 3.0, INF, 0.0, -INF]), "w", bins=3)
    assert (s.count, s.nonfinite, s.zeros, s.minimum, s.maximum) == (6, 3, 1, 0.0, 3.0)
    assert s.mean == pytest.approx(4 / 3) and s.histogram == [1, 1, 1]
    assert s.percent_zeros == pytest.approx(100 / 6)


def test_nothing_but_broken_numbers():
    s = tensor_stats(plain_store(w=[NAN, INF]), "w", bins=5)
    assert (s.mean, s.std, s.minimum, s.maximum, s.kurtosis) == (None,) * 5
    assert (s.nonfinite, s.histogram, len(s.edges)) == (2, [0] * 5, 6)
    assert [label for label, _, _ in explain(s)] == ["Numbers", "Exactly zero", "Broken numbers"]
    json.dumps(s.to_dict(), allow_nan=False)


def test_broken_numbers_that_hide_from_the_sample(monkeypatch):
    monkeypatch.setattr(stats, "SAMPLE", 2)
    s = tensor_stats(plain_store(w=[NAN, 1.0, NAN, 2.0]), "w", bins=2)  # every second number is sampled
    assert s.edges == [1.0, 1.5, 2.0] and s.histogram == [1, 1]


def test_edited_and_original_share_their_edges():
    torch.manual_seed(4)
    st = plain_store(w=torch.randn(30, 100))
    st.push({"op": "scale", "targets": ["w"], "factor": 3.0})
    now, then = tensor_stats(st, "w"), tensor_stats(st, "w", original=True)
    assert now.edges == then.edges
    assert now.std == pytest.approx(3 * then.std, rel=1e-6)
    assert then.original and not now.original
    with st.original_weights():
        assert tensor_stats(st, "w") == now and tensor_stats(st, "w", original=True) == then


def test_one_huge_number_does_not_flatten_the_histogram():
    torch.manual_seed(5)
    st = plain_store(w=torch.randn(100, 100))
    before = tensor_stats(st, "w")
    put(st, "w", (3, 3, 1e6))
    after = tensor_stats(st, "w")
    assert after.above >= 1 and after.maximum == 1e6
    assert after.edges[-1] < 2 * before.edges[-1]


def test_mostly_zero_tensor_shows_its_exceptions():
    x = torch.zeros(10_000)
    x[1234] = 5.0
    s = tensor_stats(plain_store(w=x), "w", bins=10)
    assert s.edges[-1] == 5.0 and s.histogram[0] == 9999 and s.histogram[-1] == 1


def test_empty_and_bad_bins():
    st = plain_store(w=torch.zeros(0, 3))
    s = tensor_stats(st, "w")
    assert (s.count, s.percent_zeros, s.mean) == (0, 0.0, None)
    assert explain(s)[0][2] == "This table is empty."
    with pytest.raises(ValueError):
        tensor_stats(st, "w", bins=0)


def test_cancel(store, names):
    with pytest.raises(Cancelled):
        tensor_stats(store, names["mlp"], cancel=lambda: True)


def test_explain_says_only_what_is_true():
    torch.manual_seed(6)
    for x in (torch.randn(5000), torch.rand(5000), torch.randn(5000) ** 5, torch.tensor([0.0] * 99 + [50.0]),
              torch.randint(0, 2, (999,)).float()):
        s = tensor_stats(plain_store(w=x), "w")
        text = {label: (value, sentence) for label, value, sentence in explain(s)}
        inside = ((x >= s.mean - 2 * s.std) & (x <= s.mean + 2 * s.std)).float().mean()
        assert inside >= 0.75 and "three quarters" in text["Spread"][1]
        far = "much further" in text["Far-out numbers"][1]
        assert far == (s.kurtosis > 1)


def test_explain_wording():
    st = plain_store(w=[[1.0, 0.0, 2.0], [3.0, 4.0, 0.5]])
    rows = {label: (value, sentence) for label, value, sentence in explain(tensor_stats(st, "w"))}
    assert rows["Numbers"] == ("6", "That is how many this table holds, as 2 rows of 3.")
    assert rows["Exactly zero"][0] == "16.67%" and rows["Exactly zero"][1].startswith("1 of the 6 numbers is exactly 0")
    assert rows["Smallest and largest"][0] == "0 to 4"
    put(st, "w", (0, 0, 1.0))
    raw(st, "w", [[NAN] * 3, [0.0] * 3])
    rows = {label: (value, sentence) for label, value, sentence in explain(tensor_stats(st, "w"))}
    assert rows["Broken numbers"][0] == "3" and "restore" in rows["Broken numbers"][1]
    assert rows["Spread"][1] == "There is no spread: all the numbers are the same."
