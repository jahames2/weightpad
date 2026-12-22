# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import pytest

pytest.importorskip("pytestqt")
import torch
from test_diff import NAN, plain_store, raw

from weightpad import stats
from weightpad.center_tabs import Measurement
from weightpad.stats import explain, tensor_stats
from weightpad.stats_view import StatsView

pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def show(qtbot):
    def make(store, name=None):
        v = StatsView(store)
        qtbot.addWidget(v)
        v.resize(620, 640)
        v.set_tensor(name)
        v.show()
        qtbot.waitUntil(lambda: v.stats.ready or name is None)
        return v
    return make


def texts(v):
    return [v.figures.itemAt(i).widget().text() for i in range(v.figures.count())]


def test_figures_and_histogram_are_those_of_the_tensor(show, store, names):
    v = show(store, names["mlp"])
    s = tensor_stats(store, names["mlp"])
    assert v.chart.counts == s.histogram and v.chart.outline is None
    assert texts(v) == [part for row in explain(s) for part in row]
    assert v.title.full_text() == "Layer 0 · Feed-forward input" and v.shape.text() == "64 × 32"


def test_an_edited_tensor_is_shown_against_its_original(show, store, names, qtbot):
    v = show(store, names["mlp"])
    before = tensor_stats(store, names["mlp"])
    store.push({"op": "scale", "targets": [names["mlp"]], "factor": 3.0})
    v.refresh()
    qtbot.waitUntil(lambda: v.stats.ready)
    now = tensor_stats(store, names["mlp"])
    assert v.chart.counts == now.histogram
    assert v.chart.outline == tensor_stats(store, names["mlp"], original=True).histogram
    assert any(f"Before your edits: {stats.show(before.std)}." in t for t in texts(v))
    assert "Before" not in texts(v)[2]  # how many numbers there are didn't change
    store.undo()
    v.refresh()
    qtbot.waitUntil(lambda: v.stats.ready)
    assert v.chart.outline is None and not any("Before" in t for t in texts(v))


def test_empty_states(show, store, names):
    v = show(store)
    assert v.empty.heading.text() == "Pick a tensor to see its stats" and v.empty.isVisible()
    v.set_tensor(names["norm"])
    assert v.content.isVisible()
    store.unload()
    v.set_tensor(None)
    assert v.empty.heading.text() == "No model open"


@pytest.mark.parametrize("x", [[0.0] * 50, [7.5] * 50, [2.0], [[NAN, NAN]], torch.zeros(0, 3)],
                         ids=["zeros", "constant", "one", "broken", "none"])
def test_odd_tensors_look_fine(show, x):
    s = plain_store(w=x)
    v = show(s, "w")
    assert v.content.isVisible() and texts(v) == [part for row in explain(tensor_stats(s, "w")) for part in row]
    assert not v.grab().isNull()


def test_all_numbers_broken_by_an_edit(show):
    s = plain_store(w=[1.0, 2.0, 3.0])
    s.push({"op": "fill", "targets": ["w"], "value": 5.0})
    raw(s, "w", [NAN] * 3)
    v = show(s, "w")
    assert v.chart.outline and sum(v.chart.outline) == 3 and any("no longer real amounts" in t for t in texts(v))
    v.grab()


def test_nothing_old_is_shown_while_measuring(show, store, names, qtbot, monkeypatch):
    v = show(store, names["mlp"])
    monkeypatch.setattr(stats, "PIECE", 16)
    monkeypatch.setattr(Measurement, "SLICE", 0.0)
    v.set_tensor(names["mlp1"])
    assert v.chart.count() == 0 and texts(v) == [] and v.chart.empty_text == "Measuring this tensor…"
    qtbot.waitUntil(lambda: v.stats.ready)
    assert v.chart.counts == tensor_stats(store, names["mlp1"]).histogram


def test_failure_offers_another_try(show, store, names, qtbot, monkeypatch):
    from weightpad import stats_view

    def broken(*_a, **_k):
        raise MemoryError("no room")
        yield

    real = stats_view.tensor_stats_steps
    monkeypatch.setattr(stats_view, "tensor_stats_steps", broken)
    v = StatsView(store)
    qtbot.addWidget(v)
    v.set_tensor(names["mlp"])
    v.show()
    assert "couldn't be measured" in v.empty.heading.text() and v.empty.button.isVisible()
    monkeypatch.setattr(stats_view, "tensor_stats_steps", real)
    v.empty.button.click()
    qtbot.waitUntil(lambda: v.stats.ready)
    assert v.content.isVisible()
