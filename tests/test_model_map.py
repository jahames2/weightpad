# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import math
import sys

import pytest

pytest.importorskip("pytestqt")
import torch
from PySide6.QtCore import QRectF, Qt
from test_diff import NAN

from weightpad import diff, theme
from weightpad.center_tabs import Measurement
from weightpad.diff_view import DiffView
from weightpad.model_map import ModelMap, arrange, change_color, score_color
from weightpad.model_store import ModelStore
from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait

pytestmark = pytest.mark.qt_smoke

LAYER = [f"self_attn.{k}_proj.{w}" for k in "qkv" for w in ("weight", "bias")] + [
    "self_attn.o_proj.weight", "mlp.gate_proj.weight", "mlp.up_proj.weight", "mlp.down_proj.weight",
    "input_layernorm.weight", "post_attention_layernorm.weight"]
GPT2 = [f"{part}.{w}" for part in ("ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.c_fc", "mlp.c_proj")
        for w in ("weight", "bias")]


def llama(layers):
    return ["model.embed_tokens.weight", *(f"model.layers.{i}.{x}" for i in range(layers) for x in LAYER),
            "model.norm.weight", "lm_head.weight"]


def gpt2(layers):
    return ["transformer.wte.weight", "transformer.wpe.weight",
            *(f"transformer.h.{i}.{x}" for i in range(layers) for x in GPT2),
            "transformer.ln_f.weight", "transformer.ln_f.bias"]


def store_of(names):
    model = torch.nn.Module()
    for name in names:
        *path, last = name.split(".")
        m = model
        for part in path:
            if part not in m._modules:
                m.add_module(part, torch.nn.Module())
            m = m._modules[part]
        m.register_parameter(last, torch.nn.Parameter(torch.ones(2, 3)))
    s = ModelStore()
    s.attach(model, None, "made up")
    return s


@pytest.fixture
def show(qtbot):
    def make(store, w=640, h=560):
        v = ModelMap(store)
        qtbot.addWidget(v)
        v.resize(w, h)
        v.show()
        qtbot.waitUntil(lambda: v.changes.ready or not store.loaded)
        return v
    return make


def tile(v, name) -> QRectF:
    return v.chart._geometry().rects[v.chart.names.index(name)]


def words(v, name):
    return v.chart.tooltip_text(v.chart.names.index(name))


# ------------------------------------------------------------------------ arrangement
def test_columns_of_a_llama_like_model():
    a = arrange(llama(3))
    assert a.before == ["model.embed_tokens.weight"] and a.after == ["model.norm.weight", "lm_head.weight"]
    assert [(c.group, c.label) for c in a.columns if not c.small] == [
        ("Attention", "Query"), ("Attention", "Key"), ("Attention", "Value"), ("Attention", "Output"),
        ("Feed-forward", "Gate"), ("Feed-forward", "Input"), ("Feed-forward", "Output"),
        ("Norms", "1st"), ("Norms", "2nd")]
    keys = [c.key for c in a.columns]
    assert keys.index("self_attn.q_proj.bias") == keys.index("self_attn.q_proj.weight") + 1


def test_columns_of_gpt2():
    a = arrange(gpt2(2))
    assert len(a.before) == len(a.after) == 2 and list(a.layers) == [0, 1]
    assert [c.label for c in a.columns if not c.small] == ["Q, K, V", "Output", "Input", "Output", "1st", "2nd"]


def test_biases_listed_first_still_follow_their_weight():
    a = arrange(["model.layers.0.self_attn.q_proj.bias", "model.layers.0.self_attn.q_proj.weight"])
    assert [c.key[-6:] for c in a.columns] == ["weight", "j.bias"]


@pytest.mark.parametrize("names", [llama(2), llama(24), llama(80), gpt2(12), ["w"], ["a.weight", "b.weight"],
                                   llama(2) + ["model.layers.2.block_sparse_moe.experts.%d.w1.weight" % i
                                               for i in range(64)]])
@pytest.mark.parametrize("size", [(360, 420), (640, 560), (1100, 900)])
def test_every_tensor_has_one_tile_that_can_be_clicked(show, names, size):
    v = show(store_of(names), *size)
    c = v.chart
    g = c._geometry()
    assert sorted(c.names) == sorted(names) and len(g.rects) == len(names)
    for i, r in enumerate(g.rects):
        assert QRectF(c.rect()).contains(r), c.names[i]
        assert r.width() >= 3 and r.height() >= 8
        assert c._mark_at(g, r.center().x(), r.center().y()) == i
    if len(names) < 400:
        assert not any(a.intersects(b) for i, a in enumerate(g.rects) for b in g.rects[i + 1:])


# ----------------------------------------------------------------------------- changes
def test_colours_and_words_follow_the_changes(show, store, names, qtbot):
    v = show(store)
    assert "Nothing has changed" in v.sentence.text() and "not changed" in words(v, names["mlp"])
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 0.0})
    store.push({"op": "scale", "targets": [names["embed"]], "factor": 1.05})
    v.refresh()
    qtbot.waitUntil(lambda: v.changes.ready)
    total = len(store.params)
    assert v.sentence.text() == f"2 of {total} tensors changed, in layer 0 and outside the layers."
    colors = {n: v.chart._tile_color(n).name() for n in store.names()}
    assert colors[names["mlp1"]] == theme.hex_("raised") and colors[names["mlp"]] == theme.hex_("edited")
    assert len({colors[names[n]] for n in ("mlp", "mlp1", "embed")}) == 3
    text = words(v, names["mlp"])
    assert "Layer 0 · Feed-forward input" in text and "64 × 32" in text and "100%" in text and names["mlp"] in text
    image = v.chart.grab().toImage()
    at = tile(v, names["mlp"]).center().toPoint() * image.devicePixelRatio()
    assert image.pixelColor(at).name() == theme.hex_("edited")


def test_stronger_changes_have_stronger_colours():
    from weightpad.diff import TensorDiff

    def contrast(relative):
        return theme.contrast(change_color(TensorDiff("w", 9, 1, 11.1, 1.0, 1.0, relative, 0)), theme.color("raised"))

    steps = [contrast(x) for x in (1e-6, 0.05, 0.3, 0.9)]
    assert steps == sorted(steps) and steps[0] > 1.1 and len(set(steps)) == 4
    assert contrast(None) == steps[-1]  # it was all 0 before
    assert score_color(0) != score_color(1)


def test_broken_numbers_get_a_cross_and_a_place_in_the_legend(show, store, names):
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 1.0})
    store.params[names["mlp"]].data[0, 0] = NAN
    v = show(store)
    assert v.chart._is_broken(names["mlp"]) and "broken" in words(v, names["mlp"])
    assert "broken" in v.legend.accessibleName()


def test_colours_fade_until_they_are_right_again(show, store, names, qtbot, monkeypatch):
    v = show(store)
    monkeypatch.setattr(diff, "PIECE", 16)
    monkeypatch.setattr(Measurement, "SLICE", 0.0)
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 0.0})
    v.refresh()
    assert v.chart.outdated and "being measured" in words(v, names["mlp"]) and "Measuring" in v.sentence.text()
    qtbot.waitUntil(lambda: v.changes.ready)
    assert not v.chart.outdated and "100%" in words(v, names["mlp"])


def test_what_the_other_tab_measured_is_not_measured_again(store, names, qtbot, monkeypatch):
    from weightpad import model_map

    store.push({"op": "fill", "targets": [names["mlp"]], "value": 0.0})
    d = DiffView(store)
    m = ModelMap(store, d.changes)
    for w in (d, m):
        qtbot.addWidget(w)
    d.show()
    qtbot.waitUntil(lambda: d.changes.ready)
    monkeypatch.setattr(model_map, "diff_all_steps", lambda *_a: pytest.fail("measured twice"))
    m.show()
    assert "1 of" in m.sentence.text()


def test_a_window_cleaned_up_during_the_work_is_no_error(store):
    import shiboken6

    m = Measurement(store)

    def steps():
        yield
        shiboken6.delete(m)
        return "done"
    m._key, m._steps, m._state = (store.revision, "x"), steps(), m.MEASURING
    m._timer.stop = lambda: None
    m._tick()


# -------------------------------------------------------------------------- importance
def test_importance(show, store, names, qtbot):
    v = show(store)
    assert not v.modes.isVisible()
    v.set_scores({0: 0.2, 1: 1.6})
    assert v.modes.isVisible() and v.sentence.text() == "Layer 1 matters most."
    assert v.chart._tile_color(names["mlp1"]).name() == score_color(1.0).name()
    assert v.chart._tile_color(names["mlp"]).name() == score_color(0.125).name()
    assert v.chart._tile_color(names["embed"]).name() == theme.hex_("raised")
    assert "1.6" in words(v, names["mlp1"]) and "not measured" in words(v, names["embed"])
    v.by_change.click()
    assert v.chart.scores is None and "Nothing has changed" in v.sentence.text()
    v.by_score.click()
    store.push({"op": "scale", "targets": [names["mlp"]], "factor": 2.0})
    v.refresh()
    assert "before your latest edits" in v.hint.text()
    v.set_scores(None)
    qtbot.waitUntil(lambda: v.changes.ready)
    assert not v.modes.isVisible() and "1 of" in v.sentence.text()


def test_edits_that_were_only_tried_out_leave_importance_up_to_date(show, store, names):
    v, mine = show(store), {"op": "scale", "targets": [names["mlp"]], "factor": 2.0}
    v.set_scores({0: 0.2, 1: 1.6})
    with store.trial() as use:
        use([mine])
    v.refresh()
    assert "skipped in turn" in v.hint.text()
    store.push(mine)
    v.refresh()
    assert "before your latest edits" in v.hint.text()
    store.undo()
    v.refresh()
    assert "skipped in turn" in v.hint.text()


@pytest.mark.parametrize("scores,text", [({0: None, 1: 0.5}, "breaks without layer 0"), ({}, "No layer stands out"),
                                         ({0: -0.1, 1: -0.2}, "No layer stands out"),
                                         ({0: math.inf, 1: math.nan}, "breaks without layers 0 and 1")])
def test_odd_scores(show, store, names, scores, text):
    v = show(store)
    v.set_scores(scores)
    assert text in v.sentence.text()
    words(v, names["mlp"])
    v.grab()


# ----------------------------------------------------------------- mouse and keyboard
def test_a_click_opens_the_tensor(show, store, names, qtbot):
    v = show(store)
    with qtbot.waitSignal(v.open_tensor) as got:
        qtbot.mouseClick(v.chart, Qt.LeftButton, pos=tile(v, names["mlp"]).center().toPoint())
    assert got.args == [names["mlp"]]


def test_arrow_keys(show, qtbot):
    v = show(store_of(llama(80)))
    c = v.chart
    v.activateWindow()
    c.setFocus()
    press = lambda key: qtbot.keyClick(c, key)  # noqa: E731
    at = lambda: c.names[c._cursor]  # noqa: E731
    press(Qt.Key_Down)
    assert at() == "model.embed_tokens.weight"
    press(Qt.Key_Down)
    assert at().startswith("model.layers.0.")
    press(Qt.Key_Home)
    press(Qt.Key_Right)
    assert at() == "model.layers.0.self_attn.q_proj.weight"
    press(Qt.Key_Down)
    assert at() == "model.layers.1.self_attn.q_proj.weight"
    press(Qt.Key_PageDown)
    assert at() == "model.layers.11.self_attn.q_proj.weight"
    for _ in range(7):
        press(Qt.Key_PageDown)
    assert at() in ("model.norm.weight", "lm_head.weight")
    assert v.scroll.verticalScrollBar().value() > 0  # it follows the keyboard
    press(Qt.Key_Up)
    assert at().startswith("model.layers.79.")
    with qtbot.waitSignal(v.open_tensor) as got:
        press(Qt.Key_Return)
    assert got.args == [at()]


def test_the_tooltip_stays_where_it_can_be_seen(show, qtbot):
    """In a map that is scrolled, the space above a tile may be out of sight."""
    v = show(store_of(llama(80)), 500, 400)
    bar = v.scroll.verticalScrollBar()
    bar.setValue(bar.maximum() // 2)
    seen = v.chart.visibleRegion().boundingRect()
    g = v.chart._geometry()
    i = next(i for i, r in enumerate(g.rects) if r.top() > seen.top() + 4)
    drawn = []

    class Painter:
        def __getattr__(self, name):
            return lambda *a: drawn.append(a[0]) if name == "drawRoundedRect" else None

    v.chart._draw_tooltip(Painter(), g, i)
    assert QRectF(seen).contains(drawn[0])


# ---------------------------------------------------------------------- in the window
@pytest.mark.skipif(sys.platform == "win32", reason="measured with the fonts of Linux")
def test_no_sideways_scrolling_in_a_narrow_window(show, qapp):
    names = llama(24)
    names += [f"model.layers.{i}.self_attn.{k}_proj.bias" for i in range(24) for k in "qkv"]
    v = show(store_of(names), 400, 460)
    area = v.scroll
    qapp.processEvents()
    v.resize(v.width() + 288 - area.viewport().width(), 460)  # what a window of 900 px leaves for the chart
    qapp.processEvents()
    assert area.viewport().width() == 288
    assert area.horizontalScrollBar().maximum() == 0 and v.chart.width() <= area.viewport().width()
    g = v.chart._geometry().rects
    big = [r for r, n in zip(g, v.chart.names) if n.startswith("model.layers.") and n.endswith(".weight")]
    assert min(r.width() for r in big) >= 14 and min(r.width() for r in g) >= 4


def test_in_the_window(make_window, qtbot, tiny_model):
    win = make_window()
    v = ModelMap(win.store)
    win.center.add_view(v, "Map", "map")
    win.center.show_view(v)
    assert v.empty.heading.text() == "No model open"
    open_and_wait(win, qtbot, tiny_model)
    qtbot.waitUntil(lambda: v.changes.ready)
    assert v.chart.count() == len(win.store.params)
    win.apply_edit(fill(mlp(win)))
    qtbot.waitUntil(lambda: v.changes.ready)
    assert "1 of" in v.sentence.text()
    v.set_scores({0: 1.0, 1: 2.0})
    win.edits.forget()
    win.close_model()
    assert v.empty.isVisible() and v._scores is None and v.chart.count() == 0
