# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import pytest
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QDialog, QLabel, QPushButton

from weightpad import theme, tools_panel
from weightpad.model_store import is_norm, layer_of
from weightpad.tools_panel import ToolsDialog


@pytest.fixture
def make_dialog(qtbot, store):
    def _make(current=None, s=None):
        d = ToolsDialog(s or store, current)
        qtbot.addWidget(d)
        return d

    return _make


def apply(d):
    assert d.apply_button.isEnabled(), d.problem.text()
    d.apply_button.click()
    assert d.result() == QDialog.Accepted
    return d.result_edit


def layer_names(store, layer, norms=False):
    return [n for n in store.names() if layer_of(n) == layer and (norms or not is_norm(n))]


def non_norm(store):
    return [n for n in store.names() if not is_norm(n)]


# ----------------------------------------------------------------------------- result_edit contract
@pytest.mark.parametrize("scope", ["tensor", "layer", "match", "all"])
@pytest.mark.parametrize("op", ["random_zero", "prune", "noise", "scale", "fill"])
def test_simple_ops_result(make_dialog, store, names, op, scope):
    d = make_dialog(names["mlp"])
    d.set_op(op)
    d.set_scope(scope)
    d.layer.setValue(1)
    d.match.setText("up_proj")
    d.percent.setValue(25)
    d.seed.setValue(7)
    d.strength.setValue(0.75)
    d.factor.setValue(-1.5)
    d.value.setValue(0.5)
    targets = {"tensor": [names["mlp"]], "layer": layer_names(store, 1),
               "match": [n for n in non_norm(store) if "up_proj" in n], "all": non_norm(store)}[scope]
    where = {"tensor": names["mlp"], "layer": "layer 1", "match": "tensors matching 'up_proj'",
             "all": "whole model"}[scope]
    expected = {
        "random_zero": {"op": "random_zero", "targets": targets, "fraction": 0.25, "seed": 7,
                        "label": f"deleted random 25% — {where}"},
        "prune": {"op": "prune", "targets": targets, "fraction": 0.25, "label": f"deleted smallest 25% — {where}"},
        "noise": {"op": "noise", "targets": targets, "seed": 7, "strength": 0.75,
                  "label": f"noise ×0.75 — {where}"},
        "scale": {"op": "scale", "targets": targets, "factor": -1.5, "label": f"multiplied by -1.5 — {where}"},
        "fill": {"op": "fill", "targets": targets, "value": 0.5, "label": f"set to 0.5 — {where}"},
    }[op]
    assert apply(d) == expected


def test_norms_option(make_dialog, store):
    d = make_dialog(None)
    d.set_op("scale")
    d.set_scope("all")
    assert apply(d)["targets"] == non_norm(store)
    d = make_dialog(None)
    d.set_op("scale")
    d.norms.setChecked(True)
    assert apply(d)["targets"] == store.names()


def test_tensor_scope_includes_norm_tensor(make_dialog, names):
    d = make_dialog(names["norm"])
    d.set_op("fill")
    assert d.scope_key == "tensor"
    assert apply(d)["targets"] == [names["norm"]]


def test_head_result(make_dialog, store):
    d = make_dialog(None)
    d.set_op("head")
    d.layer.setValue(1)
    d.head.setValue(2)
    name = next(n for n in store.names() if n.endswith("layers.1.self_attn.o_proj.weight"))
    rows = store.as_2d(name).shape[0]
    assert apply(d) == {"op": "cells", "tensor": name, "mode": "set", "value": 0.0,
                        "ranges": [[0, rows, 16, 24]], "label": "knocked out head 2 of layer 1"}


def test_neuron_result(make_dialog, store):
    d = make_dialog(None)
    d.set_op("neuron")
    d.layer.setValue(0)
    d.neurons.setText(" 5, 7-9 ,40")
    name = next(n for n in store.names() if n.endswith("layers.0.mlp.down_proj.weight"))
    rows = store.as_2d(name).shape[0]
    assert apply(d) == {"op": "cells", "tensor": name, "mode": "set", "value": 0.0,
                        "ranges": [[0, rows, 5, 6], [0, rows, 7, 10], [0, rows, 40, 41]],
                        "label": "knocked out 5 neuron(s) in layer 0: 5, 7-9 ,40"}


def test_result_applies_to_store(make_dialog, store, names):
    d = make_dialog(names["mlp"])
    d.set_op("fill")
    d.value.setValue(0)
    store.push(apply(d))
    assert float(store.params[names["mlp"]].abs().sum()) == 0


# ----------------------------------------------------------------------------- preview
def test_preview_whole_model_excludes_norms(make_dialog, store):
    d = make_dialog(None)
    d.set_op("scale")
    expected = sum(store.params[n].numel() for n in non_norm(store))
    assert f"{expected:,} numbers in {len(non_norm(store))} tensors" in d.preview.text()
    d.norms.setChecked(True)
    assert f"{store.total_numbers():,} numbers in {len(store.names())} tensors" in d.preview.text()
    assert "100.0% of the model" in d.preview.text()


def test_preview_changed_count_for_random_ops(make_dialog, store):
    d = make_dialog(None)
    n = sum(store.params[x].numel() for x in non_norm(store))
    d.percent.setValue(10)
    assert f"about {round(n * 0.1):,} will become 0" in d.preview.text()
    d.set_op("scale")
    assert "will become 0" not in d.preview.text()


def test_preview_head_and_neuron(make_dialog, store):
    d = make_dialog(None)
    d.set_op("head")
    name = next(n for n in store.names() if n.endswith("layers.0.self_attn.o_proj.weight"))
    assert f"{store.as_2d(name).shape[0] * 8:,} numbers in 1 tensor " in d.preview.text()
    d.set_op("neuron")
    d.neurons.setText("1-3")
    assert f"{store.as_2d(name).shape[0] * 3:,} numbers" in d.preview.text()


def test_preview_updates_on_layer_scope(make_dialog, store):
    d = make_dialog(None)
    d.set_op("scale")
    d.set_scope("layer")
    d.layer.setValue(1)
    n = sum(store.params[x].numel() for x in layer_names(store, 1))
    assert f"{n:,} numbers" in d.preview.text()


# ----------------------------------------------------------------------------- validation
def test_empty_match_disables_apply(make_dialog):
    d = make_dialog(None)
    d.set_scope("match")
    assert not d.apply_button.isEnabled()
    assert d.problem.text() and not d.problem.isHidden()
    assert d.apply_button.toolTip() == d.problem.text()
    d.match.setText("zzz-nothing")
    assert not d.apply_button.isEnabled()
    d.match.setText("mlp")
    assert d.apply_button.isEnabled() and d.problem.isHidden() and d.apply_button.toolTip() == ""


@pytest.mark.parametrize("text, reason", [("5, 99999", "outside"), ("", "at least one"), ("abc", "numbers")])
def test_bad_neurons(make_dialog, text, reason):
    d = make_dialog(None)
    d.set_op("neuron")
    d.neurons.setText(text)
    assert not d.apply_button.isEnabled()
    assert reason in d.problem.text()
    d.apply_button.click()
    assert d.result_edit is None
    d.neurons.setText("5, 63")
    assert d.apply_button.isEnabled()


def test_selected_tensor_disabled_without_current(make_dialog, names):
    d = make_dialog(None)
    b = d.scope_buttons["tensor"]
    assert not b.isEnabled() and "Open a tensor first" in b.toolTip()
    assert d.scope_key == "all"
    d2 = make_dialog(names["mlp"])
    assert d2.scope_buttons["tensor"].isEnabled() and d2.scope_key == "tensor"


def test_head_neuron_disabled_without_o_proj(make_dialog, store, monkeypatch):
    monkeypatch.setattr(store, "names", lambda: [n for n in store.params if "o_proj" not in n and "down_proj" not in n])
    d = make_dialog(None, store)
    for op in ("head", "neuron"):
        assert not d.op_buttons[op].isEnabled()
        assert "Llama/Qwen2" in d.op_buttons[op].toolTip()
    assert d.op_buttons["scale"].isEnabled()


def test_head_neuron_enabled_for_qwen(make_dialog):
    d = make_dialog(None)
    assert d.op_buttons["head"].isEnabled() and d.op_buttons["neuron"].isEnabled()


# ----------------------------------------------------------------------------- controls
@pytest.mark.parametrize("attr, spin_value, slider_pos", [
    ("percent_ctl", 37.5, 375), ("strength_ctl", 1.25, 125), ("factor_ctl", -3.5, -350), ("value_ctl", 0.25, 250)])
def test_slider_spin_sync(make_dialog, attr, spin_value, slider_pos):
    d = make_dialog(None)
    ctl = getattr(d, attr)
    ctl.spin.setValue(spin_value)
    assert ctl.slider.value() == slider_pos
    ctl.slider.setValue(slider_pos // 5)
    assert ctl.spin.value() == pytest.approx(spin_value / 5)


def test_spin_beyond_slider_range(make_dialog):
    d = make_dialog(None)
    d.strength.setValue(50)
    assert d.strength.value() == 50 and d.strength_ctl.slider.value() == d.strength_ctl.slider.maximum()
    d.factor.setValue(500)
    assert d.factor.value() == 500
    d.set_op("scale")
    assert d.preview.text() and d._build_edit()[0]["factor"] == 500


def test_slider_updates_result(make_dialog):
    d = make_dialog(None)
    d.percent_ctl.slider.setValue(300)
    assert d._build_edit()[0]["fraction"] == pytest.approx(0.3)


def test_quick_chips(make_dialog):
    d = make_dialog(None)

    def click(box, text):
        next(b for b in box.findChildren(type(d.new_seed)) if b.text() == text).click()

    click(d._params["percent"], "30%")
    assert d.percent.value() == 30
    d.set_op("noise")
    click(d._params["strength"], "2")
    assert d.strength.value() == 2
    d.set_op("scale")
    click(d._params["factor"], "×−1")
    assert d.factor.value() == -1
    click(d._params["factor"], "×0.9")
    assert d.factor.value() == pytest.approx(0.9)
    d.set_op("fill")
    click(d._params["value"], "1")
    assert d.value.value() == 1


def test_new_seed_button(make_dialog):
    d = make_dialog(None)
    d.seed.setValue(123456)
    d.new_seed.click()
    assert d.seed.value() < 100000


def test_visibility_follows_op_and_scope(make_dialog, names):
    d = make_dialog(names["mlp"])
    shown = lambda w: not w.isHidden()
    assert not shown(d.layer_row) and not shown(d.match_row) and not shown(d.norms)
    d.set_scope("layer")
    assert shown(d.layer_row) and shown(d.norms) and not shown(d.match_row)
    d.set_scope("match")
    assert shown(d.match_row) and not shown(d.layer_row)
    d.set_op("head")
    assert not shown(d.scope_box) and shown(d.layer_row) and shown(d.head_row) and not shown(d.norms)
    assert not shown(d._params["percent"]) and shown(d.nothing_to_set)
    d.set_op("neuron")
    assert shown(d.neurons_row) and not shown(d.head_row)
    d.set_op("noise")
    assert shown(d._params["strength"]) and shown(d._params["seed"]) and not shown(d._params["percent"])


def test_enter_applies(make_dialog, qtbot):
    d = make_dialog(None)
    d.show()
    assert d.apply_button.isDefault()
    qtbot.keyClick(d.seed, __import__("PySide6.QtCore", fromlist=["Qt"]).Qt.Key_Return)
    assert d.result_edit and d.result_edit["op"] == "random_zero"


def test_minimum_width_and_theme_switch(qtbot, qapp, store, names):
    try:
        for choice in ("light", "dark"):
            theme.apply(qapp, choice)
            d = ToolsDialog(store, names["mlp"])
            qtbot.addWidget(d)
            d.show()
            assert d.minimumWidth() >= 520
            d.set_op("scale")
            assert apply(d)["op"] == "scale"
    finally:
        theme.apply(qapp, "dark")


# ----------------------------------------------------------------------------- models that lack things
@pytest.mark.parametrize("missing, op, other", [("head_info", "head", "neuron"), ("mlp_size", "neuron", "head")])
def test_unknown_sizes_disable_the_knockout(make_dialog, store, monkeypatch, missing, op, other):
    monkeypatch.setattr(store, missing, lambda: None)
    d = make_dialog(None)
    assert not d.op_buttons[op].isEnabled() and "doesn't say" in d.op_buttons[op].toolTip()
    assert d.op_buttons[other].isEnabled()
    d.set_op("scale")
    assert apply(d)["op"] == "scale"


# ----------------------------------------------------------------------------- memory
def test_preview_says_when_an_edit_needs_much_memory(make_dialog, store, monkeypatch):
    d = make_dialog(None)
    assert "memory" not in d.preview.text()  # nothing worth mentioning for a tiny model
    needed = store.estimate_edit_bytes(d._build_edit()[0])
    assert needed > 10_000
    monkeypatch.setattr(tools_panel, "BIG_EDIT", 10_000)
    d.percent.setValue(20)
    assert f"Needs about {tools_panel.size_text(needed)} of extra memory" in d.preview.text()
    d.set_scope("match")
    d.match.setText("layers.0.self_attn.o_proj")
    assert "memory" not in d.preview.text()  # follows the scope


def test_size_text():
    assert tools_panel.size_text(int(1.9 * 2**30)) == "1.9 GB"
    assert tools_panel.size_text(300 * 2**20) == "300 MB"


# ----------------------------------------------------------------------------- layout
def test_dialog_keeps_its_size_and_steps_stay_put(make_dialog, qtbot, names):
    d = make_dialog(names["mlp"])
    d.show()
    qtbot.waitExposed(d)
    size, tops = d.size(), [c.y() for c in d._cards]
    for op in d.op_buttons:
        d.set_op(op)
        if op not in ("head", "neuron"):
            for scope in d.scope_buttons:
                d.set_scope(scope)
                qtbot.wait(1)
                assert (d.size(), [c.y() for c in d._cards]) == (size, tops), (op, scope)
        qtbot.wait(1)
        assert (d.size(), [c.y() for c in d._cards]) == (size, tops), op


def cut_off(d):
    """Visible labels and buttons that are smaller than their text needs."""
    out = []
    for w in d.findChildren(QLabel) + d.findChildren(QPushButton):
        if not w.isVisible() or not w.text():
            continue
        need = w.heightForWidth(w.width()) if isinstance(w, QLabel) and w.wordWrap() else w.sizeHint().height()
        wide_enough = w.width() >= (0 if isinstance(w, QLabel) and w.wordWrap() else w.sizeHint().width())
        if w.height() < need or not wide_enough:
            out.append((w.text(), w.size(), w.sizeHint()))
    return out


@pytest.mark.parametrize("percent", [100, 125, 150])
def test_nothing_is_cut_off_at_larger_text(make_dialog, qapp, qtbot, names, percent):
    font, big = qapp.font(), qapp.font()
    big.setPointSizeF(font.pointSizeF() * percent / 100)
    try:
        qapp.setFont(big)
        theme.apply(qapp, "dark")
        d = make_dialog(names["mlp"])
        d.show()
        qtbot.waitExposed(d)
        for op in d.op_buttons:
            d.set_op(op)
            for scope in ([] if op in ("head", "neuron") else d.scope_buttons):
                d.set_scope(scope)
                qtbot.wait(1)
                assert not cut_off(d), (op, scope)
            qtbot.wait(1)
            assert not cut_off(d), op
    finally:
        qapp.setFont(font)
        theme.apply(qapp, "dark")


@pytest.mark.parametrize("which", ["dark", "light"])
def test_slider_has_no_band_behind_it(make_dialog, qapp, qtbot, which):
    try:
        theme.apply(qapp, which)
        d = make_dialog(None)
        d.show()
        qtbot.waitExposed(d)
        image = d.grab().toImage()
        corner = d.percent_ctl.slider.mapTo(d, QPoint(1, 1))
        ratio = image.devicePixelRatio()
        got = image.pixelColor(int(corner.x() * ratio), int(corner.y() * ratio))
        assert got.name() == theme.hex_("surface")
    finally:
        theme.apply(qapp, "dark")
