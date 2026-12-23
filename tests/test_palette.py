# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Ctrl+K finds every command, tensor, model and preset, says why something can't be used, and is quick."""
import time

import pytest
from PySide6.QtCore import Qt

from weightpad import system
from weightpad.palette import Entry, search, tensor_entries
from weightpad.preset_io import user_preset_dir
from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait, write_json

pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def win(make_window, qtbot, tiny_model):
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    w.activateWindow()
    return w


def ask(w, text):
    if w.palette_card.isHidden():
        w.open_palette()
    w.palette_card.input.setText(text)
    return w.palette_card.list.model().entries


def test_key_opens_and_closes_it_from_anywhere(win, qtbot):
    for there in (win.search, win.chat.input, win.tree):
        there.setFocus()
        qtbot.keyClick(there, Qt.Key_K, Qt.ControlModifier)
        assert win.palette_card.isVisible() and win.focusWidget() is win.palette_card.input
        qtbot.keyClick(win.focusWidget(), Qt.Key_K, Qt.ControlModifier)
        assert not win.palette_card.isVisible() and win.focusWidget() is there


def test_every_command_can_be_found_by_its_name(win):
    for c in win.commands:
        if c.id != "palette" and not c.id.startswith("theme_"):
            title = c.text.replace("&", "")
            assert title in [e.title for e in ask(win, title)], c.id


def test_commands_run_and_show_their_keys(win, qtbot):
    win.apply_edit(fill(mlp(win)))
    first = ask(win, "undo")[0]
    assert first.title == "Undo" and first.shortcut == system.keys("Ctrl+Z")
    qtbot.keyClick(win.palette_card.input, Qt.Key_Return)
    assert not win.palette_card.isVisible() and win.store.edits == []


def test_what_cannot_be_used_says_why_and_does_nothing(win, qtbot):
    assert ask(win, "undo")[0].reason == "Nothing to undo"
    qtbot.keyClick(win.palette_card.input, Qt.Key_Return)
    assert win.palette_card.isVisible() and "Nothing to undo" in win.toast.text()
    win.palette_card.close_overlay()
    with win.store.acquire("save", "The model is being saved"):
        assert ask(win, "bulk tools")[0].reason == "The model is being saved"


@pytest.mark.parametrize("text", ["layer 1 feed-forward input", "model.layers.1.mlp.up_proj.weight", "1 up_proj",
                                  "  LAYERS.1.MLP.UP  "])
def test_tensors_by_friendly_or_real_name(win, qtbot, text):
    win.center.setCurrentWidget(win.stats)
    assert ask(win, text)[0].detail == mlp(win, 1)
    qtbot.keyClick(win.palette_card.input, Qt.Key_Return)
    assert win.current_tensor == mlp(win, 1) and win.center.currentWidget() is win.numbers


def test_presets_and_recent_models(win, qtbot, tmp_path, other_model, tiny_model):
    write_json(user_preset_dir() / "sleepy model.json", tiny_model, [fill(mlp(win), 0.1)])
    recent = write_json(tmp_path / "elsewhere.json", tiny_model, [fill(mlp(win), 0.2)])
    win.load_preset_file(recent)
    assert [e.title for e in ask(win, "your preset") if e.detail == "Your preset"] == []  # details aren't searched
    assert [e.detail for e in ask(win, "elsewhere")] == ["Your preset"]
    assert "Example preset" in [e.detail for e in ask(win, "preset")]
    assert ask(win, "sleepy")[0].title == "sleepy model"
    qtbot.keyClick(win.palette_card.input, Qt.Key_Return)
    assert win.store.edits == [fill(mlp(win), 0.1)]
    open_and_wait(win, qtbot, other_model)
    assert [e.title for e in ask(win, "tiny-a") if e.detail == "Recent model"] == ["tiny-a"]
    assert not [e for e in ask(win, "tiny-b") if e.detail == "Recent model"]  # it is open already


def test_moving_through_the_list(win, qtbot):
    n = len(ask(win, ""))
    line, view = win.palette_card.input, win.palette_card.list
    qtbot.keyClick(line, Qt.Key_Up)
    assert view.currentIndex().row() == n - 1
    qtbot.keyClick(line, Qt.Key_Down)
    qtbot.keyClick(line, Qt.Key_PageDown)
    assert view.currentIndex().row() == 8


def test_nothing_found(win, qtbot):
    assert ask(win, "zzzz") == [] and "zzzz" in win.palette_card.nothing.text()
    qtbot.keyClick(win.palette_card.input, Qt.Key_Return)
    assert win.palette_card.isVisible()


def test_best_match_comes_first():
    def e(title, keys=""):
        return Entry(title, "", "play", print, keys)

    entries = [e("Reload"), e("Save", "load"), e("Load preset…")]
    assert [x.title for x in search(entries, "load")] == ["Load preset…", "Save", "Reload"]


def test_quick_with_a_thousand_tensors(win):
    from types import SimpleNamespace

    parts = ("self_attn.q_proj", "self_attn.o_proj", "mlp.up_proj", "mlp.down_proj", "input_layernorm")
    names = [f"model.layers.{i}.{p}.weight" for i in range(200) for p in parts]
    t = time.perf_counter()
    entries = tensor_entries(SimpleNamespace(store=SimpleNamespace(params=dict.fromkeys(names))))
    assert len(entries) == 1000 and time.perf_counter() - t < 0.5
    t = time.perf_counter()
    for text in ("l", "la", "layer", "layer 1", "layer 199 out"):
        found = search(entries, text)
    assert time.perf_counter() - t < 0.25 and found[0].detail == "model.layers.199.self_attn.o_proj.weight"
