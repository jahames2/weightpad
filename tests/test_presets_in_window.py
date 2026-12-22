# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The preset browser, opened from the main window."""
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QMessageBox

from weightpad.preset_browser import PresetBrowser
from window_helpers import env, fill, make_window, mlp, open_and_wait, other_model, tiny_model, write_json  # noqa: F401


def choose(window, *chosen):
    """Open the browser and pick a preset file in it."""
    def pick():
        dlg = QApplication.activeModalWidget()
        assert isinstance(dlg, PresetBrowser)
        dlg.accept()
        dlg.preset_chosen.emit(*chosen)
    QTimer.singleShot(0, pick)
    window.a_presets.trigger()


@pytest.mark.parametrize("sure", [False, True])
def test_a_chosen_preset_is_applied(make_window, tiny_model, other_model, qtbot, tmp_path, monkeypatch, sure):
    """For another model it is asked once at most: here, or by the button in the browser."""
    w = make_window()
    open_and_wait(w, qtbot, str(tiny_model))
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a) or QMessageBox.Yes)
    path = write_json(tmp_path / "x.json", str(other_model), [fill(mlp(w))])
    choose(w, str(path), sure)
    qtbot.waitUntil(lambda: w.store.model_id == str(other_model) and not w.store.busy_reason, timeout=15000)
    qtbot.waitUntil(lambda: len(w.store.edits) == 1)
    assert len(asked) == (not sure)


def test_the_browser_leads_the_examples_menu(make_window):
    w = make_window()
    w._fill_examples_menu()
    assert w.examples_menu.actions()[0] is w.a_presets
