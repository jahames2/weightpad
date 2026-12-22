# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Fixtures for tests that drive the whole window with tiny models that really load, chat and save.

Use with `from window_helpers import *`. Dialogs are answered and recorded, never shown.
"""
import gc
import json
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QMessageBox

from conftest import build_chat_model, build_tokenizer
from weightpad import icons, models, theme
from weightpad.models_dialog import ModelsDialog

__all__ = ["env", "make_window", "tiny_model", "other_model", "open_and_wait", "mlp", "fill", "write_json",
           "session_file"]


def fresh_theme_bus(monkeypatch):
    """Each test's windows hear only their own theme changes, whatever earlier tests left behind."""
    bus = theme._Bus()
    bus.changed.connect(icons.clear_cache)
    monkeypatch.setattr(theme, "bus", bus)


@pytest.fixture(autouse=True)
def env(tmp_path, monkeypatch, qapp):
    """Private settings and data folders. `press` is the button to press, `errors` and `asked` what was shown."""
    from weightpad import main

    gc.collect()  # windows of earlier tests must go on this thread, not on a worker that collects next
    e = SimpleNamespace(errors=[], asked=[], models_shown=[], press="Discard edits", answer=QMessageBox.Yes,
                        data=tmp_path / "data")
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(e.data))
    QSettings("weightpad", "weightpad").clear()
    QSettings("weightpad", "weightpad").setValue("ui/welcome_done", True)
    fresh_theme_bus(monkeypatch)
    monkeypatch.setattr(main, "show_error", lambda _p, title, text, details="": e.errors.append((title, text)))

    def static(*a, **_k):
        e.asked.append(a[2])
        return e.answer

    def run_box(box):
        e.asked.append(box.text())
        next(b for b in box.buttons() if b.text() == e.press).click()
        return 0

    for name in ("question", "warning"):
        monkeypatch.setattr(QMessageBox, name, staticmethod(static))
    monkeypatch.setattr(QMessageBox, "exec", run_box)
    monkeypatch.setattr(models, "meminfo", lambda: (16 << 30, 8 << 30))  # not whatever this computer has free now
    monkeypatch.setattr(ModelsDialog, "exec", lambda dlg: e.models_shown.append(dlg.current))
    return e


@pytest.fixture
def make_window(qtbot, env):
    from weightpad.main import MainWindow

    def make(autoload=False):
        w = MainWindow(autoload=autoload)
        w.quiet_save = True
        qtbot.addWidget(w)
        w.show()
        return w

    return make


def _save(folder, seed):
    build_chat_model(seed).save_pretrained(folder)
    build_tokenizer().save_pretrained(folder)
    return str(folder.resolve())


@pytest.fixture
def tiny_model(tmp_path):
    return _save(tmp_path / "tiny-a", 0)


@pytest.fixture
def other_model(tmp_path):
    return _save(tmp_path / "tiny-b", 1)


def open_and_wait(w, qtbot, model_id, **kw):
    w.open_model(model_id, **kw)
    qtbot.waitUntil(lambda: w.loader is None, timeout=30000)
    assert w.store.model_id == model_id


def mlp(w, layer=0):
    return next(n for n in w.store.names() if f"layers.{layer}.mlp.up_proj.weight" in n)


def fill(name, value=0.5):
    return {"op": "fill", "targets": [name], "value": value}


def write_json(path, model, edits, **more):
    path.write_text(json.dumps({"weightpad_preset": 1, "model": model, "chat": {}, "edits": edits, **more}))
    return str(path)


def session_file(env):
    return env.data / "weightpad" / "session.json"
