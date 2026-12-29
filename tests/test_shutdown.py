# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Closing while something is running: never frozen, never aborted, and a save always finishes."""
import threading
import time

import pytest

from weightpad import system
from weightpad.jobs import Job
from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait

pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def win(make_window, qtbot, tiny_model):
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    return w


@pytest.fixture
def gate(monkeypatch):
    """Holds a save or load back until the test opens it, so the window is certainly closed in the middle."""
    g = threading.Event()
    yield g
    g.set()


def close_at_once(w):
    t = time.monotonic()
    w.close()
    assert time.monotonic() - t < 1, "closing froze the window"


def assert_finishing(w):
    assert w.isVisible() and w.progress.isVisible()
    assert w.progress_label.text() == "Finishing… WeightPad will close by itself"
    assert not w.progress_cancel.isVisible()


def test_close_during_a_reply(win, qtbot):
    win.chat.max_tokens.setValue(400)
    win.chat.input.setText("hello")
    win.chat.send()
    qtbot.waitUntil(lambda: "AI: " in win.chat.panes["edited"].toPlainText() and win.chat.busy(), timeout=10000)
    close_at_once(win)
    assert_finishing(win)
    qtbot.waitUntil(lambda: not win.isVisible(), timeout=20000)
    assert not win.chat.busy() and win.store.busy_reason is None


def test_close_during_a_load(win, qtbot, gate, other_model, tiny_model, monkeypatch):
    from weightpad.model_store import ModelStore

    load = ModelStore.load

    def slow(self, model_id):
        gate.wait(20)
        load(self, model_id)

    monkeypatch.setattr(ModelStore, "load", slow)
    win.open_model(other_model)
    assert win.loader is not None
    close_at_once(win)
    assert_finishing(win)
    gate.set()
    qtbot.waitUntil(lambda: not win.isVisible(), timeout=20000)
    assert win.loader is None and not Job._running
    assert system.settings().value("last_model") == tiny_model


def slow_save(monkeypatch, gate, error=None):
    from weightpad import saving

    real = saving.save_folder

    def save(store, target, lease=None, **options):
        gate.wait(20)
        if error:
            raise error
        real(store, target, lease=lease, **options)

    monkeypatch.setattr(saving, "save_folder", save)


def test_closing_twice_never_kills_a_save(win, qtbot, gate, env, tmp_path, monkeypatch):
    slow_save(monkeypatch, gate)
    win.apply_edit(fill(mlp(win)))
    out = tmp_path / "out"
    win.save_model(str(out), "folder")
    for _ in range(3):
        close_at_once(win)
        assert_finishing(win)
    qtbot.wait(100)
    assert win.isVisible() and not out.exists()
    gate.set()
    qtbot.waitUntil(lambda: not win.isVisible(), timeout=20000)
    assert (out / "config.json").exists() and list(out.glob("*.safetensors"))
    assert env.errors == [] and not Job._running


def test_a_save_that_fails_while_closing_keeps_the_window_open(win, qtbot, gate, env, tmp_path, monkeypatch):
    slow_save(monkeypatch, gate, OSError(28, "No space left on device"))
    win.save_model(str(tmp_path / "out"), "folder")
    close_at_once(win)
    gate.set()
    qtbot.waitUntil(lambda: win.exporter is None, timeout=20000)
    qtbot.wait(100)
    assert win.isVisible() and not win.closing and not win.progress.isVisible()
    assert env.errors[0][0] == "Saving failed"
    win.close()
    assert not win.isVisible()


def test_save_errors_say_what_really_happened(win, qtbot, gate, env, tmp_path, monkeypatch):
    from weightpad import saving

    gate.set()
    out = tmp_path / "out"
    win.save_model(str(out), "folder")
    qtbot.waitUntil(lambda: win.exporter is None, timeout=20000)
    assert (out / "config.json").exists() and env.errors == []

    slow_save(monkeypatch, gate, OSError(13, "Permission denied"))
    win.save_model(str(out), "folder")
    qtbot.waitUntil(lambda: win.exporter is None, timeout=20000)
    assert "“out”, which was already there, hasn't been changed" in env.errors[-1][1]

    win.save_model(str(tmp_path / "new"), "folder")
    qtbot.waitUntil(lambda: win.exporter is None, timeout=20000)
    assert "“new” couldn't be saved" in env.errors[-1][1] and "already there" not in env.errors[-1][1]

    why = "“out” couldn't be replaced. The older model there is unchanged."
    slow_save(monkeypatch, gate, saving.SaveError(why))
    win.save_model(str(out), "folder")
    qtbot.waitUntil(lambda: win.exporter is None, timeout=20000)
    assert env.errors[-1][1].startswith(why)


def test_an_old_copy_that_could_not_be_deleted_is_mentioned(win, qtbot, env, tmp_path, monkeypatch):
    from weightpad import saving

    real = saving.save_folder
    monkeypatch.setattr(saving, "save_folder", lambda *a, **k: real(*a, **k) or tmp_path / ".out.old")
    win.save_model(str(tmp_path / "out"), "folder")
    win.close()
    qtbot.waitUntil(lambda: win.exporter is None, timeout=20000)
    qtbot.wait(50)
    assert win.isVisible() and str(tmp_path / ".out.old") in env.errors[0][1]


def test_saving_over_a_folder_with_other_files_is_refused(win, qtbot, env, tmp_path):
    out = tmp_path / "holiday"
    out.mkdir()
    (out / "photo.jpg").write_text("precious")
    win.save_model(str(out), "folder")
    assert win.exporter is None and env.errors[-1][0] == "Can't save there"
    assert (out / "photo.jpg").read_text() == "precious"


def test_cancelled_load_keeps_the_open_model(win, qtbot, gate, other_model, tiny_model, monkeypatch):
    from weightpad import models
    from weightpad.model_store import ModelStore

    monkeypatch.setattr(models, "meminfo", lambda: (10**12, 10**12))  # room for both, so the old one stays
    load = ModelStore.load
    monkeypatch.setattr(ModelStore, "load", lambda s, mid: (gate.wait(20), load(s, mid)))
    win.open_model(other_model)
    assert win.progress_cancel.isVisible()
    win.cancel_load()
    gate.set()
    qtbot.waitUntil(lambda: win.loader is None, timeout=20000)
    assert win.store.model_id == tiny_model and win.model_name.text() == "tiny-a"
    assert not win.progress.isVisible() and win.store.busy_reason is None


def test_closing_stops_a_measurement(win, qtbot):
    def work(job):
        while True:
            job.check()
            time.sleep(0.01)

    Job(win.store, "analysis", "Measuring", work).start_job()
    win.close()
    qtbot.waitUntil(lambda: not win.isVisible(), timeout=5000)


@pytest.mark.parametrize("key", ["health", "checks", "sweep", "layers", "lens", "influence", "received", "blind", "share"])
def test_closing_during_the_last_step_of_the_timing_starts_nothing(win, qtbot, gate, monkeypatch, key):
    win.apply_edit(fill(mlp(win)))
    win.open_experiment(key)
    page, ran = win.experiments.pages[key], []
    monkeypatch.setattr(page, "estimate", lambda *_a: gate.wait(20) and 1.0)
    monkeypatch.setattr(page, "run", lambda *_a: ran.append(1))
    page.start()
    close_at_once(win)
    gate.set()
    qtbot.waitUntil(lambda: not win.isVisible(), timeout=5000)
    assert not ran and win.store.busy_reason is None
