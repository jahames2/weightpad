# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""An edit that ran out of memory can leave wrong numbers behind: the user is told, and gets a button to fix them."""
import pytest

from weightpad import main
from weightpad.edits import EditError
from weightpad.help_dialogs import ProblemDialog
from weightpad.model_store import ModelStore
from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait

pytestmark = pytest.mark.qt_smoke

WHY = "There wasn't enough free memory to finish this, and some numbers are wrong now."


@pytest.fixture
def win(make_window, qtbot, tiny_model, monkeypatch):
    """A store whose edits can fail halfway. `shown` has every problem, `press` says whether its button is pressed."""
    monkeypatch.setattr(ModelStore, "damaged", (), raising=False)
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    w.store.damaged, w.rebuilt, w.shown, w.press = (), [], [], False

    def rebuild(lease=None):
        w.store.check_lease(lease)
        w.rebuilt.append(lease)
        w.store.damaged = ()

    def problem(_parent, title, text, details="", action=""):
        w.shown.append((title, text, action))
        return bool(action) and w.press

    w.store.rebuild = rebuild
    monkeypatch.setattr(main, "show_error", problem)
    return w


def break_it(w, monkeypatch):
    def push(store, *_a, **_k):
        store.damaged = (mlp(w),)
        raise EditError(WHY)

    monkeypatch.setattr(ModelStore, "push", push)
    w.apply_edit(fill(mlp(w)))


def test_the_button_restores_the_numbers(win, qtbot, monkeypatch):
    win.press = True
    break_it(win, monkeypatch)
    assert win.shown == [("Some numbers are wrong", WHY, "Restore the numbers")]
    assert win.store.busy_reason and win.progress.isVisible()
    qtbot.waitUntil(lambda: not win.store.busy_reason, timeout=5000)
    qtbot.wait(20)
    assert len(win.rebuilt) == 1 and len(win.shown) == 1 and win.progress.isHidden()
    assert "match your edits again" in win.statusBar().currentMessage()


def test_a_model_with_wrong_numbers_is_not_saved(win, qtbot, tmp_path, monkeypatch):
    break_it(win, monkeypatch)
    assert not win.rebuilt
    for save in (lambda: win.save_model(str(tmp_path / "out"), "folder"), win.export_model):
        win.shown.clear()
        save()
        assert "Restore the numbers first" in win.shown[0][1] and win.exporter is None
    win.press = True
    win.export_model()
    qtbot.waitUntil(lambda: not win.store.busy_reason, timeout=5000)
    win.save_model(str(tmp_path / "out"), "folder")
    qtbot.waitUntil(lambda: win.exporter is None, timeout=20000)
    assert (tmp_path / "out" / "config.json").exists()


def test_a_restore_that_fails_can_be_tried_again(win, qtbot, monkeypatch):
    real, tries = win.store.rebuild, []

    def rebuild(lease=None):
        tries.append(1)
        if len(tries) == 1:
            raise EditError("Still not enough memory.")
        real(lease)

    win.store.rebuild, win.press = rebuild, True
    break_it(win, monkeypatch)
    qtbot.waitUntil(lambda: len(tries) == 2 and not win.store.busy_reason, timeout=5000)
    assert [text for _title, text, _action in win.shown] == [WHY, "Still not enough memory."]


def test_wrong_numbers_left_by_something_else_are_mentioned_once(win, qtbot):
    lease = win.store.acquire("agent", "An agent is changing numbers")
    win.store.damaged = (mlp(win),)
    lease.release()
    qtbot.waitUntil(lambda: len(win.shown) == 1, timeout=2000)
    win.store.acquire("chat", "A reply is being written").release()
    qtbot.wait(30)
    assert len(win.shown) == 1


def test_the_problem_window(qtbot, qapp):
    d = ProblemDialog(None, "Couldn't open", "It is damaged. <b>", "line 1\nline 2", "Fix it")
    qtbot.addWidget(d)
    d.show()
    small = d.height()
    assert d.details.isHidden() and d.action.isDefault()
    d.more.click()
    qapp.processEvents()
    assert d.details.isVisible() and d.height() > small and d.more.text() == "Hide details"
    d.copy.click()
    assert qapp.clipboard().text() == "Couldn't open\nIt is damaged. <b>\n\nline 1\nline 2"
    d.action.click()
    assert d.result() == ProblemDialog.Accepted


@pytest.mark.parametrize("action", ["", "Fix it"])
def test_enter_does_the_main_thing_in_the_problem_window(qtbot, action):
    d = ProblemDialog(None, "Couldn't open", "It is damaged.", "line 1", action)
    qtbot.addWidget(d)
    d.show()
    assert d.focusWidget().text() == (action or "OK") and d.focusWidget().isDefault()
