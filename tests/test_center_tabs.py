# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Only the view in front works, and nothing that was measured for other numbers is ever called current."""
import pytest

pytest.importorskip("pytestqt")
from PySide6.QtWidgets import QWidget

from weightpad import diff
from weightpad.center_tabs import CenterTabs, Measurement, NumbersView
from weightpad.diff import diff_all_steps
from weightpad.diff_view import DiffView
from weightpad.stats_view import StatsView

pytestmark = pytest.mark.qt_smoke


class Spy(QWidget):
    def __init__(self):
        super().__init__()
        self.calls = []

    def set_tensor(self, name):
        self.calls.append(("tensor", name))

    def refresh(self):
        self.calls.append("refresh")

    def set_locked(self, reason):
        self.calls.append(("locked", reason))


@pytest.fixture
def tabs(qtbot):
    t = CenterTabs()
    qtbot.addWidget(t)
    t.a, t.b = Spy(), Spy()
    t.add_view(t.a, "First", "tensor")
    t.add_view(t.b, "Second", "diff", "What it is for")
    t.resize(600, 400)
    t.show()
    return t


def test_only_the_view_in_front_refreshes_and_the_other_catches_up_once(tabs):
    tabs.refresh()
    tabs.refresh()
    assert tabs.a.calls == ["refresh", "refresh"] and tabs.b.calls == []
    tabs.show_view(tabs.b)
    assert tabs.b.calls == ["refresh"]
    tabs.show_view(tabs.a)
    tabs.show_view(tabs.b)
    assert tabs.a.calls == ["refresh", "refresh"] and tabs.b.calls == ["refresh"]  # nothing new to show


def test_every_view_hears_about_tensors_and_locks(tabs):
    tabs.set_tensor("x")
    tabs.set_locked("busy")
    assert tabs.a.calls == tabs.b.calls == [("tensor", "x"), ("locked", "busy")]


def test_tabs_have_icons_until_there_is_no_room(tabs, qtbot):
    assert all(not tabs.tabIcon(i).isNull() for i in range(2)) and tabs.tabToolTip(1) == "What it is for"
    tabs.resize(tabs.tabBar().sizeHint().width() - 10, 400)
    assert all(tabs.tabIcon(i).isNull() for i in range(2))
    tabs.resize(600, 400)
    assert all(not tabs.tabIcon(i).isNull() for i in range(2))


def test_tabs_get_their_room_back_when_the_window_grows_at_once(tabs, qtbot):
    bar = tabs.tabBar()
    for width, mode in ((bar.needed(bar.WORDS) - 10, bar.ICONS), (600, bar.FULL)):
        tabs.resize(width, 400)
        assert bar.mode == mode
        assert [bar.tabRect(i).width() for i in range(2)] == [bar.tabSizeHint(i).width() for i in range(2)]


def test_the_numbers_tab_does_no_extra_work(store, names, qtbot, monkeypatch):
    """With the other tabs hidden, an edit must not measure anything."""
    t = CenterTabs()
    qtbot.addWidget(t)
    numbers = NumbersView(store)
    changes, stats = DiffView(store), StatsView(store)
    for v in (numbers, changes, stats):
        t.add_view(v, "x")
    t.show()
    monkeypatch.setattr(Measurement, "want", lambda *_a: pytest.fail("a hidden tab measured something"))
    t.set_tensor(names["mlp"])
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 0.0})
    t.refresh()
    assert numbers.panel.grid.tmodel.scale == 0.0


def test_show_view_moves_the_keyboard_to_it(store, names, qtbot):
    t = CenterTabs()
    qtbot.addWidget(t)
    numbers, changes = NumbersView(store), DiffView(store)
    t.add_view(numbers, "Numbers")
    t.add_view(changes, "What changed")
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 0.0})
    t.set_tensor(names["mlp"])
    t.show()
    t.activateWindow()
    t.show_view(changes)
    qtbot.waitUntil(changes.table.hasFocus)
    t.show_view(numbers)
    qtbot.waitUntil(numbers.panel.grid.hasFocus)


# ------------------------------------------------------------------- Measurement
@pytest.fixture
def slow(monkeypatch):
    """One tiny piece per turn of the event loop."""
    monkeypatch.setattr(diff, "PIECE", 16)
    monkeypatch.setattr(Measurement, "SLICE", 0.0)


def edited(store, names, value=0.5):
    store.push({"op": "fill", "targets": [names["mlp"]], "value": value})


def want(m):
    m.want("changes", lambda: diff_all_steps(m.store))


def changed(m):
    return [d.name for d in m.result if d.changed]


def test_small_work_is_ready_at_once_and_never_done_twice(store, names, qtbot):
    edited(store, names)
    m = Measurement(store)
    m.SLICE = 10
    want(m)
    first = m.result
    assert m.ready and changed(m) == [names["mlp"]]
    want(m)
    assert m.result is first


def test_long_work_goes_on_between_events_without_the_lease(store, names, qtbot, slow):
    edited(store, names)
    m = Measurement(store)
    want(m)
    assert not m.ready and m.result is None and store.busy_kind is None
    store.push({"op": "scale", "targets": [names["norm"]], "factor": 2.0})  # editing is not locked
    assert not m.ready
    with qtbot.waitSignal(m.changed):
        pass
    assert not m.ready  # what it had was about older numbers
    want(m)
    qtbot.waitUntil(lambda: m.ready)
    assert set(changed(m)) == {names["mlp"], names["norm"]}


def test_a_result_is_no_longer_ready_after_an_edit(store, names, qtbot):
    m = Measurement(store)
    want(m)
    qtbot.waitUntil(lambda: m.ready)
    edited(store, names)
    assert not m.ready


def test_waits_for_a_job_and_continues_by_itself(store, names, qtbot, slow):
    edited(store, names)
    m = Measurement(store)
    want(m)
    lease = store.acquire("chat", "A reply is being written")
    with qtbot.waitSignal(m.changed):
        pass
    assert not m.ready and m._steps is None  # it holds on to no tensors meanwhile
    assert m.status("Measuring") == "A reply is being written. Measuring starts when that has finished."
    lease.release()
    qtbot.waitUntil(lambda: m.ready)
    assert changed(m) == [names["mlp"]]


def test_asked_during_a_job_it_starts_afterwards(store, names, qtbot):
    m = Measurement(store)
    with store.acquire("save", "The model is being saved"):
        want(m)
        assert not m.ready
    qtbot.waitUntil(lambda: m.ready)


def test_a_model_closed_while_waiting(store, names, qtbot):
    m = Measurement(store)
    lease = store.acquire("load", "A model is being opened")
    want(m)
    store.unload(lease)
    with qtbot.waitSignal(m.changed):
        lease.release()
    assert not m.ready and not m.error


def test_a_failure_is_reported_once(store, qtbot):
    def broken():
        yield
        raise MemoryError("no room")

    m = Measurement(store)
    m.SLICE = 10
    m.want("x", broken)
    assert "no room" in m.error and not m.ready and not m._timer.isActive()
