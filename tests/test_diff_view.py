# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import pytest

pytest.importorskip("pytestqt")
import torch
from PySide6.QtCore import QPoint, Qt
from test_diff import INF, NAN, plain_store, put, raw

from weightpad import diff
from weightpad.center_tabs import Measurement
from weightpad.diff import difference_blocks, most_changed_cell
from weightpad.diff_view import COUNT, LARGEST, NAME, SHARE, SIZE, DiffView, percent_text
from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait

pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def show(qtbot):
    def make(store, w=760, h=640):
        v = DiffView(store)
        qtbot.addWidget(v)
        v.resize(w, h)
        v.show()
        qtbot.waitUntil(lambda: v.changes.ready or not store.loaded)
        return v
    return make


def listed(v):
    return [d.name for d in v.table.changes.rows]


def cells(v, row):
    m = v.table.changes
    return [m.index(row, c).data() for c in range(m.columnCount())]


def drawn(v, qtbot):
    qtbot.waitUntil(lambda: v.places.ready and v.picture.count() > 0)


def test_what_the_table_says(show):
    s = plain_store(a=[[3.0, 0.0], [0.0, 4.0]], b=torch.ones(1000), c=[1.0, 2.0])
    put(s, "a", (0, 0, 6.0), (0, 1, -4.0))
    put(s, "b", (0, 7, 1.5))
    v = show(s)
    assert v.sentence.text() == "You changed 2 of 3 tensors, 0.3% of all numbers."
    assert listed(v) == ["a", "b"]  # the biggest change first
    assert cells(v, 0) == ["a", "2", "50.0%", "4", "100%"]
    assert cells(v, 1) == ["b", "1", "0.1%", "0.5", "1.58%"]


def test_percentages_never_hide_a_change():
    assert [percent_text(x) for x in (0, 1e-7, 0.004, 0.5, 0.9999, 1, 12.3)] == [
        "0%", "< 0.01%", "0.4%", "50.0%", "> 99.9%", "100%", "1,230%"]


@pytest.mark.parametrize("column,down", [(NAME, ["t3", "t2", "t1"]), (COUNT, ["t1", "t2", "t3"]),
                                         (SHARE, ["t2", "t1", "t3"]), (LARGEST, ["t3", "t2", "t1"]),
                                         (SIZE, ["t3", "t2", "t1"])])
def test_sorting(show, column, down):
    s = plain_store(t1=torch.ones(100), t2=torch.ones(8), t3=torch.ones(100))
    for name, count, by in (("t1", 10, 0.1), ("t2", 4, 0.5), ("t3", 1, 9.0)):
        s.push({"op": "cells", "tensor": name, "mode": "set", "value": 1 + by, "ranges": [[0, 1, 0, count]]})
    v = show(s)
    v.table.sortByColumn(column, Qt.DescendingOrder)
    assert listed(v) == down
    v.table.sortByColumn(column, Qt.AscendingOrder)
    assert listed(v) == down[::-1]


def test_layers_sort_as_numbers():
    from weightpad.diff_view import _natural

    names = ["model.layers.10.a", "model.layers.2.a", "model.embed.weight"]
    assert sorted(names, key=_natural) == ["model.embed.weight", "model.layers.2.a", "model.layers.10.a"]


def test_the_selection_follows_its_tensor(show, store, names):
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 0.0})
    store.push({"op": "scale", "targets": [names["norm"]], "factor": 1.1})
    v = show(store)
    v.table.selectRow(listed(v).index(names["norm"]))
    v.table.sortByColumn(NAME, Qt.AscendingOrder)
    assert listed(v)[v.table.currentIndex().row()] == names["norm"]
    store.push({"op": "fill", "targets": [names["mlp1"]], "value": 0.0})
    v.refresh()
    assert listed(v)[v.table.currentIndex().row()] == names["norm"] and len(listed(v)) == 3
    v.set_tensor(names["mlp1"])  # opened somewhere else
    assert listed(v)[v.table.currentIndex().row()] == names["mlp1"]


def test_empty_states(show, store, names, qtbot):
    v = show(store)
    assert v.currentWidget() is v.empty and v.empty.heading.text() == "Nothing has changed"
    store.push({"op": "scale", "targets": [names["mlp"]], "factor": 1.0})
    v.refresh()
    assert "Your 1 edit left every number as it was" in v.empty.text.text()
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 0.0})
    v.refresh()
    assert v.currentWidget() is v.content and not v.empty.isVisible()
    store.unload()
    v.set_tensor(None)
    assert v.empty.heading.text() == "No model open" and listed(v) == []


def test_old_rows_are_never_passed_off_as_current(show, store, names, qtbot, monkeypatch):
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 0.0})
    v = show(store)
    drawn(v, qtbot)
    monkeypatch.setattr(diff, "PIECE", 16)
    monkeypatch.setattr(Measurement, "SLICE", 0.0)
    store.push({"op": "fill", "targets": [names["mlp1"]], "value": 0.0})
    v.refresh()
    assert v.table.changes.outdated and v.sentence.text() == "Measuring what changed…"
    assert "before your latest edit" in v.hint.text() and v.picture.count() == 0
    qtbot.waitUntil(lambda: v.changes.ready)
    assert not v.table.changes.outdated and len(listed(v)) == 2 and "2 of" in v.sentence.text()


def test_broken_numbers_are_pointed_out(show):
    s = plain_store(w=[1.0, 2.0, 3.0], z=[0.0, 0.0])
    put(s, "w", (0, 0, 9.0))
    put(s, "z", (0, 0, 1.0))
    raw(s, "w", [NAN, INF, 3.0])
    v = show(s)
    assert "2 numbers are now broken" in v.hint.text() and v.hint.property("role") == "danger"
    row = listed(v).index("w")
    assert cells(v, row)[LARGEST:] == ["broken", "broken"]
    assert cells(v, listed(v).index("z"))[SIZE] == "was all 0"
    v.grab()


def test_a_click_in_the_picture_goes_to_the_change(show, qtbot):
    s = plain_store(w=torch.zeros(200, 300))
    put(s, "w", (150, 201, 0.5), (151, 203, -2.0))
    v = show(s)
    drawn(v, qtbot)
    grid = v.places.result
    i = max(range(v.picture.count()), key=lambda i: abs(v.picture._value(i) or 0))
    r0, r1, c0, c1 = grid.cell_range(*divmod(i, grid.cols))
    assert f"Rows {r0} to {r1 - 1}, columns {c0} to {c1 - 1}" == v.picture.details(i)[0]
    spot = v.picture._block(v.picture._geometry(), i).center().toPoint()
    with qtbot.waitSignal(v.go_to_cell) as got:
        qtbot.mouseClick(v.picture, Qt.LeftButton, pos=QPoint(spot))
    assert got.args == ["w", 151, 203]


def test_most_changed_cell(monkeypatch):
    torch.manual_seed(1)
    s = plain_store(w=torch.randn(40, 30))
    s.push({"op": "noise", "targets": ["w"], "strength": 0.3, "seed": 5})
    now, then = s.as_2d("w").double(), s.original_2d("w").double()
    for piece in (7, 1 << 20):
        monkeypatch.setattr(diff, "PIECE", piece)
        d = (now - then).abs()[5:33, 4:21]
        i = int(d.argmax())
        assert most_changed_cell(s, "w", (5, 33, 4, 21)) == (5 + i // 17, 4 + i % 17)
    now_nan = s.as_2d("w").clone()
    now_nan[20, 10] = NAN
    raw(s, "w", now_nan)
    assert most_changed_cell(s, "w", (5, 33, 4, 21)) == (20, 10)


def test_lists_and_very_wide_tables_have_a_picture(show, qtbot):
    s = plain_store(norm=torch.ones(500), big=torch.zeros(3, 4))
    put(s, "norm", (0, 77, 3.0))
    v = show(s)
    drawn(v, qtbot)
    assert v.picture.details(9)[0].startswith("Positions ") and v.picture.y_label == ""
    assert v.places.result == difference_blocks(s, "norm", 24, 64)


@pytest.mark.parametrize("points", [10, 15])
def test_figures_are_never_cut_off(show, store, names, qapp, qtbot, points):
    font = qapp.font()
    big = qapp.font()
    big.setPointSizeF(points)
    try:
        qapp.setFont(big)
        store.push({"op": "fill", "targets": [names["mlp"]], "value": 0.123456})
        for width in (360, 620, 1400):
            v = show(store, width)
            qtbot.wait(20)
            t = v.table
            for c in range(COUNT, SIZE + 1):
                if not t.isColumnHidden(c):
                    assert t.columnWidth(c) >= max(t.sizeHintForColumn(c), t.horizontalHeader().sectionSizeHint(c))
            assert not t.isColumnHidden(SIZE) and t.columnWidth(NAME) > 60
        qtbot.waitUntil(lambda: not any(t.isColumnHidden(c) for c in range(5)))
    finally:
        qapp.setFont(font)


# ---------------------------------------------------------------------- in the window
def wire(win):
    """What main.py has to do with the view."""
    v = DiffView(win.store)
    win.center.add_view(v, "What changed", "diff")
    return v


@pytest.mark.parametrize("size", [(549, 640), (306, 640), (330, 480)])
def test_the_picture_is_never_flat(show, qapp, size):
    """At 150% text in a window of 1280 px, it was a strip of 25 px."""
    before, large = qapp.font(), qapp.font()
    large.setPointSizeF(before.pointSizeF() * 1.5)
    qapp.setFont(large)
    try:
        s = plain_store(a=torch.ones(96, 96))
        put(s, "a", (3, 7, 1.5))
        v = show(s, *size)
        qapp.processEvents()
        line = v.fontMetrics().height()
        assert v.picture.height() >= 6 * line and v.table.height() >= v.table.minimumHeight()
        shown = v.legend.isVisible()
        assert ("Orange" in v.picture.click_hint) != shown
        assert not shown or v.legend.height() >= v.legend.heightForWidth(v.legend.width())
    finally:
        qapp.setFont(before)


def test_in_the_window(make_window, qtbot, tiny_model, other_model):
    win = make_window()
    v = wire(win)
    open_and_wait(win, qtbot, tiny_model)
    win.apply_edit(fill(mlp(win)))
    win.center.show_view(v)
    qtbot.waitUntil(lambda: v.changes.ready)
    assert listed(v) == [mlp(win)]
    v.table.setFocus()
    with qtbot.waitSignal(v.open_tensor) as got:
        qtbot.keyClick(v.table, Qt.Key_Return)
    assert got.args == [mlp(win)]
    with qtbot.waitSignal(v.open_tensor):
        v.open_btn.click()
    win.undo()
    qtbot.waitUntil(lambda: v.changes.ready)
    assert v.empty.isVisible()
    win.redo()
    qtbot.waitUntil(lambda: v.changes.ready)
    assert listed(v) == [mlp(win)]
    win.apply_edit(fill(mlp(win, 1)))
    open_and_wait(win, qtbot, other_model)
    qtbot.waitUntil(lambda: v.changes.ready)
    assert v.empty.heading.text() == "Nothing has changed" and win.store.busy_kind is None
