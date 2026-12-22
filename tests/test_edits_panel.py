# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The Edits list: every change is one undoable step, and the user's place in the list is kept."""
import json
import time

import pytest
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import QDropEvent
from PySide6.QtWidgets import QFileDialog

from conftest import assert_params_equal, snapshot
from weightpad.edits_panel import EDITS_MIME, edit_words, moved
from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait

pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def win(make_window, qtbot, tiny_model):
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    w.resize(1280, 900)
    return w


@pytest.fixture
def three(win):
    """Edits whose order matters: set, multiply, set cells."""
    n = mlp(win)
    for e in (fill(n, 0.5), {"op": "scale", "targets": [n], "factor": 2.0},
              {"op": "cells", "tensor": n, "mode": "set", "value": 9.0, "ranges": [[1, 3, 2, 5]]}):
        assert win.apply_edit(e)
    return win


def values(w):
    return [e.get("value", e.get("factor")) for e in w.store.edits]


def point(w, row, part):
    view = w.edit_list
    rect, d = view.visualRect(view.model().index(row)), view.itemDelegate()
    return {"switch": d.switch_rect(rect, view.font()), "bin": d.bin_rect(rect, view.font()),
            "row": rect}[part].center()


def click(qtbot, w, row, part="row", mod=Qt.NoModifier):
    qtbot.mouseClick(w.edit_list.viewport(), Qt.LeftButton, mod, point(w, row, part))


@pytest.mark.parametrize("edit, words", [
    ({"op": "fill", "targets": ["model.layers.3.mlp.up_proj.weight"], "value": 0.0},
     ("Set every number to 0", "Layer 3 · Feed-forward input")),
    ({"op": "cells", "tensor": "model.layers.0.self_attn.o_proj.weight", "mode": "scale", "value": 1.5,
      "ranges": [[0, 1, 0, 1]]}, ("Multiplied 1 number by 1.5", "Layer 0 · Attention output")),
    ({"op": "prune", "targets": [f"model.layers.{i}.mlp.up_proj.weight" for i in range(3)], "fraction": 0.2},
     ("Set the smallest 20% to 0", "3 tensors in 3 layers")),
    ({"op": "scale", "targets": ["model.layers.12.mlp.down_proj.weight"], "factor": 2,
      "label": "multiplied by 2 — layer 12"}, ("Multiplied by 2", "Layer 12 · Feed-forward output")),
    ({"op": "noise", "targets": [], "strength": 1}, ("Added noise of strength 1", "No tensors")),
    ({"op": "??"}, ("Unknown edit", ""))])
def test_edits_in_plain_words(edit, words):
    assert edit_words(edit) == words


def test_moved():
    assert moved(list("abcde"), [1, 3], 5) == (list("acebd"), 3)
    assert moved(list("abcde"), [4], 0) == (list("eabcd"), 0)
    assert moved(list("abcde"), [1, 2], 2) == (list("abcde"), 1)


def test_switch_turns_an_edit_off_and_on_as_one_step(three, qtbot):
    before = snapshot(three.store)
    click(qtbot, three, 1, "switch")
    assert three.store.edits[1]["off"] is True
    assert "Switched off “Multiplied by 2”" in three.statusBar().currentMessage()
    assert float(three.store.as_2d(mlp(three))[0, 0]) == 0.5
    three.undo()
    assert "off" not in three.store.edits[1]
    assert_params_equal(three.store, before)
    click(qtbot, three, 1, "switch")
    click(qtbot, three, 1, "switch")
    assert_params_equal(three.store, before)
    assert three.store.edits[1] == {"op": "scale", "targets": [mlp(three)], "factor": 2.0}


def test_bin_deletes_that_edit_and_offers_undo(three, qtbot):
    click(qtbot, three, 0, "bin")
    assert values(three) == [2.0, 9.0]
    three.toast.button.click()
    assert values(three) == [0.5, 2.0, 9.0]


def test_letting_go_somewhere_else_does_nothing(three, qtbot):
    port = three.edit_list.viewport()
    qtbot.mousePress(port, Qt.LeftButton, pos=point(three, 0, "bin"))
    qtbot.mouseRelease(port, Qt.LeftButton, pos=point(three, 1, "row"))
    assert values(three) == [0.5, 2.0, 9.0]


def test_several_edits_at_once(three, qtbot):
    click(qtbot, three, 0)
    click(qtbot, three, 2, mod=Qt.ControlModifier)
    qtbot.keyClick(three.edit_list, Qt.Key_Space)
    assert [bool(e.get("off")) for e in three.store.edits] == [True, False, True]
    assert three.edit_list.rows() == [0, 2]
    qtbot.keyClick(three.edit_list, Qt.Key_Delete)
    assert values(three) == [2.0] and "2 edits" in three.toast.text()
    three.undo()
    three.undo()
    assert values(three) == [0.5, 2.0, 9.0] and not any("off" in e for e in three.store.edits)


def test_moving_with_the_keyboard(three, qtbot):
    click(qtbot, three, 2)
    qtbot.keyClick(three.edit_list, Qt.Key_Up, Qt.AltModifier)
    assert values(three) == [0.5, 9.0, 2.0] and three.edit_list.rows() == [1]
    qtbot.keyClick(three.edit_list, Qt.Key_Up, Qt.AltModifier)
    qtbot.keyClick(three.edit_list, Qt.Key_Up, Qt.AltModifier)  # already at the top
    assert values(three) == [9.0, 0.5, 2.0] and three.edit_list.rows() == [0]
    qtbot.keyClick(three.edit_list, Qt.Key_Down, Qt.AltModifier)
    assert values(three) == [0.5, 9.0, 2.0]
    three.undo()
    assert values(three) == [9.0, 0.5, 2.0]


def drop(w, rows, at, token=None):
    view = w.edit_list
    mime = view.model().mimeData([view.model().index(r) for r in rows])
    if token:
        mime = QMimeData()
        mime.setData(EDITS_MIME, json.dumps([token, rows]).encode())
    ev = QDropEvent(QPointF(at), Qt.MoveAction, mime, Qt.LeftButton, Qt.NoModifier)
    view.dropEvent(ev)


def test_dragging_reorders(three):
    top = three.edit_list.visualRect(three.edit_list.model().index(0)).topLeft() + QPoint(5, 3)
    drop(three, [2], top)
    assert values(three) == [9.0, 0.5, 2.0] and three.edit_list.rows() == [0]
    drop(three, [0], QPoint(20, three.edit_list.viewport().height() - 2))  # below the last row
    assert values(three) == [0.5, 2.0, 9.0]
    drop(three, [0], top)  # where it was
    drop(three, [2], top, token="another window")
    assert values(three) == [0.5, 2.0, 9.0]


def test_a_click_goes_to_the_tensor_and_its_cells(three, qtbot):
    three.search.setText("norm")
    three.center.setCurrentWidget(three.map)
    click(qtbot, three, 2)
    assert three.current_tensor == mlp(three) and three.center.currentWidget() is three.numbers
    assert three.grid.selected_ranges() == [[1, 3, 2, 5]]
    assert three.edit_list.rows() == [2]


def test_an_edit_for_a_missing_tensor_says_so(win, qtbot):
    win.store.set_edits([fill("no.such.tensor")])
    win._refresh_after_edit()
    click(qtbot, win, 0)
    assert "no tensor called" in win.toast.text()


def test_nothing_changes_while_the_model_is_busy(three, qtbot):
    with three.store.acquire("chat", "A reply is being written"):
        click(qtbot, three, 0)
        for do in (lambda: click(qtbot, three, 0, "switch"), lambda: click(qtbot, three, 0, "bin"),
                   lambda: qtbot.keyClick(three.edit_list, Qt.Key_Delete),
                   lambda: qtbot.keyClick(three.edit_list, Qt.Key_Down, Qt.AltModifier)):
            three.statusBar().clearMessage()
            do()
            assert three.statusBar().currentMessage().startswith("A reply is being written")
        assert not three.edit_list.dragEnabled()
        off = next(a for a in three.edits_dock.build_menu().actions() if a.text().startswith("Switch off"))
        assert not off.isEnabled() and off.toolTip() == "A reply is being written"
    assert values(three) == [0.5, 2.0, 9.0] and three.edit_list.dragEnabled()


def test_undo_elsewhere_keeps_selection_and_scroll_position(win):
    n = mlp(win)
    win.store.set_edits([fill(n, i / 100) for i in range(60)])
    win._refresh_after_edit()
    view = win.edit_list
    view.verticalScrollBar().setValue(300)
    view.select_rows([8, 9], 9)
    at = view.verticalScrollBar().value()
    first = view.indexAt(QPoint(20, 20)).row() + 1  # the first row that is in full view
    other = next(r for r in range(first, first + 3) if r not in (8, 9))
    win.edits_dock.toggle([other])
    assert view.verticalScrollBar().value() == at and view.rows() == [other]
    view.select_rows([8, 9], 9)
    win.undo()
    assert view.verticalScrollBar().value() == at and view.rows() == [8, 9]
    win.apply_edit(fill(n))
    assert view.verticalScrollBar().value() == view.verticalScrollBar().maximum() and view.rows() == [8, 9]


def test_footer_says_what_is_there_and_whether_it_is_saved(three, qtbot, tmp_path, monkeypatch):
    dock = three.edits_dock
    three.edits_dock.toggle([1])
    assert dock.summary.full_text() == "3 edits · 1 off · 1 tensor changed"
    assert dock.saved_text.full_text() == "Not saved yet" and dock.save_btn.isVisible()
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "mine.json"), "")))
    dock.save_btn.click()
    assert dock.saved_text.full_text() == "Saved as “mine”, without the 1 switched off"
    assert not dock.save_btn.isVisible()
    three.revert_all()
    assert dock.stack.currentWidget() is dock.empty and not dock.foot.isVisible()


def test_menu_offers_every_tensor_of_an_edit(win):
    names = [mlp(win), mlp(win, 1)]
    win.apply_edit({"op": "fill", "targets": names, "value": 0.0})
    win.edit_list.select_rows([0], 0)
    goto = win.edits_dock.build_menu().actions()[0].menu()
    goto.actions()[1].trigger()
    assert win.current_tensor == names[1]


def test_hundreds_of_edits_stay_quick(win, qapp):
    n = win.store.names()
    win.store.set_edits([{"op": "scale", "targets": n, "factor": 1.0, "off": True} for _ in range(400)])
    win._refresh_after_edit()
    t = time.perf_counter()
    win.edits_dock.toggle([399])
    win.edits_dock.move_rows([399], 0)
    qapp.processEvents()
    assert time.perf_counter() - t < 2
    assert "off" not in win.store.edits[0]


@pytest.mark.parametrize("points", [10, 15, 22])
def test_long_edits_never_make_the_list_scroll_sideways(three, qapp, points):
    before = qapp.font()
    f = qapp.font()
    f.setPointSizeF(points)
    try:
        qapp.setFont(f)
        three.apply_edit({**fill(mlp(three)), "label": "a very long description " * 20})
        qapp.processEvents()
        bar = three.edit_list.horizontalScrollBar()
        assert not bar.isVisible() and bar.maximum() == 0
    finally:
        qapp.setFont(before)


def test_screen_readers_hear_the_whole_row(three):
    three.edits_dock.toggle([1])
    said = three.edit_list.model().index(1).data(Qt.AccessibleTextRole)
    assert said == "Edit 2 of 3, off: Multiplied by 2, Layer 0 · Feed-forward input"


def test_a_label_does_not_repeat_the_table_in_its_title():
    from weightpad.edits_panel import _what

    name = "model.layers.2.mlp.down_proj.weight"
    edit = {"op": "cells", "tensor": name, "mode": "set", "value": 0.0, "ranges": [[62, 63, 813, 814]],
            "label": f"{name}: row 62, column 813 set to 0"}
    assert _what(edit) == "Row 62, column 813 set to 0"
