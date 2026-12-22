# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Typing, pasting and copying numbers: what the user sees and types is exactly what the model gets."""
import numpy as np
import pytest
import torch
from PySide6.QtCore import QItemSelection, QItemSelectionModel, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QLineEdit

pytest.importorskip("pytestqt")
pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def grid(qtbot, store, names):
    """A visible grid whose edits are applied, as the window does."""
    from weightpad.grid_view import TensorGrid

    g = TensorGrid(store)
    qtbot.addWidget(g)
    g.said = []
    if hasattr(g, "message"):
        g.message.connect(lambda text, kind: g.said.append(text))

    def apply(e):
        store.push(e)
        g.tmodel.refresh()

    def apply_all(edits, label):
        assert store.set_edits(store.edits + edits, label) == []
        g.tmodel.refresh()

    g.edit_requested.connect(apply)
    if hasattr(g, "edits_requested"):
        g.edits_requested.connect(apply_all)
    g.resize(900, 500)
    g.show()
    qtbot.waitExposed(g)
    g.show_tensor(names["mlp"])
    g.activateWindow()
    g.setFocus()
    qtbot.waitUntil(g.hasFocus)
    return g


def put(grid, r, c, v):
    grid.store.as_2d(grid.tmodel.name)[r, c] = v
    grid.tmodel.refresh()


def open_cell(grid, r=0, c=0):
    index = grid.tmodel.index(r, c)
    grid.setCurrentIndex(index)
    grid.edit(index)
    editors = [w for w in grid.viewport().findChildren(QLineEdit) if w.isVisible()]
    assert editors, "no line editor opened"
    return editors[0]


def select(grid, r0, c0, r1, c1):
    """Select rows r0..r1 and columns c0..c1, ends included."""
    m = grid.tmodel
    grid.setCurrentIndex(m.index(r0, c0))
    grid.selectionModel().select(QItemSelection(m.index(r0, c0), m.index(r1, c1)),
                                 QItemSelectionModel.ClearAndSelect)


def clipboard(text=None):
    if text is not None:
        QGuiApplication.clipboard().setText(text)
    return QGuiApplication.clipboard().text()


def is_open(grid):
    return grid.delegate.editor is not None


# --------------------------------------------------------------------------------- the editor
def test_enter_without_typing_changes_nothing(grid, store, qtbot):
    put(grid, 0, 0, -0.0041)
    ed = open_cell(grid)
    assert ed.text() == "-0.0041"
    qtbot.keyClick(ed, Qt.Key_Return)
    assert store.edits == []
    assert grid.tmodel.value(0, 0) == np.float32(-0.0041)


@pytest.mark.parametrize("typed, stored", [("0.004", 0.004), ("1e-3", 1e-3), ("0,25", 0.25), ("-2", -2), (".5", 0.5),
                                           ("+3.", 3), ("1E+2", 100), (" \u22121.5 ", -1.5), ("3.4e38", 3.4e38)])
def test_typed_numbers_are_stored_exactly(grid, store, qtbot, typed, stored):
    ed = open_cell(grid, 1, 2)
    ed.clear()
    ed.insert(typed)
    qtbot.keyClick(ed, Qt.Key_Return)
    assert store.as_2d(grid.tmodel.name)[1, 2] == torch.tensor(stored, dtype=torch.float32)
    assert len(store.edits) == 1 and store.edits[0]["ranges"] == [[1, 2, 2, 3]]
    assert not is_open(grid)


def test_shown_text_gives_back_the_same_number(grid):
    from weightpad.grid_view import exact_text, parse_number

    values = np.random.default_rng(0).integers(0, 2**32, 20000, dtype=np.uint32).view(np.float32)
    for v in values[np.isfinite(values)]:
        assert np.float32(parse_number(exact_text(v))) == v


@pytest.mark.parametrize("typed, why", [("abc", "isn't a number"), ("nan", "ordinary numbers"), ("-inf", "ordinary"),
                                        ("1e39", "too large"), ("1e-60", "too close to 0"), ("", "Type a number"),
                                        ("1,234.5", "one decimal mark"), ("1_000", "isn't a number"),
                                        ("0x10", "isn't a number")])
def test_bad_input_keeps_the_editor_open_and_says_why(grid, store, qtbot, typed, why):
    ed = open_cell(grid)
    ed.clear()
    qtbot.keyClicks(ed, typed)
    qtbot.keyClick(ed, Qt.Key_Return)
    assert is_open(grid) and ed.isVisible() and ed.text() == typed
    assert ed.note.isVisible() and why in ed.note.text()
    assert store.edits == []
    ed.clear()
    qtbot.keyClicks(ed, "7")
    assert not ed.note.isVisible()
    qtbot.keyClick(ed, Qt.Key_Return)
    assert grid.tmodel.value(0, 0) == 7 and not is_open(grid)


def test_escape_cancels(grid, store, qtbot):
    ed = open_cell(grid)
    ed.setText("5")
    qtbot.keyClick(ed, Qt.Key_Escape)
    assert not is_open(grid) and store.edits == []


def test_enter_and_tab_move_on_like_a_spreadsheet(grid, qtbot):
    ed = open_cell(grid, 2, 2)
    qtbot.keyClick(ed, Qt.Key_Return)
    assert (grid.currentIndex().row(), grid.currentIndex().column()) == (3, 2)
    qtbot.keyClick(open_cell(grid, 2, 2), Qt.Key_Tab)
    assert (grid.currentIndex().row(), grid.currentIndex().column()) == (2, 3)


@pytest.mark.parametrize("key, text", [(Qt.Key_4, "4"), (Qt.Key_Minus, "-"), (Qt.Key_Period, ".")])
def test_typing_starts_editing(grid, qtbot, key, text):
    grid.setCurrentIndex(grid.tmodel.index(1, 1))
    qtbot.keyClick(grid, key)
    assert is_open(grid) and grid.delegate.editor.text() == text
    qtbot.keyClicks(grid.delegate.editor, "5")
    assert grid.delegate.editor.text() == text + "5"


def test_clicking_another_cell_stores_or_keeps_the_text(grid, store, qtbot):
    ed = open_cell(grid)
    ed.setText("0.5")
    other = grid.visualRect(grid.tmodel.index(3, 3)).center()
    qtbot.mouseClick(grid.viewport(), Qt.LeftButton, pos=other)
    assert grid.tmodel.value(0, 0) == 0.5 and grid.currentIndex().row() == 3 and len(store.edits) == 1
    ed = open_cell(grid)
    ed.setText("oops")
    qtbot.mouseClick(grid.viewport(), Qt.LeftButton, pos=other)
    assert is_open(grid) and ed.text() == "oops" and ed.note.isVisible()
    assert grid.currentIndex().row() == 0


def test_lock_during_typing_keeps_the_text(grid, store, qtbot):
    ed = open_cell(grid)
    ed.setText("0.5")
    with store.acquire("chat", "A reply is being written"):
        assert ed.note.isVisible() and "A reply is being written" in ed.note.text()
        qtbot.keyClick(ed, Qt.Key_Return)
        assert is_open(grid) and ed.text() == "0.5" and store.edits == []
    assert not ed.note.isVisible()
    qtbot.keyClick(ed, Qt.Key_Return)
    assert grid.tmodel.value(0, 0) == 0.5


def test_lost_text_is_reported(grid, store, names):
    ed = open_cell(grid)
    ed.setText("0.5x")
    grid.show_tensor(names["mlp1"])
    assert store.edits == [] and not is_open(grid)
    assert any("0.5x" in s and "not stored" in s for s in grid.said)


def test_opening_another_tensor_stores_valid_text_in_the_first(grid, store, names):
    open_cell(grid, 1, 1).setText("0.5")
    grid.show_tensor(names["mlp1"])
    assert store.edits[0]["tensor"] == names["mlp"] and store.as_2d(names["mlp"])[1, 1] == 0.5


def test_editing_while_locked_says_why(grid, store, qtbot):
    with store.acquire("save", "Saving the model"):
        assert grid.locked
        qtbot.keyClick(grid, Qt.Key_5)
        assert not is_open(grid) and "Saving the model" in grid.said[-1]
    assert not grid.locked


# ----------------------------------------------------------------------------- copy and paste
def test_copy_is_exact_and_tab_separated(grid, qtbot):
    put(grid, 0, 0, 1 / 3)
    put(grid, 0, 1, -1e-10)
    select(grid, 0, 0, 1, 1)
    qtbot.keyClick(grid, Qt.Key_C, Qt.ControlModifier)
    rows = [line.split("\t") for line in clipboard().split("\n")]
    assert np.array_equal(np.array(rows, dtype=np.float32), grid.store.as_2d(grid.tmodel.name)[:2, :2].numpy())
    assert rows[0] == ["0.33333334", "-1e-10"]


def test_copy_refuses_scattered_cells_and_huge_blocks(grid, monkeypatch):
    from weightpad import grid_view

    clipboard("before")
    select(grid, 0, 0, 0, 0)
    m = grid.tmodel
    grid.selectionModel().select(m.index(1, 1), QItemSelectionModel.Select)
    grid.copy()
    assert "line up" in grid.said[-1]
    monkeypatch.setattr(grid_view, "COPY_LIMIT", 10)
    grid.selectAll()
    grid.copy()
    assert "at most 10" in grid.said[-1]
    assert clipboard() == "before"


def test_copy_of_columns_picked_separately(grid):
    select(grid, 0, 0, 2, 0)
    m = grid.tmodel
    grid.selectionModel().select(QItemSelection(m.index(0, 3), m.index(2, 3)), QItemSelectionModel.Select)
    grid.copy()
    got = np.array([line.split("\t") for line in clipboard().split("\n")], dtype=np.float32)
    assert np.array_equal(got, grid.store.as_2d(m.name)[:3][:, [0, 3]].numpy())


def test_copy_then_paste_elsewhere_round_trips(grid, store):
    want = store.as_2d(grid.tmodel.name)[:3, :4].clone()
    select(grid, 0, 0, 2, 3)
    grid.copy()
    select(grid, 10, 5, 10, 5)
    grid.paste()
    assert torch.equal(store.as_2d(grid.tmodel.name)[10:13, 5:9], want)
    store.undo()  # one step, however many different numbers it had
    assert store.edits == [] and not store.can_undo


def test_paste_of_one_value_is_one_edit(grid, store):
    select(grid, 1, 1, 1, 1)
    clipboard("2\t2\r\n2\t2\r\n")
    grid.paste()
    assert len(store.edits) == 1 and store.edits[0]["ranges"] == [[1, 3, 1, 3]] and store.edits[0]["value"] == 2
    assert "pasted 4 numbers" in store.edits[0]["label"]


def test_paste_of_different_numbers_is_one_request(grid, qtbot):
    asked = []
    grid.edits_requested.connect(lambda edits, label: asked.append((edits, label)))
    select(grid, 0, 0, 0, 0)
    clipboard("1\t2\t\n2\t0,5\t3")
    kept = grid.tmodel.value(0, 2)
    grid.paste()
    (edits, label), = asked
    assert "pasted 5 numbers" in label
    assert {e["value"]: e["ranges"] for e in edits} == {
        1.0: [[0, 1, 0, 1]], 2.0: [[0, 1, 1, 2], [1, 2, 0, 1]], 0.5: [[1, 2, 1, 2]], 3.0: [[1, 2, 2, 3]]}
    assert grid.tmodel.value(0, 2) == kept  # an empty cell leaves the number alone


def test_paste_of_one_number_fills_the_selection(grid, store):
    select(grid, 2, 2, 4, 5)
    clipboard("0.5\n")
    grid.paste()
    assert len(store.edits) == 1 and store.edits[0]["ranges"] == [[2, 5, 2, 6]]


@pytest.mark.parametrize("text, at, why", [("1\tx", (0, 0), "row 1, column 2"), ("", (0, 0), "no copied numbers"),
                                           ("1\t2", (0, 31), "fit here"), ("nan", (0, 0), "row 1, column 1")])
def test_bad_paste_changes_nothing(grid, store, text, at, why):
    select(grid, *at, *at)
    clipboard(text)
    grid.paste()
    assert store.edits == [] and why in grid.said[-1] and "Nothing was changed" in grid.said[-1]


def test_paste_with_too_many_different_numbers_is_refused(grid, store, monkeypatch):
    from weightpad import grid_view

    monkeypatch.setattr(grid_view, "PASTE_LIMIT", 3)
    select(grid, 0, 0, 0, 0)
    clipboard("1\t2\n3\t4")
    grid.paste()
    assert store.edits == [] and "smaller pieces" in grid.said[-1]


# --------------------------------------------------------------------- one-dimensional tensors
@pytest.fixture
def long_grid(grid, store):
    """A 70-number tensor: two full rows on screen and six numbers in the third."""
    store.params["model.layers.0.long_norm.weight"] = torch.nn.Parameter(torch.arange(70.) / 100, requires_grad=False)
    grid.show_tensor("model.layers.0.long_norm.weight")
    return grid


def test_folded_tensor_shape_and_coordinates(long_grid):
    m = long_grid.tmodel
    assert (m.rowCount(), m.columnCount()) == (3, 32)
    assert m.value(2, 5) == np.float32(0.69)
    assert m.exists(2, 5) and not m.exists(2, 6)
    assert m.headerData(2, Qt.Vertical) == "64"
    assert "Position 69" in m.index(2, 5).data(Qt.ToolTipRole)
    assert m.index(2, 6).data() is None


def test_folded_tensor_edit_and_ranges(long_grid, store, qtbot):
    ed = open_cell(long_grid, 1, 3)
    ed.setText("9")
    qtbot.keyClick(ed, Qt.Key_Return)
    assert store.edits[-1]["ranges"] == [[0, 1, 35, 36]] and store.params[long_grid.tmodel.name][35] == 9
    assert long_grid.tmodel.is_edited(1, 3)
    long_grid.selectAll()
    assert long_grid.selected_ranges() == [[0, 1, 0, 70]]
    assert long_grid.summary_text().startswith("70 selected")
    select(long_grid, 1, 4, 2, 8)
    assert long_grid.selected_ranges() == [[0, 1, 36, 41], [0, 1, 68, 70]]


def test_folded_tensor_copy_and_paste(long_grid, store):
    long_grid.selectAll()
    long_grid.copy()
    lines = clipboard().split("\n")
    assert [len(x.split("\t")) for x in lines] == [32, 32, 6]
    select(long_grid, 0, 30, 0, 30)
    clipboard("\t".join(["5"] * 6))  # a long row runs on into the next one
    long_grid.paste()
    assert store.edits[-1]["ranges"] == [[0, 1, 30, 36]]
    select(long_grid, 2, 4, 2, 4)
    long_grid.paste()
    assert len(store.edits) == 1 and "past the last number" in long_grid.said[-1]


def test_blank_cells_cannot_be_reached(long_grid, qtbot):
    at = lambda: (long_grid.currentIndex().row(), long_grid.currentIndex().column())
    long_grid.setCurrentIndex(long_grid.tmodel.index(1, 20))
    qtbot.keyClick(long_grid, Qt.Key_Down)
    assert at() == (1, 20)
    qtbot.keyClick(long_grid, Qt.Key_Down, Qt.ControlModifier)
    assert at() == (2, 5)
    long_grid.setCurrentIndex(long_grid.tmodel.index(2, 0))
    qtbot.keyClick(long_grid, Qt.Key_End)
    assert at() == (2, 5)
    qtbot.keyClick(long_grid, Qt.Key_Right)
    assert at() == (2, 5)
    blank = long_grid.visualRect(long_grid.tmodel.index(2, 7)).center()
    qtbot.mouseClick(long_grid.viewport(), Qt.LeftButton, pos=blank)
    assert at() == (2, 5)


# ------------------------------------------------------------------------------- moving around
def test_ctrl_arrows_and_home(grid, qtbot):
    m = grid.tmodel
    at = lambda: (grid.currentIndex().row(), grid.currentIndex().column())
    grid.setCurrentIndex(m.index(5, 5))
    qtbot.keyClick(grid, Qt.Key_Right, Qt.ControlModifier)
    assert at() == (5, 31)
    qtbot.keyClick(grid, Qt.Key_Down, Qt.ControlModifier)
    assert at() == (63, 31)
    qtbot.keyClick(grid, Qt.Key_Home, Qt.ControlModifier)
    assert at() == (0, 0) and grid.selected_ranges() == [[0, 1, 0, 1]]
    qtbot.keyClick(grid, Qt.Key_Right, Qt.ControlModifier | Qt.ShiftModifier)
    assert grid.selected_ranges() == [[0, 1, 0, 32]]
    grid.setCurrentIndex(m.index(5, 5))
    qtbot.keyClick(grid, Qt.Key_Home)
    assert at() == (5, 0)
    qtbot.keyClick(grid, Qt.Key_PageDown)
    assert at()[0] > 10 and at()[1] == 0


def test_tab_leaves_the_grid(qtbot, store, names):
    from PySide6.QtWidgets import QVBoxLayout, QWidget
    from weightpad.grid_view import TensorGrid

    w = QWidget()
    qtbot.addWidget(w)
    lay, grid, after = QVBoxLayout(w), TensorGrid(store), QLineEdit()
    lay.addWidget(grid)
    lay.addWidget(after)
    grid.show_tensor(names["mlp"])
    w.show()
    w.activateWindow()
    grid.setFocus()
    qtbot.waitUntil(grid.hasFocus)
    qtbot.keyClick(grid, Qt.Key_Tab)
    assert after.hasFocus()


def test_letters_do_not_search(qtbot, store, names, monkeypatch):
    """Qt's keyboard search reads one cell of every row."""
    from weightpad import grid_view

    real, calls = grid_view.TensorTableModel.data, []

    def counted(self, index, role=Qt.DisplayRole):  # patched before the model exists, or Qt won't call it
        calls.append(index.row())
        return real(self, index, role)

    monkeypatch.setattr(grid_view.TensorTableModel, "data", counted)
    g = grid_view.TensorGrid(store)
    qtbot.addWidget(g)
    g.show_tensor(names["mlp"])
    g.setCurrentIndex(g.tmodel.index(0, 0))
    calls.clear()
    qtbot.keyClick(g, Qt.Key_X)
    assert not calls and g.currentIndex().row() == 0


def test_next_and_previous_edit(grid, store, qtbot):
    at = lambda: (grid.currentIndex().row(), grid.currentIndex().column())
    qtbot.keyClick(grid, Qt.Key_F8)
    assert "No number in this tensor has been changed" in grid.said[-1]
    for r, c in ((2, 3), (2, 9), (40, 1)):
        store.push({"op": "cells", "tensor": grid.tmodel.name, "mode": "set", "value": 9.0,
                    "ranges": [[r, r + 1, c, c + 1]]})
    seen = []
    for _ in range(4):
        qtbot.keyClick(grid, Qt.Key_F8)
        seen.append(at())
    assert seen == [(2, 3), (2, 9), (40, 1), (2, 3)] and "from the top" in grid.said[-1]
    qtbot.keyClick(grid, Qt.Key_F8, Qt.ShiftModifier)
    assert at() == (40, 1) and "from the bottom" in grid.said[-1]
    assert grid.previous_edit() and at() == (2, 9)


def test_only_one_edited_cell(grid, store):
    store.push({"op": "cells", "tensor": grid.tmodel.name, "mode": "set", "value": 9.0, "ranges": [[0, 1, 4, 5]]})
    assert grid.next_edit() and grid.next_edit()
    assert "only changed number" in grid.said[-1]


def test_find_cell(grid, long_grid, names):
    assert long_grid.find_cell("69") == (0, 69)
    with pytest.raises(ValueError, match="positions 0 to 69"):
        long_grid.find_cell("70")
    long_grid.go_to_cell(0, 69)
    assert (grid.currentIndex().row(), grid.currentIndex().column()) == (2, 5)
    grid.show_tensor(names["mlp"])
    assert grid.find_cell("12, 5") == grid.find_cell("[12 5]") == (12, 5)
    assert grid.find_cell("7") == (7, 0)
    for text, why in (("64, 0", "rows 0 to 63"), ("0, 32", "columns 0 to 31"), ("cat", "row and a column"),
                      ("", "row")):
        with pytest.raises(ValueError, match=why):
            grid.find_cell(text)


def test_find_a_word_in_token_embeddings(qtbot, chat_store, names):
    from weightpad.grid_view import TensorGrid

    g = TensorGrid(chat_store)
    qtbot.addWidget(g)
    g.show_tensor(names["embed"])
    tok = chat_store.tokenizer
    he, t = tok.convert_tokens_to_ids("he"), tok.convert_tokens_to_ids("Ġt")
    assert g.find_cell("he") == (he, 0)
    assert g.find_cell('" t"') == (t, 0)
    assert g.tmodel.headerData(t, Qt.Vertical) == f'{t}  " t"'
    with pytest.raises(ValueError, match="several pieces.*row"):
        g.find_cell("hello")


def test_go_to_dialog_explains_and_goes(grid, qtbot):
    from weightpad.grid_view import AskDialog

    d = AskDialog(grid, "Go to cell", "Row and column:", grid.find_cell, "999, 0")
    qtbot.addWidget(d)
    d.show()
    qtbot.keyClick(d.edit, Qt.Key_Return)
    assert d.isVisible() and "rows 0 to 63" in d.problem.text()
    d.edit.setText("40, 3")
    qtbot.keyClick(d.edit, Qt.Key_Return)
    assert not d.isVisible() and d.answer == (40, 3)
    grid.go_to_cell(*d.answer)
    assert grid.viewport().rect().contains(grid.visualRect(grid.currentIndex()).center())
