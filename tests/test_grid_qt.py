# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import gc
import sys
import weakref

import pytest
import torch
from PySide6.QtCore import QItemSelection, QItemSelectionModel, Qt
from PySide6.QtGui import QColor, QFontMetrics

from weightpad import theme

pytest.importorskip("pytestqt")
pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def make_panel(qtbot):
    from weightpad.grid_view import GridPanel

    def _make(store, width=900):
        p = GridPanel(store)
        qtbot.addWidget(p)
        p.resize(width, 500)
        p.show()
        qtbot.waitExposed(p)
        return p

    return _make


def add_tensor(store, values, name="model.layers.0.extra.weight"):
    store.params[name] = torch.nn.Parameter(torch.as_tensor(values, dtype=torch.float32), requires_grad=False)
    return name


def cell_image(grid):
    """The grid as painted, and a function giving the colour at a point inside a cell."""
    image = grid.viewport().grab().toImage()
    ratio = image.devicePixelRatio()

    def at(r, c, dx=3, dy=3):
        rect = grid.visualRect(grid.tmodel.index(r, c))
        return image.pixelColor(int((rect.x() + dx) * ratio), int((rect.y() + dy) * ratio)).name()

    def colours(r, c):
        rect = grid.visualRect(grid.tmodel.index(r, c))
        return {image.pixelColor(int(x * ratio), int(y * ratio)).name()
                for x in range(rect.left(), rect.right()) for y in range(rect.top(), rect.bottom())}

    at.colours = colours
    return at


def test_grid_shows_tensor_and_marks_edits(qtbot, store, names):
    from weightpad.grid_view import TensorGrid

    grid = TensorGrid(store)
    qtbot.addWidget(grid)
    grid.show()
    n = names["mlp"]
    grid.show_tensor(n)
    rows, cols = store.as_2d(n).shape
    assert (grid.tmodel.rowCount(), grid.tmodel.columnCount()) == (rows, cols)
    assert not grid.tmodel.is_edited(2, 3)

    store.push({"op": "cells", "tensor": n, "mode": "set", "value": 42.0, "ranges": [[2, 3, 3, 4]]})
    grid.tmodel.refresh()
    assert grid.tmodel.is_edited(2, 3)
    assert grid.tmodel.value(2, 3) == 42.0
    assert not grid.tmodel.is_edited(0, 0)

    store.undo()
    grid.tmodel.refresh()
    assert not grid.tmodel.is_edited(2, 3)


def test_grid_1d_tensor(qtbot, store, names):
    from weightpad.grid_view import TensorGrid

    grid = TensorGrid(store)
    qtbot.addWidget(grid)
    grid.show_tensor(names["norm"])
    assert grid.tmodel.rowCount() == 1 and grid.tmodel.columnCount() == 32


# ------------------------------------------------------------------------------------- painting
@pytest.mark.parametrize("which", ["dark", "light"])
def test_painted_cells(make_panel, store, qapp, which):
    try:
        theme.apply(qapp, which)
        values = torch.zeros(20, 20)
        values[1, 1], values[1, 2] = 1.0, -1.0
        p = make_panel(store)
        p.show_tensor(add_tensor(store, values))
        at = cell_image(p.grid)
        surface = theme.color("surface")

        def full(role):
            a, c = theme.HEATMAP_MAX_ALPHA / 255, theme.color(role)
            return QColor(*(round(x * (1 - a) + y * a) for x, y in zip(surface.getRgb()[:3], c.getRgb()[:3]))).name()

        assert (at(5, 5), at(1, 1), at(1, 2)) == (theme.hex_("surface"), full("positive"), full("negative"))
        # every corner of the cell has the tint, up to the grid line
        rect = p.grid.visualRect(p.grid.tmodel.index(1, 1))
        assert at(1, 1, 0, 0) == at(1, 1, rect.width() - 1, rect.height() - 1) == full("positive")
        assert at(1, 1, rect.width(), 5) == theme.hex_("border")
        p.heatmap.setChecked(False)
        assert cell_image(p.grid)(1, 1) == theme.hex_("surface")
    finally:
        theme.apply(qapp, "dark")


def test_selection_lets_the_heatmap_show_through(make_panel, store):
    values = torch.zeros(20, 20)
    values[1, 1] = 1.0
    p = make_panel(store)
    p.show_tensor(add_tensor(store, values))
    m = p.grid.tmodel
    p.grid.selectionModel().select(QItemSelection(m.index(1, 1), m.index(3, 3)), QItemSelectionModel.ClearAndSelect)
    at = cell_image(p.grid)
    tinted, plain = QColor(at(1, 1, 4, 4)), QColor(at(2, 2, 4, 4))
    assert tinted != plain and tinted.red() > tinted.blue()  # still orange
    assert plain.name() not in (theme.hex_("surface"), theme.hex_("selection"))
    assert at(1, 2, 20, 1) == theme.hex_("accent") and at(3, 1, 0, 9) == theme.hex_("accent")
    assert at(2, 2, 0, 9) != theme.hex_("accent")  # no lines between selected cells


def test_edited_cells_have_a_mark_and_shout_only_when_few(make_panel, store):
    p = make_panel(store)
    n = add_tensor(store, torch.randn(8, 8, generator=torch.Generator().manual_seed(0)) * 0.01)
    p.show_tensor(n)
    purple = theme.hex_("edited")

    def corner(r, c):
        rect = p.grid.visualRect(p.grid.tmodel.index(r, c))
        return cell_image(p.grid)(r, c, rect.width() - 3, 1)

    store.push({"op": "cells", "tensor": n, "mode": "set", "value": 0.001, "ranges": [[2, 3, 2, 3]]})
    p.refresh()
    few = cell_image(p.grid)
    assert corner(2, 2) == purple and corner(2, 3) != purple
    assert QColor(purple).name() in few.colours(2, 2)
    p.grid.grab()
    assert not p.grid._mostly_edited
    store.push({"op": "cells", "tensor": n, "mode": "set", "value": 0.001, "ranges": [[0, 8, 0, 8]]})
    p.refresh()
    assert corner(2, 2) == purple and corner(7, 7) == purple
    assert p.grid._mostly_edited


# ------------------------------------------------------------------------------ columns and scale
@pytest.mark.parametrize("sci", [False, True])
@pytest.mark.parametrize("biggest", [0.01, 1000.0, -1234.5678, 99999.9, 123456.0, -3e38])
def test_columns_fit_every_number(make_panel, store, biggest, sci):
    p = make_panel(store)
    p.fmt_btn.setChecked(sci)
    p.show_tensor(add_tensor(store, [[0.1, -0.2], [biggest, 0.0]]))
    bold = p.grid.font()
    bold.setBold(True)
    text = p.grid.tmodel.index(1, 0).data()
    assert QFontMetrics(bold).horizontalAdvance(text) + 8 <= p.grid.columnWidth(0)
    assert len(text) <= 11


def test_columns_widen_after_an_edit_and_fit_narrows_them(make_panel, store):
    p = make_panel(store)
    n = add_tensor(store, torch.ones(4, 4) * 0.5)
    p.show_tensor(n)
    before = p.grid.columnWidth(0)
    store.push({"op": "cells", "tensor": n, "mode": "set", "value": -54321.0, "ranges": [[0, 1, 0, 1]]})
    p.refresh()
    assert p.grid.columnWidth(0) > before
    store.undo()
    p.refresh()
    p.fit_btn.trigger()
    assert p.grid.columnWidth(0) == before


def test_heatmap_scale_follows_the_numbers(make_panel, store):
    p = make_panel(store)
    n = add_tensor(store, torch.randn(50, 50))
    p.show_tensor(n)
    before = p.legend.scale
    store.push({"op": "scale", "targets": [n], "factor": 100.0})
    p.refresh()
    assert p.legend.scale == pytest.approx(100 * before, rel=1e-4)


def test_scale_of_constant_zero_and_nearly_empty_tensors(make_panel, store):
    p = make_panel(store)
    p.show_tensor(add_tensor(store, torch.full((5, 5), 0.7)))
    assert p.legend.scale == pytest.approx(2.1)
    p.show_tensor(add_tensor(store, torch.zeros(5, 5)))
    assert p.legend.scale == 0
    p.legend.grab()
    p.grid.grab()
    lonely = torch.zeros(700, 700)
    lonely[699, 698] = 5.0
    p.show_tensor(add_tensor(store, lonely))
    assert p.legend.scale > 0


def test_not_a_number_does_not_break_the_grid(make_panel, store):
    p = make_panel(store)
    p.show_tensor(add_tensor(store, [[float("nan"), 1.0], [float("inf"), 2.0]]))
    p.grid.grab()
    assert p.legend.scale > 0 and p.grid.tmodel.index(0, 0).data() == "nan"


# ----------------------------------------------------------------------------- always current
def test_grid_never_keeps_old_arrays(make_panel, store, names):
    """Compare swaps other arrays in and out behind the same tensor name."""
    p = make_panel(store)
    n = names["mlp"]
    p.show_tensor(n)
    p.grid.setCurrentIndex(p.grid.tmodel.index(0, 0))
    with store.acquire("chat", "A reply is being written"):
        store.params[n].data = torch.full_like(store.params[n].data, 5.0)
        assert p.grid.tmodel.value(0, 0) == 5.0
    assert "5" in p.cell_info.full_text() and p.legend.scale == pytest.approx(15.0)


def test_grid_shows_edited_numbers_while_compare_uses_the_originals(make_panel, store, names):
    p = make_panel(store)
    n = names["mlp"]
    store.push({"op": "fill", "targets": [n], "value": 5.0})
    original = store.original_2d(n)[0, 0].item()
    with store.acquire("chat", "A reply is being written") as lease, store.original_weights(lease):
        p.show_tensor(n)  # opened in the middle of a reply
        assert p.grid.tmodel.value(0, 0) == 5.0 and p.grid.tmodel.original(0, 0) == original
        assert p.legend.scale == pytest.approx(15.0) and p.grid.tmodel.block(0, 2, 0, 2)[1].all()
    assert p.grid.tmodel.value(0, 0) == 5.0 and p.grid.tmodel.original(0, 0) == original


def test_repaint_unpacks_the_original_only_once(make_panel, store):
    values = torch.randn(200, 40, generator=torch.Generator().manual_seed(0)).half().float()  # fits in 16 bits
    p = make_panel(store)
    n = add_tensor(store, values)
    p.show_tensor(n)
    store.push({"op": "cells", "tensor": n, "mode": "set", "value": 1.0, "ranges": [[0, 1, 0, 1]]})
    assert store.originals[n].dtype != torch.float32
    p.refresh()
    p.grid.grab()
    first = store.original_2d(n).data_ptr()
    p.grid.grab()
    assert store.original_2d(n).data_ptr() == first
    p.show_tensor(None)
    assert store._unpacked[n]() is None  # and its memory is given back


def test_closing_the_model_under_the_grid(make_panel, store, names):
    p = make_panel(store)
    p.show_tensor(names["mlp"])
    store.params = {}
    p.grid.grab()
    p.refresh()
    p.grid.tmodel.index(0, 0).data()
    assert p.grid.summary_text() == ""


# ----------------------------------------------------------------------------- position and speed
def test_position_is_restored(make_panel, store, qtbot):
    a, b = add_tensor(store, torch.randn(300, 100), "a.weight"), add_tensor(store, torch.randn(300, 100), "b.weight")
    p = make_panel(store)
    g = p.grid
    p.show_tensor(a)
    g.setCurrentIndex(g.tmodel.index(200, 50))
    qtbot.wait(1)
    place = g.verticalScrollBar().value(), g.horizontalScrollBar().value()
    assert min(place) > 0
    p.show_tensor(b)
    assert (g.verticalScrollBar().value(), g.horizontalScrollBar().value()) == (0, 0)
    p.show_tensor(a)
    qtbot.wait(1)
    assert (g.verticalScrollBar().value(), g.horizontalScrollBar().value()) == place
    assert (g.currentIndex().row(), g.currentIndex().column()) == (200, 50)
    p.show_tensor(None)  # the model was closed
    p.show_tensor(a)
    assert g.verticalScrollBar().value() == 0


def test_select_all_and_refresh_touch_only_visible_cells(make_panel, store, monkeypatch):
    from weightpad import grid_view

    real, asked = grid_view.TensorTableModel.flags, []

    def counted(self, index):  # patched before the model exists, or Qt won't call it
        asked.append(index.row())
        return real(self, index)

    monkeypatch.setattr(grid_view.TensorTableModel, "flags", counted)
    p = make_panel(store)
    p.show_tensor(add_tensor(store, torch.randn(20000, 50)))
    blocks, cut = [], grid_view.TensorTableModel._cut
    monkeypatch.setattr(grid_view.TensorTableModel, "_cut",
                        lambda self, t, *at: blocks.append((at[1] - at[0]) * (at[3] - at[2])) or cut(self, t, *at))
    asked.clear()
    p.grid.selectAll()
    p.refresh()
    p.grid.selectColumn(3)
    p.grid.selectAll()
    p.grid.grab()
    assert p.grid.selected_ranges() == [[0, 20000, 0, 50]]
    assert len(asked) < 200
    assert blocks and max(blocks) < 1000


# ------------------------------------------------------------------------------- names and header
@pytest.mark.parametrize("name, friendly", [
    ("model.layers.0.self_attn.o_proj.weight", "Layer 0 · Attention output"),
    ("model.layers.23.self_attn.q_proj.bias", "Layer 23 · Attention query (bias)"),
    ("model.layers.3.mlp.down_proj.weight", "Layer 3 · Feed-forward output"),
    ("model.layers.3.mlp.experts.7.down_proj.weight", "Layer 3 · Feed-forward output (expert 7)"),
    ("model.layers.1.post_attention_layernorm.weight", "Layer 1 · Norm after attention"),
    ("model.embed_tokens.weight", "Token embeddings"), ("model.norm.weight", "Final norm"),
    ("lm_head.weight", "Next-word scores"), ("transformer.h.5.attn.c_proj.weight", "Layer 5 · Attention output"),
    ("transformer.wte.weight", "Token embeddings"), ("model.layers.2.odd_thing.scale", "Layer 2 · odd thing · scale"),
    ("something", "something")])
def test_friendly_name(name, friendly):
    from weightpad.grid_view import friendly_name

    assert friendly_name(name) == friendly


@pytest.mark.skipif(sys.platform == "win32", reason="measured with the fonts of Linux")
def test_header_at_360_pixels(make_panel, store):
    n = add_tensor(store, torch.randn(4864, 896), "model.layers.23.self_attn.o_proj.weight")
    p = make_panel(store, 360)
    p.setMinimumWidth(360)
    p.show_tensor(n)
    p.resize(360, 500)
    assert p.width() == 360 and not p.legend.isVisible()
    assert p.title.text() == "Layer 23 · Attention output"
    assert "layers.23." in p.subtitle.text()
    p.resize(900, 500)
    assert p.legend.isVisible()


@pytest.mark.skipif(sys.platform == "win32", reason="measured with the fonts of Linux")
def test_no_stray_legend_without_a_tensor(make_panel, store, names):
    p = make_panel(store)
    p.show_tensor(None)
    p.heatmap.setChecked(False)
    p.heatmap.setChecked(True)
    assert not p.legend.isVisible()
    p.show_tensor(names["mlp"])
    assert p.legend.isVisible()
    p.heatmap.setChecked(False)
    assert not p.legend.isVisible()


def test_messages_show_in_the_strip(make_panel, store, names):
    p = make_panel(store)
    p.show_tensor(names["mlp"])
    assert not p.notice.isVisible()
    p.grid.next_edit()
    assert p.notice.isVisible() and "has been changed" in p.notice.text()


def test_closed_panels_are_freed(qtbot, qapp, store, names):
    from weightpad.grid_view import GridPanel

    p = GridPanel(store)
    p.show_tensor(names["mlp"])
    gone = weakref.ref(p)
    p.deleteLater()
    del p
    qtbot.wait(10)
    gc.collect()
    assert gone() is None
    theme.apply(qapp, "dark")
