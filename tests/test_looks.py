# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What people see first and most: room for two replies, tabs in sight, honest empty states, icons as big as text."""
import math

import pytest
from conftest import real_fonts

pytest.importorskip("pytestqt")
from PySide6.QtCore import Qt

from weightpad import system, theme

from test_main_window import isolated_settings, large_text, load_tiny  # noqa: F401  (fixtures)

pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def make_window(qtbot, qapp):
    from weightpad.main import MainWindow

    def make(width=1280, height=800):
        theme.apply(qapp, "dark")
        w = MainWindow(autoload=False, start_card=False)
        qtbot.addWidget(w)
        w.resize(width, height)
        w.show()
        w.welcome.close_overlay()
        qapp.processEvents()
        return w
    return make


def columns(w):
    return [w.chat.panes[k].width() for k in ("edited", "original")]


def test_comparing_gets_room_and_gives_it_back(make_window, qapp):
    w = make_window()
    load_tiny(w)
    before = w.split.sizes()
    w.a_compare.setChecked(True)
    qapp.processEvents()
    assert min(columns(w)) >= theme.chars(25) and w.center.width() >= w.center.minimumWidth()
    w._save_ui()
    w.a_compare.setChecked(False)
    qapp.processEvents()
    assert w.split.sizes() == before
    again = make_window()
    assert again.split.sizes() == before  # closing while comparing doesn't keep the wide chat


def test_a_width_chosen_while_comparing_stays(make_window, qapp):
    w = make_window()
    load_tiny(w)
    w.a_compare.setChecked(True)
    w.split.moveSplitter(400, 1)  # what dragging the line does
    chosen = w.split.sizes()
    for on in (False, True, False):
        w.a_compare.setChecked(on)
        qapp.processEvents()
        assert w.split.sizes() == chosen


def test_replies_are_below_each_other_where_two_columns_would_be_too_narrow(make_window, qapp):
    w = make_window(900, 560)
    load_tiny(w)
    w.a_compare.setChecked(True)
    qapp.processEvents()
    room = w.chat.width() >= 2 * theme.chars(22) + 24  # so with Windows' smaller letters, and not on Linux
    assert w.chat.split.orientation() == (Qt.Horizontal if room else Qt.Vertical)
    assert min(columns(w)) >= theme.chars(20)
    w.resize(1920, 1080)
    qapp.processEvents()
    assert w.chat.split.orientation() == Qt.Horizontal


@pytest.mark.parametrize("width", [900, 1280])
@real_fonts
def test_every_tab_stays_in_sight(large_text, make_window, qapp, width):
    w = make_window(width, 700)
    bar = w.center.tabBar()
    for i in range(w.center.count()):
        w.center.setCurrentIndex(i)
        qapp.processEvents()
        for k in range(bar.count()):
            assert bar.rect().contains(bar.tabRect(k)), (i, k)
    assert [bar.accessibleTabName(k) for k in range(bar.count())] == [bar.tabText(k) for k in range(bar.count())]


def test_the_welcome_card_does_not_scroll_when_there_is_room(make_window, qapp):
    """Once a scroll bar had been needed it stayed: it made the text narrower, and so too high for the card."""
    before = qapp.font()
    f = qapp.font()
    f.setPointSizeF(10)
    qapp.setFont(f)
    try:
        system.settings().setValue("ui/welcome_done", True)
        w = make_window()
        w.grab()  # lays out the hidden card too, at a size that is too small for it
        w.a_welcome.trigger()
        for _ in range(5):
            qapp.processEvents()
        assert w.welcome.scroll.verticalScrollBar().maximum() == 0
    finally:
        qapp.setFont(before)


def test_bulk_tools_cards_are_not_under_the_scroll_bar(large_text, make_window, qapp):
    from weightpad.tools_panel import ToolsDialog

    f = qapp.font()
    f.setPointSizeF(f.pointSizeF() * 1.4)
    qapp.setFont(f)
    w = make_window()
    load_tiny(w)
    d = ToolsDialog(w.store, None, w)
    d.show()
    qapp.processEvents()
    assert d.scroll.verticalScrollBar().isVisible()  # or this would prove nothing
    assert d.steps.width() <= d.scroll.viewport().width()
    d.close()


def test_a_model_on_its_way_is_not_called_no_model(make_window, qapp):
    w = make_window()
    assert w.grid_panel.empty.heading.text() == "No model open" and w.grid_panel.choose_btn.isVisible()
    assert not w.tensors.tree.isVisible() and w.tensors.empty_note.isVisible()
    lease = w.store.acquire("load", "A model is being opened.")
    qapp.processEvents()
    for i in range(w.center.count() - 1):
        w.center.setCurrentIndex(i)
        qapp.processEvents()
        assert not any("No model open" in lb.text() for lb in w.center.currentWidget().findChildren(type(w.model_name))
                       if lb.isVisible()), i
    assert not w.grid_panel.choose_btn.isVisible()
    lease.release()
    qapp.processEvents()
    w.center.setCurrentIndex(0)
    assert w.grid_panel.empty.heading.text() == "No model open"
    load_tiny(w)
    assert w.tensors.tree.isVisible() and not w.tensors.empty_note.isVisible()


@real_fonts
def test_icons_grow_with_the_text(large_text, make_window):
    w = make_window()
    assert w.chat.settings_btn.iconSize().height() == theme.icon_size() > 16
    assert w.chat.send_btn.iconSize().height() == theme.icon_size()


def test_layers_axis_says_how_many_times_as_confused(qapp):
    from weightpad.charts import BarChart
    from weightpad.importance import ImportanceResult
    from weightpad.layers_view import _times_ticks, fill_layers_chart

    for low, high in ((0.99, 60), (0.99, 1.4), (0.3, 5), (1, 1), (0.98, 1e6)):
        at, words = _times_ticks(math.log(low), math.log(high), 6)
        assert 0.0 in [round(t, 9) for t in at] and {"1×", "1.0×"} & set(words), (low, high, words)
        assert len(at) == len(words) <= 8 and at == sorted(at)
        assert low < 0.9 or not any(w.startswith("0.1") for w in words)
    chart, result = BarChart("x"), ImportanceResult()
    fill_layers_chart(chart, result, 3)
    assert "Confusion" in chart.y_label
