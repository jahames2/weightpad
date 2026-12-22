# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import math

import pytest

pytest.importorskip("pytestqt")
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFont

from weightpad import theme
from weightpad.charts import BarChart, HeatGrid, Histogram, LineChart, log_ticks, nice_ticks, tick_texts

pytestmark = pytest.mark.qt_smoke
NAN, INF = float("nan"), float("inf")


@pytest.fixture(autouse=True)
def restore_theme(qapp):
    before = theme.name()
    yield
    theme.apply(qapp, before)


def bars(**kw):
    c = BarChart("Layers", **kw)
    c.set_data(["0", "1", "2", "3"], [1.5, -0.5, None, 0.25], x_label="Layer")
    return c


def line(**kw):
    c = LineChart("Strength", **kw)
    c.set_axes("Strength", "Confusion", x_text=lambda v: f"{v:.0%}", log=True, x_range=(0, 1),
               reference=(20.0, "Before"))
    c.set_data([0.0, 0.5, 1.0], [20.0, 900.0, INF])
    return c


def histogram(**kw):
    c = Histogram("Sizes", **kw)
    c.set_data([1, 5, 2], [-1.5, -0.5, 0.5, 1.5], [2, 3, 3], below=4)
    return c


def grid(**kw):
    c = HeatGrid("Changes", **kw)
    c.set_data([[0.0, 1.0, -2.0], [None, 0.5, 0.0]], block_name=lambda r, c: f"rows {r}, columns {c}")
    return c


ALL = [bars, line, histogram, grid]


def shown(qtbot, make, w=420, h=280, **kw):
    c = make(**kw)
    qtbot.addWidget(c)
    c.resize(w, h)
    c.show()
    return c


def tab_into(qtbot, c):
    c.setFocus()
    qtbot.waitUntil(c.hasFocus)  # a new window first has to become the active one
    c.clearFocus()
    c.setFocus(Qt.TabFocusReason)
    qtbot.waitUntil(c.hasFocus)


def spot(c, i) -> QPoint:
    """A place on the screen that belongs to mark i."""
    g = c._geometry()
    return next(QPoint(x, y) for y in range(c.height()) for x in range(c.width()) if c._mark_at(g, x, y) == i)


# --------------------------------------------------------------------------------- axes
def test_ticks():
    assert nice_ticks(0, 4.2, 5) == [0, 1, 2, 3, 4, 5]
    assert nice_ticks(-0.03, 0.4, 5) == pytest.approx([-0.1, 0, 0.1, 0.2, 0.3, 0.4])
    assert nice_ticks(0, 0, 4)[0] == 0 and len(nice_ticks(0, 0, 4)) > 1
    assert log_ticks(20, 900, 9) == [20, 50, 100, 200, 500, 1000]
    assert log_ticks(20, 900, 3) == [10, 100, 1000]
    assert log_ticks(100, 100, 5) == [100, 200]
    assert tick_texts([0, 0.05, 0.1]) == ["0", "0.05", "0.10"]
    assert tick_texts([0, 500, 1000]) == ["0", "500", "1,000"]
    assert tick_texts([0, 5000, 10000]) == ["0", "5K", "10K"]
    assert tick_texts([0.5, 1, 2, 5]) == ["0.5", "1", "2", "5"]


@pytest.mark.parametrize("low,high", [(0, 1e-9), (-3e38, 3e38), (1, 1 + 1e-9), (24.1, 24.3), (1, 1e300)])
def test_ticks_always_cover_the_data(low, high):
    for most in (1, 3, 8):
        ticks = nice_ticks(low, high, most)
        assert ticks[0] <= low + abs(low) * 1e-9 and ticks[-1] >= high * (1 - 1e-9) and 2 <= len(ticks) <= most + 3
        if low > 0:
            ticks = log_ticks(low, high, most)
            assert ticks[0] <= low * (1 + 1e-9) and ticks[-1] >= high * (1 - 1e-9) and len(ticks) <= most + 3
        assert len(tick_texts(ticks)) == len(ticks)


# ------------------------------------------------------------------------- every chart
@pytest.mark.parametrize("make", ALL)
@pytest.mark.parametrize("which", ["dark", "light"])
@pytest.mark.parametrize("size", [9, 9 * 1.25, 9 * 1.5])
def test_paints_at_every_size_and_theme(qtbot, qapp, make, which, size):
    theme.apply(qapp, which)
    c = make(click_hint="Click to see more")
    qtbot.addWidget(c)
    font = QFont(c.font())
    font.setPointSizeF(size)
    c.setFont(font)
    assert c.minimumSizeHint().width() <= 280
    for w, h in ((280, c.minimumSizeHint().height()), (900, 500), (60, 40), (1, 1)):
        c.resize(w, h)
        for i in [None, *range(c.count())]:
            c._hover = i
            picture = c.grab().toImage()
        assert picture.width() >= w
        image = c.render(w, h, 1.5)
        assert (image.width(), image.height()) == (round(w * 1.5), round(h * 1.5))
    assert image.pixelColor(0, 0) == theme.color("surface")


@pytest.mark.parametrize("make", ALL)
def test_marks_differ_from_the_background(qtbot, make):
    c = make()
    qtbot.addWidget(c)
    image = c.render(400, 260, 1)
    colors = {image.pixelColor(x, y).name() for x in range(0, 400) for y in range(0, 260)}
    role = "accent" if make is not grid else "surface_alt"
    assert theme.color(role).name() in colors and theme.color("surface").name() in colors
    if make is not histogram:
        assert any(theme.color("danger").name() == name for name in colors)  # the cross of the broken value


@pytest.mark.parametrize("make", ALL)
def test_hover_click_and_leave(qtbot, make):
    c = shown(qtbot, make)
    for i in range(c.count()):
        at = spot(c, i)
        qtbot.mouseMove(c, at)
        assert c.active() == i
        with qtbot.waitSignal(c.clicked) as signal:
            qtbot.mouseClick(c, Qt.LeftButton, pos=at)
        assert signal.args == [i]
    with qtbot.assertNotEmitted(c.clicked):
        qtbot.mousePress(c, Qt.LeftButton, pos=spot(c, 0))
        qtbot.mouseRelease(c, Qt.LeftButton, pos=spot(c, c.count() - 1))  # changed their mind
        qtbot.mouseClick(c, Qt.LeftButton, pos=QPoint(1, 1))
    c.leaveEvent(None)
    c.clearFocus()
    assert c.active() is None


@pytest.mark.parametrize("make", ALL)
def test_keyboard_and_screen_reader(qtbot, make):
    c = shown(qtbot, make)
    tab_into(qtbot, c)
    assert c.active() == 0 and c.accessibleName() == c.title
    seen = [0]
    for _ in range(c.count()):  # one more than there are: stops at the end
        qtbot.keyClick(c, Qt.Key_Right)
        seen.append(c.active())
        assert c.accessibleDescription().startswith(c.tooltip_text(c.active()))
    assert seen == [*range(c.count()), c.count() - 1]
    qtbot.keyClick(c, Qt.Key_Home)
    assert c.active() == 0
    qtbot.keyClick(c, Qt.Key_Left)
    assert c.active() == 0
    qtbot.keyClick(c, Qt.Key_End)
    for key in (Qt.Key_Return, Qt.Key_Space):
        with qtbot.waitSignal(c.clicked) as signal:
            qtbot.keyClick(c, key)
        assert signal.args == [c.count() - 1]


@pytest.mark.parametrize("make", ALL)
def test_empty(qtbot, make):
    c = type(make())("Title", empty_text="Press Start.")
    qtbot.addWidget(c)
    c.resize(280, 200)
    c.show()
    c.setFocus()
    assert c.accessibleDescription() == "Press Start."
    before = c.render(280, 200, 1)
    assert len({before.pixelColor(x, y).name() for x in range(280) for y in range(30, 200)}) > 1  # the text is there
    qtbot.mouseMove(c, QPoint(100, 100))
    qtbot.mouseClick(c, Qt.LeftButton, pos=QPoint(100, 100))
    for key in (Qt.Key_Right, Qt.Key_Return, Qt.Key_Down):
        qtbot.keyClick(c, key)
    assert c.active() is None


def test_theme_switch_repaints(qtbot, qapp):
    theme.apply(qapp, "dark")
    c = shown(qtbot, bars)
    dark = c.grab().toImage().pixelColor(1, 1)
    theme.apply(qapp, "light")
    assert c.grab().toImage().pixelColor(1, 1) == theme.color("surface") != dark


def test_new_data_drops_a_selection_that_is_gone(qtbot):
    c = shown(qtbot, bars)
    qtbot.mouseClick(c, Qt.LeftButton, pos=spot(c, 3))
    qtbot.mouseMove(c, spot(c, 3))
    c.set_data(["0"], [1.0])
    assert c.active() is None
    c.grab()


# --------------------------------------------------------------------------- one by one
def test_exact_values_in_words():
    assert bars().tooltip_text(1) == "Layer 1; -0.5"
    assert bars().tooltip_text(2) == "Layer 2; broken (NaN or infinity)"
    assert line().tooltip_text(1) == "Strength 50%; Confusion: 900; Before: 20"
    assert line().tooltip_text(2) == "Strength 100%; broken (NaN or infinity); Before: 20"
    assert histogram().tooltip_text(0) == "-1.5 to -0.5; Edited: 1; Original: 2; even lower: 4"
    assert grid().tooltip_text(2) == "rows 0, columns 2; -2"
    assert "Highest: 1.5 at 0" in bars().summary() and "1 value is broken" in bars().summary()
    assert "From 20 at 0% to 900 at 50%" in line().summary()
    assert "Histogram of 12 numbers" in histogram().summary() and "Outside: 4 lower" in histogram().summary()
    assert "Furthest from 0: -2 at rows 0, columns 2" in grid().summary()


def test_bars_stand_on_zero(qtbot):
    c = shown(qtbot, bars)
    g = c._geometry()
    assert g.y(0) - g.y(1.5) == pytest.approx(3 * (g.y(-0.5) - g.y(0)))
    assert g.ticks[0] <= -0.5 and g.ticks[-1] >= 1.5


def test_line_axis_stays_put_while_points_arrive(qtbot):
    c = LineChart("Live")
    qtbot.addWidget(c)
    c.resize(400, 250)
    c.show()
    c.set_axes(x_range=(0, 10))
    c.add_point(0, 5.0)
    first = c._geometry().points[0].x()
    qtbot.mouseMove(c, spot(c, 0))
    qtbot.mousePress(c, Qt.LeftButton, pos=spot(c, 0))
    c.add_point(1, 6.0)
    assert c._geometry().points[0].x() == first and c.active() == 0
    with qtbot.waitSignal(c.clicked) as signal:  # a point that arrives in the middle of a click doesn't spoil it
        qtbot.mouseRelease(c, Qt.LeftButton, pos=spot(c, 0))
    assert signal.args == [0]
    c.add_point(2, NAN)
    assert c.ys == [5.0, 6.0, None]


def test_line_order_and_log(qtbot):
    c = shown(qtbot, LineChart)
    c.set_axes(log=True)
    c.set_data([3, 1, 2], [1000, 10, 100])
    tab_into(qtbot, c)
    order = [c.active()]
    for _ in range(2):
        qtbot.keyClick(c, Qt.Key_Right)
        order.append(c.active())
    assert order == [1, 2, 0]  # left to right, whatever the order they came in
    g = c._geometry()
    assert g.points[1].y() - g.points[2].y() == pytest.approx(g.points[2].y() - g.points[0].y())
    c.set_data([1, 2], [0.0, 5.0])  # 0 has no place on a log scale
    assert not c._geometry().log
    c.grab()


def test_histogram_cuts_a_bin_that_dwarfs_the_rest(qtbot):
    c = shown(qtbot, Histogram)
    c.set_data([10, 5000, 12], [0, 1, 2, 3])
    g = c._geometry()
    assert g.cut and g.ticks[-1] < 100
    assert c._height(g, 5000) < c._height(g, 12) < c._height(g, 10)
    c.grab()
    c.set_data([10, 20, 12], [0, 1, 2, 3])
    assert not c._geometry().cut


def test_grid_arrow_keys_and_limit(qtbot):
    c = shown(qtbot, grid)
    tab_into(qtbot, c)
    for key, to in ((Qt.Key_Up, 0), (Qt.Key_Right, 1), (Qt.Key_Down, 4), (Qt.Key_Down, 4), (Qt.Key_Up, 1)):
        qtbot.keyClick(c, key)
        assert c.active() == to
    assert c.limit == 2.0
    c.set_data([[0.0, 0.0]], limit=0)
    c.grab()
    assert "All of them are 0" in c.summary()


@pytest.mark.parametrize("values", [[0.0], [None], [None, None], [5.0], [-5.0, -1.0], [1e-300], [3e38, -3e38],
                                    [0.0] * 500])
def test_awkward_values(qtbot, values):
    n = len(values)
    charts = [BarChart(), LineChart(), LineChart(), HeatGrid()]
    charts[0].set_data([f"model.layers.{i}.mlp.up_proj.weight" for i in range(n)], values)
    charts[1].set_data(list(range(n)), values)
    charts[2].set_axes(log=True, reference=(1.0, "Before"))
    charts[2].set_data([1.0] * n, values)  # all at the same place
    charts[3].set_data([values])
    for c in charts:
        qtbot.addWidget(c)
        c.resize(280, 180)
        for i in (0, n - 1):
            c._hover = i
            c.grab()


def test_all_zero_histogram_and_wrong_lengths(qtbot):
    c = shown(qtbot, Histogram)
    c.set_data([0, 0], [0, 1, 2])
    c.grab()
    assert "without any numbers" in c.summary()
    for call in (lambda: c.set_data([1], [0]), lambda: c.set_data([1], [0, 1], [1, 2]),
                 lambda: BarChart().set_data(["a"], []), lambda: LineChart().set_data([1], []),
                 lambda: HeatGrid().set_data([[1], [1, 2]])):
        with pytest.raises(ValueError):
            call()


def test_stats_and_diffs_fit_the_charts(qtbot, store, names):
    """The results of the analysis go straight in."""
    from weightpad.diff import difference_blocks
    from weightpad.stats import tensor_stats

    store.push({"op": "prune", "targets": [names["mlp"]], "fraction": 0.4})
    now, then = tensor_stats(store, names["mlp"]), tensor_stats(store, names["mlp"], original=True)
    c = shown(qtbot, Histogram)
    c.set_data(now.histogram, now.edges, then.histogram, now.below, now.above)
    c.grab()
    blocks = difference_blocks(store, names["mlp"], 16, 16)
    c = shown(qtbot, HeatGrid)
    c.set_data(blocks.values, blocks.largest)
    assert c.count() == 256 and math.isfinite(c.limit)
    c.grab()
