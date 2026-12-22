# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Text must stay readable (at least 4.5:1) on every background it is really drawn on, in both themes."""
import re

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QCheckBox, QPushButton

from weightpad import theme

THEMES = ["dark", "light"]


def over(below, role, alpha, p):
    """`role` painted see-through on top of `below`."""
    a, b, c = alpha / 255, QColor(below), QColor(p[role])
    return QColor(*(round(x * (1 - a) + y * a) for x, y in zip(b.getRgb()[:3], c.getRgb()[:3])))


def cell(p, tint=None, share=0.0, selected=False):
    """Background of a grid cell with a heatmap tint of `share` of the strongest one."""
    c = QColor(p["surface"])
    if tint:
        c = over(c, tint, share * theme.HEATMAP_MAX_ALPHA, p)
    return over(c, "selection", theme.SELECTION_ALPHA, p) if selected else c


@pytest.mark.parametrize("name", THEMES)
@pytest.mark.parametrize("selected", [False, True])
def test_numbers_on_cells(name, selected):
    p = theme.PALETTES[name]
    for tint in ("positive", "negative"):
        for step in range(0, 11):
            share = step / 10
            assert theme.contrast(p["text"], cell(p, tint, share, selected)) >= 4.5, (tint, share)
            if share <= theme.EDITED_TEXT_MAX:
                assert theme.contrast(p["edited"], cell(p, tint, share, selected)) >= 4.5, (tint, share)
    assert theme.contrast(p["zero"], cell(p, selected=selected)) >= 4.5


@pytest.mark.parametrize("name", THEMES)
def test_text_on_selected_rows_and_bubbles(name):
    p = theme.PALETTES[name]
    for role in ("text", "muted", "edited"):
        assert theme.contrast(p[role], p["selection"]) >= 4.5, role


@pytest.mark.parametrize("name", THEMES)
def test_marks_and_focus_rings_stand_out(name):
    p = theme.PALETTES[name]
    for bg in ("bg", "surface", "surface_alt", "raised", "selection"):
        assert theme.contrast(p["accent"], p[bg]) >= 3, bg
    assert theme.contrast(p["edited"], cell(p)) >= 3
    assert theme.contrast(p["muted"], p["surface"]) >= 3  # outline of an empty checkbox


@pytest.mark.parametrize("name", THEMES)
def test_everything_the_keyboard_reaches_shows_focus(qapp, name):
    css = theme.stylesheet(name)
    for what in ("QPushButton:focus", 'QPushButton[role="chip"]:focus', 'QPushButton[role="primary"]:focus',
                 'QPushButton[role="flat"]:focus', "QToolButton:focus", "QTreeView:focus", "QTreeView::item:focus",
                 "QSlider::handle:horizontal:focus", "QCheckBox::indicator:focus", "QTabBar::tab:selected:focus"):
        assert re.search(re.escape(what) + r"[^{]*{[^}]*(border|background)", css), what


def pixels(widget):
    image = widget.grab().toImage()
    return [image.pixelColor(x, y).name() for x in range(image.width()) for y in range(image.height())]


@pytest.mark.parametrize("name", THEMES)
def test_ticked_checkbox_shows_a_tick(qtbot, qapp, name):
    try:
        theme.apply(qapp, name)
        box = QCheckBox()
        qtbot.addWidget(box)
        box.setChecked(True)
        box.show()
        seen = pixels(box)
        assert theme.hex_("accent") in seen and theme.hex_("accent_text") in seen
    finally:
        theme.apply(qapp, "dark")


def test_focused_button_looks_different(qtbot, qapp):
    theme.apply(qapp, "dark")
    b = QPushButton("OK")
    qtbot.addWidget(b)
    b.show()
    b.activateWindow()
    b.clearFocus()
    before = pixels(b)
    size = b.sizeHint()
    b.setFocus()
    qtbot.waitUntil(b.hasFocus)
    after = pixels(b)
    assert after.count(theme.hex_("accent")) > before.count(theme.hex_("accent")) + 20
    assert b.sizeHint() == size  # the ring must not make things jump


def test_match_system_follows_the_desktop(qapp, monkeypatch):
    dark = {"on": True}
    monkeypatch.setattr(theme, "system_prefers_dark", lambda: dark["on"])
    hints = qapp.styleHints()
    try:
        theme.apply(qapp, "system")
        assert theme.name() == "dark"
        dark["on"] = False
        hints.colorSchemeChanged.emit(Qt.ColorScheme.Light)
        assert theme.name() == "light"
        theme.apply(qapp, "dark")
        hints.colorSchemeChanged.emit(Qt.ColorScheme.Light)
        assert theme.name() == "dark"  # an explicit choice is never overruled
    finally:
        theme.apply(qapp, "dark")


def test_unknown_system_scheme_uses_the_desktops_own_palette(qapp, monkeypatch):
    """After we set our palette, the app palette no longer says what the desktop looks like."""
    class App:
        @staticmethod
        def instance():
            return App

        class styleHints:
            def colorScheme(self):
                return Qt.ColorScheme.Unknown

        @staticmethod
        def palette():
            return theme.qpalette("light")

    monkeypatch.setattr(theme, "QGuiApplication", App)
    monkeypatch.setattr(theme, "_system_dark", True)
    assert theme.system_prefers_dark()


@pytest.mark.parametrize("look", ["dark", "light"])
def test_heart_colour_is_easy_to_see(qapp, look):
    with theme.painting_in(look):
        for ground in ("bg", "surface"):
            assert theme.contrast(theme.color("heart"), theme.color(ground)) >= 4.5


def test_painting_in_other_colours_tells_no_window(qapp):
    theme.apply(qapp, "dark")
    told = []
    theme.bus.changed.connect(told.append)
    try:
        dark = theme.hex_("surface")
        with pytest.raises(ZeroDivisionError), theme.painting_in("light"):
            assert theme.name() == "light" and theme.hex_("surface") != dark
            1 / 0
        assert theme.name() == "dark" and theme.hex_("surface") == dark and told == []
    finally:
        theme.bus.changed.disconnect(told.append)
