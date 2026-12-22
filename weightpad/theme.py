# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Every colour, size and style rule in WeightPad lives here.

Widgets never hard-code colours. They ask for a semantic role (``color("edited")``),
use ``heat_color(x)`` for the heatmap, or rely on the generated stylesheet, which they
can target with the dynamic ``role`` property, for example::

    label.setProperty("role", "muted")      # dimmer text
    button.setProperty("role", "primary")   # filled accent button

To react to a theme switch, connect to ``bus.changed`` (emits the theme name).
"""
from __future__ import annotations

from contextlib import contextmanager

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QFontMetrics, QGuiApplication, QPalette

# ----------------------------------------------------------------------------- palettes
# Heatmap uses blue <-> orange, which stays distinguishable for the common forms of
# colour blindness (unlike red <-> green). "edited" is purple, which nothing else is, and is always paired with a
# non-colour marker (a corner mark) so it never relies on colour alone.
PALETTES: dict[str, dict[str, str]] = {
    "dark": {
        "bg": "#121218",          # window background
        "surface": "#1a1a24",     # panels, inputs, table cells
        "surface_alt": "#22222f", # headers, hover, alternate areas
        "raised": "#2a2a3a",      # chips, bubbles, menus
        "border": "#34344a",
        "text": "#e6e6f0",
        "muted": "#a0a0b4",       # secondary text (>= 4.5:1 on bg and surface)
        "brand": "#f08c3a",       # WeightPad's orange: the one main button of a screen
        "brand_text": "#1a1108",
        "accent": "#6cacf0",      # WeightPad's blue: what is chosen, and where the keyboard is
        "accent_text": "#121218", # text on an accent fill
        "selection": "#203853",   # dark enough for muted text on a selected row
        "marked": "#3c3c4e",      # selected cells of the table, where blue already means negative
        "edited": "#d29be8",
        "zero": "#9696aa",        # numbers that are exactly 0
        "you": "#87afd7",
        "ai": "#8fd0c8",
        "original": "#e0b070",    # accent for the "original model" side of compare
        "positive": "#f08c3a",    # heatmap: positive numbers (orange)
        "negative": "#4a90e2",    # heatmap: negative numbers (blue)
        "danger": "#f07070",
        "success": "#7fd18b",
        "warning": "#e8c060",
        "heart": "#f29ab8",       # the heart button and everything about donations
        "overlay": "#000000",     # welcome overlay scrim (alpha applied in code)
    },
    "light": {
        "bg": "#f4f4f8",
        "surface": "#ffffff",
        "surface_alt": "#ebebf2",
        "raised": "#e4e4ee",
        "border": "#c9c9d8",
        "text": "#1c1c28",
        "muted": "#55556a",
        "brand": "#f08c3a",
        "brand_text": "#1a1108",
        "accent": "#1f5fae",
        "accent_text": "#ffffff",
        "selection": "#cfe1f8",
        "marked": "#d8d8e2",
        "edited": "#8a2fae",
        "zero": "#5a5a6e",
        "you": "#2f5f9a",
        "ai": "#176a60",
        "original": "#854d00",
        "positive": "#e07020",
        "negative": "#2f6fd0",
        "danger": "#c02828",
        "success": "#21672c",
        "warning": "#705400",
        "heart": "#a82a5c",
        "overlay": "#000000",
    },
}

THEME_CHOICES = [("system", "Match system"), ("dark", "Dark"), ("light", "Light")]

# sizes (logical pixels; Qt scales them on HiDPI)
RADIUS = 6
SPACING = 8
CELL_HEIGHT = 22
CELL_WIDTH = 82
HEATMAP_MAX_ALPHA = 140  # 0-255, strength of the strongest heatmap tint (normal text stays >= 4.5:1 on it)
SELECTION_ALPHA = 140    # selected cells: see-through, so the heatmap stays visible underneath
EDITED_TEXT_MAX = 0.5    # "edited" coloured text is readable on tints up to this share of the strongest one


class _Bus(QObject):
    changed = Signal(str)


bus = _Bus()
_current = "dark"
_choice = "dark"             # what the user picked, which may be "system"
_system_dark: bool | None = None  # what the desktop looked like before we changed the palette


# ---------------------------------------------------------------------------- queries
def name() -> str:
    return _current


@contextmanager
def painting_in(theme: str):
    """Paint something in "dark" or "light" colours, such as a picture for a file. Open windows keep theirs."""
    global _current
    before, _current = _current, theme
    try:
        yield
    finally:
        _current = before


def palette(theme: str | None = None) -> dict[str, str]:
    return PALETTES[theme or _current]


def color(role: str, alpha: int | None = None) -> QColor:
    c = QColor(palette()[role])
    if alpha is not None:
        c.setAlpha(alpha)
    return c


def hex_(role: str) -> str:
    return palette()[role]


def heat_color(x: float) -> QColor | None:
    """x in [-1, 1] -> tinted background, or None for exactly 0."""
    if x == 0:
        return None
    x = max(-1.0, min(1.0, x))
    c = color("positive" if x > 0 else "negative")
    c.setAlpha(int(abs(x) * HEATMAP_MAX_ALPHA))
    return c


def mono_font(point_size: float | None = None) -> QFont:
    """The desktop's fixed-width font, as large as the rest of the text unless a size is given."""
    f = QFontDatabase.systemFont(QFontDatabase.FixedFont)
    size = point_size or QGuiApplication.font().pointSizeF()
    if size > 0:
        f.setPointSizeF(size)
    return f


def chars(n: float) -> int:
    """The width of about `n` letters of ordinary text, so that layouts grow with the user's font size."""
    return round(n * letter_width(QFontMetrics(QGuiApplication.font())))


def letter_width(metrics: QFontMetrics) -> float:
    """The width of a letter with some room to spare. averageCharWidth() is what the font says about itself, and
    fonts count differently: DejaVu Sans claims to be narrower than Noto Sans, but its text is wider."""
    return metrics.horizontalAdvance("abcdefghijklmnopqrstuvwxyz") / 26 * 1.1


def line_height() -> int:
    """The height of one line of ordinary text."""
    return QFontMetrics(QGuiApplication.font()).height()


def icon_size() -> int:
    """How large icons beside ordinary text are: they grow with the user's font size."""
    return max(16, round(line_height() * 0.88))


def system_prefers_dark() -> bool:
    app = QGuiApplication.instance()
    if app is not None:
        try:
            scheme = app.styleHints().colorScheme()
            if scheme == Qt.ColorScheme.Dark:
                return True
            if scheme == Qt.ColorScheme.Light:
                return False
        except AttributeError:
            pass
        if _system_dark is not None:  # by now app.palette() is our own
            return _system_dark
        return app.palette().color(QPalette.Window).lightness() < 128
    return True


def resolve(choice: str) -> str:
    """'system' | 'dark' | 'light' -> 'dark' | 'light'."""
    if choice in PALETTES:
        return choice
    return "dark" if system_prefers_dark() else "light"


# ------------------------------------------------------------------------- contrast
def _lum(c: QColor) -> float:
    def ch(v):
        v /= 255
        return v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4
    return 0.2126 * ch(c.red()) + 0.7152 * ch(c.green()) + 0.0722 * ch(c.blue())


def contrast(a: str | QColor, b: str | QColor) -> float:
    """WCAG contrast ratio between two colours (1..21)."""
    la, lb = _lum(QColor(a)), _lum(QColor(b))
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


# --------------------------------------------------------------------- stylesheet
def _qss_icons(theme: str) -> dict[str, str]:
    """Write theme-tinted SVGs for Qt stylesheets (which can't tint images). Returns url("...") texts by name."""
    from pathlib import Path

    from . import system

    icons = Path(__file__).resolve().parent / "icons"
    chevron, tick = (icons / "chevron-down.svg").read_text("utf-8"), (icons / "check.svg").read_text("utf-8")
    tick = tick.replace('stroke-width="1.75"', 'stroke-width="3.5"')  # it is drawn very small
    base = system.cache_dir() / "qss"
    base.mkdir(parents=True, exist_ok=True)
    out = {}
    for key, src, role in (("down", chevron, "muted"), ("down-off", chevron, "border"),
                           ("tick", tick, "accent_text"), ("tick-off", tick, "muted"), ("tick-menu", tick, "text")):
        text = src.replace("currentColor", PALETTES[theme][role])
        for name, svg in ((key, text), (key.replace("down", "up"), text.replace('d="M6 9l6 6 6-6"',
                                                                               'd="M6 15l6-6 6 6"'))):
            f = base / f"{theme}-{name}.svg"
            if not f.exists() or f.read_text("utf-8") != svg:
                f.write_text(svg, "utf-8")
            out[name] = f'url("{f.as_posix()}")'
    return out


def _heading_points() -> float:
    app = QGuiApplication.instance()
    size = app.font().pointSizeF() if app is not None else -1
    return round(1.5 * (size if size > 0 else 10), 1)


def stylesheet(theme: str | None = None) -> str:
    p = palette(theme)
    r = RADIUS
    small = icon_size()
    box, pill = small - 2, (line_height() + 4) // 2  # tick boxes, and round ends for the buttons called chips
    ic = _qss_icons(theme or _current)
    return f"""
* {{ outline: none; }}
QWidget {{ background: {p['bg']}; color: {p['text']}; selection-background-color: {p['selection']};
          selection-color: {p['text']}; }}
QMainWindow::separator {{ background: {p['border']}; width: 1px; height: 1px; }}
QToolTip {{ background: {p['raised']}; color: {p['text']}; border: 1px solid {p['border']}; padding: 4px 6px; }}

QLabel[role="muted"], QCheckBox[role="muted"] {{ color: {p['muted']}; }}
QLabel[role="title"] {{ font-weight: 600; }}
QLabel[role="heading"] {{ font-size: {_heading_points()}pt; font-weight: 600; }}
QLabel[role="chip"] {{ background: {p['raised']}; color: {p['muted']}; border-radius: {r}px; padding: 1px 6px; }}
QLabel[role="edited"] {{ color: {p['edited']}; font-weight: 600; }}
QLabel[role="note"] {{ background: {p['raised']}; color: {p['text']}; border: 1px solid {p['danger']};
    border-radius: {r - 2}px; padding: 4px 8px; }}
QLabel[role="danger"] {{ color: {p['danger']}; }}
QLabel[role="success"] {{ color: {p['success']}; }}
QLabel[role="warning"] {{ color: {p['warning']}; }}
QLabel[role="heart"] {{ color: {p['heart']}; }}
QFrame[role="dropzone"] {{ background: {p['surface_alt']}; border: 2px dashed {p['border']}; border-radius: {r + 4}px; }}
QFrame[role="dropzone"][active="true"] {{ border-color: {p['accent']}; background: {p['selection']}; }}
QFrame[role="dropzone"] QLabel {{ background: transparent; }}

QFrame[role="card"] {{ background: {p['surface']}; border: 1px solid {p['border']}; border-radius: {r + 2}px; }}
QFrame[role="card"] QLabel, QFrame[role="card"] QCheckBox {{ background: transparent; }}
QFrame[role="card"] QLabel[role="chip"] {{ background: {p['raised']}; }}
QFrame[role="card"] QLabel[role="tile"] {{ background: {p['raised']}; border-radius: {r + 2}px; }}
QWidget[role="clear"] {{ background: transparent; }}
QSlider, QRadioButton {{ background: transparent; }}
QFrame[role="strip"] {{ background: {p['surface_alt']}; border: none; border-radius: {r}px; }}
QFrame[role="strip"] QLabel {{ background: transparent; }}

QMenuBar {{ background: {p['bg']}; border-bottom: 1px solid {p['border']}; }}
QMenuBar::item {{ padding: 4px 10px; background: transparent; }}
QMenuBar::item:selected {{ background: {p['surface_alt']}; border-radius: {r}px; }}
QMenu {{ background: {p['raised']}; border: 1px solid {p['border']}; padding: 4px; }}
QMenu::item {{ padding: 5px 22px 5px 10px; border-radius: {r - 2}px; background: transparent; }}
QMenu::item:selected {{ background: {p['selection']}; }}
QMenu::item:disabled {{ color: {p['muted']}; }}
QMenu::indicator {{ width: {box}px; height: {box}px; left: 6px; border: 1px solid {p['muted']}; border-radius: 3px; }}
QMenu::icon {{ left: 6px; }}
QMenu::indicator:checked {{ image: {ic['tick-menu']}; }}
QMenu::indicator:exclusive {{ border-radius: {box // 2}px; }}
QMenu::separator {{ height: 1px; background: {p['border']}; margin: 4px 6px; }}

QToolBar {{ background: {p['bg']}; border: none; border-bottom: 1px solid {p['border']}; padding: 4px 8px; spacing: 2px; }}
QToolBar::separator {{ background: {p['border']}; width: 1px; margin: 8px 8px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: {r}px; padding: 4px 6px; }}
QToolButton:hover {{ background: {p['surface_alt']}; border-color: {p['border']}; }}
QToolButton:pressed, QToolButton:checked {{ background: {p['selection']}; }}
QToolButton:focus {{ border-color: {p['accent']}; }}
QToolButton:disabled {{ color: {p['muted']}; }}
QToolButton[popupMode="1"] {{ padding-right: 20px; }}
QToolButton::menu-button {{ border: none; border-radius: {r}px; width: 18px; }}
QToolButton::menu-button:hover {{ background: {p['selection']}; }}
QToolButton::menu-arrow {{ image: {ic['down']}; width: 10px; height: 10px; }}
QToolButton[role="support"] {{ color: {p['heart']}; }}
QToolButton[role="support"]:hover {{ border-color: {p['heart']}; }}
QToolButton[role="search"] {{ background: {p['surface']}; border-color: {p['border']}; color: {p['muted']}; }}
QToolButton[role="search"]:hover {{ color: {p['text']}; }}
QToolButton[role="search"]:hover, QToolButton[role="search"]:focus {{ border-color: {p['accent']}; }}

QPushButton, QToolButton, QMenu {{ icon-size: {small}px; }}
QPushButton {{ background: {p['raised']}; border: 1px solid {p['border']}; border-radius: {r}px; padding: 5px 14px; }}
QPushButton:hover {{ border-color: {p['accent']}; }}
QPushButton:pressed {{ background: {p['selection']}; }}
QPushButton:focus {{ border: 2px solid {p['accent']}; padding: 4px 13px; }}
QPushButton:disabled {{ color: {p['muted']}; background: {p['surface']}; }}
QPushButton[role="primary"] {{ background: {p['brand']}; color: {p['brand_text']}; border-color: {p['brand']}; font-weight: 600; }}
QPushButton[role="primary"]:focus {{ border-color: {p['text']}; }}
QPushButton[role="primary"]:disabled {{ background: {p['raised']}; color: {p['muted']}; border-color: {p['border']}; }}
QPushButton[role="chip"] {{ background: {p['surface_alt']}; border-radius: {pill}px; padding: 2px 10px; }}
QPushButton[role="chip"]:checked {{ background: {p['selection']}; border-color: {p['accent']}; }}
QPushButton[role="chip"]:focus {{ border: 2px solid {p['accent']}; padding: 1px 9px; }}
QPushButton[role="flat"] {{ background: transparent; border: 1px solid transparent; color: {p['muted']}; padding: 1px 5px; }}
QPushButton[role="flat"]:hover {{ color: {p['text']}; }}
QPushButton[role="flat"]:checked {{ color: {p['text']}; background: {p['selection']}; }}
QPushButton[role="flat"]:focus {{ border-color: {p['accent']}; }}
QPushButton::menu-indicator {{ image: {ic['down']}; width: 10px; height: 10px; subcontrol-origin: padding;
    subcontrol-position: center right; right: 6px; }}
QPushButton[role="menu"] {{ padding: 3px 22px 3px 10px; }}
QPushButton[role="menu"]:focus {{ padding: 2px 21px 2px 9px; }}

QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser, QSpinBox, QDoubleSpinBox, QComboBox {{
    background: {p['surface']}; border: 1px solid {p['border']}; border-radius: {r}px; padding: 4px 6px; }}
QLineEdit:focus, QPlainTextEdit:focus, QTextEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus {{
    border-color: {p['accent']}; }}
QAbstractSpinBox {{ padding-right: 18px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ subcontrol-origin: border; width: 16px;
    border: none; background: transparent; margin-right: 2px; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{ background: {p['surface_alt']}; border-radius: 3px; }}
QAbstractSpinBox::up-arrow {{ image: {ic['up']}; width: 10px; height: 10px; }}
QAbstractSpinBox::down-arrow {{ image: {ic['down']}; width: 10px; height: 10px; }}
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off {{ image: {ic['up-off']}; }}
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off {{ image: {ic['down-off']}; }}
QComboBox {{ padding-right: 22px; }}
QComboBox::drop-down {{ subcontrol-origin: padding; subcontrol-position: center right; width: 20px; border: none; }}
QComboBox::down-arrow {{ image: {ic['down']}; width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{ background: {p['raised']}; border: 1px solid {p['border']}; selection-background-color: {p['selection']}; }}

QCheckBox {{ spacing: 8px; background: transparent; }}
QCheckBox::indicator {{ width: {box}px; height: {box}px; border: 1px solid {p['muted']}; border-radius: 3px; background: {p['surface']}; }}
QCheckBox::indicator:checked {{ background: {p['accent']}; border-color: {p['accent']}; image: {ic['tick']}; }}
QCheckBox::indicator:checked:disabled {{ background: {p['raised']}; border-color: {p['border']}; image: {ic['tick-off']}; }}
QCheckBox::indicator:focus, QRadioButton::indicator:focus {{ border: 2px solid {p['accent']}; }}
QCheckBox::indicator:checked:focus {{ border-color: {p['text']}; }}
QRadioButton {{ spacing: 8px; }}
QRadioButton::indicator {{ width: {box}px; height: {box}px; border: 1px solid {p['muted']}; border-radius: {box // 2 + 1}px; background: {p['surface']}; }}
QRadioButton::indicator:checked {{ border: 1px solid {p['accent']}; background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5, stop:0 {p['accent']}, stop:0.55 {p['accent']}, stop:0.65 {p['surface']}, stop:1 {p['surface']}); }}
QRadioButton::indicator:disabled {{ border-color: {p['border']}; }}
QCheckBox:disabled {{ color: {p['muted']}; }}

QSlider::groove:horizontal {{ height: 4px; background: {p['raised']}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {p['accent']}; border-radius: 2px; }}
QSlider::handle:horizontal {{ background: {p['text']}; width: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:focus {{ background: {p['accent']}; border: 2px solid {p['text']}; width: 10px; }}

QTreeView, QListView, QListWidget, QTableView {{ background: {p['surface']}; alternate-background-color: {p['surface_alt']};
    border: 1px solid {p['border']}; border-radius: {r}px; }}
QTreeView:focus, QListView:focus, QListWidget:focus, QTableView:focus {{ border-color: {p['accent']}; }}
QListView[role="plain"] {{ background: transparent; border: none; }}
QTreeView::item, QListWidget::item {{ padding: 2px 0; border: 1px solid transparent; }}
QTreeView::item:hover, QListWidget::item:hover {{ background: {p['surface_alt']}; }}
QTreeView::item:selected, QListWidget::item:selected {{ background: {p['selection']}; color: {p['text']}; }}
QTreeView::item:focus, QListWidget::item:focus {{ border-color: {p['accent']}; }}
QTableView {{ gridline-color: {p['border']}; }}
QHeaderView {{ background: {p['surface_alt']}; border: none; }}
QHeaderView::section {{ background: {p['surface_alt']}; color: {p['muted']}; border: none;
    border-right: 1px solid {p['border']}; border-bottom: 1px solid {p['border']}; padding: 2px 6px; }}
QTableCornerButton::section {{ background: {p['surface_alt']}; border: none; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {p['border']}; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {p['muted']}; border: 1px solid transparent; border-radius: {r}px;
    padding: 5px 12px; margin: 2px; }}
QTabBar::tab:hover {{ background: {p['surface_alt']}; }}
QTabBar::tab:selected {{ background: {p['selection']}; color: {p['text']}; }}
QTabBar::tab:selected:focus {{ border-color: {p['accent']}; }}

QDockWidget {{ titlebar-close-icon: none; }}
QStatusBar {{ background: {p['bg']}; border-top: 1px solid {p['border']}; color: {p['muted']}; }}
QStatusBar::item {{ border: none; }}
QStatusBar QLabel {{ color: {p['muted']}; background: transparent; }}
QProgressBar {{ background: {p['raised']}; border: none; border-radius: 3px; min-height: 6px; max-height: 6px; }}
QProgressBar::chunk {{ background: {p['accent']}; border-radius: 3px; }}
QSplitter::handle {{ background: {p['bg']}; }}
QSplitter::handle:hover {{ background: {p['border']}; }}
QScrollArea {{ border: none; background: transparent; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {p['border']}; border-radius: 3px; min-height: 24px; min-width: 24px; margin: 2px; }}
QScrollBar::handle:hover {{ background: {p['muted']}; }}
QAbstractScrollArea::corner {{ background: transparent; border: none; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}

QDialog {{ background: {p['bg']}; }}
QGroupBox {{ border: 1px solid {p['border']}; border-radius: {r + 2}px; margin-top: 14px; padding: 10px 8px 8px 8px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {p['muted']}; font-weight: 600; }}
"""


def qpalette(theme: str | None = None) -> QPalette:
    """A QPalette matching the theme, for widgets the stylesheet doesn't fully cover."""
    p = palette(theme)
    pal = QPalette()
    for role, key in ((QPalette.Window, "bg"), (QPalette.Base, "surface"), (QPalette.AlternateBase, "surface_alt"),
                      (QPalette.Text, "text"), (QPalette.WindowText, "text"), (QPalette.Button, "raised"),
                      (QPalette.ButtonText, "text"), (QPalette.Highlight, "selection"),
                      (QPalette.HighlightedText, "text"), (QPalette.ToolTipBase, "raised"),
                      (QPalette.ToolTipText, "text"), (QPalette.PlaceholderText, "muted"),
                      (QPalette.Link, "accent"), (QPalette.BrightText, "danger")):
        pal.setColor(role, QColor(p[key]))
    for role in (QPalette.Text, QPalette.WindowText, QPalette.ButtonText):
        pal.setColor(QPalette.Disabled, role, QColor(p["muted"]))
    return pal


def apply(app, choice: str = "system") -> str:
    """Apply 'system' | 'dark' | 'light' to the whole app. Returns the resolved theme."""
    global _current, _choice, _system_dark
    if _system_dark is None:  # first call: the palette is still the desktop's own
        _system_dark = system_prefers_dark()
        app.styleHints().colorSchemeChanged.connect(_system_changed)
    resolved = resolve(choice)
    _current, _choice = resolved, choice
    app.setStyle("Fusion")  # consistent base across desktops; the stylesheet does the rest
    app.setPalette(qpalette(resolved))
    app.setStyleSheet(stylesheet(resolved))
    bus.changed.emit(resolved)
    return resolved


def _system_changed(_scheme):
    """The desktop switched between light and dark: follow it if that is what the user chose."""
    app = QGuiApplication.instance()
    if app is not None and _choice == "system" and resolve("system") != _current:
        apply(app, "system")


def repolish(widget):
    """Call after changing a widget's dynamic 'role' property at runtime."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)
