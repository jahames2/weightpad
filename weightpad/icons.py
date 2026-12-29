# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Theme-aware icons.

All icons are original artwork drawn for WeightPad (see NOTICE). They live in
``weightpad/icons/<name>.svg`` as 24x24, single-colour line drawings that use
``currentColor``; at runtime that colour is replaced with a theme role colour.

API:
    icon(name, role="text") -> QIcon   # monochrome SVG tinted with theme colour `role`
    app_icon() -> QIcon                # full-colour application icon
    ICON_NAMES: tuple[str, ...]        # every available icon name

``icon()`` and ``app_icon()`` need a running ``QGuiApplication`` (pixmaps cannot be
created without one); importing this module does not. Icons are cached per
(name, role, theme) and the cache is dropped whenever the theme changes, so call
``icon()`` again after a theme switch (connect to ``theme.bus.changed``) to re-tint.
The returned QIcon has a Normal mode in ``role`` colour and a Disabled mode in the
``muted`` colour.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from . import theme

ICON_NAMES = (
    "open", "folder", "save", "load", "undo", "redo", "tools", "compare", "export", "heart", "help", "ladder",
    "search", "close", "model", "revert", "heatmap", "fit", "copy", "stop", "send", "sun", "moon",
    "info", "warning", "error", "chevron-down", "arrow-down", "layers", "tensor", "sparkle", "settings",
    "trash", "check", "plus", "minus", "chart", "diff", "robot", "shield", "play", "blind", "map", "report",
    "target", "regenerate", "edit", "prompt", "kofi", "arrow-up", "gauge", "health", "highlight",
    "checks", "blend", "markers", "picture",
)

ICON_DIR = Path(__file__).resolve().parent / "icons"
SIZES = (16, 20, 24, 32, 48)
APP_SIZES = (16, 24, 32, 48, 64, 128, 256)
_RATIOS = (1, 2)

_cache: dict[tuple[str, str, str], QIcon] = {}
_app_icon: QIcon | None = None
_svg_text: dict[str, str] = {}


def _read(name: str) -> str:
    if name not in _svg_text:
        _svg_text[name] = (ICON_DIR / f"{name}.svg").read_text(encoding="utf-8")
    return _svg_text[name]


def _render(svg: str, size: int, ratio: int) -> QPixmap:
    """Render SVG text to a transparent pixmap of ``size`` logical px at ``ratio``x."""
    px = size * ratio
    img = QImage(px, px, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(p)
    p.end()
    pm = QPixmap.fromImage(img)
    pm.setDevicePixelRatio(ratio)
    return pm


def icon(name: str, role: str = "text") -> QIcon:
    """Return the monochrome icon ``name`` tinted with theme colour ``role``."""
    if name not in ICON_NAMES:
        raise KeyError(f"unknown icon {name!r}; available: {', '.join(ICON_NAMES)}")
    key = (name, role, theme.name())
    cached = _cache.get(key)
    if cached is not None:
        return cached
    svg = _read(name)
    normal = svg.replace("currentColor", theme.hex_(role))
    muted = svg.replace("currentColor", theme.hex_("muted"))
    ic = QIcon()
    for size in SIZES:
        for ratio in _RATIOS:
            ic.addPixmap(_render(normal, size, ratio), QIcon.Mode.Normal)
            ic.addPixmap(_render(muted, size, ratio), QIcon.Mode.Disabled)
    _cache[key] = ic
    return ic


def app_icon() -> QIcon:
    """Full-colour application icon (not theme dependent)."""
    global _app_icon
    if _app_icon is None:
        svg = (ICON_DIR / "app.svg").read_text(encoding="utf-8")
        ic = QIcon()
        for size in APP_SIZES:
            for ratio in _RATIOS:
                ic.addPixmap(_render(svg, size, ratio))
        _app_icon = ic
    return _app_icon


def clear_cache(_theme_name: str = "") -> None:
    _cache.clear()


theme.bus.changed.connect(clear_cache)
