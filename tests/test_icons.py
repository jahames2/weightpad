# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
from PySide6.QtGui import QIcon, QImage

from weightpad import icons, theme

ROOT = Path(__file__).resolve().parents[1]
ICON_DIR = ROOT / "weightpad" / "icons"


def _strongest_pixel(pixmap):
    img = pixmap.toImage().convertToFormat(QImage.Format.Format_ARGB32)
    best = None
    for y in range(img.height()):
        for x in range(img.width()):
            c = img.pixelColor(x, y)
            if best is None or c.alpha() > best.alpha():
                best = c
    assert best is not None and best.alpha() > 200
    return best


def _close(c, hexcolor, tol=6):
    from PySide6.QtGui import QColor
    t = QColor(hexcolor)
    return max(abs(c.red() - t.red()), abs(c.green() - t.green()), abs(c.blue() - t.blue())) <= tol


@pytest.mark.parametrize("name", icons.ICON_NAMES)
def test_svg_files(name):
    f = ICON_DIR / f"{name}.svg"
    assert f.is_file()
    root = ET.parse(f).getroot()
    assert root.get("viewBox") == "0 0 24 24"
    assert "currentColor" in f.read_text()


def test_every_drawing_is_listed_and_in_the_same_style():
    files = {f.stem: f.read_text() for f in ICON_DIR.glob("*.svg")}
    assert set(files) - {"app"} == set(icons.ICON_NAMES)
    assert len(set(icons.ICON_NAMES)) == len(icons.ICON_NAMES)
    header = files["open"].splitlines()[0]
    assert [n for n, text in files.items() if n != "app" and text.splitlines()[0] != header] == []


def test_icons_for_the_new_panels_exist():
    assert {"chart", "layers", "diff", "robot", "shield", "play", "blind", "map", "report", "target",
            "regenerate", "edit", "prompt", "ladder", "health"} <= set(icons.ICON_NAMES)


@pytest.mark.parametrize("name", icons.ICON_NAMES)
def test_drawing_stays_inside_its_box(qapp, name):
    """A line that runs over the edge would be cut off."""
    img = icons.icon(name).pixmap(48, 48).toImage()
    w, h = img.width(), img.height()
    edge = [(x, y) for x in range(w) for y in (0, h - 1)] + [(x, y) for y in range(h) for x in (0, w - 1)]
    assert all(img.pixelColor(x, y).alpha() == 0 for x, y in edge)


@pytest.mark.parametrize("name", icons.ICON_NAMES)
def test_icon_pixmaps(qapp, name):
    ic = icons.icon(name)
    assert not ic.isNull()
    for s in (16, 24):
        pm = ic.pixmap(s, s)
        assert not pm.isNull()
        assert pm.width() >= s


@pytest.mark.parametrize("which", ["dark", "light"])
def test_tint_matches_theme(qapp, which):
    theme.apply(qapp, which)
    c = _strongest_pixel(icons.icon("stop").pixmap(24, 24))
    assert _close(c, theme.color("text").name())
    c = _strongest_pixel(icons.icon("stop", "accent").pixmap(24, 24))
    assert _close(c, theme.hex_("accent"))


def test_cache_cleared_on_theme_change(qapp):
    theme.apply(qapp, "dark")
    a = _strongest_pixel(icons.icon("check").pixmap(24, 24))
    theme.apply(qapp, "light")
    b = _strongest_pixel(icons.icon("check").pixmap(24, 24))
    assert (a.red(), a.green(), a.blue()) != (b.red(), b.green(), b.blue())
    assert icons.icon("check") is icons.icon("check")  # cached again
    theme.bus.changed.emit("light")
    assert not icons._cache


def test_disabled_uses_muted(qapp):
    theme.apply(qapp, "dark")
    c = _strongest_pixel(icons.icon("stop").pixmap(24, 24, QIcon.Mode.Disabled))
    assert _close(c, theme.hex_("muted"))


def test_unknown_name(qapp):
    with pytest.raises(KeyError, match="nope"):
        icons.icon("nope")


def test_app_icon(qapp):
    ic = icons.app_icon()
    assert not ic.isNull()
    assert not ic.pixmap(48, 48).isNull()
    assert (ICON_DIR / "app.svg").is_file()
    assert "<text" not in (ICON_DIR / "app.svg").read_text()


@pytest.mark.parametrize("n", [16, 24, 32, 48, 64, 128, 256, 512])
def test_packaged_pngs(n):
    p = ROOT / "packaging" / "icons" / "hicolor" / f"{n}x{n}" / "apps" / "weightpad.png"
    assert p.is_file()
    img = QImage(str(p))
    assert (img.width(), img.height()) == (n, n)
    assert (ROOT / "packaging" / "icons" / "hicolor" / "scalable" / "apps" / "weightpad.svg").is_file()
