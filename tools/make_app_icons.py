# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Render weightpad/icons/app.svg to the PNG sizes needed for packaging.

Output: packaging/icons/hicolor/<N>x<N>/apps/weightpad.png and
packaging/icons/hicolor/scalable/apps/weightpad.svg.

Run:  QT_QPA_PLATFORM=offscreen python tools/make_app_icons.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "weightpad" / "icons" / "app.svg"
OUT = ROOT / "packaging" / "icons" / "hicolor"
SIZES = (16, 24, 32, 48, 64, 128, 256, 512)


def main() -> int:
    renderer = QSvgRenderer(QByteArray(SRC.read_bytes()))
    for n in SIZES:
        img = QImage(n, n, QImage.Format.Format_ARGB32)
        img.fill(Qt.GlobalColor.transparent)
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        renderer.render(p)
        p.end()
        d = OUT / f"{n}x{n}" / "apps"
        d.mkdir(parents=True, exist_ok=True)
        if not img.save(str(d / "weightpad.png")):
            print(f"failed to write {d}", file=sys.stderr)
            return 1
    d = OUT / "scalable" / "apps"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(SRC, d / "weightpad.svg")
    print(f"wrote {len(SIZES)} PNGs + scalable SVG under {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
