# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Render weightpad/icons/app.svg to every picture made from it.

Output: packaging/icons/hicolor/<N>x<N>/apps/weightpad.png and scalable/apps/weightpad.svg (Linux),
packaging/windows/weightpad.ico (Windows) and plugins/weightpad/.claude-plugin/icon.png (the Claude plugin).

Run:  QT_QPA_PLATFORM=offscreen python tools/make_app_icons.py
"""
from __future__ import annotations

import shutil
import struct
import sys
from pathlib import Path

from PySide6.QtCore import QByteArray, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "weightpad" / "icons" / "app.svg"
OUT = ROOT / "packaging" / "icons" / "hicolor"
SIZES = (16, 24, 32, 48, 64, 128, 256, 512)


def write_ico(sizes) -> None:
    """A Windows icon is a small table of sizes followed by the PNG files themselves."""
    pictures = [(OUT / f"{n}x{n}" / "apps" / "weightpad.png").read_bytes() for n in sizes]
    head, at = struct.pack("<HHH", 0, 1, len(sizes)), 6 + 16 * len(sizes)
    for n, data in zip(sizes, pictures):
        head += struct.pack("<BBBBHHII", n % 256, n % 256, 0, 0, 1, 32, len(data), at)  # 256 is written as 0
        at += len(data)
    (ROOT / "packaging" / "windows" / "weightpad.ico").write_bytes(head + b"".join(pictures))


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
    write_ico([s for s in SIZES if s <= 256])
    plugin = ROOT / "plugins" / "weightpad" / ".claude-plugin" / "icon.png"
    shutil.copyfile(OUT / "512x512" / "apps" / "weightpad.png", plugin)
    print(f"wrote {len(SIZES)} PNGs + scalable SVG under {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
