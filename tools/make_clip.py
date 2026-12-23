# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Record docs/screenshots/break.gif, the moving picture at the top of the README. Needs ffmpeg.

    QT_QPA_PLATFORM=offscreen python tools/make_clip.py

It is the real window with a real model (SmolLM2 135M, which has to be downloaded already): “Break your first AI” from
the first start to the repair. Only the mouse pointer is drawn in, and the seconds in which the model opens are left out.
"""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
work = Path(tempfile.mkdtemp(prefix="weightpad-clip-"))
os.environ.update(HF_HUB_OFFLINE="1", XDG_CONFIG_HOME=str(work / "config"), XDG_DATA_HOME=str(work / "data"))

from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from weightpad import theme  # noqa: E402
from weightpad.main import MainWindow  # noqa: E402

MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
SIZE, STEP = (1180, 700), 0.1  # seconds between pictures
ARROW = [(0, 0), (0, 17), (4, 13.5), (7, 20), (10, 18.6), (7.2, 12.4), (12.5, 12.2)]


class Clip:
    def __init__(self, win):
        self.win, self.at, self.frames, self.last = win, QPointF(SIZE[0] * 0.7, SIZE[1] * 0.85), [], None

    def shot(self, seconds=STEP, pressed=False):
        im = self.win.grab().toImage().convertToFormat(QImage.Format_RGB32)
        p = QPainter(im)
        p.setRenderHint(QPainter.Antialiasing)
        if pressed:
            p.setPen(QPen(QColor("#ffffff"), 2))
            p.drawEllipse(self.at, 13, 13)
        p.setPen(QPen(QColor("#121218"), 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(QColor("#ffffff"))
        p.drawPolygon(QPolygonF([self.at + QPointF(x, y) for x, y in ARROW]))
        p.end()
        im = self.finish(im)
        if im == self.last:
            self.frames[-1][1] += seconds
            return
        self.last = im
        file = work / f"{len(self.frames):04}.png"
        im.save(str(file), quality=90)
        self.frames.append([file, seconds])

    def finish(self, im):
        """For what else a clip draws into its pictures."""
        return im

    def wait(self, seconds=0.0, until=None, record=True):
        end = time.monotonic() + (90 if until else seconds)
        while not until() if until else time.monotonic() < end:
            assert time.monotonic() < end or not until, "it took too long"
            t = time.monotonic()
            while time.monotonic() < t + STEP:
                QApplication.processEvents()
                time.sleep(0.005)
            if record:
                self.shot()

    def click(self, button):
        goal = QPointF(button.mapTo(self.win, QPoint(button.width() * 2 // 3, button.height() * 2 // 3)))
        start = self.at
        for i in range(1, 9):
            share = i / 8 * i / 8 * (3 - 2 * i / 8)
            self.at = start + (goal - start) * share
            self.shot(0.05)
        self.shot(0.35)
        self.shot(0.2, pressed=True)
        button.click()


def main():
    app = QApplication([])
    theme.apply(app, "dark")
    win = MainWindow(autoload=False)
    win.quiet_save = True
    win.resize(*SIZE)
    win.show()
    first, clip = win.first_break, Clip(win)
    first.model = lambda: MODEL
    clip.wait(0.5, record=False)
    clip.shot(2.2)
    clip.click(win.welcome.break_btn)
    clip.wait(until=win.chat.busy, record=False)
    clip.wait(until=first.card.isVisible)
    clip.wait(0.3)
    clip.shot(4.5)
    clip.click(first.card.main)
    clip.wait(until=first.card.isVisible)
    clip.wait(0.3)
    clip.shot(4)
    for side in ("edited", "original"):
        print(side, "ended with:", win.chat.histories[side][-1]["content"])

    out = ROOT / "docs" / "screenshots" / "break.gif"
    write_video(clip, out)
    print(f"{len(clip.frames)} pictures, {sum(s for _f, s in clip.frames):.0f} seconds, "
          f"{out.stat().st_size / 1e6:.1f} MB: {out}", flush=True)
    os._exit(0)  # nothing to save


def write_video(clip, out, width=None):
    """Put the pictures together as a .gif, or as an .mp4 that every browser plays. width: to make them smaller."""
    playlist = work / "list.txt"
    playlist.write_text("".join(f"file '{f}'\nduration {s:.2f}\n" for f, s in clip.frames)
                        + f"file '{clip.frames[-1][0]}'\n")
    small = f"scale={width}:-2:flags=lanczos," if width else ""
    if out.suffix == ".gif":
        how = ["-vf", f"{small}split[a][b];[a]palettegen=max_colors=96:stats_mode=full[p];[b][p]paletteuse=dither=none:"
               "diff_mode=rectangle", "-fps_mode", "vfr"]
    else:
        how = ["-vf", f"{small}fps=30,crop=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "18", "-pix_fmt",
               "yuv420p", "-movflags", "+faststart"]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(playlist), *how, str(out)],
                   check=True)


if __name__ == "__main__":
    main()
