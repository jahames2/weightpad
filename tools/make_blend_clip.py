# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Record docs/blend-story/blend.mp4 and blend.gif, the 15-second clip of the story in docs/blend-story. Needs ffmpeg.

    QT_QPA_PLATFORM=offscreen python tools/make_blend_clip.py

It is the real page “Blend two models” with both real models, which have to be downloaded already. The test itself takes
about 25 minutes, so its result comes from docs/blend-story/results.json, where tools/blend_story.py put it.
The mouse pointer and the line of text at the bottom are drawn in.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_SCALE_FACTOR", "1.5")  # sharp letters in the video
from make_clip import ROOT, Clip, write_video  # noqa: E402  (first, because it sets the folders for the settings)
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionSlider  # noqa: E402

from weightpad import checks, reference, theme  # noqa: E402
from weightpad.blend import BlendResult, Stop  # noqa: E402
from weightpad.main import MainWindow  # noqa: E402
from weightpad.reference import Names  # noqa: E402
from weightpad.scoring import Score  # noqa: E402

FOLDER = ROOT / "docs" / "blend-story"
SIZE, BAND = (960, 600), 56


class Captioned(Clip):
    text = ""

    def finish(self, im):
        """The window with the line of text under it."""
        ratio = im.devicePixelRatio()
        out = QImage(round(SIZE[0] * ratio), round((SIZE[1] + BAND) * ratio), QImage.Format_RGB32)
        out.setDevicePixelRatio(ratio)
        out.fill(QColor("#121218"))
        p = QPainter(out)
        p.drawImage(QPointF(0, 0), im)
        font = QFont(QApplication.font())
        font.setPixelSize(22)
        font.setWeight(QFont.DemiBold)
        p.setFont(font)
        p.setPen(QColor("#ffffff"))
        p.drawText(QRectF(0, SIZE[1], SIZE[0], BAND), Qt.AlignCenter, self.text)
        p.end()
        return out


def read_result(data: dict) -> BlendResult:
    names = Names(**data["names"])
    stops = [Stop(s["share"], Score(**s["score"]), [checks.Answer(**a) for a in s["answers"]]) for s in data["stops"]]
    return BlendResult([checks.Check(**c) for c in data["checks"]], data["asked"], stops, data["cancelled"], names)


def knob(slider, value: int) -> QPoint:
    """Where the knob of the slider is when it stands at `value`."""
    option = QStyleOptionSlider()
    slider.initStyleOption(option)
    option.sliderPosition = value
    return slider.style().subControlRect(QStyle.CC_Slider, option, QStyle.SC_SliderHandle, slider).center()


def main():
    data = json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))["in_weightpad"]
    result = read_result(data)
    app = QApplication([])
    theme.apply(app, "dark")
    win = MainWindow(autoload=False)
    win.quiet_save = True
    win.resize(*SIZE)
    win.show()
    clip = Captioned(win)
    clip.at = QPointF(SIZE[0] * 0.6, SIZE[1] * 0.8)
    opened = []
    win.models.open_model(data["open"], then=lambda: opened.append(True), confirm=False)
    clip.wait(until=lambda: opened, record=False)
    win.store.set_second(reference.examine(win.store, data["second"]))
    win.welcome.close_overlay()
    for part in (win.model_dock, win.edits_dock, win.chat):
        part.hide()
    win.open_experiment("blend")
    page = win.experiments.pages["blend"]
    page.questions = lambda: checks.CheckList(result.checks, reply_tokens=data["reply_tokens"])
    page.estimate = lambda job, settings: 0
    page.run = lambda job, settings: result
    page.refresh()
    clip.wait(1, record=False)
    win.toast.hide()

    def slide(value: int, text: str, seconds: float):
        start = clip.at
        goal = QPointF(page.slider.mapTo(win, knob(page.slider, value)))
        for i in range(1, 9):
            share = (i / 8) ** 2 * (3 - 2 * i / 8)
            clip.at = start + (goal - start) * share
            if i == 5:
                page.slider.setValue(value)
                clip.wait(0.05, record=False)
            clip.shot(0.06)
        clip.wait(0.8, record=False)  # until the new replies are laid out
        clip.text = text
        clip.shot(seconds)

    first, half, last = result.stops[0], result.stops[len(result.stops) // 2], result.stops[-1]
    n = len(result.checks)
    clip.text = "Two sister AI models, one trained for code. What if you mix them?"
    clip.shot(2.4)
    clip.click(page.start_button)
    clip.wait(until=lambda: page.result is not None and page.state == "results", record=False)
    page.slider.setValue(0)
    clip.wait(0.3, record=False)
    clip.text = f"The coding model alone passes {first.passed} of {n} questions."
    clip.shot(2.2)
    slide(1, f"A quarter of its sister model mixed in: {result.stops[1].passed} of {n}.", 1.8)
    slide(2, f"Half and half: {half.passed} of {n}. It just repeats the question.", 3.2)
    slide(4, f"The sister model alone: {last.passed} of {n}. Both were fine, the mix wasn't.", 2.6)

    write_video(clip, FOLDER / "blend.mp4")
    write_video(clip, FOLDER / "blend.gif", SIZE[0])
    print(f"{sum(s for _f, s in clip.frames):.1f} seconds", flush=True)
    os._exit(0)  # nothing to save


if __name__ == "__main__":
    main()
