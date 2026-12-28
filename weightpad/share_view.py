# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "Share as a picture", and the painting of that picture."""
from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, QSize, QStandardPaths, Qt
from PySide6.QtGui import QFont, QFontMetricsF, QGuiApplication, QImage, QPainter, QTextLayout, QTextOption
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QMessageBox, QSizePolicy, QWidget

from . import icons, support, theme
from .edits_panel import edit_words, plural
from .experiment_page import ChipRow, ExperimentPage, button, text_label
from .lens_view import TextBox
from .picture import put_in
from .preset_io import TURNING, user_preset_dir, write_atomic
from .scoring import AnalysisError
from .share import Shared, ask_both, check_question, estimate_seconds, finding, why_not

QUESTION = "What is the capital of France?"
# In the picture's own pixels, so that it looks the same whatever the screen and its fonts are like.
WIDTH, LOWEST, SHARPNESS = 1200, 675, 2
MARGIN, GAP, INSIDE = 56, 24, 28
MOST_LINES, MOST_EDITS = 11, 3
NOTES = {
    "saved": "Saved as “{name}”, with your edits inside. Some websites remove them when you post a picture. If that "
             "happens, share the preset file as well.",
    "copied": "Copied, but only what you can see: a copied picture loses the edits inside it. Save the picture to "
              "share them, too.",
    "preset": "Saved as “{name}”. It holds the same edits as the picture.",
}


# ------------------------------------------------------------------------------- painting
def _font(pixels: int, bold: bool = False) -> QFont:
    f = QFont(QGuiApplication.font())
    f.setPixelSize(pixels)
    f.setWeight(QFont.DemiBold if bold else QFont.Normal)
    return f


def _readable(text: str) -> str:
    """Damaged models write anything: control characters, and signs that turn the text around them."""
    text = TURNING.sub("", text.replace("\t", " "))
    text = "".join(c for c in text if c == "\n" or unicodedata.category(c) not in ("Cc", "Cs"))
    return re.sub(r"\n\s*\n+", "\n", text).strip()


class _Words:
    """Some text broken into lines, the last of which ends in “…” if there was more."""

    def __init__(self, text: str, font: QFont, width: float, most: int, role: str = "text"):
        self.font, self.role, self.width = font, role, width
        metrics, lines = QFontMetricsF(font), []
        self.step = math.ceil(metrics.height() * 1.12)
        for part in _readable(text).split("\n"):
            lines += self._broken(part, most + 1 - len(lines))
            if len(lines) > most:
                lines = [*lines[:most - 1], metrics.elidedText(lines[most - 1] + "…" * 40, Qt.ElideRight, width)]
                break
        self.lines = lines
        self.height = self.step * len(lines)

    def _broken(self, text: str, most: int) -> list[str]:
        layout, option = QTextLayout(text, self.font), QTextOption()
        option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        layout.setTextOption(option)
        units, out = text.encode("utf-16-le"), []  # Qt counts an emoji as two
        layout.beginLayout()
        while len(out) < most and (line := layout.createLine()).isValid():
            line.setLineWidth(self.width)
            a, b = line.textStart(), line.textStart() + line.textLength()
            out.append(units[2 * a:2 * b].decode("utf-16-le", "replace").rstrip())
        layout.endLayout()
        return out

    def draw(self, p: QPainter, x: float, y: float) -> float:
        """Returns where the next thing can begin."""
        p.setFont(self.font)
        p.setPen(theme.color(self.role))
        for i, line in enumerate(self.lines):
            p.drawText(QRectF(x, y + i * self.step, self.width, self.step), Qt.AlignLeft | Qt.AlignVCenter
                       | Qt.TextSingleLine, line)
        return y + self.height


def _answer(text: str | None, width: float) -> _Words:
    said = text if text and _readable(text) else "It is broken and can't answer." if text is None else \
        "It wrote nothing."
    return _Words(said, _font(27), width, MOST_LINES, "text" if said is text else "muted")


def paint(shared: Shared, palette: str) -> QImage:
    """The picture in "dark" or "light" colours. Everything in it is drawn as plain text."""
    with theme.painting_in(palette):
        return _paint(shared)


def _paint(shared: Shared) -> QImage:
    wide, column = WIDTH - 2 * MARGIN, (WIDTH - 2 * MARGIN - GAP) / 2
    intro = _Words("The same AI, asked the same question", _font(23), wide, 1, "muted")
    question = _Words(f"“{shared.question}”", _font(40, bold=True), wide, 3)
    count = len(shared.edits)
    cards = [(role, _Words(title, _font(23, bold=True), column - 2 * INSIDE, 1, role),
              _answer(text, column - 2 * INSIDE))
             for role, title, text in (("original", "Before", shared.before),
                                       ("edited", f"After {plural(count, 'edit')} to its numbers", shared.after))]
    steps = [_Words(" · ".join(filter(None, edit_words(e))), _font(23), wide, 1) for e in shared.edits[:MOST_EDITS]]
    if count > MOST_EDITS:
        steps.append(_Words(f"and {plural(count - MOST_EDITS, 'more edit')}", _font(23), wide, 1, "muted"))
    heading = _Words("What was changed", _font(23), wide, 1, "muted")
    name = _Words(f"Model: {shared.model}", _font(21), wide * 0.58, 1, "muted")
    link = _Words(support.project_url().removeprefix("https://"), _font(21), wide * 0.58, 1, "muted")

    around = (MARGIN + intro.height + 8 + question.height + 28 + 32 + heading.height + 6 + sum(s.height for s in steps)
              + 28 + 1 + 24 + 64 + MARGIN - 16)
    boxes = max(2 * INSIDE + title.height + 10 + text.height for _role, title, text in cards)
    boxes = max(boxes, LOWEST - around)
    height = math.ceil(around + boxes)

    image = QImage(WIDTH * SHARPNESS, height * SHARPNESS, QImage.Format_RGB32)
    image.setDevicePixelRatio(SHARPNESS)
    image.fill(theme.color("bg"))
    p = QPainter(image)
    p.setRenderHints(QPainter.Antialiasing | QPainter.TextAntialiasing | QPainter.SmoothPixmapTransform)
    y = question.draw(p, MARGIN, intro.draw(p, MARGIN, MARGIN) + 8) + 28
    for i, (role, title, text) in enumerate(cards):
        x = MARGIN + i * (column + GAP)
        p.setPen(theme.color("border"))
        p.setBrush(theme.color("surface"))
        p.drawRoundedRect(QRectF(x, y, column, boxes), 14, 14)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.color(role))
        p.drawRoundedRect(QRectF(x + INSIDE, y - 3, 72, 6), 3, 3)
        text.draw(p, x + INSIDE, title.draw(p, x + INSIDE, y + INSIDE) + 10)
    y = heading.draw(p, MARGIN, y + boxes + 32) + 6
    for step in steps:
        y = step.draw(p, MARGIN, y)
    y += 28
    p.fillRect(QRectF(MARGIN, y, wide, 1), theme.color("border"))
    y += 24
    icons.app_icon().paint(p, QRectF(MARGIN, y, 64, 64).toRect())
    link.draw(p, MARGIN + 84, name.draw(p, MARGIN + 84, y + (64 - name.height - link.height) / 2))
    p.setFont(_font(23, bold=True))
    p.setPen(theme.color("text"))
    p.drawText(QRectF(MARGIN, y, wide, 64), Qt.AlignRight | Qt.AlignVCenter, "Drop this picture into WeightPad\n"
               "to get the same edits")
    p.end()
    return image


def png_with_edits(shared: Shared, palette: str) -> bytes:
    """The finished file."""
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.WriteOnly)
    paint(shared, palette).save(buffer, "PNG")
    return put_in(data.data(), shared.preset)


class Preview(QWidget):
    """The picture as wide as there is room for, but never larger than it is."""

    def __init__(self):
        super().__init__()
        self.image: QImage | None = None
        policy = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)

    def show_image(self, image: QImage | None):
        self.image = image
        self.updateGeometry()
        self.update()

    def heightForWidth(self, width):
        if self.image is None:
            return 0
        return round(min(width, WIDTH) * self.image.height() / self.image.width())

    def sizeHint(self):
        return QSize(520, self.heightForWidth(max(self.width(), 1)))

    def minimumSizeHint(self):
        return QSize(200, self.sizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.updateGeometry()

    def paintEvent(self, _event):
        if self.image is None:
            return
        w, ratio = min(self.width(), WIDTH), self.devicePixelRatioF()
        small = self.image.scaledToWidth(max(1, round(w * ratio)), Qt.SmoothTransformation)
        small.setDevicePixelRatio(ratio)
        QPainter(self).drawImage(QPointF(0, 0), small)


# ----------------------------------------------------------------------------------- page
class SharePage(ExperimentPage):
    TITLE = "Share as a picture"
    LEAD = ("Make a picture of what your edits did, to post or send. It shows one answer from before and one from after "
            "your edits. The edits are inside the file, too: whoever drops the picture into WeightPad can try them.")
    START = "Make the picture"
    REASON = "The model is answering for the picture…"

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self._offered = QUESTION
        self.question = TextBox(QUESTION, "Your question")
        self.question.textChanged.connect(self._update)
        label = text_label("Your question", "title")
        label.setBuddy(self.question)
        self.setup_box.addWidget(label)
        self.setup_box.addWidget(self.question)
        self.add_start_row()

        self.finding = text_label("", "title")
        self.colours = ChipRow([("dark", "Dark"), ("light", "Light")], "Colours of the picture")
        self.colours.buttons[theme.name()].setChecked(True)
        self.colours.chosen.connect(self._draw)
        self.preview = Preview()
        self.save_button = button("Save picture…", "primary", "save")
        self.save_button.clicked.connect(self.save_picture)
        self.copy_button = button("Copy picture", None, "copy")
        self.copy_button.clicked.connect(self.copy_picture)
        self.preset_button = button("Save preset file…")
        self.preset_button.setToolTip("The same edits as a small file, for websites that remove them from the picture")
        self.preset_button.clicked.connect(self.save_preset)
        row = QHBoxLayout()
        row.setSpacing(8)
        for b in (self.save_button, self.copy_button, self.preset_button):
            row.addWidget(b)
        row.addStretch(1)
        self.said = text_label("")
        self.hint = text_label("The file holds the name of the model, your edits, this question and the reply settings. "
                               "Your chat and its instructions stay out of it.", "muted")
        for w in (self.finding, self.colours, self.preview):
            self.result_box.addWidget(w)
        self.result_box.addLayout(row)
        self.result_box.addWidget(self.said)
        self.result_box.addWidget(self.hint)
        self.finish_setup()

    def suggest(self, asked: list[str]):
        """Offer the question that was asked last in the chat, unless the user has typed one here."""
        if asked and self.state == "setup" and self.question.toPlainText() == self._offered:
            try:
                self._offered = check_question(asked[-1])
            except AnalysisError:
                return
            self.question.setPlainText(self._offered)

    # --- settings and run
    def why_not(self):
        return why_not(self.store)

    def describe(self):
        try:
            self.prepare()
        except AnalysisError as ex:
            return ex.user_message
        return ("Both models always pick their favourite next word, so everybody who loads the picture can get the same "
                "answers.")

    def prepare(self) -> str:
        return check_question(self.question.toPlainText())

    def estimate(self, job, settings):
        return estimate_seconds(self.store, settings, job.lease, job.check)

    def run(self, job, settings):
        return ask_both(self.store, settings, job.lease, job.report, job.check)

    def begin(self, settings):
        self.summary.setText("")
        self._show_parts(False)

    def _show_parts(self, on: bool):
        for w in (self.finding, self.colours, self.preview, self.save_button, self.copy_button, self.preset_button,
                  self.hint):
            w.setVisible(on)
        self.said.hide()

    def worth_showing(self, result):
        return result is not None

    def headline(self):
        return finding(self.result)

    def show_result(self):
        self._show_parts(True)
        self.finding.setText(finding(self.result))
        self._draw()

    def _draw(self, *_):
        self.preview.show_image(paint(self.result, self.colours.value()))
        r = self.result
        self.preview.setAccessibleName(f"The picture. Question: {r.question} Before: {r.before} After: {r.after}")

    # --- getting it out
    def _say_done(self, what: str, name: str = ""):
        self.said.setText(NOTES[what].format(name=name))
        self.said.show()

    def _ask_where(self, title: str, folder, name: str, suffix: str, kind: str) -> Path | None:
        path, _ = QFileDialog.getSaveFileName(self, title, str(Path(folder) / name), f"{kind} (*{suffix})")
        if not path:
            return None
        path = Path(path)
        if path.suffix.lower() != suffix:
            path = path.with_name(path.name + suffix)
            if path.exists() and QMessageBox.question(  # the file window only asked about the name as typed
                    self, "Replace file?", f"“{path.name}” already exists. Replace it?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return None
        return path

    def _write(self, path: Path, content, what: str):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_atomic(path, content)
        except OSError as ex:
            self.said.setText(f"Couldn't save “{path.name}”: {ex.strerror or ex}. Choose another folder and try again.")
            self.said.show()
        else:
            self._say_done(what, path.name)

    def save_picture(self):
        folder = QStandardPaths.writableLocation(QStandardPaths.PicturesLocation) or str(Path.home())
        path = self._ask_where("Save picture", folder, "weightpad-experiment.png", ".png", "PNG picture")
        if path:
            self._write(path, png_with_edits(self.result, self.colours.value()), "saved")

    def copy_picture(self):
        QGuiApplication.clipboard().setImage(paint(self.result, self.colours.value()))
        self._say_done("copied")

    def save_preset(self):
        path = self._ask_where("Save preset", user_preset_dir(create=False), "shared-experiment.json", ".json",
                               "WeightPad preset")
        if path:
            self._write(path, self.result.preset, "preset")
