# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "What the model really receives", and a window that shows the same for a reply in the chat."""
from __future__ import annotations

import html
import math

from PySide6.QtCore import QMimeData, QSize, Qt, QTimer
from PySide6.QtGui import QFont, QGuiApplication, QTextCharFormat, QTextOption
from PySide6.QtWidgets import (QDialog, QFrame, QHBoxLayout, QLabel, QPushButton, QScrollArea, QSizePolicy, QTextEdit,
                               QVBoxLayout, QWidget)

from . import theme
from .experiment_page import ExperimentPage, breakable, group, text_label
from .help_dialogs import MARGINS
from .lens_view import TextBox
from .received import (FORMAT, HINT, MARKER, REPLY, YOURS, Piece, ReceivedResult, about, compare_formats,
                       estimate_seconds, finding, look, messages_of, notes, text_of, title, verdict)
from .scoring import AnalysisError, cant_score

EXAMPLE_INSTRUCTIONS = "You work in a shoe shop. The shop closes at six. Always answer in French. Keep it short."
EXAMPLE_QUESTION = "When does the shop close?"
SHADE = 70  # 0-255, behind a marker; the text on it stays easy to read
NAMES = {MARKER: "a marker, one piece to the model", FORMAT: "added by the format", YOURS: "your words",
         REPLY: "earlier replies"}
LEAD = ("A chat model never gets just your words. Hidden markers around them say who is speaking and where the answer "
        "starts, and every model has its own.")


def look_of(kind: str) -> QTextCharFormat:
    """Markers also differ in weight and the format's words in slant, so nothing depends on colour alone."""
    f = QTextCharFormat()
    f.setForeground(theme.color({MARKER: "text", FORMAT: "warning", YOURS: "text", REPLY: "ai"}[kind]))
    if kind == MARKER:
        f.setBackground(theme.color("accent", SHADE))
        f.setFontWeight(QFont.Bold)
    f.setFontItalic(kind == FORMAT)
    return f


class ExactText(QTextEdit):
    """The text piece by piece, as tall as it is. Spaces and new lines are drawn, because they count too."""

    def __init__(self, name: str = "What the model receives"):
        super().__init__()
        self.pieces: list[Piece] = []
        self.setAccessibleName(name)
        self.setReadOnly(True)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        option.setFlags(QTextOption.ShowLineAndParagraphSeparators)
        self.document().setDefaultTextOption(option)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        theme.bus.changed.connect(self._draw)

    def show_pieces(self, pieces: list[Piece]):
        if pieces != self.pieces:
            self.pieces = pieces
            self._draw()

    def _draw(self, *_):
        self.document().setDefaultFont(theme.mono_font())
        self.clear()
        cursor = self.textCursor()
        cursor.beginEditBlock()
        for piece in self.pieces:
            cursor.insertText(piece.text, look_of(piece.kind))
        cursor.endEditBlock()
        self._fit()

    def _fit(self):
        self.document().setTextWidth(self.viewport().width())
        height = math.ceil(self.document().size().height()) + self.height() - self.viewport().height()
        if height != self.height():
            self.setFixedHeight(height)

    def minimumSizeHint(self):
        return QSize(24, 0)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == e.Type.FontChange and getattr(self, "pieces", None):
            self._draw()

    def wheelEvent(self, e):
        e.ignore()  # the page scrolls

    def createMimeDataFromSelection(self):
        data = QMimeData()  # only the text, not its colours
        data.setText(self.textCursor().selection().toPlainText())
        return data


class Legend(QLabel):
    def __init__(self, kinds=(MARKER, FORMAT, YOURS)):
        super().__init__()
        self.kinds = kinds
        self.setTextFormat(Qt.RichText)
        self.setWordWrap(True)
        theme.bus.changed.connect(self._draw)
        self._draw()

    def _draw(self, *_):
        out = []
        for kind in self.kinds:
            f = look_of(kind)
            shade = f.background().color()
            back = f" background-color:rgba({shade.red()},{shade.green()},{shade.blue()},{SHADE / 255:.2f});"
            out.append(f'<span style="color:{f.foreground().color().name()};{back if kind == MARKER else ""}'
                       f'{" font-weight:600;" if kind == MARKER else " font-style:italic;" if kind == FORMAT else ""}">'
                       f'&nbsp;{html.escape(NAMES[kind])}&nbsp;</span>')
        self.setText(" &nbsp; ".join(out) + f' &nbsp; <span style="color:{theme.hex_("muted")}">¶ a new line</span>')


class CopyButton(QPushButton):
    """Copies the exact text, and says so for a moment."""

    TEXT = "Copy exact text"

    def __init__(self, view: ExactText):
        super().__init__(self.TEXT)
        self.setToolTip("Copy the text with its markers, to compare it with what another program sends")
        self._view = view
        self._back = QTimer(self, singleShot=True, interval=1200)
        self._back.timeout.connect(self._reset)
        self.clicked.connect(self._copy)

    def _copy(self):
        QGuiApplication.clipboard().setText(text_of(self._view.pieces))
        self.setText("Copied")
        self._back.start()

    def _reset(self):
        self.setText(self.TEXT)


class ReceivedDialog(QDialog):
    """What the model was given for one reply of the chat."""

    def __init__(self, tok, messages: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("What the model received")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(*MARGINS)
        lay.setSpacing(12)
        lay.addWidget(text_label("What the model received", "heading"))
        lay.addWidget(text_label(f"{LEAD} This is the exact text WeightPad gave the model for this reply.", "muted"))
        said = {REPLY} if any(m["role"] == "assistant" for m in messages) else set()
        lay.addWidget(Legend((MARKER, FORMAT, YOURS, *said)))
        pieces = look(tok, messages)
        self.view = ExactText()
        self.view.show_pieces(pieces)
        inner = QWidget()
        box = QVBoxLayout(inner)
        box.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.view)
        box.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        lay.addWidget(scroll, 1)
        self.notes = text_label(notes(pieces, bool(getattr(tok, "chat_template", None))))
        self.notes.setVisible(bool(self.notes.text()))
        lay.addWidget(self.notes)
        row = QHBoxLayout()
        row.setSpacing(theme.SPACING)
        self.copy_button = CopyButton(self.view)
        self.copy_button.setAutoDefault(False)
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.accept)
        row.addWidget(self.copy_button)
        row.addStretch(1)
        row.addWidget(close)
        lay.addLayout(row)
        self.resize(theme.chars(86), 26 * theme.line_height())
        close.setFocus()


class TrialCard(QFrame):
    """One format: the text, the answer, and what is different about it."""

    def __init__(self, result: ReceivedResult, trial):
        super().__init__()
        self.setProperty("role", "card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(theme.SPACING)
        self.view = ExactText(f"What the model received: {title(result, trial.format)}")
        self.view.show_pieces(trial.pieces)
        self.reply = text_label(breakable(trial.reply) or "The model wrote nothing.", None if trial.reply else "muted")
        self.reply.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.reply.setVisible(not trial.broken)
        answer = text_label("Its answer" + ("" if trial.ended else " (its beginning)"), "muted")
        answer.setVisible(not trial.broken)
        self.verdict = text_label(verdict(result, trial), "muted")
        for w in (text_label(title(result, trial.format), "title"), text_label(about(result, trial.format), "muted"),
                  self.view, answer, self.reply, self.verdict):
            lay.addWidget(w)


class ReceivedPage(ExperimentPage):
    TITLE = "What the model really receives"
    LEAD = (f"{LEAD} Below is the exact text for your question. Then see what a wrong format does to the answer, which is "
            "a common reason why a good model acts up in an app.")
    START = "Try wrong formats"
    REASON = "The model is answering in different formats…"

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self.instructions = TextBox(EXAMPLE_INSTRUCTIONS, "Instructions")
        self.question = TextBox(EXAMPLE_QUESTION, "Your question")
        for text, box in (("Instructions (can be empty)", self.instructions), ("Your question", self.question)):
            label = text_label(text, "title")
            label.setBuddy(box)
            box.textChanged.connect(self._preview)
            box.textChanged.connect(self._update)
            self.setup_box.addWidget(label)
            self.setup_box.addWidget(box)
        self.preview_box, lay = group()
        head = QHBoxLayout()
        head.addWidget(text_label("What the model receives", "title"), 1)
        self.preview = ExactText()
        self.copy_button = CopyButton(self.preview)
        head.addWidget(self.copy_button)
        lay.addLayout(head)
        lay.addWidget(Legend())
        lay.addWidget(self.preview)
        self.notes = text_label()
        lay.addWidget(self.notes)
        self.setup_box.addWidget(self.preview_box)
        self.add_start_row()

        self.finding = text_label("", "title")
        self.legend = Legend()
        self.trials, self.trial_box = group()
        self.trial_box.setSpacing(12)
        self.cards: list[TrialCard] = []
        self.hint = text_label(HINT, "muted")
        for w in (self.finding, self.legend, self.trials, self.hint):
            self.result_box.addWidget(w)
        self.finish_setup()

    def _preview(self):
        """Show the exact text while the user types."""
        question = self.question.toPlainText().strip()
        ready = cant_score(self.store) is None and bool(question)
        self.preview_box.setVisible(ready)
        if not ready:
            return
        tok = self.store.tokenizer
        try:
            pieces = look(tok, messages_of(self.instructions.toPlainText().strip(), question))
        except Exception:  # noqa: BLE001 - templates raise all kinds of errors
            self.preview.show_pieces([])
            self.notes.setText("This model's own chat format has a mistake in it, so there is no text to show. Get a fresh "
                               "copy of the model, or choose another one.")
        else:
            self.preview.show_pieces(pieces)
            self.notes.setText(notes(pieces, bool(getattr(tok, "chat_template", None))))
        self.notes.setVisible(bool(self.notes.text()))

    # --- settings and run
    def why_not(self):
        return cant_score(self.store)

    def model_changed(self):
        self._preview()

    def describe(self):
        if not self.question.toPlainText().strip():
            return "Type a question first."
        return "The open model, with your edits, answers in the right format and in wrong ones." + self.alone()

    def prepare(self) -> tuple[str, str]:
        settings = self.instructions.toPlainText().strip(), self.question.toPlainText().strip()
        if not settings[1]:
            raise AnalysisError("Type a question first.")
        return settings

    def estimate(self, job, settings):
        return estimate_seconds(self.store, *settings, job.lease, job.check)

    def run(self, job, settings):
        return compare_formats(self.store, *settings, job.lease, job.report, lambda: job.cancelled)

    def begin(self, settings):
        self.summary.setText(f"Asked: “{' '.join(settings[1].split())}”")
        self._clear()
        for w in (self.finding, self.legend, self.hint):
            w.hide()

    def _clear(self):
        for c in self.cards:
            c.hide()
            c.deleteLater()
        self.cards = []

    def worth_showing(self, result):
        return bool(result.trials)

    def headline(self):
        return finding(self.result)

    def show_result(self):
        self._clear()
        for trial in self.result.trials:
            self.cards.append(TrialCard(self.result, trial))
            self.trial_box.addWidget(self.cards[-1])
        self.finding.setText(finding(self.result))
        for w in (self.finding, self.legend, self.hint):
            w.show()
