# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "Which words mattered?": the instructions and the question, shaded by how much the answer depended on
each part."""
from __future__ import annotations

import math
from types import SimpleNamespace

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QPainterPath, QPen, QTextCharFormat, QTextLayout, QTextOption

from . import theme
from .center_tabs import ChartCard
from .charts import MIN_WIDTH, PAD, Chart, _text
from .experiment_page import ChipRow, ExperimentPage, ReplyPair, text_label
from .influence import (HARDLY, INSTRUCTIONS, QUESTION, SENTENCES, WORDS, InfluenceResult, change_text,
                        estimate_seconds, finding, measure, quoted, share_text, split)
from .lens_view import TextBox
from .reference import names_of
from .scoring import AnalysisError, cant_score

EXAMPLE_INSTRUCTIONS = "You work in a shoe shop. Always answer in French. Keep it short. The shop closes at six."
EXAMPLE_QUESTION = "When does the shop close?"
FILL = 120          # 0-255, the shade of a part the answer depends on completely; words stay easy to read on it
MIDDLE = 28         # px between the two models
COLUMN = 38         # letters; with less room for each model, they go below each other
HEADS = {INSTRUCTIONS: "Instructions", QUESTION: "Question"}
NEW_LINE = "\u2028"  # a new line inside one QTextLayout


def shade(share: float | None) -> float:
    """How much of the full colour a part gets, 0 to 1."""
    return 0.0 if share is None or math.isnan(share) else max(0.0, share)


class ShadedText(Chart):
    """The text once for each model. Every part is a mark, and it lights up in both of them."""

    looked_at = Signal(int)  # the keyboard went to the part at this height

    def __init__(self, title: str = "", **kw):
        self.result: InfluenceResult | None = None
        super().__init__(title, **kw)

    def set_result(self, result: InfluenceResult | None):
        self.result = result
        self._changed()

    def count(self):
        return len(self.result.parts) if self.result else 0

    def details(self, i):
        rows = [(role, "broken" if side.broken else change_text(side.share(i)),
                 self.result.names.title(role))
                for role, side in self.result.sides]
        return f"Without {quoted(self.result.parts[i])}, the answer is", rows

    def summary(self):
        return finding(self.result)

    # --- places
    def _place(self, w, h):
        g = self._top(w, [])
        g.w, g.h = w, h
        sides, letter = self.result.sides, theme.letter_width(self.fontMetrics())
        beside = len(sides) > 1 and (w - 2 * PAD - MIDDLE) / 2 >= COLUMN * letter
        width = (w - 2 * PAD - MIDDLE) / 2 if beside else w - 2 * PAD
        g.columns, g.rects, top, bottom = [], [], g.top, g.top
        for k, (role, side) in enumerate(sides):
            column = self._column(role, side, PAD + k * (width + MIDDLE) if beside else PAD, top, width)
            bottom = max(bottom, column.bottom)
            if not beside:
                top = bottom + MIDDLE
            g.columns.append(column)
            g.rects.append(column.rects)
        g.bottom = bottom
        return g

    def _column(self, role, side, x, y, width) -> SimpleNamespace:
        small = self._metrics()
        c = SimpleNamespace(role=role, side=side, x=x, width=width, texts=[], rects=[], name=y)
        y += small.height() + 8
        for where in (INSTRUCTIONS, QUESTION):
            if not self.result.text(where):
                continue
            head, y = y, y + small.height() + 4
            layout, spans = self._layout(where, side)
            y = self._break_lines(layout, x, y, width)
            c.texts.append((HEADS[where], head, layout))
            c.rects += [self._around(layout, *span) for span in spans]
            y += 12
        c.bottom = y - 12
        return c

    def _layout(self, where, side) -> tuple[QTextLayout, list[tuple[int, int]]]:
        """The text, with a figure after every sentence, and where the parts are in it."""
        source, text, at, spans, bold = self.result.text(where), "", 0, [], []
        for i, part in enumerate(self.result.parts):
            if part.where != where:
                continue
            text += source[at:part.start]
            start = len(text)
            text += part.text
            if self.result.level == SENTENCES and not side.broken:  # behind every word they would be in the way
                figure = share_text(side.share(i)).replace(" ", "\u00a0")
                bold.append((_units(text) + 1, _units(figure)))
                text += f"\u00a0{figure}"
            spans.append((start, len(text)))
            if bold and part.end < len(source) and source[part.end] != "\n":
                text += " "  # the figure makes the parts look closer together than they are
            at = part.end
        text += source[at:]
        layout = QTextLayout(text.replace("\n", NEW_LINE), self.font())
        option = QTextOption()
        option.setWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        layout.setTextOption(option)
        formats = []
        for start, length in bold:
            f = QTextLayout.FormatRange()
            f.start, f.length = start, length
            f.format = QTextCharFormat()
            f.format.setFontWeight(QFont.Bold)
            formats.append(f)
        layout.setFormats(formats)
        return layout, [(_units(text[:a]), _units(text[:b])) for a, b in spans]

    def _break_lines(self, layout, x, y, width) -> float:
        layout.beginLayout()
        while (line := layout.createLine()).isValid():
            line.setLineWidth(width)
            line.setPosition(QPointF(x, y + 2))
            y += math.ceil(line.height()) + 6  # so that the shades of two lines don't touch
        layout.endLayout()
        return y

    @staticmethod
    def _around(layout, start, end) -> list[QRectF]:
        """A box for each line the part is on."""
        out, text = [], layout.text().encode("utf-16-le")
        for n in range(layout.lineCount()):
            line = layout.lineAt(n)
            a, b = max(start, line.textStart()), min(end, line.textStart() + line.textLength())
            while b > a and text[2 * b - 2:2 * b].decode("utf-16-le", "replace") in (" ", NEW_LINE):
                b -= 1
            if a < b:
                x1, x2 = sorted((_x(line, a), _x(line, b)))
                out.append(QRectF(x1 - 2, line.y() - 1, x2 - x1 + 4, line.height() + 2))
        return out

    def _height(self) -> int:
        if not self.count():
            return round(self._metrics().height() * 5) + 2 * PAD
        return math.ceil(self._place(max(self.width(), MIN_WIDTH), 0).bottom) + PAD

    def minimumSizeHint(self):
        return QSize(MIN_WIDTH, self._height())

    def sizeHint(self):
        return QSize(520, self._height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width():
            self.updateGeometry()  # other lines, another height

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (event.Type.FontChange, event.Type.StyleChange):
            self._forget()

    # --- painting
    def _draw(self, p, g):
        small = self._metrics()
        for c in g.columns:
            p.setFont(self._font(smaller=1))
            p.setPen(theme.color(c.role))
            _text(p, QRectF(c.x, c.name, c.width, small.height()), Qt.AlignLeft | Qt.AlignVCenter,
                  small.elidedText(self.result.names.title(c.role) + (" (broken)" if c.side.broken else ""),
                                   Qt.ElideRight, c.width))
            for i, boxes in enumerate(c.rects):
                share = c.side.share(i)
                for r in boxes:
                    self._draw_shade(p, r, c.role, share)
            for head, y, layout in c.texts:
                p.setFont(self._font(smaller=1))
                p.setPen(theme.color("muted"))
                _text(p, QRectF(c.x, y, c.width, small.height()), Qt.AlignLeft | Qt.AlignVCenter, head)
                p.setPen(theme.color("text"))
                layout.draw(p, QPointF(0, 0))

    def _draw_shade(self, p, r, role, share):
        if shade(share):
            shape = QPainterPath()
            shape.addRoundedRect(r, 3, 3)
            p.fillPath(shape, theme.color(role, round(FILL * shade(share))))
        elif share is not None and share <= -HARDLY:  # the answer is clearly likelier without it
            p.setPen(QPen(theme.color(role), 1.5, Qt.DotLine))
            p.drawLine(QPointF(r.left() + 2, r.bottom()), QPointF(r.right() - 2, r.bottom()))

    def _draw_active(self, p, g, i):
        p.setPen(QPen(theme.color("text"), 1.5))
        p.setBrush(Qt.NoBrush)
        for rects in g.rects:
            for r in rects[i]:
                p.drawRoundedRect(r, 3, 3)

    def _anchor(self, g, i):
        rects = g.rects[self._side_at(g)][i] or [QRectF(PAD, g.top, 1, 1)]
        return QPointF(rects[0].left(), rects[0].top())

    def _side_at(self, g) -> int:
        """The model whose text the mouse is on, so that the tooltip opens there."""
        return self._pointed if self._hover is not None and self._pointed < len(g.rects) else 0

    _pointed = 0

    def _mark_at(self, g, x, y):
        for side, rects in enumerate(g.rects):
            for i, boxes in enumerate(rects):
                if any(r.contains(x, y) for r in boxes):
                    self._pointed = side
                    return i
        return None

    # --- keyboard
    def _moved(self, key, order, at):
        return super()._moved({Qt.Key_Up: Qt.Key_Left, Qt.Key_Down: Qt.Key_Right}.get(key, key), order, at)

    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        if self.count() and self._cursor is not None:
            boxes = self._geometry().rects[0][self._cursor]
            if boxes:
                self.looked_at.emit(round(boxes[0].top()))


def _units(text: str) -> int:
    """The length as Qt counts it: a sign such as an emoji counts twice."""
    return len(text.encode("utf-16-le")) // 2


def _x(line, at: int) -> float:
    x = line.cursorToX(at)
    return x[0] if isinstance(x, tuple) else x  # depends on the version of PySide


class InfluencePage(ExperimentPage):
    TITLE = "Which words mattered?"
    LEAD = ("Did the AI follow your instruction, or ignore it? The model answers your question. Then one part of your "
            "text is left out at a time, to see how much less likely the same answer becomes. The stronger the shade "
            "of a part, the more the answer depended on it. After an edit, or with a second model, you see both models "
            "side by side.")
    START = "Find out"
    REASON = "The model is being tested with parts of your text left out…"
    COMPARES = True

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self.instructions = TextBox(EXAMPLE_INSTRUCTIONS, "Instructions")
        self.question = TextBox(EXAMPLE_QUESTION, "Your question")
        for text, box in (("Instructions (can be empty)", self.instructions), ("Your question", self.question)):
            label = text_label(text, "title")
            label.setBuddy(box)
            box.textChanged.connect(self._update)
            self.setup_box.addWidget(label)
            self.setup_box.addWidget(box)
        self.level = ChipRow([(SENTENCES, "Sentence by sentence"), (WORDS, "Word by word")], "What is left out")
        self.level.chosen.connect(self._update)
        self.setup_box.addWidget(self.level)
        self.add_start_row()

        self.finding = text_label("", "title")
        self.shaded = ShadedText("How much the answer depended on each part",
                                 empty_text="The model is answering. Then your text is tested part by part.")
        self.shaded.looked_at.connect(self._follow)
        self.replies = ReplyPair()
        self.hint = text_label("", "muted")
        for w in (self.finding, ChartCard(self.shaded), self.replies, self.hint):
            self.result_box.addWidget(w)
        self.finish_setup()

    # --- settings and run
    def why_not(self):
        return cant_score(self.store)

    def describe(self):
        try:
            _instructions, _question, level = self.prepare()
            count = len(split(*self.prepare()))
        except AnalysisError as ex:
            return ex.user_message
        text, names = f"{count} {level} will be left out, one at a time.", names_of(self.store)
        if names.second:
            return (f"{text} {names.start('original')} and {names.said('edited')} are each tested on their own answer. "
                    f"{names.note}").rstrip()
        if any(self.store.is_changed(name) for name in self.store.edited_names()):
            return f"{text} The original and your edited model are each tested on their own answer."
        return f"{text} You haven't changed any numbers yet, so you will see the original model on its own."

    def prepare(self) -> tuple[str, str, str]:
        settings = (self.instructions.toPlainText().strip(), self.question.toPlainText().strip(), self.level.value())
        split(*settings)  # says what to change if this can't be tested
        return settings

    def estimate(self, job, settings):
        return estimate_seconds(self.store, *settings, job.lease, job.check)

    def run(self, job, settings):
        return measure(self.store, *settings, job.lease, job.report, lambda: job.cancelled)

    def begin(self, settings):
        self.summary.setText("Left out word by word" if settings[2] == WORDS else "Left out sentence by sentence")
        for w in (self.finding, self.replies, self.hint):
            w.hide()
        self.shaded.set_result(None)

    def worth_showing(self, result):
        return any(side.broken or side.drops for _role, side in result.sides)

    def headline(self):
        return finding(self.result)

    def show_result(self):
        r = self.result
        self.finding.setText(finding(r))
        self.shaded.set_result(r)
        for card, (role, side) in zip((self.replies.first, self.replies.second), r.sides):
            title = "The answer" if len(r.sides) == 1 and role == "original" else r.names.answer(role)
            card.show_reply(title + (" (its beginning)" if side.cut else ""), _shown(side))
        self.replies.second.setVisible(len(r.sides) > 1)
        self.hint.setText(hint_text(r))
        for w in (self.finding, self.replies, self.hint):
            w.show()

    def _follow(self, y: int):
        at = self.shaded.mapTo(self.scroll.widget(), QPointF(0, y).toPoint())
        self.scroll.ensureVisible(0, at.y(), 0, 80)


def _shown(side) -> str:
    return f"{side.reply}…" if side.cut and side.reply else side.reply


def hint_text(result: InfluenceResult) -> str:
    """How to read the figures, and what they don't say."""
    text = ("80% means: without this part, each piece of the same answer is on average 80% less likely. A minus or a "
            "dotted line means that the answer is likelier without it. ")
    if len(result.sides) > 1:
        text += "Each model is tested on its own answer. " + (f"{result.names.note} " if result.names.note else "")
    if result.level == WORDS:
        text += "Leaving out a single word can also just garble the sentence, so small words sometimes count a lot. "
    return text + ("Two parts that say the same can both stay pale, because one of them is enough. This shows what the "
                   "answer depended on, not what the AI understood.")
