# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "Watch the answer form": a ladder with every layer's best guess for the next word."""
from __future__ import annotations

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QPainterPath, QPen
from PySide6.QtWidgets import QPlainTextEdit

from . import theme
from .center_tabs import ChartCard
from .charts import BROKEN, BROKEN_LONG, MIN_WIDTH, PAD, Chart, _cross, _dashes, _text
from .confidence import percent
from .experiment_page import ChipRow, ExperimentPage, text_label
from .lens import CHAT, TEXT, Guess, LensResult, estimate_seconds, finding, unsupported, watch
from .model_store import layer_of
from .reference import names_of
from .scoring import AnalysisError, cant_score

EXAMPLE = "The capital of France is"
FILL = 70           # 0-255, strength of the bars behind the words, which stay easy to read on them
WIDEST = 340        # px; a guess
MIDDLE = 32         # px between the two models


class Ladder(Chart):
    """One rung per layer, the first on top: the best guess of the original and of the edited model, each with a bar
    as long as its chance. A line joins equal guesses; different ones get a ≠."""

    looked_at = Signal(int)  # the keyboard went to the rung at this height

    def __init__(self, title: str = "", **kw):
        self.result: LensResult | None = None
        super().__init__(title, **kw)

    def set_result(self, result: LensResult | None):
        self.result = result
        self._changed()
        self.updateGeometry()

    @property
    def _sides(self):
        sides = [(role, self.result.names.title(role)) for role in ("original", "edited")]
        return sides if self.result.compared else sides[:1]

    def count(self):
        return len(self.result.rungs) if self.result else 0

    def details(self, i):
        rung, rows = self.result.rungs[i], []
        for role, name in self._sides:
            guesses: list[Guess] = getattr(rung, role)
            then = ", ".join(f"{g.word} {percent(g.chance)}" for g in guesses[1:])
            rows.append((role, f"{guesses[0].word} {percent(guesses[0].chance)}" if guesses else BROKEN_LONG,
                         name + (f", then {then}" if then else "")))
        return f"After layer {rung.layer}" + (": different guesses" if rung.differs else ""), rows

    def summary(self):
        return finding(self.result)

    # --- places
    def _row(self) -> float:
        return round(self._metrics().height()) + 12

    def _band(self) -> float:
        """Room for the line where the two part ways."""
        return round(self._metrics().height()) + 12

    def _place(self, w, h):
        fm, row = self._metrics(), self._row()
        g = self._top(w, [])
        g.w, g.h = w, h
        left = PAD + fm.horizontalAdvance(f"Layer {self.count() - 1}") + 14
        sides = len(self._sides)
        width = min(WIDEST, (w - PAD - left - MIDDLE * (sides - 1)) / sides)
        g.xs, g.cell = [left + i * (width + MIDDLE) for i in range(sides)], width
        g.right = g.xs[-1] + width
        g.heads, y = g.top, g.top + fm.height() + 6
        g.ys, g.band = [], None
        for rung in self.result.rungs:
            if rung.layer == self.result.parting:
                g.band, y = y, y + self._band()
            g.ys.append(y)
            y += row
        g.row, g.bottom = row, y
        return g

    def _height(self) -> int:
        if not self.count():
            return round(self._metrics().height() * 5) + 2 * PAD
        return round(self._place(max(self.width(), MIN_WIDTH), 0).bottom) + PAD

    def minimumSizeHint(self):
        return QSize(MIN_WIDTH, self._height())

    def sizeHint(self):
        return QSize(520, self._height())

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (event.Type.FontChange, event.Type.StyleChange):
            self.updateGeometry()

    # --- painting
    def _draw(self, p, g):
        fm = self._metrics()
        p.setFont(self._font(smaller=1))
        for (role, name), x in zip(self._sides, g.xs):
            p.setPen(theme.color(role))
            _text(p, QRectF(x, g.heads, g.cell, fm.height()), Qt.AlignLeft | Qt.AlignVCenter,
                  fm.elidedText(name, Qt.ElideRight, g.cell))
        if g.band is not None:
            self._draw_parting(p, g, fm)
        for rung, y in zip(self.result.rungs, g.ys):
            last = rung is self.result.rungs[-1]
            p.setFont(self._font(bold=last, smaller=1))
            p.setPen(theme.color("text" if last else "muted"))
            _text(p, QRectF(PAD, y, g.xs[0] - PAD, g.row), Qt.AlignLeft | Qt.AlignVCenter, f"Layer {rung.layer}")
            for (role, _name), x in zip(self._sides, g.xs):
                self._draw_guess(p, QRectF(x, y + 2, g.cell, g.row - 4), role, getattr(rung, role))
            if self.result.compared:
                middle = QRectF(g.xs[0] + g.cell, y, MIDDLE, g.row)
                if rung.differs:
                    self._draw_unequal(p, middle.center())
                else:
                    p.setPen(QPen(theme.color("border"), 2))
                    p.drawLine(QPointF(middle.left(), middle.center().y()), QPointF(middle.right(), middle.center().y()))

    def _draw_guess(self, p, r: QRectF, role: str, guesses: list[Guess]):
        shape = QPainterPath()
        shape.addRoundedRect(r, 4, 4)
        p.fillPath(shape, theme.color("surface_alt"))
        inside = r.adjusted(8, 0, -8, 0)
        if not guesses:
            _cross(p, QPointF(inside.left() + 4, r.center().y()), 4)
            p.setPen(theme.color("text"))
            _text(p, inside.adjusted(16, 0, 0, 0), Qt.AlignLeft | Qt.AlignVCenter, BROKEN)
            return
        best, fm = guesses[0], p.fontMetrics()
        bar = QPainterPath()
        bar.addRect(QRectF(r.left(), r.top(), r.width() * best.chance, r.height()))
        p.fillPath(shape.intersected(bar), theme.color(role, FILL))
        p.setPen(theme.color("text"))
        share = percent(best.chance)
        room = inside.width() - fm.horizontalAdvance(share) - 8
        _text(p, inside, Qt.AlignRight | Qt.AlignVCenter, share)
        _text(p, inside, Qt.AlignLeft | Qt.AlignVCenter, fm.elidedText(best.word, Qt.ElideRight, round(room)))

    def _draw_unequal(self, p, at: QPointF):
        p.setPen(QPen(theme.color("edited"), 2, Qt.SolidLine, Qt.RoundCap))
        for dy in (-2.5, 2.5):
            p.drawLine(at + QPointF(-5, dy), at + QPointF(5, dy))
        p.drawLine(at + QPointF(-3, 6), at + QPointF(3, -6))

    def _draw_parting(self, p, g, fm):
        """A dashed line across both models, with words in it."""
        text = "They part ways here"
        y, half = g.band + self._band() / 2, fm.horizontalAdvance(text) / 2 + 8
        middle = (g.xs[0] + g.right) / 2
        p.setPen(_dashes("edited"))
        p.drawLine(QPointF(PAD, y), QPointF(middle - half, y))
        p.drawLine(QPointF(middle + half, y), QPointF(g.right, y))
        p.setPen(theme.color("edited"))
        _text(p, QRectF(middle - half, g.band, 2 * half, self._band()), Qt.AlignCenter, text)

    def _rung(self, g, i) -> QRectF:
        return QRectF(PAD - 5, g.ys[i], g.right - PAD + 8, g.row)

    def _draw_active(self, p, g, i):
        p.setPen(QPen(theme.color("text"), 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(self._rung(g, i), 5, 5)

    def _anchor(self, g, i):
        r = self._rung(g, i)
        return QPointF(g.xs[0], r.top())

    def _mark_at(self, g, x, y):
        return next((i for i in range(len(g.ys)) if self._rung(g, i).contains(x, y)), None)

    # --- keyboard
    def _moved(self, key, order, at):
        return super()._moved({Qt.Key_Up: Qt.Key_Left, Qt.Key_Down: Qt.Key_Right}.get(key, key), order, at)

    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        if self.count() and self._cursor is not None:
            self.looked_at.emit(round(self._geometry().ys[self._cursor]))


class TextBox(QPlainTextEdit):
    """Room for three lines, also when the letters grow."""

    def __init__(self, text: str, name: str):
        super().__init__(text)
        self.setAccessibleName(name)
        self.setTabChangesFocus(True)
        self._fit()

    def _fit(self):
        margins = 2 * (self.frameWidth() + round(self.document().documentMargin())) + 12
        self.setFixedHeight(3 * self.fontMetrics().lineSpacing() + margins)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (event.Type.FontChange, event.Type.StyleChange):
            self._fit()


class LensPage(ExperimentPage):
    TITLE = "Watch the answer form"
    LEAD = ("A model works in layers, one after the other, and only the last one decides the next word. Here you see "
            "what each layer would have said if it had been the last. After an edit, or with a second model, you see "
            "both models, and the place where their guesses first part ways.")
    START = "Watch"
    REASON = "The model is being watched while it thinks…"
    COMPARES = True

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        label = text_label("Your text", "title")
        self.prompt = TextBox(EXAMPLE, "Your text")
        self.prompt.textChanged.connect(self._update)
        label.setBuddy(self.prompt)
        self.mode = ChipRow([(TEXT, "Go on with my text"), (CHAT, "Answer it like in the chat")], "What the model does")
        self.mode.chosen.connect(self._update)
        for w in (label, self.prompt, self.mode):
            self.setup_box.addWidget(w)
        self.add_start_row()

        self.finding = text_label("", "title")
        self.ladder = Ladder("Best guess for the next word", empty_text="The model is reading your text.",
                             click_hint="Click to go to this layer")
        self.ladder.clicked.connect(self._open)
        self.ladder.looked_at.connect(self._follow)
        self.hint = text_label("The longer the bar, the surer the layer is. The last layer's guess is the model's real "
                               "favourite. The chat can still write another word, because its settings add some luck. "
                               "Early layers often have nothing that looks like an answer yet. Long words are cut into "
                               "pieces, and then you see the next piece.", "muted")
        for w in (self.finding, ChartCard(self.ladder), self.hint):
            self.result_box.addWidget(w)
        self.finish_setup()

    # --- settings and run
    def why_not(self):
        return cant_score(self.store) or unsupported(self.store.model)

    def describe(self):
        if not self.prompt.toPlainText().strip():
            return "Type a few words first."
        names = names_of(self.store)
        if names.second:
            return (f"{names.start('original')} and {names.said('edited')} each read this once. "
                    f"{names.note if self.mode.value() == CHAT else ''}").rstrip()
        if any(self.store.is_changed(name) for name in self.store.edited_names()):
            return "The original and your edited model each read this once."
        return "You haven't changed any numbers yet, so you will see the original model on its own."

    def prepare(self) -> tuple[str, str]:
        text = self.prompt.toPlainText().strip()
        if not text:
            raise AnalysisError("Type a few words first.")
        return text, self.mode.value()

    def estimate(self, job, settings):
        return estimate_seconds(self.store, *settings, job.lease, job.check)

    def run(self, job, settings):
        return watch(self.store, *settings, job.lease, job.report, job.check)

    def begin(self, settings):
        text, mode = settings
        text = " ".join(text.split())
        text = text if len(text) <= 120 else f"{text[:119]}…"
        self.summary.setText(f"{'Answering' if mode == CHAT else 'Going on after'} “{text}”")
        self.finding.hide()
        self.ladder.set_result(None)

    def worth_showing(self, result):
        return bool(result.rungs)

    def headline(self):
        return finding(self.result)

    def show_result(self):
        self.finding.setText(finding(self.result))
        self.finding.show()
        self.ladder.set_result(self.result)

    # --- the ladder
    def _open(self, layer: int):
        """Go to the tensor that writes down what the attention part of this layer found."""
        self.open_tensor.emit(next(n for n in self.store.names()
                                   if layer_of(n) == layer and n.endswith("self_attn.o_proj.weight")))

    def _follow(self, y: int):
        at = self.ladder.mapTo(self.scroll.widget(), QPointF(0, y).toPoint())
        self.scroll.ensureVisible(0, at.y(), 0, 80)
