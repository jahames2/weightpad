# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What stands under a reply that got stuck: what it repeats, how the AI got surer of it, and a way to try again."""
from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from . import icons, theme
from .confidence import percent
from .loops import Loop

SURER = 0.1    # by this much from the first round to the surest one, to say that the AI got surer
QUOTE = 60     # characters


class RoundBars(QWidget):
    """A bar for every round, as high as the AI was sure."""

    HEIGHT, WIDEST, NARROWEST = 36, 22, 5

    def __init__(self):
        super().__init__()
        self.sure: tuple[float, ...] = ()
        self.setMouseTracking(True)
        self.setFixedHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_sure(self, sure):
        self.sure = tuple(sure)
        self.setVisible(len(self.sure) > 1)
        self.setAccessibleName("How sure the AI was in each round: " + ", ".join(map(percent, self.sure[:20])))
        self.update()

    def step(self) -> float:
        return max(self.NARROWEST, min(self.WIDEST, self.width() / max(1, len(self.sure))))

    def shown(self) -> int:
        """How many rounds fit. The first ones are what matters: later on every round is alike."""
        return min(len(self.sure), int(self.width() / self.step()))

    def paintEvent(self, _e):
        p, step = QPainter(self), self.step()
        for i, chance in enumerate(self.sure[:self.shown()]):
            left, width = i * step, step - (2 if step >= 8 else 1)
            p.fillRect(QRectF(left, 0, width, self.height()), theme.color("surface_alt"))
            height = max(1.0, chance * self.height())
            p.fillRect(QRectF(left, self.height() - height, width, height), theme.color("warning"))

    def mouseMoveEvent(self, e):
        i = int(e.position().x() / self.step())
        if 0 <= i < self.shown():
            QToolTip.showText(e.globalPosition().toPoint(), f"Round {i + 1:,}: {percent(self.sure[i])} sure", self)
        else:
            QToolTip.hideText()


def describe(reply: str, loop: Loop) -> str:
    """What the reply repeats, and how often."""
    said = " ".join(reply[slice(*loop.rounds[0])].split())
    said = said if len(said) <= QUOTE else said[:QUOTE].rstrip() + "…"
    times = f"{len(loop.rounds):,} times in a row"
    numbers = " with only the numbers changing" if loop.counting else ""
    return (f"It says “{said}” {times}{numbers}"
            + (", and never gets out of it." if loop.to_the_end else ", then goes on.")
            + " The colour starts where it begins to repeat itself.")


def explain(loop: Loop) -> str:
    """How sure the model was, and why that makes it repeat itself."""
    if not loop.sure:
        return ""
    first, most = loop.sure[0], max(loop.sure)
    if most - first < SURER:
        return f"How sure the AI was of its words in each round: {percent(first)} in the first."
    at = next(i for i, c in enumerate(loop.sure) if c >= most - 0.01)
    return (f"The AI got surer of its words: {percent(first)} in round 1, {percent(loop.sure[at])} in round {at + 1:,}. "
            "It reads what it has written so far, so a repeat tends to make the next one likelier.")


class LoopCard(QFrame):
    def __init__(self):
        super().__init__()
        self.setObjectName("loop")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(6)
        self.title, self.what, self.why = QLabel(), QLabel(), QLabel()
        for label in (self.title, self.what, self.why):
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
        self.why.setProperty("role", "muted")
        self.bars = RoundBars()
        self.retry = QPushButton(" Try again with one change")
        self.retry.setToolTip("Write this reply again with one setting changed and everything else the same")
        self.retry.hide()
        for w in (self.title, self.what, self.bars, self.why):
            lay.addWidget(w)
        row = QHBoxLayout()
        row.addWidget(self.retry)
        row.addStretch(1)
        lay.addLayout(row)
        self.restyle()

    def show_loop(self, reply: str, loop: Loop):
        self.title.setText("The reply got stuck" if loop.to_the_end else "The reply got stuck for a while")
        self.what.setText(describe(reply, loop))
        self.bars.set_sure(loop.sure)
        self.why.setText(explain(loop))
        self.why.setVisible(bool(loop.sure))

    def restyle(self):
        self.setStyleSheet(f"QFrame#loop {{ background: {theme.hex_('bg')}; border: none; "
                           f"border-left: 3px solid {theme.hex_('warning')}; border-radius: {theme.RADIUS}px; }}")
        self.title.setStyleSheet(f"color: {theme.hex_('warning')}; font-weight: 600;")
        self.why.setStyleSheet(f"color: {theme.hex_('muted')};")
        self.retry.setIcon(icons.icon("regenerate"))
        self.bars.update()
