# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The start card and the window behind the heart button. support.py says what they may and may not do."""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QDialog, QGridLayout, QHBoxLayout, QPushButton, QVBoxLayout, QWidget

from . import icons, support, theme
from .widgets import MessageCard, icon_tile, text_label

COMING_SOON = "The Ko-fi page isn't open yet, it's coming soon. Thank you for wanting to help!"
OPENED = "Opened in your browser. Thank you!"


def _open(url: str, thanks: str) -> str:
    """Open a link; returns what to tell the user."""
    return thanks if support.open_link(url) else f"Your browser couldn't be opened. The address is {url}"


class LinkButton(QPushButton):
    """A button about supporting WeightPad. Pressing it does something and says what happened."""

    said = Signal(str)

    def __init__(self, text, icon, action, role=None):
        super().__init__(f" {text}")  # Qt puts the icon very close to the words
        self.setAccessibleName(text)
        self._icon, self._action, self._tint = icon, action, "accent_text" if role == "primary" else "text"
        if role:
            self.setProperty("role", role)
        self.setIconSize(QSize(20, 20))
        self.clicked.connect(self._act)
        theme.bus.changed.connect(self._retheme)
        self._retheme()

    def _retheme(self, *_):
        self.setIcon(icons.icon(self._icon, self._tint))

    def _act(self):
        self.said.emit(self._action())


def _donate() -> str:
    url = support.donate_url()
    return _open(url, OPENED) if url else COMING_SOON


def donate_button() -> LinkButton:
    text = "Donate on Ko-fi" if support.donate_url() else "Donate on Ko-fi (coming soon)"
    return LinkButton(text, "kofi", _donate, "primary")


def _star() -> str:
    return _open(support.project_url(), "Opened in your browser. Thank you for the star!")


def _tell_a_friend() -> str:
    QGuiApplication.clipboard().setText(support.project_url())
    return "The link is copied. Paste it anywhere you like."


class StartCard(MessageCard):
    """One friendly card at every start. The model loads behind it, so it costs no time."""

    WIDTH = 74

    def __init__(self, parent):
        super().__init__(parent, "WeightPad is free and powered by donations")
        self.tile = icon_tile(56)
        self.body.addWidget(self.tile, 0, Qt.AlignHCenter)
        self.body.addWidget(text_label("WeightPad is free and powered by donations", "heading", Qt.AlignHCenter))
        self.body.addWidget(text_label(
            "Every feature is yours, nothing is locked and nothing you do is tracked. If you enjoy WeightPad, "
            "a donation of any size helps to keep it going.", "muted", Qt.AlignHCenter))
        self.start_btn = QPushButton("Start using WeightPad")
        self.start_btn.clicked.connect(self.close_overlay)
        self.donate_btn = donate_button()
        self.donate_btn.said.connect(self._say)
        self.buttons = QGridLayout()
        self.buttons.setSpacing(12)
        self.footer.addLayout(self.buttons)
        self.note = text_label("", "heart", Qt.AlignHCenter)
        self.note.hide()
        self.footer.addWidget(self.note)
        self.stops = [self.start_btn, self.donate_btn]  # Enter starts WeightPad
        theme.bus.changed.connect(self._retheme)
        self._retheme()

    def _retheme(self, *_):
        self.tile.setPixmap(icons.icon("kofi", "heart").pixmap(QSize(32, 32)))
        self.update()

    def open(self):
        self.note.hide()
        super().open()

    def place(self):
        """Two buttons of the same size: next to each other, or below each other if the words don't fit."""
        room = min(theme.chars(self.WIDTH), self.parentWidget().width() - 2 * self.MARGIN) - 56 - 12
        beside = 2 * max(b.sizeHint().width() for b in self.stops) <= room
        self.buttons.addWidget(self.donate_btn, 0, 0)
        self.buttons.addWidget(self.start_btn, *((0, 1) if beside else (1, 0)))
        self.buttons.setColumnStretch(0, 1)
        self.buttons.setColumnStretch(1, int(beside))
        super().place()

    def _say(self, text):
        self.note.setText(text)
        self.note.show()
        self.place()


class SupportDialog(QDialog):
    """What the heart button opens."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Support WeightPad")
        self.setAttribute(Qt.WA_DeleteOnClose)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 24, 24, 16)
        lay.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(12)
        self.icon = text_label("")
        self.icon.setWordWrap(False)
        head.addWidget(self.icon)
        head.addWidget(text_label("Support WeightPad", "heading"), 1)
        lay.addLayout(head)
        lay.addWidget(text_label(
            "WeightPad is free and open source, and powered by donations. They pay for the time it takes to build "
            "and maintain it."))
        lay.addWidget(text_label("Giving is entirely up to you: WeightPad works the same either way.", "muted"))
        lay.addSpacing(4)
        self.donate_btn = donate_button()
        self.links = [self.donate_btn]
        if support.project_url():
            self.links += [LinkButton("Star on GitHub", "sparkle", _star),
                           LinkButton("Tell a friend", "copy", _tell_a_friend)]
            self.links[1].setToolTip("Opens the project page. A star helps other people find WeightPad.")
            self.links[2].setToolTip("Copies the project's link")
        for b in self.links:
            b.said.connect(self._say)
        lay.addWidget(self.donate_btn)
        if self.links[1:]:
            more = QHBoxLayout()
            more.setSpacing(theme.SPACING)
            for b in self.links[1:]:
                more.addWidget(b, 1)
            lay.addLayout(more)
        self.note = text_label("", "heart")
        self.note.setMinimumHeight(2 * theme.line_height())  # room for the answer, so nothing jumps
        lay.addWidget(self.note)
        close = QPushButton("Close")
        close.clicked.connect(self.close)
        close.setDefault(True)
        lay.addWidget(close, 0, Qt.AlignRight)
        theme.bus.changed.connect(self._retheme)
        self._retheme()

    def showEvent(self, ev):
        for w in self.findChildren(QWidget):
            w.ensurePolished()
        width = theme.chars(58)
        self.setFixedSize(width, self.layout().totalHeightForWidth(width))
        super().showEvent(ev)

    def _retheme(self, *_):
        self.icon.setPixmap(icons.icon("kofi", "heart").pixmap(QSize(32, 32)))

    def _say(self, text):
        self.note.setText(text)
