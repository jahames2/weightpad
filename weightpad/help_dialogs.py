# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Windows with something to read: problems, and the Help menu's explanations, shortcuts and about."""
from __future__ import annotations

from html import escape

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (QDialog, QHBoxLayout, QLabel, QLayout, QPlainTextEdit, QPushButton, QScrollArea,
                               QVBoxLayout, QWidget)

from . import __version__, icons, support, theme
from .widgets import text_label

EXPLAIN = (
    ("A pile of numbers", "A language model is a big pile of numbers, called weights. They are kept in tables, "
                          "called tensors. Every answer comes from calculating with them."),
    ("Attention", "Every layer first looks back at the earlier words and decides which of them matter. "
                  "Four tables do that: query, key, value and output."),
    ("Feed-forward (MLP)", "Then each layer works on what it has gathered. These are the biggest tables."),
    ("Token embeddings", "Turns every word piece into a row of numbers. Row N belongs to word piece N."),
    ("Norms", "Small tables that work like volume knobs and keep the numbers in range."),
    ("Changing numbers", "Tables have a fixed shape, so “deleting” a number sets it to 0. A single number rarely "
                         "matters. Use Tools → Bulk tools to change many at once, then chat with Compare on to see "
                         "the difference."),
    ("Your files are safe", "Edits never change the model's files. Presets only hold your list of edits, and "
                            "File → Save model as… writes a new copy."),
)


MARGINS = 24, 20, 24, 16  # of every window with something to read


def give_room(box):
    """Qt puts the text of a message box close to its edges: use the same margins as the windows here."""
    box.layout().setContentsMargins(*MARGINS)
    box.layout().setVerticalSpacing(8)


class ProblemDialog(QDialog):
    """What went wrong and what to do about it. Technical details are folded away and can be copied.

    `action` is the text of a button that solves the problem; exec() returns True when it was pressed.
    """

    WIDTH = 62  # letters

    def __init__(self, parent, title: str, text: str, details: str = "", action: str = ""):
        super().__init__(parent)
        self.setWindowTitle(title)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(*MARGINS)
        lay.setSpacing(16)
        lay.setSizeConstraint(QLayout.SetFixedSize)  # it grows and shrinks with the details
        head = QHBoxLayout()
        head.setSpacing(16)
        picture, size = QLabel(), round(1.75 * theme.icon_size())
        picture.setPixmap(icons.icon("warning", "warning").pixmap(QSize(size, size)))
        words = QVBoxLayout()
        words.setSpacing(8)
        words.addWidget(text_label(title, "heading"))
        self.text = text_label(text)
        self.text.setTextInteractionFlags(Qt.TextSelectableByMouse)
        words.addWidget(self.text)
        for label in (words.itemAt(0).widget(), self.text):
            label.setFixedWidth(theme.chars(self.WIDTH))
        head.addWidget(picture, 0, Qt.AlignTop)
        head.addLayout(words, 1)
        lay.addLayout(head)
        self.details = QPlainTextEdit(details)
        self.details.setReadOnly(True)
        self.details.setAccessibleName("Details")
        self.details.setFixedHeight(8 * theme.line_height())
        self.details.hide()
        lay.addWidget(self.details)

        row = QHBoxLayout()
        row.setSpacing(8)
        if details:
            self.more = QPushButton("Show details")
            self.more.setCheckable(True)
            self.more.toggled.connect(self._show_details)
            self.copy = QPushButton("Copy details")
            self.copy.clicked.connect(lambda: QGuiApplication.clipboard().setText(f"{title}\n{text}\n\n{details}"))
            for b in (self.more, self.copy):
                b.setAutoDefault(False)
                row.addWidget(b)
        row.addStretch(1)
        close = QPushButton("Not now" if action else "OK")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        if action:
            self.action = QPushButton(action)
            self.action.setProperty("role", "primary")
            self.action.clicked.connect(self.accept)
            row.addWidget(self.action)
        lay.addLayout(row)
        main = self.action if action else close
        main.setDefault(True)
        main.setFocus()

    def _show_details(self, on):
        self.details.setVisible(on)
        self.more.setText("Hide details" if on else "Show details")


def show_problem(parent, title: str, text: str, details: str = "", action: str = "") -> bool:
    d = ProblemDialog(parent, title, text, details, action)
    pressed = d.exec() == QDialog.Accepted
    d.deleteLater()
    return pressed


class HelpWindow(QDialog):
    """A heading, something to read, and a Close button. The rest of WeightPad stays usable."""

    def __init__(self, parent, title: str, width: int):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WA_DeleteOnClose)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(*MARGINS)
        lay.setSpacing(12)
        lay.addWidget(text_label(title, "heading"))
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page = QWidget()
        self.page = QVBoxLayout(page)
        self.page.setContentsMargins(0, 0, 8, 0)
        self.page.setSpacing(12)
        self.scroll.setWidget(page)
        lay.addWidget(self.scroll, 1)
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.close)
        lay.addWidget(close, 0, Qt.AlignRight)
        self._width = theme.chars(width)

    def present(self):
        """Show it as high as its text, or as high as the window allows."""
        self.page.addStretch(1)
        self.ensurePolished()
        for w in self.findChildren(QWidget):
            w.ensurePolished()
        room = self.parentWidget().height() if self.parentWidget() else 700
        text = self.page.totalHeightForWidth(self._width - 48 - 12)
        around = self.layout().sizeHint().height() - self.scroll.sizeHint().height()
        self.resize(self._width, min(text + around + 4, max(360, room - 40)))
        self.show()


def explain(parent):
    d = HelpWindow(parent, "What am I looking at?", 76)
    for title, text in EXPLAIN:
        part = QVBoxLayout()
        part.setSpacing(2)
        part.addWidget(text_label(title, "title"))
        part.addWidget(text_label(text, "muted"))
        d.page.addLayout(part)
    d.present()


def shortcuts(parent, rows):
    """`rows` comes from the command registry, so this list is always complete."""
    d = HelpWindow(parent, "Keyboard shortcuts", 70)
    html = "<table cellspacing='0' cellpadding='4'>" + "".join(
        f"<tr><td style='white-space: nowrap; padding-right: 20px'><b>{escape(keys)}</b></td>"
        f"<td>{escape(text)}</td></tr>" for keys, text in rows) + "</table>"
    table = QLabel(html)
    table.setTextFormat(Qt.RichText)
    table.setWordWrap(True)
    d.page.addWidget(table)
    d.present()


def about(parent):
    d = HelpWindow(parent, "About WeightPad", 66)
    head = QHBoxLayout()
    head.setSpacing(16)
    logo = QLabel()
    logo.setPixmap(icons.app_icon().pixmap(QSize(64, 64)))
    words = QVBoxLayout()
    words.setSpacing(2)
    words.addWidget(text_label(f"Version {__version__}", "title"))
    words.addWidget(text_label("Change an AI's mind, one number at a time: open a local language model, edit its "
                               "weights and chat with the result.", "muted"))
    head.addWidget(logo, 0, Qt.AlignTop)
    head.addLayout(words, 1)
    d.page.addLayout(head)
    d.page.addWidget(text_label("Copyright © 2026 jahames. Licensed under the GNU Affero General Public License, "
                                "version 3 or later (AGPL-3.0-or-later)."))
    d.page.addWidget(text_label("This program comes with ABSOLUTELY NO WARRANTY. It is free software, and you are "
                                "welcome to redistribute it under the conditions in the LICENSE file.", "muted"))
    url = support.project_url()
    source = QLabel(f'Source code: <a href="{url}">{url}</a>' if url else "The source code comes with every release.")
    source.setWordWrap(True)
    source.setOpenExternalLinks(True)
    d.page.addWidget(source)
    d.page.addWidget(text_label("The icons were drawn for this project; see NOTICE.", "muted"))
    d.present()
