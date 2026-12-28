# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The chat panel: the conversation, side by side with the original model's if wanted, and what can be done
with it. Replies are written by chat_worker.py and drawn by chat_bubbles.py. Nothing that is said here is
stored anywhere, unless the user saves the chat to a file.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QPoint, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QTextCursor
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QMenu, QMessageBox, QPlainTextEdit,
                               QPushButton, QScrollArea, QSplitter, QToolButton, QVBoxLayout, QWidget)

from . import icons, theme
from .chat_bubbles import (MessageBubble, compare_replies, render_markdown, small_font,  # noqa: F401 - part of the API
                           unsure_color)
from .chat_settings import DEFAULT_INSTRUCTIONS, InstructionsField, SettingsCard
from .chat_worker import GenWorker, KeptPrompts
from .experiment_page import fingerprint
from .lease import StoreBusy
from .loops import Loop, Retry, retries
from .preset_io import write_atomic
from .prompting import encode_messages, model_sampling  # noqa: F401 - part of the API
from .received_view import ReceivedDialog
from .reference import Names, names_of
from .widgets import ElidedLabel

STARTERS = ("What is the capital of France?", "Write a short poem about rain.",
            "In one sentence, why is the sky blue?")
FULL_ENOUGH = 0.7  # from here on it is worth saying how much of the model's limit a chat takes up


def _count(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


@dataclass
class Turn:
    """A message the user sent, with the settings it was sent with: a model that catches up uses them too."""
    text: str
    settings: dict
    weights: object = None  # fingerprint() of the numbers that answered it


@dataclass
class Removed:
    """What a new reply took the place of, to be put back if that reply never comes."""
    at: int                       # the message it started from
    turns: list[Turn]
    left_out: dict[str, int]
    ai_bubbles: dict
    stats: dict
    instructions: dict[str, str]
    resent: str | None = None     # the message as the user changed it; None: only the reply was to be written again
    messages: dict[str, list] = field(default_factory=dict)  # pane -> the end of its history
    bubbles: dict[str, list] = field(default_factory=dict)


@dataclass
class Trying:
    """A reply that got stuck is being written again with one setting changed."""
    pane: str
    retry: Retry
    loop: Loop              # where it got stuck before
    before: float | None    # what the setting was in the settings card, if it was changed there
    edited: bool            # whether the numbers of the model changed as well since then


class ChatColumn(QWidget):
    """A titled, scrollable column of message bubbles for one model."""

    starter_chosen = Signal(str)
    closed = Signal()  # the button in its title, if it has one

    def __init__(self, title: str, stripe_role: str, empty_hint: str, starters=()):
        super().__init__()
        self.stripe_role = stripe_role
        self._bubbles: list[MessageBubble] = []
        self._stick = True  # follow new text only while the user is at the bottom

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.header = QFrame()
        self.header.setObjectName("colHeader")
        hl = QHBoxLayout(self.header)
        hl.setContentsMargins(12, 4, 12, 4)
        self.title = ElidedLabel(title)
        hl.addWidget(self.title, 1)
        self.close_btn = QToolButton()
        self.close_btn.setObjectName("colClose")
        self.close_btn.clicked.connect(self.closed)
        self.close_btn.hide()
        hl.addWidget(self.close_btn)
        lay.addWidget(self.header)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        inner = QWidget()
        self.column = QVBoxLayout(inner)
        self.column.setContentsMargins(0, 8, 4, 8)
        self.column.setSpacing(12)
        self.empty = QWidget()
        el = QVBoxLayout(self.empty)
        el.setContentsMargins(8, 24, 8, 8)
        el.setSpacing(8)
        self.hint = QLabel(empty_hint)
        self.hint.setProperty("role", "muted")
        self.hint.setWordWrap(True)
        self.hint.setAlignment(Qt.AlignCenter)
        el.addWidget(self.hint)
        el.addSpacing(8)
        self.starters = []
        for text in starters:
            b = QPushButton(text)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip("Send this question")
            b.clicked.connect(self._starter_clicked)
            self.starters.append(b)
            el.addWidget(b, 0, Qt.AlignHCenter)
        self.column.addWidget(self.empty)
        self.column.addStretch(1)
        self.divider = QLabel()  # above the first message that the model still sees
        self.divider.setObjectName("divider")
        self.divider.setWordWrap(True)
        self.divider.setAlignment(Qt.AlignCenter)
        self.divider.setFont(small_font(self.divider))
        self.divider.setParent(inner)
        self.divider.hide()
        self.scroll.setWidget(inner)
        lay.addWidget(self.scroll, 1)

        self.jump_btn = QPushButton("Jump to latest", self)
        self.jump_btn.setToolTip("You scrolled up. Click to follow the newest text again.")
        self.jump_btn.setCursor(Qt.PointingHandCursor)
        self.jump_btn.clicked.connect(self.scroll_to_bottom)
        self.jump_btn.hide()

        bar = self.scroll.verticalScrollBar()
        bar.valueChanged.connect(self._on_value)
        bar.rangeChanged.connect(self._on_range)
        self.restyle()

    def _starter_clicked(self):
        self.starter_chosen.emit(self.sender().text())

    # --- messages
    def add_message(self, bubble: MessageBubble, align_right: bool = False):
        row = QWidget()
        rl = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        if align_right:
            rl.addStretch(1)
        rl.addWidget(bubble, 0 if align_right else 1)
        bubble.row = row
        self._bubbles.append(bubble)
        self.column.insertWidget(self.column.count() - 1, row)
        self.empty.hide()
        self._limit_user_width()

    def take_out(self, n: int) -> list[MessageBubble]:
        """Remove every message after the first n, for put_back() or drop()."""
        out = self._bubbles[n:]
        for b in out:
            b.row.hide()
            self.column.removeWidget(b.row)
        del self._bubbles[n:]
        self.empty.setVisible(not self._bubbles)
        return out

    def put_back(self, bubbles: list[MessageBubble]):
        for b in bubbles:
            self.column.insertWidget(self.column.count() - 1, b.row)
            b.row.show()
            b.restyle()  # the theme may have changed meanwhile
        self._bubbles += bubbles
        self.empty.setVisible(not self._bubbles)
        self._limit_user_width()

    @staticmethod
    def drop(bubbles: list[MessageBubble]):
        for b in bubbles:
            b.row.setParent(None)
            b.row.deleteLater()

    def keep_first(self, n: int):
        """Drop every message after the first n."""
        self.drop(self.take_out(n))

    def bubbles(self) -> list[MessageBubble]:
        return list(self._bubbles)

    def toPlainText(self) -> str:
        return "\n\n".join(b.plain_text() for b in self._bubbles)

    def clear(self):
        self.keep_first(0)
        self.set_left_out(0)
        self._stick = True

    def set_left_out(self, turns: int):
        """Draw a line above the first message the model still sees."""
        self.column.removeWidget(self.divider)
        show = 0 < 2 * turns < len(self._bubbles)
        if show:
            self.column.insertWidget(self.column.indexOf(self._bubbles[2 * turns].row), self.divider)
            self.divider.setText("The model no longer sees what is above this line: the chat got longer than it can "
                                 "read at once.")
        self.divider.setVisible(show)

    # --- scrolling
    def _at_bottom(self) -> bool:
        bar = self.scroll.verticalScrollBar()
        return bar.value() >= bar.maximum() - 4

    def _on_value(self, _v):
        self._stick = self._at_bottom()
        self._update_jump()

    def _on_range(self, _lo, _hi):
        if self._stick:
            self.scroll_to_bottom()
        self._update_jump()

    def scroll_to_bottom(self):
        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())
        self._stick = True
        self._update_jump()

    def _edges(self) -> list[int]:
        """Where each message starts, from the top of the column to its end."""
        return [0, *(b.row.y() for b in self._bubbles[1:]), self.scroll.widget().height()]

    def follow(self, other: "ChatColumn"):
        """Show the same message as another column, at the same place inside it.

        The place is the top of the view at the very top, its bottom at the very bottom, and in between
        something in between, so both columns reach their ends together however long the replies are.
        """
        theirs, ours = other._edges(), self._edges()
        bar, their_bar = self.scroll.verticalScrollBar(), other.scroll.verticalScrollBar()
        if their_bar.maximum():
            place = their_bar.value() * theirs[-1] / their_bar.maximum()
            if len(theirs) != len(ours):  # one model still has messages to answer
                target = place * ours[-1] / theirs[-1]
            else:
                i = max(k for k in range(len(theirs) - 1) if k == 0 or theirs[k] <= place)
                share = (place - theirs[i]) / max(1, theirs[i + 1] - theirs[i])
                target = ours[i] + share * (ours[i + 1] - ours[i])
            bar.setValue(round(target * bar.maximum() / max(1, ours[-1])))
        self._stick = other._stick
        self._update_jump()

    def _update_jump(self):
        show = not self._at_bottom() and self.scroll.verticalScrollBar().maximum() > 0
        self.jump_btn.setVisible(show)
        if show:
            self._place_jump()

    def _place_jump(self):
        self.jump_btn.adjustSize()
        r = self.scroll.geometry()
        self.jump_btn.move(r.x() + (r.width() - self.jump_btn.width()) // 2,
                           r.y() + r.height() - self.jump_btn.height() - 12)
        self.jump_btn.raise_()

    def _limit_user_width(self):
        cap = max(160, int(self.scroll.viewport().width() * 0.88))
        for b in self._bubbles:
            if b.speaker_role == "you":
                b.setMaximumWidth(cap)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._limit_user_width()
        if self.jump_btn.isVisible():
            self._place_jump()

    # --- theme
    def restyle(self):
        stripe = theme.hex_(self.stripe_role)
        self.header.setStyleSheet(
            f"QFrame#colHeader {{ background: {theme.hex_('surface_alt')}; border: none; "
            f"border-left: 3px solid {stripe}; border-radius: 4px; }}"
            f"QFrame#colHeader QLabel {{ background: transparent; color: {stripe}; font-weight: 600; }}")
        self.divider.setStyleSheet(f"QLabel#divider {{ color: {theme.hex_('muted')}; padding: 0 0 8px 0; "
                                   f"border: none; border-bottom: 1px dashed {theme.hex_('muted')}; }}")
        side = self.title.sizeHint().height()  # no taller than the words, or the two titles wouldn't line up
        self.close_btn.setFixedSize(side, side)
        self.close_btn.setIconSize(QSize(side - 4, side - 4))
        self.close_btn.setStyleSheet("QToolButton#colClose { padding: 0; }")
        self.close_btn.setIcon(icons.icon("close"))
        self.jump_btn.setIcon(icons.icon("arrow-down"))
        for b in self._bubbles:
            b.restyle()


class ChatInput(QPlainTextEdit):
    """Multi-line input: Enter sends, Shift+Enter adds a newline, grows up to MAX_LINES."""

    submitted = Signal()
    escaped = Signal()
    MAX_LINES = 6

    def __init__(self):
        super().__init__()
        self.setAccessibleName("Your message")
        self.setTabChangesFocus(True)
        self.textChanged.connect(self._fit_height)
        self._fit_height()

    def text(self) -> str:
        return self.toPlainText()

    def setText(self, text: str):
        self.setPlainText(text)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Return, Qt.Key_Enter) and not e.modifiers() & Qt.ShiftModifier:
            self.submitted.emit()
        elif e.key() == Qt.Key_Escape:
            self.escaped.emit()
        else:
            super().keyPressEvent(e)

    def _fit_height(self):
        needed = max(1, math.ceil(self.document().size().height()))
        lines = min(self.MAX_LINES, needed)
        # below the largest height everything is visible, whatever rounding makes a scroll bar think
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded if needed > lines else Qt.ScrollBarAlwaysOff)
        self.setFixedHeight(self.height_for(lines))

    def height_for(self, lines: int) -> int:
        pad = 2 * math.ceil(self.document().documentMargin()) + 12  # + stylesheet padding and border
        return lines * math.ceil(self.fontMetrics().lineSpacing()) + pad

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() in (e.Type.FontChange, e.Type.StyleChange):
            self._fit_height()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_height()  # wrapping changes with the width


# ------------------------------------------------------------------------------ panel
class ChatPanel(QWidget):
    busy_changed = Signal(bool)
    status = Signal(str)
    settings_changed = Signal()  # anything settings() returns
    stop_comparing = Signal()    # with the second model

    INDICATOR_REFRESH_MS = 250

    def __init__(self, store):
        super().__init__()
        self.store = store
        self.worker = None
        self.kept = KeptPrompts()
        self._lease = None
        self._error = None
        self._editing: int | None = None  # which message is being changed
        self._draft = ""                  # what was in the box before that
        self.complete = False             # whether the newest message got every reply in full
        self._last_reply = None           # the reply that is being written again, and what to say if it stays the same
        self._removed: Removed | None = None  # what the reply that is being written, or was broken off, replaces
        self._trying: Trying | None = None
        self.reset_histories()
        self._ai_bubbles: dict[str, MessageBubble] = {}
        self._stats: dict[str, object] = {}         # pane -> ReplyInfo of the newest reply
        self._read: dict[str, tuple[int, int]] = {}  # pane -> (tokens read, tokens to read)
        self._active = "edited"
        self._syncing = False
        self._theme_stale = True

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 8)
        lay.setSpacing(8)

        top = self._top = QHBoxLayout()
        top.setSpacing(4)
        self.compare = QAction("Compare with original", self, checkable=True)  # its button is in the toolbar
        self.compare.toggled.connect(self._toggle_compare)
        self.title = QLabel("Chat")
        self.title.setProperty("role", "title")
        top.addWidget(self.title)
        top.addSpacing(8)
        self.mark_differences = QCheckBox(self.MARK)
        self.mark_differences.setAccessibleName(self.MARK)
        self.mark_differences.setToolTip(self.MARK_TIP)
        self.mark_differences.setChecked(True)
        self.mark_differences.toggled.connect(self._show_differences)
        self.mark_differences.hide()
        top.addWidget(self.mark_differences)
        top.addStretch()
        self.sure_btn = QPushButton("How sure")
        self.sure_btn.setCheckable(True)
        self.sure_btn.setToolTip("Shade each word by how sure the AI was, and point at one to see what it nearly said.\n"
                                 "The percentages are the model's own, before Settings such as temperature.")
        self.sure_btn.toggled.connect(self._toggle_sure)
        self.settings_btn = QPushButton("Settings")
        self.settings_btn.setCheckable(True)
        self.settings_btn.toggled.connect(self._toggle_settings)
        self.export_btn = QPushButton("Save")
        self.export_btn.clicked.connect(self.export_chat)
        self.new_btn = QPushButton("New chat")
        self.new_btn.clicked.connect(self.clear)
        for b, name in ((self.sure_btn, "Show how sure the AI was"), (self.settings_btn, "Reply settings"),
                        (self.export_btn, "Save this chat"), (self.new_btn, "New chat")):
            b.setProperty("role", "flat")
            b.setAccessibleName(name)
            b.full_text = f" {b.text()}"  # Qt puts the icon very close to the words
            b.setMinimumHeight(28)
            top.addWidget(b)
        lay.addLayout(top)

        self.sure_legend = QLabel()
        self.sure_legend.setWordWrap(True)
        self.sure_legend.setProperty("role", "muted")
        self.sure_legend.hide()
        lay.addWidget(self.sure_legend)

        self.instructions = InstructionsField()
        lay.addWidget(self.instructions)

        self.format_note = QLabel()  # a second model that is asked in another way than it is used to
        self.format_note.setTextFormat(Qt.PlainText)
        self.format_note.setWordWrap(True)
        self.format_note.setProperty("role", "muted")
        self.format_note.hide()
        lay.addWidget(self.format_note)

        self.panes = {
            "edited": ChatColumn("Edited model", "edited", "Ask the model something to see what your edits do. "
                                 "Type below, or start with one of these:", STARTERS),
            "original": ChatColumn("Original model", "original", self.ORIGINAL_HINT),
        }
        self.panes["edited"].starter_chosen.connect(self._send_starter)
        self.split = QSplitter(Qt.Horizontal)
        for col in self.panes.values():
            col.setMinimumWidth(120)  # the same for both, so that they can be equally wide
            self.split.addWidget(col)
        self.split.setChildrenCollapsible(False)
        self.box_o = self.panes["original"]
        self.box_o.closed.connect(self.stop_comparing)
        self.box_o.hide()
        self.panes["edited"].header.hide()  # with one model there is nothing to tell apart
        lay.addWidget(self.split, 1)
        for key, col in self.panes.items():
            col.scroll.verticalScrollBar().valueChanged.connect(lambda _v, k=key: self._sync_scroll(k))

        self.indicator = QLabel()
        self.indicator.setProperty("role", "muted")
        self.indicator.setWordWrap(True)
        self.indicator.hide()
        lay.addWidget(self.indicator)
        self.context_label = QLabel()  # how full the chat is
        self.context_label.setProperty("role", "warning")
        self.context_label.setWordWrap(True)
        self.context_label.hide()
        lay.addWidget(self.context_label)

        self.ended = QWidget()  # a new reply that didn't come, and what became of the messages it was to replace
        bar = QHBoxLayout(self.ended)
        bar.setContentsMargins(0, 0, 0, 0)
        bar.setSpacing(12)
        self.ended_text = QLabel()
        self.ended_text.setTextFormat(Qt.PlainText)
        self.ended_text.setWordWrap(True)
        bar.addWidget(self.ended_text, 1)
        self.bring_back = QPushButton("Bring them back")
        self.bring_back.setToolTip("Put back the messages as they were before the new reply")
        self.bring_back.clicked.connect(self._bring_back)
        bar.addWidget(self.bring_back, 0, Qt.AlignTop)
        self.ended.hide()
        lay.addWidget(self.ended)

        self.edit_bar = QWidget()
        bar = QHBoxLayout(self.edit_bar)
        bar.setContentsMargins(0, 0, 0, 0)
        note = QLabel("You are changing an earlier message. Sending it replaces it and everything after it.")
        note.setWordWrap(True)
        bar.addWidget(note, 1)
        cancel = self.cancel_edit_btn = QPushButton("Cancel")
        cancel.setToolTip("Leave the conversation as it is (Esc)")
        cancel.clicked.connect(self.cancel_edit)
        bar.addWidget(cancel, 0, Qt.AlignTop)
        self.edit_bar.hide()
        lay.addWidget(self.edit_bar)

        inp = QHBoxLayout()
        inp.setSpacing(8)
        self.input = ChatInput()
        self.input.submitted.connect(self.send)
        self.input.escaped.connect(self.cancel_edit)
        self.input.textChanged.connect(self.refresh_state)
        self.send_btn = QPushButton(" Send")
        self.send_btn.setProperty("role", "primary")
        self.send_btn.clicked.connect(self.send)
        self.stop_btn = QPushButton(" Stop")
        self.stop_btn.clicked.connect(self.stop)
        self.stop_btn.hide()
        inp.addWidget(self.input, 1)
        inp.addWidget(self.send_btn, 0, Qt.AlignBottom)
        inp.addWidget(self.stop_btn, 0, Qt.AlignBottom)
        lay.addLayout(inp)

        self.settings_card = SettingsCard(self, self.settings_btn)
        self.settings_card.closed.connect(self._settings_closed)
        rows = self.settings_card.rows
        self.max_tokens, self.temp, self.seed = (rows[k].box for k in ("max_tokens", "temperature", "seed"))
        self.settings_card.changed.connect(self._settings_moved)
        self.instructions.changed.connect(self._settings_moved)

        self._indicator_timer = QTimer(self, interval=self.INDICATOR_REFRESH_MS)
        self._indicator_timer.timeout.connect(self._update_indicator)

        theme.bus.changed.connect(self._restyle)
        self._restyle()
        store.on_busy_changed(self.refresh_state)
        self._settings_moved()
        self.refresh_state()

    MARK = "Mark differences"
    MARK_TIP = "Highlight the words that aren't the same in both replies"
    ORIGINAL_HINT = "The untouched model's replies appear here."

    # --- settings
    def settings(self) -> dict:
        """For presets and the session file: only settings, never what was said."""
        text = self.instructions.text()
        return {**self.settings_card.for_preset(), **({"instructions": text} if text != DEFAULT_INSTRUCTIONS else {})}

    def apply_settings(self, s):
        self.settings_card.apply(s)
        self.instructions.set_text(s.get("instructions", DEFAULT_INSTRUCTIONS))

    def _reply_settings(self) -> dict:
        """Everything the next reply is written with."""
        s = {**self.settings_card.values(), "instructions": self.instructions.text()}
        if s.pop("new_seed"):
            s["seed"] = random.randrange(2**31)
        return s

    def _toggle_settings(self, on):
        if on:
            self.settings_card.open()
        else:
            self.settings_card.hide()

    def _settings_closed(self):
        self.settings_btn.setChecked(False)

    def _settings_moved(self):
        self.settings_btn.setToolTip(f"How the model answers: length, randomness and seed.\n"
                                     f"Now {self.settings_card.summary()}")
        self.settings_changed.emit()

    # --- history / state
    def reset_histories(self):
        self.turns: list[Turn] = []  # every answered message; a pane's history always has the first few of these
        self.left_out = {"edited": 0, "original": 0}  # how many of them the model no longer sees
        self.histories = {k: [{"role": "system", "content": DEFAULT_INSTRUCTIONS}] for k in ("edited", "original")}

    def clear(self):
        """Start a new chat. Called too when the model is closed, so nothing of it may stay in memory."""
        if self.worker:
            return
        self.cancel_edit()
        self._forget_removed()
        self.reset_histories()
        self.kept.clear()
        for p in self.panes.values():
            p.clear()
        self._ai_bubbles.clear()
        self._stats.clear()
        self._update_original_hint()
        self._update_context()
        self.refresh_state()

    def busy(self):
        return self.worker is not None

    # --- which models answer
    @property
    def second(self):
        """The model to compare with, or None if that is the open model's own original."""
        return getattr(self.store, "second", None)

    def _titles(self) -> dict[str, str]:
        """What the models are called, above the columns and in a saved chat."""
        names = names_of(self.store) if self.second else Names()
        return {"edited": names.edited, "original": names.original}

    def second_changed(self):
        """Another model is compared with now. Its column starts again: it didn't say what is in there."""
        if self.worker:
            return
        pane = "original"
        self.kept.clear()
        self.histories[pane] = self.histories[pane][:1]
        self.left_out[pane] = 0
        self.panes[pane].clear()
        self._ai_bubbles.pop(pane, None)
        self._stats.pop(pane, None)
        old = self._removed
        if old:  # messages that can still be brought back
            self.panes[pane].drop(old.bubbles[pane])
            old.bubbles[pane], old.messages[pane], old.left_out[pane] = [], [], 0
            old.ai_bubbles.pop(pane, None)
            old.stats.pop(pane, None)
        self._show_state()
        self.refresh_state()

    def _name_columns(self):
        titles, second, comparing = self._titles(), self.second, self.compare.isChecked()
        for pane, col in self.panes.items():
            if col.title.full_text() != titles[pane]:
                col.title.setText(titles[pane])
        button = self.box_o.close_btn
        button.setVisible(second is not None)
        button.setEnabled(not self.store.busy_reason)
        if second is not None:
            button.setToolTip(f"Stop comparing with {second.name}")
            button.setAccessibleName(button.toolTip())
            self.format_note.setText(names_of(self.store).note)
        self.format_note.setVisible(comparing and second is not None and bool(self.format_note.text()))

    def _answered(self, pane) -> int:
        return sum(m["role"] == "assistant" for m in self.histories[pane])

    def _update_original_hint(self):
        behind = len(self.turns) - self._answered("original")
        hint, name = self.ORIGINAL_HINT, "The untouched model"
        if self.second is not None:
            name = self.second.name
            hint = f"The replies of {name} appear here."
        if behind:
            hint = (f"{name} will answer your {_count(behind, 'earlier message')} first, "
                    "so both models have had the same conversation.")
        self.panes["original"].hint.setText(hint)

    def refresh_state(self, *_):
        """Enable/disable what can be done now and say why not, in tooltips and the input placeholder."""
        loaded = bool(getattr(self.store, "loaded", False))
        self._name_columns()
        opening = not loaded and self.store.busy_kind == "load"
        self.settings_card.set_model(getattr(self.store, "model", None))
        busy = self.busy()
        has_text = bool(self.input.text().strip())
        other = None if busy else self.store.busy_reason  # loading, saving, measuring...
        self.send_btn.setEnabled(loaded and not busy and not other and has_text)
        if busy:
            tip = "A reply is being written. Wait for it to finish, or press Stop."
        elif other:
            tip = f"{other}. You can send this when that's finished."
        elif not loaded:
            tip = "No model is loaded yet. Open one from the File menu first."
        elif not has_text:
            tip = "Type a message first."
        else:
            tip = "Send the message (Enter)"
        self.send_btn.setToolTip(tip)
        self.send_btn.setVisible(not busy)
        self.stop_btn.setVisible(busy)
        self.stop_btn.setEnabled(busy)
        self.stop_btn.setToolTip("Stop writing the reply" if busy else "Nothing is being written right now.")
        self.new_btn.setEnabled(not busy)
        self.new_btn.setToolTip("Wait for the reply, or press Stop" if busy else "Clear the conversation")
        self.export_btn.setEnabled(bool(self.turns) and not busy)
        self.export_btn.setToolTip("Save this chat as a Markdown or text file" if self.turns else
                                   "Save this chat as a file. There is nothing to save yet.")
        for b in self.panes["edited"].starters:
            b.setVisible(loaded)
            b.setEnabled(not busy and not other)
        self.panes["edited"].hint.setText("Ask something, and both models answer. Type below, or start with one of "
                                          "these:" if loaded and self.second is not None and self.compare.isChecked()
                                          else
                                          "Ask the model something to see what your edits do. Type below, or start "
                                          "with one of these:" if loaded else
                                          "The model is being opened. You can chat with it here in a moment." if opening
                                          else "Open a model first. Then you can chat with it here and see what your "
                                          "edits do.")
        locked = busy or bool(other)
        for col in self.panes.values():
            for bubble in col.bubbles():
                bubble.set_locked(locked)
        self.bring_back.setEnabled(not locked)
        self.input.setPlaceholderText("Message the model…" if loaded else
                                      "Opening the model…" if opening else "No model loaded yet")
        self.input.setToolTip("Enter sends · Shift+Enter starts a new line" if loaded
                              else "Open a model from the toolbar or the File menu to start chatting")

    def showEvent(self, e):
        super().showEvent(e)
        self.refresh_state()
        self._fit_header()
        if self._theme_stale:
            self._restyle()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit_header()
        self._arrange_columns()
        if self.settings_card.isVisible():
            self.settings_card.place()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == e.Type.FontChange and hasattr(self, "settings_card"):
            self._fit_header()

    def _fit_header(self):
        """The most words that fit: all, then icons for the buttons, then no title and a shorter name for the box.
        At worst the box has none: its tooltip still says what it does."""
        width = max(b.sizeHint().width() for b in (self.send_btn, self.stop_btn))
        for b in (self.send_btn, self.stop_btn):  # one takes the place of the other, so nothing may move
            b.setMinimumSize(width, self.input.height_for(1))  # as tall as the box beside it
        margins = self.layout().contentsMargins()
        room = self.width() - margins.left() - margins.right()
        buttons = (self.sure_btn, self.settings_btn, self.export_btn, self.new_btn)
        comparing = self.compare.isChecked()
        for words, title, name in ((True, True, self.MARK), (False, True, self.MARK), (False, False, self.MARK),
                                   (False, False, "Differences"), (False, False, "Marks"), (False, False, "")):
            for b in buttons:
                b.setText(b.full_text if words else "")
            self.title.setVisible(title or not comparing)
            self.mark_differences.setText(name)
            left = [w for w in (self.title, self.mark_differences) if not w.isHidden()]
            if sum(w.sizeHint().width() + 4 for w in (*left, *buttons)) + 12 <= room:
                break

    # --- how sure the model was
    def _toggle_sure(self, on):
        self.sure_legend.setVisible(on)
        self.mark_differences.setEnabled(not on)
        self.mark_differences.setToolTip("Switch off “How sure” to see these marks" if on else self.MARK_TIP)
        for col in self.panes.values():
            for bubble in col.bubbles():
                bubble.set_shaded(on)

    def _draw_legend(self):
        """The shades and what they mean, in the colours of the theme."""
        shades = " ".join(f'<span style="color:{theme.hex_("text")}; background-color:{unsure_color(chance)};">'
                          f'&nbsp;{words}&nbsp;</span>'
                          for chance, words in ((1, "certain"), (0.7, "fairly sure"), (0.2, "unsure"), (0, "a guess")))
        self.sure_legend.setText(f"{shades}&nbsp; Point at a word to see what the AI nearly said.")

    # --- compare
    def _toggle_compare(self, on):
        self.box_o.setVisible(on)
        self.panes["edited"].header.setVisible(on)
        self.mark_differences.setVisible(on)
        self._fit_header()
        if on:
            self._arrange_columns()
            self.split.setSizes([1000, 1000])
            self._update_original_hint()
        self._show_differences()
        self._update_context()
        self.refresh_state()

    @staticmethod
    def width_to_compare() -> int:
        """How wide this panel should be for two columns that read well."""
        return 2 * theme.chars(38) + 40

    def _arrange_columns(self):
        """Side by side, or below each other where two columns would only hold a few words per line."""
        narrow = self.width() < 2 * theme.chars(22) + 24
        side = Qt.Vertical if narrow and self.compare.isChecked() else Qt.Horizontal
        if self.split.orientation() != side:
            self.split.setOrientation(side)
            self.split.setSizes([1000, 1000])

    def _show_differences(self, *_):
        """Say under each pair of replies how they differ, and mark where."""
        on, mark = self.compare.isChecked(), self.mark_differences.isChecked()
        edited, original = (self.panes[k].bubbles()[1::2] for k in ("edited", "original"))
        done = self._answered("original") if on else 0
        for i, bubble in enumerate(edited):
            if i >= done:
                bubble.set_difference("")
                continue
            other = original[i]
            if other.difference is None:  # neither reply can change any more
                other.difference = compare_replies(bubble.text(), other.text())
            d = other.difference
            bubble.set_difference(d.verdict, d.edited if mark else ())
            other.set_difference(d.verdict, d.original if mark else ())

    def _sync_scroll(self, src_key):
        """Keep both columns at the same place in the conversation while comparing."""
        if self._syncing or not self.box_o.isVisible():
            return
        self._syncing = True
        try:
            self.panes["original" if src_key == "edited" else "edited"].follow(self.panes[src_key])
        finally:
            self._syncing = False

    # --- sending
    def send(self):
        text = self.input.text().strip()
        if not text or self.worker or not self.store.loaded:
            return
        at = self._editing
        if self._start(Turn(text, self._reply_settings()), at):
            if self._removed:
                self._removed.resent = text
            self._editing = None
            self.edit_bar.hide()
            self.input.setText(self._draft)
            self._draft = ""

    def _send_starter(self, text):
        self.input.setText(text)
        self.send()

    def edit_message(self, bubble):
        """Put an earlier message in the box, to be sent again from there."""
        if self.worker:
            return
        at = self.panes["edited"].bubbles().index(bubble) // 2
        if self._editing is None:
            self._draft = self.input.text()
        self._editing = at if at < len(self.turns) else None  # one that got no reply isn't part of the chat
        self.edit_bar.setVisible(self._editing is not None)
        self.input.setText(bubble.text())
        self.input.moveCursor(QTextCursor.End)
        self.input.setFocus()

    def cancel_edit(self):
        if self._editing is None:
            return
        self._editing = None
        self.edit_bar.hide()
        self.input.setText(self._draft)
        self._draft = ""

    def regenerate(self):
        """Write the last reply again: differently if nothing changed since, and otherwise with the same
        luck, so that what the user changed is all that makes a difference."""
        if self.worker or not self.turns or not self.store.loaded:
            return
        self.cancel_edit()
        old, at = self.turns[-1], len(self.turns) - 1
        reply, settings = self.histories["edited"][-1]["content"], self._reply_settings()
        same = old.weights == fingerprint(self.store) and all(
            settings[k] == v for k, v in old.settings.items() if k != "seed")
        if same and settings["temperature"] > 0:
            settings["seed"] = random.randrange(2**31)
        if self._start(Turn(old.text, settings), at):
            if not same:
                self._last_reply = reply, "The same reply as before: what you changed makes no difference to it."
            elif not settings["temperature"]:
                self._last_reply = reply, ("The same reply again, because the temperature is 0. Raise it in Settings "
                                           "to get different ones.")

    # --- getting a reply out of a loop
    def _offer_retries(self, bubble):
        """What to change for another try, under the button that asked for it."""
        pane = next(k for k, col in self.panes.items() if bubble in col.bubbles())
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        menu.setAttribute(Qt.WA_DeleteOnClose)
        for r in retries(self.turns[-1].settings):
            action = menu.addAction(r.name[0].upper() + r.name[1:])
            action.setToolTip(r.why + ("" if r.value is None else " It stays that way in Settings."))
            action.triggered.connect(lambda _on=False, r=r: self.retry(pane, r))
        button = bubble.loop_card.retry
        menu.popup(button.mapToGlobal(QPoint(0, button.height())))
        return menu

    def retry(self, pane: str, change: Retry):
        """Write the last reply again with everything as it was but one setting."""
        if self.worker or not self.turns or not self.store.loaded:
            return
        bubble, old = self.panes[pane].bubbles()[-1], self.turns[-1]
        loop, reply = bubble.loop(), self.histories["edited"][-1]["content"]
        if loop is None:
            return
        self.cancel_edit()
        new = random.randrange(2**31) if change.value is None else change.value
        if not self._start(Turn(old.text, {**old.settings, change.key: new}), len(self.turns) - 1):
            return
        before = None
        if change.value is not None:
            box = self.settings_card.rows[change.key].box
            before = box.value()
            box.setValue(change.value)
        self._trying = Trying(pane, change, loop, before, old.weights != self.turns[-1].weights)
        self._last_reply = reply, "The same reply as before: what you changed makes no difference to it."

    def _undo_setting(self, tried: Trying):
        """The old reply is back, so the setting goes back too, unless the user has changed it since."""
        box = self.settings_card.rows[tried.retry.key].box
        if tried.before is not None and abs(box.value() - tried.retry.value) < 1e-9:
            box.setValue(tried.before)

    def _say_tried(self, tried: Trying):
        with_ = f"With {tried.retry.name}" + (" and your newer edits" if tried.edited else "")
        loop = self.panes[tried.pane].bubbles()[-1].loop()
        if loop is None:
            text = f"{with_}, the reply no longer gets stuck."
        elif loop.to_the_end:
            text = f"{with_}, the reply still gets stuck. Try another change."
        else:
            text = f"{with_}, the reply still repeats itself for a while, but gets out of it."
        self._say_ended(text, False, True)
        self.bring_back.setText("Bring the old one back")

    def _cut_back(self, n: int) -> Removed:
        """Take out everything after the first n messages and their replies."""
        out = Removed(n, self.turns[n:], dict(self.left_out), self._ai_bubbles, self._stats,
                      {pane: h[0]["content"] for pane, h in self.histories.items()})
        del self.turns[n:]
        for pane, col in self.panes.items():
            keep = min(n, self._answered(pane))
            out.messages[pane] = self.histories[pane][1 + 2 * keep:]
            del self.histories[pane][1 + 2 * keep:]
            out.bubbles[pane] = col.take_out(2 * keep)  # also takes out messages that never got a reply
            if self.left_out[pane] > keep:
                self.left_out[pane] = 0
                col.set_left_out(0)
        return out

    def show_received(self, bubble):
        """The exact text a reply is an answer to."""
        if self.store.loaded:
            ReceivedDialog(self.store.tokenizer, bubble.received, self).exec()

    def _put_back(self, old: Removed):
        """Make the chat what it was before _cut_back(): the messages, their replies and what the model sees of them."""
        self._drop(self._cut_back(old.at))
        self.turns += old.turns
        self.left_out.update(old.left_out)
        self._ai_bubbles, self._stats = old.ai_bubbles, old.stats
        for pane, col in self.panes.items():
            self.histories[pane][0]["content"] = old.instructions[pane]
            self.histories[pane] += old.messages[pane]
            col.put_back(old.bubbles[pane])
            for bubble in old.bubbles[pane]:  # it may have been switched on or off meanwhile
                bubble.set_shaded(self.sure_btn.isChecked())
            col.set_left_out(old.left_out[pane])
            col.scroll_to_bottom()

    def _drop(self, old: Removed):
        for pane, col in self.panes.items():
            col.drop(old.bubbles[pane])

    def _forget_removed(self):
        if self._removed:
            self._drop(self._removed)
            self._removed = None
        self._trying = None
        self.ended.hide()

    def _bring_back(self):
        """Exchange a reply that ended early for the messages it replaced."""
        self.cancel_edit()
        old, self._removed = self._removed, None
        self._put_back(old)
        if self._trying:
            self._undo_setting(self._trying)
            self._trying = None
        self.ended.hide()
        self._show_state()
        self.refresh_state()
        self.input.setFocus()

    def _say_ended(self, text: str, warn: bool, offer: bool):
        self.ended_text.setText(text)
        self.ended_text.setProperty("role", "warning" if warn else "muted")
        theme.repolish(self.ended_text)
        self.bring_back.setVisible(offer)
        self.bring_back.setText("Bring them back")
        self.ended.show()

    def _start(self, turn: Turn, at: int | None = None) -> bool:
        """Send a message, in place of message `at` and all after it if given. False if the model is in use."""
        try:
            self._lease = self.store.acquire("chat", "A reply is being written")
        except StoreBusy as ex:
            self.status.emit(f"{ex.reason}. Try again when that's finished.")
            return False
        self._forget_removed()
        removed = self._cut_back(len(self.turns) if at is None else at)
        if at is None:
            self._drop(removed)
        else:
            self._removed = removed
        turn.weights = fingerprint(self.store)
        compare = self.compare.isChecked()
        self.turns.append(turn)
        self._ai_bubbles, self._stats = {}, {}
        self._read.clear()
        self._error = self._last_reply = None
        self._active = "edited"
        self._queue = []
        self._ask("edited", turn)
        first = turn
        if compare:
            first, *self._queue = self.turns[self._answered("original"):]
            self._ask("original", first)
        self.worker = GenWorker(self.store, self.histories, compare, turn.settings, self._lease,
                                [(t.text, t.settings) for t in self._queue], original_settings=first.settings,
                                kept=self.kept, left_out=self.left_out)
        self.worker.token.connect(self._on_token)
        self.worker.reading.connect(self._on_reading)
        self.worker.left_out.connect(self._on_left_out)
        self.worker.writing.connect(self._on_writing)
        self.worker.pane_done.connect(self._pane_done)
        self.worker.failed.connect(self._on_failed)
        self.worker.finished_all.connect(self._finished)
        self._mark_latest()
        self.refresh_state()
        self.busy_changed.emit(True)
        self.status.emit("Thinking… (edits are locked until the reply finishes)")
        self._update_indicator()
        self._indicator_timer.start()
        self.worker.start()
        return True

    def _ask(self, pane, turn: Turn):
        """Show a user message and an empty reply in a pane, and add the message to its history."""
        self.histories[pane][0]["content"] = turn.settings["instructions"]
        self.histories[pane].append({"role": "user", "content": turn.text})
        user = MessageBubble("you", "You")
        user.set_text(turn.text)
        user.edit_btn.setVisible(pane == "edited")
        user.edit_requested.connect(self.edit_message)
        ai = MessageBubble("ai", "AI")
        ai.difference = None
        ai.set_waiting(True)
        ai.set_shaded(self.sure_btn.isChecked())
        ai.regenerate_requested.connect(self.regenerate)
        ai.received_wanted.connect(self.show_received)
        ai.retry_requested.connect(self._offer_retries)
        self.panes[pane].add_message(user, align_right=True)
        self.panes[pane].add_message(ai)
        self._ai_bubbles[pane] = ai
        self.panes[pane].scroll_to_bottom()

    def _mark_latest(self):
        """The newest reply shows its buttons all the time, so that they are easy to find."""
        for pane, col in self.panes.items():
            replies = col.bubbles()[1::2]
            for i, b in enumerate(replies):
                last = i == len(replies) - 1 and i < self._answered(pane)
                b.set_latest(last, last and pane == "edited")

    def _on_reading(self, pane, done, total):
        self._active = pane
        self._read[pane] = done, total

    def _on_writing(self, pane, info):
        self._active = pane
        self._stats[pane] = info

    def _on_token(self, pane, piece):
        self._active = pane
        bubble = self._ai_bubbles.get(pane)
        if bubble:
            bubble.append(piece)

    def _on_left_out(self, pane, turns):
        self.left_out[pane] = turns
        self.panes[pane].set_left_out(turns)
        self._update_context()

    def _on_failed(self, msg):
        self._error = msg

    def _pane_done(self, pane, out):
        self.histories[pane].append({"role": "assistant", "content": out})
        bubble, info = self._ai_bubbles.get(pane), self._stats.get(pane)
        if bubble:
            bubble.set_waiting(False)
            bubble.set_text(out)
            bubble.set_words(info.words if info else [])
            bubble.set_received(info.messages if info else [])
            bubble.set_loop(info.loop if info else None)
            if not out.strip():
                bubble.set_note("The model replied with nothing.")
            else:
                before, why = self._last_reply if pane == "edited" and self._last_reply else (None, "")
                again = why if out == before else ""
                bubble.set_note(" ".join(filter(None, (self._ending_note(info, pane) if info else "", again))))
            if info:
                self._show_facts(bubble, info)
        if pane == "edited" and "original" in self._ai_bubbles:
            self._active = "original"
        elif pane == "original" and self._queue and not self.worker.stop_flag.is_set():
            self._stats.pop(pane, None)
            self._read.pop(pane, None)
            self._ask(pane, self._queue.pop(0))

    def _ending_note(self, info, pane) -> str:
        if info.ending == "stopped":
            return "The reply was stopped here."
        if info.ending == "length" and info.loop and info.loop.to_the_end:  # a longer one would only go on like that
            return f"Cut off after {_count(info.tokens, 'token')}."
        if info.ending == "length":
            return f"Cut off after {_count(info.tokens, 'token')}. Allow longer replies in Settings."
        if info.ending == "full":
            return ("Cut off, because the chat is now as long as this model can handle. Your next message will leave "
                    "out the oldest ones.")
        return ""

    @staticmethod
    def _show_facts(bubble, info):
        parts = []
        if info.speed is not None:
            parts.append(f"{info.speed:.1f} tokens per second")
        if info.wait is not None:
            parts.append(f"first word after {info.wait:.1f} s")
        known = f", {info.known:,} of them still known from before" if info.known else ""
        bubble.set_facts(" · ".join(parts), f"{_count(info.tokens, 'token')} written, {info.prompt:,} read{known}.\n"
                         f"Seed: {info.seed}\nThe speed doesn't include the time for reading.")

    def stop(self):
        if self.worker:
            self.worker.stop_flag.set()
            self._update_indicator()

    def _update_indicator(self):
        if not self.busy():
            self.indicator.hide()
            return
        label = ""
        if "original" in self._ai_bubbles:
            label = f"{self._titles()[self._active]}: "
        info, read = self._stats.get(self._active), self._read.get(self._active)
        if self.worker.stop_flag.is_set():
            text = "Stopping…"
        elif info:
            text = label + "Writing…" + (f" {info.speed:.1f} tokens per second" if info.speed else "")
        else:
            text = label + "Reading…" + (f" {100 * read[0] // read[1]}%" if read else "")
        self.indicator.setText(text)
        self.indicator.show()

    def _update_context(self):
        """Say how much of what the model can read at once the chat takes up, once that matters."""
        panes = ["edited", "original"] if self.compare.isChecked() else ["edited"]
        out = max(self.left_out[p] for p in panes)
        full = max((self._stats[p].fullness or 0 for p in panes if p in self._stats), default=0)
        text = ""
        if out:
            what = "message and the reply to it" if out == 1 else f"{out:,} messages and the replies to them"
            text = f"This chat is longer than the model can read at once. It no longer sees your first {what}."
        elif full >= FULL_ENOUGH:
            text = (f"This chat fills {min(100, round(full * 100))}% of what the model can read at once. When it is "
                    "full, the oldest messages are left out.")
        self.context_label.setText(text)
        self.context_label.setVisible(bool(text))

    def _finished(self):
        w = self.worker
        self.worker = None
        w.wait()
        self._indicator_timer.stop()
        self._lease.release()
        self._lease = None
        err, removed = self._error, self._removed
        self.complete = not err and not w.stop_flag.is_set()
        fresh = self._ai_bubbles["edited"]
        if removed and self._answered("edited") == removed.at and not fresh.text().strip():
            self._removed = None  # nothing came in place of the old messages, so they stay
            self._put_back(removed)
            if self._trying:
                self._undo_setting(self._trying)
                self._trying = None
            self._say_ended(f"{err} Your chat is as it was." if err else
                            "Stopped before the new reply began. Your chat is as it was.", bool(err), False)
            if removed.resent is not None:  # back to changing that message
                self._draft, self._editing = self.input.text(), removed.at
                self.edit_bar.show()
                self.input.setText(removed.resent)
                self.input.moveCursor(QTextCursor.End)
        elif removed and (err or w.stop_flag.is_set()):
            self._say_ended("The new reply broke off. You can still bring back the messages it replaced." if err else
                            "The new reply was stopped. You can still bring back the messages it replaced.",
                            False, True)
        elif removed and self._trying:
            self._say_tried(self._trying)
        else:
            self._forget_removed()
        # a reply that never completed (an error, or Stop before Compare ran) leaves a dangling user turn
        for k, h in self.histories.items():
            if h[-1]["role"] == "user":
                text = h.pop()["content"]
                bubble = self._ai_bubbles.get(k)
                if not bubble:
                    continue
                bubble.set_waiting(False)
                if bubble.text():
                    bubble.set_note(f"The reply broke off here. {err}" if err else "The reply was stopped here.")
                else:
                    bubble.mark_skipped("no reply" if err else "skipped")
                    bubble.set_note(err or "")
                if k == "edited" and not self.input.text().strip() and not (removed and removed.resent is None):
                    self.input.setText(text)  # ready to be sent again
        del self.turns[self._answered("edited"):]  # an unanswered message isn't part of the conversation
        for b in self._ai_bubbles.values():
            b.flush()
        self.indicator.hide()
        self._show_state()
        self.refresh_state()
        self.busy_changed.emit(False)
        self.status.emit("Chat error: " + err if err else "Ready")

    def _show_state(self):
        """The messages have changed: show everything that depends on them again."""
        self._update_original_hint()
        self._mark_latest()
        self._show_differences()
        self._update_context()

    # --- saving the chat
    def transcript(self, markdown: bool) -> str:
        """The whole conversation as text. The model goes by its name: a path would tell where files are kept."""
        name = Path(str(getattr(self.store, "model_id", None) or "a model").replace("\\", "/").rstrip("/")).name
        head = (lambda level, text: f"{'#' * level} {text}") if markdown else (
            lambda level, text: f"{text}\n{'=' * len(text)}" if level == 1 else f"{text}:")
        parts = [head(1, f"Chat with {name}")]
        instructions = self.histories["edited"][0]["content"].strip()
        if instructions:
            parts += [head(2, "Instructions"), instructions]
        replies = {k: [m["content"] for m in h if m["role"] == "assistant"] for k, h in self.histories.items()}
        both, titles = self.compare.isChecked() and bool(replies["original"]), self._titles()
        for i, turn in enumerate(self.turns):
            parts += [head(2, "You"), turn.text, head(2, titles["edited"] if both else "AI"),
                      replies["edited"][i].strip() or "(nothing)"]
            if both and i < len(replies["original"]):
                parts += [head(2, titles["original"]), replies["original"][i].strip() or "(nothing)"]
        return "\n\n".join(parts) + "\n"

    def export_chat(self):
        if self.worker or not self.turns:
            return
        path, kind = QFileDialog.getSaveFileName(self, "Save this chat", str(Path.home() / "chat.md"),
                                                 "Markdown (*.md);;Plain text (*.txt)")
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() not in (".md", ".txt"):
            path = path.with_name(path.name + (".txt" if "txt" in kind else ".md"))
            if path.exists() and QMessageBox.question(  # the file window only asked about the name as typed
                    self, "Replace file?", f"“{path.name}” already exists. Replace it?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        try:
            write_atomic(path, self.transcript(path.suffix.lower() == ".md"))
        except (OSError, ValueError):
            QMessageBox.warning(self, "Couldn't save the chat", f"“{path.name}” couldn't be written there. Check that "
                                "the disk isn't full and that you can write to that folder, or choose another place.")
            return
        self.status.emit(f"Saved the chat as {path.name}")

    # --- theme
    def _restyle(self, *_):
        if not self.isVisible():  # restyle lazily: hidden panels catch up when shown
            self._theme_stale = True
            return
        self._theme_stale = False
        for col in self.panes.values():
            col.restyle()
        self.instructions.restyle()
        self.settings_card.restyle()
        self._draw_legend()
        for b, name in ((self.sure_btn, "gauge"), (self.settings_btn, "settings"),
                        (self.export_btn, "save"), (self.new_btn, "plus")):
            b.setIcon(icons.icon(name))
            b.setIconSize(QSize(theme.icon_size(), theme.icon_size()))
        self.send_btn.setIcon(icons.icon("send", "brand_text"))
        self.stop_btn.setIcon(icons.icon("stop"))
        for w in (self.settings_btn, self.send_btn, self.indicator, self.context_label):
            theme.repolish(w)
        self._fit_header()
