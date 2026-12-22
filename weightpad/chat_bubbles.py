# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Chat messages: a small, safe Markdown subset, marks where two replies differ, and the bubbles.

A long reply arrives in thousands of pieces. Finished paragraphs are therefore never drawn again while
it is written; only the last one is, and less often the longer drawing it takes.
"""
from __future__ import annotations

import html
import math
import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QTextOption
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QTextEdit, QToolButton,
                               QVBoxLayout, QWidget)

from . import icons, theme

PARAGRAPH_GAP = 8
# Stand for "a difference starts/ends here" inside a text until it is HTML. Private characters no font shows.
_OPEN, _CLOSE = "\ue000", "\ue001"

_FENCE = re.compile(r"^[ \t]*```([^`\n]*)(?:\n(.*?)(?:^[ \t]*```[ \t]*$|\Z)|\Z)", re.S | re.M)
_CODE_SPAN = re.compile(r"(`[^`\n]+`)")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<![\w*])\*([^\s*](?:[^*]*[^\s*])?)\*(?![\w*])")
_HEADING = re.compile(r"\s*#{1,6}\s+(.*)")
_BULLET = re.compile(r"(\s*)[-*+]\s+(.*)")
_BLANK_LINES = re.compile(r"\n[ \t]*(?:\n[ \t]*)+")


# ------------------------------------------------------------------------ markdown
@dataclass
class Block:
    code: bool
    source: str     # a code block without its fences
    start: int      # where it begins in the text
    language: str = ""


def split_blocks(text: str, paragraphs: bool = False) -> list[Block]:
    """Cut a text into code blocks and the text around them; with `paragraphs`, that text at blank lines too."""
    blocks, pos = [], 0

    def add(start, end):
        cuts = [start, *(start + m.end() for m in _BLANK_LINES.finditer(text[start:end]))] if paragraphs else [start]
        for a, b in zip(cuts, [*cuts[1:], end]):
            if text[a:b].strip():
                blocks.append(Block(False, text[a:b].strip("\n"), a))

    for m in _FENCE.finditer(text):
        add(pos, m.start())
        language = m[1].replace(_OPEN, "").replace(_CLOSE, "").strip()
        blocks.append(Block(True, (m[2] or "").strip("\n"), m.start(), language))
        pos = m.end()
    add(pos, len(text))
    return blocks


def _blend(role: str, onto: str, share: float) -> str:
    a, b = theme.color(role), theme.color(onto)
    return QColor(*(round(x * share + y * (1 - share)) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3]))).name()


def _show_marks(text: str) -> str:
    return (text.replace(_OPEN, f'<span style="background-color:{_blend("edited", "surface", 0.32)};">')
            .replace(_CLOSE, "</span>"))


def _inline_html(text: str) -> str:
    """Escape one line, then apply `code` spans, **bold** and *italic*."""
    mono = html.escape(theme.mono_font().family(), quote=True)
    out = []
    for i, part in enumerate(_CODE_SPAN.split(text)):
        if i % 2:
            out.append(f'<span style="font-family:\'{mono}\'; background-color:{theme.hex_("raised")};">'
                       f'&nbsp;{html.escape(part[1:-1])}&nbsp;</span>')
        else:
            out.append(_ITALIC.sub(r"<i>\1</i>", _BOLD.sub(r"<b>\1</b>", html.escape(part))))
    return "".join(out)


def _line_html(line: str) -> str:
    if m := _HEADING.fullmatch(line):
        return f"<b>{_inline_html(m[1])}</b>"
    if m := _BULLET.fullmatch(line):
        return "&nbsp;" * (2 + 2 * len(m[1])) + "•&nbsp;&nbsp;" + _inline_html(m[2])
    text = line.lstrip(" ")
    return "&nbsp;" * (len(line) - len(text)) + _inline_html(text)


def render_markdown(text: str) -> str:
    """Tiny, safe Markdown subset -> Qt rich text, for text between code blocks. All else is HTML-escaped."""
    parts = [p for p in _BLANK_LINES.split(text.strip("\n")) if p.strip()]
    return _show_marks("".join(
        f'<p style="margin:0 0 {PARAGRAPH_GAP if i < len(parts) - 1 else 0}px 0;">'
        + "<br>".join(map(_line_html, part.split("\n"))) + "</p>" for i, part in enumerate(parts)))


def render_code(code: str) -> str:
    mono = html.escape(theme.mono_font().family(), quote=True)
    return f'<p style="margin:0; white-space:pre-wrap; font-family:\'{mono}\';">{_show_marks(html.escape(code))}</p>'


# ------------------------------------------------------------------------ differences
MAX_DIFF_WORDS = 2000  # in each reply, not counting how both begin and end; comparing takes longer than linear time
_CJK = "\u3040-\u30ff\u3400-\u9fff"  # written without spaces, so every character counts as a word
_WORD = re.compile(rf"[{_CJK}]|[^\W{_CJK}]+|[^\w\s*`#]")


@dataclass
class Difference:
    verdict: str                          # for the user
    edited: list[tuple[int, int]]         # what to mark in each reply: (start, end)
    original: list[tuple[int, int]]


def compare_replies(edited: str, original: str) -> Difference:
    """Where two replies differ, word by word."""
    if edited.strip() == original.strip():
        return Difference("Identical replies", [], [])
    words = [[(m.start(), m.end(), m[0]) for m in _WORD.finditer(t)] for t in (edited, original)]
    a, b = ([w[2] for w in side] for side in words)
    if a == b:
        return Difference("Same words, different layout", [], [])
    head = 0
    while head < min(len(a), len(b)) and a[head] == b[head]:
        head += 1
    tail = 0
    while tail < min(len(a), len(b)) - head and a[-1 - tail] == b[-1 - tail]:
        tail += 1
    a, b = a[head:len(a) - tail], b[head:len(b) - tail]
    if max(len(a), len(b)) > MAX_DIFF_WORDS:
        return Difference("Different replies, too long to mark word by word", [], [])
    blocks = SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()
    same = head + tail + sum(m.size for m in blocks)
    if same < 0.15 * max(map(len, words)):
        return Difference("Completely different replies", [], [])
    n = max(len(a), len(b)) - sum(m.size for m in blocks)
    spans = []
    for text, side, places in ((edited, words[0], [m.a for m in blocks]), (original, words[1], [m.b for m in blocks])):
        keep = {head + at + i for at, m in zip(places, blocks) for i in range(m.size)}
        length = len(side) - head - tail
        spans.append(_join(text, [side[i][:2] for i in range(head, head + length) if i not in keep]))
    return Difference(f"{n:,} word{'s differ' if n != 1 else ' differs'}", *spans)


def _join(text: str, spans) -> list[tuple[int, int]]:
    """Neighbouring words become one mark, but never across a line or a Markdown sign."""
    out: list[tuple[int, int]] = []
    for start, end in spans:
        if out and not text[out[-1][1]:start].strip(" "):
            out[-1] = (out[-1][0], end)
        else:
            out.append((start, end))
    return out


def _marked(text: str, spans) -> str:
    out, pos = [], 0
    clean = text.replace(_OPEN, "\ufffd").replace(_CLOSE, "\ufffd")
    for start, end in spans:
        out += [clean[pos:start], _OPEN, clean[start:end], _CLOSE]
        pos = end
    return "".join([*out, clean[pos:]])


# ------------------------------------------------------------------------ small widgets
def small_font(widget):
    f = widget.font()
    if f.pointSizeF() > 0:
        f.setPointSizeF(max(7.5, f.pointSizeF() * 0.9))
    return f


class TextView(QTextEdit):
    """Text to read and select, as tall as its content. Even one endless word wraps instead of being cut off."""

    def __init__(self, fit_width=False):
        super().__init__()
        self._fit_width = fit_width  # no wider than the text needs
        self._source = None
        self.setReadOnly(True)
        self.setFrameShape(QFrame.NoFrame)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
        self.document().setDocumentMargin(0)
        self.setSizePolicy(QSizePolicy.Preferred if fit_width else QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._natural = 0

    def show_html(self, source: str):
        if source == self._source:
            return
        self._source = source
        if self._fit_width:
            self.document().setTextWidth(-1)
        self.setHtml(source)
        if self._fit_width:
            self.document().setTextWidth(-1)
            self._natural = math.ceil(self.document().idealWidth()) + 2
            self.updateGeometry()
        self._fit()

    def html_source(self) -> str:
        return self._source or ""

    def _fit(self):
        self.document().setTextWidth(self.viewport().width())
        height = math.ceil(self.document().size().height())
        if height != self.height():
            self.setFixedHeight(height)

    def sizeHint(self):
        return QSize(self._natural, self.height()) if self._fit_width else super().sizeHint()

    def minimumSizeHint(self):
        return QSize(24, 0)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._fit()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == e.Type.FontChange and self._source is not None:
            source, self._source = self._source, None
            self.show_html(source)

    def wheelEvent(self, e):
        e.ignore()  # the conversation scrolls, not one message


class CodeBlock(QFrame):
    """Code on its own background, with its language and a button to copy it."""

    def __init__(self):
        super().__init__()
        self.setObjectName("code")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 4, 4, 8)
        lay.setSpacing(4)
        head = QHBoxLayout()
        self.language = QLabel()
        self.language.setProperty("role", "muted")
        self.language.setFont(small_font(self.language))
        head.addWidget(self.language)
        head.addStretch(1)
        self.copy_btn = QPushButton(" Copy")
        self.copy_btn.setProperty("role", "flat")
        self.copy_btn.setCursor(Qt.PointingHandCursor)
        self.copy_btn.setToolTip("Copy this code to the clipboard")
        self.copy_btn.setAccessibleName("Copy code")
        self.copy_btn.clicked.connect(self._copy)
        head.addWidget(self.copy_btn)
        lay.addLayout(head)
        self.view = TextView()
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 8, 0)
        body.addWidget(self.view)
        lay.addLayout(body)
        self._code = ""
        self._reset = QTimer(self, singleShot=True, interval=1200)
        self._reset.timeout.connect(self._copy_again)

    def show_code(self, block: Block):
        self._code = block.source.replace(_OPEN, "").replace(_CLOSE, "")
        self.language.setText(block.language or "code")
        self.copy_btn.setIcon(icons.icon("copy", "muted"))
        self.view.show_html(render_code(block.source))

    def _copy(self):
        QGuiApplication.clipboard().setText(self._code)
        self.copy_btn.setText(" Copied")
        self.copy_btn.setIcon(icons.icon("check", "success"))
        self._reset.start()

    def _copy_again(self):
        self.copy_btn.setText(" Copy")
        self.copy_btn.setIcon(icons.icon("copy", "muted"))


class TypingDots(QWidget):
    """Three dots that take turns while the model reads and nothing is written yet."""

    def __init__(self):
        super().__init__()
        self.setFixedSize(40, 20)
        self.setAccessibleName("The model is reading your message")
        self._step = 0
        self._timer = QTimer(self, interval=320)
        self._timer.timeout.connect(self._next)

    def _next(self):
        self._step = (self._step + 1) % 3
        self.update()

    def showEvent(self, e):
        super().showEvent(e)
        self._timer.start()

    def hideEvent(self, e):
        super().hideEvent(e)
        self._timer.stop()

    def paintEvent(self, _e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        for i in range(3):
            p.setBrush(theme.color("ai", 255 if i == self._step else 90))
            p.drawEllipse(QRectF(1 + 12 * i, 6, 7, 7))


class ActionButton(QToolButton):
    """An icon button on a message. It keeps its place and can always be reached with Tab, but is only
    drawn when the pointer is on the message, it has the focus, or the message is the latest one."""

    def __init__(self, bubble, icon: str, tip: str):
        super().__init__(bubble)
        self._bubble, self._icon = bubble, icon
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setToolTip(tip)
        self.setAccessibleName(tip)
        self._fit()
        self.retint()

    def _fit(self):
        size = theme.icon_size()
        self.setIconSize(QSize(size, size))
        self.setFixedSize(size + 10, size + 8)

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == e.Type.FontChange:
            self._fit()

    def retint(self):
        self.setIcon(icons.icon(self._icon, "muted"))

    def shown(self) -> bool:
        return self._bubble.pinned or self._bubble.underMouse() or self._bubble.has_focus()

    def paintEvent(self, e):
        if self.shown():
            super().paintEvent(e)

    def focusInEvent(self, e):
        super().focusInEvent(e)
        self._bubble.update_actions()

    def focusOutEvent(self, e):
        super().focusOutEvent(e)
        self._bubble.update_actions()


# ------------------------------------------------------------------------ bubbles
class MessageBubble(QFrame):
    """One chat message: who said it, what can be done with it, the text, and small print under it."""

    RENDER_INTERVAL_MS = 50
    RENDER_SHARE = 4  # drawing may take at most a quarter of the time, however long the reply is

    edit_requested = Signal(object)
    regenerate_requested = Signal()

    def __init__(self, speaker_role: str, speaker: str):
        super().__init__()
        self.setObjectName("bubble")
        self.speaker_role = speaker_role  # theme role: "you" or "ai"
        self.speaker_name = speaker
        self.pinned = False    # show the buttons even when the pointer is elsewhere
        self.waiting = False   # nothing written yet, but there will be
        self._text = ""
        self._skipped = False
        self._note = self._facts = self._verdict = ""
        self._marks: list[tuple[int, int]] = []
        self._parts: list[TextView | CodeBlock] = []
        self._done_parts = 0   # while writing: finished paragraphs and code blocks...
        self._done_text = 0    # ...and where the text after them starts
        self._copy_reset = QTimer(self, singleShot=True, interval=1200)
        self._copy_reset.timeout.connect(self._reset_copy)
        self._render_timer = QTimer(self, singleShot=True, interval=self.RENDER_INTERVAL_MS)
        self._render_timer.timeout.connect(self._render_new)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 6, 8, 10)
        lay.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(0)
        self.speaker = QLabel(speaker)
        head.addWidget(self.speaker)
        head.addSpacing(12)
        head.addStretch(1)
        user = speaker_role == "you"
        self.edit_btn = self.regenerate_btn = None
        if user:
            self.edit_btn = ActionButton(self, "edit", "Edit this message and send it again from here")
            self.edit_btn.clicked.connect(self._ask_edit)
            head.addWidget(self.edit_btn)
        else:
            self.regenerate_btn = ActionButton(self, "regenerate", "Write this reply again")
            self.regenerate_btn.clicked.connect(self.regenerate_requested)
            self.regenerate_btn.hide()
            head.addWidget(self.regenerate_btn)
        self.copy_btn = ActionButton(self, "copy", "Copy this message" if user else "Copy this reply")
        self.copy_btn.clicked.connect(self.copy)
        head.addWidget(self.copy_btn)
        lay.addLayout(head)

        content = QVBoxLayout()
        content.setContentsMargins(0, 0, 4, 0)
        content.setSpacing(4)
        self.body = QVBoxLayout()
        self.body.setSpacing(PARAGRAPH_GAP)
        content.addLayout(self.body)
        self.dots = TypingDots()
        self.dots.hide()
        content.addWidget(self.dots)
        self.note_label, self.verdict_label, self.facts_label = QLabel(), QLabel(), QLabel()
        for label in (self.note_label, self.verdict_label, self.facts_label):
            label.setTextFormat(Qt.PlainText)
            label.setWordWrap(True)
            label.setFont(small_font(label))
            label.hide()
            content.addWidget(label)
        lay.addLayout(content)
        self.restyle()

    # --- content
    def text(self) -> str:
        return self._text

    def plain_text(self) -> str:
        return f"{self.speaker_name}: {self._text}"

    def html(self) -> str:
        """What is shown, as Qt rich text."""
        return "\n".join((p.view if isinstance(p, CodeBlock) else p).html_source() for p in self._parts)

    def note(self) -> str:
        return self._note

    def verdict(self) -> str:
        return self._verdict

    def facts(self) -> str:
        return self._facts

    def set_text(self, text: str):
        self._text = text
        self.flush()

    def append(self, piece: str):
        """Add streamed text; drawing is put off a little so that long replies stay smooth."""
        self._text += piece
        if not self._render_timer.isActive():
            self._render_timer.start()

    def flush(self):
        self._render_timer.stop()
        self._render()

    def mark_skipped(self, reason: str = "skipped"):
        self._skipped = True
        self.set_text(f"({reason})")

    def set_waiting(self, on: bool):
        self.waiting = on
        self.dots.setVisible(on and not self._text)

    def set_note(self, note: str):
        """A line under the text, e.g. why the reply ended early. Not part of the text."""
        self._note = note
        self._show_line(self.note_label, note)

    def set_facts(self, facts: str, details: str = ""):
        """Small print: how fast it was written."""
        self._facts = facts
        self._show_line(self.facts_label, facts)
        self.facts_label.setToolTip(details)

    def set_difference(self, verdict: str, marks=()):
        """How this reply compares to the other model's, and the parts to mark: [(start, end)]."""
        self._verdict = verdict
        self._show_line(self.verdict_label, verdict)
        if list(marks) != self._marks:
            self._marks = list(marks)
            self.flush()

    @staticmethod
    def _show_line(label, text):
        label.setText(text)
        label.setVisible(bool(text))

    # --- drawing
    def _render(self):
        """Draw everything. Text between code blocks becomes one piece, so it can be selected in one go."""
        self._done_parts = self._done_text = 0
        self._draw(split_blocks(_marked(self._text, self._marks) if self._marks else self._text))

    def _render_new(self):
        """Draw what was added since the last time."""
        began = time.perf_counter()
        blocks = split_blocks(self._text[self._done_text:], paragraphs=True)
        self._draw(blocks)
        if len(blocks) > 1:
            self._done_parts += len(blocks) - 1
            self._done_text += blocks[-1].start
        took = (time.perf_counter() - began) * 1000
        self._render_timer.setInterval(max(self.RENDER_INTERVAL_MS, round(took * self.RENDER_SHARE)))

    def _draw(self, blocks: list[Block]):
        """Show blocks after the finished ones, using the widgets that are there where they fit."""
        self.dots.setVisible(self.waiting and not self._text)
        at = self._done_parts
        for i, block in enumerate(blocks, at):
            kind = CodeBlock if block.code else TextView
            if i < len(self._parts) and type(self._parts[i]) is not kind:
                self._drop_parts(i)
            if i == len(self._parts):
                part = CodeBlock() if block.code else TextView(fit_width=self.speaker_role == "you")
                self._parts.append(part)
                self.body.addWidget(part)
            if block.code:
                self._parts[i].show_code(block)
            elif self._skipped:
                self._parts[i].show_html(f'<i style="color:{theme.hex_("muted")}">{html.escape(block.source)}</i>')
            else:
                self._parts[i].show_html(render_markdown(block.source))
        self._drop_parts(at + len(blocks))

    def _drop_parts(self, first: int):
        for part in self._parts[first:]:
            self.body.removeWidget(part)
            part.hide()
            part.deleteLater()
        del self._parts[first:]

    # --- actions
    def has_focus(self) -> bool:
        return any(b.hasFocus() for b in (self.edit_btn, self.regenerate_btn, self.copy_btn) if b)

    def update_actions(self):
        for b in (self.edit_btn, self.regenerate_btn, self.copy_btn):
            if b:
                b.update()

    def enterEvent(self, e):
        super().enterEvent(e)
        self.update_actions()

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self.update_actions()

    def set_latest(self, latest: bool, can_regenerate: bool):
        self.pinned = latest
        if self.regenerate_btn:
            self.regenerate_btn.setVisible(can_regenerate)
        self.update_actions()

    def set_locked(self, locked: bool):
        for b in (self.edit_btn, self.regenerate_btn):
            if b:
                b.setEnabled(not locked)

    def _ask_edit(self):
        self.edit_requested.emit(self)

    def copy(self):
        QGuiApplication.clipboard().setText(self._text)
        self.copy_btn.setIcon(icons.icon("check", "success"))
        self._copy_reset.start()

    def _reset_copy(self):
        self.copy_btn.retint()

    # --- theme
    def restyle(self):
        user = self.speaker_role == "you"
        bg = _blend("you", "bg", 0.16) if user else theme.hex_("surface")
        border = _blend("you", "bg", 0.38) if user else theme.hex_("border")
        r = theme.RADIUS
        self.setStyleSheet(
            f"QFrame#bubble {{ background: {bg}; border: 1px solid {border}; border-radius: {r + 6}px; }}"
            f"QFrame#bubble QLabel {{ background: transparent; border: none; }}"
            f"QFrame#bubble QTextEdit {{ background: transparent; border: none; border-radius: 0; padding: 0; }}"
            f"QFrame#code {{ background: {theme.hex_('surface_alt')}; border: none; border-radius: {r}px; }}")
        self.speaker.setStyleSheet(f"color: {theme.hex_(self.speaker_role)}; font-weight: 600;")
        self.note_label.setStyleSheet(f"color: {theme.hex_('warning')};")
        self.verdict_label.setStyleSheet(f"color: {theme.hex_('edited')}; font-weight: 600;")
        self.facts_label.setStyleSheet(f"color: {theme.hex_('muted')};")
        for b in (self.edit_btn, self.regenerate_btn, self.copy_btn):
            if b:
                b.retint()
        self.flush()
