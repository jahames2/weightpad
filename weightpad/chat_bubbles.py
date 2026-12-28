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

from PySide6.QtCore import QMimeData, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QGuiApplication, QPainter, QTextOption
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QPushButton, QSizePolicy, QTextEdit, QToolButton,
                               QToolTip, QVBoxLayout, QWidget)

from . import icons, theme
from .confidence import Word, percent
from .loops import Loop

PARAGRAPH_GAP = 8
# Stand for "a difference starts/ends here" inside a text until it is HTML. Private characters no font shows.
_OPEN, _CLOSE = "\ue000", "\ue001"
# The same for a word that is shaded by how sure the model was of it: its number and shade are between the first two.
_WORD_OPEN, _WORD_SET, _WORD_CLOSE = "\ue002", "\ue003", "\ue004"
_WORD_MARK = re.compile(f"{_WORD_OPEN}(\\d+):(\\d+){_WORD_SET}")
# A round of a reply that got stuck. Every other one gets the second colour, so that they can be counted.
_ROUND_OPEN = "\ue005\ue006"
_ROUND_SHADES = 0.34, 0.16
_ANY_MARK = re.compile(f"{_WORD_MARK.pattern}|[{_OPEN}-{_ROUND_OPEN[-1]}]")
UNSURE_SHADE = 0.55  # how much of the colour a wild guess gets; text stays >= 4.5:1 on it

_FENCE = re.compile(r"^[ \t]*```([^`\n]*)(?:\n(.*?)(?:^[ \t]*```[ \t]*$|\Z)|\Z)", re.S | re.M)
_CODE_SPAN = re.compile(r"(`[^`\n]+`)")
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_ITALIC = re.compile(r"(?<![\w*])\*([^\s*](?:[^*]*[^\s*])?)\*(?![\w*])")
_HEADING = re.compile(r"\s*#{1,6}\s+(.*)")
_BULLET = re.compile(r"(\s*)[-*+]\s+(.*)")
_NO_SIGNS = re.compile(r"[^\s*`#]+")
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
        language = _ANY_MARK.sub("", m[1]).strip()
        blocks.append(Block(True, (m[2] or "").strip("\n"), m.start(), language))
        pos = m.end()
    add(pos, len(text))
    return blocks


def _blend(role: str, onto: str, share: float) -> str:
    a, b = theme.color(role), theme.color(onto)
    return QColor(*(round(x * share + y * (1 - share)) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3]))).name()


def unsure_color(chance: float) -> str:
    """The background of a word the model gave this chance: none if it was certain, the strongest from 1% down.

    Many words fit in most places, so even a healthy model often gives the one it says 20%. The logarithm keeps
    those apart from real guesses."""
    guess = math.sqrt(math.log(chance) / math.log(0.01)) if chance > 0.01 else 1  # nan too
    return _blend("brand", "surface", UNSURE_SHADE * guess)


def round_color(i: int) -> str:
    return _blend("warning", "surface", _ROUND_SHADES[i % 2])


def _show_marks(text: str) -> str:
    for i, mark in enumerate(_ROUND_OPEN):
        text = text.replace(mark, f'<span style="background-color:{round_color(i)};">')
    text = _WORD_MARK.sub(  # a link, so that Qt can tell which word the pointer is on
        lambda m: f'<a href="{m[1]}" style="color:{theme.hex_("text")}; text-decoration:none;'
                  + (f' background-color:{unsure_color(int(m[2]) / 100)};' if int(m[2]) < 100 else "") + '">', text)
    return (text.replace(_WORD_CLOSE, "</a>")
            .replace(_OPEN, f'<span style="background-color:{_blend("edited", "surface", 0.32)};">')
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


def _marked(text: str, spans, opening=lambda i: _OPEN, closing=_CLOSE) -> str:
    out, pos = [], 0
    clean = _ANY_MARK.sub(lambda m: "\ufffd" * len(m[0]), text)
    for i, (start, end) in enumerate(spans):
        out += [clean[pos:start], opening(i), clean[start:end], closing]
        pos = end
    return "".join([*out, clean[pos:]])


def _loop_marked(text: str, loop: Loop, marks) -> str:
    """Mark every round but the first, and up to there where the reply differs from the other model's."""
    spans = [(a, min(b, loop.start)) for a, b in marks if a < loop.start]
    signs = [_OPEN] * len(spans)
    ends = [*(start for start, _end in loop.rounds[2:]), loop.rounds[-1][1], loop.end]
    for i, (start, end) in enumerate(zip([loop.start, *ends], ends)):
        words = [m.span() for m in _WORD.finditer(text, start, end) if not _is_bullet(text, m)]
        joined = _join(text, words)
        spans += joined
        signs += [_ROUND_OPEN[i % 2]] * len(joined)
    return _marked(text, spans, signs.__getitem__)


def _is_bullet(text: str, m) -> bool:
    return m[0] in "-+" and not text[text.rfind("\n", 0, m.start()) + 1:m.start()].strip()


# ------------------------------------------------------------------------ how sure the model was
def _shaded(text: str, words: list[Word]) -> str:
    """Mark every word with its number and chance. Markdown signs are left alone, or they would stop working."""
    spans, numbers = [], []
    for i, word in enumerate(words):
        for m in _NO_SIGNS.finditer(text, word.start, word.end):
            if not _is_bullet(text, m):
                spans.append(m.span())
                numbers.append(i)

    def opening(n):
        chance = words[numbers[n]].chance
        return f"{_WORD_OPEN}{numbers[n]}:{round(100 * chance) if chance == chance else 0}{_WORD_SET}"

    return _marked(text, spans, opening, _WORD_CLOSE)


def describe_word(text: str, word: Word) -> str:
    """What to show when the pointer is on a word: how sure the model was, and what it nearly said."""
    said = html.escape(text[word.start:word.end])
    if word.chance != word.chance:
        return f"<b>{said}</b><br>The model's numbers are too extreme to tell how sure the AI was."
    rows = "".join(f'<tr><td>{html.escape(other)}</td><td align="right">&nbsp;&nbsp;&nbsp;{percent(chance)}</td></tr>'
                   for other, chance in word.others)
    return (f"<b>{said}</b>: {percent(word.chance)} sure"
            + (f"<br>It could also have said:<table>{rows}</table>" if rows else "<br>Nothing else came close."))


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
        self.describe = None   # number of a word -> what to show when the pointer is on it
        self._pointed = ""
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

    def set_describe(self, describe):
        self.describe = describe
        self.viewport().setMouseTracking(describe is not None)
        self._point_at("")

    def _point_at(self, word: str, pos=None):
        if word != self._pointed:
            self._pointed = word
            if word:
                QToolTip.showText(pos, self.describe(int(word)), self.viewport())
            else:
                QToolTip.hideText()

    def mouseMoveEvent(self, e):
        super().mouseMoveEvent(e)
        if self.describe:
            self._point_at(self.anchorAt(e.position().toPoint()), e.globalPosition().toPoint())

    def leaveEvent(self, e):
        super().leaveEvent(e)
        self._point_at("")

    def createMimeDataFromSelection(self):
        if not self.describe:
            return super().createMimeDataFromSelection()
        data = QMimeData()  # only the words: the shades are links inside, which mean nothing anywhere else
        data.setText(self.textCursor().selection().toPlainText())
        return data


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
        self._code = _ANY_MARK.sub("", block.source)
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
    received_wanted = Signal(object)  # to see the exact text this reply is an answer to
    retry_requested = Signal(object)  # with one setting changed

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
        self._words: list[Word] = []
        self._loop: Loop | None = None
        self.loop_card = None  # made for the few replies that got stuck
        self._shade = False    # show how sure the model was of each word, instead of the marks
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
        self.edit_btn = self.regenerate_btn = self.received_btn = None
        self.received: list[dict] = []  # the messages the model was given for this reply
        if user:
            self.edit_btn = ActionButton(self, "edit", "Edit this message and send it again from here")
            self.edit_btn.clicked.connect(self._ask_edit)
            head.addWidget(self.edit_btn)
        else:
            self.regenerate_btn = ActionButton(self, "regenerate", "Write this reply again")
            self.regenerate_btn.clicked.connect(self.regenerate_requested)
            self.regenerate_btn.hide()
            head.addWidget(self.regenerate_btn)
            self.received_btn = ActionButton(self, "markers", "See exactly what the model received for this reply")
            self.received_btn.clicked.connect(self._ask_received)
            self.received_btn.hide()
            head.addWidget(self.received_btn)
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
        self._content = content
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

    def set_words(self, words: list[Word]):
        """How sure the model was of each word of the text."""
        self._words = words
        if self._shade:
            self.flush()

    def set_loop(self, loop: Loop | None):
        """Where this reply got stuck, if it did."""
        if loop == self._loop:
            return
        self._loop = loop
        if loop and not self.loop_card:
            from .loop_view import LoopCard

            self.loop_card = LoopCard()
            self.loop_card.retry.clicked.connect(lambda: self.retry_requested.emit(self))
            self._content.insertWidget(self._content.indexOf(self.note_label), self.loop_card)
        if self.loop_card:
            self.loop_card.setVisible(loop is not None)
            if loop:
                self.loop_card.show_loop(self._text, loop)
        self.flush()

    def loop(self) -> Loop | None:
        return self._loop

    def set_shaded(self, on: bool):
        if on != self._shade:
            self._shade = on
            self.flush()

    def _describe(self, word: int) -> str:
        return describe_word(self._text, self._words[word])

    @staticmethod
    def _show_line(label, text):
        label.setText(text)
        label.setVisible(bool(text))

    # --- drawing
    def _render(self):
        """Draw everything. Text between code blocks becomes one piece, so it can be selected in one go."""
        self._done_parts = self._done_text = 0
        if self._shade and self._words:
            text = _shaded(self._text, self._words)
        elif self._loop:
            text = _loop_marked(self._text, self._loop, self._marks)
        else:
            text = _marked(self._text, self._marks) if self._marks else self._text
        self._draw(split_blocks(text))
        for part in self._parts:
            view = part.view if isinstance(part, CodeBlock) else part
            view.set_describe(self._describe if self._shade and self._words else None)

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
        return any(b.hasFocus() for b in (self.edit_btn, self.regenerate_btn, self.received_btn, self.copy_btn) if b)

    def update_actions(self):
        for b in (self.edit_btn, self.regenerate_btn, self.received_btn, self.copy_btn):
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
        if self.loop_card:
            self.loop_card.retry.setVisible(latest)
        self.update_actions()

    def set_locked(self, locked: bool):
        for b in (self.edit_btn, self.regenerate_btn):
            if b:
                b.setEnabled(not locked)
        if self.loop_card:
            self.loop_card.retry.setEnabled(not locked)

    def set_received(self, messages: list[dict]):
        self.received = messages
        self.received_btn.setVisible(bool(messages))

    def _ask_edit(self):
        self.edit_requested.emit(self)

    def _ask_received(self):
        self.received_wanted.emit(self)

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
        for b in (self.edit_btn, self.regenerate_btn, self.received_btn, self.copy_btn):
            if b:
                b.retint()
        if self.loop_card:
            self.loop_card.restyle()
        self.flush()
