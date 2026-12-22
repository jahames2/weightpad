# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Ctrl+K: type a few letters to run any command, or open a tensor, a recent model or a preset."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QAbstractListModel, QModelIndex, QRect, QRectF, QSize, Qt
from PySide6.QtGui import QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QLineEdit, QListView, QStackedWidget, QStyle, QStyledItemDelegate,
                               QStyleOptionViewItem, QVBoxLayout)

from . import icons, theme
from .grid_view import friendly_name
from .preset_io import example_presets, user_preset_dir
from .widgets import Overlay, text_label

SHOWN = 60    # more than anyone scrolls through; keeps typing fast with thousands of tensors
VISIBLE = 8   # rows on screen
_WORDS = re.compile(r"[^\W_]+")


@dataclass
class Entry:
    title: str
    detail: str
    icon: str
    run: Callable
    keys: str = ""             # more words it can be found by
    shortcut: str = ""
    reason: str | None = None  # why it can't be used now

    def __post_init__(self):
        self.name = self.title.lower()
        self.text = f"{self.name} {self.keys.lower()}"
        self.starts = frozenset(_WORDS.findall(self.text))


def search(entries: list[Entry], text: str) -> list[Entry]:
    """The entries that contain every word of `text`, best match first."""
    words = text.lower().split()
    if not words:
        return entries[:SHOWN]
    found = []
    for i, e in enumerate(entries):
        score = 0
        for w in words:
            if w not in e.text:
                break
            if e.name.startswith(w):
                score += 0
            elif w in e.starts:
                score += 1
            elif any(s.startswith(w) for s in e.starts):
                score += 2
            else:
                score += 4
        else:
            found.append((score, e.reason is not None, i))
    return [entries[i] for _score, _off, i in sorted(found)[:SHOWN]]


# --------------------------------------------------------------------------- what there is
def command_entries(win) -> list[Entry]:
    out = []
    for c in win.commands:
        if c.id == "palette" or (c.action.isCheckable() and c.action.isChecked() and c.id.startswith("theme_")):
            continue
        detail = c.about
        if c.action.isCheckable() and not c.id.startswith("theme_"):
            detail = f"{'On' if c.action.isChecked() else 'Off'} now · {detail}"
        out.append(Entry(c.text.replace("&", ""), detail, c.icon or "play", c.action.trigger, c.about, c.shortcut,
                         c.disabled_reason()))
    return out


def model_entries(win) -> list[Entry]:
    busy = win.store.busy_reason
    return [Entry(name, "Recent model", "model", lambda m=mid: win.open_model(m), f"model open {mid}", reason=busy)
            for mid, name in win.models.recent()]


def preset_entries(win) -> list[Entry]:
    """The user's presets by file name, recently used ones first, then the examples."""
    busy, seen, out = win.store.busy_reason, set(), []

    def add(path, title, detail):
        out.append(Entry(title, detail, "load", lambda: win.load_preset_file(str(path)), f"preset load {path.name}",
                         reason=busy))

    mine = win.edits.recent_presets()
    folder = user_preset_dir(create=False)
    mine += sorted(folder.glob("*.json")) if folder.is_dir() else []
    for path in mine:
        if path not in seen:
            seen.add(path)
            add(path, path.stem, "Your preset")
    for path, data in example_presets():
        add(path, data.get("name") or path.stem, "Example preset")
    return out


def tensor_entries(win) -> list[Entry]:
    return [Entry(friendly_name(n), n, "tensor", lambda n=n: win.open_tensor(n), f"tensor {n} {n.replace('.', ' ')}")
            for n in win.store.params]


# ------------------------------------------------------------------------------------ list
class _Entries(QAbstractListModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.entries: list[Entry] = []

    def show(self, entries):
        self.beginResetModel()
        self.entries = entries
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.entries)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        e = self.entries[index.row()]
        if role == Qt.DisplayRole:
            return e.title
        if role == Qt.AccessibleTextRole:
            return ", ".join(filter(None, (e.title, e.reason or e.detail, e.shortcut)))
        return None


class _EntryDelegate(QStyledItemDelegate):
    @staticmethod
    def _small(font) -> QFont:
        f = QFont(font)
        f.setPointSizeF(max(8.0, font.pointSizeF() - 1))
        return f

    def sizeHint(self, option, _index):
        return QSize(100, QFontMetrics(option.font).height() + QFontMetrics(self._small(option.font)).height() + 12)

    def paint(self, p, option, index):
        e, r = index.model().entries[index.row()], option.rect
        fm, small = QFontMetrics(option.font), self._small(option.font)
        fs = QFontMetrics(small)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        if option.state & (QStyle.State_Selected | QStyle.State_MouseOver):
            p.setPen(Qt.NoPen)
            p.setBrush(theme.color("selection" if option.state & QStyle.State_Selected else "surface_alt"))
            p.drawRoundedRect(r.adjusted(0, 1, 0, -1), theme.RADIUS, theme.RADIUS)
        icons.icon(e.icon, "muted").paint(p, QRect(r.left() + 12, r.center().y() - 10, 20, 20))
        left, right = r.left() + 44, r.right() - 12
        if e.shortcut:
            w = fs.horizontalAdvance(e.shortcut) + 14
            chip = QRectF(right - w, r.center().y() - fs.height() / 2 - 2, w, fs.height() + 4)
            p.setPen(theme.color("border"))
            p.setBrush(theme.color("raised"))
            p.drawRoundedRect(chip, 4, 4)
            p.setPen(theme.color("muted"))
            p.setFont(small)
            p.drawText(chip, Qt.AlignCenter, e.shortcut)
            right -= w + 12
        y = r.top() + 6
        p.setFont(option.font)
        p.setPen(theme.color("muted" if e.reason else "text"))
        p.drawText(left, y + fm.ascent(), fm.elidedText(e.title, Qt.ElideRight, right - left))
        p.setFont(small)
        p.setPen(theme.color("warning" if e.reason else "muted"))
        p.drawText(left, y + fm.height() + fs.ascent(),
                   fs.elidedText(f"Not now: {e.reason}" if e.reason else e.detail, Qt.ElideRight, right - left))
        p.restore()


class _SearchLine(QLineEdit):
    """Hands the keys that move through the list on to the list; the cursor stays here."""

    def __init__(self, finder):
        super().__init__()
        self.finder = finder

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Up, Qt.Key_Down, Qt.Key_PageUp, Qt.Key_PageDown):
            self.finder.step({Qt.Key_Up: -1, Qt.Key_Down: 1, Qt.Key_PageUp: -VISIBLE}.get(ev.key(), VISIBLE))
        elif ev.key() == Qt.Key_K and ev.modifiers() == Qt.ControlModifier:
            self.finder.close_overlay()
        elif ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            if not ev.isAutoRepeat():
                self.finder.run_current()
        else:
            super().keyPressEvent(ev)


class CommandPalette(Overlay):
    SCRIM = 90

    def __init__(self, win):
        super().__init__(win, "Find anything")
        self.win = win
        self.entries: list[Entry] = []
        self._tensors: tuple[object, list[Entry]] = None, []  # the model they belong to, and its tensors
        lay = QVBoxLayout(self.card)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)
        self.input = _SearchLine(self)
        self.input.setPlaceholderText("Find a command, tensor, model or preset")
        self.input.setAccessibleName("Find a command, tensor, model or preset")
        self.input.textChanged.connect(self._search)
        lay.addWidget(self.input)
        self.list = QListView()
        self.list.setModel(_Entries(self))
        self.list.setItemDelegate(_EntryDelegate(self.list))
        self.list.setUniformItemSizes(True)
        self.list.setMouseTracking(True)
        self.list.setFocusPolicy(Qt.NoFocus)
        self.list.setFrameShape(QListView.NoFrame)
        self.list.setProperty("role", "plain")
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.list.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.list.setAccessibleName("Matches")
        self.list.clicked.connect(self.run_current)
        self.nothing = text_label("", "muted", Qt.AlignHCenter)
        self.stack = QStackedWidget()
        self.stack.setProperty("role", "clear")
        self.stack.addWidget(self.list)
        self.stack.addWidget(self.nothing)
        lay.addWidget(self.stack, 1)
        self.stops = [self.input]

    # ------------------------------------------------------------ open and close
    def open(self):
        model = self.win.store.model
        if self._tensors[0] is not model:
            self._tensors = model, tensor_entries(self.win)
        self.entries = [*command_entries(self.win), *model_entries(self.win), *preset_entries(self.win),
                        *self._tensors[1]]
        self.input.clear()
        self._search("")
        super().open()

    def place(self):
        area = self.parentWidget().rect()
        self.setGeometry(area)
        option = QStyleOptionViewItem()
        option.font = self.list.font()
        row = self.list.itemDelegate().sizeHint(option, None).height()
        w = min(theme.chars(84), area.width() - 2 * self.MARGIN)
        h = self.input.sizeHint().height() + 34 + VISIBLE * row
        top = area.height() // 8
        self.card.setGeometry((area.width() - w) // 2, top, w, min(h, area.height() - top - self.MARGIN))

    # ---------------------------------------------------------------- searching
    def _search(self, text):
        found = search(self.entries, text)
        self.list.model().show(found)
        self.nothing.setText(f"Nothing matches “{text.strip()}”. Try fewer or shorter words.")
        self.stack.setCurrentWidget(self.list if found else self.nothing)
        if found:
            self.list.setCurrentIndex(self.list.model().index(0))
            self.list.scrollToTop()

    def step(self, by):
        n = self.list.model().rowCount()
        if n:
            at = self.list.currentIndex().row() + by
            at = at % n if abs(by) == 1 else max(0, min(n - 1, at))
            self.list.setCurrentIndex(self.list.model().index(at))

    def run_current(self, *_):
        index = self.list.currentIndex()
        if not index.isValid():
            return
        e = self.list.model().entries[index.row()]
        if e.reason:
            self.win.notify(f"“{e.title.rstrip('…')}” can't be used now: {e.reason}", "warning")
            return
        self.close_overlay()
        e.run()
