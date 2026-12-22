# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The Edits dock: every change made so far, in the order they are applied.

The list never changes anything itself. It works out what the new edit list would be and asks for
it (`change_requested`); the window makes that one undoable step and calls refresh().
"""
from __future__ import annotations

import json
import uuid

from PySide6.QtCore import (QAbstractListModel, QEvent, QItemSelection, QItemSelectionModel, QMimeData, QModelIndex,
                            QRect, QRectF, QSize, Qt, Signal)
from PySide6.QtGui import QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QDockWidget, QHBoxLayout, QLabel, QListView, QMenu, QPushButton,
                               QStackedWidget, QStyle, QStyledItemDelegate, QToolTip, QVBoxLayout, QWidget)

from . import icons, theme
from .grid_view import friendly_name
from .model_store import layer_of
from .widgets import DockTitle, ElidedLabel, text_label

EDITS_MIME = "application/x-weightpad-edits"


# ---------------------------------------------------------------------------- in plain words
def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def edit_tensors(e: dict) -> list[str]:
    return [e["tensor"]] if e.get("op") == "cells" else list(e.get("targets") or ())


def _where(names: list[str]) -> str:
    if not names:
        return "No tensors"
    if len(names) == 1:
        return friendly_name(names[0])
    layers = {layer_of(n) for n in names} - {None}
    if not layers:
        return plural(len(names), "tensor")
    if len(layers) == 1 and all(layer_of(n) is not None for n in names):
        return f"{len(names)} tensors in layer {layers.pop()}"
    return f"{plural(len(names), 'tensor')} in {plural(len(layers), 'layer')}"


def _what(e: dict) -> str:
    if e.get("label"):  # "what — where", as the menus and Bulk tools write it
        text = " ".join(str(e["label"]).split(" — ")[0].split())
        for name in edit_tensors(e):  # the line below already says which table it is
            text = text.removeprefix(f"{name}: ")
        return text[:1].upper() + text[1:]
    op = e["op"]
    if op == "cells":
        numbers = plural(sum((r1 - r0) * (c1 - c0) for r0, r1, c0, c1 in e["ranges"]), "number")
        return {"set": lambda: f"Set {numbers} to {e['value']:g}",
                "scale": lambda: f"Multiplied {numbers} by {e['value']:g}",
                "restore": lambda: f"Restored {numbers}"}[e["mode"]]()
    return {"fill": lambda: f"Set every number to {e['value']:g}",
            "scale": lambda: f"Multiplied by {e['factor']:g}",
            "random_zero": lambda: f"Set a random {e['fraction'] * 100:g}% to 0",
            "prune": lambda: f"Set the smallest {e['fraction'] * 100:g}% to 0",
            "noise": lambda: f"Added noise of strength {e['strength']:g}",
            "restore": lambda: "Restored the original numbers"}[op]()


def edit_words(e: dict) -> tuple[str, str]:
    """(what an edit does, where) for someone who has never seen a tensor name. Never raises."""
    try:
        return _what(e), _where(edit_tensors(e))
    except (KeyError, TypeError, ValueError, AttributeError):
        return "Unknown edit", ""


def _quoted(edits: list[dict]) -> str:
    return f"“{edit_words(edits[0])[0]}”" if len(edits) == 1 else plural(len(edits), "edit")


def moved(items: list, rows: list[int], to: int) -> tuple[list, int]:
    """`items` with the given rows put together in front of what is now row `to`, and where they start then."""
    chosen = set(rows)
    start = to - sum(r < to for r in chosen)
    rest = [x for i, x in enumerate(items) if i not in chosen]
    return rest[:start] + [items[r] for r in sorted(chosen)] + rest[start:], start


# ------------------------------------------------------------------------------------ list
class EditsModel(QAbstractListModel):
    """What the list shows. Words are only worked out for the rows that are really on screen."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.edits: list[dict] = []
        self._words: dict[int, tuple[str, str]] = {}
        self.token = uuid.uuid4().hex  # rows dragged from another WeightPad window mean nothing here

    def set_edits(self, edits):
        self.beginResetModel()
        self.edits = list(edits)
        self._words = {}
        self.endResetModel()

    def words(self, row) -> tuple[str, str]:
        if row not in self._words:
            self._words[row] = edit_words(self.edits[row])
        return self._words[row]

    def is_on(self, row) -> bool:
        return not self.edits[row].get("off")

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.edits)

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid():
            return None
        row = index.row()
        if role == Qt.DisplayRole:
            return " · ".join(filter(None, self.words(row)))
        if role == Qt.AccessibleTextRole:
            return (f"Edit {row + 1} of {len(self.edits)}, {'on' if self.is_on(row) else 'off'}: "
                    f"{', '.join(filter(None, self.words(row)))}")
        if role == Qt.ToolTipRole:
            names = edit_tensors(self.edits[row])
            more = f"\n… and {len(names) - 8} more" if len(names) > 8 else ""
            return f"{self.words(row)[0]}\n" + "\n".join(names[:8]) + more
        return None

    def flags(self, index):
        if not index.isValid():
            return Qt.ItemIsDropEnabled  # rows can be dropped between other rows, not onto them
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsDragEnabled

    def supportedDropActions(self):
        return Qt.MoveAction

    def mimeTypes(self):
        return [EDITS_MIME]

    def mimeData(self, indexes):
        data = QMimeData()
        data.setData(EDITS_MIME, json.dumps([self.token, sorted(i.row() for i in indexes)]).encode())
        return data

    def dragged_rows(self, mime) -> list[int]:
        if not mime.hasFormat(EDITS_MIME):
            return []
        token, rows = json.loads(bytes(mime.data(EDITS_MIME).data()))
        return [r for r in rows if r < len(self.edits)] if token == self.token else []


class EditDelegate(QStyledItemDelegate):
    """One row: a switch, what the edit does over where it does it, and a bin while the row is in use."""

    PAD = 8

    def _small(self, font) -> QFont:
        f = QFont(font)
        f.setPointSizeF(max(8.0, font.pointSizeF() - 1))
        return f

    def sizeHint(self, option, _index):
        return QSize(80, QFontMetrics(option.font).height() + QFontMetrics(self._small(option.font)).height() + 14)

    def switch_rect(self, rect, font) -> QRect:
        h = round(QFontMetrics(font).height() * 0.8)
        w = round(h * 1.75)
        return QRect(rect.left() + self.PAD, rect.center().y() - h // 2, w, h)

    def bin_rect(self, rect, font) -> QRect:
        s = QFontMetrics(font).height() + 6
        return QRect(rect.right() - self.PAD // 2 - s, rect.center().y() - s // 2, s, s)

    def part_at(self, rect, font, pos) -> str:
        """What is under the mouse: "switch", "bin" or "row"."""
        if self.switch_rect(rect, font).adjusted(-self.PAD, -8, 4, 8).contains(pos):
            return "switch"
        return "bin" if self.bin_rect(rect, font).contains(pos) else "row"

    def paint(self, p, option, index):
        view, model, row = self.parent(), index.model(), index.row()
        rect, on = option.rect, model.is_on(row)
        hover = view.hot[0] == row
        selected = bool(option.state & QStyle.State_Selected)
        focused = view.hasFocus() and view.currentIndex() == index
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        if selected or hover:
            p.fillRect(rect, theme.color("selection" if selected else "surface_alt"))
        p.setPen(theme.color("border"))
        p.drawLine(rect.bottomLeft(), rect.bottomRight())
        if focused:
            p.setPen(theme.color("accent"))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(QRectF(rect).adjusted(1.5, 1.5, -1.5, -1.5), 4, 4)

        s = QRectF(self.switch_rect(rect, option.font))
        self._paint_switch(p, s, on, view.locked, hover and view.hot[1] == "switch")
        left, right = int(s.right()) + 10, rect.right() - self.PAD
        if (hover or focused) and not view.locked:
            b = self.bin_rect(rect, option.font)
            hot = hover and view.hot[1] == "bin"
            if hot:
                p.setPen(Qt.NoPen)
                p.setBrush(theme.color("raised"))
                p.drawRoundedRect(b, 4, 4)
            icons.icon("trash", "danger" if hot else "muted").paint(p, b.adjusted(4, 4, -4, -4))
            right = b.left() - 4
        what, where = model.words(row)
        small, fm = self._small(option.font), QFontMetrics(option.font)
        y = rect.top() + 6
        p.setFont(option.font)
        p.setPen(theme.color("text" if on else "muted"))
        p.drawText(left, y + fm.ascent(), fm.elidedText(what, Qt.ElideRight, right - left))
        fs = QFontMetrics(small)
        p.setFont(small)
        p.setPen(theme.color("muted"))
        p.drawText(left, y + fm.height() + fs.ascent(), fs.elidedText(where, Qt.ElideRight, right - left))
        p.restore()

    @staticmethod
    def _paint_switch(p, r, on, locked, hot):
        """On and off differ by the side of the knob and by filled or empty, not only by colour."""
        track = QRectF(r).adjusted(0.5, 0.5, -0.5, -0.5)
        line = "muted" if locked or not on else "accent"
        p.setPen(theme.color("text" if hot and not locked else line))
        p.setBrush(theme.color(line) if on else Qt.NoBrush)
        p.drawRoundedRect(track, track.height() / 2, track.height() / 2)
        d = track.height() - 6
        x = track.right() - 3 - d if on else track.left() + 3
        p.setPen(Qt.NoPen)
        p.setBrush(theme.color("accent_text" if on else "muted"))
        p.drawEllipse(QRectF(x, track.top() + 3, d, d))

    def helpEvent(self, ev, view, option, index):
        if ev.type() == QEvent.ToolTip and index.isValid():
            part = self.part_at(option.rect, option.font, ev.pos())
            tips = {"switch": "Switch this edit off" if index.model().is_on(index.row()) else "Switch this edit on",
                    "bin": "Delete this edit"}
            QToolTip.showText(ev.globalPos(), tips.get(part) or index.data(Qt.ToolTipRole), view)
            return True
        return super().helpEvent(ev, view, option, index)


class EditList(QListView):
    toggle_requested = Signal(list)       # rows
    delete_requested = Signal(list)       # rows
    move_requested = Signal(list, int)    # rows, the row they go in front of
    jump_requested = Signal(int)          # row

    def __init__(self, parent=None):
        super().__init__(parent)
        self.locked = False
        self.hot = (-1, "")      # row and part under the mouse
        self._pressed = None     # a switch or bin the mouse went down on
        self.setModel(EditsModel(self))
        self.setItemDelegate(EditDelegate(self))
        self.setUniformItemSizes(True)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setMouseTracking(True)
        self.setDragDropMode(QAbstractItemView.InternalMove)
        self.setAccessibleName("Edits, in the order they are applied")
        self.clicked.connect(self._clicked)
        theme.bus.changed.connect(self._retheme)

    def _retheme(self, *_):
        self.viewport().update()

    def rows(self) -> list[int]:
        return sorted(i.row() for i in self.selectionModel().selectedRows())

    def select_rows(self, rows, current):
        m, sel = self.model(), QItemSelection()
        for r in rows:
            sel.select(m.index(r), m.index(r))
        self.selectionModel().setCurrentIndex(m.index(current), QItemSelectionModel.NoUpdate)
        self.selectionModel().select(sel, QItemSelectionModel.ClearAndSelect)

    def set_locked(self, locked: bool):
        self.locked = locked
        self.setDragEnabled(not locked)
        self.viewport().update()

    # ---- mouse
    def _hit(self, pos):
        index = self.indexAt(pos)
        if not index.isValid():
            return -1, ""
        return index.row(), self.itemDelegate().part_at(self.visualRect(index), self.font(), pos)

    def _set_hot(self, hot):
        if hot != self.hot:
            self.hot = hot
            self.viewport().setCursor(Qt.PointingHandCursor if hot[1] in ("switch", "bin") else Qt.ArrowCursor)
            self.viewport().update()

    def mousePressEvent(self, ev):
        hit = self._hit(ev.position().toPoint())
        self._pressed = hit if ev.button() == Qt.LeftButton and hit[1] in ("switch", "bin") else None
        if self._pressed is None:
            super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev):
        self._set_hot(self._hit(ev.position().toPoint()))
        if self._pressed is None:
            super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev):
        pressed, self._pressed = self._pressed, None
        if pressed is None:
            super().mouseReleaseEvent(ev)
        elif self._hit(ev.position().toPoint()) == pressed:
            (self.toggle_requested if pressed[1] == "switch" else self.delete_requested).emit([pressed[0]])

    def mouseDoubleClickEvent(self, ev):
        self.mousePressEvent(ev)  # a quick second click on a switch is a click, too

    def leaveEvent(self, ev):
        self._set_hot((-1, ""))
        super().leaveEvent(ev)

    def _clicked(self, index):
        if len(self.rows()) == 1:  # not while picking several with Ctrl or Shift
            self.jump_requested.emit(index.row())

    # ---- keyboard
    def keyPressEvent(self, ev):
        key, rows = ev.key(), self.rows()
        plain = not ev.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.ShiftModifier | Qt.MetaModifier)
        if key == Qt.Key_Space and plain:
            if rows and not ev.isAutoRepeat():
                self.toggle_requested.emit(rows)
        elif key in (Qt.Key_Delete, Qt.Key_Backspace) and plain:
            if rows and not ev.isAutoRepeat():
                self.delete_requested.emit(rows)
        elif key in (Qt.Key_Up, Qt.Key_Down) and ev.modifiers() & Qt.AltModifier:
            self.nudge(-1 if key == Qt.Key_Up else 1)
        elif key in (Qt.Key_Return, Qt.Key_Enter) and plain:
            if self.currentIndex().isValid():
                self.jump_requested.emit(self.currentIndex().row())
        else:
            super().keyPressEvent(ev)

    def keyboardSearch(self, _text):
        """Typing letters would jump around the list by the first word of an edit, which helps nobody."""

    def nudge(self, step: int):
        """Move the selected rows one place up or down."""
        rows = self.rows()
        if rows and self.can_nudge(step):
            self.move_requested.emit(rows, rows[0] - 1 if step < 0 else rows[-1] + 2)

    def can_nudge(self, step: int) -> bool:
        rows = self.rows()
        return bool(rows) and (rows[0] > 0 if step < 0 else rows[-1] < self.model().rowCount() - 1)

    # ---- dragging
    def dropEvent(self, ev):
        rows = self.model().dragged_rows(ev.mimeData())
        self.setState(QAbstractItemView.NoState)
        self.stopAutoScroll()
        self.viewport().update()
        if not rows or self.locked:
            ev.ignore()
            return
        ev.setDropAction(Qt.IgnoreAction)  # nothing for Qt to remove: the list is read again afterwards
        ev.accept()
        pos = ev.position().toPoint()
        index = self.indexAt(pos)
        to = index.row() + (pos.y() > self.visualRect(index).center().y()) if index.isValid() else \
            self.model().rowCount()
        self.move_requested.emit(rows, to)


# ------------------------------------------------------------------------------------ dock
class EditsPanel(QDockWidget):
    change_requested = Signal(list, str, bool)  # the new edit list, what it is called, offer an Undo button
    jump_requested = Signal(dict, str)          # an edit, and one of its tensors
    save_requested = Signal()

    def __init__(self, store, parent=None):
        super().__init__("Edits", parent)
        self.store = store
        self._next = None  # (edit list, rows, current row) to select once a change asked for here has happened
        self.setObjectName("edits_dock")  # the saved window layout refers to this name
        self.setFeatures(QDockWidget.DockWidgetMovable)
        self.setTitleBarWidget(DockTitle("Edits"))
        self.edit_list = EditList()
        self.edit_list.toggle_requested.connect(self.toggle)
        self.edit_list.delete_requested.connect(self.delete)
        self.edit_list.move_requested.connect(self.move_rows)
        self.edit_list.jump_requested.connect(self._jump)
        self.edit_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self.edit_list.customContextMenuRequested.connect(self._show_menu)

        self.stack = QStackedWidget()
        self.empty = QWidget()
        ev = QVBoxLayout(self.empty)
        ev.setContentsMargins(8, 8, 8, 8)
        ev.addStretch(1)
        ev.addWidget(text_label("No edits yet", "title", Qt.AlignHCenter))
        ev.addWidget(text_label(
            "What you change is listed here. You can switch off, move or delete every edit.",
            "muted", Qt.AlignHCenter))
        ev.addStretch(2)
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.edit_list)

        self.summary = ElidedLabel(mode=Qt.ElideRight)
        self.summary.setProperty("role", "muted")
        self.saved_icon = QLabel()
        self.saved_text = ElidedLabel()
        self.saved_text.setProperty("role", "muted")
        self.save_btn = QPushButton("Save…")
        self.save_btn.setProperty("role", "flat")
        self.save_btn.setToolTip("Save your edits as a preset")
        self.save_btn.clicked.connect(self.save_requested)
        self.foot = QWidget()
        fv = QVBoxLayout(self.foot)
        fv.setContentsMargins(0, 0, 0, 0)
        fv.setSpacing(2)
        fv.addWidget(self.summary)
        row = QHBoxLayout()
        row.setSpacing(6)
        row.addWidget(self.saved_icon)
        row.addWidget(self.saved_text, 1)
        row.addWidget(self.save_btn)
        fv.addLayout(row)

        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(8, 0, 8, 8)
        v.setSpacing(6)
        v.addWidget(self.stack, 1)
        v.addWidget(self.foot)
        self.setWidget(w)
        self._saved = True
        theme.bus.changed.connect(self._retheme)
        self.refresh()

    # --------------------------------------------------------------- contents
    def refresh(self, saved_note: str = "", unsaved: bool = False):
        """Show the store's edits again, keeping the selection and the scroll position."""
        view, new = self.edit_list, self.store.edits
        old = view.model().edits
        if old != new:
            bar = view.verticalScrollBar()
            at, grown = bar.value(), len(new) > len(old) and new[:len(old)] == old
            rows, current = self._rows_after(old, new)
            view.model().set_edits(new)
            view.select_rows(rows, current)
            view.doItemsLayout()
            bar.setValue(bar.maximum() if grown else at)
            if self._next:
                view.scrollTo(view.model().index(current))
        self._next = None
        self.stack.setCurrentWidget(view if new else self.empty)
        self.foot.setVisible(bool(new))
        off = sum(bool(e.get("off")) for e in new)
        changed = sum(self.store.is_changed(n) for n in self.store.edited_names())
        self.summary.setText(" · ".join([plural(len(new), "edit"), *([f"{off} off"] if off else []),
                                         f"{plural(changed, 'tensor')} changed"]))
        self._saved = not unsaved
        self.saved_text.setText(saved_note)
        self.save_btn.setVisible(unsaved)
        self._retheme()

    def _rows_after(self, old, new) -> tuple[list[int], int]:
        """The rows to select in `new`: what a change made here asked for, or the same edits as before."""
        if self._next and self._next[0] == new:
            return self._next[1], self._next[2]
        rows, current = self.edit_list.rows(), self.edit_list.currentIndex().row()
        if not rows or not new:
            return [], min(current, len(new) - 1)

        def key(e):
            return json.dumps({k: v for k, v in e.items() if k != "off"}, sort_keys=True)

        places: dict[str, list[int]] = {}
        for i, e in enumerate(new):
            places.setdefault(key(e), []).append(i)
        now = {}
        for r in rows:
            same = places.get(key(old[r]))
            if same:
                now[r] = same.pop(min(range(len(same)), key=lambda i: abs(same[i] - r)))
        return sorted(now.values()), now.get(current, min(current, len(new) - 1))

    def set_locked(self, reason):
        self.edit_list.set_locked(reason is not None)

    def _retheme(self, *_):
        name, role = ("check", "success") if self._saved else ("info", "warning")
        self.saved_icon.setPixmap(icons.icon(name, role).pixmap(QSize(theme.icon_size(), theme.icon_size())))

    # ---------------------------------------------------------------- changes
    def _ask(self, new, label, rows, current, undo=False):
        self._next = new, rows, current
        self.change_requested.emit(new, label, undo)

    def toggle(self, rows):
        """Switch these edits off if the first of them is on, else on."""
        edits = self.store.edits
        off = not edits[rows[0]].get("off")
        new = list(edits)
        for r in rows:
            new[r] = {k: v for k, v in edits[r].items() if k != "off"} | ({"off": True} if off else {})
        chosen = self.edit_list.rows()
        self._ask(new, f"switched {'off' if off else 'on'} {_quoted([edits[r] for r in rows])}",
                  chosen if set(rows) <= set(chosen) else rows, rows[0])

    def delete(self, rows):
        edits, gone = self.store.edits, set(rows)
        new = [e for i, e in enumerate(edits) if i not in gone]
        current = min(rows[0], len(new) - 1)
        self._ask(new, f"deleted {_quoted([edits[r] for r in rows])}", [current] if new else [], current, undo=True)

    def move_rows(self, rows, to):
        edits = self.store.edits
        new, start = moved(edits, rows, to)
        if new != edits:
            self._ask(new, f"moved {_quoted([edits[r] for r in rows])}", list(range(start, start + len(rows))), start)

    def _jump(self, row, name=""):
        e = self.store.edits[row]
        names = edit_tensors(e)
        first = next((n for n in names if n in self.store.params), names[0] if names else "")
        self.jump_requested.emit(e, name or first)

    # ------------------------------------------------------------ context menu
    def _show_menu(self, pos):
        m = self.build_menu()
        if m:
            m.exec(self.edit_list.viewport().mapToGlobal(pos))
            m.deleteLater()

    def build_menu(self) -> QMenu | None:
        """The menu for the selected rows, or None when nothing is selected."""
        view, rows = self.edit_list, self.edit_list.rows()
        if not rows:
            return None
        busy = self.store.busy_reason
        m = QMenu(self)
        m.setToolTipsVisible(True)

        def add(text, icon, fn, on=True, keys=""):
            a = m.addAction(icons.icon(icon), text + (f"\t{keys}" if keys else ""), fn)
            a.setEnabled(on and not busy)
            if busy:
                a.setToolTip(busy)

        names = [n for n in edit_tensors(self.store.edits[rows[0]]) if n in self.store.params]
        if len(rows) == 1 and names:
            if len(names) == 1:
                m.addAction(icons.icon("tensor"), "Go to tensor\tEnter", lambda: self._jump(rows[0]))
            else:
                sub = m.addMenu(icons.icon("tensor"), "Go to tensor")
                for n in names[:30]:
                    sub.addAction(friendly_name(n), lambda n=n: self._jump(rows[0], n)).setToolTip(n)
                if len(names) > 30:
                    sub.addAction(f"… and {len(names) - 30} more").setEnabled(False)
            m.addSeparator()
        on = view.model().is_on(rows[0])
        add("Switch off" if on else "Switch on", "minus" if on else "check", lambda: self.toggle(rows), keys="Space")
        add("Move up", "arrow-up", lambda: view.nudge(-1), view.can_nudge(-1), "Alt+Up")
        add("Move down", "arrow-down", lambda: view.nudge(1), view.can_nudge(1), "Alt+Down")
        m.addSeparator()
        add("Delete" if len(rows) == 1 else f"Delete {len(rows)} edits", "trash", lambda: self.delete(rows), keys="Del")
        return m
