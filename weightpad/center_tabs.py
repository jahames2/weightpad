# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The centre pane: one tab per way of looking at the model, and what those views have in common.

Every view is a widget with three methods, so the window never needs to know which views exist:

    set_tensor(name or None)    show this tensor
    refresh()                   numbers changed; read them again
    set_locked(reason or None)  editing isn't possible right now, and why

Only the view in front does any work. The others catch up when they are shown.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QEvent, QObject, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QIcon, QPainter, QPen
from PySide6.QtWidgets import QFrame, QStackedWidget, QTabBar, QTabWidget, QVBoxLayout, QWidget
from shiboken6 import isValid

from . import icons, theme
from .grid_view import GridPanel
from .widgets import OPENING, OPENING_TEXT, EmptyState


class Measurement(QObject):
    """Works something out from the model's numbers, a few milliseconds at a time between two frames.

    It never takes the lease, so chat and editing are never locked, and it runs on the UI thread, where
    edits are made too, so numbers can't change under it. As soon as they do change, or a job needs the
    model, it drops what it has and starts again later. A result therefore always belongs to one
    revision of the model and one second model, and `ready` says whether those are still the current ones.
    """

    IDLE, WAITING, MEASURING, READY, FAILED = range(5)
    SLICE = 0.008  # seconds of work between two looks at the mouse and keyboard

    changed = Signal()      # look at `ready`, `error` and `status()` again
    _busy_moved = Signal()  # brings the store's callback to the UI thread, after whatever caused it is done

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.result = None
        self.error = ""    # one or two plain sentences, with what to do
        self._state, self._key, self._make, self._steps = self.IDLE, None, None, None
        self._timer = QTimer(self, interval=0)
        self._timer.timeout.connect(self._tick)
        self._busy_moved.connect(self._follow_store, Qt.QueuedConnection)
        store.on_busy_changed(self._store_busy_changed)

    @property
    def ready(self) -> bool:
        """There is a result, and it is about the numbers as they are now."""
        return self._state == self.READY and self._key[0] == self._now()

    def _now(self) -> tuple:
        return self.store.revision, self.store.second

    def want(self, what, make):
        """Have `make()` (a ..._steps generator) worked out for the numbers as they are now.

        `what` tells one question from another: asking the same one again is free. Small ones are
        ready when this returns; for the others `changed` is emitted later, never from in here.
        """
        key = (self._now(), what)
        if key == self._key and self._state != self.IDLE:
            return
        self.forget()
        self._key, self._make = key, make
        self._begin()

    def forget(self):
        """Let go of the result and of any tensor that is being read."""
        self._timer.stop()
        self._state, self._key, self._make, self._steps, self.result, self.error = (
            self.IDLE, None, None, None, None, "")

    def status(self, doing: str) -> str:
        """What to show instead of a result that isn't there yet. `doing` is such as "Measuring what changed"."""
        reason = self.store.busy_reason
        if self._state == self.WAITING and reason:
            return f"{reason.rstrip('.…')}. {doing} starts when that has finished."
        return f"{doing}…"

    def _begin(self):
        if self.store.busy_reason:
            self._state, self._steps = self.WAITING, None
            return
        self._state, self._steps = self.MEASURING, self._make()
        self._timer.start()
        self._work()

    def _work(self):
        end = time.perf_counter() + self.SLICE
        try:
            while True:
                next(self._steps)
                if time.perf_counter() >= end:
                    return
        except StopIteration as done:
            self._state, self.result = self.READY, done.value
        except Exception as ex:  # noqa: BLE001 - shown to the user
            self._state, self.error = self.FAILED, getattr(ex, "user_message", None) or (
                f"Close other programs if memory is short, then try again.\n({type(ex).__name__}: {ex})")
        self._timer.stop()
        self._steps = self._make = None

    def _tick(self):
        if self._key[0] != self._now():
            self.forget()
        elif self.store.busy_reason:
            self._timer.stop()
            self._state, self._steps = self.WAITING, None
        else:
            self._work()
            if self._state == self.MEASURING:
                return
        if isValid(self):  # its window may have been closed and cleaned up during the work
            self.changed.emit()

    def _store_busy_changed(self):
        self._busy_moved.emit()

    def _follow_store(self):
        if self._state == self.WAITING and not self.store.busy_reason:
            if self._key[0] == self._now():
                self._begin()
            else:
                self.forget()
            self.changed.emit()


class ChartCard(QFrame):
    """A card around a chart, or around `inside`, which holds it. It lights up while the chart has the keyboard."""

    def __init__(self, chart, inside=None, parent=None):
        super().__init__(parent)
        self.setProperty("role", "card")
        self.chart = chart
        chart.ring = False
        chart.installEventFilter(self)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.addWidget(inside or chart)

    def eventFilter(self, _chart, ev):
        if ev.type() in (QEvent.FocusIn, QEvent.FocusOut):
            self.update()
        return False

    def paintEvent(self, ev):
        super().paintEvent(ev)
        if self.chart.hasFocus():
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(theme.color("accent"), 1))
            p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), theme.RADIUS + 2, theme.RADIUS + 2)
            p.end()


class View(QStackedWidget):
    """A view that only works while it can be seen. Subclasses fill `content` and write `show_now()`."""

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.name: str | None = None  # the open tensor
        self.empty, self.content = EmptyState(), QWidget()
        self.empty.retry.connect(self._retry)
        self.addWidget(self.empty)
        self.addWidget(self.content)

    def set_tensor(self, name):
        self.name = name
        if name is None:  # the model is being closed: its memory must be free to go
            self.forget()
        self.refresh()

    def refresh(self):
        if self.isVisible():
            self.show_now()

    def set_locked(self, reason):
        """Nothing can be edited here, and measuring waits for the store by itself."""

    def showEvent(self, ev):
        super().showEvent(ev)
        self.show_now()

    def show_now(self):
        """Show the model as it is at this moment."""
        raise NotImplementedError

    def forget(self):
        """Drop everything known about the model."""
        raise NotImplementedError

    def _retry(self):
        self.forget()
        self.refresh()

    def show_empty(self, *text, **kw):
        self.empty.show_text(*text, **kw)
        self.setCurrentWidget(self.empty)

    def show_no_model(self, icon: str, text: str):
        """Nothing is open: say what to do about it, or that a model is on its way."""
        if self.store.busy_kind == "load":
            self.show_empty(icon, OPENING, OPENING_TEXT)
        else:
            self.show_empty(icon, "No model open", text)

    def show_failure(self, error: str):
        self.show_empty("warning", "This couldn't be measured",
                        f"Your edits are safe. {error}", can_retry=True)


class NumbersView(QWidget):
    """The spreadsheet."""

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.panel = GridPanel(store)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.panel)

    def set_tensor(self, name):
        self.panel.show_tensor(name)

    def refresh(self):
        self.panel.refresh()

    def set_locked(self, reason):
        self.panel.grid.locked = reason is not None


class TabStrip(QTabBar):
    """Tabs that always all fit. The less room there is the less they show, but no tab ever scrolls out of sight:
    icons and words, then only words, then icons with words for just the tab in front."""

    FULL, WORDS, ICONS = range(3)
    PAD, GAP = 12, 8  # inside a tab: beside its content, and between icon and words

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = self.FULL
        self._hot = -1
        self._ring = False  # the focus frame is for people who use the keyboard
        self.setMouseTracking(True)

    def _parts(self, i, mode, front) -> tuple[bool, bool]:
        """(icon, words): what tab `i` shows."""
        has = bool(self.parent().icon_name(i))
        return has and mode != self.WORDS, mode != self.ICONS or front or not has

    def _width(self, i, mode, front) -> int:
        icon, words = self._parts(i, mode, front)
        text = self.fontMetrics().horizontalAdvance(self.tabText(i)) if words else 0
        pad = self.PAD if mode == self.FULL else 8
        return 2 * pad + 4 + icon * theme.icon_size() + (icon and words) * self.GAP + text

    def needed(self, mode) -> int:
        return sum(self._width(i, mode, i == self.currentIndex()) for i in range(self.count()))

    def tabSizeHint(self, i):
        return QSize(self._width(i, self.mode, i == self.currentIndex()), self.fontMetrics().height() + 16)

    def minimumTabSizeHint(self, i):
        return self.tabSizeHint(i)

    def paintEvent(self, _ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        size = theme.icon_size()
        for i in range(self.count()):
            front = i == self.currentIndex()
            icon, words = self._parts(i, self.mode, front)
            r = QRectF(self.tabRect(i)).adjusted(2, 2, -2, -2)
            if front or i == self._hot:
                p.setPen(QPen(theme.color("accent"), 1) if front and self._ring and self.hasFocus() else Qt.NoPen)
                p.setBrush(theme.color("selection" if front else "surface_alt"))
                p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), theme.RADIUS, theme.RADIUS)
            role = "text" if front or i == self._hot else "muted"
            text = self.tabText(i) if words else ""
            left = r.center().x() - (icon * size + (icon and words) * self.GAP
                                     + self.fontMetrics().horizontalAdvance(text)) / 2
            if icon:
                icons.icon(self.parent().icon_name(i), role).paint(
                    p, round(left), round(r.center().y() - size / 2), size, size)
                left += size + self.GAP
            if words:
                p.setPen(theme.color(role))
                p.drawText(QRectF(left, r.top(), r.right() - left, r.height()), Qt.AlignLeft | Qt.AlignVCenter, text)
        p.end()

    def _set_hot(self, i):
        if i != self._hot:
            self._hot = i
            self.update()

    def mouseMoveEvent(self, ev):
        self._set_hot(self.tabAt(ev.position().toPoint()))
        super().mouseMoveEvent(ev)

    def leaveEvent(self, ev):
        self._set_hot(-1)
        super().leaveEvent(ev)

    def mousePressEvent(self, ev):
        self._ring = False
        super().mousePressEvent(ev)

    def keyPressEvent(self, ev):
        self._ring = True
        super().keyPressEvent(ev)
        self.update()

    def focusInEvent(self, ev):
        if ev.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.ShortcutFocusReason):
            self._ring = True
        super().focusInEvent(ev)


class CenterTabs(QTabWidget):
    """Hosts the views and passes everything on to them. A single tab shows no tab bar."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._icons: dict[QWidget, str] = {}
        self._stale: set[QWidget] = set()  # views that missed a refresh() while another one was in front
        self.setTabBar(TabStrip(self))
        self.setDocumentMode(True)
        self.tabBar().setDrawBase(False)  # it would be a bright line above the tabs
        self.setTabBarAutoHide(True)
        self.setUsesScrollButtons(True)
        self.currentChanged.connect(self._tab_changed)
        theme.bus.changed.connect(self._show_icons)

    def add_view(self, view, title: str, icon: str | None = None, tip: str = ""):
        if icon:
            self._icons[view] = icon
        i = self.addTab(view, title)
        self.setTabToolTip(i, tip)
        self.tabBar().setAccessibleTabName(i, title)  # also when only its icon shows
        self._show_icons()

    def views(self) -> list:
        return [self.widget(i) for i in range(self.count())]

    def show_view(self, view):
        """Bring a view to the front and give it the keyboard, unless it already has it."""
        there = self.window().focusWidget()
        self.setCurrentWidget(view)
        if there is None or not view.isAncestorOf(there):
            target = view.panel.grid if isinstance(view, NumbersView) else view
            target.setFocus()

    def set_tensor(self, name):
        for v in self.views():
            v.set_tensor(name)

    def refresh(self):
        self._stale.update(self.views())
        self._refresh_current()

    def set_locked(self, reason):
        for v in self.views():
            v.set_locked(reason)

    def _refresh_current(self):
        view = self.currentWidget()
        if view in self._stale:
            self._stale.discard(view)
            view.refresh()

    def _tab_changed(self, _index):
        self._show_icons()
        self._refresh_current()

    def icon_name(self, i: int) -> str:
        return self._icons.get(self.widget(i), "")

    def _best_mode(self) -> int:
        bar = self.tabBar()
        return next((m for m in (bar.FULL, bar.WORDS) if bar.needed(m) <= self.width()), bar.ICONS)

    def _show_icons(self, _theme=""):
        """Choose how much the tabs show and tint their icons."""
        bar = self.tabBar()
        mode = self._best_mode()
        if mode != bar.mode:  # Qt lays the tabs out again when an icon comes or goes, not when one replaces another
            bar.mode = mode
            for i in range(self.count()):
                self.setTabIcon(i, QIcon())
        for i in range(self.count()):
            self.setTabIcon(i, icons.icon(self.icon_name(i), "text" if i == self.currentIndex() else "muted")
                            if self.icon_name(i) and bar.mode != bar.WORDS else QIcon())

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        if self.tabBar().mode != self._best_mode():
            self._show_icons()

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() in (QEvent.FontChange, QEvent.StyleChange) and hasattr(self, "_icons"):
            self._show_icons()
