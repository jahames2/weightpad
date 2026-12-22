# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Small shared widgets: toasts, cards over the window, error dialogs, tree badges."""
from __future__ import annotations

import html

from PySide6 import QtGui
from PySide6.QtCore import QEasingCurve, QEvent, QPoint, QPropertyAnimation, QRect, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QFont, QFontMetrics, QIcon, QKeySequence, QPainter
from PySide6.QtWidgets import (QApplication, QFrame, QGraphicsOpacityEffect, QHBoxLayout, QLabel, QLayout,
                               QPushButton, QScrollArea, QStyle, QStyledItemDelegate,
                               QStyleOptionViewItem, QVBoxLayout, QWidget)
from shiboken6 import isValid

from . import icons, theme

CHIP_ROLE = Qt.UserRole + 2     # short text drawn as a chip on the right of a tree row
EDITED_ROLE = Qt.UserRole + 3   # bool for tensors, int count for layer groups


# ----------------------------------------------------------------------------- toast
class Toast(QFrame):
    """Non-blocking message that fades in near the bottom of its parent, then fades out.

    It can carry one button (such as Undo). Any later message replaces the button, so it can
    never act on something newer than what it was offered for.
    """

    LOOK = {"error": ("error", "danger"), "success": ("check", "success"), "warning": ("warning", "warning")}

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName("toast")
        self.icon = QLabel()
        self.label = QLabel()
        self.label.setTextFormat(Qt.PlainText)
        self.label.setWordWrap(True)
        self.button = QPushButton()
        self.button.clicked.connect(self._run_action)
        self._action = None
        self._kind = "info"
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(theme.SPACING)
        lay.addWidget(self.icon)
        lay.addWidget(self.label, 1)
        lay.addWidget(self.button)
        self.fx = QGraphicsOpacityEffect(self)
        self.setGraphicsEffect(self.fx)
        self.anim = QPropertyAnimation(self.fx, b"opacity", self)
        self.anim.setEasingCurve(QEasingCurve.InOutQuad)
        self.timer = QTimer(self, singleShot=True)
        self.timer.timeout.connect(self._fade_out)
        parent.installEventFilter(self)
        theme.bus.changed.connect(self._retheme)
        self.hide()

    def text(self) -> str:
        return self.label.text()

    def _place(self):
        """As wide as the words need, up to a comfortable line length, and as high as that takes."""
        p = self.parentWidget()
        m = self.layout().contentsMargins()
        self.label.ensurePolished()
        around = m.left() + m.right() + self.icon.sizeHint().width() + theme.SPACING + 4
        if self._action:
            around += self.button.sizeHint().width() + theme.SPACING
        lines = self.label.text().splitlines() or [""]
        words = max(self.label.fontMetrics().horizontalAdvance(line) for line in lines)
        w = min(words + around, theme.chars(84), p.width() - 32)
        self.setFixedSize(w, self.layout().totalHeightForWidth(w))
        self.move((p.width() - w) // 2, p.height() - self.height() - theme.line_height() - 24)

    def eventFilter(self, obj, ev):
        if obj is self.parentWidget() and ev.type() == QEvent.Resize and self.isVisible():
            self._place()
        return False

    def _retheme(self, *_):
        name, role = self.LOOK.get(self._kind, ("info", "accent"))
        self.icon.setPixmap(icons.icon(name, role).pixmap(QSize(18, 18)))
        self.setStyleSheet(f"QFrame#toast {{ background: {theme.hex_('raised')}; "
                           f"border: 1px solid {theme.hex_(role)}; border-radius: {theme.RADIUS + 2}px; }}"
                           f"QFrame#toast QLabel {{ background: transparent; color: {theme.hex_('text')}; }}")

    def show_message(self, text: str, kind: str = "info", ms: int = 3500, action=None):
        """`action` is an optional (button text, function) pair."""
        self._kind = kind
        self._retheme()
        self.label.setText(text)
        self._action = action[1] if action else None
        self.button.setText(action[0] if action else "")
        self.button.setVisible(action is not None)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, action is None)  # never in the way without a button
        self._place()
        self.raise_()
        self.show()
        self.anim.stop()
        self.anim.setDuration(150)
        self.anim.setStartValue(self.fx.opacity() if self.isVisible() else 0.0)
        self.anim.setEndValue(1.0)
        self.anim.start()
        self.timer.start(ms)

    def _run_action(self):
        fn, self._action = self._action, None
        self.timer.stop()
        self.hide()
        if fn:
            fn()

    def _fade_out(self):
        self.anim.stop()
        self.anim.setDuration(400)
        self.anim.setStartValue(1.0)
        self.anim.setEndValue(0.0)
        self.anim.finished.connect(self._hide_once)
        self.anim.start()

    def _hide_once(self):
        self.anim.finished.disconnect(self._hide_once)
        if self.fx.opacity() == 0.0:
            self.hide()


# --------------------------------------------------------------------------- overlays
class Overlay(QWidget):
    """A card on top of the dimmed window. Esc or a click outside closes it.

    While it is open the keyboard belongs to it: Tab goes round `stops`, and the window's shortcuts
    (except Quit) wait. Closing it gives the focus back to whatever had it.
    """

    closed = Signal()
    SCRIM = 150
    MARGIN = 16  # what always stays free around the card

    def __init__(self, parent, name: str):
        super().__init__(parent)
        self.setAttribute(Qt.WA_StyledBackground, False)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setAccessibleName(name)
        self.card = QFrame(self)
        self.card.setProperty("role", "card")
        self.stops: list[QWidget] = []  # what Tab visits; the first one gets the focus
        self._focus_before = None
        self._restack = QTimer(self, singleShot=True, interval=0)
        self._restack.timeout.connect(self._cover_splitters)
        parent.installEventFilter(self)
        self.hide()

    def place(self):
        """Cover the window and put the card where it belongs."""
        raise NotImplementedError

    def open(self):
        if self.isHidden():
            self._focus_before = self.window().focusWidget()
            QApplication.instance().focusChanged.connect(self._keep_focus)
        for w in self.findChildren(QWidget):
            w.ensurePolished()  # sizes depend on the stylesheet's fonts
        self.place()
        self.raise_()
        self.show()
        self._restack.start()
        self.stops[0].setFocus()

    def close_overlay(self):
        if self.isHidden():
            return
        QApplication.instance().focusChanged.disconnect(self._keep_focus)
        before, self._focus_before = self._focus_before, None
        self.hide()
        if before is None or not isValid(before) or not before.isVisible():
            before = self.parentWidget()  # at the start nothing had it; left on a hidden button, no key would work
        before.setFocus()
        self.closed.emit()

    def focusNextPrevChild(self, forward):
        now = self.focusWidget()
        i = self.stops.index(now) + (1 if forward else -1) if now in self.stops else 0
        self.stops[i % len(self.stops)].setFocus(Qt.TabFocusReason if forward else Qt.BacktabFocusReason)
        return True

    def _keep_focus(self, _old, new):
        """Other code may move the focus; bring it back unless it went to another window."""
        if new is not None and self.window().isAncestorOf(new) and not self.isAncestorOf(new):
            self.stops[0].setFocus()

    def eventFilter(self, obj, ev):
        if obj is self.parentWidget() and not self.isHidden():
            if ev.type() == QEvent.Resize:
                self.place()
            if ev.type() in (QEvent.Resize, QEvent.LayoutRequest, QEvent.ChildAdded):
                self._restack.start()
        return False

    def _cover_splitters(self):
        """Qt keeps the lines between side panels on top of everything, so they would cross the card."""
        for w in self.parentWidget().findChildren(QWidget, "qt_qmainwindow_extended_splitter",
                                                  Qt.FindDirectChildrenOnly):
            w.stackUnder(self)

    def event(self, ev):
        if ev.type() == QEvent.ShortcutOverride and not ev.matches(QKeySequence.Quit):
            ev.accept()  # it arrives as an ordinary key press instead of running the window's shortcut
            return True
        return super().event(ev)

    def keyPressEvent(self, ev):
        if ev.key() == Qt.Key_Escape:
            self.close_overlay()
        elif ev.key() in (Qt.Key_Return, Qt.Key_Enter) and not ev.isAutoRepeat():
            # (not a key still held down from starting WeightPad)
            now = self.focusWidget()
            now.click() if isinstance(now, QPushButton) else self.close_overlay()

    def mousePressEvent(self, ev):
        if not self.card.geometry().contains(ev.position().toPoint()):
            self.close_overlay()

    def paintEvent(self, _):
        QPainter(self).fillRect(self.rect(), theme.color("overlay", self.SCRIM))


class MessageCard(Overlay):
    """An overlay with something to read in `body`, and a `footer` that stays in view if the rest has to scroll."""

    WIDTH = 64  # letters

    def __init__(self, parent, name):
        super().__init__(parent, name)
        lay = QVBoxLayout(self.card)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        text, foot = QWidget(), QWidget()
        for w in (self.scroll.viewport(), text, foot):
            w.setProperty("role", "clear")
        self.body = QVBoxLayout(text)
        self.body.setContentsMargins(28, 24, 28, 16)
        self.body.setSpacing(12)
        self.footer = QVBoxLayout(foot)
        self.footer.setContentsMargins(28, 0, 28, 24)
        self.footer.setSpacing(12)
        self.scroll.setWidget(text)
        lay.addWidget(self.scroll, 1)
        lay.addWidget(foot)

    def place(self):
        area = self.parentWidget().rect()
        self.setGeometry(area)
        w = min(theme.chars(self.WIDTH), area.width() - 2 * self.MARGIN)
        h = 2  # the card's border
        for part in (self.body, self.footer):
            part.invalidate()
            h += part.totalHeightForWidth(w - 2) if part.hasHeightForWidth() else part.totalSizeHint().height()
        room = area.height() - 2 * self.MARGIN
        # A bar that was needed at a smaller size would stay: it makes the text narrower, and so too high for the card.
        self.scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff if h <= room else Qt.ScrollBarAsNeeded)
        h = min(h, room)
        self.card.setGeometry((area.width() - w) // 2, (area.height() - h) // 2, w, h)


def text_label(text: str, role: str | None = None, align=Qt.AlignLeft) -> QLabel:
    """A label that wraps and shows its text literally."""
    lb = QLabel()
    lb.setTextFormat(Qt.PlainText)
    lb.setText(text)
    lb.setWordWrap(True)
    lb.setAlignment(align | Qt.AlignVCenter)
    if role:
        lb.setProperty("role", role)
    return lb


def icon_tile(size: int = 36) -> QLabel:
    """A small rounded square to put an icon on."""
    lb = QLabel()
    lb.setProperty("role", "tile")
    lb.setFixedSize(size, size)
    lb.setAlignment(Qt.AlignCenter)
    return lb


WELCOME_STEPS = [
    ("tensor", "Pick a tensor", "Choose any table of numbers in the list on the left."),
    ("edit", "Change some numbers", "Select cells and press Delete to set them to 0, or use Tools → Bulk tools "
                                    "to change thousands at once."),
    ("send", "Chat", "Ask the edited model something in the chat on the right."),
    ("compare", "Compare", "Turn on Compare to see the untouched model's answer side by side."),
]


class WelcomeOverlay(MessageCard):
    """First-run guide."""

    WIDTH = 74
    break_requested = Signal()  # sent before `closed`

    def __init__(self, parent):
        super().__init__(parent, "Welcome to WeightPad")
        head = QHBoxLayout()
        head.setSpacing(16)
        logo = QLabel()
        logo.setPixmap(icons.app_icon().pixmap(QSize(56, 56)))
        words = QVBoxLayout()
        words.setSpacing(2)
        words.addWidget(text_label("Change an AI's mind,\none number at a time", "heading"))
        words.addWidget(text_label(
            "An AI model is a huge pile of numbers. Here you can look at them, change them, and see how the "
            "answers change. The model's own files are never changed.", "muted"))
        head.addWidget(logo, 0, Qt.AlignTop)
        head.addLayout(words, 1)
        self.body.addLayout(head)
        self.body.addSpacing(4)
        self.step_icons = []
        for i, (ic, title, text) in enumerate(WELCOME_STEPS, 1):
            row = QHBoxLayout()
            row.setSpacing(12)
            tile = icon_tile()
            self.step_icons.append((tile, ic))
            words = QVBoxLayout()
            words.setSpacing(0)
            words.addWidget(text_label(f"{i}. {title}", "title"))
            words.addWidget(text_label(text, "muted"))
            row.addWidget(tile, 0, Qt.AlignTop)
            row.addLayout(words, 1)
            self.body.addLayout(row)
        self.needs = text_label("", "muted")
        self.footer.addWidget(self.needs)
        btns = QHBoxLayout()
        btns.setSpacing(12)
        self.break_btn = QPushButton("Break your first AI")
        self.break_btn.setProperty("role", "primary")
        self.break_btn.clicked.connect(self._break)
        self.ok_btn = QPushButton("I'll look around myself")
        self.ok_btn.clicked.connect(self.close_overlay)
        btns.addWidget(self.break_btn)
        btns.addWidget(self.ok_btn)
        btns.addStretch(1)
        self.footer.addLayout(btns)
        self.stops = [self.break_btn, self.ok_btn]
        theme.bus.changed.connect(self._retheme)
        self._retheme()

    def _break(self):
        self.break_requested.emit()
        self.close_overlay()

    def tell_needs(self, text: str):
        self.needs.setText(f"See it for yourself: scramble some of a small AI's numbers, watch its answer change, and repair it. "
                           f"{text} Both can be found again in the Help menu.")

    def _retheme(self, *_):
        for lbl, ic in self.step_icons:
            lbl.setPixmap(icons.icon(ic, "accent").pixmap(QSize(20, 20)))
        self.update()


# ---------------------------------------------------------------------- empty states
OPENING, OPENING_TEXT = "Opening the model…", "This can take a few seconds. Big models and .gguf files take longer."


class EmptyState(QWidget):
    """An icon, a heading and what to do next, in the middle of an otherwise empty view."""

    retry = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setSpacing(theme.SPACING)
        self._icon = "info"
        self.picture, self.heading, self.text = QLabel(), QLabel(), QLabel()
        self.heading.setProperty("role", "heading")
        self.text.setProperty("role", "muted")
        self.button = QPushButton("Try again")
        self.button.clicked.connect(self.retry)
        self.button.hide()
        lay.addStretch(2)
        for label in (self.picture, self.heading, self.text):
            label.setAlignment(Qt.AlignCenter)
            label.setWordWrap(True)
            lay.addWidget(label)
        self.buttons = QVBoxLayout()  # what can be done about it
        self.buttons.setContentsMargins(0, 8, 0, 0)
        self.buttons.setSpacing(theme.SPACING)
        self.buttons.addWidget(self.button, 0, Qt.AlignCenter)
        lay.addLayout(self.buttons)
        lay.addStretch(3)
        theme.bus.changed.connect(self._retheme)

    def show_text(self, icon: str, heading: str, text: str = "", can_retry: bool = False):
        self._icon = icon
        self.heading.setText(heading)
        self.text.setText(text)
        self.text.setVisible(bool(text))
        self.button.setVisible(can_retry)
        self._retheme()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        side = max(24, (self.width() - theme.chars(72)) // 2)  # lines of a comfortable length on a wide screen
        self.layout().setContentsMargins(side, 16, side, 16)

    def _retheme(self, _name=""):
        self.picture.setPixmap(icons.icon(self._icon, "muted").pixmap(48, 48))


# ----------------------------------------------------------------------- flow layout
class FlowLayout(QLayout):
    """Puts widgets next to each other and continues on a new line when there is no more room."""

    def __init__(self, parent=None, spacing: int = 4):
        super().__init__(parent)
        self._items = []
        self.setContentsMargins(0, 0, 0, 0)
        self.setSpacing(spacing)

    def addItem(self, item):
        self._items.append(item)

    def count(self):
        return len(self._items)

    def itemAt(self, i):
        return self._items[i] if 0 <= i < len(self._items) else None

    def takeAt(self, i):
        return self._items.pop(i) if 0 <= i < len(self._items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._arrange(QRect(0, 0, width, 0), False)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._arrange(rect, True)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        return size

    def _arrange(self, rect, move) -> int:
        x, y, line = rect.x(), rect.y(), 0
        for item in self._items:
            size = item.sizeHint()
            if line and x + size.width() > rect.right() + 1:
                x, y, line = rect.x(), y + line + self.spacing(), 0
            if move:
                item.setGeometry(QRect(QPoint(x, y), size))
            x += size.width() + self.spacing()
            line = max(line, size.height())
        return y + line - rect.y()


# --------------------------------------------------------------------- elided label
class ElidedLabel(QLabel):
    """Single-line label that shortens its text with … in the middle (or elsewhere) instead of overflowing."""

    def __init__(self, text="", parent=None, mode=Qt.ElideMiddle):
        super().__init__(parent)
        self._full, self._mode = text, mode
        self.setMinimumWidth(60)
        sp = self.sizePolicy()
        sp.setHorizontalPolicy(sp.Policy.Ignored)
        self.setSizePolicy(sp)
        self.setText(text)

    def setText(self, text):
        self._full = text
        # a name from an agent or a file must not be shown as formatted text
        self.setToolTip(f"<span>{html.escape(text)}</span>" if QtGui.Qt.mightBeRichText(text) else text)
        self._elide()

    def full_text(self):
        return self._full

    def _elide(self):
        super().setText(self.fontMetrics().elidedText(self._full, self._mode, max(10, self.width())))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._elide()

    def sizeHint(self):
        sh = super().sizeHint()
        sh.setWidth(self.fontMetrics().horizontalAdvance(self._full) + 4)
        return sh


class DockTitle(QWidget):
    """The heading of a side panel. Dragging it moves the panel, as with Qt's own title bar."""

    def __init__(self, text=""):
        super().__init__()
        self.label = ElidedLabel(text)
        self.label.setProperty("role", "title")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 10, 8, 6)
        lay.addWidget(self.label)


# ------------------------------------------------------------------------- tree rows
class TreeDelegate(QStyledItemDelegate):
    """Tree rows with a right-aligned chip (tensor shape, or a layer's edited-count badge)."""

    def paint(self, painter, option, index):
        chip = index.data(CHIP_ROLE)
        edited = index.data(EDITED_ROLE)
        full = QRect(option.rect)
        opt = QStyleOptionViewItem(option)  # a copy: never resize the caller's option
        self.initStyleOption(opt, index)
        style = opt.widget.style() if opt.widget else QApplication.style()
        font = QFont(opt.font)
        font.setPointSizeF(max(7.0, font.pointSizeF() - 1))
        chip_w = QFontMetrics(font).horizontalAdvance(chip) + 14 if chip else 0
        badge = bool(edited) and not isinstance(edited, bool)
        if chip and index.parent().isValid():  # the name matters more than the shape, which the tooltip has too
            room = style.subElementRect(QStyle.SE_ItemViewItemText, opt, opt.widget).width() - chip_w - 16
            if QFontMetrics(opt.font).horizontalAdvance(opt.text) > room:
                chip, chip_w = None, 0

        # 1) row background (hover/selection) across the full width
        bg = QStyleOptionViewItem(opt)
        bg.text = ""
        bg.icon = QIcon()
        style.drawControl(QStyle.CE_ItemViewItem, bg, painter, opt.widget)
        # 2) text, elided to leave room for the chip
        if chip:
            opt.rect = QRect(full.left(), full.top(), max(0, full.width() - chip_w - 10), full.height())
        opt.backgroundBrush = Qt.NoBrush
        opt.state &= ~(QStyle.State_Selected | QStyle.State_MouseOver | QStyle.State_HasFocus)
        opt.textElideMode = Qt.ElideRight
        style.drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)
        # 3) chip, right-aligned
        if chip:
            r = QRect(full.right() - chip_w - 4, full.top() + 3, chip_w, full.height() - 6)
            painter.save()
            painter.setRenderHint(QPainter.Antialiasing)
            painter.setPen(Qt.NoPen)
            painter.setBrush(theme.color("edited", 60) if badge else theme.color("raised"))
            painter.drawRoundedRect(r, r.height() / 2, r.height() / 2)
            painter.setFont(font)
            painter.setPen(theme.color("edited") if badge else theme.color("muted"))
            painter.drawText(r, Qt.AlignCenter, chip)
            painter.restore()
