# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The charts in WeightPad: bars, a line, a histogram and a grid of coloured blocks, painted with Qt.

They take plain Python values. A value of None means "broken" (NaN or infinity) and is drawn as a cross,
never left out. Pointing at a mark, or moving to it with the arrow keys, shows its exact value; a click or
Enter emits clicked(index). render() paints the same chart, without any highlight, for a report.
"""
from __future__ import annotations

import math
from bisect import bisect_right
from types import SimpleNamespace

from PySide6.QtCore import QEvent, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import (QColor, QFont, QFontMetricsF, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap,
                           QPolygonF)
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme
from .stats import show

PAD = 10          # space around a chart
MAX_BAR = 24      # thicker bars look heavy
ROUND = 4         # rounding of a bar's free end
MARKER = 4        # radius of a point
MIN_WIDTH = 280
BROKEN = "broken"
BROKEN_LONG = "broken (NaN or infinity)"


# --------------------------------------------------------------------------- numbers on axes
def nice_ticks(low: float, high: float, most: int) -> list[float]:
    """Round numbers, evenly spaced, from at or below `low` to at or above `high`; at most `most` + 1 steps."""
    if high <= low:
        high = low + (abs(low) or 1.0)
    raw = (high - low) / max(most, 1)
    size = 10.0 ** math.floor(math.log10(raw))
    step = next(size * m for m in (1, 2, 5, 10) if size * m >= raw * (1 - 1e-9))
    first, last = math.floor(low / step + 1e-9), math.ceil(high / step - 1e-9)
    return [i * step for i in range(first, last + 1)]


def log_ticks(low: float, high: float, most: int) -> list[float]:
    """The same for a scale on which every step multiplies: 1, 2, 5, 10, 20, 50 and so on."""
    def at(i):
        return (1, 2, 5)[i % 3] * 10.0 ** (i // 3)

    first = 3 * math.floor(math.log10(low))
    while at(first + 1) <= low * (1 + 1e-9):
        first += 1
    last = first + 1
    while at(last) < high * (1 - 1e-9):
        last += 1
    if last - first > most:  # only powers of ten, and not all of those if there are many
        first, last = first // 3, -(-last // 3)
        step = max(1, math.ceil((last - first) / max(most, 1)))
        return [10.0 ** i for i in range(first, last + step, step) if i <= 308]
    return [at(i) for i in range(first, last + 1)]


def tick_texts(ticks: list[float]) -> list[str]:
    """One style for a whole axis: 0.05, or 1,500, or 20K."""
    top = max(map(abs, ticks), default=0.0)
    if top >= 1e15 or 0 < top < 1e-4:
        return [f"{t:.0e}".replace("e+", "e") if t else "0" for t in ticks]
    if top >= 10_000:
        return [_compact(t) for t in ticks]
    texts = [f"{t:,.10f}".rstrip("0").rstrip(".") for t in ticks]
    places = max(len(t.partition(".")[2]) for t in texts)
    even = len(ticks) < 3 or math.isclose(ticks[1] - ticks[0], ticks[2] - ticks[1], rel_tol=1e-6)
    return [f"{t:,.{places}f}" if t else "0" for t in ticks] if even else texts


def _compact(v: float) -> str:
    for size, letter in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(v) >= size:
            return f"{v / size:.4g}{letter}"
    return f"{v:.4g}"


# ---------------------------------------------------------------------------- what all charts share
class Chart(QWidget):
    """Title, key, tooltip, keyboard, accessibility and caching. Subclasses place and draw the marks."""

    clicked = Signal(int)

    def __init__(self, title: str = "", empty_text: str = "Nothing to show yet.", click_hint: str = "", parent=None):
        """`click_hint` says what a click does, for example "Click to read the reply"."""
        super().__init__(parent)
        self.title, self.empty_text, self.click_hint = title, empty_text, click_hint
        self.ring = True  # draw a frame while it has the keyboard; False if what is around it does that
        self._hover: int | None = None   # mark under the mouse
        self._cursor: int | None = None  # mark chosen with the keyboard
        self._pressed: int | None = None
        self._placed = None   # (size, geometry)
        self._picture = None  # (size, pixel ratio, QPixmap) of everything except highlight and tooltip
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setAccessibleName(title or "Chart")
        theme.bus.changed.connect(self._on_theme)
        self._describe()

    # --- for subclasses
    def count(self) -> int:
        """How many marks there are."""
        raise NotImplementedError

    def details(self, i: int) -> tuple[str, list[tuple[str | None, str, str]]]:
        """(what mark `i` is, [(theme role of its key or None, value, name), ...])"""
        raise NotImplementedError

    def summary(self) -> str:
        """The chart in one or two sentences, for screen readers."""
        raise NotImplementedError

    def _place(self, w: float, h: float) -> SimpleNamespace:
        raise NotImplementedError

    def _draw(self, p: QPainter, g: SimpleNamespace) -> None:
        raise NotImplementedError

    def _draw_active(self, p: QPainter, g: SimpleNamespace, i: int) -> None:
        raise NotImplementedError

    def _anchor(self, g: SimpleNamespace, i: int) -> QPointF:
        """Where the tooltip of mark `i` points to."""
        raise NotImplementedError

    def _mark_at(self, g: SimpleNamespace, x: float, y: float) -> int | None:
        raise NotImplementedError

    def _order(self) -> list[int]:
        """The marks from left to right."""
        return list(range(self.count()))

    # --- data and state
    def _changed(self):
        n = self.count()
        self._hover = self._pressed = None
        if self._cursor is not None and self._cursor >= n:
            self._cursor = None
        self._forget()
        self._describe()

    def _forget(self):
        self._placed = self._picture = None
        self.updateGeometry()
        self.update()

    def set_title(self, title: str):
        self.title = title
        self.setAccessibleName(title or "Chart")
        self._forget()

    def set_empty_text(self, text: str):
        """What to show while there is no data: say what to do to get some."""
        self.empty_text = text
        self._forget()
        self._describe()

    def _on_theme(self, _name: str):
        self._forget()

    def active(self) -> int | None:
        """The mark that is highlighted: the one under the mouse, or else the one chosen with the keyboard."""
        return self._hover if self._hover is not None else self._cursor if self.hasFocus() else None

    def tooltip_text(self, i: int) -> str:
        head, rows = self.details(i)
        return "; ".join([head, *(": ".join(filter(None, (name, value))) for _role, value, name in rows)])

    def _describe(self):
        text = self.summary() if self.count() else self.empty_text
        if self._cursor is not None:
            text = f"{self.tooltip_text(self._cursor)}. {text}"
        elif self.count():
            text += " Use the arrow keys to go through the values."
        self.setAccessibleDescription(text)

    # --- text
    def _font(self, bold: bool = False, smaller: float = 0.0) -> QFont:
        f = QFont(self.font())
        if smaller and f.pointSizeF() > 0:
            f.setPointSizeF(max(7.0, f.pointSizeF() - smaller))
        f.setBold(bold)
        return f

    def _metrics(self) -> QFontMetricsF:
        return QFontMetricsF(self._font(smaller=1))

    # --- the parts around the marks
    def _top(self, w: float, key: list[tuple[str, str, str]]) -> SimpleNamespace:
        """Places the title and the key: (kind, theme role, text) entries, wrapped onto as many lines as needed."""
        fm, title = self._metrics(), QFontMetricsF(self._font(bold=True))
        y = PAD
        g = SimpleNamespace(title=None, key=[])
        if self.title:
            g.title = QRectF(PAD, y, w - 2 * PAD, title.height())
            y += title.height() + 6
        x = PAD
        for kind, role, text in key:
            width = (0 if kind == "words" else 16) + fm.horizontalAdvance(text) + 1
            if x > PAD and x + width > w - PAD:
                x, y = PAD, y + fm.height() + 2
            g.key.append((kind, role, text, QRectF(x, y, min(width, w - 2 * PAD), fm.height())))
            x += width + 14
        g.top = y + fm.height() + 6 if key else y
        return g

    def _draw_top(self, p: QPainter, g):
        if g.title:
            font = self._font(bold=True)
            p.setFont(font)
            p.setPen(theme.color("text"))
            p.drawText(g.title, Qt.AlignLeft | Qt.AlignVCenter,
                       QFontMetricsF(font).elidedText(self.title, Qt.ElideRight, g.title.width()))
        p.setFont(self._font(smaller=1))
        for kind, role, text, r in g.key:
            middle, indent = r.center().y(), 0 if kind == "words" else 16
            if not indent:
                pass  # only words: there is no mark to explain
            elif kind == "fill":
                p.fillRect(QRectF(r.left(), middle - 4.5, 9, 9), theme.color(role))
            elif kind == "line":
                p.setPen(QPen(theme.color(role), 2))
                p.drawLine(QPointF(r.left(), middle), QPointF(r.left() + 11, middle))
            elif kind == "dashes":
                p.setPen(_dashes(role))
                p.drawLine(QPointF(r.left() - 2, middle), QPointF(r.left() + 13, middle))
            else:
                _cross(p, QPointF(r.left() + 5, middle), 3.5)
            p.setPen(theme.color("muted"))
            _text(p, r.adjusted(indent, 0, 1, 0), Qt.AlignLeft | Qt.AlignVCenter,
                  self._metrics().elidedText(text, Qt.ElideRight, r.width() - indent + 1))

    def _draw_y_axis(self, p: QPainter, g):
        """Hairlines with round numbers beside them. g needs plot, ticks, tick_texts and y()."""
        fm = self._metrics()
        for value, text in zip(g.ticks, g.tick_texts):
            y = round(g.y(value)) + 0.5
            p.setPen(QPen(theme.color("border"), 1))
            p.drawLine(QPointF(g.plot.left(), y), QPointF(g.plot.right(), y))
            p.setPen(theme.color("muted"))
            _text(p, QRectF(0, y - fm.height() / 2, g.plot.left() - 6, fm.height()),
                  Qt.AlignRight | Qt.AlignVCenter, text)

    def _draw_x_axis(self, p: QPainter, g):
        """The texts in g.x_texts (x, text) under the plot, kept inside the chart, and the axis' name."""
        fm = self._metrics()
        p.setPen(theme.color("muted"))
        for x, text in g.x_texts:
            width = fm.horizontalAdvance(text) + 2
            left = min(max(x - width / 2, 1), g.w - width - 1)
            _text(p, QRectF(left, g.plot.bottom() + 5, width, fm.height()), Qt.AlignCenter, text)
        if g.x_label:
            r = QRectF(PAD, g.plot.bottom() + 6 + fm.height(), g.w - 2 * PAD, fm.height())
            _text(p, r, Qt.AlignCenter, fm.elidedText(g.x_label, Qt.ElideRight, r.width()))

    # --- painting
    def _geometry(self) -> SimpleNamespace:
        size = self.size()
        if self._placed is None or self._placed[0] != size:
            self._placed = (size, self._place(size.width(), size.height()))
        return self._placed[1]

    def _draw_all(self, p: QPainter, w: float, h: float, g):
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(QRectF(0, 0, w, h), theme.color("surface"))
        if g is None:
            top = self._top(w, [])
            self._draw_top(p, top)
            p.setFont(self._font())
            p.setPen(theme.color("muted"))
            p.drawText(QRectF(PAD, top.top, w - 2 * PAD, max(0, h - top.top - PAD)),
                       int(Qt.AlignCenter | Qt.TextWordWrap), self.empty_text)
            return
        self._draw_top(p, g)
        self._draw(p, g)

    def paintEvent(self, _event):
        size, ratio = self.size(), self.devicePixelRatioF()
        g = self._geometry() if self.count() else None
        if self._picture is None or self._picture[:2] != (size, ratio):
            picture = QPixmap(QSize(math.ceil(size.width() * ratio), math.ceil(size.height() * ratio)))
            picture.setDevicePixelRatio(ratio)
            p = QPainter(picture)
            self._draw_all(p, size.width(), size.height(), g)
            p.end()
            self._picture = (size, ratio, picture)
        p = QPainter(self)
        p.drawPixmap(0, 0, self._picture[2])
        p.setRenderHint(QPainter.Antialiasing)
        i = self.active()
        if g is not None and i is not None:
            self._draw_active(p, g, i)
            self._draw_tooltip(p, g, i)
        if self.ring and self.hasFocus():
            p.setPen(QPen(theme.color("accent"), 1))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), theme.RADIUS, theme.RADIUS)
        p.end()

    def render(self, width: int, height: int, scale: float = 2.0) -> QImage:  # replaces QWidget.render
        """The chart as a picture of width x height, with `scale` times as many pixels for sharp print."""
        image = QImage(round(width * scale), round(height * scale), QImage.Format_ARGB32_Premultiplied)
        image.setDevicePixelRatio(scale)
        p = QPainter(image)
        self._draw_all(p, width, height, self._place(width, height) if self.count() else None)
        p.end()
        return image

    def _draw_tooltip(self, p: QPainter, g, i: int):
        head, rows = self.details(i)
        small, bold = self._font(smaller=1), self._font(bold=True)
        fs, fb = QFontMetricsF(small), QFontMetricsF(bold)
        view = QRectF(self.visibleRegion().boundingRect())  # a big chart can be partly scrolled out of sight
        if view.isEmpty():
            view = QRectF(self.rect())
        most = view.width() - 2 * PAD - 16
        lines = [(None, "", part) for part in _wrapped(head, fs, most)]
        lines += rows
        if self.click_hint:
            lines += [(None, "", part) for part in _wrapped(self.click_hint, fs, most)]

        def width(line):
            role, value, name = line
            return (16 if role else 0) + (fb.horizontalAdvance(value) + 6 if value else 0) + fs.horizontalAdvance(name)

        w = min(max(map(width, lines)), most) + 16
        heights = [fb.height() if value else fs.height() for _role, value, _name in lines]
        h = sum(heights) + 12
        at = self._anchor(g, i)
        x = at.x() + 12 if at.x() + 12 + w <= view.right() - 2 else at.x() - 12 - w
        x = max(view.left() + 2, min(x, view.right() - w - 2))
        y = at.y() - h - 10 if at.y() - h - 10 >= view.top() + 2 else at.y() + 14
        y = max(view.top() + 2, min(y, view.bottom() - h - 2))
        p.setPen(QPen(theme.color("border"), 1))
        p.setBrush(theme.color("raised"))
        p.drawRoundedRect(QRectF(x, y, w, h), theme.RADIUS, theme.RADIUS)
        y += 6
        for (role, value, name), line in zip(lines, heights):
            left = x + 8
            if role:
                p.setPen(QPen(theme.color(role), 2))
                p.drawLine(QPointF(left, y + line / 2), QPointF(left + 10, y + line / 2))
                left += 16
            if value:
                p.setFont(bold)
                p.setPen(theme.color("text"))
                _text(p, QRectF(left, y, x + w - left - 6, line), Qt.AlignLeft | Qt.AlignVCenter, value)
                left += fb.horizontalAdvance(value) + 6
            p.setFont(small)
            p.setPen(theme.color("muted"))
            room = max(0.0, x + w - left - 7)
            _text(p, QRectF(left, y, room, line), Qt.AlignLeft | Qt.AlignVCenter,
                  fs.elidedText(name, Qt.ElideRight, room))
            y += line

    # --- mouse and keyboard
    def _set_hover(self, i: int | None):
        if i != self._hover:
            self._hover = i
            self.setCursor(Qt.PointingHandCursor if i is not None and self.click_hint else Qt.ArrowCursor)
            self.update()

    def _find(self, event) -> int | None:
        return self._mark_at(self._geometry(), event.position().x(), event.position().y()) if self.count() else None

    def mouseMoveEvent(self, event):
        self._set_hover(self._find(event))

    def leaveEvent(self, _event):
        self._set_hover(None)

    def mousePressEvent(self, event):
        if event.button() == Qt.LeftButton:
            self._pressed = self._find(event)
            if self._pressed is not None:
                self._cursor = self._pressed
                self._describe()
        else:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton:
            i, self._pressed = self._pressed, None
            if i is not None and i == self._find(event):
                self.clicked.emit(i)
        else:
            super().mouseReleaseEvent(event)

    def _moved(self, key, order: list[int], at: int) -> int | None:
        """The place in `order` a key leads to, or None if it isn't a key for moving around."""
        return {Qt.Key_Left: at - 1, Qt.Key_Right: at + 1, Qt.Key_Home: 0, Qt.Key_End: len(order) - 1,
                Qt.Key_PageUp: at - 10, Qt.Key_PageDown: at + 10}.get(key)

    def keyPressEvent(self, event):
        order, key = self._order(), event.key()
        if order:
            if key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space) and self._cursor is not None:
                self.clicked.emit(self._cursor)
                return
            to = self._moved(key, order, order.index(self._cursor) if self._cursor is not None else -1)
            if to is not None:
                self._set_hover(None)  # the mouse may still lie on another mark
                self._cursor = order[max(0, min(to, len(order) - 1))]
                self._describe()
                self.update()
                return
        super().keyPressEvent(event)

    def focusInEvent(self, event):
        if self._cursor is None and self.count() and event.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason):
            self._cursor = self._order()[0]
            self._describe()
        super().focusInEvent(event)
        self.update()

    def focusOutEvent(self, event):
        super().focusOutEvent(event)
        self.update()

    def changeEvent(self, event):
        if event.type() in (QEvent.FontChange, QEvent.StyleChange):
            self._forget()
        super().changeEvent(event)

    def minimumSizeHint(self) -> QSize:
        return QSize(MIN_WIDTH, round(self._metrics().height() * 11) + 2 * PAD)

    def sizeHint(self) -> QSize:
        return QSize(520, round(self._metrics().height() * 15) + 2 * PAD)


def _text(p: QPainter, r: QRectF, align, text: str):
    p.drawText(r, int(align | Qt.TextDontClip | Qt.TextSingleLine), text)


def _wrapped(text: str, fm: QFontMetricsF, width: float) -> list[str]:
    """Text cut into lines that fit; a single word that is too long gets … in the middle."""
    lines: list[str] = []
    for word in text.split():
        longer = f"{lines[-1]} {word}" if lines else word
        if lines and fm.horizontalAdvance(longer) <= width:
            lines[-1] = longer
        else:
            lines.append(fm.elidedText(word, Qt.ElideMiddle, width))
    return lines


def _dashes(role: str) -> QPen:
    pen = QPen(theme.color(role), 1.5)
    pen.setDashPattern([4, 2.7])  # in units of the line's width: 6 on, 4 off
    return pen


def _cross(p: QPainter, at: QPointF, r: float):
    """The sign for a broken value. Always comes with the word in the key or the tooltip."""
    p.setPen(QPen(theme.color("danger"), 2, Qt.SolidLine, Qt.RoundCap))
    p.drawLine(QPointF(at.x() - r, at.y() - r), QPointF(at.x() + r, at.y() + r))
    p.drawLine(QPointF(at.x() - r, at.y() + r), QPointF(at.x() + r, at.y() - r))


def _bar(x: float, width: float, base: float, end: float) -> QPainterPath:
    """A bar from the base line to `end`, rounded at that end only."""
    path, r = QPainterPath(), min(ROUND, width / 2, abs(end - base))
    inward = r if end < base else -r
    path.moveTo(x, base)
    path.lineTo(x, end + inward)
    path.quadTo(x, end, x + r, end)
    path.lineTo(x + width - r, end)
    path.quadTo(x + width, end, x + width, end + inward)
    path.lineTo(x + width, base)
    path.closeSubpath()
    return path


def _lighter(role: str) -> QColor:
    """The colour of a mark that is pointed at: a step towards the text colour."""
    a, b = theme.color(role), theme.color("text")
    return QColor(*(round(x + (y - x) * 0.35) for x, y in zip(a.getRgb()[:3], b.getRgb()[:3])))


def _scale(plot: QRectF, low: float, high: float, log: bool = False):
    """A function from values to y positions."""
    if log:
        low, high = math.log10(low), math.log10(high)
    size = (high - low) or 1.0

    def y(value: float) -> float:
        return plot.bottom() - ((math.log10(value) if log else value) - low) / size * plot.height()

    return y


# ------------------------------------------------------------------------------------ bars
class BarChart(Chart):
    """One bar per name, for example the layers of a model."""

    def __init__(self, title: str = "", **kw):
        self.names: list[str] = []
        self.values: list[float | None] = []
        self.value_text, self.x_label, self.y_label, self.y_ticks = show, "", "", None
        super().__init__(title, **kw)

    def set_data(self, names: list[str], values: list[float | None], value_text=show, x_label: str = "",
                 y_label: str = "", y_ticks=None):
        """`value_text` turns a value into the words shown for it; `x_label` says what the names are.

        `y_label` says what the axis on the left counts. `y_ticks(low, high, most)` gives the values to mark on it and
        their texts, for values that mean something else than they say.
        """
        if len(names) != len(values):
            raise ValueError("Every bar needs a name and a value.")
        self.names, self.values = [str(n) for n in names], _checked(values)
        self.value_text, self.x_label, self.y_label, self.y_ticks = value_text, x_label, y_label, y_ticks
        self._changed()

    def count(self):
        return len(self.values)

    def details(self, i):
        v = self.values[i]
        return f"{self.x_label} {self.names[i]}".strip(), [(None, BROKEN_LONG if v is None else self.value_text(v), "")]

    def summary(self):
        text = f"Bar chart with {_plural(self.count(), 'value')}."
        good = [i for i, v in enumerate(self.values) if v is not None]
        if good:
            top, low = max(good, key=self.values.__getitem__), min(good, key=self.values.__getitem__)
            text += (f" Highest: {self.value_text(self.values[top])} at {self.names[top]}."
                     f" Lowest: {self.value_text(self.values[low])} at {self.names[low]}.")
        return text + _broken_sentence(self.values)

    def _place(self, w, h):
        fm, good = self._metrics(), [v for v in self.values if v is not None]
        g = self._top(w, ([("words", "muted", self.y_label)] if self.y_label else [])
                      + ([("broken", "danger", BROKEN)] if len(good) < len(self.values) else []))
        g.w, g.x_label = w, self.x_label
        bottom = h - PAD - fm.height() * (2 if self.x_label else 1) - 4
        g.top += fm.height()  # room for the number on the highest bar
        low, high = min([0.0, *good]), max([0.0, *good])
        most = max(1, int((bottom - g.top) / (fm.height() * 2)))
        if self.y_ticks:
            g.ticks, g.tick_texts = self.y_ticks(low, high, most)
        else:
            g.ticks = nice_ticks(low, high, most)
            g.tick_texts = tick_texts(g.ticks)
        left = PAD + max(map(fm.horizontalAdvance, g.tick_texts)) + 6
        g.plot = QRectF(left, g.top, w - PAD - left, max(1.0, bottom - g.top))
        g.y = _scale(g.plot, min(g.ticks[0], low), max(g.ticks[-1], high))
        g.slot = g.plot.width() / self.count()
        g.bar = min(MAX_BAR, max(1.0, g.slot - (2 if g.slot >= 5 else 1)))
        most = min(max(map(fm.horizontalAdvance, self.names)), max(g.slot - 8, g.plot.width() / 4))
        every = next(s for s in _steps() if s * g.slot >= most + 8 or s >= self.count())
        g.x_texts = [(self._middle(g, i), fm.elidedText(self.names[i], Qt.ElideMiddle, most + 1))
                     for i in range(0, self.count(), every)]
        return g

    def _middle(self, g, i):
        return g.plot.left() + (i + 0.5) * g.slot

    def _draw_mark(self, p, g, i, color):
        v, x = self.values[i], self._middle(g, i)
        if v is None:
            _cross(p, QPointF(x, g.plot.top() + 5), min(3.5, max(1.5, g.slot / 2 - 1)))
        elif v:
            base, end = g.y(0.0), g.y(v)
            if abs(end - base) < 1:  # too small to see, but not nothing
                end = base - math.copysign(1, v)
            p.fillPath(_bar(x - g.bar / 2, g.bar, base, end), color)

    def _draw(self, p, g):
        self._draw_y_axis(p, g)
        self._draw_x_axis(p, g)
        for i in range(self.count()):
            self._draw_mark(p, g, i, theme.color("accent"))
        base = round(g.y(0.0)) + 0.5
        p.setPen(QPen(theme.color("muted"), 1))
        p.drawLine(QPointF(g.plot.left(), base), QPointF(g.plot.right(), base))
        good = [i for i, v in enumerate(self.values) if v is not None]
        top = max(good, key=self.values.__getitem__, default=None)
        if top is not None and self.values[top] > 0:
            fm, text = self._metrics(), self.value_text(self.values[top])
            width, x = fm.horizontalAdvance(text) + 2, self._middle(g, top)
            left = min(max(x - width / 2, g.plot.left()), g.w - PAD - width)
            words = QRectF(left, g.y(self.values[top]) - fm.height() - 1, width, fm.height())
            p.fillRect(words.adjusted(-2, 1, 2, -1), theme.color("surface"))  # no axis line through the words
            p.setPen(theme.color("text"))
            _text(p, words, Qt.AlignCenter, text)

    def _draw_active(self, p, g, i):
        x = self._middle(g, i)
        p.fillRect(QRectF(x - g.slot / 2, g.plot.top(), g.slot, g.plot.height()), theme.color("text", 18))
        self._draw_mark(p, g, i, _lighter("accent"))

    def _anchor(self, g, i):
        v = self.values[i]
        return QPointF(self._middle(g, i), g.plot.top() + 5 if v is None else g.y(max(v, 0.0)))

    def _mark_at(self, g, x, y):
        if not (g.plot.left() <= x < g.plot.right() and g.plot.top() - 8 <= y <= g.plot.bottom() + 20):
            return None
        return min(int((x - g.plot.left()) / g.slot), self.count() - 1)


# ------------------------------------------------------------------------------------ line
class LineChart(Chart):
    """How a value develops, for example the score at every strength of an edit. Can grow while work goes on."""

    def __init__(self, title: str = "", **kw):
        self.xs: list[float] = []
        self.ys: list[float | None] = []
        self.set_axes()
        super().__init__(title, **kw)

    def set_axes(self, x_label: str = "", y_label: str = "", x_text=None, value_text=show, log: bool = False,
                 x_range: tuple[float, float] | None = None, reference: tuple[float, str] | None = None):
        """How to show the values. Call before set_data() or add_point().

        x_range: the first and last x that will come, so that the axis stays put while points arrive.
        reference: (value, name) of a dashed line to compare with. log: every step up multiplies the value.
        """
        self.x_label, self.y_label, self.x_text, self.value_text = x_label, y_label, x_text, value_text
        self.log, self.x_range, self.reference = log, x_range, reference
        if self.xs:
            self._changed()

    def set_data(self, xs: list[float], ys: list[float | None]):
        if len(xs) != len(ys):
            raise ValueError("Every point needs an x and a y.")
        self.xs, self.ys = [float(x) for x in xs], _checked(ys)
        self._changed()

    def add_point(self, x: float, y: float | None):
        """Add the next point. What the user is pointing at or clicking stays as it is."""
        self.xs.append(float(x))
        self.ys += _checked([y])
        self._forget()
        self._describe()

    def count(self):
        return len(self.xs)

    def _order(self):
        return sorted(range(self.count()), key=self.xs.__getitem__)

    def _name(self, x: float) -> str:
        return self.x_text(x) if self.x_text else show(x)

    def details(self, i):
        y = self.ys[i]
        rows = [(None, BROKEN_LONG, "") if y is None else ("accent", self.value_text(y), self.y_label)]
        if self.reference:
            rows.append(("muted", self.value_text(self.reference[0]), self.reference[1]))
        return f"{self.x_label} {self._name(self.xs[i])}".strip(), rows

    def summary(self):
        text = f"Line chart with {_plural(self.count(), 'point')}."
        good = [i for i in self._order() if self.ys[i] is not None]
        if good:
            text += (f" From {self.value_text(self.ys[good[0]])} at {self._name(self.xs[good[0]])}"
                     f" to {self.value_text(self.ys[good[-1]])} at {self._name(self.xs[good[-1]])}.")
        if self.reference:
            text += f" {self.reference[1]}: {self.value_text(self.reference[0])}."
        return text + _broken_sentence(self.ys)

    def _place(self, w, h):
        fm, good = self._metrics(), [y for y in self.ys if y is not None]
        broken = len(good) < self.count()
        g = self._top(w, ([("line", "accent", self.y_label)] if self.y_label else [])
                      + ([("broken", "danger", BROKEN)] if broken else [])
                      + ([("dashes", "muted", f"{self.reference[1]}: {self.value_text(self.reference[0])}")]
                         if self.reference else []))
        g.w, g.x_label = w, self.x_label
        bottom = h - PAD - fm.height() * (2 if self.x_label else 1) - 4
        g.top += fm.height() / 2
        g.broken_y = g.top + 5
        if broken:  # they get a strip of their own above the scale, because they have no place on it
            g.top += 16
        shown = good + ([self.reference[0]] if self.reference else [])
        g.log = self.log and bool(shown) and min(shown) > 0
        most = max(1, int((bottom - g.top) / (fm.height() * 2)))
        if g.log:
            g.ticks = log_ticks(min(shown), max(shown), most)
        else:
            g.ticks = nice_ticks(min([0.0, *shown]), max(shown, default=1.0), most)
        g.tick_texts = tick_texts(g.ticks)
        left = PAD + max(map(fm.horizontalAdvance, g.tick_texts)) + 6
        g.plot = QRectF(left, g.top, w - PAD - MARKER - left, max(1.0, bottom - g.top))
        g.y = _scale(g.plot, g.ticks[0], g.ticks[-1], g.log)
        low, high = min([*self.xs, *(self.x_range or ())]), max([*self.xs, *(self.x_range or ())])
        room, size = MARKER + 2, high - low

        def x(value):
            if not size:
                return g.plot.center().x()
            return g.plot.left() + room + (value - low) / size * (g.plot.width() - room)

        g.x = x
        g.x_texts = self._x_texts(fm, g, low, high)
        g.points = [QPointF(x(a), g.broken_y if b is None else g.y(b)) for a, b in zip(self.xs, self.ys)]
        return g

    def _x_texts(self, fm, g, low, high):
        if high == low:
            return [(g.x(low), self._name(low))]
        for most in range(max(2, int(g.plot.width() / 40)), 0, -1):
            ticks = [t for t in nice_ticks(low, high, most) if low - 1e-9 <= t <= high * (1 + 1e-9) + 1e-12]
            texts = [self.x_text(t) for t in ticks] if self.x_text else tick_texts(ticks)
            places = [(g.x(t), text, fm.horizontalAdvance(text)) for t, text in zip(ticks, texts)]
            if all(b[0] - a[0] >= (a[2] + b[2]) / 2 + 10 for a, b in zip(places, places[1:])):
                break
        return [(x, text) for x, text, _width in places]

    def _draw(self, p, g):
        self._draw_y_axis(p, g)
        self._draw_x_axis(p, g)
        if self.reference:
            y = g.y(self.reference[0])
            p.setPen(_dashes("muted"))
            p.drawLine(QPointF(g.plot.left(), y), QPointF(g.plot.right(), y))
        order = self._order()
        run = QPolygonF()
        p.setPen(QPen(theme.color("accent"), 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        for i in order + [None]:  # a broken point interrupts the line
            if i is not None and self.ys[i] is not None:
                run.append(g.points[i])
            elif run.count():
                p.drawPolyline(run)
                run = QPolygonF()
        crowded = self.count() * (2 * MARKER + 6) > g.plot.width()
        for i in order:
            if self.ys[i] is None:
                _cross(p, g.points[i], 3.5)
            elif not crowded or self.count() == 1:
                self._dot(p, g.points[i], MARKER, theme.color("accent"))

    @staticmethod
    def _dot(p, at, r, color):
        p.setPen(QPen(theme.color("surface"), 2))
        p.setBrush(color)
        p.drawEllipse(at, r + 1, r + 1)
        p.setBrush(Qt.NoBrush)

    def _draw_active(self, p, g, i):
        x = round(g.points[i].x()) + 0.5
        p.setPen(QPen(theme.color("muted"), 1))
        p.drawLine(QPointF(x, g.broken_y - 5), QPointF(x, g.plot.bottom()))
        if self.ys[i] is None:
            _cross(p, g.points[i], 5)
        else:
            self._dot(p, g.points[i], MARKER + 2, _lighter("accent"))

    def _anchor(self, g, i):
        return g.points[i]

    def _mark_at(self, g, x, y):
        if not (g.plot.left() - 8 <= x <= g.w and g.broken_y - 10 <= y <= g.plot.bottom() + 20):
            return None
        return min(range(self.count()), key=lambda i: abs(g.points[i].x() - x))


# ------------------------------------------------------------------------------- histogram
class Histogram(Chart):
    """How often numbers of each size occur, with a second set drawn over it as an outline."""

    def __init__(self, title: str = "", **kw):
        self.counts: list[int] = []
        self.edges: list[float] = []
        self.outline: list[int] | None = None
        self.below = self.above = 0
        self.names, self.x_label = ("Edited", "Original"), ""
        super().__init__(title, **kw)

    def set_data(self, counts: list[int], edges: list[float], outline: list[int] | None = None, below: int = 0,
                 above: int = 0, names: tuple[str, str] = ("Edited", "Original"), x_label: str = ""):
        """`outline` must use the same edges. `below` and `above`: how many numbers lie outside them."""
        if len(edges) != len(counts) + 1 and (counts or edges) or outline is not None and len(outline) != len(counts):
            raise ValueError("A histogram needs one more edge than it has bins, and one outline value per bin.")
        self.counts, self.edges = list(counts), list(edges)
        self.outline = None if outline is None else list(outline)
        self.below, self.above, self.names, self.x_label = below, above, names, x_label
        self._changed()

    def count(self):
        return len(self.counts)

    def details(self, i):
        rows = [("accent", f"{self.counts[i]:,}", self.names[0] if self.outline else "numbers")]
        if self.outline:
            rows.append(("original", f"{self.outline[i]:,}", self.names[1]))
        if self.below and i == 0:
            rows.append((None, f"{self.below:,}", "even lower"))
        if self.above and i == self.count() - 1:
            rows.append((None, f"{self.above:,}", "even higher"))
        return f"{show(self.edges[i])} to {show(self.edges[i + 1])}", rows

    def _outside(self) -> str:
        parts = [f"{n:,} {side}" for n, side in ((self.below, "lower"), (self.above, "higher")) if n]
        return f"Outside: {', '.join(parts)}" if parts else ""

    def summary(self):
        top = max(range(self.count()), key=self.counts.__getitem__)
        total = sum(self.counts) + self.below + self.above
        text = (f"Histogram of {_plural(total, 'number')} from {show(self.edges[0])} to {show(self.edges[-1])}."
                f" The fullest bar, with {self.counts[top]:,} of them, lies between"
                f" {show(self.edges[top])} and {show(self.edges[top + 1])}."
                if any(self.counts) else "Histogram without any numbers in it.")
        return text + (f" {self._outside()}." if self._outside() else "")

    def _place(self, w, h):
        fm = self._metrics()
        g = self._top(w, [("fill", "accent", self.names[0]), ("line", "original", self.names[1])]
                      if self.outline else [])
        g.w, g.x_label = w, self.x_label
        g.outside = self._outside()
        bottom = h - PAD - fm.height() * (1 + bool(self.x_label) + bool(g.outside)) - 4
        g.top += fm.height() * 0.6
        tallest = [max(pair) for pair in zip(self.counts, self.outline or self.counts)]
        ranked = sorted(tallest, reverse=True)
        # One bin can dwarf all others (the zeros of a pruned tensor). Then the scale fits the others and
        # that bin is drawn with a gap in it and its number.
        g.cut = len(ranked) > 1 and ranked[1] > 0 and ranked[0] > 3 * ranked[1]
        if g.cut:
            g.top += fm.height()
        most = max(1, int((bottom - g.top) / (fm.height() * 2)))
        g.ticks = [t for t in nice_ticks(0, (ranked[1] if g.cut else ranked[0]) or 1, most)
                   if t == int(t)]  # there is no such thing as half a number
        g.tick_texts = tick_texts(g.ticks)
        left = PAD + max(map(fm.horizontalAdvance, g.tick_texts)) + 6
        g.plot = QRectF(left, g.top, w - PAD - left, max(1.0, bottom - g.top))
        g.y = _scale(g.plot, 0, g.ticks[-1])
        g.most = g.ticks[-1]
        g.bin = g.plot.width() / self.count()
        g.tall = g.plot.top() - (fm.height() * 0.6 if g.cut else 0)  # where a bin that is cut ends
        ticks = [t for t in nice_ticks(self.edges[0], self.edges[-1], max(2, int(g.plot.width() / 90)))
                 if self.edges[0] <= t <= self.edges[-1]]
        size = self.edges[-1] - self.edges[0]
        g.x_texts = [(g.plot.left() + (t - self.edges[0]) / size * g.plot.width(), text)
                     for t, text in zip(ticks, tick_texts(ticks))]
        return g

    def _height(self, g, n):
        if not n:
            return g.plot.bottom()
        return g.tall if n > g.most else min(g.y(n), g.plot.bottom() - 1)

    def _draw_bin(self, p, g, i, color):
        gap = 2 if g.bin >= 10 else 1 if g.bin >= 4 else 0
        x, top = g.plot.left() + i * g.bin, self._height(g, self.counts[i])
        r = QRectF(x + gap / 2, top, g.bin - gap, g.plot.bottom() - top)
        p.setRenderHint(QPainter.Antialiasing, gap > 0)
        p.fillRect(r if gap else QRectF(round(x), top, round(x + g.bin) - round(x), r.height()), color)
        p.setRenderHint(QPainter.Antialiasing)

    def _draw(self, p, g):
        fm = self._metrics()
        self._draw_y_axis(p, g)
        self._draw_x_axis(p, g)
        for i in range(self.count()):
            self._draw_bin(p, g, i, theme.color("accent"))
        if self.outline:
            steps = QPolygonF([QPointF(g.plot.left(), g.plot.bottom())])
            for i, n in enumerate(self.outline):
                x, y = g.plot.left() + i * g.bin, self._height(g, n)
                steps.append(QPointF(x, y))
                steps.append(QPointF(x + g.bin, y))
            steps.append(QPointF(g.plot.right(), g.plot.bottom()))
            p.setPen(QPen(theme.color("original"), 2, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin))
            p.drawPolyline(steps)
        if g.cut:
            i = max(range(self.count()), key=lambda k: max(self.counts[k], (self.outline or self.counts)[k]))
            x, y = g.plot.left() + (i + 0.5) * g.bin, g.plot.top() + 6
            half = max(g.bin / 2 + 3, 6)
            p.setPen(QPen(theme.color("surface"), 3))
            p.drawLine(QPointF(x - half, y + 3), QPointF(x + half, y - 3))
            text = f"{max(self.counts[i], (self.outline or self.counts)[i]):,}"
            width = fm.horizontalAdvance(text) + 2
            left = min(max(x - width / 2, g.plot.left()), g.plot.right() - width)
            p.setPen(theme.color("text"))
            _text(p, QRectF(left, g.tall - fm.height() - 1, width, fm.height()), Qt.AlignCenter, text)
        if g.outside:
            r = QRectF(PAD, g.plot.bottom() + 6 + fm.height() * (1 + bool(self.x_label)), g.w - 2 * PAD, fm.height())
            p.setPen(theme.color("muted"))
            _text(p, r, Qt.AlignCenter, fm.elidedText(g.outside, Qt.ElideRight, r.width()))

    def _draw_active(self, p, g, i):
        x = g.plot.left() + i * g.bin
        p.fillRect(QRectF(x, g.tall, g.bin, g.plot.bottom() - g.tall), theme.color("text", 40))
        self._draw_bin(p, g, i, _lighter("accent"))

    def _anchor(self, g, i):
        return QPointF(g.plot.left() + (i + 0.5) * g.bin, self._height(g, self.counts[i]))

    def _mark_at(self, g, x, y):
        if not (g.plot.left() <= x < g.plot.right() and g.tall - 8 <= y <= g.plot.bottom() + 20):
            return None
        return min(int((x - g.plot.left()) / g.bin), self.count() - 1)


# ------------------------------------------------------------------------------------ grid
class HeatGrid(Chart):
    """A table of blocks: orange above 0, blue below, stronger the further from 0. Index: row x columns + column."""

    MAX_BLOCK = 48  # px; a table with one row shouldn't fill the whole chart

    def __init__(self, title: str = "", **kw):
        self.values: list[list[float | None]] = []
        self.limit, self.block_name, self.value_text, self.x_label, self.y_label = 0.0, None, show, "", ""
        super().__init__(title, **kw)

    def set_data(self, values: list[list[float | None]], limit: float | None = None, block_name=None, value_text=show,
                 x_label: str = "", y_label: str = ""):
        """limit: the value with the strongest colour (by default the one furthest from 0).
        block_name(row, column) says in words what a block stands for."""
        if len({len(row) for row in values}) > 1:
            raise ValueError("Every row needs the same number of blocks.")
        self.values = [_checked(row) for row in values if len(row)]
        furthest = max((abs(v) for row in self.values for v in row if v is not None), default=0.0)
        self.limit = furthest if limit is None else abs(float(limit))
        self.block_name, self.value_text, self.x_label, self.y_label = block_name, value_text, x_label, y_label
        self._changed()

    @property
    def cols(self) -> int:
        return len(self.values[0]) if self.values else 0

    def count(self):
        return len(self.values) * self.cols

    def _value(self, i):
        return self.values[i // self.cols][i % self.cols]

    def details(self, i):
        r, c = divmod(i, self.cols)
        v = self.values[r][c]
        name = self.block_name(r, c) if self.block_name else f"Row {r + 1}, column {c + 1}"
        return name, [(None, BROKEN_LONG if v is None else self.value_text(v), "")]

    def summary(self):
        text = f"Grid of {_plural(len(self.values), 'row')} and {_plural(self.cols, 'column')} of blocks."
        flat = [v for row in self.values for v in row]
        good = [i for i, v in enumerate(flat) if v is not None]
        if good:
            i = max(good, key=lambda k: abs(flat[k]))
            text += f" Furthest from 0: {self.value_text(flat[i])} at {self.details(i)[0]}." if flat[i] else (
                " All of them are 0.")
        return text + _broken_sentence(flat)

    def _place(self, w, h):
        fm = self._metrics()
        g = self._top(w, [("broken", "danger", BROKEN)] if any(v is None for row in self.values for v in row) else [])
        left = PAD + (fm.height() + 4 if self.y_label else 0)
        bottom = h - PAD - fm.height() * (2 if self.x_label else 1) - 14
        rows = len(self.values)
        width = min(w - PAD - left, self.MAX_BLOCK * self.cols * 2)
        height = min(max(1.0, bottom - g.top), self.MAX_BLOCK * rows)
        g.w, g.h = w, h
        g.plot = QRectF(left, g.top, width, height)
        g.xs = [round(left + width * i / self.cols) for i in range(self.cols + 1)]
        g.ys = [round(g.top + height * i / rows) for i in range(rows + 1)]
        smallest = min(width / self.cols, height / rows)
        g.gap = 2 if smallest >= 14 else 1 if smallest >= 6 else 0
        return g

    def _block(self, g, i) -> QRectF:
        r, c = divmod(i, self.cols)
        return QRectF(g.xs[c], g.ys[r], max(1, g.xs[c + 1] - g.xs[c] - g.gap), max(1, g.ys[r + 1] - g.ys[r] - g.gap))

    def _draw(self, p, g):
        fm = self._metrics()
        p.setRenderHint(QPainter.Antialiasing, False)
        ground = theme.color("surface_alt")  # blocks that are 0: visible, but not coloured
        for i in range(self.count()):
            r, v = self._block(g, i), self._value(i)
            p.fillRect(r, ground)
            color = theme.heat_color(v / self.limit) if v and self.limit else None
            if color:
                p.fillRect(r, color)
            elif v is None:
                p.fillRect(r, theme.color("danger", 90))
        p.setRenderHint(QPainter.Antialiasing)
        for i in range(self.count()):
            r = self._block(g, i)
            if self._value(i) is None and min(r.width(), r.height()) >= 7:
                _cross(p, r.center(), min(5.0, min(r.width(), r.height()) / 2 - 2))
        p.setPen(theme.color("muted"))
        y = g.plot.bottom() + 4
        if self.x_label:
            r = QRectF(g.plot.left(), y, g.plot.width(), fm.height())
            _text(p, r, Qt.AlignCenter, fm.elidedText(self.x_label, Qt.ElideRight, r.width()))
            y += fm.height()
        if self.y_label and fm.horizontalAdvance(self.y_label) <= g.plot.height():
            p.save()
            p.translate(PAD, g.plot.bottom())
            p.rotate(-90)
            _text(p, QRectF(0, 0, g.plot.height(), fm.height()), Qt.AlignCenter,
                  fm.elidedText(self.y_label, Qt.ElideRight, g.plot.height()))
            p.restore()
        if self.limit and y + 6 + fm.height() <= self.height() + 2:  # all of it, or in a very low window none
            self._draw_scale(p, g, fm, y + 6)

    def _draw_scale(self, p, g, fm, y):
        """What the colours mean: a strip from the lowest to the highest value."""
        ends = [self.value_text(-self.limit), self.value_text(self.limit)]
        widths = [fm.horizontalAdvance(t) for t in ends]
        strip = QRectF(0, y + fm.height() / 2 - 4, max(40.0, min(160.0, g.plot.width() - sum(widths) - 12)), 8)
        strip.moveLeft(max(PAD + widths[0] + 6, g.plot.center().x() - strip.width() / 2))
        p.fillRect(strip, theme.color("surface_alt"))
        shade = QLinearGradient(strip.topLeft(), strip.topRight())
        for at, value in ((0.0, -1.0), (0.5, 0.0), (1.0, 1.0)):
            shade.setColorAt(at, theme.heat_color(value) or theme.color("surface_alt", 0))
        p.fillRect(strip, shade)
        p.setPen(theme.color("muted"))
        _text(p, QRectF(strip.left() - 6 - widths[0], y, widths[0], fm.height()), Qt.AlignRight, ends[0])
        _text(p, QRectF(strip.right() + 6, y, widths[1], fm.height()), Qt.AlignLeft, ends[1])

    def _draw_active(self, p, g, i):
        r = self._block(g, i)
        grow = max(1.0, (10 - min(r.width(), r.height())) / 2)  # tiny blocks get a frame that can be seen
        for color, extra in (("surface", 1.5), ("text", 0.0)):
            p.setPen(QPen(theme.color(color), 2))
            p.drawRect(r.adjusted(-grow - extra, -grow - extra, grow + extra, grow + extra))

    def _anchor(self, g, i):
        return self._block(g, i).center()

    def _mark_at(self, g, x, y):
        if not (g.xs[0] <= x < g.xs[-1] and g.ys[0] <= y < g.ys[-1]):
            return None
        return (bisect_right(g.ys, y) - 1) * self.cols + bisect_right(g.xs, x) - 1

    def _moved(self, key, order, at):
        if key in (Qt.Key_Up, Qt.Key_Down):
            to = at + (self.cols if key == Qt.Key_Down else -self.cols)
            return to if at >= 0 and to in range(len(order)) else max(at, 0)
        return super()._moved(key, order, at)


# --------------------------------------------------------------------------------- helpers
def _checked(values) -> list[float | None]:
    """NaN and infinity have no place on an axis: they are broken too."""
    return [float(v) if v is not None and math.isfinite(v) else None for v in values]


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _broken_sentence(values) -> str:
    n = sum(v is None for v in values)
    return f" {_plural(n, 'value')} {'is' if n == 1 else 'are'} {BROKEN_LONG}." if n else ""


def _steps():
    """1, 2, 5, 10, 20, 50, ..."""
    size = 1
    while True:
        yield from (size, 2 * size, 5 * size)
        size *= 10
