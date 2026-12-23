# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The "What changed" tab: every tensor that differs from the original, or from a second model if there is one, and
where in it the changes are."""
from __future__ import annotations

import math

from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (QAbstractItemView, QFrame, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSplitter,
                               QStyledItemDelegate, QStyleOptionViewItem, QTableView, QVBoxLayout)

from . import theme
from .center_tabs import Measurement, View
from .charts import HeatGrid
from .diff import TensorDiff, diff_all_steps, difference_blocks_steps, most_changed_cell
from .grid_view import Line, friendly_name
from .reference import Names, names_of
from .scoring import AnalysisError
from .stats import show

BLOCK_ROWS, BLOCK_COLS = 24, 64  # of the picture of one tensor
NAME, COUNT, SHARE, LARGEST, SIZE = range(5)
COLUMNS = (  # {0} is what the model is compared with
    ("Tensor", "The table of numbers, and its real name in the model file"),
    ("Changed", "How many of its numbers differ from {0}"),
    ("Share", "How much of the tensor that is"),
    ("Biggest", "Biggest change: the furthest any single number has moved"),
    ("Size of change", "All changes together, next to the size of the numbers in {0}.\n"
                       "100% means the change is as big as the numbers themselves, as when all are set to 0."),
)


# ------------------------------------------------------------------------- in words
def plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def percent_text(share: float) -> str:
    """A share of 1 as a short percentage; what is tiny never reads as 0%."""
    if 0 < share < 0.0001:
        return "< 0.01%"
    if 0.999 < share < 1:
        return "> 99.9%"
    if share < 0.1:
        return f"{100 * share:.2f}".rstrip("0").rstrip(".") + "%"
    return f"{share:.1%}" if share < 1 else f"{share:,.0%}"


def size_text(d: TensorDiff) -> str:
    """How big the change is next to the original numbers."""
    if d.l2 is None:
        return "broken"
    return "was all 0" if d.relative is None else percent_text(d.relative)


def strength(d: TensorDiff) -> float:
    """The same as a number to sort and colour by. What can't be compared counts as the most."""
    return math.inf if d.relative is None else d.relative


def summary(diffs: list[TensorDiff], names: Names = Names()) -> str:
    """One sentence about the whole model."""
    changed, numbers = [d for d in diffs if d.changed], sum(d.count for d in diffs)
    if not changed:
        return f"Every number is the same as in {names.said('original')}{'' if names.second else ' model'}."
    share = percent_text(sum(d.changed for d in changed) / numbers)
    share = share.replace("<", "less than").replace(">", "more than")
    if names.second:
        return (f"{names.start('edited')} differs from {names.said('original')} in {len(changed):,} of "
                f"{plural(len(diffs), 'tensor')}, {share} of all numbers.")
    return f"You changed {len(changed):,} of {plural(len(diffs), 'tensor')}, {share} of all numbers."


def broken_sentence(diffs: list[TensorDiff], names: Names = Names()) -> str:
    n = sum(d.nonfinite for d in diffs)
    if not n:
        return ""
    broken = f"{plural(n, 'number')} {'is' if n == 1 else 'are'}"
    if names.second:  # not always because of an edit
        return (f"{broken} broken (NaN or infinity) in {names.said('edited')}, which can ruin its replies. Tools → "
                "Model health check says more about them.")
    return (f"{broken} now broken (NaN or infinity), which can ruin the model's replies. Undo the edit that did it, or "
            "restore the tensor.")


# --------------------------------------------------------------------------- table
class ChangesModel(QAbstractTableModel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.rows: list[TensorDiff] = []
        self.names = Names()
        self.outdated = False  # the numbers have changed since; shown dimmed until they are measured again
        self._order = (SIZE, Qt.DescendingOrder)

    def set_rows(self, diffs: list[TensorDiff]):
        self.beginResetModel()
        self.rows, self.outdated = list(diffs), False
        self._sort()
        self.endResetModel()

    def sort(self, column, order=Qt.AscendingOrder):
        self.beginResetModel()
        self._order = (column, order)
        self._sort()
        self.endResetModel()

    def _sort(self):
        """Equal rows stay in the model's own order, whichever way the column is sorted."""
        column, order = self._order
        place = {id(d): i for i, d in enumerate(sorted(self.rows, key=lambda d: _natural(d.name)))}
        self.rows.sort(key=lambda d: place[id(d)])
        if column != NAME:
            self.rows.sort(key=lambda d: self._value(d, column), reverse=order == Qt.DescendingOrder)
        elif order == Qt.DescendingOrder:
            self.rows.reverse()

    @staticmethod
    def _value(d: TensorDiff, column: int) -> float:
        if column == LARGEST:
            return math.inf if d.nonfinite or d.largest is None else d.largest
        return {COUNT: d.changed, SHARE: d.percent, SIZE: strength(d)}[column]

    def row_of(self, name: str | None) -> int:
        return next((i for i, d in enumerate(self.rows) if d.name == name), -1)

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(COLUMNS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal:
            if role == Qt.DisplayRole:
                return COLUMNS[section][0]
            if role == Qt.ToolTipRole:
                return f"{COLUMNS[section][1].format(self.names.said('original'))}\nClick to sort"
            if role == Qt.TextAlignmentRole:
                return int(Qt.AlignVCenter | (Qt.AlignLeft if section in (NAME, SIZE) else Qt.AlignRight))
            if role == Qt.InitialSortOrderRole:
                return int((Qt.AscendingOrder if section == NAME else Qt.DescendingOrder).value)
        return None

    def data(self, index, role=Qt.DisplayRole):
        d = self.rows[index.row()]
        if role in (Qt.DisplayRole, Qt.AccessibleTextRole):
            if index.column() == LARGEST:
                return "broken" if d.nonfinite or d.largest is None else show(d.largest)
            return {NAME: friendly_name(d.name), COUNT: f"{d.changed:,}", SHARE: percent_text(d.percent / 100),
                    SIZE: size_text(d)}[index.column()]
        if role == Qt.ToolTipRole:
            lines = [d.name, f"{d.changed:,} of {plural(d.count, 'number')} changed"]
            if d.largest is not None:
                lines.append(f"Biggest change: {show(d.largest)}")
            if d.nonfinite:
                lines.append(broken_sentence([d], self.names))
            return "\n".join(lines)
        return None


def _natural(name: str) -> list:
    """Layer 2 comes before layer 10."""
    return [(0, int(part), "") if part.isdigit() else (1, 0, part) for part in name.split(".")]


class ChangesDelegate(QStyledItemDelegate):
    """Paints whole rows alike: a two-line name, right-aligned figures and a bar for the size of the change."""

    PAD, BAR = 7, 56

    def _fonts(self, option):
        small = QFont(option.font)
        small.setPointSizeF(max(7.0, small.pointSizeF() - 1))
        return option.font, small

    def sizeHint(self, option, index):
        font, small = self._fonts(option)
        fm = QFontMetrics(font)
        width = fm.horizontalAdvance(index.data()) + 2 * self.PAD
        if index.column() == SIZE:
            width = self.BAR + 8 + fm.horizontalAdvance("was all 0") + 2 * self.PAD
        return QSize(width, fm.height() + QFontMetrics(small).height() + 12)

    def paint(self, p, option, index):
        table, d = option.widget, index.model().rows[index.row()]
        selected = table.selectionModel().isRowSelected(index.row(), QModelIndex())
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        if selected or index.row() == table.hovered:
            p.fillRect(option.rect, theme.color("selection" if selected else "surface_alt"))
        p.setPen(theme.color("border"))
        p.drawLine(option.rect.bottomLeft(), option.rect.bottomRight())
        dim = index.model().outdated
        text = theme.color("muted" if dim else "text")
        font, small = self._fonts(option)
        r = QRectF(option.rect).adjusted(self.PAD, 0, -self.PAD, 0)
        p.setFont(font)
        if index.column() == NAME:
            fm, fs = QFontMetrics(font), QFontMetrics(small)
            top = r.top() + (r.height() - fm.height() - fs.height()) / 2
            p.setPen(text)
            p.drawText(QRectF(r.left(), top, r.width(), fm.height()), int(Qt.AlignLeft | Qt.AlignVCenter),
                       fm.elidedText(index.data(), Qt.ElideRight, int(r.width())))
            p.setFont(small)
            p.setPen(theme.color("muted"))
            p.drawText(QRectF(r.left(), top + fm.height(), r.width(), fs.height()),
                       int(Qt.AlignLeft | Qt.AlignVCenter), fs.elidedText(d.name, Qt.ElideMiddle, int(r.width())))
        else:
            if index.column() == SIZE:
                self._bar(p, QRectF(r.left(), r.center().y() - 3, self.BAR, 6), min(1.0, strength(d)), dim)
            p.setPen(theme.color("danger") if index.data() == "broken" and not dim else text)
            p.drawText(r, int(Qt.AlignRight | Qt.AlignVCenter), index.data())
        p.restore()

    @staticmethod
    def _bar(p, r, share, dim):
        p.setPen(Qt.NoPen)
        p.setBrush(theme.color("border"))
        p.drawRoundedRect(r, 3, 3)
        p.setBrush(theme.color("muted" if dim else "edited"))
        p.drawRoundedRect(QRectF(r.left(), r.top(), max(3.0, r.width() * share), r.height()), 3, 3)


class ChangesTable(QTableView):
    opened = Signal(str)  # Enter or a double-click

    NAME_LETTERS = 24  # when the name would get less room than this, other columns make way
    NAME_LEAST = 80    # px; what it keeps beside the size of the change, however wide the letters are

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hovered = -1
        self.changes = ChangesModel(self)
        self.setModel(self.changes)
        self.setItemDelegate(ChangesDelegate(self))
        self.setAccessibleName("Changed tensors")
        self.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.setSelectionMode(QAbstractItemView.SingleSelection)
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setTabKeyNavigation(False)
        self.setShowGrid(False)
        self.setWordWrap(False)
        self.verticalHeader().hide()
        self.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        head = self.horizontalHeader()
        head.setHighlightSections(False)
        head.setSectionsMovable(False)
        head.setSectionResizeMode(QHeaderView.Fixed)
        head.setSectionResizeMode(NAME, QHeaderView.Stretch)
        self.setSortingEnabled(True)
        self.sortByColumn(SIZE, Qt.DescendingOrder)
        self.setMouseTracking(True)
        self.entered.connect(lambda index: self._hover(index.row()))
        self.doubleClicked.connect(self._open)
        self.changes.modelReset.connect(self.fit_columns)

    def fit_columns(self):
        """Every figure gets the width it needs. In a narrow window, those that can be missed are hidden."""
        self.verticalHeader().setDefaultSectionSize(self.itemDelegate().sizeHint(self._option(), self._any()).height()
                                                    if self.changes.rows else 40)
        room = self.viewport().width() - round(self.NAME_LETTERS * theme.letter_width(self.fontMetrics()))
        for column in (SIZE, COUNT, SHARE, LARGEST):
            self.setColumnHidden(column, False)  # a hidden one doesn't say how much room it needs
            width = max(self.sizeHintForColumn(column), self.horizontalHeader().sectionSizeHint(column))
            room -= width
            self.setColumnHidden(column, room < 0 and column != SIZE)
            self.setColumnWidth(column, width)
        self.setMinimumWidth(self.NAME_LEAST + self.columnWidth(SIZE) + self.width() - self.viewport().width())

    def _option(self):
        option = QStyleOptionViewItem()
        self.initViewItemOption(option)
        return option

    def _any(self):
        return self.changes.index(0, NAME)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.fit_columns()

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() in (QEvent.FontChange, QEvent.StyleChange) and hasattr(self, "changes"):
            self.fit_columns()

    def _hover(self, row):
        if row != self.hovered:
            self.hovered = row
            self.viewport().update()

    def viewportEvent(self, ev):
        if ev.type() == QEvent.Leave:
            self._hover(-1)
        return super().viewportEvent(ev)

    def _open(self, index):
        self.opened.emit(self.changes.rows[index.row()].name)

    def keyPressEvent(self, ev):
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter) and self.currentIndex().isValid():
            self._open(self.currentIndex())
        else:
            super().keyPressEvent(ev)


# ---------------------------------------------------------------------------- view
class DiffView(View):
    open_tensor = Signal(str)
    go_to_cell = Signal(str, int, int)  # tensor, row, column

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self.changes = Measurement(store, self)  # the map uses the same one, so nothing is measured twice
        self.places = Measurement(store, self)   # where in the selected tensor the changes are
        self.selected: str | None = None
        self._shown = None                       # the result that is in the table
        self._drawn = None                       # and the one in the picture
        self._against = None                     # the second model that both are about

        self.sentence, self.hint = QLabel(), QLabel()
        self.sentence.setProperty("role", "title")
        self.hint.setProperty("role", "muted")
        for label in (self.sentence, self.hint):
            label.setWordWrap(True)
        self.table = ChangesTable()
        self.table.opened.connect(self.open_tensor)
        self.table.selectionModel().currentRowChanged.connect(self._row_chosen)
        self.table.changes.modelReset.connect(self._reselect)

        self.detail = QFrame()
        self.detail.setProperty("role", "card")
        self.where = Line()
        self.where.setProperty("role", "title")
        self.legend = QLabel()
        self.legend.setProperty("role", "muted")
        self.legend.setWordWrap(True)
        self.open_btn = QPushButton("Open tensor")
        self.open_btn.setToolTip("Show this tensor in the Numbers tab")
        self.open_btn.clicked.connect(self._open_selected)
        self.picture = HeatGrid(click_hint=self.HINT)
        self.picture.setAccessibleName("Where the changes are")
        self.picture.clicked.connect(self._block_clicked)

        head = QVBoxLayout()
        head.setSpacing(4)
        head.addWidget(self.sentence)
        head.addWidget(self.hint)
        words = QVBoxLayout()
        words.setSpacing(4)
        words.addWidget(self.where)
        words.addWidget(self.legend)
        top = QHBoxLayout()
        top.setSpacing(12)
        top.addLayout(words, 1)
        top.addWidget(self.open_btn, 0, Qt.AlignTop)
        inner = QVBoxLayout(self.detail)
        inner.setContentsMargins(12, 12, 12, 8)
        inner.setSpacing(4)
        inner.addLayout(top)
        inner.addWidget(self.picture, 1)
        self.split = QSplitter(Qt.Vertical)
        self.split.setChildrenCollapsible(False)
        self.split.setHandleWidth(12)
        self.split.addWidget(self.table)
        self.split.addWidget(self.detail)
        self.split.setStretchFactor(0, 1)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([300, 260])
        self.table.setMinimumHeight(100)
        lay = QVBoxLayout(self.content)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(12)
        lay.addLayout(head)
        lay.addWidget(self.split, 1)

        self._name_sides()
        self.setFocusProxy(self.table)
        self.changes.changed.connect(self.refresh)
        self.places.changed.connect(self._show_places)

    HINT = "Click to go there"

    @property
    def names(self) -> Names:
        return self.table.changes.names

    def _name_sides(self):
        """Say what the model is compared with."""
        self.table.changes.names = names_of(self.store)
        self._colors = "Orange went up, blue went down." if not self.names.second else (
            f"Orange is higher than in {self.names.said('original')}, blue is lower.")
        self.legend.setText(f"{self._colors} Click a block to go to its numbers.")
        self._fit()

    def _fit(self):
        """Give the picture itself at least four lines of height; below that nothing can be told from it. In a low
        window the explanation makes way for it, and is said when pointing at a block."""
        self.picture.setMinimumHeight(6 * theme.line_height() + 38)  # two of these lines are its axis and its scale
        m, head = self.content.layout().contentsMargins(), self.content.layout().itemAt(0)
        width = self.width() - m.left() - m.right()
        room = (self.height() - m.top() - m.bottom() - head.heightForWidth(width) - self.content.layout().spacing()
                - self.split.handleWidth() - self.table.minimumHeight())
        beside = width - 24 - 12 - self.open_btn.sizeHint().width()  # the card's margins, and the gap
        explained = 4 + self.legend.heightForWidth(max(1, beside))
        title = self.where.sizeHint().height()

        def needed(words):
            return 24 + 2 + max(words, self.open_btn.sizeHint().height()) + self.picture.minimumHeight()

        show = needed(title + explained) <= room
        self.legend.setVisible(show)
        self.picture.click_hint = self.HINT if show else f"{self._colors} {self.HINT}"
        self.detail.setMinimumHeight(needed(title + explained if show else title))  # the wrapped text counts too

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._fit()

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() == QEvent.FontChange and hasattr(self, "split"):
            self._fit()

    def set_tensor(self, name):
        if name is not None:
            self.selected = name  # shown when it is one of those that changed
            self._reselect()
        super().set_tensor(name)

    def forget(self):
        self.changes.forget()
        self.places.forget()
        self.selected = self._shown = self._drawn = None
        self.table.changes.set_rows([])
        self.picture.set_data([])

    def show_now(self):
        if not self.store.loaded:
            self.show_no_model("diff", "Choose a model with Models in the toolbar. "
                               "What you change in it will be listed here.")
            return
        if self._against is not self.store.second:  # what is there says nothing about this comparison
            self._shown = self._drawn = None
            self.table.changes.set_rows([])
            self._against = self.store.second
        self._name_sides()
        m = self.changes
        m.want("changes", self._measure)
        if m.ready:
            self._show_result(m.result)
        elif m.error:
            self.show_failure(m.error)
        elif self.table.changes.rows:  # keep the old rows in place, but don't pass them off as current
            self.table.changes.outdated = True
            self.table.viewport().update()
            self.sentence.setText(m.status("Measuring what changed"))
            self._hint("The list below is from before your latest edit.")
            self._clear_picture()
        else:
            self.show_empty("diff", m.status("Measuring what changed"))

    def _measure(self):
        return diff_all_steps(self.store, second=self.store.second)

    def _show_result(self, diffs):
        changed = [d for d in diffs if d.changed]
        if self._shown is not diffs or self.table.changes.outdated:
            self._shown = diffs
            self.table.changes.set_rows(changed)
            self.sentence.setText(summary(diffs, self.names))
            broken = broken_sentence(changed, self.names)
            self._hint(broken or "Select a row to see where it changed. Double-click to open it.",
                       "danger" if broken else "muted")
        if changed:
            self.setCurrentWidget(self.content)
            self._show_places()
            return
        n = len(self.store.edits)
        if self.names.second:
            self.show_empty("diff", "No difference",
                            f"Every number in {self.names.said('edited')} is the same as in "
                            f"{self.names.said('original')}.")
            return
        self.show_empty("diff", "Nothing has changed",
                        f"Your {plural(n, 'edit')} left every number as it was." if n else
                        "Every number is the same as in the original model.\n"
                        "Change some in the Numbers tab, or many at once with Tools → Bulk tools. "
                        "Then come back to see what is different.")

    def _hint(self, text, role="muted"):
        self.hint.setText(text)
        if self.hint.property("role") != role:
            self.hint.setProperty("role", role)
            theme.repolish(self.hint)

    # ------------------------------------------------------------- the selected row
    def _reselect(self):
        """Keep the same tensor selected when rows move; otherwise take the first one."""
        rows = self.table.changes.rows
        if rows:
            row = max(0, self.table.changes.row_of(self.selected))
            self.table.selectRow(row)
            self.table.scrollTo(self.table.changes.index(row, NAME))

    def _row_chosen(self, index, _before):
        if index.isValid():
            self.selected = self.table.changes.rows[index.row()].name
            if self.isVisible():
                self._show_places()

    def _open_selected(self):
        self.open_tensor.emit(self.table.changes.rows[self.table.currentIndex().row()].name)

    def _show_places(self):
        """Draw where the selected tensor changed."""
        if not self.changes.ready or not self.table.currentIndex().isValid():
            return
        name = self.table.changes.rows[self.table.currentIndex().row()].name
        self.where.setText(f"Where it changed: {friendly_name(name)}")
        self.places.want(name, lambda: difference_blocks_steps(self.store, name, BLOCK_ROWS, BLOCK_COLS,
                                                               self.store.second))
        if not self.places.ready:
            text = f"This picture couldn't be made. {self.places.error}" if self.places.error else (
                self.places.status("Looking for the changes"))
            self._clear_picture(text)
        elif self._drawn is not self.places.result:
            self._drawn = grid = self.places.result
            one_line = grid.table_rows == 1
            self.picture.set_data(grid.values, block_name=self._block_name, value_text=self._change_text,
                                  x_label="Position" if one_line else "Columns", y_label="" if one_line else "Rows")

    def _clear_picture(self, text="Measuring…"):
        self.picture.set_data([])  # first, because the old blocks need _drawn for their names
        self.picture.set_empty_text(text)
        self._drawn = None

    def _change_text(self, v):
        return f"{'+' if v > 0 else ''}{show(v)}"

    def _block_name(self, row, col):
        r0, r1, c0, c1 = self._drawn.cell_range(row, col)
        columns = _span("Column", c0, c1)
        if self._drawn.table_rows == 1:
            return _span("Position", c0, c1)
        return f"{_span('Row', r0, r1)}, {columns.lower()}"

    def _block_clicked(self, i):
        """Go to the number in that block that changed the most."""
        grid = self._drawn
        if grid is not None and self.places.ready:
            cells = grid.cell_range(*divmod(i, grid.cols))
            try:
                cell = most_changed_cell(self.store, grid.name, cells, self.store.second)
            except AnalysisError as ex:  # the second model's files are gone
                self._clear_picture(ex.user_message)
                return
            self.go_to_cell.emit(grid.name, *cell)


def _span(word: str, start: int, end: int) -> str:
    return f"{word} {start:,}" if end - start == 1 else f"{word}s {start:,} to {end - 1:,}"
