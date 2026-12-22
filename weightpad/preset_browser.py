# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The window "Presets": the examples that come with WeightPad and the user's own, to look through and apply.

It never changes the model itself: it closes and emits `preset_chosen(path, sure)`.

A preset may carry an extra entry "measured", which older versions ignore:
    {"times_as_confused": 1.53, "sample": {"prompt": "…", "before": "…", "after": "…"}}
`times_as_confused` compares the scores (scoring.py) with and without the preset; null means that the model broke
down. The examples get it from real runs, see tools/make_examples.py.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QPointF, QRect, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (QComboBox, QDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QListWidget,
                               QListWidgetItem, QPushButton, QScrollArea, QSizePolicy, QSplitter, QStackedWidget,
                               QStyle, QStyledItemDelegate, QVBoxLayout, QWidget)

from . import models, preset_io, theme
from .edits import describe, is_number
from .experiment_page import button, card, retint, text_label
from .preset_io import PresetError, read_preset, user_preset_dir
from .scoring import confusion_change
from .widgets import FlowLayout

ENTRY_ROLE = Qt.UserRole + 1
EXAMPLES, YOURS = "Examples", "Your presets"
EDITS_SHOWN = 8  # in the details; a preset can have thousands
# up to this many times as confused (or as sure) -> the words for it. The meter has one bar for each.
LEVELS = [(1.05, "Barely any change"), (1.25, "Small change"), (2.0, "Clear change"), (10.0, "Big change"),
          (math.inf, "Breaks the model")]
LONG_WORD = re.compile(r"\S{20,}")


# ------------------------------------------------------------------------------- data
@dataclass(eq=False)
class PresetEntry:
    path: Path
    group: str                      # EXAMPLES or YOURS
    name: str
    model: str = ""                 # empty: made for no particular model
    model_name: str = ""
    description: str = ""
    edits: list[dict] = field(default_factory=list)
    times: float | None = None      # how many times as confused the model gets; infinite: it breaks down
    sample: dict | None = None      # prompt, before, after
    problem: str = ""               # why the file can't be read

    @property
    def level(self) -> int | None:
        """1 (barely any change) to 5 (breaks the model), or None if nobody has measured it."""
        if self.times is None:
            return None
        change = max(self.times, 1 / self.times)
        return next(i for i, (limit, _words) in enumerate(LEVELS, 1) if change <= limit)

    @property
    def level_text(self) -> str:
        return "Not measured" if self.level is None else LEVELS[self.level - 1][1]

    @property
    def edits_text(self) -> str:
        return f"{len(self.edits):,} edit{'' if len(self.edits) == 1 else 's'}"

    def matches(self, words: list[str]) -> bool:
        text = f"{self.name} {self.model} {self.model_name} {self.description} {self.path.name}".casefold()
        return all(word in text for word in words)


def breakable(text: str) -> str:
    """Lets long tensor names, file names and what a broken model writes wrap, with invisible spaces inside them."""
    return LONG_WORD.sub(lambda m: re.sub(r"([._/-]|\S{20})", "\\1\u200b", m[0]), text)


def model_label(model_id: str) -> str:
    """A model's name as the Models window shows it."""
    for known in models.CATALOG:
        if known.model_id == model_id:
            return known.name
    try:
        return models.parse(model_id).display_name
    except (models.SourceError, OSError):  # for example a file that has been moved since
        return Path(model_id).name or model_id


def _measured(data: dict) -> tuple[float | None, dict | None]:
    """The optional measurements of a preset. Anything that doesn't look right counts as not measured."""
    found = data.get("measured")
    if not isinstance(found, dict) or "times_as_confused" not in found:
        return None, None
    times = found["times_as_confused"]
    if times is None:
        times = math.inf
    elif not is_number(times) or times <= 0:
        return None, None
    sample = found.get("sample")
    if not isinstance(sample, dict) or not all(isinstance(sample.get(k), str) for k in ("prompt", "before", "after")):
        sample = None
    return float(times), sample


def read_entry(path: Path, group: str) -> PresetEntry:
    try:
        data = read_preset(path)
    except PresetError as ex:
        return PresetEntry(path, group, path.name, problem=str(ex))
    model = data.get("model") or ""
    times, sample = _measured(data)
    return PresetEntry(path, group, " ".join((data.get("name") or path.stem).split()), model,
                       model_label(model) if model else "", (data.get("description") or "").strip(), data["edits"],
                       times, sample)


def find_presets() -> list[PresetEntry]:
    """The examples in their own order, then the user's presets by name; files that can't be read come last."""
    out = []
    for folder, group in ((preset_io.EXAMPLES_DIR, EXAMPLES), (user_preset_dir(create=False), YOURS)):
        try:
            files = sorted(p for p in folder.glob("*.json") if p.is_file())
        except OSError:
            continue
        found = [read_entry(p, group) for p in files]
        if group == YOURS:
            found.sort(key=lambda e: e.name.casefold())
        out += sorted(found, key=lambda e: bool(e.problem))
    return out


# ---------------------------------------------------------------------------- painting
def meter_size(line: int) -> QSize:
    """Five bars, as high as fits next to text of this line height."""
    bar = max(4, round(line * 0.26))
    return QSize(5 * bar + 4 * 2, round(line * 0.8))


def paint_meter(p: QPainter, where: QRectF, level: int | None):
    """Rising bars, as many filled as the level says. The words are always next to it or in its tooltip."""
    width = (where.width() - 4 * 2) / 5
    role = "danger" if level == 5 else "warning" if level == 4 else "accent"
    p.save()
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    for i in range(5):
        height = where.height() * (0.36 + 0.16 * i)
        p.setBrush(theme.color(role) if level and i < level else theme.color("muted", 70))
        p.drawRoundedRect(QRectF(where.left() + i * (width + 2), where.bottom() - height, width, height), 1.5, 1.5)
    p.restore()


class Meter(QWidget):
    def __init__(self):
        super().__init__()
        self.level: int | None = None
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def set_level(self, level: int | None):
        self.level = level
        self.update()

    def sizeHint(self):
        return meter_size(round(self.fontMetrics().height() * 1.4))

    def paintEvent(self, _ev):
        paint_meter(QPainter(self), QRectF(self.rect()), self.level)


class PresetDelegate(QStyledItemDelegate):
    """Two lines for each preset: the name with the meter, then the model and the number of edits."""
    PAD = 10

    def __init__(self, browser: "PresetBrowser"):
        super().__init__(browser)
        self.browser = browser

    @staticmethod
    def _fonts(base: QFont) -> tuple[QFont, QFont]:
        name, small = QFont(base), QFont(base)
        name.setWeight(QFont.DemiBold)
        small.setPointSizeF(max(7.5, base.pointSizeF() - 1))
        return name, small

    def sizeHint(self, option, index):
        name, small = self._fonts(option.font)
        if index.data(ENTRY_ROLE) is None:
            return QSize(0, QFontMetrics(small).height() + 16)
        return QSize(0, QFontMetrics(name).height() + QFontMetrics(small).height() + 4 + 2 * 8)

    def paint(self, p, option, index):
        entry: PresetEntry | None = index.data(ENTRY_ROLE)
        name_font, small = self._fonts(option.font)
        p.save()
        p.setRenderHint(QPainter.Antialiasing)
        r = QRect(option.rect)
        if entry is None:  # a heading
            p.setFont(small)
            p.setPen(theme.color("muted"))
            p.drawText(r.adjusted(self.PAD, 4, -self.PAD, 0), Qt.AlignLeft | Qt.AlignVCenter,
                       index.data(Qt.DisplayRole))
            p.restore()
            return
        box = QRectF(r).adjusted(4.5, 1.5, -4.5, -1.5)
        selected = bool(option.state & QStyle.State_Selected)
        if selected or option.state & QStyle.State_MouseOver:
            p.setBrush(theme.color("selection" if selected else "surface_alt"))
            focused = selected and option.state & QStyle.State_Active and option.widget.hasFocus()
            p.setPen(theme.color("accent") if focused else Qt.NoPen)
            p.drawRoundedRect(box, theme.RADIUS, theme.RADIUS)
        inner = r.adjusted(self.PAD + 4, 8, -self.PAD - 4, -8)
        first, second = QFontMetrics(name_font), QFontMetrics(small)
        right = inner.right()
        if not entry.problem:
            size = meter_size(first.height())
            paint_meter(p, QRectF(QPointF(right - size.width(), inner.top() + (first.height() - size.height()) / 2),
                                  size), entry.level)
            right -= size.width() + 12
        self._line(p, name_font, "muted" if entry.problem else "text", QRect(inner.left(), inner.top(),
                   right - inner.left(), first.height()), entry.name)

        line = QRect(inner.left(), inner.bottom() - second.height() + 1, inner.width(), second.height())
        if self.browser.fits(entry):
            width = second.horizontalAdvance("Fits") + 14
            badge = QRectF(line.right() - width, line.top(), width, line.height())
            p.setPen(Qt.NoPen)
            p.setBrush(theme.color("success", 40))
            p.drawRoundedRect(badge, badge.height() / 2, badge.height() / 2)
            p.setFont(small)
            p.setPen(theme.color("success"))
            p.drawText(badge, Qt.AlignCenter, "Fits")
            line.setRight(line.right() - width - 8)
        about = second_line(entry)
        if second.horizontalAdvance(about) > line.width() and entry.model_name:
            about = entry.model_name  # the number of edits is on the right as well
        self._line(p, small, "muted", line, about)
        p.restore()

    @staticmethod
    def _line(p, font, role, where, text):
        p.setFont(font)
        p.setPen(theme.color(role))
        p.drawText(where, Qt.AlignLeft | Qt.AlignVCenter | Qt.TextSingleLine,
                   QFontMetrics(font).elidedText(text, Qt.ElideRight, where.width()))


def second_line(entry: PresetEntry) -> str:
    return "Can't be read" if entry.problem else f"{entry.model_name or 'Any model'}  ·  {entry.edits_text}"


# ----------------------------------------------------------------------------- details
def chip(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setProperty("role", "chip")
    label.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
    return label


class Details(QScrollArea):
    """Everything about one preset."""

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setSpacing(12)
        self.name = text_label("", "heading")
        self.model, self.count, self.fits = chip(), chip(), chip("Fits the open model")
        self.fits.setProperty("role", "success")
        chips = FlowLayout(spacing=8)  # on two lines rather than cut off
        for w in (self.model, self.count, self.fits):
            chips.addWidget(w)
        self.description = text_label()

        self.effect, box = card()
        head = QHBoxLayout()
        head.setSpacing(10)
        self.meter, self.level = Meter(), text_label("", "title")
        head.addWidget(self.meter)
        head.addWidget(self.level, 1)
        box.addLayout(head)
        self.score = text_label("", "muted")
        box.addWidget(self.score)

        self.sample, box = card()
        self.prompt = text_label("", "title")
        box.addWidget(self.prompt)
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(1, 1)
        self.before, self.after = text_label(), text_label()
        for row, (title, answer) in enumerate((("Before", self.before), ("After", self.after))):
            grid.addWidget(text_label(title, "muted"), row, 0, Qt.AlignTop)
            grid.addWidget(answer, row, 1)
        box.addLayout(grid)

        self.edits, box = card()
        box.addWidget(text_label("What it changes", "title"))
        self.edit_list = text_label("", "muted")
        box.addWidget(self.edit_list)
        for w in (self.name, chips, self.description, self.effect, self.sample, self.edits):
            lay.addLayout(w) if w is chips else lay.addWidget(w)
        lay.addStretch(1)
        self.setWidget(page)
        self._fit()

    def _fit(self):
        """Give wrapped texts their full height, and the page a margin next to the scroll bar if there is one."""
        page, room = self.widget(), self.contentsRect()
        lay = page.layout()
        for frame in (self.effect, self.sample, self.edits):
            frame.layout().activate()  # so that the page hears of new texts now
        for right, width in ((0, room.width()), (8, room.width() - self.verticalScrollBar().sizeHint().width())):
            lay.setContentsMargins(16, 4, right, 8)
            lay.activate()
            page.setMinimumHeight(lay.totalHeightForWidth(width))
            if page.minimumHeight() <= room.height():
                break

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._fit()

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() == ev.Type.FontChange and self.widget():
            self._fit()

    def show_entry(self, e: PresetEntry, fits: bool):
        self.name.setText(breakable(e.name))
        self.model.setText(self.fontMetrics().elidedText(e.model_name or "Any model", Qt.ElideMiddle,
                                                         13 * self.fontMetrics().height()))
        self.model.setToolTip(e.model)
        self.count.setText(e.edits_text)
        self.fits.setVisible(fits)
        for w in (self.model, self.count, self.effect, self.edits):
            w.setVisible(not e.problem)
        self.description.setText(breakable(e.problem or e.description or "This preset has no description."))
        self.description.setProperty("role", None if e.description else "muted")
        theme.repolish(self.description)
        self.meter.set_level(e.level)
        self.level.setText(e.level_text)
        if e.times is None:
            self.score.setText("Apply it, then use the Experiments tab to see what it does.")
        else:
            change = confusion_change(math.log(e.times) if math.isfinite(e.times) else None)
            self.score.setText(f"Measured on a few short texts: with these edits the model {change}.")
        self.sample.setVisible(bool(e.sample))
        if e.sample:
            self.prompt.setText(breakable(f"“{e.sample['prompt']}”"))
            self.before.setText(breakable(e.sample["before"]) or "(no answer)")
            self.after.setText(breakable(e.sample["after"]) or "(no answer)")
        lines = [describe(edit) for edit in e.edits[:EDITS_SHOWN]]
        if len(e.edits) > EDITS_SHOWN:
            lines.append(f"… and {len(e.edits) - EDITS_SHOWN:,} more")
        self.edit_list.setText(breakable("\n".join(lines)) or "Nothing: its list of edits is empty.")
        self._fit()
        self.verticalScrollBar().setValue(0)


# ------------------------------------------------------------------------------ window
class PresetBrowser(QDialog):
    # The path of the preset to apply, and whether the user has already agreed to open another model for it (the
    # button said so). Emitted once the window has closed.
    preset_chosen = Signal(str, bool)

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.entries: list[PresetEntry] = []
        self.setWindowTitle("Presets")
        self.setModal(True)

        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 16)
        v.setSpacing(12)
        v.addWidget(text_label("Presets", "heading"))
        v.addWidget(text_label("A preset is a saved list of edits. Pick one to see what it does to a model, then "
                               "try it in the chat.", "muted"))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search presets")
        self.search.setAccessibleName("Search presets")
        self.search.setClearButtonEnabled(True)
        self.search.installEventFilter(self)
        self.source, self.model_filter = QComboBox(), QComboBox()
        self.source.setAccessibleName("Which presets to show")
        self.model_filter.setAccessibleName("Show presets for this model")
        self.model_filter.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.model_filter.setMinimumContentsLength(18)
        for text, group in (("All presets", ""), (EXAMPLES, EXAMPLES), (YOURS, YOURS)):
            self.source.addItem(text, group)
        filters = QHBoxLayout()
        filters.setSpacing(8)
        filters.addWidget(self.search, 1)
        filters.addWidget(self.source)
        filters.addWidget(self.model_filter)
        v.addLayout(filters)

        self.list = QListWidget()
        self.list.setAccessibleName("Presets")
        self.list.setItemDelegate(PresetDelegate(self))
        self.list.setMouseTracking(True)
        self.list.setVerticalScrollMode(QListWidget.ScrollPerPixel)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.empty, box = card(16)
        self.empty_title, self.empty_text = text_label("", "title"), text_label("", "muted")
        self.clear = button("Show all presets", None, "close")
        self.clear.clicked.connect(self.clear_filters)
        box.addStretch(1)
        for w in (self.empty_title, self.empty_text):
            w.setAlignment(Qt.AlignCenter)
            box.addWidget(w)
        box.addWidget(self.clear, 0, Qt.AlignCenter)
        box.addStretch(1)
        self.left = QStackedWidget()
        self.left.addWidget(self.list)
        self.left.addWidget(self.empty)
        self.details, self.nothing = Details(), text_label("Choose a preset on the left to see what it does.", "muted")
        self.nothing.setAlignment(Qt.AlignCenter)
        self.right = QStackedWidget()
        self.right.addWidget(self.details)
        self.right.addWidget(self.nothing)
        split = QSplitter()
        split.setChildrenCollapsible(False)
        split.addWidget(self.left)
        split.addWidget(self.right)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        v.addWidget(split, 1)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.note = text_label("", "muted")
        self.folder = button("Show in folder", None, "folder")
        self.folder.clicked.connect(self._show_folder)
        self.close_button = QPushButton("Close")
        self.close_button.setAutoDefault(False)
        self.close_button.clicked.connect(self.reject)
        self.apply = button("Apply", "primary", "check")
        self.apply.setDefault(True)
        self.apply.clicked.connect(self.choose)
        foot.addWidget(self.note, 1)
        for b in (self.folder, self.close_button, self.apply):
            foot.addWidget(b)
        v.addLayout(foot)

        self.search.textChanged.connect(self._fill)
        self.source.currentIndexChanged.connect(self._fill)
        self.model_filter.currentIndexChanged.connect(self._fill)
        self.list.currentItemChanged.connect(self._show_current)
        self.list.itemDoubleClicked.connect(self.choose)
        theme.bus.changed.connect(self._retheme)
        store.on_busy_changed(self._update_apply)

        em, room = self.fontMetrics().height(), self.screen().availableSize() * 0.92
        self.left.setMinimumWidth(min(17 * em, room.width() // 3))
        self.right.setMinimumWidth(min(20 * em, room.width() // 2))
        self.resize(min(max(900, 54 * em), room.width()), min(max(620, 36 * em), room.height()))
        split.setSizes([self.width() * 2 // 5, self.width() * 3 // 5])
        self.reload()
        self.search.setFocus()

    # ------------------------------------------------------------------- content
    def reload(self):
        """Read the presets again from the disk."""
        self.entries = find_presets()
        used = {e.model: e.model_name for e in self.entries if e.model}
        wanted = self.model_filter.currentData()
        self.model_filter.blockSignals(True)
        self.model_filter.clear()
        self.model_filter.addItem("All models", "")
        for model, label in sorted(used.items(), key=lambda x: (x[0] != self.store.model_id, x[1].casefold(), x[0])):
            self.model_filter.addItem(f"{label} (open now)" if model == self.store.model_id else label, model)
            self.model_filter.setItemData(self.model_filter.count() - 1, model, Qt.ToolTipRole)
        self.model_filter.setCurrentIndex(max(0, self.model_filter.findData(wanted)))
        self.model_filter.blockSignals(False)
        self._fill()

    def fits(self, entry: PresetEntry) -> bool:
        return bool(entry.model) and entry.model == self.store.model_id

    def current(self) -> PresetEntry | None:
        item = self.list.currentItem()
        return item.data(ENTRY_ROLE) if item else None

    def shown(self) -> list[PresetEntry]:
        found = (self.list.item(i).data(ENTRY_ROLE) for i in range(self.list.count()))
        return [e for e in found if e is not None]

    def clear_filters(self):
        self.search.clear()
        self.source.setCurrentIndex(0)
        self.model_filter.setCurrentIndex(0)
        self.search.setFocus()

    def _fill(self, *_):
        words, group = self.search.text().casefold().split(), self.source.currentData()
        model, before = self.model_filter.currentData(), self.current()
        found = [e for e in self.entries
                 if (not group or e.group == group) and (not model or e.model == model) and e.matches(words)]
        self.list.blockSignals(True)
        self.list.clear()
        heading, chosen = None, None
        for e in found:
            if e.group != heading:
                heading = e.group
                count = sum(x.group == heading for x in found)
                item = QListWidgetItem(f"{heading} ({count:,})", self.list)
                item.setFlags(Qt.NoItemFlags)
            item = QListWidgetItem(e.name, self.list)
            item.setData(ENTRY_ROLE, e)
            item.setToolTip(e.name if e.problem else f"{e.name}\n{e.level_text}")
            item.setData(Qt.AccessibleTextRole, f"{e.name}, {second_line(e)}"
                         + ("" if e.problem else f", {e.level_text}")
                         + (", fits the open model" if self.fits(e) else ""))
            if chosen is None or e is before:
                chosen = item
        self.list.setCurrentItem(chosen)
        self.list.blockSignals(False)
        self.left.setCurrentWidget(self.list if found else self.empty)
        self.right.setVisible(bool(found))
        if not found:
            self._explain_empty(group)
        self._show_current()

    def _explain_empty(self, group: str):
        any_here = any(not group or e.group == group for e in self.entries)
        if any_here:
            title, text = "No preset matches", "Try another word, or choose another model."
        else:
            title = "No presets of your own yet" if group == YOURS else "No presets yet"
            text = "Change some numbers, then choose File → Save preset. It will show up here."
        self.empty_title.setText(title)
        self.empty_text.setText(text)
        self.clear.setVisible(bool(self.entries))

    def _show_current(self, *_):
        e = self.current()
        self.right.setCurrentWidget(self.details if e else self.nothing)
        if e:
            self.details.show_entry(e, self.fits(e))
        self.folder.setVisible(bool(e) and e.group == YOURS)
        self._update_apply()

    def _needs_other_model(self) -> bool:
        e = self.current()
        return bool(e and e.model and not self.fits(e))

    def _update_apply(self):
        e, busy, other = self.current(), self.store.busy_reason, self._needs_other_model()
        self.apply.setText("Open model and apply" if other else "Apply")
        no_model = bool(e) and not e.model and not self.store.loaded
        self.apply.setEnabled(bool(e) and not e.problem and not busy and not no_model)
        if not e or e.problem:
            note = ""
        elif busy:
            note = busy
        elif no_model:
            note = "Open a model first."
        elif other:
            note = f"Made for {breakable(e.model_name)}."
        elif self.store.edits:
            note = "Replaces your edits. Undo brings them back."
        else:
            note = ""
        self.note.setText(note)

    # ------------------------------------------------------------------- actions
    def choose(self, *_):
        if self.apply.isEnabled():
            path, sure = str(self.current().path), self._needs_other_model()
            self.accept()
            self.preset_chosen.emit(path, sure)

    def _show_folder(self):
        from .models_dialog import show_in_folder

        show_in_folder(str(self.current().path))

    def eventFilter(self, obj, ev):
        """The arrow keys move through the list while the search field has the focus."""
        if obj is self.search and ev.type() == ev.Type.KeyPress and ev.key() in (
                Qt.Key_Up, Qt.Key_Down, Qt.Key_PageUp, Qt.Key_PageDown):
            self.list.keyPressEvent(ev)
            return True
        return super().eventFilter(obj, ev)

    def _retheme(self, *_):
        retint(self)
        self.list.viewport().update()
        self.details.meter.update()
