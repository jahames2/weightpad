# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "Model health check": broken numbers, blank tables, and how much the training changed.

Unlike the other experiments it also works without an open model, on a folder or file that the user chooses.
"""
from __future__ import annotations

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import QComboBox, QFileDialog, QHBoxLayout, QLabel, QSizePolicy, QWidget

from . import health, icons, models, system
from .charts import BarChart, nice_ticks, tick_texts
from .experiment_page import GAP, ExperimentPage, button, card, framed, text_label
from .grid_view import friendly_name
from .health import HealthResult, TableCheck, percent
from .models_dialog import VersionBox, recent_models
from .scoring import AnalysisError

MOST_TABLES = 8  # listed one by one
FILES = "Model files (*.safetensors);;All files (*)"
LOOKS = {"healthy": ("check", "success"), "unchanged": ("warning", "warning"), "blank": ("warning", "warning"),
         "broken": ("error", "danger")}  # verdict: icon and colour


def models_here() -> list[tuple[str, str]]:
    """(id or folder, name) of the models on this computer whose numbers can be read without opening them."""
    found = {}
    listed = [*models.downloaded_models(), *models.saved_models()]
    for m in [*listed, *recent_models({m.model_id for m in listed})]:
        if m.state == "ready" and not m.model_id.lower().endswith(".gguf"):
            found.setdefault(m.model_id, m.name)
    return list(found.items())


def table_text(table: TableCheck) -> str:
    """What is wrong with a table, in a few words."""
    if table.broken:
        share = "all" if table.broken == table.count else f"{table.broken:,} of"
        return f"{share} {table.count:,} numbers broken ({health.kinds([table])})"
    return "nothing but zeros" if table.same == 0 else f"every number is {table.same:g}"


def fill_health_chart(chart: BarChart, result: HealthResult):
    def ticks(low, high, most):
        marks = nice_ticks(low, high, most)
        return marks, [f"{t}%" for t in tick_texts(marks)]

    chart.set_data([str(c.layer) for c in result.layers],
                   [None if c.share is None else 100 * c.share for c in result.layers],
                   lambda v: percent(v / 100), "Layer", "How far the numbers moved, compared with their size", ticks)


class PlaceBox(QWidget):
    """Chooses a model: from a list of those on this computer, or a folder or file."""

    changed = Signal()

    def __init__(self, name: str, first: str):
        super().__init__()
        self.setObjectName("plain")
        self.setStyleSheet("#plain { background: transparent; }")
        self._chosen: dict[str, str] = {}  # folders and files the user picked here
        self.list = VersionBox()
        self.list.setAccessibleName(name)
        self.list.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.list.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.list.setMinimumContentsLength(16)
        self.list.addItem(first, None)
        self.list.currentIndexChanged.connect(self.changed)
        self.folder, self.file = button("Folder…", None, "folder"), button("File…", None, "open")
        self.folder.setToolTip("Choose a model folder on your computer")
        self.file.setToolTip("Choose a .safetensors file on your computer")
        self.folder.setAccessibleName(f"{name}: choose a folder")
        self.file.setAccessibleName(f"{name}: choose a file")
        self.folder.clicked.connect(self._ask_folder)
        self.file.clicked.connect(self._ask_file)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(GAP)
        row.addWidget(self.list, 1)
        row.addWidget(self.folder)
        row.addWidget(self.file)

    def value(self) -> str | None:
        """A model id, folder or file; None for the first line of the list."""
        return self.list.currentData()

    def text(self) -> str:
        return self.list.currentText()

    def set_first(self, text: str):
        self.list.setItemText(0, text)

    def fill(self, found: list[tuple[str, str]]):
        """List these models. What was chosen stays chosen."""
        now, was = self.value(), self.list.blockSignals(True)
        while self.list.count() > 1:
            self.list.removeItem(1)
        for where, name in {**dict(found), **self._chosen}.items():
            self.list.addItem(name, where)
            self.list.setItemData(self.list.count() - 1, where, Qt.ToolTipRole)
        self.list.setCurrentIndex(max(0, self.list.findData(now)) if now else 0)
        self.list.blockSignals(was)
        if self.value() != now:
            self.changed.emit()

    def choose(self, where: str | None):
        if where is not None and self.list.findData(where) < 0:
            self._chosen[where] = system.last_part(where)
            self.list.addItem(self._chosen[where], where)
            self.list.setItemData(self.list.count() - 1, where, Qt.ToolTipRole)
        self.list.setCurrentIndex(0 if where is None else self.list.findData(where))

    def _ask_folder(self):
        path = QFileDialog.getExistingDirectory(self, "Choose a model folder")
        if path:
            self.choose(path)

    def _ask_file(self):
        path, _ = QFileDialog.getOpenFileName(self, "Choose a .safetensors file", "", FILES)
        if path:
            self.choose(path)


class HealthPage(ExperimentPage):
    TITLE = "Model health check"
    LEAD = ("Some models are broken before anyone has touched them, and some were never really trained. This looks at "
            "every number of a model for signs of that. It can also check a model that you haven't opened, even one "
            "that is too big for this computer.")
    START = "Check"
    REASON = "A model's health is being checked…"

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self._outdated = True  # the lists of models on this computer
        self.subject = PlaceBox("Model to check", health.OPEN)
        self.base = PlaceBox("Trained from", "Don't compare")
        for text, box in (("Model to check", self.subject),
                          ("The model it was trained from, if you know it", self.base)):
            label = text_label(text, "title")
            label.setBuddy(box.list)
            box.changed.connect(self._update)
            self.setup_box.addWidget(label)
            self.setup_box.addWidget(box)
        self.add_start_row()

        self.report, lay = card()
        row = QHBoxLayout()
        row.setSpacing(12)
        self.picture = QLabel()
        self.picture.setFixedSize(24, 24)
        self.finding = text_label("", "title")
        row.addWidget(self.picture, 0, Qt.AlignTop)
        row.addWidget(self.finding, 1)
        lay.addLayout(row)
        self.advice = text_label()
        self.list = text_label()
        self.list.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.open_button = button("Go to the first one", None, "tensor")
        self.open_button.setToolTip("Open this table and look at its numbers")
        self.open_button.clicked.connect(self._open_first)
        for w in (self.advice, self.list):
            lay.addWidget(w)
        lay.addWidget(self.open_button, 0, Qt.AlignLeft)
        self.chart = BarChart("How much the training changed each layer")
        self.chart.clicked.connect(self._open_layer)
        self.chart_card = framed(self.chart)
        self.layers_text = text_label()
        self.notes = text_label("", "muted")
        for w in (self.report, self.chart_card, self.layers_text, self.notes):
            self.result_box.addWidget(w)
        self.finish_setup()

    # --- which models there are
    def showEvent(self, event):
        super().showEvent(event)
        self._outdated = True
        self._list_models()

    def _list_models(self):
        """Not while a model is being saved: looking for saved models tidies up after saves that were cut short."""
        if self._outdated and self.isVisible() and not self.store.busy_reason:
            self._outdated = False
            found = models_here()
            self.subject.fill(found)
            self.base.fill(found)

    def set_locked(self, reason):
        super().set_locked(self.store.busy_reason)  # having no model open is no obstacle here
        self._list_models()

    def model_changed(self):
        name = system.last_part(self.store.model_id or "") if self.store.loaded else "none"
        self.subject.set_first(f"{health.OPEN} ({name})" if name else health.OPEN)

    def check_open_model(self):
        """Start straight away with the model that is open."""
        self.subject.choose(None)
        self.base.choose(None)
        self.start()

    # --- settings and run
    def why_not(self):
        if self.subject.value() is None and not self.store.loaded:
            return "No model is open. Choose one from the list, or a folder or file."
        return None

    def describe(self):
        if self.base.value() is None:
            return "Looks for broken numbers and blank tables. Nothing is changed."
        return "Also measures how far the training moved the numbers. Nothing is changed."

    def prepare(self) -> tuple[str | None, str | None]:
        where, base = self.subject.value(), self.base.value()
        if where is not None and where == base:
            raise AnalysisError("You chose the same model twice. Choose the model it was trained from, or “Don't "
                                "compare”.")
        return where, base

    def estimate(self, job, settings):
        return health.estimate_seconds(self.store, *settings, job.check)

    def run(self, job, settings):
        def report(done, total, name):
            job.report(done, total, friendly_name(name) if name else "")

        return health.check(self.store, *settings, report, job.check)

    def begin(self, settings):
        base = f", compared with {self.base.text()}" if settings[1] else ""
        self.summary.setText(f"{self.subject.text()}{base}")
        for w in (self.report, self.chart_card, self.layers_text, self.notes):
            w.hide()

    @property
    def is_stale(self):
        return self.result is not None and self.result.opened and super().is_stale

    def worth_showing(self, result):
        return bool(result.tables)

    def headline(self):
        text = health.finding(self.result)
        return text if self.result.opened else f"{self.result.subject}. {text}"

    def show_result(self):
        r = self.result
        self._draw_icon()
        self.finding.setText(health.finding(r))
        for label, text in ((self.advice, health.advice(r)), (self.layers_text, health.layers_text(r)),
                            (self.notes, "\n".join(health.notes(r)))):
            label.setText(text)
            label.setVisible(bool(text))
        found = r.broken or r.blank
        rows = [f"•  {friendly_name(t.name)}: {table_text(t)}" for t in found[:MOST_TABLES]]
        if len(found) > MOST_TABLES:
            rows.append(f"•  and {len(found) - MOST_TABLES:,} more")
        self.list.setText("\n".join(rows))
        self.list.setVisible(bool(rows))
        self.open_button.setVisible(bool(rows) and r.opened)
        self.report.show()
        moved = any(c.share is None or c.share for c in r.layers) and any(c.share is not None for c in r.layers)
        if moved:
            fill_health_chart(self.chart, r)
            self.chart.click_hint = "Click to go to this layer" if r.opened else ""
        self.chart_card.setVisible(moved)

    def _draw_icon(self):
        icon, role = LOOKS[self.result.verdict]
        self.picture.setPixmap(icons.icon(icon, role).pixmap(QSize(24, 24)))

    def _on_theme(self, name):
        super()._on_theme(name)
        if self.result is not None:
            self._draw_icon()

    def _open_first(self):
        self.open_tensor.emit((self.result.broken or self.result.blank)[0].name)

    def _open_layer(self, i: int):
        if self.result is not None and self.result.opened:
            self.open_tensor.emit(self.result.layers[i].name)
