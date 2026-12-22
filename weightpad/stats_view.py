# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The "Stats" tab: how the open tensor's numbers are spread, and what each figure means in plain words."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QVBoxLayout, QWidget

from .center_tabs import ChartCard, Measurement, View
from .charts import Histogram
from .grid_view import Line, friendly_name
from .stats import explain, tensor_stats_steps


class StatsView(View):
    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self.stats = Measurement(store, self)  # (now, original or None if nothing in this tensor changed)
        self._shown = None

        self.title, self.subtitle, self.shape = Line(), Line(), QLabel()
        self.title.setProperty("role", "title")
        self.subtitle.setProperty("role", "muted")
        self.shape.setProperty("role", "chip")
        names = QVBoxLayout()
        names.setSpacing(1)
        names.addWidget(self.title)
        names.addWidget(self.subtitle)
        head = QHBoxLayout()
        head.setSpacing(12)
        head.addLayout(names, 1)
        head.addWidget(self.shape, 0, Qt.AlignVCenter)

        self.chart = Histogram("How often each size of number occurs")
        self.chart.setMinimumHeight(self.chart.minimumSizeHint().height())

        figures = QFrame()
        figures.setProperty("role", "card")
        self.figures = QGridLayout(figures)
        self.figures.setContentsMargins(16, 12, 16, 12)
        self.figures.setHorizontalSpacing(16)
        self.figures.setVerticalSpacing(4)
        self.figures.setColumnStretch(0, 1)

        page = QWidget()
        lay = QVBoxLayout(page)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(12)
        lay.addLayout(head)
        lay.addWidget(ChartCard(self.chart), 1)
        lay.addWidget(figures)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(page)
        outer = QVBoxLayout(self.content)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self.scroll)
        self.setFocusProxy(self.chart)
        self.stats.changed.connect(self.refresh)

    def forget(self):
        self.stats.forget()
        self._shown = None

    def show_now(self):
        name, m = self.name, self.stats
        if not self.store.loaded:
            self.show_no_model("chart", "Choose a model with Models in the toolbar, then pick a tensor "
                               "to see how its numbers are spread.")
            return
        if name not in self.store.params:
            self.show_empty("chart", "Pick a tensor to see its stats",
                            "Click any table in the list on the left. You'll see how big its numbers are, how many are "
                            "0, and how your edits have changed that.")
            return
        m.want(name, lambda: self._measure(name))
        self.title.setText(friendly_name(name))
        self.subtitle.setText(name)
        self.shape.setText(" × ".join(map(str, self.store.params[name].shape)) or "1 number")
        if m.error:
            self.show_failure(m.error)
            return
        self.setCurrentWidget(self.content)
        if not m.ready:
            self._shown = None
            self.chart.set_empty_text(m.status("Measuring this tensor"))
            self.chart.set_data([], [])
            self._show_figures([], [])
        elif self._shown is not m.result:
            self._shown = m.result
            self._show_result(*m.result)

    def _measure(self, name):
        now = yield from tensor_stats_steps(self.store, name)
        if not self.store.is_changed(name):
            return now, None
        return now, (yield from tensor_stats_steps(self.store, name, original=True))

    def _show_result(self, now, before):
        if now.count:
            self.chart.set_data(now.histogram, now.edges, before.histogram if before else None, now.below, now.above,
                                x_label="Size of the number")
        else:
            self.chart.set_empty_text("This table is empty.")
            self.chart.set_data([], [])
        self._show_figures(explain(now), explain(before) if before else [])

    def _show_figures(self, rows, before):
        """For each figure its name, its value and, below them, what it means and what it was."""
        while self.figures.count():
            w = self.figures.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        was = {label: value for label, value, _sentence in before}
        for i, (label, value, sentence) in enumerate(rows):
            if was.get(label, value) != value:
                sentence += f" Before your edits: {was[label]}."
            self.figures.addWidget(self._label(label, "title"), 2 * i, 0)
            self.figures.addWidget(self._label(value, "title", Qt.AlignRight), 2 * i, 1)
            meaning = self._label(sentence, "muted")
            meaning.setContentsMargins(0, 0, 0, 10 if i < len(rows) - 1 else 0)
            self.figures.addWidget(meaning, 2 * i + 1, 0, 1, 2)
        self.figures.parentWidget().setVisible(bool(rows))

    @staticmethod
    def _label(text, role, side=Qt.AlignLeft):
        w = QLabel(text)
        w.setTextFormat(Qt.PlainText)
        w.setProperty("role", role)
        w.setWordWrap(side == Qt.AlignLeft)
        w.setAlignment(side | Qt.AlignTop)
        w.setTextInteractionFlags(Qt.TextSelectableByMouse)
        return w
