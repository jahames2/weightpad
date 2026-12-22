# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "Which layers matter most?": the model without each of its layers in turn."""
from __future__ import annotations

import math

from PySide6.QtCore import Signal

from .charts import BarChart, log_ticks, nice_ticks, tick_texts
from .experiment_page import ButtonGrid, ExperimentPage, button, card, framed, text_label
from .importance import (ImportanceResult, LayerImportance, as_edit, estimate_seconds, finding, layer_importance,
                         ranked, unsupported)
from .scoring import cant_score, confusion_change

WAITING = -0.0  # draws no bar, like a layer that makes no difference, but copysign can tell the two apart


def _value_text(rise: float) -> str:
    if str(rise) == str(WAITING):
        return "not tested yet"
    text = confusion_change(rise)
    return text.removeprefix("is ")


def _times_ticks(low: float, high: float, most: int) -> tuple[list[float], list[str]]:
    """The bars are as long as the logarithm of the confusion; the axis says how many times as high it is."""
    low, high = math.exp(low), math.exp(min(high, 700.0))
    times = log_ticks(low, high, most) if high > 3 else [t for t in nice_ticks(low, high, most) if t > 0]
    if not any(math.isclose(t, 1) for t in times):  # steps of 100 and more can miss it, and it is the line to compare with
        by = math.log(times[1] / times[0])
        times = [math.exp(by * i) for i in range(math.floor(math.log(low) / by), math.ceil(math.log(high) / by) + 1)]
    while len(times) > 2 and times[1] <= 1 and times[0] < low * 0.9:  # no empty space for a hair below 1
        times = times[1:]
    return [math.log(t) for t in times], [f"{t}×" for t in tick_texts(times)]


def fill_layers_chart(chart: BarChart, result: ImportanceResult, count: int = 0):
    """`count`: how many layers there will be, so that the bars keep their places while the test runs."""
    rises = [x.rise for x in result.layers]
    rises += [WAITING] * (count - len(rises))
    chart.set_data([str(i) for i in range(len(rises))], rises, _value_text, "Layer",
                   "Confusion, compared with the whole model", _times_ticks)


class LayersPage(ExperimentPage):
    scores_changed = Signal(object)  # {layer number: how much worse without it, None if broken}

    TITLE = "Which layers matter most?"
    LEAD = ("A model works in layers, one after the other. This test skips each of them in turn and measures how much "
            "worse the model gets. None of your numbers are changed.")
    START = "Test every layer"
    REASON = "The layers are being tested one by one…"

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self.chosen: LayerImportance | None = None
        self.add_start_row()
        self.finding = text_label("", "title")
        self.chart = BarChart("How much worse the model gets without each layer",
                              click_hint="Click to go to this layer")
        self.chart.clicked.connect(self._pick)
        self.hint = text_label("The taller the bar, the more the layer matters. At 1× the model does as well without "
                               "it, and below that even better.", "muted")
        self.details, lay = card()
        self.layer_text = text_label("", "title")
        lay.addWidget(self.layer_text)
        self.skip = button("Skip this layer", "primary", "layers")
        self.skip.clicked.connect(self._skip)
        self.open_button = button("Go to this layer", None, "tensor")
        self.open_button.setToolTip("Open one of this layer's tensors")
        self.open_button.clicked.connect(self._open)
        lay.addWidget(ButtonGrid([self.skip, self.open_button], (2, 1)))
        for w in (self.finding, framed(self.chart), self.hint, self.details):
            self.result_box.addWidget(w)
        self.finish_setup()

    def why_not(self):
        return cant_score(self.store) or unsupported(self.store.model)

    def describe(self):
        n = self.store.num_layers()
        return f"{n} layer{'' if n == 1 else 's'}, tested with your edits as they are now.{self.alone()}"

    def prepare(self) -> int:
        return self.store.num_layers()

    def estimate(self, job, _settings):
        return estimate_seconds(self.store, job.lease, job.check)

    def run(self, job, _settings):
        return layer_importance(self.store, job.lease, progress=job.report, cancel=lambda: job.cancelled,
                                on_layer=lambda layer: self._live.emit(job, layer))

    def begin(self, count: int):
        self.chosen = None
        self.summary.setText("Every layer skipped once")
        self.finding.hide()
        self.details.hide()
        fill_layers_chart(self.chart, ImportanceResult(), count)

    def on_live(self, layer: LayerImportance):
        if self.result is None:
            self.result = ImportanceResult()
        self.result.layers.append(layer)
        fill_layers_chart(self.chart, self.result, self.settings)
        self._send_scores()

    def headline(self):
        return finding(self.result) or "One layer tested."

    def worth_showing(self, result):
        return bool(result.layers)

    def model_changed(self):
        self.chosen = None
        self.scores_changed.emit({})

    def _send_scores(self):
        self.scores_changed.emit({x.layer: x.rise for x in self.result.layers})

    def show_result(self):
        result = self.result
        fill_layers_chart(self.chart, result)
        text = finding(result)
        if result.cancelled:
            text = f"Stopped after {len(result.layers)} of {self.settings} layers. {text}".strip()
        self.finding.setText(text)
        self.finding.setVisible(bool(text))
        self.chosen = self.chosen or ranked(result)[-1]
        self._show_layer()
        self._send_scores()

    def _pick(self, i: int):
        if self.result is not None and i < len(self.result.layers):
            self.chosen = self.result.layers[i]
            self._show_layer()
            self._open()

    def _show_layer(self):
        layer = self.chosen
        self.layer_text.setText(f"Without layer {layer.layer} the model {confusion_change(layer.rise)}")
        self.details.show()
        self.update_buttons()

    def update_buttons(self):
        self.skip.setEnabled(self.locked is None and self.job is None)
        self.skip.setToolTip(self.locked or "Add this to your edits. You can undo it.")

    def _open(self):
        self.open_tensor.emit(self.chosen.targets[0])

    def _skip(self):
        self.edit_requested.emit(as_edit(self.chosen))
