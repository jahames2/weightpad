# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "How much can it take?": one edit at rising strengths, scored one after the other."""
from __future__ import annotations

import math
from dataclasses import dataclass

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QLineEdit, QSpinBox, QVBoxLayout

from .charts import LineChart
from .experiment_page import (CONFUSION, GAP, ChipRow, ExperimentPage, ReplyPair, button, card, framed, group,
                              score_text, text_label)
from .grid_view import friendly_name
from .model_store import is_norm, layer_of
from .scoring import AnalysisError, cant_score, confusion_change
from .sweep import (DEFAULT_VALUES, NO_CHANGE, SweepResult, at_strength, estimate_seconds, finding, point_rise,
                    strength_key, strongest_that_holds, sweep, value_text)
from .tools_panel import OPS

ACTIONS = ("prune", "random_zero", "noise", "scale")
SCOPES = [("all", "Whole model"), ("layer", "One layer"), ("part", "One kind of part"), ("tensor", "Open tensor")]
DONE = {"prune": "deleted smallest {}", "random_zero": "deleted random {}", "noise": "noise × {}",
        "scale": "multiplied by {}"}
SAMPLE_PROMPT = "What is the capital of France?"
MOST_VALUES = 30
WIDE = 10  # when the highest score is this many times the lowest, every step up the chart multiplies


@dataclass
class SweepSettings:
    edit: dict
    values: list[float]
    prompts: list[str]
    where: str


def part_of(name: str) -> str:
    """The kind of part a tensor is, whatever its layer: "Attention output"."""
    text = friendly_name(name)
    return text.split(" · ", 1)[1] if layer_of(name) is not None and " · " in text else text


def is_percent(op: str) -> bool:
    return strength_key({"op": op}) == "fraction"


def values_text(op: str, values: list[float]) -> str:
    return ", ".join(f"{v * 100 if is_percent(op) else v:g}" for v in values)


def parse_values(op: str, text: str) -> list[float]:
    """What the user typed as strengths, sorted and without repeats, or AnalysisError with what to type."""
    example = values_text(op, DEFAULT_VALUES[op][:4])
    out = set()
    for word in text.replace(",", " ").replace(";", " ").replace("%", " ").replace("−", "-").split():
        try:
            v = float(word)
        except ValueError:
            v = math.nan
        if not math.isfinite(v):
            raise AnalysisError(f"“{word[:20]}” isn't a number. Type numbers with commas between them, "
                                f"for example {example}.")
        if is_percent(op):
            if not 0 <= v <= 100:
                raise AnalysisError("Percentages must be between 0 and 100.")
            v = round(v / 100, 12)  # 7 / 100 is 0.07 only after rounding
        elif op == "noise" and not 0 <= v <= 1000:
            raise AnalysisError("The noise strength must be between 0 and 1,000.")
        elif abs(v) > 1000:
            raise AnalysisError("The factor must be between -1,000 and 1,000.")
        out.add(v + 0.0)  # turns -0 into 0
    if not out:
        raise AnalysisError(f"Type at least one strength, for example {example}.")
    if len(out) > MOST_VALUES:
        raise AnalysisError(f"That is {len(out)} strengths. Use at most {MOST_VALUES}, or the test takes very long.")
    return sorted(out)


def _y(point) -> float | None:
    return None if point.score.broken else point.score.perplexity


def set_sweep_axes(chart: LineChart, result: SweepResult, values: list[float]):
    edit, scores = result.edit, [_y(p) for p in [result.baseline, *result.points] if _y(p) is not None]
    chart.set_axes("Strength", "Confusion score", lambda v: value_text(edit, v), score_text,
                   log=max(scores) > WIDE * min(scores), x_range=(min(values), max(values)),
                   reference=(result.baseline.score.perplexity, "Without this edit"))


def original_title(store) -> str:
    """What to call the open model without its edits. "Original" alone could be taken for the second model."""
    return "Original model" if store.second is None else "The open model without edits"


def fill_sweep_chart(chart: LineChart, result: SweepResult):
    """Used by the page and by the report."""
    set_sweep_axes(chart, result, [p.value for p in result.points])
    chart.set_data([p.value for p in result.points], [_y(p) for p in result.points])


class SweepPage(ExperimentPage):
    TITLE = "How much can it take?"
    LEAD = ("Make one change stronger and stronger, and see at which point the model starts to struggle. Your own "
            "edits stay exactly as they are.")
    START = "Start the test"
    REASON = "An edit is being tested at different strengths…"

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self.tensor: str | None = None
        self.where = ""         # what the result was measured on, in words
        self.chosen = None      # the point whose details are shown
        self._typed: dict[str, str] = {}  # strengths per action, as the user left them
        self._build_setup()
        self._build_results()
        self._choose_action(self.action.value())
        self._show_scope()
        self.finish_setup()

    # --- settings
    def _build_setup(self):
        box = self.setup_box
        self.action = ChipRow([(k, next(label for key, label, _ in OPS if key == k)) for k in ACTIONS],
                              "What to do")
        self.action.chosen.connect(self._choose_action)
        self.help = text_label("", "muted")
        self.scope = ChipRow(SCOPES, "Where")
        self.scope.chosen.connect(self._show_scope)
        self.layer = QSpinBox()
        self.layer.setAccessibleName("Layer")
        self.layer.setPrefix("Layer ")
        self.layer.valueChanged.connect(self._update)
        self.part = QComboBox()
        self.part.setAccessibleName("Kind of part")
        self.part.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.part.setMinimumContentsLength(16)
        self.part.currentIndexChanged.connect(self._update)
        self.values = QLineEdit()
        self.values.textEdited.connect(self._values_edited)
        self.values.textChanged.connect(self._update)
        self.values_label = self._field("", self.values)
        self.reset = button("Reset")
        self.reset.setToolTip("Go back to the suggested strengths")
        self.reset.clicked.connect(self._reset_values)
        self.prompt = QLineEdit(SAMPLE_PROMPT)
        self.prompt.setClearButtonEnabled(True)
        self.prompt.setMaxLength(2000)
        self.prompt.setPlaceholderText("Leave empty to measure only")

        box.setSpacing(16)
        box.addLayout(self._section(text_label("What to do", "title"), self.action, self.help))
        box.addLayout(self._section(text_label("Where", "title"), self.scope, self.layer, self.part))
        line = QHBoxLayout()
        line.setSpacing(GAP)
        line.addWidget(self.values, 1)
        line.addWidget(self.reset)
        box.addLayout(self._section(self.values_label, line))
        box.addLayout(self._section(self._field("Test prompt (optional)", self.prompt), self.prompt,
                                    text_label("The model answers it at every strength, so you can read how its "
                                               "replies change.", "muted")))
        self.add_start_row()

    @staticmethod
    def _field(text: str, field) -> QLabel:
        label = text_label(text, "title")
        label.setBuddy(field)
        field.setAccessibleName(text)
        return label

    @staticmethod
    def _section(*parts) -> QVBoxLayout:
        lay = QVBoxLayout()
        lay.setSpacing(GAP)
        for part in parts:
            if isinstance(part, QHBoxLayout):
                lay.addLayout(part)
            else:
                lay.addWidget(part)
        return lay

    def _choose_action(self, op: str):
        self.help.setText(next(text for key, _, text in OPS if key == op))
        label = {"noise": "Strengths to try (1 = as big as the numbers themselves)",
                 "scale": "Factors to try (1 = no change)"}.get(op, "Strengths to try, in percent")
        self.values_label.setText(label)
        self.values.setAccessibleName(label)
        self.values.setText(self._typed.get(op, values_text(op, DEFAULT_VALUES[op])))
        self._update()

    def _values_edited(self, text: str):
        self._typed[self.action.value()] = text

    def _reset_values(self):
        self._typed.pop(self.action.value(), None)
        self._choose_action(self.action.value())

    def _show_scope(self, *_):
        scope = self.scope.value()
        self.layer.setVisible(scope == "layer")
        self.part.setVisible(scope == "part")
        self._update()

    def set_tensor(self, name):
        self.tensor = name
        self._update()

    def model_changed(self):
        self.chosen = None
        parts = list(dict.fromkeys(part_of(n) for n in self.store.names()))
        with QSignalBlocker(self.part), QSignalBlocker(self.layer):
            before = self.part.currentText()
            self.part.clear()
            self.part.addItems(parts)
            self.part.setCurrentIndex(max(0, self.part.findText(before)))
            self.layer.setRange(0, max(0, self.store.num_layers() - 1))
        has_layers = self.store.num_layers() > 0
        self.scope.buttons["layer"].setEnabled(has_layers or not self.store.loaded)
        self.scope.buttons["layer"].setToolTip("" if has_layers else "This model has no numbered layers")
        if not has_layers and self.scope.value() == "layer":
            self.scope.choose("all")
        if self.tensor not in self.store.params:
            self.tensor = None

    def targets(self) -> tuple[list[str], str, bool]:
        """(tensor names, where that is in words, whether norms were left out)."""
        scope, names = self.scope.value(), self.store.names()
        if scope == "tensor":
            return ([self.tensor] if self.tensor in self.store.params else [],
                    friendly_name(self.tensor) if self.tensor else "", False)
        if scope == "part":
            part = self.part.currentText()
            return [n for n in names if part_of(n) == part], part, False
        where = "whole model"
        if scope == "layer":
            where = f"layer {self.layer.value()}"
            names = [n for n in names if layer_of(n) == self.layer.value()]
        kept = [n for n in names if not is_norm(n)]
        return kept, where, len(kept) < len(names)

    def why_not(self):
        return cant_score(self.store)

    def prepare(self) -> SweepSettings:
        op = self.action.value()
        names, where, _ = self.targets()
        if not names:
            raise AnalysisError("Open a tensor in the list on the left first, or choose another place."
                                if self.scope.value() == "tensor" else
                                "There is nothing to change here. Choose another place.")
        values = parse_values(op, self.values.text())
        edit = {"op": op, "targets": names, strength_key({"op": op}): values[-1]}
        if op in ("random_zero", "noise"):
            edit["seed"] = 0
        prompt = self.prompt.text().strip()
        return SweepSettings(edit, values, [prompt] if prompt else [], where)

    def describe(self):
        try:
            settings = self.prepare()
        except AnalysisError as ex:
            return ex.user_message
        names, where, left_out = self.targets()
        n, total = sum(self.store.params[x].numel() for x in names), max(1, self.store.total_numbers())
        k, place = len(settings.values), where[:1].lower() + where[1:]
        place = f"the {place}" if place == "whole model" else place
        text = (f"{k} strength{'' if k == 1 else 's'} on {place}: {n:,} numbers, "
                f"{n / total:.1%} of the model.")
        text += " The small norm tables are left alone: they are too sensitive." if left_out else ""
        return text + self.alone()

    # --- result
    def _build_results(self):
        self.finding = text_label("", "title")
        self.chart = LineChart("Confusion at each strength", click_hint="Click for details",
                               empty_text="Measuring the model without this edit first…")
        self.chart.clicked.connect(self._pick)
        self.hint = text_label(CONFUSION, "muted")
        self.details, box = group()
        panel, lay = card()
        row = QHBoxLayout()
        row.setSpacing(12)
        self.point_text = text_label("", "title")
        self.use = button("Use this strength", "primary", "check")
        self.use.clicked.connect(self._use)
        row.addWidget(self.point_text, 1)
        row.addWidget(self.use, 0, Qt.AlignTop)
        lay.addLayout(row)
        self.point_note = text_label("", "muted")
        lay.addWidget(self.point_note)
        self.replies = ReplyPair()
        box.addWidget(panel)
        box.addWidget(self.replies)
        for w in (self.finding, framed(self.chart), self.hint, self.details):
            self.result_box.addWidget(w)

    def estimate(self, job, s: SweepSettings):
        return estimate_seconds(self.store, s.edit, s.values, job.lease, s.prompts, cancel=job.check)

    def run(self, job, s: SweepSettings):
        def tell(item):
            self._live.emit(job, item)

        return sweep(self.store, s.edit, s.values, job.lease, prompts=s.prompts, progress=job.report,
                     cancel=lambda: job.cancelled, on_point=tell, on_baseline=tell)

    def begin(self, s: SweepSettings):
        self.where, self.chosen = s.where, None
        label = next(text for key, text, _ in OPS if key == s.edit["op"])
        self.summary.setText(f"{label} · {s.where[:1].upper() + s.where[1:]}")
        self.finding.hide()
        self.details.hide()
        self.chart.set_data([], [])

    def on_live(self, item):
        if isinstance(item, SweepResult):  # the run's own result, which grows as points are finished
            self.result = item
            set_sweep_axes(self.chart, item, self.settings.values)
            return
        self.chart.add_point(item.value, _y(item))
        scores = [y for y in [self.result.baseline.score.perplexity, *self.chart.ys] if y is not None]
        if max(scores) > WIDE * min(scores) and not self.chart.log:
            set_sweep_axes(self.chart, self.result, self.settings.values)

    def headline(self):
        return finding(self.result) or f"{len(self.result.points)} strengths tested."

    def worth_showing(self, result):
        return bool(result.points)

    def show_result(self):
        result = self.result
        fill_sweep_chart(self.chart, result)
        text = finding(result)
        if result.cancelled:
            text = f"Stopped after {len(result.points)} of {len(self.settings.values)} strengths. {text}".strip()
        self.finding.setText(text)
        self.finding.setVisible(bool(text))
        if self.chosen is None:
            self.chosen = strongest_that_holds(result) or result.points[-1]
        self._show_point()

    def _pick(self, i: int):
        if self.result is not None and i < len(self.result.points):
            self.chosen = self.result.points[i]
            self._show_point()

    def _show_point(self):
        point, result = self.chosen, self.result
        at = value_text(result.edit, point.value)
        self.point_text.setText(f"At {at} the model {confusion_change(point_rise(result, point))}")
        base = score_text(result.baseline.score.perplexity)
        self.point_note.setText(f"Confusion score without this edit: {base}. " + (
            "At this strength the model's numbers run off to infinity." if point.score.broken
            else f"At this strength: {score_text(point.score.perplexity)}."))
        self.replies.setVisible(bool(result.prompts))
        if result.prompts:
            self.replies.first.show_reply(original_title(self.store), result.original_replies[0])
            self.replies.second.show_reply(f"At {at}", point.replies[0] if point.replies else None)
        self.details.show()
        self.update_buttons()

    def update_buttons(self):
        if self.chosen is None or self.result is None:
            return
        nothing = self.chosen.value == NO_CHANGE[self.result.edit["op"]]
        reason = "This strength changes nothing" if nothing else self.locked
        self.use.setEnabled(reason is None and self.job is None)
        self.use.setToolTip(reason or "Add this edit to your edits. You can undo it.")

    def _use(self):
        op, value = self.result.edit["op"], self.chosen.value
        shown = f"{value:g}" if op in ("noise", "scale") else value_text(self.result.edit, value)
        self.edit_requested.emit({**at_strength(self.result.edit, value),
                                  "label": f"{DONE[op].format(shown)} — {self.where}"})
