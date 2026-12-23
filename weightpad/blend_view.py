# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "Blend two models": a slider from the open model to the second one, and what each stop wins and loses."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QHBoxLayout, QSlider

from . import blend, checks
from .blend import HINT, STEPS, BlendResult, Stop, share_text
from .charts import LineChart
from .checks import CheckList, ChecksResult, Outcome
from .checks_view import OutcomeView
from .experiment_page import (CONFUSION, GAP, ButtonGrid, ChipRow, ExperimentPage, breakable, button, card, framed,
                              group, score_text, text_label)
from .reference import names_of
from .scoring import AnalysisError


@dataclass
class BlendSettings:
    wanted: CheckList
    steps: int


def fill_blend_chart(chart: LineChart, result: BlendResult):
    """Used by the page and by the report."""
    scores = [s.score.perplexity for s in result.stops]
    good = [y for y in scores if y is not None]
    chart.set_axes(f"Share of {result.names.said('original')}", "Confusion", lambda x: f"{x:g}%", score_text,
                   log=bool(good) and max(good) > 20 * min(good), x_range=(0, 100))
    chart.set_data([100 * s.share for s in result.stops], scores)


class BlendPage(ExperimentPage):
    TITLE = "Blend two models"
    LEAD = ("Training often makes a model better at one thing and worse at another. A blend lies between two versions "
            "of a model, and sometimes it keeps the best of both. Your own questions are asked at every stop on the "
            "way from the open model to the second one, and you see what each stop wins and loses.")
    START = "Try the blends"
    REASON = "Two models are being blended…"
    COMPARES = True

    second_wanted = Signal()     # the user wants to choose a second model
    questions_wanted = Signal()  # or to change the questions

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self.questions = checks.examples  # the window puts the list of the page "Your own checks" here
        self.setup_box.addWidget(text_label("Stops on the way", "title"))
        self.steps = ChipRow([(str(n), f"Every {100 // n}%") for n in STEPS], "Stops on the way")
        self.steps.chosen.connect(self._update)
        self.setup_box.addWidget(self.steps)
        self.second_button = button("Choose a second model…", None, "compare")
        self.second_button.clicked.connect(self.second_wanted)
        self.questions_button = button("Change the questions", None, "checks")
        self.questions_button.clicked.connect(self.questions_wanted)
        self.setup_box.addWidget(ButtonGrid([self.second_button, self.questions_button], (2, 1)))
        self.add_start_row()
        self._build_results()
        self.finish_setup()

    def _build_results(self):
        self.finding = text_label("", "title")
        self.panel, lay = card()
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setPageStep(1)
        self.slider.setAccessibleName("Blend")
        self.slider.valueChanged.connect(self._show_stop)
        self.first, self.last = text_label("", "muted"), text_label("", "muted")
        self.last.setAlignment(Qt.AlignRight)
        ends = QHBoxLayout()
        ends.setSpacing(GAP)
        ends.addWidget(self.first, 1)
        ends.addWidget(self.last, 1)
        self.stop_title, self.stop_text = text_label("", "title"), text_label()
        for w in (self.slider, ends, self.stop_title, self.stop_text):
            lay.addLayout(w) if w is ends else lay.addWidget(w)
        self.chart = LineChart("Confusion of each blend", click_hint="Click to go to this blend")
        self.chart.clicked.connect(self.slider.setValue)
        self.confusion = text_label(CONFUSION, "muted")
        self.outcomes, self.outcomes_box = group()
        self.outcomes_box.setSpacing(12)
        self.hint = text_label(HINT, "muted")
        self._parts = (self.finding, self.panel, self.outcomes, framed(self.chart), self.confusion, self.hint)
        for w in self._parts:
            self.result_box.addWidget(w)

    # --- settings and run
    def showEvent(self, event):
        super().showEvent(event)
        self._update()  # the questions may be other ones by now

    def why_not(self):
        return blend.why_not(self.store)

    def update_buttons(self):
        self.second_button.setEnabled(self.store.loaded and not self.locked)
        self.second_button.setToolTip(self.locked or ("" if self.store.loaded else "Open a model first"))

    def prepare(self) -> BlendSettings:
        return BlendSettings(checks.ready(self.questions()), int(self.steps.value()))

    def describe(self):
        try:
            settings = self.prepare()
        except AnalysisError as ex:
            return f"{ex.user_message} The questions come from the page “Your own checks”."
        n, names = len(settings.wanted.checks), names_of(self.store)
        return (f"{n} question{'' if n == 1 else 's'} from “Your own checks” at {settings.steps + 1} stops, from "
                f"{names.said('edited')} to {names.said('original')}. Nothing is changed. {names.note}").rstrip()

    def estimate(self, job, s: BlendSettings):
        return blend.estimate_seconds(self.store, s.wanted, s.steps, job.lease, job.check)

    def run(self, job, s: BlendSettings):
        return blend.run_blend(self.store, s.wanted, s.steps, job.lease, job.report, lambda: job.cancelled)

    def begin(self, s: BlendSettings):
        n = len(s.wanted.checks)
        self.summary.setText(f"{n} question{'' if n == 1 else 's'} at {s.steps + 1} stops")
        for w in self._parts:
            w.hide()

    def worth_showing(self, result):
        return bool(result.stops)

    def headline(self):
        return blend.finding(self.result)

    # --- result
    def show_result(self):
        result = self.result
        self.finding.setText(self.headline())
        self.first.setText(breakable(result.names.title("edited")))
        self.last.setText(breakable(result.names.title("original")))
        fill_blend_chart(self.chart, result)
        top = blend.best(result)
        with QSignalBlocker(self.slider):
            self.slider.setRange(0, len(result.stops) - 1)
            self.slider.setValue(next((i for i, s in enumerate(result.stops) if s is top), 0))
        self._show_stop()
        for w in self._parts:
            w.show()

    def shown(self) -> Stop:
        return self.result.stops[self.slider.value()]

    def _show_stop(self, *_):
        if self.result is None:
            return
        result, stop = self.result, self.shown()
        title = share_text(stop.share, result.names)
        self.slider.setToolTip(title)
        self.stop_title.setText(title)
        self.stop_text.setText(f"Passes {stop.passed} of {len(result.checks)}. " + (
            "Its numbers run off to infinity, so it is broken." if stop.score.broken
            else f"Confusion score: {score_text(stop.score.perplexity)}."))
        while self.outcomes_box.count():
            w = self.outcomes_box.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        for title, found in blend.groups(result, stop):
            if found:
                self.outcomes_box.addWidget(text_label(f"{title} ({len(found)})", "heading"))
            for i in found:
                outcome = Outcome(result.checks[i], stop.answers[i])
                self.outcomes_box.addWidget(OutcomeView(outcome, ChecksResult([outcome], 1, names=result.names)))

    def _on_theme(self, name):
        super()._on_theme(name)
        for view in self.outcomes.findChildren(OutcomeView):
            view.restyle()
