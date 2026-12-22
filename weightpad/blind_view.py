# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "Blind taste test": two replies without names, and one of them is from the edited model."""
from __future__ import annotations

import random

from PySide6.QtWidgets import QPlainTextEdit

from .blind_test import (FEWEST, FIRST, MOST, PROMPTS, SECOND, UNSURE, Round, check_prompts, estimate_seconds,
                         run_blind_test, verdict, why_not)
from .experiment_page import ButtonGrid, ExperimentPage, ReplyPair, button, group, text_label
from .scoring import AnalysisError


def pick_text(r: Round) -> str:
    """How a round went, in words."""
    if r.same:
        return "Both models wrote exactly the same, so this round doesn't count."
    if r.guess == UNSURE:
        return "You couldn't tell."
    if r.guess is None:
        return "You didn't play this round."
    return "You were right." if r.right else "You picked the other one."


class BlindPage(ExperimentPage):
    TITLE = "Blind taste test"
    LEAD = ("Your edited model and the original answer the same prompts. You see both replies without names and pick "
            "the one you think is from the edited model. Can you really tell?")
    START = "Write the replies"
    REASON = "Two models are answering for the blind taste test…"

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self.current: Round | None = None
        label = text_label(f"Prompts, one per line ({FEWEST} to {MOST})", "title")
        self.prompts = QPlainTextEdit("\n".join(PROMPTS))
        self.prompts.setAccessibleName("Prompts, one per line")
        self.prompts.setTabChangesFocus(True)
        self.prompts.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.prompts.textChanged.connect(self._update)
        label.setBuddy(self.prompts)
        self.setup_box.addWidget(label)
        self.setup_box.addWidget(self.prompts)
        self.add_start_row()
        self._size_prompts()

        self.play, play = group()
        play.setSpacing(12)
        self.prompt_text = text_label()
        self.pair = ReplyPair()
        play.addWidget(text_label("Which reply is from your edited model?", "title"))
        play.addWidget(self.prompt_text)
        play.addWidget(self.pair)
        self.guesses = {FIRST: button("Reply A is edited"), SECOND: button("Reply B is edited"),
                        UNSURE: button("Can't tell")}
        self.guesses[FIRST].clicked.connect(self._guess_first)
        self.guesses[SECOND].clicked.connect(self._guess_second)
        self.guesses[UNSURE].clicked.connect(self._guess_unsure)
        play.addWidget(ButtonGrid(list(self.guesses.values()), (3, 1)))

        self.outcome, out = group()
        out.setSpacing(12)
        self.verdict_title, self.verdict_text = text_label("", "heading"), text_label()
        out.addWidget(self.verdict_title)
        out.addWidget(self.verdict_text)
        self.rounds = []  # (group, prompt, note, pair) for each round
        for _ in range(MOST):
            box, lay = group()
            prompt, note, pair = text_label("", "title"), text_label("", "muted"), ReplyPair()
            for w in (prompt, note, pair):
                lay.addWidget(w)
            self.rounds.append((box, prompt, note, pair))
            out.addWidget(box)
        self.result_box.addWidget(self.play)
        self.result_box.addWidget(self.outcome)
        self.finish_setup()

    def _size_prompts(self):
        margins = 2 * (self.prompts.frameWidth() + round(self.prompts.document().documentMargin())) + 12
        self.prompts.setFixedHeight((MOST + 1) * self.prompts.fontMetrics().lineSpacing() + margins)

    def changeEvent(self, event):
        super().changeEvent(event)
        if self._ready and event.type() in (event.Type.FontChange, event.Type.StyleChange):
            self._size_prompts()

    # --- settings and run
    def why_not(self):
        return why_not(self.store)

    def describe(self):
        try:
            n = len(self.prepare())
        except AnalysisError as ex:
            return ex.user_message
        return f"{n} rounds. Neither model is given an advantage: both always pick their favourite next word."

    def prepare(self) -> list[str]:
        return check_prompts(self.prompts.toPlainText().splitlines())

    def estimate(self, job, prompts):
        return estimate_seconds(self.store, prompts, job.lease, cancel=job.check)

    def run(self, job, prompts):
        return run_blind_test(self.store, prompts, random.SystemRandom().getrandbits(32), job.lease,
                              progress=job.report, cancel=lambda: job.cancelled)

    def begin(self, _prompts):
        self.current = None
        self.summary.setText("Both models are answering")
        self.play.hide()
        self.outcome.hide()

    def worth_showing(self, result):
        return bool(result.rounds)

    def model_changed(self):
        self.current = None

    # --- playing
    @property
    def finished(self) -> bool:
        return self.result is not None and self.job is None and self.result.next_round() is None

    def status(self):
        if self.result is not None and self.job is None and not self.finished:
            return "The replies are ready. Your turn!"
        return super().status()

    def headline(self):
        return verdict(self.result).title + "."

    def show_result(self):
        self.current = self.result.next_round()
        self.play.setVisible(self.current is not None)
        self.outcome.setVisible(self.current is None)
        if self.current is None:
            self._show_outcome()
            return
        rounds = self.result.to_play()
        early = " Stopped early, so there are fewer rounds." if self.result.cancelled else ""
        self.summary.setText(f"Round {rounds.index(self.current) + 1} of {len(rounds)}.{early}")
        self.prompt_text.setText(f"Prompt: {self.current.prompt}")
        for side, name, text in zip((self.pair.first, self.pair.second), "AB", self.current.replies):
            side.show_reply(f"Reply {name}", text)

    def _guess_first(self):
        self._guess(FIRST)

    def _guess_second(self):
        self._guess(SECOND)

    def _guess_unsure(self):
        self._guess(UNSURE)

    def _guess(self, answer: str):
        self.current.guess = answer
        self.show_result()
        self.scroll.verticalScrollBar().setValue(0)
        if self.finished:
            self.status_changed.emit()

    def _show_outcome(self):
        v = verdict(self.result)
        self.summary.setText("Your result")
        self.verdict_title.setText(v.title)
        self.verdict_text.setText(v.text)
        for i, (box, prompt, note, pair) in enumerate(self.rounds):
            box.setVisible(i < len(self.result.rounds))
            if i < len(self.result.rounds):
                r = self.result.rounds[i]
                prompt.setText(f"{i + 1}. {r.prompt}")
                note.setText(pick_text(r))
                names = ("Edited model", "Original model") if r.edited_first else ("Original model", "Edited model")
                for side, letter, name, text in zip((pair.first, pair.second), "AB", names, r.replies):
                    side.show_reply(f"Reply {letter} · {name}", text)
