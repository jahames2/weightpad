# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Mixing the open model with the second one: what every blend between the two wins and loses.

A blend takes each number part of the way from the open model, with its edits, to the second model. It is only there
while it is being tested (ModelStore.second_weights). It never becomes an edit, a preset or a saved model: a blend could
bring back a model without its safety training, so saving one has to come together with a check for that.
"""
from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field

from .checks import Answer, Check, CheckList, _answer, _check_room, ready
from .diff import Cancelled, check_cancel
from .reference import Names, names_of
from .scoring import (AnalysisError, Score, _mean_loss, cant_score, encode_passages, passage_seconds, score_texts,
                      text_hash, using)
from .sweep import reply_seconds

STEPS = (4, 10)  # how many steps there can be between the two models
NO_SECOND = "A blend needs a second model. Choose one that your model was trained from, or that was trained from it."
HINT = ("These blends were only tried out: your model is unchanged. WeightPad can't save a blend yet, because mixing "
        "can weaken what a model learned about safety, and there is no check for that so far.")


@dataclass
class Stop:
    """One place on the slider. share: how much of it is the second model, from 0 to 1."""
    share: float
    score: Score
    answers: list[Answer]  # one per question

    @property
    def passed(self) -> int:
        return sum(a.passed for a in self.answers)


@dataclass
class BlendResult:
    checks: list[Check]
    asked: int                                       # how many stops there were to be
    stops: list[Stop] = field(default_factory=list)  # by share; both models by themselves are always the ends
    cancelled: bool = False
    names: Names = Names()

    def to_dict(self) -> dict:
        return asdict(self)


def why_not(store) -> str | None:
    return cant_score(store) or (None if store.second else NO_SECOND)


def _blended(store, share: float, held, progress=None, cancel=None):
    return store.second_weights(held, progress, cancel, share) if share else nullcontext()


def run_blend(store, wanted: CheckList, steps: int = STEPS[0], lease=None, progress=None, cancel=None,
              texts: list[str] | None = None) -> BlendResult:
    """Ask every blend the questions and score it. Both models by themselves come first, so that a run that is
    stopped early can still say what the finished blends win and lose. Without both of them, there are no stops."""
    problem = why_not(store)
    if problem:
        raise AnalysisError(problem)
    wanted, texts = ready(wanted), score_texts() if texts is None else list(texts)
    shares = [0.0, 1.0, *(i / steps for i in range(1, steps))]
    with using(store, lease, "Two models are being blended…") as held:
        _check_room(store, wanted, True)
        passages, names = encode_passages(store, texts), names_of(store)
        result = BlendResult(wanted.checks, len(shares), names=names)
        each = len(passages) + len(wanted.checks)
        total, found = each * len(shares), []

        def tell(done: int, text: str):
            if progress:
                progress(done, total, text)

        try:
            for i, share in enumerate(shares):
                start, what = i * each, share_text(share, names)
                check_cancel(cancel)
                tell(start, what)
                with _blended(store, share, held, cancel=cancel):
                    score = _score(store, passages, texts, cancel, lambda n, _of, _text: tell(start + n, what))
                    answers = []
                    for check in wanted.checks:
                        check_cancel(cancel)
                        answers.append(_answer(store, wanted, check, cancel))
                        tell(start + len(passages) + len(answers), what)
                found.append(Stop(share, score, answers))
        except Cancelled:
            result.cancelled = True
        if len(found) > 1:
            result.stops = sorted(found, key=lambda s: s.share)
    return result


def _score(store, passages, texts, cancel, progress) -> Score:
    loss, tokens = _mean_loss(store.model, passages, cancel, progress)
    power = math.exp(loss) if loss < 700 else math.inf  # False for NaN too
    broken = not math.isfinite(power)
    return Score(None if broken else power, loss if math.isfinite(loss) else None, tokens, text_hash(texts), False,
                 broken)


def estimate_seconds(store, wanted: CheckList, steps: int = STEPS[0], lease=None, cancel=None) -> float:
    """About how long run_blend() will take at most, from mixing once and timing the first words of one reply."""
    problem = why_not(store)
    if problem:
        raise AnalysisError(problem)
    wanted = ready(wanted)
    with using(store, lease, "Checking how long the test will take…") as held:
        _check_room(store, wanted, True)
        start = time.perf_counter()
        with _blended(store, 0.5, held, cancel=cancel):
            mixing = time.perf_counter() - start
        each = (len(encode_passages(store, score_texts())) * passage_seconds(store, held, cancel)
                + len(wanted.checks) * reply_seconds(store, wanted.reply_tokens, cancel))
    return steps * mixing + (steps + 1) * each


# --------------------------------------------------------------------------------- words
def share_text(share: float, names: Names) -> str:
    """What is in a blend: 75% A, 25% B."""
    if share in (0, 1):
        return f"Only {names.said('original' if share else 'edited')}"
    return f"{100 * (1 - share):.0f}% {names.said('edited')}, {100 * share:.0f}% {names.said('original')}"


def best(result: BlendResult) -> Stop | None:
    """The stop that passes the most questions, and of those the least confused one. None if all of them are broken."""
    good = [s for s in result.stops if not s.score.broken]
    return max(good, key=lambda s: (s.passed, -s.score.perplexity), default=None)


def finding(result: BlendResult) -> str:
    """What the run showed, in plain words."""
    if not result.stops:
        return ""
    names, n = result.names, len(result.checks)
    first, last, top = result.stops[0], result.stops[-1], best(result)
    alone = (f"By itself, {names.said('edited')} passes {first.passed} of {n} and {names.said('original')} "
             f"{last.passed}.")
    if top is None:
        text = "All of them are broken, so there is nothing to choose from. Tools → Model health check says more."
    elif 0 < top.share < 1 and top.passed > max(first.passed, last.passed):
        text = (f"The best blend is {share_text(top.share, names)}: it passes {top.passed} of {n} "
                f"question{'' if n == 1 else 's'}. {alone}")
    else:
        text = f"No blend passes more questions than the better of the two models. {alone}"
    return f"{text} The test was stopped after {len(result.stops)} of {result.asked} stops." if result.cancelled \
        else text


def groups(result: BlendResult, stop: Stop) -> list[tuple[str, list[int]]]:
    """The numbers of the questions under a heading each: what this blend wins and loses against both models."""
    first, last = result.stops[0], result.stops[-1]
    if stop is first or stop is last:
        titles = {"Failed": lambda a, b, s: not s, "Passed": lambda a, b, s: s}
    else:
        a, b = result.names.said("edited"), result.names.said("original")
        titles = {"Won: only this blend passes": lambda a, b, s: s and not a and not b,
                  "Lost: both models pass, but not this blend": lambda a, b, s: a and b and not s,
                  f"Lost from {a}": lambda a, b, s: a and not b and not s,
                  f"Lost from {b}": lambda a, b, s: b and not a and not s,
                  f"Kept from {a}": lambda a, b, s: a and not b and s,
                  f"Kept from {b}": lambda a, b, s: b and not a and s,
                  "All fail": lambda a, b, s: not (a or b or s),
                  "All pass": lambda a, b, s: a and b and s}
    passed = [tuple(s.answers[i].passed for s in (first, last, stop)) for i in range(len(result.checks))]
    return [(title, [i for i, p in enumerate(passed) if test(*p)]) for title, test in titles.items()]
