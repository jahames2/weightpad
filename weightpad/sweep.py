# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""How much of one edit a model can take: apply it at several strengths and score each one.

The user's own edits, numbers, undo and redo are the same afterwards, bit for bit (ModelStore.trial).
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass, field

import torch

from . import models as _models
from .diff import Cancelled, check_cancel
from .edits import CELL_MODES, WHOLE_OPS, check_edit, clamp_ranges
from .model_store import SPARE_MEMORY
from .prompting import encode_messages, model_sampling
from .scoring import (MEND, AnalysisError, Score, confusion_change, encode_passages, passage_seconds, perplexity, rise,
                      score_texts, text_hash, using)

DEFAULT_VALUES = {
    "prune": [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    "random_zero": [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5],
    "noise": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0],
    "scale": [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0],
}
NO_CHANGE = {"prune": 0.0, "random_zero": 0.0, "noise": 0.0, "scale": 1.0}  # strengths that do nothing
HOLDS = 1.25       # up to this many times as confused, a model still counts as holding up


@dataclass
class SweepPoint:
    value: float | None
    score: Score
    replies: list[str] = field(default_factory=list)  # one per prompt; empty when the score is broken

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SweepResult:
    edit: dict                     # the edit that was tested; its own strength plays no role
    base: str                      # "current": on top of the user's edits; "original": on the untouched model
    prompts: list[str]
    text_hash: str
    baseline: SweepPoint | None = None  # without the edit; `value` is the strength that does nothing, or None
    points: list[SweepPoint] = field(default_factory=list)  # in the order of the values asked for
    cancelled: bool = False        # stopped early: the points are those finished by then
    original_replies: list[str] = field(default_factory=list)  # what the untouched model says to each prompt

    def to_dict(self) -> dict:
        return asdict(self)


def _kind(edit: dict) -> str:
    return edit["mode"] if edit["op"] == "cells" else edit["op"]


def strength_key(edit: dict) -> str | None:
    """Which entry of an edit says how strong it is, or None if it has no strength."""
    return CELL_MODES[edit["mode"]] if edit["op"] == "cells" else WHOLE_OPS[edit["op"]]


def default_values(edit: dict) -> list[float] | None:
    """Strengths worth trying, or None if the user has to choose (nobody can guess what to fill in)."""
    values = DEFAULT_VALUES.get(_kind(edit))
    return list(values) if values else None


def value_text(edit: dict, value: float) -> str:
    """A strength in words: 20%, × 1.5 or 0.3."""
    key = strength_key(edit)
    if key == "fraction":
        return f"{value * 100:g}%"
    return f"× {value:g}" if _kind(edit) == "scale" else f"{value:g}"


def at_strength(edit: dict, value: float) -> dict:
    """The same edit with another strength, switched on. A label would describe the old strength, so it goes."""
    e = {k: copy.deepcopy(v) for k, v in edit.items() if k not in ("off", "label")}
    e[strength_key(edit)] = value
    return e


def sweep(store, edit: dict, values: list[float] | None = None, lease=None, texts: list[str] | None = None,
          base: str = "current", prompts: list[str] = (), reply_tokens: int = 40, seed: int = 0,
          progress=None, cancel=None, on_point=None, on_baseline=None) -> SweepResult:
    """Score `edit` at every strength in `values`.

    With `prompts` the model also writes a short reply to each, always picking its favourite next word.
    `on_baseline(result)` is called on this thread once the score without the edit is known, and
    `on_point(point)` for every finished point, which is in that same result by then. When cancel() returns True, the
    result holds the points finished so far; any exception is passed on once the user's edits are back.
    """
    if base not in ("current", "original"):
        raise ValueError("base must be “current” or “original”")
    texts, prompts = score_texts() if texts is None else list(texts), list(prompts)
    with using(store, lease, "An edit is being tested at different strengths…") as held:
        tries = _check(store, edit, values)
        _check_memory(store, tries[0][1])
        mine = store.edits if base == "current" else []
        result = SweepResult(copy.deepcopy(edit), base, prompts, text_hash(texts))
        steps_each = len(encode_passages(store, texts)) + len(prompts)
        # the original model has to be asked separately only if the user has changed it
        originals = prompts if any(not e.get("off") for e in mine) else []
        total, done = steps_each * (len(tries) + 1) + len(originals), 0

        def measure(value: float | None, name: str) -> SweepPoint:
            def report(i, _n, _text):
                if progress:
                    progress(done + i, total, name)

            score = perplexity(store, texts, lease=held, cancel=cancel, progress=report)
            replies = []
            for prompt in prompts if not score.broken else ():
                check_cancel(cancel)
                replies.append(write_reply(store, prompt, reply_tokens, seed, cancel))
                report(steps_each - len(prompts) + len(replies), 0, "")
            return SweepPoint(value, score, replies)

        neutral = NO_CHANGE.get(_kind(edit))
        try:
            with store.trial(held) as use:
                if originals:
                    use([])
                    for prompt in originals:
                        check_cancel(cancel)
                        if progress:
                            progress(done, total, "The original model's reply")
                        result.original_replies.append(write_reply(store, prompt, reply_tokens, seed, cancel))
                        done += 1
                use(mine)
                result.baseline = measure(neutral, "Without this edit")
                if result.baseline.score.broken:
                    raise AnalysisError("The model's numbers are already broken (NaN or infinity), so there is nothing "
                                        f"to compare with. {MEND}")
                if not originals:
                    result.original_replies = list(result.baseline.replies)
                done += steps_each
                if on_baseline:
                    on_baseline(result)
                for value, e in tries:
                    check_cancel(cancel)
                    if value == neutral:
                        point = SweepPoint(value, result.baseline.score, list(result.baseline.replies))
                    else:
                        use([*mine, e])
                        point = measure(value, f"Strength {value_text(edit, value)}")
                    done += steps_each
                    result.points.append(point)
                    if on_point:
                        on_point(point)
        except Cancelled:
            result.cancelled = True
        if progress and not result.cancelled:
            progress(total, total, "")
        return result


def estimate_seconds(store, edit: dict, values: list[float] | None = None, lease=None, prompts: list[str] = (),
                     reply_tokens: int = 40, cancel=None) -> float:
    """About how long sweep() will take, from timing one small step of it. Leaves no trace either."""
    with using(store, lease, "Checking how long the test will take…") as held:
        tries = _check(store, edit, values)
        _check_memory(store, tries[0][1])
        neutral = NO_CHANGE.get(_kind(edit))
        slow = [e for value, e in tries if value != neutral]
        if not slow:  # only the strength that does nothing: it is scored once, as the baseline
            slow = [tries[0][1]]
        with store.trial(held) as use:
            check_cancel(cancel)
            start = time.perf_counter()
            use([*store.edits, slow[0]])
            change = time.perf_counter() - start
            each = len(encode_passages(store, score_texts())) * passage_seconds(store, held, cancel)
            if prompts:
                each += len(prompts) * reply_seconds(store, reply_tokens, cancel)
        return len(slow) * change + (len(slow) + 1) * each


def reply_seconds(store, reply_tokens: int, cancel=None) -> float:
    """About how long a reply of this length takes."""
    few = min(4, reply_tokens)
    write_reply(store, "Hello", 1, cancel=cancel)  # the first time is slower than all later ones
    start = time.perf_counter()
    write_reply(store, "Hello", few, cancel=cancel)
    return (time.perf_counter() - start) * reply_tokens / few


def point_rise(result: SweepResult, point: SweepPoint) -> float | None:
    """How much more confused than without the edit; None if the model broke."""
    return rise(point.score, result.baseline.score)


def strongest_that_holds(result: SweepResult) -> SweepPoint | None:
    """The point furthest from "no change" that the model still takes well, with nothing worse on the way there."""
    reached = [good[-1] for good, _bad in _sides(result) if good]
    neutral = NO_CHANGE.get(_kind(result.edit))
    return max(reached, key=lambda p: abs(p.value - neutral), default=None)


def _sides(result: SweepResult) -> list[tuple[list[SweepPoint], SweepPoint | None]]:
    """For strengths above and below the one that does nothing: the points that hold, then the first that doesn't."""
    neutral = NO_CHANGE.get(_kind(result.edit))
    if neutral is None or result.baseline is None:
        return [([], None), ([], None)]
    points = sorted(result.points, key=lambda p: p.value)
    out = []
    for side in ([p for p in points if p.value > neutral], [p for p in reversed(points) if p.value < neutral]):
        good, bad = [], None
        for point in side:
            change = point_rise(result, point)
            if change is None or change > math.log(HOLDS):
                bad = point
                break
            good.append(point)
        out.append((good, bad))
    return out


def finding(result: SweepResult) -> str:
    """What the run showed, in plain words; empty if there is nothing to say yet."""
    def at(point):
        return value_text(result.edit, point.value)

    sentences = []
    for good, bad in _sides(result):
        change = confusion_change(point_rise(result, bad)) if bad else ""
        if good and bad:
            sentences.append(f"The model holds up well to {at(good[-1])}. At {at(bad)} it {change}.")
        elif bad:
            sentences.append(f"Already at {at(bad)}, the first step, the model {change}.")
        elif good:
            sentences.append(f"The model holds up well all the way to {at(good[-1])}, the last strength tested.")
    return " ".join(sentences)


def _check(store, edit: dict, values: list[float] | None) -> list[tuple[float, dict]]:
    """The edit at each strength, or an error that says what to do."""
    check_edit(edit)
    if strength_key(edit) is None:
        raise AnalysisError("Restoring numbers has no strength, so there is nothing to test step by step. "
                            "Choose another action.")
    if values is None:
        values = default_values(edit)
    if not values:
        raise AnalysisError("Enter the values to test, for example 0, 0.5 and 1.")
    tries = [(v, at_strength(edit, v)) for v in values]
    for _value, e in tries:
        check_edit(e)
    if edit["op"] == "cells":
        name = edit["tensor"]
        hits = name in store.params and clamp_ranges(edit["ranges"], tuple(store.as_2d(name).shape))
    else:
        hits = any(name in store.params for name in edit["targets"])
    if not hits:
        raise AnalysisError("This edit doesn't touch anything in the open model, so there is nothing to test. "
                            "Choose at least one of this model's tensors.")
    return tries


def _check_memory(store, edit: dict) -> None:
    memory = _models.meminfo()
    if memory is None:
        return
    # putting the user's edits back needs working space of its own
    need = max(store.estimate_edit_bytes(e) for e in [edit, *store.edits]) + SPARE_MEMORY
    if memory[1] < need:
        raise AnalysisError(f"This test needs about {need / 1e9:.1f} GB of free memory, but only "
                            f"{memory[1] / 1e9:.1f} GB is free. Close other programs or choose fewer tensors, "
                            "then try again.")


def write_reply(store, prompt: str, reply_tokens: int, seed: int = 0, cancel=None) -> str:
    """What the model answers when it always picks its favourite next word, so luck plays no part."""
    return write_tokens(store, [{"role": "user", "content": prompt}], reply_tokens, seed, cancel)[2]


def write_tokens(store, messages: list[dict], reply_tokens: int, seed: int = 0, cancel=None):
    """The same for a conversation: (the tokens it read, the tokens it wrote, the reply as text)."""
    return go_on(store, *encode_messages(store.tokenizer, messages), reply_tokens, seed, cancel)


def go_on(store, inputs: dict, stops: list[str], reply_tokens: int, seed: int = 0, cancel=None):
    """The same for model inputs, whatever they say."""
    from transformers import StoppingCriteria, StoppingCriteriaList

    tok, model = store.tokenizer, store.model

    class Stopper(StoppingCriteria):
        def __call__(self, input_ids, scores, **_kw):
            check_cancel(cancel)
            return torch.zeros(input_ids.shape[0], dtype=torch.bool)

    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    kw = dict(inputs, max_new_tokens=reply_tokens, do_sample=False, temperature=None, top_p=None, top_k=None,
              pad_token_id=0 if pad is None else pad, stopping_criteria=StoppingCriteriaList([Stopper()]),
              repetition_penalty=model_sampling(model)["repetition_penalty"])
    if stops:
        kw.update(stop_strings=stops, tokenizer=tok)
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(seed)
        out = model.generate(**kw)
    prompt, reply = out.split([inputs["input_ids"].shape[1], out.shape[1] - inputs["input_ids"].shape[1]], dim=1)
    text = tok.decode(reply[0], skip_special_tokens=True)
    for stop in stops:
        text = text.split(stop)[0]
    text = text.strip()
    while stops and reply.shape[1] > 1 and len(tok.decode(reply[0], skip_special_tokens=True).strip()) > len(text):
        reply = reply[:, :-1]  # the text that ended the reply isn't part of it
    return prompt, reply, text
