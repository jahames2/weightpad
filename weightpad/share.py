# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""A picture of an experiment: the same question before and after the edits, with the edits inside the file.

This part asks the two models. share_view.py paints the picture, and picture.py puts the edits into it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from . import system
from .diff import check_cancel
from .influence import _ends, _likelihood
from .picture import MAX_PRESET, TOO_LARGE, hub_name
from .preset_io import make_preset, preset_text
from .prompting import context_limit, encode_messages
from .scoring import AnalysisError, cant_score, using
from .sweep import reply_seconds, write_tokens

MAX_QUESTION = 200  # characters; more would leave no room for the answers
REPLY_TOKENS = 80


@dataclass
class Shared:
    question: str
    model: str                  # its name to show, without any folders
    edits: list[dict]           # those that are switched on
    before: str | None          # None: the model is broken and can't answer
    after: str | None
    preset: str                 # what goes into the picture, and what a preset file would hold

    @property
    def same(self) -> bool:
        return self.before == self.after


def why_not(store) -> str | None:
    """Why there is nothing to show, as a plain sentence, or None."""
    reason = cant_score(store)
    if reason:
        return reason
    if not any(store.is_changed(name) for name in store.edited_names()):
        return ("The picture shows an answer before and after your edits, and right now the model has its original "
                "numbers. Change some first, for example with Bulk tools, then come back.")
    return None


def check_question(text: str) -> str:
    question = " ".join(text.split())
    if not question:
        raise AnalysisError("Type a question for the model first.")
    if len(question) > MAX_QUESTION:
        raise AnalysisError(f"This question is too long for a picture. Keep it under {MAX_QUESTION} characters; it has "
                            f"{len(question):,} now.")
    return question


def preset_for(store, question: str) -> str:
    """The open model's edits as a preset, with chat settings that give the answers in the picture again.

    What the user wrote in the chat's instructions stays out: it had no part in the answers, and it can be private.
    """
    model, note = hub_name(store.model_id), f"Try asking: “{question}”"
    if not model:  # a file or folder on this computer: its place is nobody's business, and useless to others
        note = f"Made with the model “{shown_name(store.model_id)}”. {note}"
    chat = {"max_tokens": REPLY_TOKENS, "temperature": 0.0, "instructions": ""}
    return preset_text(make_preset(model, store.edits, chat, "Shared experiment", note))


def shown_name(model_id: str | None) -> str:
    return hub_name(model_id) or system.last_part(model_id or "") or "Unnamed model"


def ask_both(store, question: str, lease=None, progress=None, cancel=None) -> Shared:
    """Ask the edited model and its own original, even if there is a second model to compare with."""
    question = check_question(question)
    with using(store, lease, "The model is answering for the picture…") as held:
        reason = why_not(store)
        if reason:
            raise AnalysisError(reason)
        preset = preset_for(store, question)
        if len(preset.encode()) > MAX_PRESET:
            raise AnalysisError(TOO_LARGE)  # before anybody has to wait
        edits = [dict(e) for e in store.edits if not e.get("off")]

        def answer(done: int, text: str) -> str | None:
            check_cancel(cancel)
            if progress:
                progress(done, 2, text)
            return _answer(store, question, cancel)

        after = answer(0, "Asking the edited model")
        with store.original_weights(held):
            before = answer(1, "Asking the original")
        if progress:
            progress(2, 2, "")
    return Shared(question, shown_name(store.model_id), edits, before, after, preset)


def _answer(store, question: str, cancel) -> str | None:
    messages = [{"role": "user", "content": question}]
    limit = context_limit(store.model)
    if limit and encode_messages(store.tokenizer, messages)[0]["input_ids"].shape[1] + REPLY_TOKENS > limit:
        raise AnalysisError("This question is too long for this model. Make it shorter.")
    prompt, reply, text = write_tokens(store, messages, REPLY_TOKENS, cancel=cancel)
    if not math.isfinite(_likelihood(store.model, prompt, reply)):
        return None
    cut = reply.shape[1] >= REPLY_TOKENS and int(reply[0, -1]) not in _ends(store)
    return f"{text}…" if cut else text


def estimate_seconds(store, question: str, lease=None, cancel=None) -> float:
    check_question(question)
    with using(store, lease, "Checking how long this will take…"):
        return 2 * reply_seconds(store, REPLY_TOKENS, cancel)


def finding(shared: Shared) -> str:
    if shared.same:
        return "Both answers are the same, so the picture shows no difference. Try another question."
    if shared.after is None:
        return "The edited model can't answer any more."
    return "The edited model gives another answer."
