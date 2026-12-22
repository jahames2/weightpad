# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""How well the model still predicts ordinary text, as one number.

The model reads a few short passages and has to guess every next word piece. Perplexity says how many
pieces it was torn between, on average: 1 would be always certain and right, and higher is more confused.
Scores can only be compared with each other when they used the same texts (the same `text_hash`).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import torch

from .diff import check_cancel

# Models whose guesses are exactly lm_head(decoder(text)), and whose layers add their results to
# what came in (importance.py relies on that). Others may rescale somewhere, for example Gemma and Granite.
PLAIN_MODELS = ("llama", "mistral", "phi3", "qwen2", "qwen3", "smollm3")
MAX_PIECES = 1024  # longer texts are read in parts, to keep memory low
HEAD_SLICE = 16    # word pieces whose guesses are worked out together: each takes one number per known word piece


MEND = ("If one of your edits broke it, undo that edit and try again. If not, the model came like this: get a fresh "
        "copy, or choose another model.")


class AnalysisError(ValueError):
    """This can't be measured. `user_message` is a plain sentence that can be shown as it is."""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


@dataclass
class Score:
    perplexity: float | None  # None when broken
    loss: float | None        # average surprise per word piece; perplexity is e to this power. None if NaN or infinite
    tokens: int               # word pieces guessed
    text_hash: str            # the same for the same texts
    original: bool            # measured on the original numbers
    broken: bool              # the model's numbers ran off to NaN or infinity

    def to_dict(self) -> dict:
        return asdict(self)


@lru_cache(maxsize=1)
def _score_set() -> dict:
    return json.loads((Path(__file__).resolve().parent / "score_set.json").read_text(encoding="utf-8"))


def score_texts() -> list[str]:
    """The passages that come with WeightPad."""
    return list(_score_set()["texts"])


def score_prompts() -> list[str]:
    """Short questions that show quickly whether a model still makes sense."""
    return list(_score_set()["prompts"])


def text_hash(texts: list[str]) -> str:
    return hashlib.blake2b(json.dumps(texts).encode(), digest_size=8).hexdigest()


def is_plain(model) -> bool:
    return (getattr(getattr(model, "config", None), "model_type", None) in PLAIN_MODELS
            and hasattr(model, "lm_head") and hasattr(getattr(model, "model", None), "layers"))


def cant_score(store) -> str | None:
    """Why this model can't be scored, as a plain sentence, or None if it can."""
    if not store.loaded:
        return "Open a model first."
    if store.tokenizer is None:
        return ("This model came without a tokenizer, the part that turns text into numbers, "
                "so it can't read the test texts. Open a complete chat model instead.")
    return None


def rise(score: Score, baseline: Score) -> float | None:
    """How much the loss went up compared with `baseline`; None if the model is broken now."""
    return None if score.broken else score.loss - baseline.loss


def confusion_change(rise: float | None) -> str:
    """A rise of the loss in words that follow "the model": "is 53% more confused"."""
    if rise is None:
        return "breaks down completely"
    times = math.exp(min(rise, 700.0))
    if times >= 1000:
        return "is more than 1,000 times as confused"
    if times >= 2:
        return f"is {times:.{0 if times >= 9.95 else 1}f} times as confused"
    percent = round(abs(times - 1) * 100)
    if not percent:
        return "is just as sure as before"
    return f"is {percent}% {'more' if times > 1 else 'less'} confused"


@contextmanager
def using(store, lease, reason: str):
    """Hold the model for the length of a measurement: with the caller's lease, or else with a new one.

    Taking a new one tells the listeners on this thread, so background jobs must pass theirs.
    """
    store.check_lease(lease)
    problem = cant_score(store) or store.damage_text()
    if problem:
        raise AnalysisError(problem)
    store.check_not_swapped()
    with nullcontext(lease) if lease is not None else store.acquire("analysis", reason) as held:
        yield held


def perplexity(store, texts: list[str] | None = None, original: bool = False, lease=None, cancel=None,
               progress=None) -> Score:
    """Score the edited model, or the original one, on `texts` (by default the passages that come with WeightPad)."""
    texts = score_texts() if texts is None else list(texts)
    with using(store, lease, "The model is being tested on a few texts…") as held:
        passages = encode_passages(store, texts)
        with store.original_weights(held) if original else nullcontext():
            loss, tokens = _mean_loss(store.model, passages, cancel, progress)
    power = math.exp(loss) if loss < 700 else math.inf  # False for NaN too
    broken = not math.isfinite(power)
    return Score(None if broken else power, loss if math.isfinite(loss) else None, tokens, text_hash(texts),
                 original, broken)


def passage_seconds(store, lease=None, cancel=None) -> float:
    """How long the model takes to read one of the passages, to say beforehand how long a test will take."""
    text = score_texts()[:1]
    perplexity(store, text, lease=lease, cancel=cancel)  # the first time is slower than all later ones
    start = time.perf_counter()
    perplexity(store, text, lease=lease, cancel=cancel)
    return time.perf_counter() - start


def encode_passages(store, texts: list[str]) -> list[list[int]]:
    """The texts as word pieces, cut where the model can't read any further.

    A text starts with the model's own "beginning" piece if it has one, so that its first real piece can be
    scored too. Neighbouring parts share a piece, so cutting a text doesn't leave any piece out.
    """
    tok, model = store.tokenizer, store.model
    config = model.config.get_text_config()
    limit = getattr(config, "max_position_embeddings", None)
    limit = min(limit, MAX_PIECES) if isinstance(limit, int) and limit > 1 else MAX_PIECES
    begin = getattr(tok, "bos_token_id", None)
    if begin is not None and begin >= model.get_input_embeddings().weight.shape[0]:
        begin = None
    parts = []
    for text in texts:
        ids = list(tok(text, add_special_tokens=False)["input_ids"])
        if begin is not None:
            ids.insert(0, begin)
        parts += [ids[i:i + limit] for i in range(0, len(ids) - 1, limit - 1)]
    if not parts:
        raise AnalysisError("The test text is too short to score. Use at least a few words.")
    return parts


def _mean_loss(model, passages: list[list[int]], cancel, progress) -> tuple[float, int]:
    plain, total = is_plain(model), 0.0
    tokens = sum(len(ids) - 1 for ids in passages)
    with torch.inference_mode():
        for i, ids in enumerate(passages):
            check_cancel(cancel)
            if progress:
                progress(i, len(passages), "")
            total += _loss(model, torch.tensor([ids]), plain)
            if not math.isfinite(total):
                break  # it can't become a number again
    if progress:
        progress(len(passages), len(passages), "")
    return total / tokens, tokens


def _loss(model, ids: torch.Tensor, plain: bool) -> float:
    if plain:
        guesses, head = model.model(input_ids=ids, use_cache=False).last_hidden_state, model.lm_head
    else:
        guesses, head = model(input_ids=ids, use_cache=False).logits, None
    total = 0.0
    for part, right in zip(guesses[0, :-1].split(HEAD_SLICE), ids[0, 1:].split(HEAD_SLICE)):
        logits = head(part) if head else part
        total += torch.nn.functional.cross_entropy(logits.float(), right, reduction="sum").item()
    return total
