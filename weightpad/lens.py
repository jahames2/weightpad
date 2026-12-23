# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What the model would say next if it had to answer after each of its layers. Often called a "logit lens".

Every layer passes on a row of numbers for each word piece, and the model turns the row of the very last layer
into its next word: it evens the row out (the final norm) and compares it with every word it knows (the head).
Doing the same with the rows of the earlier layers shows the answer while it is still forming.

The model reads the text once, and nothing in it is changed. The last guess is not worked out separately: it is
the model's own answer.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import torch

from .diff import check_cancel
from .prompting import encode_messages
from .reference import Names, both_can_read, names_of
from .scoring import MAX_PIECES, AnalysisError, is_plain, using

TEXT, CHAT = "text", "chat"  # go on with the text as it is, or answer it like a chat message
TOP = 3                      # guesses that are kept for every layer
LONGEST = 24                 # characters; some tokens are a whole line of stars
THE_END, NEW_LINE, SPACE = "(end of the reply)", "(new line)", "(space)"
PART, UNKNOWN = "(part of a symbol)", "(not a word)"


@dataclass
class Guess:
    token: int
    word: str       # how to show it; a sign without letters of its own has a name in brackets
    chance: float   # 0 to 1


@dataclass
class Rung:
    """One layer: its best guesses, likeliest first. An empty list means the numbers were broken (NaN or infinity)."""
    layer: int
    original: list[Guess]
    edited: list[Guess] | None = None  # None: there is only the original model, so there is nothing to compare

    @property
    def differs(self) -> bool:
        return self.edited is not None and not same_word(self.original, self.edited)


@dataclass
class LensResult:
    prompt: str
    mode: str
    rungs: list[Rung] = field(default_factory=list)
    names: Names = Names()

    @property
    def compared(self) -> bool:
        return self.rungs[0].edited is not None

    @property
    def parting(self) -> int | None:
        """The first layer whose best guess isn't the same in both models."""
        return next((r.layer for r in self.rungs if r.differs), None)


def same_word(a: list[Guess], b: list[Guess]) -> bool:
    """Whether the best guesses are the same. Some words exist twice, with and without a space in front."""
    if not a or not b:
        return not a and not b
    return a[0].token == b[0].token or a[0].word == b[0].word and a[0].word not in (PART, UNKNOWN)


def unsupported(model) -> str | None:
    """Why the layers of this model can't be read, as a plain sentence, or None if they can."""
    if model is None:
        return "Open a model first."
    if not is_plain(model) or not hasattr(model.model, "norm"):
        return ("This model is built in a way that WeightPad can't look into layer by layer. "
                "It works with Llama, Qwen, Mistral, Phi-3 and SmolLM models.")
    return None


def encode(store, prompt: str, mode: str) -> torch.Tensor:
    """The prompt as word pieces, in one row, or AnalysisError with what to change."""
    prompt = prompt.strip()  # a space at the end would be a word of its own, and what follows it is a poor guess
    if not prompt:
        raise AnalysisError("Type a few words first.")
    if mode == CHAT:
        ids = encode_messages(store.tokenizer, [{"role": "user", "content": prompt}])[0]["input_ids"]
    else:
        ids = store.tokenizer(prompt, return_tensors="pt")["input_ids"]
    most = both_can_read(store, MAX_PIECES)
    if ids.shape[1] > most:
        raise AnalysisError(f"This text is too long: it has {ids.shape[1]:,} tokens (pieces of words), and up to "
                            f"{most:,} can be used here. Make it shorter and try again.")
    return ids


def watch(store, prompt: str, mode: str = TEXT, lease=None, progress=None, cancel=None) -> LensResult:
    """Every layer's best guess for the next word, in the original model and, if it was changed, in the edited one. If
    there is a second model, it takes the place of the original."""
    with using(store, lease, "The model is being watched while it thinks…") as held:
        _check(store)
        ids, names = encode(store, prompt, mode), names_of(store)
        count = len(store.model.model.layers)
        two = store.second is not None or any(store.is_changed(n) for n in store.edited_names())
        total = count * (2 if two else 1)

        def read(done: int, text: str) -> list[list[Guess]]:
            def step(i):
                if progress:
                    progress(done + i, total, text)

            name = _namer(store, prompt if mode == TEXT else "")  # each model can have an end of its own
            return _read(store.model, ids, name, step, cancel)

        def bring_in(_done, _of, _text):
            if progress:
                progress(count, total, f"Bringing in {names.said('original')}")

        if two:
            edited = read(0, f"Reading with {names.said('edited')}")
            with store.compared_weights(held, bring_in, cancel):
                original = read(count, f"Reading with {names.said('original')}"
                                       f"{'' if names.second else ' model'}")
        else:
            original, edited = read(0, "Reading"), [None] * count
        if progress:
            progress(total, total, "")
    return LensResult(prompt.strip(), mode, [Rung(i, *pair) for i, pair in enumerate(zip(original, edited))],
                      names)


def estimate_seconds(store, prompt: str, mode: str = TEXT, lease=None, cancel=None) -> float:
    """About how long watch() will take, from letting the open model read the prompt once."""
    with using(store, lease, "Checking how long this will take…"):
        _check(store)
        ids, start = encode(store, prompt, mode), time.perf_counter()
        _read(store.model, ids, lambda _token: "", lambda _i: None, cancel)
        return 2 * (time.perf_counter() - start)


def _check(store):
    reason = unsupported(store.model)
    if reason:
        raise AnalysisError(reason)


def _read(model, ids: torch.Tensor, name, step, cancel) -> list[list[Guess]]:
    """One pass over the text, noting what every layer hands on for the last word piece."""
    rows, hooks = [], []

    def note(_layer, _inputs, output):
        check_cancel(cancel)
        rows.append(output[:, -1:].clone())
        step(len(rows))

    check_cancel(cancel)
    try:
        for layer in model.model.layers:
            hooks.append(layer.register_forward_hook(note))
        with torch.inference_mode():
            final = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -1:]
    finally:
        for hook in hooks:
            hook.remove()
    guesses = []
    with torch.inference_mode():
        for row in rows[:-1]:
            check_cancel(cancel)
            guesses.append(_best(model.lm_head(model.model.norm(row)), name))
        guesses.append(_best(model.lm_head(final), name))  # the model has already applied its norm to this one
    return guesses


def _best(scores: torch.Tensor, name) -> list[Guess]:
    scores = scores[0, -1].float()
    if not scores.isfinite().all():
        return []
    first = int(scores.argmax())  # as the model chooses; topk() can put another one first if two are equally likely
    chances = scores.softmax(-1)
    best = {name(first): first}
    for i in chances.topk(min(3 * TOP, len(chances))).indices.tolist():
        best.setdefault(name(i), i)  # the same word with and without a space in front is told once
    return [Guess(i, word, float(chances[i])) for word, i in list(best.items())[:TOP]]


def _namer(store, before: str):
    """A function from a token to how it is shown, as the next one after the text `before`."""
    tok = store.tokenizer
    ends = store.model.generation_config.eos_token_id
    ends = {*(ends if isinstance(ends, list) else [ends]), tok.eos_token_id}
    # alone, some tokenizers would leave out the space a token starts with
    lead = tok("a", add_special_tokens=False)["input_ids"][-1:]
    skip = len(tok.decode(lead))
    in_word = before.strip()[-1:].isalnum()  # then a token without a space in front goes on with the same word

    def name(token: int) -> str:
        if token in ends:
            return THE_END
        text = tok.decode([*lead, token])[skip:]
        if "\ufffd" in text:
            return PART
        if text and not text.strip():
            return NEW_LINE if "\n" in text else SPACE
        word = " ".join("".join(c for c in text if c.isprintable() or c.isspace()).split())
        if not word:
            return UNKNOWN  # models often have room for more tokens than their tokenizer uses
        if len(word) > LONGEST:
            word = word[:LONGEST - 1] + "…"
        return f"…{word}" if in_word and text[0].islower() else word

    return name


# ------------------------------------------------------------------------------- words
def quoted(guesses: list[Guess]) -> str:
    """The best guess inside a sentence."""
    if not guesses:
        return "broken"
    word = guesses[0].word
    return word if word.startswith("(") and word.endswith(")") and len(word) > 2 else f"“{word}”"


def settled(result: LensResult, side: str = "original") -> int:
    """The layer from which on the best guess stays the same until the end."""
    guesses = [getattr(r, side) for r in result.rungs]
    layer = len(guesses) - 1
    while layer and same_word(guesses[layer - 1], guesses[-1]):
        layer -= 1
    return layer


def finding(result: LensResult) -> str:
    """What the ladder shows, in plain words."""
    last = result.rungs[-1]
    before, after = quoted(last.original), quoted(last.edited or [])
    if not last.original and not last.edited:
        return "The numbers run off to NaN or infinity on the way, so there is no next word."
    if not result.compared:
        layer = settled(result)
        return f"The next word is {before}. " + (
            f"It is the best guess from layer {layer} on." if layer < last.layer else "Only the last layer decides that.")
    if result.parting is None:
        return f"Both models have the same best guess after every layer, and the next word is {before}."
    where, names = f"The two first part ways at layer {result.parting}", result.names
    if not last.differs:
        return f"{where}, but both end up with {before}."
    first, second = names.start("original"), names.said("edited")
    if not last.edited:
        return f"{where}. {first}'s next word is {before}, and {second} breaks down."
    if not last.original:
        return f"{where}. {first} breaks down, and {second}'s next word is {after}."
    return f"{where}. {first}'s next word is {before}, {second}'s is {after}."
