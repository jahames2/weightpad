# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""How sure the model was of each word it wrote, and what it nearly wrote instead.

Before every token, a model gives each token it knows a score. Recorder reads those scores while a reply is
written and keeps the best few. It only ever looks: the scores, the luck and so the reply stay the same, bit
for bit. The figures are the model's own, before Temperature and the other settings have changed them.

A word is often written in several tokens. How sure the model was of a word is the chance of all of them in a
row, and what it nearly said can branch off at any of them.
"""
from __future__ import annotations

import math
import unicodedata
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch

TOP = 5          # the best tokens that are kept for each one that was written
SHOWN = 4        # how many other words are shown
LONGEST = 16     # tokens in a word; a broken model can write one that never ends
WORTH = 0.01     # a chance that is worth showing, even if the word itself was surer
THE_END = "\u2029"  # stands for "the reply ends here"
JOINER = "\u200d"
# Thai to Khmer, and Japanese and Chinese: written without spaces, so every token stays a word of its own
_NO_SPACES = (("\u0e00", "\u0eff"), ("\u1000", "\u109f"), ("\u1780", "\u17ff"), ("\u3040", "\u30ff"),
              ("\u3400", "\u9fff"))


@dataclass
class Word:
    start: int              # where it is in the reply
    end: int
    chance: float           # 0 to 1, or nan if the model's scores weren't numbers any more
    others: list[tuple[str, float]] = field(default_factory=list)  # what it nearly said, likeliest first


@dataclass
class _Step:
    """One token."""
    start: int
    end: int
    chance: float
    others: list[tuple[str, float]]


class Recorder:
    """Watches one reply being written."""

    def __init__(self, model, tokenizer):
        self.model, self.tokenizer = model, tokenizer
        self._waiting: deque = deque()  # scores of tokens that weren't handed over yet: on some chips it takes a step
        self._steps: list[_Step] = []
        self._texts: dict[int, str] = {}
        self._special = {*tokenizer.all_special_ids,
                         *(i for i, t in tokenizer.added_tokens_decoder.items() if t.special)}
        ends = model.generation_config.eos_token_id
        self._ends = set(ends if isinstance(ends, list) else [ends])
        self._before = tokenizer.encode("a", add_special_tokens=False)[-1:]

    @contextmanager
    def watching(self):
        hook = self.model.register_forward_hook(self._look)
        try:
            yield
        finally:
            hook.remove()
            self._waiting.clear()

    def _look(self, _model, _args, output):
        """Returns nothing, so the model's output goes on unchanged."""
        # what the whole model returns, not its last layer: some models still scale the scores after that
        chances = torch.log_softmax(output.logits[0, -1].float(), dim=-1)
        self._waiting.append((chances, chances.topk(min(TOP, chances.shape[0]))))

    def wrote(self, token: int, end: int):
        """This token was chosen, and the reply is `end` characters long with it."""
        if not self._waiting:
            return
        chances, best = self._waiting.popleft()
        if token in self._special:
            return  # not part of the text
        start = self._steps[-1].end if self._steps else 0
        others = [(self._text(i), math.exp(c)) for c, i in zip(best.values.tolist(), best.indices.tolist())
                  if i != token and not math.isnan(c)]
        self._steps.append(_Step(start, max(start, end), math.exp(chances[token]), others))

    def _text(self, token: int) -> str:
        """What a token adds to a text. Alone, some tokenizers would leave out the space it starts with."""
        if token in self._ends:
            return THE_END
        if token not in self._texts:
            before = self.tokenizer.decode(self._before)
            self._texts[token] = self.tokenizer.decode([*self._before, token])[len(before):]
        return self._texts[token]

    def tokens(self, reply: str) -> list[tuple[int, int, float]]:
        """Where each token of the reply is, and how sure the model was of it."""
        return [(s.start, min(s.end, len(reply)), s.chance) for s in self._steps if s.start < len(reply)]

    def words(self, reply: str) -> list[Word]:
        """The words of the reply, which can be shorter than what was written: a model's stop signs are cut off."""
        out, word, waiting = [], [], []
        for step in self._steps:
            if step.start >= len(reply):
                break
            waiting.append(step)
            if step.end == step.start:
                continue  # a part of a character: it goes with the rest
            if word and not (one_word(reply[step.start - 1], reply[step.start]) and len(word) < LONGEST):
                out.append(_word(reply, word))
                word = []
            word += waiting
            waiting = []
        if word:
            out.append(_word(reply, word))
        return [w for w in out if w]


def one_word(a: str, b: str) -> bool:
    """Whether two neighbouring characters belong to the same word."""
    if unicodedata.category(b)[0] == "M" or JOINER in (a, b):  # an accent, or a sign made of several
        return True
    return all((unicodedata.category(c)[0] in "LMN" or c == "_") and not any(lo <= c <= hi for lo, hi in _NO_SPACES)
               for c in (a, b))


def _word(reply: str, steps: list[_Step]) -> Word | None:
    text = reply[steps[0].start:steps[-1].end]
    start = steps[0].start + len(text) - len(text.lstrip())
    if not text.strip():
        return None
    chance, others = 1.0, {}
    for step in steps:
        for other, c in step.others:
            name = _name(reply[steps[0].start:step.start] + other)
            others[name] = others.get(name, 0) + chance * c
        chance *= step.chance
    others.pop(_name(text), None)  # the same word, spelled with other tokens
    best = sorted(others.items(), key=lambda o: -o[1])[:SHOWN]
    return Word(start, start + len(text.strip()), chance, [o for o in best if o[1] >= min(WORTH, chance)])


def _name(text: str) -> str:
    """How to show something the model nearly wrote."""
    if "\ufffd" in text:  # only a part of a character, so nobody can tell which one
        return "(another symbol)"
    if text.endswith(THE_END):
        return f"{text[:-1].strip()} (end of the reply)".strip()
    return text.strip() or ("(new line)" if "\n" in text else "(space)")


def percent(chance: float) -> str:
    if chance >= 0.995:
        return "over 99%"
    return "under 1%" if chance < 0.01 else f"{100 * chance:.0f}%"
