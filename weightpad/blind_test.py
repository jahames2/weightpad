# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""A blind taste test: can you tell the edited model's reply from the original's?

Both models answer the same prompts in the same way, always picking their favourite next word, so every
difference comes from the edits and none from luck. A coin flip per round decides which reply comes first.

If there is a second model, it takes the place of the original, and the open model needs no edits.
"""
from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field

from .diff import Cancelled, check_cancel
from .reference import Names, names_of
from .scoring import AnalysisError, cant_score, using
from .sweep import reply_seconds, write_reply

PROMPTS = [
    "What is the capital of France?",
    "Write one sentence about the sea.",
    "I have three apples and eat one. How many are left?",
    "Explain in one sentence why the sky is blue.",
    "Give me a tip for sleeping better.",
]
FEWEST, MOST = 3, 5
REPLY_TOKENS = 60
SURE = 0.05  # guessing does this well less often than this: then it probably wasn't guessing

FIRST, SECOND, UNSURE = "first", "second", "unsure"


@dataclass
class Round:
    prompt: str
    edited: str
    original: str
    edited_first: bool
    guess: str | None = None  # which reply the user took for the edited model's: FIRST, SECOND or UNSURE

    @property
    def replies(self) -> tuple[str, str]:
        """In the order they are shown."""
        return (self.edited, self.original) if self.edited_first else (self.original, self.edited)

    @property
    def same(self) -> bool:
        """Nobody can tell these apart, so there is nothing to guess."""
        return self.edited == self.original

    @property
    def right(self) -> bool:
        return self.guess == (FIRST if self.edited_first else SECOND)


@dataclass
class BlindTest:
    seed: int
    rounds: list[Round] = field(default_factory=list)
    cancelled: bool = False  # stopped early: the rounds are those with both replies
    names: Names = Names()

    def to_play(self) -> list[Round]:
        return [r for r in self.rounds if not r.same]

    def next_round(self) -> Round | None:
        return next((r for r in self.to_play() if r.guess is None), None)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Verdict:
    title: str
    text: str
    right: int
    guesses: int            # rounds with a real guess; "can't tell" isn't one
    chance: float | None    # how often pure guessing does at least this well


def why_not(store) -> str | None:
    """Why there is nothing to compare, as a plain sentence, or None if the test can start."""
    reason = cant_score(store)
    if reason:
        return reason
    if store.second is None and not any(store.is_changed(name) for name in store.edited_names()):
        return ("This test compares your edited model with the original, and right now they are the same. "
                "Change some numbers first, for example with Bulk tools, then come back. Or choose a second model with "
                "View → Compare with another model.")
    return None


def check_prompts(prompts: list[str]) -> list[str]:
    """The prompts without empty and repeated ones, or an error that says what to do."""
    prompts = list(dict.fromkeys(p.strip() for p in prompts if p.strip()))
    if not FEWEST <= len(prompts) <= MOST:
        raise AnalysisError(f"Use {FEWEST} to {MOST} different prompts, one per line. "
                            f"Right now there {'is' if len(prompts) == 1 else 'are'} {len(prompts)}.")
    return prompts


def run_blind_test(store, prompts: list[str], seed: int, lease=None, reply_tokens: int = REPLY_TOKENS,
                   progress=None, cancel=None) -> BlindTest:
    """Have both models answer every prompt. When cancel() returns True, the finished rounds are kept."""
    prompts, coin, result = check_prompts(prompts), random.Random(seed), BlindTest(seed, names=names_of(store))
    order = [coin.random() < 0.5 for _ in prompts]
    with using(store, lease, "Two models are answering for the blind taste test…") as held:
        reason = why_not(store)
        if reason:
            raise AnalysisError(reason)
        total, done, edited = 2 * len(prompts), 0, []

        def bring_in(_done, _of, _text):
            if progress:
                progress(done, total, "Bringing in the other model")

        def answer(prompt: str) -> str:
            nonlocal done
            check_cancel(cancel)
            if progress:
                progress(done, total, f"Writing reply {done + 1} of {total}")
            text = write_reply(store, prompt, reply_tokens, cancel=cancel)
            done += 1
            return text

        try:
            for prompt in prompts:
                edited.append(answer(prompt))
            with store.compared_weights(held, bring_in, cancel):
                for prompt, text, first in zip(prompts, edited, order):
                    result.rounds.append(Round(prompt, text, answer(prompt), first))
        except Cancelled:
            result.cancelled = True
        if progress and not result.cancelled:
            progress(total, total, "")
    return result


def estimate_seconds(store, prompts: list[str], lease=None, reply_tokens: int = REPLY_TOKENS, cancel=None) -> float:
    """About how long run_blind_test() will take, from timing the first words of one reply."""
    prompts = check_prompts(prompts)
    with using(store, lease, "Checking how long the test will take…"):
        reason = why_not(store)
        if reason:
            raise AnalysisError(reason)
        return 2 * len(prompts) * reply_seconds(store, reply_tokens, cancel)


def chance_of(right: int, guesses: int) -> float:
    """How often someone who only guesses gets at least this many right."""
    return sum(math.comb(guesses, k) for k in range(right, guesses + 1)) / 2 ** guesses


def verdict(test: BlindTest) -> Verdict:
    """What the guesses show, without claiming more than so few rounds can prove."""
    names = test.names
    if not test.to_play():
        return Verdict("No difference to find", "Both models wrote exactly the same replies. " + (
            f"With these prompts nobody can tell {names.said('edited')} from {names.said('original')}." if names.second
            else "For these prompts your edits make no visible difference."), 0, 0, None)
    guessed = [r for r in test.to_play() if r.guess in (FIRST, SECOND)]
    n, right = len(guessed), sum(r.right for r in guessed)
    if not n:
        return Verdict("You couldn't tell them apart", "You didn't pick a reply in any round. " + (
            f"{names.start('edited')} sounds much like {names.said('original')}." if names.second else
            "The edited model still sounds much like the original."), 0, 0, None)
    chance = chance_of(right, n)
    title = f"{right} of {n} right"
    often = f"in about {max(1, round(chance * 100))} of 100 tries"
    if chance <= SURE:
        text = f"That is better than guessing: luck alone does this well only {often}. You can very likely tell them apart."
    elif right == n:
        text = (f"Every guess was right, but with so few that isn't proof: luck alone does this well {often}. "
                f"{MOST} right out of {MOST} would be convincing.")
    elif not right and n >= FEWEST:
        text = (f"You took {names.said('original')} for {names.said('edited')} every time. That can be bad luck, or it "
                "wrote what you expected of the other one." if names.second else
                "You took the original for the edited model every time. That can be bad luck, or your edits changed "
                "the replies in a way you like better.") + " It isn't proof that you can tell them apart."
    else:
        text = f"That is no better than guessing: luck alone does at least this well {often}."
    return Verdict(title, text, right, n, chance)
