# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Where a reply got stuck: the place from which it says the same thing over and over.

A model reads its own reply while it writes. Once something is in there twice, saying it a third time gets likelier,
and with every round it is surer. find_loop() looks for the longest stretch that repeats itself without a break and
says how sure the model was in each round, from the figures that confidence.py keeps.

Only word for word repeats count, though the numbers in them may change ("Step 8: Stir. Step 9: Stir."). A chorus that
comes back later in a song is no loop, and neither is counting to 20.

retries() has the settings that can get a model out of it, to be tried one at a time.
"""
from __future__ import annotations

import math
import re
from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from .prompting import LIMITS

ROUNDS = 3           # as often as something has to be said in a row
LEAST = 12           # words and signs in all rounds together: "no, no, no" is fine
LEAST_SIGNS = 32     # the same where there are no words at all, only signs such as "| |"
LONGEST_WORD = 40    # letters; anything longer is no word, and is looked at letter by letter
LONGEST_NUMBER = 12
_SPACELESS = "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff"  # as in confidence.py
_UNIT = re.compile(rf"\d+|[{_SPACELESS}]|[^\W\d_{_SPACELESS}]+|[^\w\s]|_")


@dataclass(frozen=True)
class Loop:
    rounds: tuple[tuple[int, int], ...]  # where each round is in the reply. The first is what the others repeat
    end: int                             # where the last, perhaps unfinished round ends
    sure: tuple[float, ...]              # how sure the model was in each round, 0 to 1; empty if that isn't known
    to_the_end: bool                     # the reply never got out of it
    counting: bool = False               # the numbers in it change

    @property
    def start(self) -> int:
        """Where the reply begins to repeat itself."""
        return self.rounds[1][0]


def find_loop(reply: str, tokens=()) -> Loop | None:
    """`tokens`: (start, end, chance) of every token of the reply, as Recorder.tokens() gives them."""
    units = [part for m in _UNIT.finditer(reply)
             for part in ([m.span()] if len(m[0]) <= (LONGEST_NUMBER if m[0].isdecimal() else LONGEST_WORD) else
                          [(i, i + 1) for i in range(*m.span())])]
    if len(units) < LEAST:
        return None
    words = [reply[a:b].lower() for a, b in units]
    exact = _longest_run(words, lambda _first, _period: True)
    counting = _longest_run(["0" if w.isdecimal() else w for w in words],
                            lambda first, period: _says_something(words[first:first + period]))
    # changing numbers only matter where they join up what would be no loop, or a much shorter one, without them
    found, numbers = (counting, True) if counting and (not exact or counting[2] > 2 * exact[2]) else (exact, False)
    if not found:
        return None
    first, period, length = found
    skip = _to_a_beginning(reply, units, words, first, period, length)
    first, length = first + skip, length - skip
    starts = [units[i][0] for i in range(first, first + length - period + 1, period)]
    end = units[first + length - 1][1]
    whole = length // period
    last = units[first + whole * period - 1][1]
    rounds = tuple(zip(starts, [*starts[1:], last]))
    return Loop(rounds, end, _sureness(rounds, tokens), first + length == len(units), numbers)


def _longest_run(words: list[str], fits) -> tuple[int, int, int] | None:
    """(first word, words in a round, words in all) of the longest stretch that repeats itself."""
    numbers: dict[str, int] = {}
    ids = np.array([numbers.setdefault(w, len(numbers)) for w in words])
    best = None
    for period in range(1, len(ids) // ROUNDS + 1):
        same = np.concatenate(([False], ids[period:] == ids[:-period], [False]))
        edges = np.flatnonzero(same[1:] != same[:-1])
        firsts, stops = edges[::2], edges[1::2]
        long = stops - firsts + period >= max(ROUNDS * period, LEAST, best[2] + 1 if best else 0)
        for first, stop in zip(firsts[long].tolist(), stops[long].tolist()):
            length = stop - first + period
            if best and length <= best[2]:
                continue
            signs = not any(w[0].isalnum() for w in words[first:first + period])
            if signs and (length < LEAST_SIGNS or stop + period < len(words)):
                continue  # a line drawn in a table or in code
            if fits(first, period):
                best = first, period, length
    return best


def _to_a_beginning(reply, units, words, first, period, length) -> int:
    """How many words later the rounds can start, so that each is a line or a sentence rather than the end of one and
    the beginning of the next. A repeat has no beginning of its own: "a b a b a" is "a b" twice and also "b a" twice."""
    def rank(i):
        before = reply[units[i - 1][1] if i else 0:units[i][0]]
        if not words[i][0].isalnum():
            return 3
        if not i or "\n" in before:
            return 0
        return 1 if words[i - 1] in ".!?:;。！？" else 2

    room = min(period, length - ROUNDS * period + 1)  # as many rounds as it takes have to be left
    return min(range(room), key=lambda k: (rank(first + k), k))


def _says_something(words: list[str]) -> bool:
    """Whether a round is more than counting or a row of a table: it has a few different words of its own."""
    return len({w for w in words if w[0].isalpha() and len(w) > 1}) >= 3


def _sureness(rounds, tokens) -> tuple[float, ...]:
    """The usual chance of a token in each round: the geometric mean, as for a whole text."""
    tokens = [t for t in tokens if t[1] > t[0]]
    ends, out = [t[1] for t in tokens], []
    for start, end in rounds:
        # a token belongs to the round it ends in, because most begin with the space before a word
        i, j = bisect_right(ends, start), bisect_right(ends, end)
        logs = [math.log(max(c, 1e-30)) for _a, _b, c in tokens[i:max(j, i + 1)]]  # one token can hold several rounds
        if not logs or any(x != x for x in logs):
            return ()
        out.append(math.exp(sum(logs) / len(logs)))
    return tuple(out)


# ------------------------------------------------------------------------ trying again
@dataclass(frozen=True)
class Retry:
    key: str       # which setting changes
    value: float | None  # to what; None for a new seed
    name: str      # "repetition penalty 1.1"
    why: str


def retries(settings: dict) -> list[Retry]:
    """What to change, one thing at a time, for another try with the settings of a reply that got stuck."""
    out, penalty, heat = [], settings["repetition_penalty"], settings["temperature"]
    more = round(max(penalty, 1) + 0.1, 2)
    if more <= LIMITS["repetition_penalty"][1]:
        out.append(Retry("repetition_penalty", more, f"repetition penalty {more:g}",
                         f"Now {penalty:g}. Makes words that were already used less likely."))
    hotter = round(max(heat + 0.3, 0.7), 2)
    if hotter <= 1.5:  # above that a model talks nonsense, which is no way out
        out.append(Retry("temperature", hotter, f"temperature {hotter:g}",
                         f"Now {heat:g}. Lets the AI pick a less likely word more often."))
    if heat > 0:
        out.append(Retry("seed", None, "another seed", "The same settings with other luck."))
    return out
