# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Which parts of the instructions and the question the model's answer depended on.

The model answers once. Then one part is left out at a time, and the model says how likely it finds the very same
answer now. If it finds it much less likely, the answer depended on that part.

This measures what leaving something out does, not what the model "understood". Two parts that say the same can both
look unimportant, because either of them is enough.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

import torch

from .confidence import one_word
from .diff import Cancelled, check_cancel
from .prompting import encode_messages
from .reference import Names, both_can_read, names_of
from .scoring import AnalysisError, is_plain, using
from .sweep import reply_seconds, write_tokens

SENTENCES, WORDS = "sentences", "words"
INSTRUCTIONS, QUESTION = "instructions", "question"
REPLY_TOKENS = 40    # a longer answer goes on from its own beginning more than from the question
MOST_PARTS = 150     # each of them is read once by each model
LONGEST = 4096       # tokens
REPLY_STEPS = 5      # writing the answer counts as this many steps of the progress: it takes longer than reading
HARDLY = 0.1         # a part that makes the answer less likely by a smaller share than this played next to no role
SHIFT = 0.2          # a change of the share between the two models that is worth a sentence
QUOTED = 60          # characters of a part inside a sentence

# where a sentence ends; quotes and brackets that close behind it belong to it
_END = re.compile(r"[.!?…]+[\"'”’»)\]*_]*(?=\s)|[。！？]+[」』”’）]*")
_SHORT = re.compile(r"(?:^|[\s(])(?:e\.g|i\.e|mrs?|ms|dr|prof|vs)\.$", re.I)  # these dots end no sentence
_GAP = re.compile(r"[^\S\n]*\n+|[^\S\n]+")


@dataclass
class Part:
    where: str  # INSTRUCTIONS or QUESTION
    start: int  # its place in that text
    end: int
    text: str


@dataclass
class Side:
    """One model: its answer, and what became of it without each part."""
    reply: str
    cut: bool = False     # the answer was longer; only its beginning was looked at
    broken: bool = False  # the model's numbers ran off to NaN or infinity, so there is nothing to compare
    drops: list[float] = field(default_factory=list)  # in the order of the parts; shorter if the test was stopped

    def share(self, i: int) -> float | None:
        """How much less likely each piece of the answer is without part `i`, on average: 0.8 is 80% less likely.

        Below 0 it is likelier. None if that wasn't measured; nan if the model broke down without the part."""
        if i >= len(self.drops):
            return None
        return 1 - math.exp(min(-self.drops[i], 700.0))


@dataclass
class InfluenceResult:
    instructions: str
    question: str
    level: str
    parts: list[Part]
    original: Side | None = None
    edited: Side | None = None  # None: there is only the original model, or the test was stopped before
    cancelled: bool = False
    names: Names = Names()

    @property
    def sides(self) -> list[tuple[str, Side]]:
        return [(role, side) for role in ("original", "edited") if (side := getattr(self, role)) is not None]

    def text(self, where: str) -> str:
        return self.instructions if where == INSTRUCTIONS else self.question


# ------------------------------------------------------------------------------- parts
def sentences(text: str) -> list[tuple[int, int]]:
    """Where each sentence starts and ends. A new line always ends one."""
    out = []

    def add(start, end):
        piece = text[start:end]
        if piece.strip():
            out.append((start + len(piece) - len(piece.lstrip()), start + len(piece.rstrip())))

    for line in re.finditer(r"[^\n]+", text):
        start = line.start()
        for m in _END.finditer(text, line.start(), line.end()):
            piece = text[start:m.end()]
            # "1." only counts, and "e.g." goes on
            if any(c.isalpha() for c in piece) and not _SHORT.search(piece):
                add(start, m.end())
                start = m.end()
        add(start, line.end())
    return out


def words(text: str) -> list[tuple[int, int]]:
    """Where each word starts and ends, with the signs that touch it. Chinese, Japanese and Thai are written without
    spaces, so there each character is a part of its own."""
    out = []
    for m in re.finditer(r"\S+", text):
        start = m.start()
        for at in range(start + 1, m.end()):
            if text[at].isalpha() and text[at - 1].isalpha() and not one_word(text[at - 1], text[at]):
                out.append((start, at))
                start = at
        out.append((start, m.end()))
    return out


def split(instructions: str, question: str, level: str) -> list[Part]:
    """What will be left out one by one, or AnalysisError with what to change."""
    if not question.strip():
        raise AnalysisError("Type a question first.")
    cut = words if level == WORDS else sentences
    parts = [Part(where, a, b, text[a:b]) for where, text in ((INSTRUCTIONS, instructions), (QUESTION, question))
             for a, b in cut(text)]
    unit = "word" if level == WORDS else "sentence"
    if len(parts) < 2:
        raise AnalysisError(f"There is only one {unit}, so there is nothing to compare it with. "
                            + ("Type a longer question, or add instructions." if level == WORDS else
                               "Choose “Word by word”, or add instructions."))
    if len(parts) > MOST_PARTS:
        raise AnalysisError(f"This text has {len(parts):,} {unit}s, and up to {MOST_PARTS} can be tested one by one. "
                            + ("Choose “Sentence by sentence”, or make it shorter." if level == WORDS else
                               "Make it shorter and try again."))
    return parts


def without(text: str, start: int, end: int) -> str:
    """The text with this piece cut out, and one of the two gaps around it."""
    before, after = text[:start], text[end:]
    if not after.strip():
        return before.rstrip()
    gap = _GAP.match(after)
    if gap and "\n" in gap[0] and before.strip() and not before.endswith("\n"):
        return before.rstrip() + after  # the last one on its line: the next line stays a line
    return before + after[gap.end() if gap else 0:]


def _messages(instructions: str, question: str, system: bool) -> list[dict]:
    """What the model reads. Without instructions there is no system message, just like in the chat. But instructions
    whose only sentence was left out stay as an empty one: many models would put their own in place of a missing one."""
    return [{"role": "system", "content": instructions}] * system + [{"role": "user", "content": question}]


# --------------------------------------------------------------------------- measuring
def measure(store, instructions: str, question: str, level: str = SENTENCES, lease=None, progress=None,
            cancel=None) -> InfluenceResult:
    """Let the edited model, if there is one, and the original (or the second model) answer, and leave out every part
    once.

    Each model is asked about its own answer. When cancel() returns True, what is finished is kept."""
    instructions, question = instructions.strip(), question.strip()
    parts = split(instructions, question, level)
    with using(store, lease, "The model is being tested with parts of your text left out…") as held:
        _room(store, instructions, question)
        two, names = _two(store), names_of(store)
        result = InfluenceResult(instructions, question, level, parts, names=names)
        each = REPLY_STEPS + 1 + len(parts)
        total = each * (2 if two else 1)

        def test(role: str, done: int, name: str):
            def step(i, text):
                check_cancel(cancel)
                if progress:
                    progress(done + i, total, f"{text}{name}")

            _test(store, result, role, step, cancel)

        def bring_in(_done, _of, _text):
            if progress:
                progress(each, total, f"Bringing in {names.said('original')}")

        try:
            if two:
                test("edited", 0, f" with {names.said('edited')}")
                with store.compared_weights(held, bring_in, cancel):
                    test("original", each, f" with {names.said('original')}{'' if names.second else ' model'}")
            else:
                test("original", 0, "")
            if progress:
                progress(total, total, "")
        except Cancelled:
            result.cancelled = True
            if result.edited and result.original and len(result.original.drops) < len(parts):
                result.original = None  # half of it beside the whole of the other would look like a difference
    return result


def _two(store) -> bool:
    """Whether there are two models to test."""
    return store.second is not None or any(store.is_changed(n) for n in store.edited_names())


def _test(store, result: InfluenceResult, role: str, step, cancel):
    """Fill in one side of the result."""
    texts = {INSTRUCTIONS: result.instructions, QUESTION: result.question}
    system = bool(result.instructions)
    step(0, "Writing the answer")
    prompt, reply, text = write_tokens(store, _messages(**texts, system=system), REPLY_TOKENS, cancel=cancel)
    side = Side(text, cut=reply.shape[1] >= REPLY_TOKENS and int(reply[0, -1]) not in _ends(store))
    step(REPLY_STEPS, "Reading")
    whole = _likelihood(store.model, prompt, reply)
    setattr(result, role, side)
    if not math.isfinite(whole):
        side.broken = True
        return
    for i, part in enumerate(result.parts):
        step(REPLY_STEPS + 1 + i, f"Leaving out part {i + 1} of {len(result.parts)}")
        less = {**texts, part.where: without(texts[part.where], part.start, part.end)}
        ids = encode_messages(store.tokenizer, _messages(**less, system=system))[0]["input_ids"]
        side.drops.append(whole - _likelihood(store.model, ids, reply))


def _likelihood(model, prompt: torch.Tensor, reply: torch.Tensor) -> float:
    """How likely the model finds this reply after this prompt: the logarithm, averaged over the reply's tokens."""
    ids, before = torch.cat([prompt, reply], dim=1), prompt.shape[1] - 1
    with torch.inference_mode():
        if is_plain(model):  # the words of the prompt don't have to be guessed, which saves a lot of memory
            rows = model.lm_head(model.model(input_ids=ids, use_cache=False).last_hidden_state[:, before:-1])
        else:
            rows = model(input_ids=ids, use_cache=False).logits[:, before:-1]
        return rows[0].float().log_softmax(-1).gather(1, reply[0][:, None]).mean().item()


def _ends(store) -> set:
    ends = store.model.generation_config.eos_token_id
    return {*(ends if isinstance(ends, list) else [ends]), store.tokenizer.eos_token_id}


def _room(store, instructions: str, question: str) -> torch.Tensor:
    """The whole prompt as tokens, or AnalysisError if it is too long."""
    ids = encode_messages(store.tokenizer, _messages(instructions, question, bool(instructions)))[0]["input_ids"]
    most = both_can_read(store, LONGEST) - REPLY_TOKENS
    if ids.shape[1] > most:
        raise AnalysisError(f"This text is too long: it has {ids.shape[1]:,} tokens (pieces of words), and up to "
                            f"{most:,} can be used here. Make it shorter and try again.")
    return ids


def estimate_seconds(store, instructions: str, question: str, level: str = SENTENCES, lease=None, cancel=None) -> float:
    """About how long measure() will take, from timing the first words of a reply and reading everything once."""
    instructions, question = instructions.strip(), question.strip()
    parts = split(instructions, question, level)
    with using(store, lease, "Checking how long the test will take…"):
        ids = _room(store, instructions, question)
        reply = reply_seconds(store, REPLY_TOKENS, cancel)
        check_cancel(cancel)
        start = time.perf_counter()
        _likelihood(store.model, ids, ids[:, :1].repeat(1, REPLY_TOKENS))
        once = time.perf_counter() - start
        return (2 if _two(store) else 1) * (reply + (len(parts) + 2) * once)


# ------------------------------------------------------------------------------- words
def share_text(share: float | None) -> str:
    """A share as a short label: "83%", or "−14%" if the answer is likelier without the part."""
    if share is None:
        return "not tested"
    if math.isnan(share):
        return "broken"
    if share >= 0.995:
        return "over 99%"
    if share < -9.99:
        return "under −999%"
    return f"{100 * share:.0f}%".replace("-0%", "0%").replace("-", "−")


def change_text(share: float | None) -> str:
    """What leaving a part out does to the answer, to follow "Without this part, the answer is"."""
    if share is None or math.isnan(share):
        return share_text(share)
    if share_text(share) == "0%":
        return "just as likely"
    if share > 0:
        return f"{share_text(share)} less likely"
    return f"{share_text(share).replace('under', 'over').replace('−', '')} likelier"


def quoted(part: Part) -> str:
    text = " ".join(part.text.split())
    text = text.rstrip(".") or text  # the sentence around it has its own full stop
    return f"“{text}”" if len(text) <= QUOTED else f"“{text[:QUOTED - 1].rstrip()}…”"


def _judged(result: InfluenceResult) -> list[int]:
    """The parts a verdict is about: the instructions if there are any. That an answer depends on its question is
    no news."""
    asked = [i for i, p in enumerate(result.parts) if p.where == INSTRUCTIONS]
    return asked or list(range(len(result.parts)))


def strongest(result: InfluenceResult, side: Side) -> int | None:
    """The part this model's answer depended on most, or None if none of them mattered much."""
    known = [i for i in _judged(result) if (side.share(i) or 0) >= HARDLY]  # nan isn't
    return max(known, key=side.share, default=None)


def _biggest_shift(result: InfluenceResult) -> int | None:
    """The part whose weight differs most between the two models, if that is worth telling."""
    def shift(i):
        a, b = result.original.share(i), result.edited.share(i)
        if a is None or b is None or math.isnan(a + b):
            return 0.0
        return abs(max(a, 0.0) - max(b, 0.0))  # all shares below 0 say the same: it didn't help

    most = max(_judged(result), key=shift)
    return most if shift(most) >= SHIFT else None


def finding(result: InfluenceResult) -> str:
    """What the test shows, in plain words."""
    missing = _original(result.names.said("original"), result.names)
    early = "" if not result.cancelled else " The test was stopped early, so " + (
        f"{missing} is missing." if result.edited and len(result.edited.drops) == len(result.parts) else
        "not every part was tested.")
    return _finding(result) + early


def _original(said: str, names: Names) -> str:
    return said if names.second else f"{said} model"


def _finding(result: InfluenceResult) -> str:
    names = result.names
    asked = result.parts[0].where == INSTRUCTIONS
    whole = "your instructions" if asked else "any single part of your question"
    if len(result.sides) == 1:
        role, side = result.sides[0]
        whose = f"{names.start(role)}'s answer" if role == "edited" else "The answer"
        if side.broken:
            return "The model's numbers run off to NaN or infinity, so there is no answer to look at."
        top = strongest(result, side)
        if top is None:
            return f"{whose} hardly depended on {whole}."
        lead = "Of your instructions, " + whose[0].lower() + whose[1:] if asked else whose
        return f"{lead} depended most on {quoted(result.parts[top])}."
    if result.original.broken and result.edited.broken:
        return "The numbers of both models run off to NaN or infinity, so there are no answers to look at."
    if result.original.broken or result.edited.broken:
        whose, other, side = ((names.start("edited"), names.start("original"), result.original)
                              if result.edited.broken else
                              (_original(names.start("original"), names), names.start("edited"), result.edited))
        top = strongest(result, side)
        return f"{whose} breaks down, so it has no answer to look at. {other}'s answer " + (
            f"hardly depended on {whole}." if top is None else f"depended most on {quoted(result.parts[top])}.")
    a, b = strongest(result, result.original), strongest(result, result.edited)
    if a is None and b is None:
        text = f"Neither answer depended much on {whole}."
    elif a is not None and b is not None and result.parts[a].text == result.parts[b].text:
        text = f"{'Of your instructions, both' if asked else 'Both'} answers depended most on {quoted(result.parts[a])}"
        text += f": {_both(result, a)}." if a == b else "."
    else:
        def rest(top):
            return f"hardly depended on {whole}" if top is None else f"depended most on {quoted(result.parts[top])}"

        text = f"{names.start('original')}'s answer {rest(a)}. {names.start('edited')}'s {rest(b)}."
    most = _biggest_shift(result)
    if most is not None and not most == a == b:
        text += f" The biggest difference is {quoted(result.parts[most])}: {_both(result, most)}."
    return text


def _both(result: InfluenceResult, i: int) -> str:
    return ", ".join(f"{share_text(side.share(i))} in {result.names.said(role)}" for role, side in result.sides)
