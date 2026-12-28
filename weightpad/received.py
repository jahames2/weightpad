# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The exact text a chat model gets, and what becomes of its answer when that text has the wrong format.

A chat model reads one long text. Its chat format puts markers into it that say who is speaking and where the answer
starts. A marker such as <|im_start|> is one piece to the model, which it learned in training. The same signs typed as
ordinary letters are something else.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field

import torch

from .diff import Cancelled, check_cancel
from .influence import LONGEST, Side, _ends, _likelihood, share_text
from .prompting import chat_text, config_limit, encode_messages
from .scoring import AnalysisError, using
from .sweep import go_on, reply_seconds

MARKER, FORMAT, YOURS, REPLY = "marker", "format", "yours", "reply"  # what a piece of the text is
RIGHT, BARE, NO_START, FOREIGN, SPELLED = "right", "bare", "no_start", "foreign", "spelled"
REPLY_TOKENS = 60
HIDDEN_WORDS = 4   # from so many on, words that the format adds are more than the name of who is speaking
HINT = ("The answers use no randomness, so only the format makes the difference. A right format doesn't make an "
        "answer true. WeightPad can't look inside other apps. If a model that works well here gives strange answers or doesn't "
        "stop in another app, check the chat format (also called the chat template) there.")

# The formats of other models, for a model that wasn't trained on them.
CHATML = ("ChatML", "<|im_start|>system\n{0}<|im_end|>\n", "<|im_start|>user\n{1}<|im_end|>\n<|im_start|>assistant\n")
LLAMA2 = ("Llama 2", "[INST] <<SYS>>\n{0}\n<</SYS>>\n\n", "{1} [/INST]")
_SLOT = re.compile("\ue100(\\d+)\ue101")  # stands for a message while the format is worked out; no font shows these
_TYPED = re.compile(r"<\|[^|<>\s]+\|>|</?s>|\[/?INST\]|</?(?:start|end)_of_turn>")  # markers in an answer
_MARKER_SHAPE = re.compile(r"<\S.*>|\[\S.*\]", re.S)


@dataclass
class Piece:
    kind: str
    text: str


@dataclass
class Trial:
    """One format: what the model got, and what it answered."""
    format: str
    pieces: list[Piece]
    tokens: int               # that the model read
    reply: str = ""           # with the markers the model wrote, except the one that ends an answer
    ended: bool = False       # the model stopped by itself
    broken: bool = False      # its numbers ran off to NaN or infinity
    side: Side | None = None  # how much less likely the answer to the right format is here


@dataclass
class ReceivedResult:
    instructions: str
    question: str
    own_format: bool   # the model came with a chat format; otherwise WeightPad uses a plain one
    foreign: str       # the name of the other model's format
    trials: list[Trial] = field(default_factory=list)  # the right format is the first
    cancelled: bool = False


# --------------------------------------------------------------------------- the text
def messages_of(instructions: str, question: str) -> list[dict]:
    return [{"role": "system", "content": instructions}] * bool(instructions) + [{"role": "user", "content": question}]


def text_of(pieces: list[Piece]) -> str:
    return "".join(p.text for p in pieces)


def look(tok, messages: list[dict]) -> list[Piece]:
    """The exact text for a conversation, cut into markers, what else the format adds, and what was said."""
    pieces = _cut(tok, lambda said: chat_text(tok, said), messages)
    return pieces if getattr(tok, "chat_template", None) else _with_ends(tok, pieces)


def _cut(tok, write, messages: list[dict], markers: bool = True) -> list[Piece]:
    """`write` turns messages into text. Writing them once more with a sign in place of each shows where they went."""
    text, kinds = write(messages), [REPLY if m["role"] == "assistant" else YOURS for m in messages]
    pieces = _by_slots(write, messages, kinds, text) or _by_search(messages, kinds, text)
    if not markers:
        return pieces
    split = _marker_split(tok)
    return [Piece(MARKER if i % 2 else p.kind, part) for p in pieces
            for i, part in enumerate(split.split(p.text) if split else [p.text]) if part]


def _by_slots(write, messages, kinds, text) -> list[Piece] | None:
    """None if the format treats these messages differently from the signs."""
    try:
        frame = write([{**m, "content": f"\ue100{i}\ue101"} for i, m in enumerate(messages)])
    except Exception:  # noqa: BLE001 - templates raise all kinds of errors
        return None
    parts = _SLOT.split(frame)
    for said in ([m["content"] for m in messages], [m["content"].strip() for m in messages]):
        pieces = [Piece(kinds[int(p)], said[int(p)]) if i % 2 else Piece(FORMAT, p) for i, p in enumerate(parts)]
        if text_of(pieces) == text:
            return [p for p in pieces if p.text]
    return None


def _by_search(messages, kinds, text) -> list[Piece]:
    pieces, at = [], 0
    for m, kind in zip(messages, kinds):
        said = m["content"].strip()
        start = text.find(said, at) if said else -1
        if start >= 0:
            pieces += [Piece(FORMAT, text[at:start]), Piece(kind, said)]
            at = start + len(said)
    return [p for p in (*pieces, Piece(FORMAT, text[at:])) if p.text]


def _marker_split(tok) -> re.Pattern | None:
    """Finds what the model reads as one marker. Some models also keep names or runs of spaces as one piece."""
    known = {t.content for t in (getattr(tok, "added_tokens_decoder", None) or {}).values()
             if t.content.strip() and (t.special or _MARKER_SHAPE.fullmatch(t.content))}
    return re.compile(f"({'|'.join(map(re.escape, sorted(known, key=len, reverse=True)))})") if known else None


def _with_ends(tok, pieces: list[Piece]) -> list[Piece]:
    """With the markers that some models want before or after any text, and that the text itself doesn't show."""
    plain, full = (list(tok(text_of(pieces), add_special_tokens=on)["input_ids"]) for on in (False, True))
    extra = len(full) - len(plain)
    before = next((n for n in range(extra + 1) if full[n:n + len(plain)] == plain), 0)
    first, last = full[:before], full[before + len(plain):] if extra else []
    return [*(Piece(MARKER, tok.decode([i])) for i in first), *pieces, *(Piece(MARKER, tok.decode([i])) for i in last)]


def hidden_words(pieces: list[Piece]) -> str:
    """Whole sentences the model's format adds without being asked, such as instructions of its own, or ""."""
    found = []
    for p in pieces:
        first, _, rest = p.text.partition("\n")
        text = rest if rest and len(first.split()) == 1 else p.text  # who is speaking stands on a line of its own
        if p.kind == FORMAT and len(text.split()) >= HIDDEN_WORDS:
            found.append(" ".join(text.split()))
    return " ".join(found)


def notes(tok, messages: list[dict], pieces: list[Piece]) -> str:
    """What is worth knowing about this text, in plain words, or ""."""
    out, hidden, split = [], hidden_words(pieces), _marker_split(tok)
    own_format = bool(getattr(tok, "chat_template", None))
    if not own_format:
        out.append("This model came without a chat format of its own, so WeightPad uses a plain one.")
    if hidden and own_format:
        out.append(f"The model's own format added words that nobody typed here: “{hidden}”")
    typed = next((m[0] for said in messages if split and (m := split.search(said["content"]))), None)
    if typed:
        out.append(f"The messages themselves contain {typed}. To the model that is a real marker, so it can take what "
                   "follows for the words of someone else.")
    return " ".join(out)


# ------------------------------------------------------------------------ the formats
def _foreign(tok) -> tuple[str, str, str]:
    return LLAMA2 if "<|im_start|>" in str(getattr(tok, "chat_template", None) or "") else CHATML


def _attempts(tok, instructions: str, question: str):
    """(format, pieces, token numbers) for each format that isn't the same as an earlier one to this model."""
    messages, own = messages_of(instructions, question), bool(getattr(tok, "chat_template", None))
    _name, system, user = _foreign(tok)

    def bare(said):
        return "\n\n".join(m["content"] for m in said)

    def foreign(said):
        return (system.replace("{0}", said[0]["content"]) if len(said) > 1 else "") + user.replace(
            "{1}", said[-1]["content"])

    def ids(text, **kw):
        return list(tok(text, **kw)["input_ids"])

    out = [(RIGHT, look(tok, messages), encode_messages(tok, messages)[0]["input_ids"][0].tolist())]
    for name, write in ((BARE, bare), (NO_START, lambda said: chat_text(tok, said, start=False)), (FOREIGN, foreign)):
        whole = own and name == NO_START  # then the markers at the start are in the text already
        pieces = _cut(tok, write, messages)
        out.append((name, pieces if whole else _with_ends(tok, pieces),
                    ids(text_of(pieces), add_special_tokens=not whole)))
    if own:
        pieces = _cut(tok, lambda said: chat_text(tok, said), messages, markers=False)
        out.append((SPELLED, pieces, ids(text_of(pieces), add_special_tokens=False, split_special_tokens=True)))
    return [a for i, a in enumerate(out) if a[2] and all(a[2] != b[2] for b in out[:i])]


def _checked(store, instructions: str, question: str):
    """_attempts(), or AnalysisError with what to change."""
    if not question.strip():
        raise AnalysisError("Type a question first.")
    attempts = _attempts(store.tokenizer, instructions.strip(), question.strip())
    size = max(len(ids) for _format, _pieces, ids in attempts)
    most = min(LONGEST, config_limit(store.model.config) or LONGEST) - REPLY_TOKENS
    if size > most:
        raise AnalysisError(f"This text is too long: with its markers it can have {size:,} tokens (pieces of words), "
                            f"and up to {most:,} can be used here. Make it shorter and try again.")
    return attempts


def compare_formats(store, instructions: str, question: str, lease=None, progress=None, cancel=None) -> ReceivedResult:
    """Let the open model, with its edits, answer the same question in the right format and in wrong ones.

    When cancel() returns True, what is finished is kept."""
    instructions, question, tok = instructions.strip(), question.strip(), store.tokenizer
    with using(store, lease, "The model is answering in different formats…"):
        attempts = _checked(store, instructions, question)
        result = ReceivedResult(instructions, question, bool(getattr(tok, "chat_template", None)), _foreign(tok)[0])
        stops = encode_messages(tok, messages_of(instructions, question))[1]
        ends, answer, whole = _ends(store), None, 0.0
        try:
            for i, (name, pieces, ids) in enumerate(attempts):
                check_cancel(cancel)
                if progress:
                    progress(i, len(attempts), title(result, name))
                prompt = torch.tensor([ids])
                inputs = {"input_ids": prompt, "attention_mask": torch.ones_like(prompt)}
                reply = go_on(store, inputs, stops if name == RIGHT else [], REPLY_TOKENS, cancel=cancel)[1]
                trial = Trial(name, pieces, len(ids))
                answer = reply if answer is None else answer
                likely = _likelihood(store.model, prompt, answer)
                whole = likely if name == RIGHT else whole
                trial.broken = not math.isfinite(likely)
                if not trial.broken:
                    said = reply[0].tolist()
                    trial.ended = said[-1] in ends or len(said) < REPLY_TOKENS
                    trial.reply = tok.decode(said[:-1] if said[-1] in ends else said, skip_special_tokens=False).strip()
                    trial.side = Side("", drops=[whole - likely])
                result.trials.append(trial)
                if trial.broken and name == RIGHT:
                    break  # there is no right answer to compare with
        except Cancelled:
            result.cancelled = True
        if progress:
            progress(len(attempts), len(attempts), "")
    return result


def estimate_seconds(store, instructions: str, question: str, lease=None, cancel=None) -> float:
    with using(store, lease, "Checking how long the test will take…"):
        attempts = _checked(store, instructions, question)
        one = reply_seconds(store, REPLY_TOKENS, cancel)
        check_cancel(cancel)
        ids = torch.tensor([attempts[0][2]])
        start = time.perf_counter()
        _likelihood(store.model, ids, ids[:, :1].repeat(1, REPLY_TOKENS))
        return len(attempts) * (one + 2 * (time.perf_counter() - start))


# ------------------------------------------------------------------------------ words
def title(result: ReceivedResult, name: str) -> str:
    return {RIGHT: "The right format" if result.own_format else "WeightPad's plain format",
            BARE: "Only your words", NO_START: "No start for the answer",
            FOREIGN: f"Another model's format ({result.foreign})", SPELLED: "Markers as ordinary letters"}[name]


def about(result: ReceivedResult, name: str) -> str:
    return {RIGHT: "What the model is given in WeightPad's chat.",
            BARE: "Everything that says who is speaking is missing.",
            NO_START: "Nothing tells the model that it is its turn now.",
            FOREIGN: "This happens when an app picks the wrong chat format for a model.",
            SPELLED: "The text looks right, but the model reads each marker as a row of letters. This happens when a "
                     "program doesn't turn markers into the model's own pieces."}[name]


def verdict(result: ReceivedResult, trial: Trial) -> str:
    """What this format did to the answer."""
    right = result.trials[0]
    if trial.broken:
        return "The model's numbers run off to NaN or infinity, so there is no answer."
    stop = "It stopped by itself." if trial.ended else f"It was still writing after {REPLY_TOKENS} tokens."
    if trial is right:
        return stop
    same, shown = trial.reply == right.reply, _TYPED.sub("", trial.reply).strip()
    first = "The same answer." if same else "Another answer."
    if not trial.reply:
        first = "No answer."
    elif not same and shown == right.reply:
        first = "The same words, but with a marker in the answer that people would see."
    share = trial.side.share(0)
    if share_text(share) == "0%":
        less = "The right format's answer is just as likely here."
    elif share > 0:
        less = f"Each piece of the right format's answer is on average {share_text(share)} less likely here."
    else:
        less = "The right format's answer is even a little likelier here."
    return f"{first} {stop} {less}"


def finding(result: ReceivedResult) -> str:
    """What the test shows, in plain words."""
    early = " The test was stopped early, so some formats are missing." if result.cancelled else ""
    if not result.trials:
        return early.strip()
    right, *wrong = result.trials
    if right.broken:
        return "The model's numbers run off to NaN or infinity, so there are no answers to compare." + early
    if not wrong:
        return "The model answered in the right format only." + early
    changed = [t for t in wrong if t.broken or t.reply != right.reply]
    if not changed:
        return ("The answer stayed the same in every wrong format. This question doesn't show a difference, but "
                "another one may.") + early
    if len(wrong) == 1:
        text = "The answer changed in the wrong format."
    elif len(changed) == len(wrong):
        text = f"The answer changed in all {len(wrong)} wrong formats."
    else:
        text = f"The answer changed in {len(changed)} of the {len(wrong)} wrong formats."
    endless = sum(not t.ended for t in wrong if not t.broken)
    if right.ended and endless:
        text += (" In " + ("that one" if len(wrong) == 1 else "one of them" if endless == 1 else f"{endless} of them")
                 + f", the model was still writing after {REPLY_TOKENS} tokens instead of stopping by itself.")
    return text + early
