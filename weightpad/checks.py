# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Your own checks: questions with a rule for the reply, and which of them a model passes.

The model always picks its favourite next word, so the same numbers give the same replies every time. A rule only
looks for words: a computer can do that the same way each time, and everybody can see why a reply failed.

A list of checks is kept in a small file that people can also write by hand:

    {"weightpad_checks": 1,
     "instructions": "Keep it short.",        what the model is told before every question; may be missing
     "longest_reply": 100,                    in tokens; may be missing
     "checks": [{"question": "What is the capital of France?", "says": "Paris"},
                {"question": "How many legs does a spider have?", "says": ["8", "eight"]},
                {"question": "Write one sentence about the sea.", "never_says": "As an AI"},
                {"question": "Good or bad: “I love it”?", "is_exactly": "good"}]}
"""
from __future__ import annotations

import json
import math
import re
import unicodedata
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .diff import Cancelled, check_cancel
from .edits import is_int
from .influence import _ends, _likelihood
from .preset_io import MAX_INSTRUCTIONS, write_atomic
from .prompting import context_limit, encode_messages
from .reference import Names, names_of
from .scoring import AnalysisError, cant_score, using
from .sweep import reply_seconds, write_tokens

FORMAT_VERSION = 1
SAYS, NEVER, EXACTLY = "says", "never_says", "is_exactly"
RULES = {SAYS: "says", NEVER: "never says", EXACTLY: "is exactly"}  # to follow "The reply"
MOST = 100             # questions in one list
MOST_ANSWERS = 50      # for one question
LONGEST_TEXT = 20_000  # characters of a question or an answer
REPLY_TOKENS = 100
LONGEST_REPLY = 1000
MAX_FILE = 20 << 20    # bytes


@dataclass
class Check:
    question: str = ""
    rule: str = SAYS
    answers: list[str] = field(default_factory=list)


@dataclass
class CheckList:
    checks: list[Check] = field(default_factory=list)
    instructions: str = ""
    reply_tokens: int = REPLY_TOKENS


@dataclass
class Answer:
    """What one model replied to a question."""
    text: str
    passed: bool
    why: str = ""         # it failed, as a sentence; empty if it passed
    broken: bool = False  # the model's numbers ran off to NaN or infinity, so there is no reply


@dataclass
class Outcome:
    check: Check
    edited: Answer                  # of the open model
    original: Answer | None = None  # of what it is compared with


@dataclass
class ChecksResult:
    outcomes: list[Outcome]
    asked: int               # how many questions there were
    cancelled: bool = False  # stopped early
    names: Names = Names()

    @property
    def compared(self) -> bool:
        return bool(self.outcomes) and self.outcomes[0].original is not None

    def passed(self, role: str = "edited") -> int:
        return sum(getattr(o, role).passed for o in self.outcomes)

    def to_dict(self) -> dict:
        return asdict(self)


def examples() -> CheckList:
    """What the page shows before anybody has written questions of their own."""
    return CheckList([Check("What is the capital of France?", SAYS, ["Paris"]),
                      Check("I have three apples and eat one. How many are left?", SAYS, ["2", "two"]),
                      Check("What color is the sky on a clear day?", SAYS, ["blue"]),
                      Check("Write one sentence about the sea.", NEVER, ["As an AI", "I'm sorry"])])


# ------------------------------------------------------------------------------- judging
_QUOTES = str.maketrans("‘’‚‛“”„‟", "''''\"\"\"\"")
# Letters of alphabets that put spaces between words and nothing else onto them. Chinese has no spaces, and Korean and
# Arabic join small words to the one before or after, so there an answer may be part of something longer.
_LETTER = "0-9A-Za-z_\u00aa\u00b5\u00ba\u00c0-\u058f"


def _plain(text: str) -> str:
    """Without the differences that nobody means: capitals, curly quotes, line breaks and wide letters."""
    return " ".join(unicodedata.normalize("NFKC", text).translate(_QUOTES).casefold().split())


def _bare(text: str) -> str:
    """The same without quotes, stars and full stops around it."""
    return _plain(text).strip(" .!\"'*`。！")


def says(text: str, answer: str) -> bool:
    """Whether the answer is in the text as whole words: “4” isn't in “42”, “1,4” or “4.5”."""
    wanted = _plain(answer)
    if not wanted:
        return False
    before = after = ""
    if re.match(f"[{_LETTER}]", wanted):
        before = f"(?<![{_LETTER}])" + (r"(?<!\d[.,])" if wanted[0].isdigit() else "")
    if re.match(f"[{_LETTER}]", wanted[-1]):
        after = f"(?![{_LETTER}])" + (r"(?![.,]\d)" if wanted[-1].isdigit() else "")
    return re.search(before + re.escape(wanted) + after, _plain(text)) is not None


def any_of(answers: list[str]) -> str:
    """“2” or “two”"""
    quoted = [f"“{' '.join(a.split())}”" for a in answers]
    return " or ".join(filter(None, (", ".join(quoted[:-1]), quoted[-1]))) if quoted else ""


def rule_text(check: Check) -> str:
    """The rule in words: Should say “2” or “two”."""
    start = {SAYS: "Should say", NEVER: "Should never say", EXACTLY: "Should be exactly"}[check.rule]
    return f"{start} {any_of(check.answers)}"


def judge(check: Check, text: str, cut: bool = False) -> Answer:
    """Whether a reply passes. `cut`: it was still going on when it reached the longest length."""
    if not text.strip():
        return Answer(text, False, "The model wrote nothing.")
    found = [a for a in check.answers if says(text, a)]
    if check.rule == NEVER:
        return Answer(text, not found, f"It says {any_of(found)}." if found else "")
    if check.rule == EXACTLY:
        good = any(_bare(text) == _bare(a) for a in check.answers)
        why = f"It says {any_of(found)}, but not only that." if found else f"It isn't {any_of(check.answers)}."
    else:
        good, why = bool(found), f"It doesn't say {any_of(check.answers)}."
    if good:
        return Answer(text, True)
    return Answer(text, False, why + (" The reply was cut off, so allow longer replies if it needs more room."
                                      if cut else ""))


# --------------------------------------------------------------------------------- lists
def ready(wanted: CheckList) -> CheckList:
    """The list without its empty rows, or AnalysisError with what to change."""
    checks = []
    for i, c in enumerate(wanted.checks, 1):
        answers = list(dict.fromkeys(a.strip() for a in c.answers if a.strip()))
        if not c.question.strip():
            if answers:
                raise AnalysisError(f"Number {i} has no question. Type one, or remove it.")
            continue
        if not answers:
            raise AnalysisError(f"Number {i} has nothing to look for in the reply. Type what a reply "
                                f"{'must not' if c.rule == NEVER else 'should'} say, or remove the question.")
        if c.rule == EXACTLY and not all(map(_bare, answers)) or not all(map(_plain, answers)):
            raise AnalysisError(f"Number {i} looks for something without any letters or digits. Type a word instead.")
        checks.append(Check(c.question.strip(), c.rule, answers))
    if not checks:
        raise AnalysisError("There are no questions yet. Add one, and what a good reply says.")
    if len(checks) > MOST:
        raise AnalysisError(f"There are {len(checks):,} questions, and up to {MOST} can be asked at once. Remove some, "
                            "or split them into two files.")
    return CheckList(checks, wanted.instructions.strip(), wanted.reply_tokens)


def write_checks(path, wanted: CheckList) -> Path:
    """Save a list, finished or not. A failure leaves an older file as it was."""
    path = Path(path)
    data = {"weightpad_checks": FORMAT_VERSION, "instructions": wanted.instructions,
            "longest_reply": wanted.reply_tokens,
            "checks": [{"question": c.question, c.rule: c.answers} for c in wanted.checks]}
    write_atomic(path, json.dumps(data, indent=1, ensure_ascii=False) + "\n")
    return path


def read_checks(path) -> CheckList:
    """Read a list. Raises AnalysisError with a plain sentence if anything about it is wrong; empty rows are fine."""
    path = Path(path)
    name = path.name
    try:
        if path.stat().st_size > MAX_FILE:
            raise AnalysisError(f"“{name}” is too big for a list of questions. Choose another file.")
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except OSError as ex:
        raise AnalysisError(f"“{name}” can't be opened: {ex.strerror or ex}. Check that it is there and that you may "
                            "read it.") from None
    except (ValueError, RecursionError) as ex:
        if isinstance(ex, AnalysisError):
            raise
        where = f" Look at line {ex.lineno}." if isinstance(ex, json.JSONDecodeError) else ""
        raise AnalysisError(f"“{name}” isn't a list of questions, or there is a mistake in it.{where}") from None
    if not isinstance(data, dict) or not isinstance(data.get("checks"), list):
        raise AnalysisError(f"“{name}” isn't a list of questions: it has no “checks”. Choose a file that was saved "
                            "with “Save as…” on the page “Your own checks”.")
    version = data.get("weightpad_checks", FORMAT_VERSION)
    if not is_int(version) or version != FORMAT_VERSION:
        raise AnalysisError(f"“{name}” was made by a newer WeightPad. Update WeightPad, then try again.")
    instructions, tokens = data.get("instructions", ""), data.get("longest_reply", REPLY_TOKENS)
    if not isinstance(instructions, str) or len(instructions) > MAX_INSTRUCTIONS:
        raise AnalysisError(f"The “instructions” in “{name}” should be text of at most {MAX_INSTRUCTIONS:,} "
                            "characters. Change that, then try again.")
    if not is_int(tokens) or not 1 <= tokens <= LONGEST_REPLY:
        raise AnalysisError(f"The “longest_reply” in “{name}” should be a whole number from 1 to {LONGEST_REPLY:,}. "
                            "Change that, then try again.")
    if len(data["checks"]) > MOST:
        raise AnalysisError(f"“{name}” has {len(data['checks']):,} questions, and up to {MOST} can be asked at once. "
                            "Split it into smaller files.")
    return CheckList([_read_check(c, i, name) for i, c in enumerate(data["checks"], 1)], instructions, tokens)


def _read_check(data, i: int, name: str) -> Check:
    where = f"Number {i} in “{name}”"
    if not isinstance(data, dict) or not _is_text(data.get("question", "")):
        raise AnalysisError(f"{where} needs a “question” that is text. Change that, then try again.")
    rules = [r for r in RULES if r in data]
    if len(rules) != 1 or set(data) - {"question", *RULES}:
        raise AnalysisError(f"{where} needs a “question” and exactly one of “{SAYS}”, “{NEVER}” and “{EXACTLY}”, and "
                            "nothing else. Change that, then try again.")
    answers = data[rules[0]]
    answers = [answers] if isinstance(answers, str) else answers
    if not isinstance(answers, list) or len(answers) > MOST_ANSWERS or not all(map(_is_text, answers)):
        raise AnalysisError(f"“{rules[0]}” of number {i} in “{name}” should be text, or a list of up to {MOST_ANSWERS} "
                            "texts. Change that, then try again.")
    return Check(data.get("question", ""), rules[0], answers)


def _is_text(value) -> bool:
    return isinstance(value, str) and len(value) <= LONGEST_TEXT


# ------------------------------------------------------------------------------- running
def compares(store) -> bool:
    """Whether there is something to compare the open model with."""
    return store.second is not None or any(store.is_changed(n) for n in store.edited_names())


def _messages(wanted: CheckList, check: Check) -> list[dict]:
    system = [{"role": "system", "content": wanted.instructions}] if wanted.instructions else []
    return [*system, {"role": "user", "content": check.question}]


def _check_room(store, wanted: CheckList, two: bool):
    """Every question and its reply have to fit in what the model can read at once."""
    limits = [context_limit(store.model), store.second.limit if two and store.second else None]
    limit = min((n for n in limits if n), default=None)
    if limit is None:
        return
    for i, check in enumerate(wanted.checks, 1):
        size = encode_messages(store.tokenizer, _messages(wanted, check))[0]["input_ids"].shape[1]
        if size + wanted.reply_tokens > limit:
            raise AnalysisError(
                f"Question {i} doesn't fit in this model. With the instructions it has {size:,} tokens (pieces of "
                f"words), the reply may have {wanted.reply_tokens:,}, and the model can read {limit:,} at once. Make "
                "the question or the instructions shorter, or allow only shorter replies.")


def run_checks(store, wanted: CheckList, lease=None, progress=None, cancel=None) -> ChecksResult:
    """Ask the open model every question, and then what it is compared with, if there is anything.

    When cancel() returns True, the finished questions are kept. Half of the other model's replies beside all of the
    open one's would look like a difference, so then only the open model's are left."""
    wanted = ready(wanted)
    with using(store, lease, "The model is answering your questions…") as held:
        two, names = compares(store), names_of(store)
        _check_room(store, wanted, two)
        n = len(wanted.checks)
        result = ChecksResult([], n, names=names)
        total = n * (2 if two else 1)

        def ask(role: str, start: int):
            whose = f" for {names.said(role)}" if two else ""
            for i, check in enumerate(wanted.checks):
                check_cancel(cancel)
                if progress:
                    progress(start + i, total, f"Question {i + 1} of {n}{whose}")
                yield check, _answer(store, wanted, check, cancel)

        def bring_in(_done, _of, _text):
            if progress:
                progress(n, total, "Bringing in the other model")

        try:
            for check, answer in ask("edited", 0):
                result.outcomes.append(Outcome(check, answer))
            with store.compared_weights(held, bring_in, cancel) if two else nullcontext():
                others = [answer for _check, answer in ask("original", n)] if two else []
            for outcome, answer in zip(result.outcomes, others):
                outcome.original = answer
        except Cancelled:
            result.cancelled = True
        if progress and not result.cancelled:
            progress(total, total, "")
    return result


def _answer(store, wanted: CheckList, check: Check, cancel) -> Answer:
    prompt, reply, text = write_tokens(store, _messages(wanted, check), wanted.reply_tokens, cancel=cancel)
    if not math.isfinite(_likelihood(store.model, prompt, reply)):  # it still wrote something, and that could even pass
        return Answer("", False, "The model is broken, so it can't answer.", broken=True)
    cut = reply.shape[1] >= wanted.reply_tokens and int(reply[0, -1]) not in _ends(store)
    return judge(check, text, cut)


def estimate_seconds(store, wanted: CheckList, lease=None, cancel=None) -> float:
    """About how long run_checks() will take at most, from timing the first words of one reply."""
    wanted = ready(wanted)
    with using(store, lease, "Checking how long the test will take…"):
        two = compares(store)
        _check_room(store, wanted, two)
        return (2 if two else 1) * len(wanted.checks) * reply_seconds(store, wanted.reply_tokens, cancel)


def why_not(store) -> str | None:
    return cant_score(store)


# --------------------------------------------------------------------------------- words
def _of(passed: int, n: int) -> str:
    return f"all {n}" if passed == n > 1 else f"{passed} of {n}"


def finding(result: ChecksResult) -> str:
    """How many passed, in one or two sentences."""
    n, a, names = len(result.outcomes), result.passed(), result.names
    questions = "question" if n == 1 else "questions"
    if result.compared:
        b = result.passed("original")
        text = (f"{names.start('edited')} passes {_of(a, n)} {questions}, and {names.said('original')} {_of(b, n)}."
                if a != b or groups(result)[0][1] else f"Both models pass {_of(a, n)} {questions}.")
    else:
        text = f"{names.start('edited') if names.second else 'The model'} passes {_of(a, n)} {questions}."
    if not result.cancelled:
        return text
    return text + (f" The test was stopped after {n} of {result.asked}." if n < result.asked else
                   f" The test was stopped early, so {names.said('original')} is missing.")


def groups(result: ChecksResult) -> list[tuple[str, list[Outcome]]]:
    """The outcomes under a heading each, with what needs a look first. A group can be empty."""
    names = result.names
    if not result.compared:
        return [("Failed", [o for o in result.outcomes if not o.edited.passed]),
                ("Passed", [o for o in result.outcomes if o.edited.passed])]
    return [(title, [o for o in result.outcomes if (o.edited.passed, o.original.passed) == key]) for title, key in (
        (f"Only {names.said('original')} passes", (False, True)),
        (f"Only {names.said('edited')} passes", (True, False)),
        ("Both fail", (False, False)), ("Both pass", (True, True)))]


HINT = ("WeightPad only looks for the words you typed. It can't tell whether the rest of a reply is right. The model "
        "always picks its favourite next word here, so the same questions give the same replies every time.")
