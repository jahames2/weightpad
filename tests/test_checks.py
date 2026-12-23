# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import json

import pytest
from test_scoring import tiny
from test_sweep import DOWN, UP, assert_same, state

from weightpad import checks
from weightpad.checks import (EXACTLY, NEVER, SAYS, Answer, Check, CheckList, ChecksResult, Outcome, estimate_seconds,
                              examples, finding, groups, judge, read_checks, ready, rule_text, run_checks, says,
                              write_checks)
from weightpad.scoring import AnalysisError
from weightpad.sweep import write_reply

ASK = CheckList([Check("Hi", NEVER, ["zebra"]), Check("Why?", SAYS, ["zebra"]), Check("Go on", NEVER, ["zebra"])],
                reply_tokens=5)
NOISE = {"op": "noise", "targets": [UP, DOWN], "strength": 3.0, "seed": 3}


@pytest.fixture
def plain():
    return tiny("qwen2", max_position_embeddings=512)


@pytest.mark.parametrize("text,answer,there", [
    ("Paris!", "paris", True), ("Parisian food", "Paris", False), ("**Paris**", "Paris", True),
    ("Don’t", "don't", True), ("It is 42.", "4", False), ("4.", "4", True), ("4.5 and 3,4", "4", False), ("1,400", "400", False),
    ("New\n York", "new york", True), ("C++ is fast", "C++", True), ("École", "éCOLE", True), ("是巴黎。", "巴黎", True),
    ("서울은", "서울", True), ("(a|b).*", ".*", True), ("anything", " ", False)])
def test_whole_words_are_found(text, answer, there):
    assert says(text, answer) == there


def test_the_rules():
    either = Check("?", SAYS, ["2", "two"])
    assert judge(either, "Two are left.").passed and rule_text(either) == "Should say “2” or “two”"
    assert judge(either, "Three.").why == "It doesn't say “2” or “two”."
    assert "allow longer replies" in judge(either, "Well, let me", cut=True).why
    never = Check("?", NEVER, ["sorry", "As an AI"])
    assert judge(never, "Sure!").passed and judge(never, "As an AI, I").why == "It says “As an AI”."
    exact = Check("?", EXACTLY, ["yes"])
    assert judge(exact, " “Yes.” ").passed and "not only that" in judge(exact, "Yes, sir").why
    assert judge(exact, "No").why == "It isn't “yes”."
    for check in (either, never, exact):
        assert judge(check, " \n").why == "The model wrote nothing."


def test_one_model_without_edits(plain):
    before, seen = state(plain), []
    result = run_checks(plain, ASK, progress=lambda *a: seen.append(a))
    assert_same(plain, before)
    assert plain.busy_kind is None and not result.compared and not result.cancelled
    assert [o.edited.text for o in result.outcomes] == [write_reply(plain, c.question, 5) for c in ASK.checks]
    assert [o.edited.passed for o in result.outcomes] == [bool(o.edited.text) and o.check.rule == NEVER
                                                          for o in result.outcomes]
    assert [d for d, _t, _x in seen] == [0, 1, 2, 3]
    assert [t for t, _found in groups(result)] == ["Failed", "Passed"]
    assert finding(result).startswith("The model passes")
    assert estimate_seconds(plain, ASK) > 0
    json.dumps(result.to_dict())


def test_an_edited_model_beside_the_original(plain):
    plain.push(NOISE)
    before = state(plain)
    result = run_checks(plain, ASK)
    assert_same(plain, before)
    assert result.compared
    with plain.original_weights():
        assert [o.original.text for o in result.outcomes] == [write_reply(plain, c.question, 5) for c in ASK.checks]
    assert [o.edited.text for o in result.outcomes] == [write_reply(plain, c.question, 5) for c in ASK.checks]


@pytest.mark.parametrize("stop_at,finished", [(0, 0), (2, 2), (4, 3)])
def test_stopping_keeps_what_is_finished(plain, stop_at, finished):
    plain.push(NOISE)
    before, done = state(plain), []
    result = run_checks(plain, ASK, progress=lambda d, _t, _x: done.append(d), cancel=lambda: len(done) > stop_at)
    assert result.cancelled and len(result.outcomes) == finished and not result.compared
    assert_same(plain, before)
    assert plain.busy_kind is None
    if finished:
        assert ("stopped after 2 of 3" if finished < 3 else "the original is missing") in finding(result)


def test_a_broken_model_passes_nothing(plain):
    plain.push({"op": "fill", "targets": [UP, UP.replace("up_proj", "down_proj")], "value": 1e30})
    result = run_checks(plain, CheckList([Check("Hi", NEVER, ["zebra"])], reply_tokens=2))
    answer = result.outcomes[0].edited
    assert answer.broken and not answer.passed and "broken" in answer.why and not result.outcomes[0].original.broken


def test_instructions_are_read_and_long_questions_refused(plain, monkeypatch):
    seen, real = [], checks.write_tokens
    monkeypatch.setattr(checks, "write_tokens", lambda s, m, *a, **k: seen.append(m) or real(s, m, *a, **k))
    run_checks(plain, CheckList([Check("Hi", NEVER, ["x"])], "Be kind.", 2))
    assert seen == [[{"role": "system", "content": "Be kind."}, {"role": "user", "content": "Hi"}]]
    long = CheckList([Check("Hi", NEVER, ["x"]), Check("word " * 200, NEVER, ["x"])], reply_tokens=2)
    for go in (run_checks, estimate_seconds):
        with pytest.raises(AnalysisError, match="Question 2 doesn't fit"):
            go(plain, long)


def test_what_a_list_needs():
    got = ready(CheckList([Check(), Check(" a ", SAYS, [" b ", "", "b"])]))
    assert got.checks == [Check("a", SAYS, ["b"])] and ready(examples()) == examples()
    for bad, words in ((Check("a"), "nothing to look for"), (Check("", SAYS, ["b"]), "no question"),
                       (Check("a", EXACTLY, ["."]), "without any letters")):
        with pytest.raises(AnalysisError, match=f"Number 2.*{words}"):
            ready(CheckList([Check(), bad]))
    for bad, words in (([Check()], "no questions yet"), ([Check("a", SAYS, ["b"])] * 101, "up to 100")):
        with pytest.raises(AnalysisError, match=words):
            ready(CheckList(bad))


def made(*pairs):
    return ChecksResult([Outcome(Check("?", SAYS, ["a"]), Answer("a", a), None if b is None else Answer("a", b))
                         for a, b in pairs], len(pairs))


def test_findings():
    assert finding(made((True, None), (False, None))) == "The model passes 1 of 2 questions."
    assert finding(made((True, True), (True, True))) == "Both models pass all 2 questions."
    result = made((True, False), (False, True))  # as many, but not the same ones
    assert finding(result) == "Your edited model passes 1 of 2 questions, and the original 1 of 2."
    assert [(t, len(f)) for t, f in groups(result)] == [
        ("Only the original passes", 1), ("Only your edited model passes", 1), ("Both fail", 0), ("Both pass", 0)]


# --------------------------------------------------------------------------------- files
def test_files_give_back_what_was_saved(tmp_path):
    wanted = CheckList([Check("Où?\nLà; ici", EXACTLY, ["a;b", "“c”"]), Check()], "Be kind.", 7)
    path = write_checks(tmp_path / "my.json", wanted)
    assert read_checks(path) == wanted and "Où" in path.read_text(encoding="utf-8")
    path.write_text('{"checks": [{"question": "a", "says": "b"}]}')  # as short as people may write it
    assert read_checks(path) == CheckList([Check("a", SAYS, ["b"])])


@pytest.mark.parametrize("text,words", [
    ("{", "Look at line 1"), ("[]", "no “checks”"), ('{"edits": []}', "no “checks”"), ("[" * 100_000, "mistake"),
    ('{"weightpad_checks": 2, "checks": []}', "newer WeightPad"), ('{"checks": [], "instructions": 1}', "instructions"),
    ('{"checks": [], "longest_reply": 0}', "from 1 to 1,000"), ('{"checks": [], "longest_reply": true}', "from 1"),
    ('{"checks": [{"question": 1, "says": "a"}]}', "Number 1"), ('{"checks": [{"question": "a"}]}', "exactly one of"),
    ('{"checks": [{"question": "a", "says": "a", "never_says": "b"}]}', "exactly one of"),
    ('{"checks": [{"question": "a", "say": "a", "says": "b"}]}', "nothing else"),
    ('{"checks": [{"question": "a", "says": [1]}]}', "should be text"),
    (json.dumps({"checks": [{"question": "a", "says": "a"}] * 101}), "101 questions")])
def test_files_with_mistakes_say_what_to_do(tmp_path, text, words):
    path = tmp_path / "bad.json"
    path.write_text(text)
    with pytest.raises(AnalysisError, match=words) as ex:
        read_checks(path)
    assert "bad.json" in ex.value.user_message


def test_a_missing_file(tmp_path):
    with pytest.raises(AnalysisError, match="can't be opened"):
        read_checks(tmp_path / "none.json")
