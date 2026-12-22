# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import json

import pytest
from test_scoring import tiny
from test_sweep import DOWN, UP, assert_same, state

from weightpad.blind_test import (FIRST, PROMPTS, SECOND, UNSURE, BlindTest, Round, chance_of, check_prompts,
                                  estimate_seconds, run_blind_test, verdict, why_not)
from weightpad.scoring import AnalysisError
from weightpad.sweep import write_reply

ASK = ["Hi", "Why?", "Tell me more"]


@pytest.fixture
def edited():
    s = tiny("qwen2", max_position_embeddings=512)  # unlike chat_store's, its replies differ after an edit
    s.push({"op": "noise", "targets": [UP, DOWN], "strength": 3.0, "seed": 3})
    s.push({"op": "fill", "targets": [UP], "value": 0.25})
    s.undo()
    return s


def played(*rounds):
    """Rounds given as (right, wrong, unsure or same)."""
    guess = {"right": FIRST, "wrong": SECOND, "unsure": UNSURE, "same": None}
    return BlindTest(0, [Round(str(i), "a", "a" if r == "same" else "b", True, guess[r]) for i, r in enumerate(rounds)])


def test_each_reply_comes_from_the_right_model_and_nothing_changes(edited):
    before, seen = state(edited), []
    test = run_blind_test(edited, ASK, 5, reply_tokens=6, progress=lambda *a: seen.append(a))
    assert_same(edited, before)
    assert edited.busy_kind is None and not test.cancelled
    assert [r.edited for r in test.rounds] == [write_reply(edited, p, 6) for p in ASK]
    with edited.original_weights():
        assert [r.original for r in test.rounds] == [write_reply(edited, p, 6) for p in ASK]
    assert any(not r.same for r in test.rounds)
    assert [d for d, _t, _x in seen] == list(range(7)) and {t for _d, t, _x in seen} == {6}
    assert not any("dited" in text or "riginal" in text for _d, _t, text in seen)  # would be no secret
    json.dumps(test.to_dict())


def test_the_seed_decides_the_order(edited):
    orders = [[r.edited_first for r in run_blind_test(edited, ASK, s, reply_tokens=1).rounds] for s in (1, 1, 2, 3, 4)]
    assert orders[0] == orders[1] and len({tuple(o) for o in orders}) > 1
    r = Round("?", "e", "o", False)
    assert r.replies == ("o", "e")
    r.guess = SECOND
    assert r.right


@pytest.mark.parametrize("stop_at,rounds", [(0, 0), (1, 0), (3, 0), (4, 1), (5, 2)])
def test_stopping_keeps_finished_rounds(edited, stop_at, rounds):
    before, done = state(edited), []
    test = run_blind_test(edited, ASK, 0, reply_tokens=3, progress=lambda d, _t, _x: done.append(d),
                          cancel=lambda: len(done) > stop_at)
    assert test.cancelled and len(test.rounds) == rounds
    assert_same(edited, before)
    assert edited.busy_kind is None


def test_a_failure_with_the_originals_swapped_in_leaves_no_trace(edited, monkeypatch):
    from weightpad import blind_test

    before, real = state(edited), blind_test.write_reply

    def fail(store, *a, **k):
        if store._swapped is not None:
            raise RuntimeError("boom")
        return real(store, *a, **k)

    monkeypatch.setattr(blind_test, "write_reply", fail)
    with pytest.raises(RuntimeError, match="boom"):
        run_blind_test(edited, ASK, 0, reply_tokens=2)
    assert_same(edited, before)
    assert edited.busy_kind is None


def test_needs_a_real_edit(chat_store, store):
    assert "tokenizer" in why_not(store)
    for edit in (None, {"op": "scale", "targets": [UP], "factor": 1.0},
                 {"op": "fill", "targets": [UP], "value": 0.0, "off": True}):
        if edit:
            chat_store.push(edit)
        assert "Change some numbers first" in why_not(chat_store)
        for go in (lambda: run_blind_test(chat_store, ASK, 0), lambda: estimate_seconds(chat_store, ASK)):
            with pytest.raises(AnalysisError, match="Change some numbers"):
                go()
    chat_store.push({"op": "fill", "targets": [UP], "value": 0.0})
    assert why_not(chat_store) is None and estimate_seconds(chat_store, ASK) > 0


def test_prompts():
    assert check_prompts([" a ", "", "b", "a", "c"]) == ["a", "b", "c"]
    assert check_prompts(PROMPTS) == PROMPTS
    for bad in ([], ["a", "a", "a"], list("abcdef")):
        with pytest.raises(AnalysisError, match="3 to 5 different prompts"):
            check_prompts(bad)


def test_the_verdict_claims_no_more_than_it_can():
    assert chance_of(5, 5) == 1 / 32 and chance_of(0, 4) == 1 and chance_of(3, 4) == 5 / 16
    assert "better than guessing: luck" in verdict(played(*["right"] * 5)).text
    v = verdict(played(*["right"] * 4, "unsure"))
    assert (v.right, v.guesses, v.title) == (4, 4, "4 of 4 right") and "isn't proof" in v.text
    assert "no better than guessing" in verdict(played("right", "right", "wrong", "wrong", "right")).text
    assert "every time" in verdict(played("wrong", "wrong", "wrong")).text
    assert "couldn't tell" in verdict(played("unsure", "same")).title
    assert verdict(played("same", "same")).guesses == 0 and "exactly the same" in verdict(played("same")).text


def test_only_rounds_with_a_difference_are_played():
    test = played("same", "right", "wrong")
    test.rounds[2].guess = None
    assert test.to_play() == test.rounds[1:] and test.next_round() is test.rounds[2]
