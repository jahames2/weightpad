# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import pytest
import torch
from conftest import snapshot
from test_scoring import tiny

from weightpad import lens
from weightpad.lens import CHAT, TEXT, Guess, LensResult, Rung, encode, estimate_seconds, finding, settled, watch
from weightpad.scoring import PLAIN_MODELS, AnalysisError

PROMPTS = ["The cat sat on the", "2 + 2 =", "Hello", "def f(x):\n    return", "東京は"]


def hooks(store):
    return sum(len(m._forward_hooks) for m in store.model.modules())


def next_token(store, prompt, mode):
    """What the model really says next, written by the same code that writes a chat reply."""
    ids = encode(store, prompt, mode)
    out = store.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=1, do_sample=False,
                               pad_token_id=0)
    return int(out[0, -1])


def up(store, layer):
    return next(n for n in store.names() if f".layers.{layer}.mlp.down_proj" in n)


@pytest.mark.parametrize("model_type", PLAIN_MODELS)
def test_the_last_guess_is_the_real_next_word(model_type):
    s = tiny(model_type)
    s.push({"op": "noise", "targets": [up(s, 1)], "strength": 5.0, "seed": 1})
    before = snapshot(s)
    for mode in (TEXT, CHAT):
        for prompt in PROMPTS:
            last = watch(s, prompt, mode).rungs[-1]
            assert last.edited[0].token == next_token(s, prompt, mode)
            with s.original_weights():
                assert last.original[0].token == next_token(s, prompt, mode)
    assert all(torch.equal(p.data, before[n]) for n, p in s.params.items())
    assert hooks(s) == 0 and s.busy_kind is None


@pytest.mark.parametrize("model_type", PLAIN_MODELS)
def test_an_earlier_guess_is_the_answer_of_a_model_that_ends_there(model_type):
    s = tiny(model_type)
    rungs, ids = watch(s, PROMPTS[0]).rungs, encode(s, PROMPTS[0], TEXT)
    layers = s.model.model.layers
    assert [r.layer for r in rungs] == [0, 1, 2]
    for rung in rungs:
        s.model.model.layers = layers[:rung.layer + 1]  # really without the later ones
        s.model.config.num_hidden_layers = rung.layer + 1
        with torch.no_grad():
            chances = s.model(ids, use_cache=False).logits[0, -1].float().softmax(-1)
        best = rung.original[0]
        assert best.token == int(chances.argmax()) and best.chance == pytest.approx(float(chances.max()), rel=1e-4)
        assert best.chance >= rung.original[1].chance >= rung.original[2].chance


def test_the_two_part_ways_at_the_edited_layer():
    s = tiny("qwen2")
    alone = watch(s, PROMPTS[0])
    assert not alone.compared and alone.parting is None and all(r.edited is None for r in alone.rungs)
    s.push({"op": "scale", "targets": [up(s, 1)], "factor": 1.0})  # an edit that changes no number
    assert not watch(s, PROMPTS[0]).compared
    s.push({"op": "noise", "targets": [up(s, 1)], "strength": 50.0, "seed": 1})
    both = watch(s, PROMPTS[0])
    assert [r.original for r in both.rungs] == [r.original for r in alone.rungs]
    assert both.rungs[0].edited == both.rungs[0].original and both.parting == 1


def test_a_model_that_breaks_halfway():
    s = tiny("qwen2")
    s.push({"op": "fill", "targets": [up(s, 1), up(s, 1).replace("down", "up")], "value": 1e30})
    r = watch(s, PROMPTS[0])
    assert [bool(x.edited) for x in r.rungs] == [True, False, False] and r.parting == 1
    assert "your edited model breaks down" in finding(r)


def test_text_that_does_not_fit():
    s = tiny("qwen2")
    for mode in (TEXT, CHAT):
        with pytest.raises(AnalysisError, match="Type a few words"):
            watch(s, "  \n", mode)
        with pytest.raises(AnalysisError, match="too long"):
            watch(s, "x " * 200, mode)
    assert s.busy_kind is None


def test_other_models_get_a_plain_reason(store):
    with pytest.raises(AnalysisError, match="It works with"):
        watch(tiny("gemma2"), "Hi")
    with pytest.raises(AnalysisError, match="tokenizer"):
        watch(store, "Hi")
    assert lens.unsupported(None)


def test_cancel_and_progress():
    s, seen = tiny("qwen2"), []
    s.push({"op": "fill", "targets": [up(s, 1)], "value": 0.0})
    watch(s, "Hi", progress=lambda *a: seen.append(a))
    assert [d for d, _t, _x in seen] == [1, 2, 3, 4, 5, 6, 6] and {t for _d, t, _x in seen} == {6}
    assert estimate_seconds(s, "Hi") > 0
    before, calls = snapshot(s), []

    def stop():  # while the original numbers are in place
        calls.append(1)
        if len(calls) == 9:
            assert hooks(s) and not torch.equal(s.params[up(s, 1)].data, before[up(s, 1)])
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        watch(s, "Hi", cancel=stop)
    assert hooks(s) == 0 and s.busy_kind is None
    assert all(torch.equal(p.data, before[n]) for n, p in s.params.items())


def test_how_words_are_shown(chat_store):
    tok = chat_store.tokenizer
    after_word, after_sign = lens._namer(chat_store, "the"), lens._namer(chat_store, "2 +")

    def token(text):
        return tok(text, add_special_tokens=False)["input_ids"][0]

    assert after_word(token("he")) == "…he" and after_sign(token("he")) == "he"
    assert after_word(token(" t")) == "t" and after_word(token("A")) == "A" and after_word(token("!")) == "!"
    assert after_word(token("\n")) == lens.NEW_LINE and after_word(token(" ")) == lens.SPACE
    assert after_word(token("é")) == lens.PART and after_word(tok.eos_token_id) == lens.THE_END
    assert after_word(token("\x07")) == lens.UNKNOWN


def test_equally_likely_words_go_the_way_the_model_goes():
    scores = torch.zeros(1, 1, 50)
    scores[0, 0, [7, 30, 41]] = 2.0
    best = lens._best(scores, str)
    assert best[0].token == int(scores.argmax()) and {g.token for g in best} == {7, 30, 41}
    same = lens._best(scores, lambda i: "x" if i in (7, 30) else str(i))
    assert len({g.word for g in same}) == lens.TOP  # a word is told once, however many tokens it has


def rungs(*pairs):
    def guess(word):
        return [Guess(hash(word), word, 0.5)] if word else []

    return LensResult("p", TEXT, [Rung(i, guess(a), None if b is None else guess(b)) for i, (a, b) in enumerate(pairs)])


@pytest.mark.parametrize("result,words", [
    (rungs(("a", None), ("b", None), ("b", None)), "The next word is “b”. It is the best guess from layer 1 on."),
    (rungs(("a", None), ("b", None)), "The next word is “b”. Only the last layer decides that."),
    (rungs(("a", "a"), ("b", "b")), "Both models have the same best guess after every layer, and the next word is “b”."),
    (rungs(("a", "x"), ("b", "b")), "The two first part ways at layer 0, but both end up with “b”."),
    (rungs(("a", "a"), ("b", "(space)")),
     "The two first part ways at layer 1. The original's next word is “b”, your edited model's is (space)."),
    (rungs(("a", "a"), ("", "c")),
     "The two first part ways at layer 1. The original breaks down, and your edited model's next word is “c”."),
    (rungs(("a", "b"), ("", "")), "The numbers run off to NaN or infinity on the way, so there is no next word.")])
def test_finding(result, words):
    assert finding(result) == words


def test_words_that_look_the_same_are_the_same():
    a, b = [Guess(1, "Paris", 0.5)], [Guess(2, "Paris", 0.4)]
    assert lens.same_word(a, b) and not lens.same_word(a, []) and lens.same_word([], [])
    assert not lens.same_word([Guess(1, lens.PART, 0.5)], [Guess(2, lens.PART, 0.5)])
    assert settled(rungs(("b", None), ("b", None))) == 0
