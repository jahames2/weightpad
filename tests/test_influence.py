# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import math

import pytest
import torch
from conftest import snapshot
from test_scoring import tiny

from weightpad import influence
from weightpad.influence import (INSTRUCTIONS, QUESTION, SENTENCES, WORDS, InfluenceResult, Part, Side, change_text,
                                 estimate_seconds, finding, measure, sentences, share_text, split, without, words)
from weightpad.prompting import encode_messages
from weightpad.scoring import PLAIN_MODELS, AnalysisError
from weightpad.sweep import write_reply, write_tokens

ASK = "Be kind. Say hi.", "Who? Me?"


def big(model_type, **extra):
    if model_type == "gpt2":
        extra = {"n_embd": 32, "n_layer": 2, "n_head": 4, "n_positions": 512}
    return tiny(model_type, max_position_embeddings=512, **extra)


def up(store, layer=1):
    return next(n for n in store.names() if f".layers.{layer}.mlp.down_proj" in n)


def by_hand(store, instructions, question, reply):
    """The definition, with the whole model's own scores in 64 bits, one token of the reply at a time."""
    messages = [{"role": "system", "content": instructions}, {"role": "user", "content": question}]
    ids, total = encode_messages(store.tokenizer, messages)[0]["input_ids"], 0.0
    for token in reply[0].tolist():
        with torch.no_grad():
            total += store.model(ids, use_cache=False).logits[0, -1].double().log_softmax(-1)[token].item()
        ids = torch.cat([ids, torch.tensor([[token]])], dim=1)
    return total / reply.shape[1]


# ------------------------------------------------------------------------------- parts
def cut(function, text):
    return [text[a:b] for a, b in function(text)]


@pytest.mark.parametrize("text,parts", [
    ("Be kind. Keep it short!  Why?", ["Be kind.", "Keep it short!", "Why?"]),
    ("always answer in French. never mention prices", ["always answer in French.", "never mention prices"]),
    ("Use e.g. French. Ask Dr. No. Pay 3.50 now.", ["Use e.g. French.", "Ask Dr. No.", "Pay 3.50 now."]),
    ("Rules:\n1. Be kind.\n  - Never lie\n\n2. Stop.", ["Rules:", "1. Be kind.", "- Never lie", "2. Stop."]),
    ('He said "Go!" Then he left (fast.) Really?!', ['He said "Go!"', "Then he left (fast.)", "Really?!"]),
    ("东京很大。你好吗？好", ["东京很大。", "你好吗？", "好"]),
    ("  \n ", []), ("...", ["..."])])
def test_sentences(text, parts):
    assert cut(sentences, text) == parts


@pytest.mark.parametrize("text,parts", [
    ("Keep it  short.\n2 + 2", ["Keep", "it", "short.", "2", "+", "2"]),
    ("don't stop-me 👍🏽 café", ["don't", "stop-me", "👍🏽", "café"]),
    ("東京 is 大きい。", ["東", "京", "is", "大", "き", "い。"]), ("", [])])
def test_words(text, parts):
    assert cut(words, text) == parts


@pytest.mark.parametrize("text,piece,left", [
    ("A b. C d. E f.", "A b.", "C d. E f."), ("A b. C d. E f.", "C d.", "A b. E f."),
    ("A b. C d. E f.", "E f.", "A b. C d."), ("A b. C d.\nE f.", "C d.", "A b.\nE f."),
    ("A\nB\n    C", "B", "A\n    C"), ("A\n\nB\n\nC", "B", "A\n\nC"), ("A.", "A.", ""), ("東京は", "京", "東は")])
def test_leaving_a_part_out(text, piece, left):
    start = text.index(piece)
    assert without(text, start, start + len(piece)) == left


def test_what_cannot_be_split():
    with pytest.raises(AnalysisError, match="Type a question"):
        split("Be kind.", " \n", SENTENCES)
    with pytest.raises(AnalysisError, match="Choose “Word by word”"):
        split("", "Who are you?", SENTENCES)
    with pytest.raises(AnalysisError, match="longer question"):
        split("", "Hi", WORDS)
    with pytest.raises(AnalysisError, match="151 words.*Choose “Sentence by sentence”"):
        split("", "x " * 151, WORDS)
    with pytest.raises(AnalysisError, match="Make it shorter"):
        split("", "x. " * 151, SENTENCES)
    parts = split("Be kind.", "Who?", SENTENCES)
    assert [(p.where, p.text) for p in parts] == [(INSTRUCTIONS, "Be kind."), (QUESTION, "Who?")]


# --------------------------------------------------------------------------- measuring
@pytest.mark.parametrize("model_type", [*PLAIN_MODELS, "gemma2", "gpt2"])
def test_matches_the_definition_on_every_architecture(model_type):
    s = big(model_type)
    r = measure(s, *ASK)
    assert r.edited is None and not r.cancelled and len(r.original.drops) == 4
    messages = [{"role": "system", "content": ASK[0]}, {"role": "user", "content": ASK[1]}]
    _prompt, reply, text = write_tokens(s, messages, influence.REPLY_TOKENS)
    assert r.original.reply == text
    whole = by_hand(s, *ASK, reply)
    left = [("Say hi.", ASK[1]), ("Be kind.", ASK[1]), (ASK[0], "Me?"), (ASK[0], "Who?")]
    for drop, less in zip(r.original.drops, left):
        assert drop == pytest.approx(whole - by_hand(s, *less, reply), abs=1e-4)


def test_both_models_answer_for_themselves_and_nothing_stays_changed(chat_store):
    s = chat_store
    alone = measure(s, *ASK)
    s.push({"op": "scale", "targets": [up(s)], "factor": 1.0})  # an edit that changes no number
    assert measure(s, *ASK).edited is None
    s.push({"op": "noise", "targets": [up(s)], "strength": 20.0, "seed": 1})
    before, undo = snapshot(s), len(s.edits)
    both = measure(s, *ASK)
    assert both.original == alone.original and both.edited.drops != both.original.drops
    assert [role for role, _side in both.sides] == ["original", "edited"]
    assert all(torch.equal(p.data, before[n]) for n, p in s.params.items())
    assert len(s.edits) == undo and s.busy_kind is None


def test_no_system_message_without_instructions(chat_store, monkeypatch):
    seen, real = [], influence.encode_messages
    monkeypatch.setattr(influence, "encode_messages", lambda tok, m: seen.append(m) or real(tok, m))
    measure(chat_store, " ", ASK[1])
    assert seen and all([m["role"] for m in messages] == ["user"] for messages in seen)
    seen.clear()
    measure(chat_store, "Be kind.", ASK[1])  # leaving out the only instruction leaves an empty message
    assert [m["role"] for m in seen[1]] == ["system", "user"] and seen[1][0]["content"] == ""


def test_a_broken_model(chat_store):
    s = chat_store
    s.push({"op": "fill", "targets": [up(s), up(s).replace("down", "up")], "value": 1e30})
    r = measure(s, *ASK)
    assert r.edited.broken and r.edited.drops == [] and not r.original.broken and len(r.original.drops) == 4
    assert finding(r).startswith("Your edited model breaks down")


def test_text_that_does_not_fit():
    s = tiny("qwen2")
    for run in (measure, estimate_seconds):
        with pytest.raises(AnalysisError, match="too long"):
            run(s, "", "Hello there. " * 12)
    assert s.busy_kind is None


def test_progress_and_estimate(chat_store):
    s, seen = chat_store, []
    s.push({"op": "fill", "targets": [up(s)], "value": 0.0})
    measure(s, *ASK, progress=lambda *a: seen.append(a))
    done = [d for d, _t, _x in seen]
    assert done == sorted(done) and done[0] == 0 and done[-1] == 20 and {t for _d, t, _x in seen} == {20}
    assert "part 2 of 4 with the original model" in " ".join(x for _d, _t, x in seen)
    assert estimate_seconds(s, *ASK) > 0 and s.busy_kind is None


@pytest.mark.parametrize("texts,edited,original,words", [
    ("Writing the answer with your edited", False, False, None),
    ("part 3 of 4 with your edited", True, False, "not every part was tested"),
    ("part 3 of 4 with the original", True, False, "the original model is missing")])
def test_stopping_keeps_what_is_finished(chat_store, texts, edited, original, words):
    s, last = chat_store, [""]
    s.push({"op": "noise", "targets": [up(s)], "strength": 20.0, "seed": 1})
    before = snapshot(s)
    r = measure(s, *ASK, progress=lambda _d, _t, text: last.append(text), cancel=lambda: texts in last[-1])
    assert r.cancelled and bool(r.edited) == edited and bool(r.original) == original
    assert not words or words in finding(r)
    assert all(torch.equal(p.data, before[n]) for n, p in s.params.items()) and s.busy_kind is None


def test_the_text_that_ends_a_reply_is_not_part_of_it(chat_store, monkeypatch):
    s = chat_store
    s.tokenizer.chat_template = None  # then a reply ends where the model writes "\nUser:"
    asked = [{"role": "user", "content": "Hi"}]
    ids = s.tokenizer("ok\nUser:", return_tensors="pt")["input_ids"]
    monkeypatch.setattr(s.model, "generate", lambda input_ids, **_k: torch.cat([input_ids, ids], dim=1))
    prompt, reply, text = write_tokens(s, asked, 20)
    assert text == "ok" == s.tokenizer.decode(reply[0]).strip() and write_reply(s, "Hi", 20) == "ok"
    assert s.tokenizer.decode(prompt[0]).endswith("Assistant:")


# ------------------------------------------------------------------------------- words
@pytest.mark.parametrize("share,label,change", [
    (0.834, "83%", "83% less likely"), (0.999, "over 99%", "over 99% less likely"), (0.001, "0%", "just as likely"),
    (-0.001, "0%", "just as likely"), (-0.14, "−14%", "14% likelier"), (-3.0, "−300%", "300% likelier"),
    (-50.0, "under −999%", "over 999% likelier"), (None, "not tested", "not tested"), (math.nan, "broken", "broken")])
def test_shares_in_words(share, label, change):
    assert share_text(share) == label and change_text(share) == change


def test_a_share_never_overflows():
    side = Side("", drops=[0.0, math.log(2), -1e9, 1e9, math.nan])
    assert side.share(0) == 0 and side.share(1) == pytest.approx(0.5) and side.share(3) == 1
    assert share_text(side.share(2)) == "under −999%" and math.isnan(side.share(4)) and side.share(5) is None


def made_up(original, edited=None, asked=True, **kw):
    """Shares for “Be kind.”, “Say hi.” and the question, which is always what matters most."""
    def side(shares):
        return shares and Side("x", drops=[-math.log(1 - x) for x in (*shares, 0.95)])

    where = INSTRUCTIONS if asked else QUESTION
    parts = [Part(where, 0, 8, "Be kind."), Part(where, 9, 16, "Say hi."), Part(QUESTION, 0, 4, "Who?")]
    return InfluenceResult("Be kind. Say hi." if asked else "", "Who?", SENTENCES, parts if asked else parts[:2],
                           side(original), side(edited), **kw)


@pytest.mark.parametrize("result,words", [
    (made_up((0.5, 0.8)), "Of your instructions, the answer depended most on “Say hi”."),
    (made_up((0.05, -0.5)), "The answer hardly depended on your instructions."),
    (made_up((0.5, 0.2), asked=False), "The answer depended most on “Be kind”."),
    (made_up((0.05, 0.02), asked=False), "The answer hardly depended on any single part of your question."),
    (made_up((0.5, 0.8), (0.5, 0.3)), "The original's answer depended most on “Say hi”. Your edited model's depended "
     "most on “Be kind”. The biggest difference is “Say hi”: 80% in the original, 30% in your edited model."),
    (made_up((0.5, 0.8), (0.5, 0.75)),
     "Of your instructions, both answers depended most on “Say hi”: 80% in the original, 75% in your edited model."),
    (made_up((0.6, 0.8), (0.2, 0.75)),
     "Of your instructions, both answers depended most on “Say hi”: 80% in the original, 75% in your edited model. The "
     "biggest difference is “Be kind”: 60% in the original, 20% in your edited model."),
    (made_up((0.05, 0.0), (0.0, -2.0)), "Neither answer depended much on your instructions."),
    (made_up((0.15, 0.0), (0.0, 0.0)), "The original's answer depended most on “Be kind”. Your edited model's hardly "
     "depended on your instructions.")])
def test_finding(result, words):
    assert finding(result) == words


def test_finding_when_something_is_missing():
    r = made_up((0.5, 0.8), (0.5, 0.8))
    r.original = Side("", broken=True)
    assert finding(r) == ("The original model breaks down, so it has no answer to look at. Your edited model's answer "
                          "depended most on “Say hi”.")
    r.edited = Side("", broken=True)
    assert finding(r).startswith("The numbers of both models run off")
    r.edited = None
    assert finding(r).startswith("The model's numbers run off")
    r = made_up(None, (0.5, 0.8), cancelled=True)
    assert finding(r) == ("Of your instructions, your edited model's answer depended most on “Say hi”. The test was "
                          "stopped early, so the original model is missing.")
