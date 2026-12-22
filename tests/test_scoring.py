# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import json
import math

import pytest
import torch
from conftest import build_tokenizer

from weightpad import scoring
from weightpad.diff import Cancelled
from weightpad.lease import StoreBusy
from weightpad.model_store import ModelStore
from weightpad.scoring import AnalysisError, encode_passages, perplexity, score_prompts, score_texts, text_hash

TEXTS = ["The cat sat on the mat and looked at the bird.", "Rain fell all day."]


def tiny(model_type, **extra):
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.for_model(model_type, **{**dict(
        vocab_size=264, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=128, pad_token_id=0, bos_token_id=1,
        eos_token_id=2), **extra})
    torch.manual_seed(0)
    s = ModelStore()
    s.attach(AutoModelForCausalLM.from_config(cfg), build_tokenizer(), model_type)
    return s


def by_hand(store, passages):
    """The definition, with the model's own logits in 64 bits."""
    total = count = 0
    for ids in passages:
        with torch.no_grad():
            logp = store.model(torch.tensor([ids])).logits[0].double().log_softmax(-1)
        for i, right in enumerate(ids[1:]):
            total -= logp[i, right].item()
            count += 1
    return total / count, count


@pytest.mark.parametrize("model_type", [*scoring.PLAIN_MODELS, "gemma2", "granite", "gpt2"])
def test_matches_the_definition_on_every_architecture(model_type):
    extra = {"granite": {"logits_scaling": 4.0, "residual_multiplier": 0.5}, "gemma2": {"final_logit_softcapping": 5.0},
             "gpt2": {"n_embd": 32, "n_layer": 2, "n_head": 4, "n_positions": 128}}.get(model_type, {})
    s = tiny(model_type, **extra)
    assert scoring.is_plain(s.model) == (model_type in scoring.PLAIN_MODELS)
    score = perplexity(s, TEXTS)
    loss, count = by_hand(s, encode_passages(s, TEXTS))
    assert score.tokens == count
    assert score.loss == pytest.approx(loss, rel=1e-6)
    assert score.perplexity == pytest.approx(math.exp(loss), rel=1e-5)


def test_the_head_only_ever_sees_small_slices(chat_store):
    seen = []
    hook = chat_store.model.lm_head.register_forward_hook(lambda _m, _i, out: seen.append(out.shape[-2]))
    score = perplexity(chat_store, TEXTS)
    hook.remove()
    assert sum(seen) == score.tokens and max(seen) <= scoring.HEAD_SLICE


def test_text_set():
    texts, prompts = score_texts(), score_prompts()
    assert len(texts) == len(set(texts)) == 12 and len(prompts) == 3
    assert all(28 <= len(t.split()) <= 42 for t in texts)
    texts.clear()
    assert len(score_texts()) == 12  # callers get their own list
    assert text_hash(["a", "b"]) != text_hash(["ab"]) != text_hash(["b", "a"])


def test_default_texts_and_json(chat_store):
    score = perplexity(chat_store)
    assert score.text_hash == text_hash(score_texts()) and not score.broken
    assert 200 < score.perplexity < 400  # a random model is about as unsure as its vocabulary is large
    json.dumps(score.to_dict(), allow_nan=False)


def test_beginning_piece_is_added_only_when_there_is_one(chat_store):
    tok = chat_store.tokenizer
    assert tok.bos_token_id is None
    plain = encode_passages(chat_store, ["cat"])
    assert plain == [tok("cat")["input_ids"]]
    tok.bos_token = "<|im_start|>"
    assert encode_passages(chat_store, ["cat"]) == [[tok.bos_token_id, *plain[0]]]
    assert perplexity(chat_store, ["c"]).tokens == 1  # even one piece can be scored now
    tok.add_special_tokens({"bos_token": "<another one>"})
    tok.add_tokens([f"<{i}>" for i in range(9)])
    tok.bos_token = "<8>"  # the model has no numbers for this piece
    assert encode_passages(chat_store, ["cat"]) == plain


def test_short_texts(chat_store):
    assert perplexity(chat_store, ["x", "", "yes"]).tokens == 2
    for texts in ([], [""], ["x"]):
        with pytest.raises(AnalysisError, match="too short"):
            perplexity(chat_store, texts)
    assert chat_store.busy_kind is None


def test_long_texts_are_cut_at_the_context_limit(monkeypatch):
    s = tiny("gpt2", n_embd=32, n_layer=1, n_head=4, max_position_embeddings=10)
    ids = s.tokenizer("abcdefghijklmnopqrstuvwxyz")["input_ids"]
    parts = encode_passages(s, ["abcdefghijklmnopqrstuvwxyz"])
    assert max(map(len, parts)) == 10
    assert [i for p in parts for i in p[1:]] == ids[1:]  # every piece but the first is scored, once
    assert perplexity(s, ["abcdefghijklmnopqrstuvwxyz"]).tokens == 25
    monkeypatch.setattr(scoring, "MAX_PIECES", 5)
    assert max(map(len, encode_passages(s, ["abcdefghijklmnopqrstuvwxyz"]))) == 5


def test_broken_model(chat_store, monkeypatch):
    name = "model.norm.weight"  # the guesses overflow
    chat_store.push({"op": "fill", "targets": [name], "value": 3e38})
    score = perplexity(chat_store, TEXTS)
    assert score.broken and score.perplexity is None and score.loss is None
    json.dumps(score.to_dict(), allow_nan=False)
    assert not perplexity(chat_store, TEXTS, original=True).broken
    monkeypatch.setattr(scoring, "_mean_loss", lambda *_a: (800.0, 3))  # e to the 800 is too big for a number
    score = perplexity(chat_store, TEXTS)
    assert score.broken and score.perplexity is None and score.loss == 800.0


def test_original(chat_store):
    before = perplexity(chat_store, TEXTS)
    chat_store.push({"op": "noise", "targets": ["model.embed_tokens.weight"], "strength": 1.0, "seed": 1})
    edited = {n: p.data.clone() for n, p in chat_store.params.items()}
    original = perplexity(chat_store, TEXTS, original=True)
    assert original.loss == before.loss and original.original
    assert perplexity(chat_store, TEXTS).loss != before.loss
    assert all(torch.equal(p.data, edited[n]) for n, p in chat_store.params.items())


def test_lease_progress_and_cancel(chat_store):
    seen = []
    with chat_store.acquire("analysis", "Testing") as lease:
        with pytest.raises(StoreBusy):
            perplexity(chat_store, TEXTS)
        perplexity(chat_store, TEXTS, lease=lease, progress=lambda *a: seen.append(a[:2]))
        assert chat_store.busy_kind == "analysis"  # the caller's lease is left alone
    assert seen == [(0, 2), (1, 2), (2, 2)]
    with pytest.raises(Cancelled):
        perplexity(chat_store, TEXTS, original=True, cancel=lambda: True)
    assert chat_store.busy_kind is None
    chat_store.check_not_swapped()
    with chat_store.original_weights(), pytest.raises(StoreBusy):
        perplexity(chat_store, TEXTS)
    assert chat_store.busy_kind is None


def test_without_model_or_tokenizer(store):
    with pytest.raises(AnalysisError, match="tokenizer"):
        perplexity(store)
    with pytest.raises(AnalysisError, match="Open a model"):
        perplexity(ModelStore())


def test_changes_in_words():
    words = [scoring.confusion_change(r) for r in (None, 0.0, 0.004, 0.1, -0.1, math.log(3.72), math.log(60.3), 900.0)]
    assert words == ["breaks down completely", "is just as sure as before", "is just as sure as before",
                     "is 11% more confused", "is 10% less confused", "is 3.7 times as confused",
                     "is 60 times as confused", "is more than 1,000 times as confused"]


def test_a_measurement_says_what_it_is_doing(chat_store):
    """Without a reason the rest of the app takes the model for free."""
    seen = []
    perplexity(chat_store, ["Hello there, how are you?"], progress=lambda *_: seen.append(chat_store.busy_reason))
    assert seen and all(seen) and chat_store.busy_reason is None
