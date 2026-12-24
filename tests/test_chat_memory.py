# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Speed and limits of replies: what the model still knows from the message before never changes a reply,
long conversations lose their oldest messages instead of crashing, and Stop works while reading."""
import time

import pytest
import torch

from weightpad import chat_worker, prompting
from weightpad.chat_worker import BLOCK, GenWorker, KeptPrompts
from weightpad.prompting import PromptTooLong, context_limit, fit_prompt, model_sampling

from conftest import build_chat_model, build_tokenizer

GREEDY = {"max_tokens": 24, "temperature": 0, "seed": 3, "instructions": "Be brief."}
SAMPLED = {**GREEDY, "temperature": 0.9, "top_p": 0.9, "top_k": 40, "min_p": 0.02, "repetition_penalty": 1.1}
QUESTIONS = ["Tell me about the sea and the wind.", "Why is that?", "And what about the tide, then?"]


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch):
    monkeypatch.setattr(chat_worker.models, "meminfo", lambda: (16 << 30, 8 << 30))


def reply(store, history, settings, kept=None, **kw):
    """(reply, ReplyInfo) to the last message of a history."""
    worker = GenWorker(store, {"edited": history}, False, settings, kept=kept, **kw)
    out, info, errors = [], [], []
    worker.pane_done.connect(lambda _p, text: out.append(text))
    worker.writing.connect(lambda _p, i: info.append(i))
    worker.failed.connect(errors.append)
    worker.run()
    assert not errors, errors
    return out[0], info[0]


def talk(store, settings, kept, between=lambda turn: None):
    history, said = [], []
    for turn, question in enumerate(QUESTIONS):
        between(turn)
        history.append({"role": "user", "content": question})
        out, info = reply(store, history, {**settings, "seed": turn}, kept() if callable(kept) else kept)
        history.append({"role": "assistant", "content": out})
        said.append((out, info.known))
    return said


# ------------------------------------------------------------------ the kept cache
@pytest.mark.parametrize("settings", [GREEDY, SAMPLED], ids=["greedy", "sampled"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.usefixtures("safe_maths")
def test_replies_are_the_same_with_and_without_the_cache(chat_store, settings, dtype):
    chat_store.attach(build_chat_model().to(dtype), build_tokenizer(), "tiny")
    fresh, kept = talk(chat_store, settings, KeptPrompts), talk(chat_store, settings, KeptPrompts())
    assert [text for text, _ in fresh] == [text for text, _ in kept]
    assert [known for _, known in fresh] == [0, 0, 0]
    assert kept[0][1] == 0 and all(known >= BLOCK for _, known in kept[1:])


def test_the_numbers_behind_a_reply_are_bit_identical(chat_store, monkeypatch):
    """Equal texts could be luck; equal probabilities for every next word are not."""
    seen, forward = [], chat_store.model.forward

    def spy(*a, **k):
        out = forward(*a, **k)
        seen.append(out.logits[:, -1].clone())
        return out

    monkeypatch.setattr(chat_store.model, "forward", spy)
    history = [{"role": "user", "content": "x" * 200}, {"role": "assistant", "content": "y" * 90},
               {"role": "user", "content": "z"}]
    kept, runs = KeptPrompts(), []
    reply(chat_store, history[:1], GREEDY, kept)
    for memory in (KeptPrompts(), kept):
        seen.clear()
        _, info = reply(chat_store, history, GREEDY, memory)
        runs.append((info, torch.cat(seen[-info.tokens:])))
    assert runs[0][0].known == 0 and runs[1][0].known >= 3 * BLOCK
    assert torch.equal(runs[0][1], runs[1][1])


def test_an_edit_drops_the_cache(chat_store):
    def edit(turn):
        if turn == 1:
            chat_store.push({"op": "noise", "targets": list(chat_store.params), "strength": 2.0, "seed": 1})
        elif turn == 2:
            chat_store.undo()

    kept = talk(chat_store, GREEDY, KeptPrompts(), edit)
    chat_store.redo(), chat_store.undo()
    assert [known for _, known in kept] == [0, 0, 0]
    chat_store.revert_all()
    assert [t for t, _ in kept] == [t for t, _ in talk(chat_store, GREEDY, KeptPrompts, edit)]


def test_another_model_or_pane_never_uses_it(chat_store):
    history, kept = [{"role": "user", "content": "x" * 200}], KeptPrompts()
    reply(chat_store, history, GREEDY, kept)
    inputs = fit_prompt(chat_store.tokenizer, history, None, 8).inputs
    _, known = kept.read(chat_store, "original", inputs, lambda: False, lambda *_: None)
    assert known == 0
    chat_store.attach(build_chat_model(1), build_tokenizer(), "other")
    assert reply(chat_store, history, GREEDY, kept)[1].known == 0


def test_changed_earlier_message_keeps_only_what_is_before_it(chat_store):
    kept = KeptPrompts()
    first = [{"role": "user", "content": "x" * 150 + "abc" * 30}]
    changed = [{"role": "user", "content": "x" * 150 + "cba" * 30}]
    reply(chat_store, first, SAMPLED, kept)
    out, info = reply(chat_store, changed, SAMPLED, kept)
    assert 0 < info.known <= 220 and info.known % BLOCK == 0
    assert out == reply(chat_store, changed, SAMPLED)[0]


def test_sliding_window_model(chat_store):
    """Its layers forget what is out of the window, so the cache can't be shortened, only continued."""
    from transformers import AutoModelForCausalLM, MistralConfig

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(MistralConfig(
        vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, sliding_window=70))
    chat_store.attach(model, build_tokenizer(), "sliding")
    fresh, kept = talk(chat_store, SAMPLED, KeptPrompts), talk(chat_store, SAMPLED, KeptPrompts())
    assert [t for t, _ in fresh] == [t for t, _ in kept] and kept[2][1] >= BLOCK
    memory = KeptPrompts()
    reply(chat_store, [{"role": "user", "content": "a" * 250}], GREEDY, memory)
    other = [{"role": "user", "content": "a" * 100 + "b" * 150}]
    out, info = reply(chat_store, other, GREEDY, memory)
    assert info.known == 0 and out == reply(chat_store, other, GREEDY)[0]


def test_nothing_is_kept_when_memory_is_short(chat_store, monkeypatch):
    kept, history = KeptPrompts(), [{"role": "user", "content": "x" * 200}]
    reply(chat_store, history, GREEDY, kept)
    assert kept.size_bytes() > 0
    monkeypatch.setattr(chat_worker.models, "meminfo", lambda: (16 << 30, 100 << 20))
    reply(chat_store, history, GREEDY, kept)
    assert kept.size_bytes() == 0


# ------------------------------------------------------------------ stopping
def test_stop_while_reading_a_long_message(qtbot, chat_store, monkeypatch):
    """Each block takes 0.1 s here; the whole message would take 0.7 s."""
    forward, calls = chat_store.model.forward, []

    def slow(*a, **k):
        calls.append(1)
        time.sleep(0.1)
        return forward(*a, **k)

    monkeypatch.setattr(chat_store.model, "forward", slow)
    worker = GenWorker(chat_store, {"edited": [{"role": "user", "content": "x" * 400}]}, False, GREEDY)
    done = []
    worker.reading.connect(lambda *a: worker.stop_flag.set())
    worker.pane_done.connect(lambda *a: done.append(a))
    worker.run()
    assert len(calls) == 1 and not done


# ------------------------------------------------------------------ too long for the model
def conversation(turns, size=60):
    out = [{"role": "system", "content": "Be brief."}]
    for i in range(turns):
        out += [{"role": "user", "content": f"{i} " + "q" * size}, {"role": "assistant", "content": "a" * size}]
    return out + [{"role": "user", "content": "the latest"}]


def test_oldest_messages_are_left_out(chat_store):
    tok, limit = chat_store.tokenizer, context_limit(chat_store.model)
    assert limit == 512
    short = fit_prompt(tok, conversation(1), limit, 50)
    assert short.left_out == 0
    prompt = fit_prompt(tok, conversation(10), limit, 50)
    text = tok.decode(prompt.inputs["input_ids"][0])
    assert 0 < prompt.left_out < 10 and prompt.size <= limit - 50
    assert "Be brief." in text and "the latest" in text
    assert f"{prompt.left_out} q" in text and f"{prompt.left_out - 1} q" not in text
    again = fit_prompt(tok, conversation(10) + [{"role": "assistant", "content": "ok"},
                                                {"role": "user", "content": "more"}], limit, 50, prompt.left_out)
    assert again.left_out == prompt.left_out  # there was room to spare, so the start of the text stays the same


def test_one_message_that_is_too_long(chat_store):
    with pytest.raises(PromptTooLong, match="Make it shorter"):
        fit_prompt(chat_store.tokenizer, [{"role": "user", "content": "x" * 600}], 512, 50)


def test_a_reply_never_goes_past_the_limit(chat_store):
    history = [{"role": "user", "content": "x" * 420}]
    seeds = (reply(chat_store, history, {**SAMPLED, "max_tokens": 4000, "seed": s})[1] for s in range(20))
    info = next(i for i in seeds if i.ending == "full")
    assert info.prompt + info.tokens == info.limit == 512 and info.fullness == 1


# ------------------------------------------------------------------ honest numbers
def test_speed_counts_tokens_and_leaves_out_reading(chat_store, monkeypatch):
    forward = chat_store.model.forward

    def slow(input_ids=None, **k):
        time.sleep(0.15 if input_ids.shape[1] > 1 else 0.01)
        return forward(input_ids=input_ids, **k)

    monkeypatch.setattr(chat_store.model, "forward", slow)
    monkeypatch.setattr(chat_store.model.generation_config, "eos_token_id", None)
    _, info = reply(chat_store, [{"role": "user", "content": "x" * 200}], {**SAMPLED, "max_tokens": 20})
    assert info.tokens == 20 and info.ending == "length"
    assert info.wait >= 0.5              # four blocks of reading
    assert 25 < info.speed < 100         # 19 steps of a little over 10 ms, without the reading
    assert info.speed == pytest.approx(19 / info.writing)


# ------------------------------------------------------------------ values from the model's files
def test_sampling_values_from_the_model(chat_store):
    g = chat_store.model.generation_config
    assert model_sampling(chat_store.model) == prompting.SAMPLING
    g.temperature, g.top_p, g.top_k, g.min_p = 0.2, 0.8, 0, 7.5  # 0 means no limit; 7.5 makes no sense
    assert model_sampling(chat_store.model) == {"temperature": 0.2, "top_p": 0.8, "top_k": 0, "min_p": 0.0,
                                                "repetition_penalty": 1.0}
    assert model_sampling(None) == prompting.SAMPLING and context_limit(None) is None


def test_errors_say_what_to_do(chat_store):
    say = chat_worker.explain_error
    assert "Undo the last edit" in say(RuntimeError("probability tensor contains either `inf`, `nan` or element < 0"))
    assert "health check" in say(RuntimeError("probability tensor contains either `inf`, `nan` or element < 0"), False)
    assert "Close other programs" in say(RuntimeError("DefaultCPUAllocator: can't allocate memory"))
    assert "boom" in say(ValueError("boom")) and "Try again" in say(ValueError("boom"))
