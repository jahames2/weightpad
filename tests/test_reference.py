# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""A second model to compare with: which ones are refused, and that it leaves no trace in the open one."""
import json
import math
import os

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, LlamaConfig, Qwen2Config

from conftest import assert_params_equal, build_chat_model, build_tokenizer, snapshot
from weightpad import model_store, models, reference
from weightpad.chat_worker import GenWorker, KeptPrompts
from weightpad.diff import Cancelled
from weightpad.edits import EditError
from weightpad.lease import StoreBusy
from weightpad.model_store import ModelStore
from weightpad.reference import examine, might_fit, trained_from
from weightpad.scoring import AnalysisError

IDS = torch.tensor([[5, 9, 200, 31, 7, 7, 80]])
UP = "model.layers.1.mlp.up_proj.weight"
SETTINGS = {"max_tokens": 24, "temperature": 0.9, "top_p": 0.95, "top_k": 50, "min_p": 0.0, "repetition_penalty": 1.0,
            "seed": 4, "instructions": "Be brief."}


@pytest.fixture(autouse=True)
def plenty_of_memory(monkeypatch):
    monkeypatch.setattr(models, "meminfo", lambda: (16 << 30, 8 << 30))


def build(kind=Qwen2Config, seed=1, **settings):
    base = {"vocab_size": 264, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 512,
            "tie_word_embeddings": True}
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(kind(**{**base, **settings}))


@pytest.fixture
def save(tmp_path):
    def _save(name, model=None, tokenizer=None):
        folder = tmp_path / name
        (model or build_chat_model(1)).save_pretrained(folder)
        (tokenizer or build_tokenizer()).save_pretrained(folder)
        return folder

    return _save


def change_config(folder, **settings):
    file = folder / "config.json"
    file.write_text(json.dumps({**json.loads(file.read_text()), **settings}))


def change_tables(folder, change):
    file = folder / "model.safetensors"
    tables = load_file(file)
    change(tables)
    save_file(tables, file, {"format": "pt"})


def alone(folder):
    s = ModelStore()
    s.load(str(folder))
    for p in s.params.values():  # on some processors the last digit of a result depends on where in memory the numbers
        p.data = p.data.clone()  # lie. Straight from the file they can lie anywhere, a copy always lies the same way.
    return s


def answers(store, compare, question="Tell me about the sea.", kept=None):
    history = [{"role": "system", "content": ""}, {"role": "user", "content": question}]
    worker = GenWorker(store, {"edited": history, "original": history}, compare, SETTINGS, kept=kept)
    out, errors = {}, []
    worker.pane_done.connect(lambda pane, text: out.__setitem__(pane, text))
    worker.failed.connect(errors.append)
    worker.run()
    return out, errors


def edit(store):
    store.push({"op": "noise", "targets": [UP], "strength": 1.0, "seed": 1})
    store.push({"op": "cells", "tensor": UP, "mode": "set", "value": 3.0, "ranges": [[0, 2, 0, 2]]})


# --------------------------------------------------------------------------- the swap
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_it_calculates_exactly_like_the_second_model_by_itself(chat_store, save, dtype):
    folder = save("b", build_chat_model(1).to(dtype))
    edit(chat_store)
    before, originals = snapshot(chat_store), chat_store.originals[UP].clone()
    chat_store.set_second(examine(chat_store, str(folder)))
    with chat_store.second_weights():
        assert torch.equal(chat_store.model(IDS).logits, alone(folder).model(IDS).logits)
        assert torch.equal(chat_store.as_2d(UP), before[UP]) and torch.equal(chat_store.original_2d(UP), originals)
        assert chat_store.is_changed(UP)
        with pytest.raises(StoreBusy):
            chat_store.check_can_save()
        with pytest.raises(StoreBusy):
            chat_store.undo()
    assert_params_equal(chat_store, before)
    chat_store.undo()
    chat_store.undo()
    assert_params_equal(chat_store, dict(build_chat_model(0).named_parameters()))


def test_same_reply_as_the_second_model_by_itself(chat_store, save):
    folder = save("b")
    chat_store.set_second(examine(chat_store, str(folder)))
    assert chat_store.second.same_format
    both, errors = answers(chat_store, True)
    assert not errors and both["original"] == answers(alone(folder), False)[0]["edited"] != both["edited"]
    assert both["edited"] == answers(chat_store, False)[0]["edited"]


def test_its_own_way_to_end_a_reply_and_its_own_limit(chat_store, save):
    second = build_chat_model(1)
    second.generation_config.eos_token_id = [11, 12]
    folder = save("b", second)
    change_config(folder, max_position_embeddings=256)
    mine = chat_store.model.generation_config
    chat_store.set_second(examine(chat_store, str(folder)))
    assert chat_store.second.limit == 256
    assert chat_store.second.generation.to_dict() == alone(folder).model.generation_config.to_dict()
    with chat_store.second_weights():
        assert chat_store.model.generation_config.eos_token_id == [11, 12]
    assert chat_store.model.generation_config is mine


def test_another_chat_format_is_noticed_and_both_ways_to_end_count(chat_store, save):
    tok, second = build_tokenizer(), build_chat_model(1)
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    second.generation_config.eos_token_id = 11
    chat_store.model.generation_config.eos_token_id = 12
    found = examine(chat_store, str(save("b", second, tok)))
    assert not found.same_format and found.generation.eos_token_id == [11, 12]


def test_a_model_compared_with_itself_gives_the_same_reply(chat_store, save):
    chat_store.set_second(examine(chat_store, str(save("same", build_chat_model(0)))))
    both, errors = answers(chat_store, True)
    assert not errors and both["edited"] == both["original"]


@pytest.mark.parametrize("stop_at", [0, 1, 7])
def test_stopping_half_way_leaves_every_number_as_it_was(chat_store, save, stop_at):
    edit(chat_store)
    before, seen = snapshot(chat_store), []
    chat_store.set_second(examine(chat_store, str(save("b"))))
    with pytest.raises(Cancelled):
        with chat_store.second_weights(progress=lambda *a: seen.append(a), cancel=lambda: len(seen) >= stop_at):
            pytest.fail("it wasn't stopped")
    assert_params_equal(chat_store, before)
    chat_store.check_can_save()


def test_an_error_half_way_leaves_every_number_as_it_was(chat_store, save):
    edit(chat_store)
    before = snapshot(chat_store)
    chat_store.set_second(examine(chat_store, str(save("b"))))
    generation = chat_store.model.generation_config

    def fail(done, _total, _text):
        if done == 5:
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"), chat_store.second_weights(progress=fail):
        pytest.fail("it went on")
    with pytest.raises(RuntimeError, match="later"), chat_store.second_weights():
        raise RuntimeError("later")
    assert_params_equal(chat_store, before)
    assert chat_store.model.generation_config is generation


def test_what_the_model_remembers_belongs_to_one_second_model(chat_store, save):
    """The same long question to one second model and then another: nothing of the first may be used."""
    question, kept = "Tell me about the sea and the wind. " * 6, KeptPrompts()
    a, b = (examine(chat_store, str(save(name, build_chat_model(seed)))) for name, seed in (("a", 1), ("b", 2)))
    chat_store.set_second(a)
    answers(chat_store, True, question, kept)
    chat_store.set_second(b)
    assert answers(chat_store, True, question, kept) == answers(chat_store, True, question)


def test_closing_the_model_or_opening_another_ends_the_comparison(chat_store, save):
    second = examine(chat_store, str(save("b")))
    chat_store.set_second(second)
    chat_store.attach(build_chat_model(), build_tokenizer(), "again")
    assert chat_store.second is None
    chat_store.set_second(second)
    chat_store.unload()
    assert chat_store.second is None


def test_without_a_second_model_it_is_the_original(chat_store):
    original = snapshot(chat_store)
    edit(chat_store)
    with chat_store.compared_weights():
        assert_params_equal(chat_store, original)
    with pytest.raises(EditError, match="Choose one first"), chat_store.second_weights():
        pass


# ------------------------------------------------------------------ one table for two jobs
def test_open_model_with_two_tables_and_a_second_one_with_one(save):
    s = ModelStore()
    s.attach(build(tie_word_embeddings=False), build_tokenizer(), "two")
    folder = save("one", build_chat_model(2))
    s.set_second(examine(s, str(folder)))
    before = snapshot(s)
    with s.second_weights():
        assert torch.equal(s.model(IDS).logits, alone(folder).model(IDS).logits)
    assert_params_equal(s, before)


def test_open_model_with_one_table_and_a_second_one_with_two(chat_store, save):
    folder = save("two", build(tie_word_embeddings=False))
    with pytest.raises(AnalysisError, match="open “two” instead"):
        examine(chat_store, str(folder))
    change_tables(folder, lambda t: t.update({"lm_head.weight": t["model.embed_tokens.weight"].clone()}))
    chat_store.set_second(examine(chat_store, str(folder)))  # two copies of the same numbers
    with chat_store.second_weights():
        assert torch.equal(chat_store.model(IDS).logits, alone(folder).model(IDS).logits)


# --------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("model, why", [
    (dict(num_hidden_layers=3), "has 3 layers, and “tiny-chat” has 2"),
    (dict(hidden_size=64), "64 numbers per word piece"),
    (dict(vocab_size=300), "300 word pieces"),
    (dict(intermediate_size=96), "“intermediate_size” isn't the same"),
    (dict(num_key_value_heads=4), "“num_key_value_heads” isn't the same"),
    (dict(rms_norm_eps=1e-5), "“rms_norm_eps” isn't the same"),
    (dict(kind=LlamaConfig), r"another kind of model \(llama\)"),
])
def test_a_model_that_is_built_differently_is_refused(chat_store, save, model, why):
    with pytest.raises(AnalysisError, match=why) as error:
        examine(chat_store, str(save("b", build(**model))))
    assert "Choose the model that “tiny-chat” was trained from" in error.value.user_message


def test_settings_that_change_nothing_are_no_obstacle(chat_store, save):
    folder = save("b")
    config = json.loads((folder / "config.json").read_text())
    theta = config.pop("rope_parameters")["rope_theta"]
    (folder / "config.json").write_text(json.dumps(config))
    change_config(folder, rope_theta=theta, use_cache=False, attention_dropout=0.1, max_window_layers=1,
                  unsloth_fixed=1, max_position_embeddings=1024, rms_norm_eps=float(torch.tensor(1e-6)))
    examine(chat_store, str(folder))
    change_config(folder, rope_theta=theta * 2)
    with pytest.raises(AnalysisError, match="rope_parameters"):
        examine(chat_store, str(folder))


def test_other_words_are_refused(chat_store, save):
    tok = build_tokenizer()
    tok.add_tokens(["extra"])
    with pytest.raises(AnalysisError, match="different word pieces"):
        examine(chat_store, str(save("b", tokenizer=tok)))


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_broken_numbers_are_refused(chat_store, save, bad):
    folder = save("b")
    change_tables(folder, lambda t: t[UP].view(-1).__setitem__(3, bad))
    with pytest.raises(AnalysisError, match="Model health check"):
        examine(chat_store, str(folder))


def test_packed_and_incomplete_models_are_refused(chat_store, save, tmp_path):
    folder = save("b")
    change_tables(folder, lambda t: t.pop(UP))
    with pytest.raises(AnalysisError, match="may be incomplete"):
        examine(chat_store, str(folder))
    change_config(folder, quantization_config={"quant_method": "bitsandbytes", "load_in_4bit": True})
    with pytest.raises(AnalysisError, match="quantized"):
        examine(chat_store, str(folder))
    lora = tmp_path / "lora"
    lora.mkdir()
    (lora / "adapter_config.json").write_text("{}")
    with pytest.raises(AnalysisError, match="Merge it"):
        examine(chat_store, str(lora))
    (tmp_path / "model.gguf").write_bytes(b"GGUF")
    for where in (tmp_path / "model.gguf", tmp_path):
        with pytest.raises(AnalysisError, match="with .safetensors files"):
            examine(chat_store, str(where))
    for where, why in ((str(tmp_path / "gone"), "isn't there any more"), ("maker/model", "Models window")):
        with pytest.raises(AnalysisError, match=why):
            examine(chat_store, where)


def test_a_file_stands_for_its_folder(chat_store, save):
    found = examine(chat_store, str(save("b") / "model.safetensors"))
    assert found.name == "b"


def test_too_little_memory_is_noticed_before_anything_is_read(chat_store, save, monkeypatch):
    folder = str(save("b"))
    second = examine(chat_store, folder)
    monkeypatch.setattr(models, "meminfo", lambda: (16 << 30, model_store.SPARE_MEMORY))
    monkeypatch.setattr(reference, "open_files", lambda _where: pytest.fail("it was read"))
    for use in (lambda: examine(chat_store, folder), lambda: answers(chat_store, True)):
        chat_store.set_second(second)
        try:
            why = use()[1][0]
        except EditError as ex:
            why = ex.user_message
        assert "Close other programs" in why and "is free" in why


@pytest.mark.parametrize("change", ["gone", "replaced"])
def test_files_that_changed_since(chat_store, save, change):
    folder = save("b")
    chat_store.set_second(examine(chat_store, str(folder)))
    before, file = snapshot(chat_store), folder / "model.safetensors"
    if change == "gone":
        file.unlink()
    else:
        os.utime(file, ns=(1, 1))
    out, errors = answers(chat_store, True)
    assert "edited" in out and "original" not in out
    assert "Choose it again" in errors[0]
    assert_params_equal(chat_store, before)


def test_kinds_of_models_that_cant_be_compared(store, save):
    assert "tokenizer" in reference.cant_compare(store)
    store.model.config.model_type = "gemma"
    with pytest.raises(AnalysisError, match="can't be compared with a second one yet"):
        examine(store, "anything")
    assert reference.cant_compare(ModelStore()) == "Open a model first."


# --------------------------------------------------------------------------- what to offer
def test_which_models_are_offered(chat_store, save):
    assert might_fit(chat_store, str(save("b")))
    assert not might_fit(chat_store, str(save("c", build(num_hidden_layers=3))))
    assert not might_fit(chat_store, "maker/model") and not might_fit(chat_store, "not a model")


def test_what_the_open_model_says_it_was_made_from(save):
    folder = save("b")
    s = alone(folder)
    assert trained_from(s) is None
    for name, found in (("maker/base", "maker/base"), ("/home/me/base", None), (3, None)):
        change_config(folder, _name_or_path=name)
        assert trained_from(s) == found
