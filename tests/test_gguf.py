# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What is written to a .gguf file is what comes back when it is opened."""
import os

import pytest
import torch

from conftest import build_tokenizer
from weightpad import gguf_export
from weightpad.gguf_export import export_gguf, unsupported_reason
from weightpad.lease import StoreBusy
from weightpad.model_store import ModelStore
from weightpad.saving import save_folder


def llama_store(monkeypatch, **config):
    from transformers import AutoModelForCausalLM, LlamaConfig

    monkeypatch.setitem(gguf_export.BPE_PRE, ("llama", 264), "smollm")
    torch.manual_seed(0)
    s = ModelStore()
    s.attach(AutoModelForCausalLM.from_config(LlamaConfig(
        vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True, **config)), build_tokenizer(), "l")
    return s


def reopen(path):
    s = ModelStore()
    s.load(str(path))
    return s


@pytest.mark.parametrize("value", [65520.0, 1e30, -70000.0])
def test_numbers_too_big_for_half_precision_survive(chat_store, tmp_path, value):
    import gguf

    big = next(n for n in chat_store.params if "layers.0.mlp.up_proj" in n)
    chat_store.push({"op": "cells", "tensor": big, "mode": "set", "value": value, "ranges": [[1, 2, 3, 4]]})
    back = reopen(export_gguf(chat_store, tmp_path / "m.gguf"))
    assert set(back.params) == set(chat_store.params)
    assert torch.equal(back.params[big].data, chat_store.params[big].data)
    for n, p in chat_store.params.items():
        assert back.params[n].data.isfinite().all()
        assert torch.allclose(back.params[n].data, p.data, rtol=1e-3, atol=1e-6), n
    full = [t.name for t in gguf.GGUFReader(tmp_path / "m.gguf").tensors
            if t.tensor_type == gguf.GGMLQuantizationType.F32 and len(t.shape) > 1]
    assert full == ["blk.0.ffn_up.weight"]  # only the one that needs it


def test_largest_half_precision_number_stays_half(chat_store, tmp_path):
    big = next(n for n in chat_store.params if "layers.0.mlp.up_proj" in n)
    chat_store.push({"op": "fill", "targets": [big], "value": 65504.0})
    assert (reopen(export_gguf(chat_store, tmp_path / "m.gguf")).params[big].data == 65504).all()


def test_llama_round_trip(monkeypatch, tmp_path):
    s = llama_store(monkeypatch)
    back = reopen(export_gguf(s, tmp_path / "m.gguf", full_precision=True))
    assert set(back.params) == set(s.params)
    for n, p in s.params.items():
        assert torch.equal(back.params[n].data, p.data), n


@pytest.mark.parametrize("config", [{"attention_bias": True}, {"mlp_bias": True}])
def test_llama_with_biases_is_refused(monkeypatch, tmp_path, config):
    s = llama_store(monkeypatch, **config)
    assert "bias" in unsupported_reason(s) and "folder" in unsupported_reason(s)
    with pytest.raises(ValueError, match="bias"):
        export_gguf(s, tmp_path / "m.gguf")
    assert not list(tmp_path.iterdir())


def test_something_else_with_that_name_is_not_replaced(chat_store, tmp_path):
    path = tmp_path / "m.gguf"
    path.write_text("dear diary")
    with pytest.raises(ValueError, match="isn't a .gguf model"):
        export_gguf(chat_store, path)
    assert path.read_text() == "dear diary"
    path.unlink()
    export_gguf(chat_store, path)
    export_gguf(chat_store, path)  # replacing an older model is fine
    assert [p.name for p in tmp_path.iterdir()] == ["m.gguf"]


def test_original_numbers_are_never_saved_by_mistake(chat_store, tmp_path):
    with chat_store.original_weights():
        with pytest.raises(StoreBusy, match="comparison"):
            export_gguf(chat_store, tmp_path / "m.gguf")
    assert not list(tmp_path.iterdir())


# --------------------------------------------------------------------- the file on the way
def test_a_link_in_the_way_is_never_written_through(chat_store, tmp_path):
    diary = tmp_path / "diary.txt"
    diary.write_text("dear diary")
    (tmp_path / ".m.gguf.partial").symlink_to(diary)
    export_gguf(chat_store, tmp_path / "m.gguf")
    assert diary.read_text() == "dear diary"
    assert sorted(os.listdir(tmp_path)) == [".m.gguf.partial", "diary.txt", "m.gguf"]
    assert (tmp_path / ".m.gguf.partial").is_symlink() and not (tmp_path / "m.gguf").is_symlink()


def test_somebody_elses_file_in_the_way_is_left_alone(chat_store, tmp_path):
    (tmp_path / ".m.gguf.partial").write_text("dear diary")
    export_gguf(chat_store, tmp_path / "m.gguf")
    assert (tmp_path / ".m.gguf.partial").read_text() == "dear diary"


def test_leftover_of_a_killed_save_is_removed(chat_store, tmp_path):
    (tmp_path / ".m.gguf.partial").write_bytes(b"GGUF\x03half")
    (tmp_path / ".m.gguf.partial2").write_bytes(b"")
    export_gguf(chat_store, tmp_path / "m.gguf")
    assert os.listdir(tmp_path) == ["m.gguf"]


@pytest.mark.parametrize("broken", ["write_header_to_file", "write_tensors_to_file"])
def test_failure_leaves_nothing_behind(chat_store, tmp_path, monkeypatch, broken):
    import gguf

    export_gguf(chat_store, tmp_path / "m.gguf")
    before = (tmp_path / "m.gguf").read_bytes()

    def full(*_a, **_k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(gguf.GGUFWriter, broken, full)
    with pytest.raises(OSError, match="No space"):
        export_gguf(chat_store, tmp_path / "m.gguf")
    assert os.listdir(tmp_path) == ["m.gguf"] and (tmp_path / "m.gguf").read_bytes() == before


# ------------------------------------------------------------------- how the model answers
def replies(store):
    """What the model answers with its own settings, always picking its favourite."""
    from transformers import GenerationConfig

    own = store.model.generation_config
    config = GenerationConfig(do_sample=False, max_new_tokens=60, repetition_penalty=own.repetition_penalty or 1.0,
                              eos_token_id=own.eos_token_id, pad_token_id=0)
    ids = store.tokenizer("Hello there", return_tensors="pt")["input_ids"]
    return store.model.generate(ids, attention_mask=torch.ones_like(ids), generation_config=config)[0].tolist()


def test_generation_settings_survive(chat_store, tmp_path):
    from weightpad.prompting import suggested_sampling

    plain = replies(chat_store)
    own = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.7}
    chat_store.model.generation_config.update(**own)
    penalised = replies(chat_store)
    stop = penalised[-5]
    chat_store.model.generation_config.eos_token_id = [chat_store.tokenizer.eos_token_id, stop]
    said = replies(chat_store)
    assert plain != penalised and len(said) < len(penalised)  # both the penalty and the stop tokens matter here

    back = reopen(export_gguf(chat_store, tmp_path / "m.gguf", full_precision=True))
    assert suggested_sampling(back.model) == own
    assert back.model.generation_config.eos_token_id == [chat_store.tokenizer.eos_token_id, stop]
    assert replies(back) == said


def test_model_opened_from_gguf_can_be_saved_as_a_folder(chat_store, tmp_path):
    from weightpad.prompting import suggested_sampling

    chat_store.model.generation_config.update(temperature=0.7, top_k=20, repetition_penalty=1.1)
    back = reopen(export_gguf(chat_store, tmp_path / "m.gguf", full_precision=True))
    save_folder(back, tmp_path / "folder")
    s = reopen(tmp_path / "folder")
    for n, p in chat_store.params.items():
        assert torch.equal(s.params[n].data, p.data), n
    assert suggested_sampling(s.model) == suggested_sampling(chat_store.model)


def test_standard_names_are_used(chat_store, tmp_path):
    import gguf

    chat_store.model.generation_config.update(temperature=0.5, top_k=7, repetition_penalty=1.25)
    fields = gguf.GGUFReader(export_gguf(chat_store, tmp_path / "m.gguf")).fields
    keys = gguf.Keys.General
    assert fields[keys.SAMPLING_TEMP].contents() == 0.5 and fields[keys.SAMPLING_TOP_K].contents() == 7
    assert fields[keys.SAMPLING_PENALTY_REPEAT].contents() == 1.25
    assert keys.SAMPLING_TOP_P not in fields


def test_files_without_or_with_senseless_settings_open_as_before(chat_store, tmp_path, monkeypatch):
    monkeypatch.setattr(gguf_export, "_write_generation", lambda w, model: None)
    plain = reopen(export_gguf(chat_store, tmp_path / "a.gguf")).model.generation_config.to_dict()

    def senseless(w, _model):
        w.add_float32("general.sampling.temp", float("nan"))
        w.add_float32("general.sampling.penalty_repeat", 900.0)
        w.add_string("general.sampling.top_k", "many")
        w.add_array("weightpad.eos_token_ids", [10**6, 2 * 10**6])

    monkeypatch.setattr(gguf_export, "_write_generation", senseless)
    assert reopen(export_gguf(chat_store, tmp_path / "b.gguf")).model.generation_config.to_dict() == plain
    assert "do_sample" not in plain or not plain["do_sample"]
