# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The tiny chat model used by other tests really tokenizes, generates, saves and reopens."""
import torch

from weightpad.gguf_export import export_gguf
from weightpad.model_store import ModelStore


def test_tokenizer_round_trip(chat_store):
    tok = chat_store.tokenizer
    text = "hello there, 你好 🙂\n"
    assert tok.decode(tok.encode(text)) == text
    assert len(tok) <= chat_store.model.config.vocab_size


def test_generates(chat_store):
    tok = chat_store.tokenizer
    ids = tok.apply_chat_template([{"role": "user", "content": "hi"}], add_generation_prompt=True,
                                  return_tensors="pt", return_dict=True)
    out = chat_store.model.generate(**ids, max_new_tokens=5, do_sample=False)
    assert out.shape[1] > ids["input_ids"].shape[1]


def test_saves_and_reopens(chat_store, tmp_path):
    name = next(n for n in chat_store.params if "mlp.down_proj" in n)
    chat_store.push({"op": "scale", "targets": [name], "factor": 3.0})
    chat_store.export(str(tmp_path / "folder"))
    export_gguf(chat_store, tmp_path / "m.gguf", full_precision=True)
    for where in (tmp_path / "folder", tmp_path / "m.gguf"):
        s = ModelStore()
        s.load(str(where))
        assert torch.equal(s.params[name].data, chat_store.params[name].data), where
