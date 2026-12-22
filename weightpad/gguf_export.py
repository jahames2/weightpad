# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Write the edited model as a single .gguf file for LM Studio, Ollama, Jan and llama.cpp.

Supports the Llama and Qwen2 families, which covers every model in WeightPad's recommended
list. The layout follows llama.cpp's own converter (convert_hf_to_gguf.py): same tensor names,
same metadata keys, Llama's query/key rows reordered the same way, 1-D tensors kept in F32.
Tensors with numbers too big for half precision are kept in F32 too.

The sampling values that the model's makers recommend go along, under the names llama.cpp uses for them.
transformers doesn't read those, so restore_generation() does when a .gguf file is opened.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import models as _models
from . import system
from .edits import is_int
from .prompting import LIMITS, suggested_sampling
from .saving import SaveError, appeared, partial_file, replace_problem

ARCHS = {"qwen2": "QWEN2", "llama": "LLAMA"}
# The "pre-tokenizer" tells llama.cpp how to split text before tokenising. Keyed by
# (model_type, vocabulary size) for the byte-level BPE tokenizers we know.
BPE_PRE = {("qwen2", None): "qwen2", ("llama", 49152): "smollm", ("llama", 128256): "llama-bpe"}
SAMPLING_KEYS = {"temperature": "general.sampling.temp", "top_p": "general.sampling.top_p",
                 "top_k": "general.sampling.top_k", "min_p": "general.sampling.min_p",
                 "repetition_penalty": "general.sampling.penalty_repeat"}
STOP_KEY = "weightpad.eos_token_ids"  # .gguf has a place for one stop token only, and many models use two
SPECIAL_LOOKING = {"<s>", "</s>", "<pad>", "<unk>", "<mask>", "<cls>", "<sep>", "<eos>", "<bos>"}


def _cfg(store):
    return store.model.config


def _rope_theta(cfg) -> float:
    rp = getattr(cfg, "rope_parameters", None) or {}
    return float(rp.get("rope_theta") or getattr(cfg, "rope_theta", None) or 10000.0)


def _rope_type(cfg) -> str:
    rp = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
    return str(rp.get("rope_type") or rp.get("type") or "default")


def _tokenizer_kind(store) -> str | None:
    """'spm' (Llama/SentencePiece-style) or 'bpe' (GPT-2 byte-level), from tokenizer.json."""
    backend = getattr(store.tokenizer, "backend_tokenizer", None) or getattr(store.tokenizer, "_tokenizer", None)
    if backend is None:
        return None
    model = json.loads(backend.to_str()).get("model", {})
    if model.get("type") != "BPE":
        return None
    return "spm" if model.get("byte_fallback") else "bpe"


def _pre(store) -> str | None:
    cfg = _cfg(store)
    mt = cfg.model_type
    return BPE_PRE.get((mt, None)) or BPE_PRE.get((mt, cfg.vocab_size))


def unsupported_reason(store) -> str | None:
    """None if this model can be saved as .gguf, else a plain explanation."""
    if not store.loaded or store.tokenizer is None:
        return "Open a model first."
    if store.damaged:
        return store.damage_text()
    from importlib.util import find_spec

    if find_spec("gguf") is None:
        return ("Saving as .gguf needs the “gguf” package, which isn't installed. Restart WeightPad with "
                f"{system.STARTER} to install it, or run: pip install gguf")
    cfg = _cfg(store)
    if cfg.model_type not in ARCHS:
        return (f"Saving as .gguf works for Llama- and Qwen2-style models; this one is “{cfg.model_type}”. "
                "Save it as a Hugging Face folder instead.")
    if _rope_type(cfg) != "default":
        return "This model uses a long-context setting that WeightPad can't write to .gguf yet."
    hd = getattr(cfg, "head_dim", None)
    if hd and hd != cfg.hidden_size // cfg.num_attention_heads:
        return "This model's attention layout isn't supported for .gguf yet."
    if cfg.model_type == "llama" and any(n.endswith("_proj.bias") for n in store.params):
        # transformers' .gguf reader drops them without a word, so the saved model would answer differently
        return ("This model has extra “bias” numbers that get lost when a .gguf file is opened. "
                "Save it as a Hugging Face folder instead.")
    kind = _tokenizer_kind(store)
    if kind is None:
        return "This model's tokenizer can't be written to .gguf yet."
    if kind == "bpe" and _pre(store) is None:
        return "WeightPad doesn't know this model's tokenizer well enough to write a correct .gguf."
    return None


def _permute(w: torch.Tensor, n_head: int) -> torch.Tensor:
    """llama.cpp's row order for Llama query/key weights (undone by every GGUF loader)."""
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def _halve(a: np.ndarray) -> np.ndarray:
    """The numbers in half precision, or unchanged if any is too big for that (it would become infinity).

    The type is written next to each tensor, so one file can hold both.
    """
    with np.errstate(over="ignore"):
        half = a.astype(np.float16)
    return a if np.any(np.isinf(half) & ~np.isinf(a)) else half


def _looks_special(t: str) -> bool:
    return (t.startswith("<|") and t.endswith("|>")) or t in SPECIAL_LOOKING


def _bpe_vocab(tok, vocab_size: int):
    import gguf

    reverse = {i: t for t, i in tok.get_vocab().items()}
    added = tok.get_added_vocab()
    decoder = tok.added_tokens_decoder
    tokens, types = [], []
    for i in range(vocab_size):
        t = reverse.get(i)
        if t is None:
            tokens.append(f"[PAD{i}]")
            types.append(gguf.TokenType.UNUSED)
        elif t in added:
            info = decoder.get(i)
            if info is not None and not info.normalized:
                t = tok.decode(tok.encode(t, add_special_tokens=False))
            special = (info is not None and info.special) or _looks_special(t)
            tokens.append(t if special else t.replace("▁", " "))
            types.append(gguf.TokenType.CONTROL if special else gguf.TokenType.USER_DEFINED)
        else:
            tokens.append(t)
            types.append(gguf.TokenType.NORMAL)
    return tokens, types


def _write_vocab(w, store, tokdir: Path):
    import gguf

    cfg = _cfg(store)
    if _tokenizer_kind(store) == "spm":
        vocab = gguf.LlamaHfVocab(tokdir)
        tokens, scores, types = [], [], []
        for text, score, typ in vocab.all_tokens():
            tokens.append(text)
            scores.append(score)
            types.append(typ)
        while len(tokens) < cfg.vocab_size:  # pad like llama.cpp does
            tokens.append(f"[PAD{len(tokens)}]".encode())
            scores.append(-1000.0)
            types.append(gguf.TokenType.UNUSED)
        w.add_tokenizer_model("llama")
        w.add_tokenizer_pre("default")
        w.add_token_list(tokens)
        w.add_token_scores(scores)
        w.add_token_types(types)
        special = gguf.SpecialVocab(tokdir, n_vocab=len(tokens))
    else:
        tokens, types = _bpe_vocab(store.tokenizer, cfg.vocab_size)
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre(_pre(store))
        w.add_token_list(tokens)
        w.add_token_types(types)
        special = gguf.SpecialVocab(tokdir, load_merges=True, n_vocab=len(tokens))
    if special.chat_template is None and getattr(store.tokenizer, "chat_template", None):
        special.chat_template = store.tokenizer.chat_template
    special.add_to_gguf(w, quiet=True)


def _stop_tokens(model) -> list[int]:
    ends = model.generation_config.eos_token_id
    ends = ends if isinstance(ends, (list, tuple)) else [ends]
    return [i for i in ends if is_int(i) and 0 <= i < 2**31]


def _source_name(model_id: str) -> str:
    """The model's name for a file that may be shared: never where it is on this computer, which can hold a real name."""
    try:
        return _models.parse(model_id).display_name
    except _models.SourceError:
        return Path(model_id).name


def _write_generation(w, model):
    for name, value in suggested_sampling(model).items():
        (w.add_int32 if name == "top_k" else w.add_float32)(SAMPLING_KEYS[name], value)
    ends = _stop_tokens(model)
    if len(ends) > 1:
        w.add_array(STOP_KEY, ends)


def restore_generation(model, path) -> None:
    """Give a model opened from a .gguf file the sampling values and stop tokens the file recommends, if any."""
    info = _models.gguf_info(path)
    found, config = info.generation if info else {}, model.generation_config
    for name, key in SAMPLING_KEYS.items():
        value, (low, high) = found.get(key), LIMITS[name]
        if name != "top_k" and isinstance(value, float):
            value = float(np.format_float_positional(np.float32(value)))  # 1.1, not 1.10000002384
        if name == "temperature" and value == 0:
            continue  # it means "don't sample", which transformers writes another way
        if isinstance(value, int if name == "top_k" else float) and low <= value <= high:
            setattr(config, name, value)
            config.do_sample = True  # without it transformers calls the other values a mistake
    ends = [i for i in found.get(STOP_KEY) or () if is_int(i) and 0 <= i < model.config.vocab_size]
    if ends:
        config.eos_token_id = ends


def export_gguf(store, path: str | os.PathLike, full_precision: bool = False, name: str | None = None,
                work_dir: str | os.PathLike | None = None, replace: bool = True) -> Path:
    """Write store's current (edited) weights to `path`. Replaces an existing file only on success, and
    without `replace` not even then: SaveError says that something appeared there meanwhile."""
    import gguf

    reason = unsupported_reason(store) or replace_problem(Path(path), "gguf")
    if reason:
        raise ValueError(reason)
    store.check_can_save()
    cfg = _cfg(store)
    arch_enum = getattr(gguf.MODEL_ARCH, ARCHS[cfg.model_type])
    arch = gguf.MODEL_ARCH_NAMES[arch_enum]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    work = Path(work_dir) if work_dir else path.parent
    tokdir = Path(tempfile.mkdtemp(prefix=".weightpad-tok-", dir=work))
    w = None
    try:
        store.tokenizer.save_pretrained(str(tokdir))
        w = gguf.GGUFWriter(None, arch)
        w.add_name(name or path.stem)
        applied = sum(not e.get("off") for e in store.edits)
        w.add_description(f"Edited with WeightPad from {_source_name(store.model_id)} ({applied} edits)")
        w.add_context_length(cfg.max_position_embeddings)
        w.add_embedding_length(cfg.hidden_size)
        w.add_block_count(cfg.num_hidden_layers)
        w.add_feed_forward_length(cfg.intermediate_size)
        w.add_head_count(cfg.num_attention_heads)
        n_kv = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
        w.add_head_count_kv(n_kv)
        w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
        w.add_rope_freq_base(_rope_theta(cfg))
        if arch_enum == gguf.MODEL_ARCH.LLAMA:
            w.add_vocab_size(cfg.vocab_size)
            w.add_rope_dimension_count(cfg.hidden_size // cfg.num_attention_heads)
        w.add_file_type(gguf.LlamaFileType.ALL_F32 if full_precision else gguf.LlamaFileType.MOSTLY_F16)
        _write_vocab(w, store, tokdir)
        _write_generation(w, store.model)

        tmap = gguf.get_tensor_name_map(arch_enum, cfg.num_hidden_layers)
        tied = bool(getattr(cfg, "tie_word_embeddings", False))
        for hf_name, t in store.model.state_dict().items():
            if hf_name.endswith("rotary_emb.inv_freq") or (tied and hf_name == "lm_head.weight"):
                continue
            new = tmap.get_name(hf_name, try_suffixes=(".weight", ".bias"))
            if new is None:
                raise ValueError(f"Don't know where “{hf_name}” goes in a .gguf file.")
            t = t.detach().to(torch.float32)
            if arch_enum == gguf.MODEL_ARCH.LLAMA and hf_name.endswith("q_proj.weight"):
                t = _permute(t, cfg.num_attention_heads)
            elif arch_enum == gguf.MODEL_ARCH.LLAMA and hf_name.endswith("k_proj.weight"):
                t = _permute(t, n_kv)
            arr = t.numpy()
            if not full_precision and arr.ndim > 1:
                arr = _halve(arr)
            w.add_tensor(new, arr)
        with partial_file(path) as tmp_file:
            try:
                w.write_header_to_file(tmp_file)
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
            finally:
                w.close()  # also after a failure: Windows can't remove a file that is still open
            with open(tmp_file, "rb+") as f:
                os.fsync(f.fileno())
            if not replace and os.path.lexists(path):
                raise SaveError(appeared(path))
            system.replace(tmp_file, path)
        return path
    finally:
        if w is not None:
            w.close()
        shutil.rmtree(tokdir, ignore_errors=True)


def estimated_size(store, full_precision: bool = False) -> int:
    n = sum(p.numel() for p in store.params.values())
    return int(n * (4 if full_precision else 2) + 20e6)
