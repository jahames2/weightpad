# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Finding, checking, downloading and removing models, in plain language.

No Qt here (the dialogs live in models_dialog.py), so all of this is easy to test.

A model is named by one "model id" string, which is what presets and settings store:
  * "Qwen/Qwen2.5-0.5B-Instruct"          a model on Hugging Face (safetensors)
  * "bartowski/Foo-GGUF/Foo-Q8_0.gguf"     one .gguf file of a Hugging Face repository
  * "/home/me/models/foo"                 a model folder on this computer
  * "/home/me/models/foo.gguf"            a .gguf file on this computer
"""
from __future__ import annotations

import errno
import json
import mmap
import os
import re
import shutil
import struct
import sys
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib.util import find_spec
from math import prod
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

from . import saving, system
from .picture import SUFFIXES as PICTURES

GB = 1e9
HF_HOSTS = {"huggingface.co", "www.huggingface.co", "hf.co"}
REPO_RE = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")
# Files a safetensors model needs; skips duplicate weight formats (.bin, .onnx, .gguf, …).
HUB_PATTERNS = ["*.json", "*.safetensors", "tokenizer*", "*.txt", "*.model", "*.jinja", "*.tiktoken"]
GGUF_PREFERENCE = ["Q8_0", "F16", "BF16", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0"]
# Rough bytes per parameter of common GGUF types, to estimate model size from file size.
GGUF_BYTES_PER_PARAM = {"F32": 4.0, "F16": 2.0, "BF16": 2.0, "Q8": 1.07, "Q6": 0.82, "Q5": 0.69,
                        "Q4": 0.57, "IQ4": 0.53, "Q3": 0.45, "IQ3": 0.43, "Q2": 0.36}
GGUF_HELPER_RE = re.compile(r"mmproj|imatrix\.gguf$", re.I)  # image parts, calibration data: not whole models
SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.(?:gguf|safetensors)$", re.I)
WEIGHTS, WEIGHTS_INDEX = "model.safetensors", "model.safetensors.index.json"
LORA_WEIGHTS, LORA_SETTINGS = "adapter_model.safetensors", "adapter_config.json"
# Small files a chat needs. If the model has them on Hugging Face, a finished download has them too.
SMALL_FILES = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "tokenizer.model",
               "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json", "chat_template.jinja",
               "chat_template.json"}
OVERHEAD = 0.6 * GB  # Python, Qt, PyTorch and the tokenizer, measured with the default model
CHAT_TOKENS = 2048  # conversation length to leave room for (about 1,500 words)


class SourceError(ValueError):
    """A friendly, user-facing explanation of why a model can't be used."""


class NotATextModel(SourceError):
    """It is a model, but not one that writes text."""


class Unfinished(SourceError):
    """Some of the model's files are missing, usually because a download was interrupted."""


def no_telemetry() -> None:
    """Keep the Hugging Face libraries from telling which programs run here (the torch version, coding agents).

    They read the setting once, when they are imported. Everything in WeightPad that imports them imports
    this module first.
    """
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None:
        constants.HF_HUB_DISABLE_TELEMETRY = True


no_telemetry()


# ------------------------------------------------------------------ catalogue
@dataclass(frozen=True)
class Recommended:
    model_id: str
    name: str
    blurb: str
    params: int
    download: float  # bytes
    cache_per_token: int  # bytes a conversation adds per token (see cache_per_token())
    licence: str = "Apache-2.0"
    notes: tuple[str, ...] = ()  # good to know before choosing it, e.g. "Thinks before answering."


# Sizes and licences checked on huggingface.co on 2026-12-12. All are openly licensed and
# need no account.
CATALOG = [
    Recommended("HuggingFaceTB/SmolLM2-135M-Instruct", "SmolLM2 135M",
                "Tiny and very quick. Good for first experiments; its answers are simple.",
                134_515_008, 0.27 * GB, 46_080),
    Recommended("HuggingFaceTB/SmolLM2-360M-Instruct", "SmolLM2 360M",
                "Small and fast, and noticeably smarter than the 135M version.",
                361_821_120, 0.72 * GB, 81_920),
    Recommended("Qwen/Qwen2.5-0.5B-Instruct", "Qwen2.5 0.5B",
                "The default. A good all-rounder, and the model the example presets are made for.",
                494_032_768, 0.99 * GB, 24_576),
    Recommended("TinyLlama/TinyLlama-1.1B-Chat-v1.0", "TinyLlama 1.1B Chat",
                "A classic small chat model with a different design from Qwen.",
                1_100_048_384, 2.20 * GB, 45_056),
    Recommended("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5 1.5B",
                "Bigger brother of the default: better answers, slower, needs more memory.",
                1_543_714_304, 3.09 * GB, 57_344),
    Recommended("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2 1.7B",
                "The largest recommended model. Best answers here, but slow on most computers.",
                1_711_376_384, 3.42 * GB, 393_216),
]
DEFAULT_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


# ------------------------------------------------------------------- memory
def meminfo() -> tuple[int, int] | None:
    """(total, available) memory in bytes, or None if unknown."""
    try:
        vals = {}
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                k, v = line.split(":", 1)
                vals[k] = int(v.split()[0]) * 1024
        return vals["MemTotal"], vals.get("MemAvailable", vals.get("MemFree", 0))
    except (OSError, KeyError, ValueError):
        pass
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.total, vm.available
    except Exception:  # noqa: BLE001
        return None


def _cache_bytes(params: int, cache_per_token: int | None) -> float:
    """Memory a conversation takes. Without the model's settings, a cautious guess from its size."""
    return CHAT_TOKENS * cache_per_token if cache_per_token else max(0.1 * GB, 0.2 * params)


def ram_needed(params: int, cache_per_token: int | None = None) -> int:
    """Memory to load a model and chat with it (WeightPad works in 32-bit floats)."""
    return int(params * 4 + _cache_bytes(params, cache_per_token) + OVERHEAD)


def ram_comfortable(params: int, cache_per_token: int | None = None) -> int:
    """Memory to also make whole-model bulk edits (WeightPad keeps a copy to undo)."""
    return int(params * 8 + _cache_bytes(params, cache_per_token) + OVERHEAD)


@dataclass(frozen=True)
class Fit:
    level: str  # "ok", "tight", "too_big" or "unknown"
    text: str


def fit(params: int | None, total: int | None = None, free: int | None = None,
        cache_per_token: int | None = None) -> Fit:
    """How well a model suits this computer's memory, in one short sentence.

    Without `total`, the computer is asked. `free` is what could be used right now.
    """
    if total is None:
        m = meminfo()
        if m:
            total = m[0]
            free = m[1] if free is None else free
    if not params or not total:
        return Fit("unknown", "Memory needed: unknown")
    usable = total * 0.75  # leave room for the desktop, browser, …
    need, comfy = ram_needed(params, cache_per_token), ram_comfortable(params, cache_per_token)
    if need > usable:
        return Fit("too_big", f"Too big for this computer (needs about {gb(need)}, you have {gb(total)})")
    if free is not None and need > free * 0.9:
        room = f"only {gb(free)} is free now" if need > free else f"nearly all of the {gb(free)} that is free now"
        return Fit("tight", f"Close other programs first (needs about {gb(need)}, {room})")
    if comfy > usable:
        return Fit("tight", f"Fits, but big edits may run out of memory (needs {gb(need)}–{gb(comfy)})")
    return Fit("ok", f"Runs well here (needs about {gb(need)})")


def gb(n: float) -> str:
    if n < 0.95 * GB:
        return f"{max(1, round(n / 1e6))} MB"
    return f"{n / GB:.1f} GB"


def free_disk(path: str | os.PathLike) -> int | None:
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


# ------------------------------------------------------------------ sources
@dataclass(frozen=True)
class Source:
    kind: str  # "hub", "hub_gguf", "folder", "gguf_file"
    ref: str  # repo id, or absolute path (of the folder or the .gguf file)
    file: str | None = None  # .gguf file name inside a hub repo

    @property
    def model_id(self) -> str:
        return f"{self.ref}/{self.file}" if self.kind == "hub_gguf" else self.ref

    @property
    def is_local(self) -> bool:
        return self.kind in ("folder", "gguf_file")

    @property
    def display_name(self) -> str:
        if self.kind == "hub_gguf":
            return self.file
        return Path(self.ref).name if self.is_local else self.ref.split("/")[-1]


HOW_TO = ("Paste a Hugging Face link such as https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct, "
          "or choose a .gguf file or a model folder on your computer.")


def parse(text: str) -> Source:
    """Turn whatever the user pasted or dropped into a Source, or raise SourceError."""
    t = (text or "").strip().strip("'\"").strip()
    if not t:
        raise SourceError(HOW_TO)
    if t.startswith("file://"):
        t = url2pathname(urlparse(t).path)
    if t.startswith(("http://", "https://")) or t.split("/")[0] in HF_HOSTS:
        return _parse_url(t if "://" in t else "https://" + t)
    if system.is_path(t):
        return local_source(t)
    # "name/model" always means Hugging Face, even if a folder of that name happens to be here:
    # presets and settings store ids like that. local_twin() finds such a folder, so people can be asked.
    parts = t.split("/")
    if len(parts) >= 3 and t.lower().endswith(".gguf") and REPO_RE.match("/".join(parts[:2])):
        return Source("hub_gguf", "/".join(parts[:2]), "/".join(parts[2:]))
    if REPO_RE.match(t):
        return Source("hub", t)
    if os.path.exists(t):
        return local_source(t)
    raise SourceError(f"“{t}” isn't a model WeightPad recognises. {HOW_TO}")


def local_twin(text: str) -> Path | None:
    """The file or folder here whose relative path reads just like a Hugging Face name, if there is one."""
    t = (text or "").strip().strip("'\"").strip()
    if not t or "://" in t or system.is_path(t):
        return None
    p = Path(t)
    return p.resolve() if p.exists() else None


def _parse_url(url: str) -> Source:
    u = urlparse(url)
    if (u.hostname or "").lower() not in HF_HOSTS:
        raise SourceError("WeightPad can download models from huggingface.co only. "
                          "Download the file with your browser, then choose it on your computer.")
    parts = [unquote(p) for p in u.path.split("/") if p]
    if parts and parts[0] in ("models", "api"):
        parts = parts[1:]
    if len(parts) < 2 or parts[0] in ("datasets", "spaces"):
        raise SourceError("That link isn't a model page. " + HOW_TO)
    repo = f"{parts[0]}/{parts[1]}"
    # .../resolve/main/file.gguf or .../blob/main/sub/file.gguf
    if len(parts) >= 5 and parts[2] in ("resolve", "blob") and parts[-1].lower().endswith(".gguf"):
        return Source("hub_gguf", repo, "/".join(parts[4:]))
    return Source("hub", repo)


def local_source(path: str) -> Source:
    p = Path(path).expanduser()
    try:
        # Keep a file's own name: files in the download folder are links to files with unreadable names.
        p = p.parent.resolve() / p.name if p.is_file() else p.resolve()
    except (OSError, RuntimeError):
        pass
    if not p.exists():
        raise SourceError(f"Can't find “{p}”. It may have been moved or deleted.")
    if p.is_file():
        if p.suffix.lower() == ".gguf":
            check_gguf_name(p.name)
            return Source("gguf_file", str(p))
        if p.name == "config.json" or p.suffix.lower() in (".safetensors", ".bin"):
            p = p.parent
        else:
            if p.suffix.lower() in PICTURES:
                raise SourceError(f"“{p.name}” is a picture, not a model. If someone shared an experiment in it, open it "
                                  "with File → Load preset, or drop it on WeightPad's main window.")
            raise SourceError(f"WeightPad can't open “{p.name}”. Choose a .gguf file, or a model folder "
                              "(one with a config.json file and .safetensors files).")
    check_folder(p)
    return Source("folder", str(p))


def _is_split(name: str) -> bool:
    m = SPLIT_RE.search(name)
    return bool(m and int(m.group(2)) > 1)


def check_gguf_name(name: str) -> None:
    """Raise SourceError for .gguf files that aren't a whole model."""
    if GGUF_HELPER_RE.search(name):
        raise SourceError(f"“{name}” is a helper file, not a model. Choose the model's own .gguf file instead.")
    if _is_split(name):
        raise SourceError(f"“{name}” is one piece of a model that was split into several files, which WeightPad "
                          "can't open. Choose a version that is a single .gguf file, or the original model "
                          "(.safetensors files).")


def weight_files(folder: Path) -> tuple[list[str], list[str]]:
    """(the files that hold a model's numbers, those of them that are missing)."""
    if (folder / WEIGHTS).is_file():
        return [WEIGHTS], []
    if (folder / WEIGHTS_INDEX).is_file():
        index = read_json(folder / WEIGHTS_INDEX)
        parts = (index or {}).get("weight_map")
        if not isinstance(parts, dict) or not parts:
            return [], [WEIGHTS_INDEX]
        need = sorted({str(v) for v in parts.values()})
        return need, [f for f in need if not (folder / f).is_file()]
    for p in sorted(folder.glob("model-*.safetensors")):
        m = SPLIT_RE.search(p.name)
        if m and int(m.group(2)) < 10_000:  # pieces, but not the list that says what is in which piece
            need = [f"{p.name[:m.start()]}-{i:05d}-of-{m.group(2)}.safetensors" for i in range(1, int(m.group(2)) + 1)]
            return need, [WEIGHTS_INDEX] + [f for f in need if not (folder / f).is_file()]
    return [], [WEIGHTS]


def check_tokenizer(names, model: str) -> None:
    """Raise SourceError unless `names` (file names) include a tokenizer that works on this computer."""
    if "tokenizer.json" in names or {"vocab.json", "merges.txt"} <= set(names):
        return
    if "tokenizer.model" not in names:
        raise Unfinished(f"“{model}” is missing its tokenizer files (tokenizer.json), so WeightPad couldn't turn "
                         "text into numbers for it. Download it again, or add the missing files.")
    if find_spec("sentencepiece") is None:
        raise SourceError(f"“{model}” only has an older kind of tokenizer file (tokenizer.model), which needs the "
                          "“sentencepiece” package, and that isn't installed. Look for a version of the model with "
                          "a tokenizer.json file, or run: pip install sentencepiece")


def check_folder(p: Path, name: str | None = None) -> None:
    """Raise SourceError unless the folder holds a complete, usable text-generation model."""
    name = name or p.name
    if is_lora(p):
        raise NotATextModel(lora_text(name, lora_base(p)))
    if not (p / "config.json").is_file():
        ggufs = sorted(p.glob("*.gguf"))
        if len(ggufs) == 1:
            raise SourceError(f"This folder has a .gguf model file. Choose the file itself: {ggufs[0].name}")
        if ggufs:
            raise SourceError("This folder has several .gguf files. Choose one of them: "
                              + ", ".join(g.name for g in ggufs[:5]))
        raise SourceError(f"“{name}” doesn't look like a model folder: it has no config.json file.\n\n"
                          "A model folder holds config.json, tokenizer files and .safetensors files. "
                          "Or choose a single .gguf file instead.")
    check_config(read_json(p / "config.json"), name)
    need, missing = weight_files(p)
    if missing and need:
        raise Unfinished(f"“{name}” isn't complete: {len(missing)} of its files "
                         f"{'is' if len(missing) == 1 else 'are'} missing ({_some(missing)}). "
                         "Finish the download, or copy the missing files into the folder.")
    if missing:
        if any(p.glob("*.bin")) or any(p.glob("*.pt")) or any(p.glob("*.pth")):
            raise SourceError(_MESSAGES["pickle"].format(name=name))
        raise Unfinished(f"“{name}” has a config.json but no model weights ({missing[0]}). "
                         "The download may be incomplete: finish it, or choose another folder.")
    check_tokenizer({f.name for f in p.iterdir() if f.is_file()}, name)


def is_lora(folder: Path) -> bool:
    """Whether a folder holds a LoRA, a small add-on to a model, and not a whole model."""
    return (folder / LORA_SETTINGS).is_file() and not weight_files(folder)[0]


def base_name(settings) -> str:
    """The model that a LoRA says it was trained on, or ""."""
    name = settings.get("base_model_name_or_path") if isinstance(settings, dict) else None
    return name.strip() if isinstance(name, str) else ""


def lora_base(folder: Path) -> str:
    return base_name(read_json(folder / LORA_SETTINGS))


def lora_text(name: str, base: str) -> str:
    """What to do with a LoRA that somebody tries to open as a model."""
    which = f"the model it was trained on ({system.last_part(base)})" if base else "the model it was trained on"
    return (f"“{name}” is a LoRA, a small add-on to a model, so it can't be opened by itself. Open {which} first. Then "
            "choose View → Compare with another model, and choose the LoRA's folder there.")


def loras_here() -> list[tuple[str, str]]:
    """(id or folder, name) of the LoRAs in the Hugging Face download folder and among the saved models."""
    found = []
    try:
        for d in sorted(hf_cache_dir().glob("models--*")):
            repo = d.name.removeprefix("models--").replace("--", "/")
            snap = _snapshot(repo) if REPO_RE.match(repo) else None
            if snap and is_lora(snap):
                found.append((repo, repo.split("/")[-1]))
        if library_dir().is_dir():
            found += [(str(p), p.name) for p in sorted(library_dir().iterdir()) if p.is_dir() and is_lora(p)]
    except OSError:
        pass  # an unreadable folder: those can still be chosen by hand
    return found


def _some(names: list[str], limit: int = 3) -> str:
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


def check_config(cfg, name: str = "This model") -> None:
    """Raise SourceError unless config.json describes a model that WeightPad can open."""
    if not isinstance(cfg, dict):
        raise SourceError(f"The settings file (config.json) of “{name}” is damaged. Get a fresh copy of the model.")
    archs = cfg.get("architectures") or []
    if not isinstance(archs, list) or not all(isinstance(a, str) for a in archs):
        raise SourceError(f"The settings file (config.json) of “{name}” is damaged. Get a fresh copy of the model.")
    if archs and not any(a.endswith(("ForCausalLM", "LMHeadModel", "ForConditionalGeneration")) for a in archs):
        raise NotATextModel(f"“{name}” is a {archs[0]} model, which doesn't write text. WeightPad needs a "
                            "chat or text-generation model (look for “Instruct” or “Chat” in the name).")
    if cfg.get("auto_map") and not _is_built_in(cfg.get("model_type")):
        raise SourceError(_MESSAGES["custom_code"].format(name=name))


def _is_built_in(model_type) -> bool:
    """Whether the transformers library can open this kind of model without running the model's own code."""
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    except ImportError:
        return True  # can't tell here; opening it explains the problem
    return model_type in CONFIG_MAPPING_NAMES


def read_json(path: Path) -> dict | None:
    """The JSON object in a file, or None if there isn't a readable one."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


# ----------------------------------------------------- how many numbers a model has
def _positive(cfg: dict, *names: str) -> int | None:
    """The first of these settings that is a whole number above zero (models use different names)."""
    for n in names:
        v = cfg.get(n)
        if isinstance(v, int) and not isinstance(v, bool) and v > 0:
            return v
    return None


def _text_part(cfg) -> dict:
    """The language model's own settings; models that also see or hear keep them one level down."""
    if not isinstance(cfg, dict):
        return {}
    for key in ("text_config", "llm_config", "language_config"):
        if isinstance(cfg.get(key), dict):
            return {**cfg, **cfg[key]}
    return cfg


# Older designs whose MLPs are two tables of numbers instead of three.
_TWO_TABLE_MLP = {"gpt2", "gpt_neo", "gptj", "gpt_neox", "opt", "bloom", "falcon", "phi"}


def _shape(cfg) -> tuple[int, int, int, int, int] | None:
    """(width, layers, heads, key/value heads, numbers per head), or None if config.json doesn't say."""
    c = _text_part(cfg)
    h, n = _positive(c, "hidden_size", "n_embd", "d_model"), _positive(c, "num_hidden_layers", "n_layer", "num_layers")
    heads = _positive(c, "num_attention_heads", "n_head", "num_heads")
    if not (h and n and heads):
        return None
    return h, n, heads, _positive(c, "num_key_value_heads") or heads, _positive(c, "head_dim") or max(1, h // heads)


def _params_from_config(cfg) -> int | None:
    c, shape = _text_part(cfg), _shape(cfg)
    v = _positive(c, "vocab_size")
    if not shape or not v or _positive(c, "num_experts", "num_local_experts", "n_routed_experts"):
        return None  # models made of experts vary too much for a formula
    h, n, heads, kv, hd = shape
    ff = _positive(c, "intermediate_size", "n_inner", "ffn_dim") or 4 * h
    mlp = 2 if c.get("model_type") in _TWO_TABLE_MLP else 3
    per_layer = h * hd * (heads * 2 + kv * 2) + mlp * h * ff + 2 * h
    # Files leave the flag out when input and output share one table, the usual case for small models.
    tables = 2 if c.get("tie_word_embeddings", True) is False else 1
    return n * per_layer + tables * v * h + h


def cache_per_token(cfg) -> int | None:
    """Bytes of memory each token of a conversation takes (keys and values, 32-bit)."""
    shape = _shape(cfg)
    if not shape:
        return None
    _h, n, _heads, kv, hd = shape
    return n * 2 * kv * hd * 4


def _safetensors_params(folder: Path, cfg) -> int | None:
    """Count the numbers exactly, from the table of contents at the start of each weights file."""
    need, missing = weight_files(folder)
    if missing or not need:
        return None
    sizes = {}
    for name in need:
        try:
            with open(folder / name, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                if n > 100_000_000:
                    return None
                for tensor, info in json.loads(f.read(n)).items():
                    if tensor != "__metadata__":
                        sizes[tensor] = prod(info["shape"])
        except (OSError, ValueError, struct.error, AttributeError, KeyError, TypeError):
            return None
    if _text_part(cfg).get("tie_word_embeddings") is True:
        sizes.pop("lm_head.weight", None)  # a second copy of the shared table
    return sum(sizes.values()) or None


def _folder_params(folder: Path, cfg) -> int | None:
    """Best count for a model folder. Files with packed (quantized) numbers can't be counted directly."""
    packed = isinstance(cfg, dict) and cfg.get("quantization_config")
    exact = None if packed else _safetensors_params(folder, cfg)
    known = exact or _params_from_config(cfg)
    if known:
        return known
    size = sum(f.stat().st_size for f in folder.glob("*.safetensors") if f.is_file())
    return int(size / _bytes_per_param(cfg)) or None


def _bytes_per_param(cfg) -> float:
    c = _text_part(cfg)
    return 4.0 if "32" in str(c.get("torch_dtype") or c.get("dtype") or "bfloat16") else 2.0


@dataclass(frozen=True)
class GgufInfo:
    params: int
    cache_per_token: int | None
    generation: dict = field(default_factory=dict)  # recommended sampling values, by their names in the file


def gguf_info(path: str | os.PathLike) -> GgufInfo | None:
    """What the start of a .gguf file says about the model (None if it can't be read)."""
    try:
        st = os.stat(path)
        return _gguf_info(str(path), st.st_size, st.st_mtime_ns)
    except OSError:
        return None


@lru_cache(maxsize=256)
def _gguf_info(path: str, _size: int, _mtime: int) -> GgufInfo | None:
    try:
        with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as m:
            return _read_gguf(m)
    except (OSError, ValueError, struct.error, OverflowError):
        return None


_GGUF_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def _read_gguf(m) -> GgufInfo:
    """Walk a GGUF header (versions 2 and 3): named settings, then one entry per tensor."""
    pos = 0

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from(fmt, m, pos)[0]
        pos += struct.calcsize(fmt)
        return v

    def count(limit):  # a damaged file can claim absurd counts
        n = take("<Q")
        if n > limit:
            raise ValueError("implausible count")
        return n

    def text():
        nonlocal pos
        n = take("<Q")
        pos += n
        return m[pos - n:pos].decode("utf-8", "replace")

    def value(kind, whole=False):
        nonlocal pos
        if kind == 8:
            return text()
        if kind != 9:
            if kind not in _GGUF_SCALARS:
                raise ValueError("unknown value type")
            return take(_GGUF_SCALARS[kind])
        item, n = take("<I"), count(5_000_000)
        if item == 8:  # the vocabulary: skip it, as quickly as Python can
            size = struct.Struct("<Q").unpack_from
            for _ in range(n):
                pos += 8 + size(m, pos)[0]
        elif item in _GGUF_SCALARS and whole and n <= 100:
            return [take(_GGUF_SCALARS[item]) for _ in range(n)]
        elif item in _GGUF_SCALARS:
            pos += n * struct.calcsize(_GGUF_SCALARS[item])
        else:
            raise ValueError("unknown list type")
        return None

    if m[:4] != b"GGUF":
        raise ValueError("not a GGUF file")
    pos = 4
    if take("<I") not in (2, 3):
        raise ValueError("unknown GGUF version")
    tensors, settings = count(1_000_000), count(100_000)
    kv = {}
    for _ in range(settings):
        key = text()
        kv[key] = value(take("<I"), whole=key.startswith("weightpad."))
    total = 0
    for _ in range(tensors):
        text()
        total += prod(take("<Q") for _ in range(min(take("<I"), 8)))
        pos += 12  # number format and position
    if not total:
        raise ValueError("no tensors")
    arch = kv.get("general.architecture")
    cfg = {"hidden_size": kv.get(f"{arch}.embedding_length"), "num_hidden_layers": kv.get(f"{arch}.block_count"),
           "num_attention_heads": kv.get(f"{arch}.attention.head_count"),
           "num_key_value_heads": kv.get(f"{arch}.attention.head_count_kv"),
           "head_dim": kv.get(f"{arch}.attention.key_length")}
    generation = {k: v for k, v in kv.items() if k.startswith(("general.sampling.", "weightpad."))}
    return GgufInfo(total, cache_per_token(cfg), generation)


def _gguf_size(path: Path) -> tuple[int, int | None]:
    """(parameter count, bytes per conversation token) of a .gguf file, from its header or else its size."""
    info = gguf_info(path)
    if info:
        return info.params, info.cache_per_token
    return estimate_gguf_params(path.name, path.stat().st_size), None


# ------------------------------------------------------------------- opening
def load_args(model_id: str) -> tuple[str, dict]:
    """What to pass to from_pretrained() for a model id. Uses the local copy when there is one."""
    src = parse(model_id)
    if src.kind == "gguf_file":
        p = Path(src.ref)
        return str(p.parent), {"gguf_file": p.name}
    if src.kind == "folder":
        return src.ref, {}
    kw: dict = {}
    if src.kind == "hub_gguf":
        kw["gguf_file"] = src.file
    if is_downloaded(src):
        kw["local_files_only"] = True
    return src.ref, kw


def gguf_path(model_id: str) -> Path | None:
    """The .gguf file on this computer that a model id is opened from, if it is one."""
    src = parse(model_id)
    if src.kind == "gguf_file":
        return Path(src.ref)
    snap = _snapshot(src.ref) if src.kind == "hub_gguf" else None
    return snap / src.file if snap else None


def folder_of(where: str) -> Path | None:
    """The folder or file on this computer that a path or a model id stands for. None: a model that isn't here."""
    if system.is_path(where):
        return Path(where).expanduser()
    src = parse(where)
    return Path(src.ref) if src.is_local else _snapshot(src.ref)


# ---------------------------------------------------------------- hub checks
@dataclass
class HubInfo:
    source: Source
    download: float = 0.0  # bytes of all its files, including any that are already here
    params: int | None = None
    licence: str | None = None
    allow_patterns: list[str] = field(default_factory=list)
    cache_per_token: int | None = None
    choices: list[tuple[str, float]] = field(default_factory=list)  # .gguf versions and sizes, best first

    @property
    def fit(self) -> Fit:
        return fit(self.params, cache_per_token=self.cache_per_token)

    def with_file(self, file: str) -> "HubInfo":
        """The same repository with another of its .gguf versions chosen."""
        size = dict(self.choices)[file]
        return replace(self, source=Source("hub_gguf", self.source.ref, file), download=size,
                       params=estimate_gguf_params(file, size), allow_patterns=[file])


def _gguf_type(filename: str) -> str | None:
    """The number format in a .gguf file name, as a key of GGUF_BYTES_PER_PARAM."""
    name = filename.upper()
    return next((t for t in sorted(GGUF_BYTES_PER_PARAM, key=len, reverse=True)
                 if re.search(rf"(?<![A-Z]){t}", name)), None)


def estimate_gguf_params(filename: str, size: float) -> int:
    return int(size / GGUF_BYTES_PER_PARAM.get(_gguf_type(filename), 1.0))


def gguf_choices(files: dict[str, float]) -> list[tuple[str, float]]:
    """The .gguf files that are a whole model, with sizes, the most sensible one first.

    WeightPad turns every version into 32-bit numbers, so they all need the same memory once open.
    Q8_0 is nearly exact at half the download of F16; below that, larger formats are more exact.
    """
    def rank(name):
        for i, tag in enumerate(GGUF_PREFERENCE):
            if tag.lower() in name.lower():
                return i, 0.0, name
        return len(GGUF_PREFERENCE), -GGUF_BYTES_PER_PARAM.get(_gguf_type(name), 0.0), name

    whole = [f for f in files if f.lower().endswith(".gguf") and not _is_split(f) and not GGUF_HELPER_RE.search(f)]
    return [(f, files[f]) for f in sorted(whole, key=rank)]


def pick_gguf(files: list[str]) -> str | None:
    """The .gguf file to suggest, or None if none of them is a whole model."""
    best = gguf_choices(dict.fromkeys(files, 0))
    return best[0][0] if best else None


def hub_check(source: Source, api=None) -> HubInfo:
    """Ask huggingface.co about a model (one small request, no download). Raises SourceError."""
    from huggingface_hub import HfApi

    try:
        info = (api or HfApi()).model_info(source.ref, files_metadata=True)
    except Exception as ex:  # noqa: BLE001 - its web library, and so the error types, changed between versions
        raise SourceError(friendly_error(ex, source.ref)) from None
    if getattr(info, "gated", False):
        raise SourceError(_MESSAGES["login"].format(name=source.ref))
    files = {s.rfilename: (s.size or 0) for s in (info.siblings or [])}
    card = info.card_data.to_dict() if getattr(info, "card_data", None) else {}
    licence = card.get("license")
    if isinstance(licence, list):
        licence = ", ".join(map(str, licence))
    if source.kind == "hub_gguf":
        if source.file not in files:
            raise SourceError(f"“{source.ref}” has no file called {source.file}. Copy the link again from the "
                              "“Files” tab of the model's page.")
        check_gguf_name(source.file)
        return HubInfo(source, files[source.file], estimate_gguf_params(source.file, files[source.file]),
                       licence, [source.file])
    top = {f for f in files if "/" not in f}
    if "config.json" in top and any(f in (WEIGHTS, WEIGHTS_INDEX) for f in top):
        check_config(getattr(info, "config", None) or {}, source.ref)
        try:
            check_tokenizer(top, source.ref)
        except Unfinished:
            raise SourceError(f"“{source.ref}” was published without tokenizer files, so WeightPad couldn't turn "
                              "text into numbers for it. Look for the original model it was made from.") from None
        size = sum(files[f] for f in top if f.endswith(".safetensors"))
        params = getattr(getattr(info, "safetensors", None), "total", None) or int(size / 2)
        download = sum(v for f, v in files.items() if _matches(f, HUB_PATTERNS))
        return HubInfo(source, download, params, licence, list(HUB_PATTERNS))
    if LORA_SETTINGS in top:
        raise SourceError(f"“{source.ref}” is a LoRA, a small add-on to a model, so it can't be opened by itself. "
                          f"Download its files {LORA_SETTINGS} and {LORA_WEIGHTS} with your browser and put them in a "
                          "folder. Then open the model it was trained on, choose View → Compare with another model, "
                          "and choose that folder.")
    choices = gguf_choices(files)
    if choices:
        info = HubInfo(source, licence=licence, choices=choices)
        return info.with_file(choices[0][0])
    split = next((f for f in sorted(files) if f.lower().endswith(".gguf") and _is_split(f)), None)
    if split:
        check_gguf_name(split)
    if any(f.endswith((".bin", ".pt", ".pth")) for f in top):
        raise SourceError(_MESSAGES["pickle"].format(name=source.ref))
    raise SourceError(f"“{source.ref}” has no model files WeightPad can open (.safetensors or .gguf). "
                      "Choose another model.")


def _matches(name: str, patterns: list[str]) -> bool:
    from fnmatch import fnmatch

    return "/" not in name and any(fnmatch(name, p) for p in patterns)


# --------------------------------------------------------- models on this PC
def hf_cache_dir() -> Path:
    from huggingface_hub import constants

    return Path(constants.HF_HUB_CACHE)


def repo_cache_dir(repo: str) -> Path:
    return hf_cache_dir() / ("models--" + repo.replace("/", "--"))


def _snapshot(repo: str) -> Path | None:
    """The folder a downloaded model is opened from (the files themselves are in blobs/)."""
    base = repo_cache_dir(repo)
    try:
        commit = (base / "refs" / "main").read_text(encoding="utf-8").strip()
    except (OSError, ValueError):
        return None
    snap = base / "snapshots" / commit
    return snap if commit and snap.is_dir() else None


def _published_files(repo: str, commit: str) -> set[str] | None:
    """Names of all files the model has on Hugging Face, if the download noted them (huggingface_hub 2+)."""
    try:
        from huggingface_hub import get_cached_repo_tree

        return {f.path for f in get_cached_repo_tree(repo, revision=commit, cache_dir=hf_cache_dir())}
    except Exception:  # noqa: BLE001 - older library, or no note was kept
        return None


def _hub_state(repo: str) -> tuple[str, str]:
    """How much of a Hugging Face model (not .gguf) is on this computer, and why it can't be opened.

    "ready", "unfinished" (parts are missing), "bad" (complete, but can't be opened), "other" (doesn't
    write text) or "absent" (nothing worth showing: other programs keep stray files here too).
    """
    snap = _snapshot(repo)
    blobs = repo_cache_dir(repo) / "blobs"
    partial = blobs.is_dir() and any(blobs.glob("*.incomplete"))
    unfinished = "The download was interrupted, so some of its files are missing."
    if snap is None:
        return ("unfinished", unfinished) if partial else ("absent", "")
    here = {p.name for p in snap.iterdir() if p.is_file()}
    published = _published_files(repo, snap.name)
    has_weights = any(f.endswith(".safetensors") for f in here)
    has_old_weights = any(f.endswith((".bin", ".pt", ".pth")) for f in here)  # listed, with the reason
    started = partial or has_weights or bool(published and published & {WEIGHTS, WEIGHTS_INDEX})
    if is_lora(snap):
        return "other", lora_text(repo, lora_base(snap))
    if "config.json" not in here:
        return ("unfinished", unfinished) if started and (partial or here - {".gitattributes"}) else ("absent", "")
    try:
        check_folder(snap, repo)
    except NotATextModel as ex:
        return "other", str(ex)
    except Unfinished as ex:
        if published is not None and not published & {"tokenizer.json", "tokenizer.model", "vocab.json"}:
            return ("bad", str(ex)) if has_weights else ("absent", "")
        return ("unfinished", unfinished) if started else ("absent", "")
    except SourceError as ex:
        return ("bad", str(ex)) if has_weights or has_old_weights else ("absent", "")
    if published and (published & SMALL_FILES) - here:
        return "unfinished", unfinished
    return "ready", ""


def is_downloaded(src: Source) -> bool:
    """Whether everything needed to open the model is on this computer."""
    if src.is_local:
        return Path(src.ref).exists()
    if src.kind == "hub_gguf":
        snap = _snapshot(src.ref)
        return snap is not None and (snap / src.file).is_file()
    return _hub_state(src.ref)[0] == "ready"


def is_unfinished(src: Source) -> bool:
    """Whether a download of this model was started and still misses files."""
    return src.kind == "hub" and _hub_state(src.ref)[0] == "unfinished"


def library_dir(create: bool = False) -> Path:
    """Where WeightPad saves edited models by default: a visible folder, easy to find."""
    home = Path.home()
    base = home / "Documents" if (home / "Documents").is_dir() else home
    d = base / "WeightPad Models"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


# GGUF files other local-AI apps keep. Only listed and opened, never changed or deleted.
OTHER_APPS = {
    "LM Studio": ["~/.lmstudio/models", "~/.cache/lm-studio/models"],
    "GPT4All": ["~/AppData/Local/nomic.ai/GPT4All"] if system.WINDOWS else
               ["~/Library/Application Support/nomic.ai/GPT4All"] if system.MAC else
               ["~/.local/share/nomic.ai/GPT4All"],
    "Jan": ["~/jan/models"] + (["~/AppData/Roaming/Jan/data/models"] if system.WINDOWS else
                               ["~/Library/Application Support/Jan/data/models"] if system.MAC else
                               ["~/.local/share/Jan/data/models"]),
}


@dataclass
class LocalModel:
    model_id: str
    name: str
    where: str  # "Downloaded", "Saved by you", "LM Studio", "Opened before", …
    size: int
    params: int | None = None
    removable: bool = False  # True: WeightPad may delete it (with the user's OK)
    path: str | None = None
    state: str = "ready"  # or "unfinished" (parts are missing), "bad" (can't be opened)
    problem: str = ""  # why, when the state isn't "ready"
    cache_per_token: int | None = None
    choices: list[tuple[str, float]] = field(default_factory=list)  # downloaded .gguf versions, best first

    def holds(self, model_id: str | None) -> bool:
        """Whether `model_id` is this model or a part of it, so that removing this one would break it."""
        if not model_id:
            return False
        if os.path.isabs(model_id):
            if not self.path:
                return False
            p, mine = Path(model_id), Path(self.path)
            return any(m in (q, *q.parents) for q in (p, p.resolve()) for m in (mine, mine.resolve()))
        try:
            return self.where == "Downloaded" and parse(model_id).ref == parse(self.model_id).ref
        except SourceError:
            return False


def dir_size(p: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            fp = os.path.join(root, f)
            if not os.path.islink(fp):
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
    return total


def download_progress_bytes(repo: str) -> int:
    """Bytes of a repo downloaded so far, for the progress bar.

    Finished files in the repo's blobs/ may be links into a shared store (newer huggingface_hub),
    so links are followed here; files still downloading are *.incomplete in the same folder.
    Snapshot links are not counted, so nothing is counted twice. Windows usually has no links: there every
    finished file moves from blobs/ to its place in snapshots/.
    """
    base, total = repo_cache_dir(repo), 0
    for f in [*(base / "blobs").glob("*"), *(base / "snapshots").rglob("*")]:
        try:
            if f.is_file() and (f.parent.name == "blobs" or not f.is_symlink()):  # links in blobs/ are followed
                total += f.stat().st_size
        except OSError:
            pass
    return total


def downloaded_models() -> list[LocalModel]:
    """Text models in the Hugging Face download folder, including unfinished ones."""
    out = []
    for d in hf_cache_dir().glob("models--*"):
        try:
            m = _downloaded_model(d)
        except (OSError, ValueError):  # unreadable or half-deleted: the other models still count
            continue
        if m:
            out.append(m)
    return sorted(out, key=lambda m: m.name.lower())


def _downloaded_model(d: Path) -> LocalModel | None:
    repo = d.name.removeprefix("models--").replace("--", "/")
    if not d.is_dir() or not REPO_RE.match(repo):
        return None
    m = LocalModel(repo, repo.split("/")[-1], "Downloaded", download_progress_bytes(repo), None, True, str(d))
    snap = _snapshot(repo)
    if snap and not any(snap.glob("*.safetensors")):
        ggufs = {str(p.relative_to(snap)): p.stat().st_size for p in snap.rglob("*.gguf") if p.is_file()}
        m.choices = gguf_choices(ggufs)
        if m.choices:
            best = m.choices[0][0]
            m.model_id = f"{repo}/{best}"
            if len(m.choices) == 1:
                m.name = best.split("/")[-1]
            m.params, m.cache_per_token = _gguf_size(snap / best)
            return m
        if ggufs:
            try:
                check_gguf_name(min(ggufs))
            except SourceError as ex:
                m.state, m.problem = "bad", str(ex)
            return m
    m.state, m.problem = _hub_state(repo)
    if m.state in ("absent", "other"):
        return None
    cfg = read_json(snap / "config.json") if snap else None
    m.params, m.cache_per_token = (_folder_params(snap, cfg) if snap else None), cache_per_token(cfg)
    if m.state == "unfinished":
        m.params = _params_from_config(cfg)  # the size of the files says nothing yet
    return m


def saved_models() -> list[LocalModel]:
    """Models in the WeightPad Models folder (edited models the user saved)."""
    d = library_dir()
    try:
        if d.is_dir():
            saving.recover_all(d)
        entries = sorted(d.iterdir(), key=lambda x: x.name.lower()) if d.is_dir() else []
    except OSError:
        return []
    out = []
    for p in entries:
        if p.name.startswith("."):
            continue
        try:
            m = _saved_model(p)
        except OSError:
            continue
        if m:
            out.append(m)
    return out


def _saved_model(p: Path) -> LocalModel | None:
    is_file = p.is_file()
    size = p.stat().st_size if is_file else dir_size(p)
    m = LocalModel(str(p), p.name, "Saved by you", size, None, True, str(p))
    try:
        m.model_id = local_source(str(p)).model_id
    except SourceError as ex:
        if is_file or not (p / "config.json").is_file():
            return None  # not a model at all
        m.state, m.problem = "bad", str(ex)
        return m
    if is_file:
        m.params, m.cache_per_token = _gguf_size(p)
    else:
        cfg = read_json(p / "config.json")
        m.params, m.cache_per_token = _folder_params(p, cfg), cache_per_token(cfg)
    return m


def other_app_models(max_files: int = 50) -> list[LocalModel]:
    out = []
    for app, roots in OTHER_APPS.items():
        for root in roots:
            r = Path(root).expanduser()
            if not r.is_dir():
                continue
            found = {str(p): p for p in sorted(r.rglob("*.gguf"))[:max_files]}
            for name, _ in sorted(gguf_choices(dict.fromkeys(found, 0))):
                p = found[name]
                try:
                    size = p.stat().st_size
                    params, cache = _gguf_size(p)
                except OSError:  # a broken link
                    continue
                out.append(LocalModel(name, p.name, app, size, params, False, name, cache_per_token=cache))
    return out


# ------------------------------------------------------------------- removing
@dataclass(frozen=True)
class Removal:
    """What removing a model would do, to be shown before it happens."""

    files: list[tuple[str, int]]  # every file that goes, largest first
    frees: int  # bytes of disk space this gives back
    note: str = ""  # why that is less than the size of the files


def removal_plan(m: LocalModel) -> Removal:
    base = Path(m.path)
    if base.is_symlink():
        return Removal([], 0, f"The model itself is stored in {base.resolve()} and stays there. Only WeightPad's "
                              "link to it is removed, so this frees no disk space.")
    if base.is_file():
        st = base.stat()
        frees = st.st_size if st.st_nlink == 1 else 0
        return Removal([(base.name, st.st_size)], frees, "" if frees else _KEPT_ELSEWHERE)
    # A downloaded model's folder holds the files twice: named links in snapshots/, contents in blobs/.
    downloaded = m.where == "Downloaded"
    files, seen, frees = {}, set(), 0
    for root, _dirs, names in os.walk(base):  # doesn't follow links to other folders, and neither does removing
        for n in names:
            p = Path(root) / n
            try:
                st, real = p.lstat(), p.resolve()
                size = p.stat().st_size
            except (OSError, RuntimeError):
                continue
            if not p.is_symlink():
                frees += st.st_size if st.st_nlink == 1 else 0
            rel = p.relative_to(base)
            if downloaded:
                if rel.parts[0] != "snapshots" or len(rel.parts) < 3 or real in seen:
                    continue
                rel = Path(*rel.parts[2:])
                seen.add(real)
            files[str(rel)] = files.get(str(rel), 0) + size
    if downloaded:
        frees += _shared_bytes_freed(parse(m.model_id).ref)
        for p in (base / "blobs").glob("*"):
            if p.is_file() and p.resolve() not in seen:
                files["leftovers of earlier downloads"] = (files.get("leftovers of earlier downloads", 0)
                                                           + p.stat().st_size)
    listed = sorted(files.items(), key=lambda f: (-f[1], f[0]))
    return Removal(listed, frees, _KEPT_ELSEWHERE if frees < 0.99 * sum(files.values()) else "")


_KEPT_ELSEWHERE = "Some of these files are shared with another place on this computer, and that copy stays."


def _cache_deletion(repo: str):
    """The Hugging Face library's own plan for deleting one model, or None if it can't be used safely."""
    from huggingface_hub import scan_cache_dir

    try:
        cache = scan_cache_dir(hf_cache_dir())
    except Exception:  # noqa: BLE001 - an unreadable cache: removing the model's folder still works
        return None
    target = next((r for r in cache.repos if r.repo_type == "model" and r.repo_id == repo), None)
    if target is None:
        return None
    mine = {r.commit_hash for r in target.revisions}
    others = {r.commit_hash for other in cache.repos if other is not target for r in other.revisions}
    # delete_revisions() selects by commit hash across *all* repos: only use it when the hashes
    # can't match another model's, so removing one model can never remove a different one.
    return cache.delete_revisions(*mine) if mine and not mine & others else None


def _shared_bytes_freed(repo: str) -> int:
    """Disk space given back from the store in which newer huggingface_hub versions share files between models."""
    store = hf_cache_dir().resolve() / "blobs"
    if not (store / ".huggingface-shared-blobs").is_file():  # the library only looks after a store it marked
        return 0
    blobs = repo_cache_dir(repo) / "blobs"
    linked = {p for p in blobs.glob("*") if p.is_symlink() and store in p.resolve().parents}
    plan = _cache_deletion(repo) if linked else None
    if plan is None:
        return 0
    own = 0
    for p in blobs.glob("*"):
        if p not in linked and p.is_file() and not p.name.endswith(".incomplete"):
            own += p.stat().st_size
    return max(0, int(plan.expected_freed_size) - own)


def remove_downloaded(model: LocalModel) -> None:
    """Delete one downloaded model, all versions of it, and nothing else. Raises OSError if that fails."""
    repo = parse(model.model_id).ref
    base = repo_cache_dir(repo)
    if base.is_symlink():
        base.unlink()  # the files belong to whoever put them there
        return
    plan = _cache_deletion(repo)
    if plan is not None:
        plan.execute()  # also tidies the store that several models can share
    if base.is_dir():
        shutil.rmtree(base)


def clean_partial_download(repo: str) -> None:
    """Delete half-downloaded files, which huggingface_hub can't continue. Finished files stay."""
    blobs = repo_cache_dir(repo) / "blobs"
    for f in blobs.glob("*.incomplete") if blobs.is_dir() else []:
        try:
            f.unlink()
        except OSError:
            pass


# ------------------------------------------------------------ errors in plain words
_MESSAGES = {
    "gguf_package": "Opening .gguf files needs the “gguf” package, which isn't installed. Restart WeightPad with "
                    f"{system.STARTER} to install it, or run: pip install gguf",
    "tokenizer_package": "{name} uses an older kind of tokenizer file, which needs the “sentencepiece” package, and "
                         "that isn't installed. Look for a version with a tokenizer.json file, or run: "
                         "pip install sentencepiece",
    "package": "{name} needs an extra package that isn't installed, usually because its numbers are packed in a "
               "special way (GPTQ, AWQ or 4-bit). Look for the original version of the model instead.",
    "custom_code": "“{name}” only works by running program code written by its makers. WeightPad never runs code "
                   "from a model, to keep your computer safe. Choose another model.",
    "pickle": "“{name}” is only available in an older file format (.bin) that can hide harmful code, so WeightPad "
              "doesn't open it. Look for a version with .safetensors or .gguf files.",
    "memory": "Your computer ran out of memory opening {name}. Close other programs and try again, or choose a "
              "smaller model.",
    "disk": "The disk is full, so {name} couldn't be finished. Free some space (for example by removing a model "
            "you don't use), then try again.",
    "permission": "WeightPad isn't allowed to read or write the files of {name}. Check who owns the folder and its "
                  "permissions, then try again.",
    "login": "“{name}” is locked: its makers ask you to sign in on huggingface.co and accept their licence "
             "first, which WeightPad can't do for you. Pick another model, or download the files in your "
             "browser and open the folder.",
    "not_found": "There's no public model called “{name}” on Hugging Face. Check the spelling, or copy the link "
                 "from the model's page.",
    "rate_limit": "Hugging Face is limiting how often this computer may ask. Wait a few minutes, then try again.",
    "server": "Hugging Face has a problem on its side right now. Try again in a few minutes.",
    "offline": "{name} isn't fully downloaded yet and huggingface.co couldn't be reached. Check your internet "
               "connection and try again.",
    "gguf_design": "WeightPad can't open {name}: this kind of .gguf model isn't supported yet. "
                   "Try a Llama, Qwen, Mistral, Phi or Gemma model instead.",
    "design": "WeightPad doesn't know how to open {name}. It may be too new or not a text model. "
              "Choose another model.",
    "damaged": "The files of {name} look damaged or incomplete. Remove the model and download it again.",
    "damaged_local": "The files of {name} look damaged or incomplete. Get a fresh copy and open that instead.",
    "missing": "Some files of {name} are missing. If you downloaded it, remove it and download it again.",
    "unknown": "WeightPad couldn't open {name}. Try again, and choose another model if it keeps happening.",
}
# Exception class names, because huggingface_hub 0.x, 1.x and 2.x use three different web libraries.
_OFFLINE = {"ConnectionError", "ConnectError", "TimeoutException", "ConnectTimeout", "ReadTimeout", "Timeout",
            "TimeoutError", "NetworkError", "TransportError", "ProxyError", "SSLError", "MaxRetryError",
            "NewConnectionError", "NameResolutionError", "ReadError", "RemoteProtocolError", "ProtocolError",
            "ChunkedEncodingError", "OfflineModeIsEnabled", "LocalEntryNotFoundError", "IncompleteSnapshotError",
            "gaierror"}


def _error_facts(err, model_id: str) -> tuple[set[str], set[int], set[int], str]:
    """(exception class names, web status codes, system error numbers, lower-case text) of an error."""
    names, statuses, numbers, texts = set(), set(), set(), []
    if isinstance(err, BaseException):
        chain = []
        while err is not None and err not in chain:
            chain.append(err)
            err = err.__cause__ or err.__context__
        for ex in chain:
            names |= {c.__name__ for c in type(ex).__mro__}
            status = getattr(getattr(ex, "response", None), "status_code", None)
            if isinstance(status, int):
                statuses.add(status)
            if isinstance(ex, OSError) and isinstance(ex.errno, int):
                numbers.add(ex.errno)
            texts.append(str(ex))
    else:
        texts.append(str(err))
        first = re.match(r"\s*(?:\w+\.)*(\w+)(?::|\s*$)", texts[0])
        if first:
            names.add(first.group(1))
    # Links and the model's own name can contain any word, so they mustn't take part in the matching.
    text = re.sub(r"https?://\S+", " ", "\n".join(texts))
    for own in filter(None, (model_id, system.last_part(model_id))):
        text = re.sub(rf"(?<!\w){re.escape(own)}(?!\w)", " ", text)
    text = text.lower()
    statuses |= {int(n) for n in re.findall(r"\b([45]\d\d) (?:client|server) error\b", text)}
    statuses |= {int(n) for n in re.findall(r"\bstatus(?: code)?:? ([45]\d\d)\b", text)}
    numbers |= {int(n) for n in re.findall(r"\[errno (\d+)\]", text)}
    return names, statuses, numbers, text


def error_kind(err, model_id: str = "") -> str:
    """Which entry of _MESSAGES explains an error: by its type and codes first, by its wording last."""
    names, statuses, numbers, text = _error_facts(err, model_id)

    def says(*phrases):
        return any(p in text for p in phrases)

    package = bool(names & {"ImportError", "ModuleNotFoundError"}) or says("pip install", "to be installed")
    if package and says("gguf"):
        return "gguf_package"
    if says("sentencepiece") and (package or says("installed")):
        return "tokenizer_package"
    if says("trust_remote_code", "execute the configuration file", "contains custom code"):
        return "custom_code"
    if names & {"MemoryError", "OutOfMemoryError"} or errno.ENOMEM in numbers or says(
            "can't allocate", "cannot allocate memory", "out of memory", "not enough memory"):
        return "memory"
    if numbers & {errno.ENOSPC, errno.EDQUOT} or says("no space left on device", "disk quota exceeded"):
        return "disk"
    if "GatedRepoError" in names or says("gated repo"):
        return "login"
    if "RepositoryNotFoundError" in names or says("is not a valid model identifier"):
        return "not_found"  # before 401: that's the answer for names that don't exist, too
    if 429 in statuses or says("too many requests"):
        return "rate_limit"
    if statuses & {401, 403}:
        return "login"
    if 404 in statuses:
        return "missing" if names & {"EntryNotFoundError", "RemoteEntryNotFoundError"} else "not_found"
    if any(s >= 500 for s in statuses):
        return "server"
    if names & _OFFLINE or says("couldn't connect to", "max retries exceeded", "failed to resolve", "timed out",
                                "offline mode", "name resolution", "network error", "error sending request",
                                "cannot find an appropriate cached snapshot"):
        return "offline"
    if "PermissionError" in names or numbers & {errno.EACCES, errno.EPERM, errno.EROFS} or says(
            "permission denied", "read-only file system"):
        return "permission"
    if "UnpicklingError" in names or says("use_safetensors", "weights_only", "vulnerability issue in `torch.load`"):
        return "pickle"
    if says("not supported") and says("gguf", "architecture"):
        return "gguf_design"
    if says("does not recognize this architecture", "unrecognized"):
        return "design"
    if package:
        return "package"
    if names & {"SafetensorError", "JSONDecodeError", "EOFError"} or says(
            "deserializing header", "unexpected end", "end of file", "gguf magic", "size mismatch", "corrupt",
            "incomplete", "not a valid json file"):
        return "damaged"
    if names & {"FileNotFoundError", "EntryNotFoundError"} or says(
            "no such file", "no file named", "not found", "does not appear to have"):
        return "missing"
    return "unknown"


# These carry a sentence for the user already (LoadError is model_store's).
_PLAIN = ("SourceError", "NotATextModel", "Unfinished", "LoadError")


def friendly_error(err, model_id: str) -> str:
    """Turn an exception, or its text as "Type: message", into a sentence or two anyone can act on."""
    if type(err).__name__ in _PLAIN:
        return str(err)
    first, colon, message = str(err).partition(": ")
    if isinstance(err, str) and colon and first in _PLAIN:
        return message
    kind = error_kind(err, model_id)
    is_local = system.is_path(model_id)
    if kind == "damaged" and is_local:
        kind = "damaged_local"
    whole_name = kind in ("login", "not_found") and not is_local
    return _MESSAGES[kind].format(name=model_id if whole_name else system.last_part(model_id))


def estimate_params(model_id: str) -> int | None:
    """Best guess of a model's parameter count without loading it (None if unknown)."""
    for e in CATALOG:
        if e.model_id == model_id:
            return e.params
    try:
        src = parse(model_id)
    except SourceError:
        return None
    try:
        if src.kind == "gguf_file":
            return _gguf_size(Path(src.ref))[0]
        folder = Path(src.ref) if src.kind == "folder" else _snapshot(src.ref)
        if folder is None:
            return None
        if src.kind == "hub_gguf":
            return _gguf_size(folder / src.file)[0]
        return _folder_params(folder, read_json(folder / "config.json"))
    except OSError:
        return None
