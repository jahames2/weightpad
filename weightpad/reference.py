# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Another model to compare the open one with, read from its files one table at a time.

The health check uses this to look into any model. For a comparison in the chat, examine() makes sure that a second
model is built exactly like the open one, so that its numbers can take the place of the open model's for a while
(ModelStore.second_weights) and give the replies it would give by itself. It is only ever read: nothing of it gets
into the edits, a preset or a saved model.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch

from . import models, system
from .diff import check_cancel
from .models import WEIGHTS_INDEX, SourceError
from .prompting import config_limit
from .scoring import AnalysisError, cant_score, is_plain

_WRAPPERS = re.compile(r"^(?:base_model\.model\.)?(?:model\.|transformer\.)?")  # some programs save without these
FIRST, LAST = "embed_tokens.weight", "lm_head.weight"  # many models use their first table as the last, too

# Settings that play no part in how a reply is worked out, or that the checks below look at in another way.
_NO_MATTER = {"use_cache", "bos_token_id", "eos_token_id", "pad_token_id", "tie_word_embeddings", "initializer_range",
              "pretraining_tp", "attention_dropout", "resid_pdrop", "embd_pdrop",
              "use_sliding_window", "max_window_layers", "no_rope_layer_interval"}  # layer_types says what they lead to
_LENGTHS = {"max_position_embeddings", "original_max_position_embeddings"}
_ROPE_WITHOUT_LENGTH = ("default", "linear", "llama3")  # the others also calculate with the model's longest text


# --------------------------------------------------------------------------- finding the files
def table_files(where: str) -> tuple[str, list[Path]]:
    """A name to show, and the .safetensors files, of a folder, a file or a downloaded model."""
    try:
        path = models.folder_of(where)
    except SourceError as ex:
        raise AnalysisError(str(ex)) from None
    if path is None:
        raise AnalysisError(f"“{where}” isn't on this computer. Download it in the Models window first, then check it.")
    name = system.last_part(where)
    try:
        if path.is_file():
            return name, [_checked_file(path)]
        if path.is_dir():
            return name, _files_in(path)
    except OSError as ex:
        raise AnalysisError(f"“{name}” can't be read: {ex.strerror or ex}. Check that you may open it, then try "
                            "again.") from None
    raise AnalysisError(f"“{path}” isn't there any more. It may have been moved or deleted. Choose it again.")


def _checked_file(path: Path) -> Path:
    if path.suffix.lower() == ".safetensors":
        return path
    if path.suffix.lower() == ".gguf":
        raise AnalysisError(f"“{path.name}” is a .gguf file, and its numbers are packed. Open it in WeightPad, then "
                            "check the open model.")
    raise AnalysisError(f"“{path.name}” can't be checked. Choose a model folder or a .safetensors file.")


def _files_in(folder: Path) -> list[Path]:
    need, missing = models.weight_files(folder)
    if need and [f for f in missing if f != WEIGHTS_INDEX]:
        raise AnalysisError(f"“{folder.name}” isn't complete: {len(missing)} of its files are missing, such as "
                            f"{missing[-1]}. Finish the download, or copy the missing files into the folder.")
    files = [folder / f for f in need] or sorted(folder.glob("*.safetensors"))  # such as adapter_model.safetensors
    if files:
        return files
    if any(folder.glob("*.gguf")):
        raise AnalysisError(f"“{folder.name}” holds a .gguf file, and its numbers are packed. Open it in WeightPad, "
                            "then check the open model.")
    raise AnalysisError(f"“{folder.name}” has no .safetensors files, so there is nothing to check. Choose the folder "
                        "that holds the model's own files.")


# ------------------------------------------------------------------------------ reading tables
class Tables:
    """The tables of a model by name, one at a time. read() returns None for numbers in a packed form."""

    def __init__(self, name: str, sizes: dict[str, list[int]], read):
        self.name, self.sizes, self.read = name, sizes, read
        self._short: dict[str, str | None] = {}
        for full in sizes:
            key = short(full)
            self._short[key] = None if key in self._short else full  # two of them: can't tell which is meant

    def partner(self, name: str) -> str | None:
        """The table that `name` in another version of this model belongs to."""
        found = name if name in self.sizes else self._short.get(short(name))
        if found is None and short(name) == LAST:
            found = self._short.get(FIRST) or self._short.get("wte.weight")
        return found


def short(name: str) -> str:
    return _WRAPPERS.sub("", name)


@contextmanager
def open_files(where: str):
    from safetensors import SafetensorError, safe_open

    name, files = table_files(where)
    handles, home, sizes = [], {}, {}
    try:
        for file in files:
            try:
                handle = safe_open(str(file), framework="pt")
                handles.append(handle.__enter__())
                for table in handle.keys():
                    home[table], sizes[table] = handle, list(handle.get_slice(table).get_shape())
            except (SafetensorError, OSError, ValueError):
                raise AnalysisError(f"“{file.name}” is damaged or was only partly downloaded, so it can't be read. "
                                    "Get a fresh copy of it.") from None
        if not sizes:
            raise AnalysisError(f"“{name}” holds no tables of numbers. Choose another file.")

        def read(table: str) -> torch.Tensor | None:
            try:
                t = home[table].get_tensor(table)
            except (SafetensorError, OSError) as ex:
                raise AnalysisError(f"“{table}” in “{name}” can't be read. Get a fresh copy of the model. "
                                    f"({ex})") from None
            return t if t.is_floating_point() else None

        yield Tables(name, sizes, read)
    finally:
        for handle in handles:
            handle.__exit__(None, None, None)


# --------------------------------------------------------------------------- a second model
@dataclass(frozen=True, eq=False)
class SecondModel:
    """A model that fits the open one, as examine() found it."""
    where: str                               # what the user chose: a model id or a folder
    name: str
    folder: Path
    files: tuple[tuple[Path, int, int], ...]  # each with its size and time, to notice when one is replaced
    partners: dict[str, str]                 # the open model's tables, and what they are called here
    generation: object                       # its own GenerationConfig, which says how its replies end
    limit: int | None                        # how many tokens it can read at once
    same_format: bool                        # it expects a chat to be written down the way the open model does
    warning: str = ""                        # anything else to know about its replies

    @property
    def key(self) -> str:
        """Names its numbers: the same when the same files are chosen again."""
        return hashlib.blake2b(repr((str(self.folder), self.files)).encode(), digest_size=16).hexdigest()

    def check_files(self):
        """Raise AnalysisError if the files aren't the ones that were examined."""
        if stamps(path for path, _size, _time in self.files) != self.files:
            raise AnalysisError(f"The files of “{self.name}” were moved, deleted or changed since you chose it. Choose "
                                "it again under View → Compare with another model, or stop comparing with it.")

    @contextmanager
    def reading(self):
        """`with second.reading() as read`: read(name) gives its numbers for a table of the open model."""
        self.check_files()
        with open_files(str(self.folder)) as tables:
            def read(name: str) -> torch.Tensor:
                t = tables.read(self.partners[name])
                if t is None:
                    raise packed(self.name)
                return t

            yield read


@dataclass(frozen=True)
class Names:
    """What the two sides of a comparison are called. "edited" is the open model, and "original" is what it is compared
    with: its own original numbers, or a second model."""
    edited: str = "Edited model"         # as a title
    original: str = "Original model"
    said_edited: str = "your edited model"  # inside a sentence
    said_original: str = "the original"
    second: str = ""                     # the second model's key
    note: str = ""                       # what to know about the second model's replies

    def title(self, role: str) -> str:
        return getattr(self, role)

    def said(self, role: str) -> str:
        return getattr(self, f"said_{role}")

    def start(self, role: str) -> str:
        """The same as said(), at the start of a sentence."""
        said = self.said(role)
        return said[0].upper() + said[1:] if said.startswith(("the ", "your ")) else said  # a name stays as it is

    def answer(self, role: str) -> str:
        """The title of an answer."""
        return f"{self.title(role)}: the answer" if self.second else f"{self.title(role)}'s answer"


def both_can_read(store, most: int) -> int:
    """How many tokens the open model and what it is compared with can both read at once, up to `most`."""
    limits = config_limit(store.model.config), store.second.limit if store.second else None
    return min(most, *(n for n in limits if n)) if any(limits) else most


def names_of(store) -> Names:
    """The names for a comparison that starts now."""
    second = store.second
    if second is None:
        return Names()
    edited = bool(store.edited_names())
    mine, other = opened_name(store), second.name
    note = "" if second.same_format else (
        f"{other} expects chats in another format. Here both models get the open model's, so it may answer a little "
        "differently than it does by itself.")
    note = " ".join(filter(None, (note, second.warning)))
    return Names(f"{mine}, with your edits" if edited else mine, other if other != mine else f"{other} (second model)",
                 "your edited model" if edited else _short_name(mine),
                 _short_name(other) if other != mine else "the second model", second.key, note)


def _short_name(name: str) -> str:
    return name if len(name) <= 40 else f"{name[:22]}…{name[-17:]}"


def stamps(paths) -> tuple[tuple[Path, int, int], ...]:
    out = []
    for path in paths:
        try:
            st = path.stat()
        except OSError:
            out.append((path, -1, -1))
        else:
            out.append((path, st.st_size, st.st_mtime_ns))
    return tuple(out)


def packed(name: str) -> AnalysisError:
    return AnalysisError(f"The numbers of “{name}” are packed (quantized), so they can't be compared. Choose the "
                         "version of this model that isn't packed.")


def cant_compare(store) -> str | None:
    """Why the open model can't be compared with a second one, as a plain sentence, or None if it can."""
    if store.loaded and not is_plain(store.model):
        return ("This kind of model can't be compared with a second one yet. It works with Llama, Mistral, Phi 3, "
                "Qwen 2, Qwen 3 and SmolLM models.")
    return cant_score(store)


def _is_gguf(name: str) -> AnalysisError:
    return AnalysisError(f"“{name}” is a .gguf file. The second model has to be a folder with .safetensors files. "
                         "Look for that version of it, which most model pages offer too.")


def _folder(where: str) -> tuple[str, Path]:
    """The name and folder of a complete model, or of a LoRA, on this computer that is stored as .safetensors files."""
    if where.lower().endswith(".gguf"):
        raise _is_gguf(system.last_part(where))
    try:
        path = models.folder_of(where)
        if path is None:
            raise AnalysisError(f"“{where}” isn't on this computer. Download it in the Models window first, then "
                                "choose it here.")
        if path.suffix.lower() == ".safetensors" and path.is_file():
            path = path.parent
        if models.is_lora(path):
            return path.name, path
        name = path.name if system.is_path(where) else system.last_part(where)
        if not path.is_dir():
            raise AnalysisError(f"“{path}” isn't there any more. It may have been moved or deleted. Choose it again.")
        if not (path / "config.json").is_file():
            if any(path.glob("*.gguf")):
                raise _is_gguf(name)
        models.check_folder(path, name)
    except SourceError as ex:
        raise AnalysisError(str(ex)) from None
    except OSError as ex:
        raise AnalysisError(f"“{where}” can't be read: {ex.strerror or ex}. Check that you may open it, then try "
                            "again.") from None
    return name, path


def _config(name: str, folder: Path):
    """Its settings as transformers reads them: different spellings of the same setting have become one."""
    from transformers import AutoConfig

    try:
        config = AutoConfig.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    except (OSError, ValueError, KeyError, TypeError) as ex:
        raise AnalysisError(f"The settings file (config.json) of “{name}” can't be read. Get a fresh copy of the "
                            f"model. ({type(ex).__name__})") from None
    if getattr(config, "quantization_config", None):
        raise packed(name)
    return config


def _same_setting(a, b) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_setting(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(map(_same_setting, a, b))
    if isinstance(a, float) or isinstance(b, float):  # models calculate in 32 bits, and .gguf files store it like that
        try:
            return torch.tensor(a, dtype=torch.float32).equal(torch.tensor(b, dtype=torch.float32))
        except (TypeError, ValueError, RuntimeError):
            return False
    return a == b


def _different_setting(mine, theirs) -> str | None:
    """The first setting that makes two models of one kind calculate differently, or None if there is none."""
    from transformers import PreTrainedConfig

    known = type(mine)().to_dict().keys() - PreTrainedConfig().to_dict().keys() - _NO_MATTER
    rope = getattr(mine, "rope_parameters", None) or {}
    if rope.get("rope_type", "default") in _ROPE_WITHOUT_LENGTH:
        known -= _LENGTHS
    a, b = mine.to_dict(), theirs.to_dict()
    return next((k for k in sorted(known) if not _same_setting(a.get(k), b.get(k))), None)


def _check_build(store, name: str, config):
    """Raise AnalysisError unless both models calculate in exactly the same way."""
    mine, opened = store.model.config, opened_name(store)
    advice = f"Choose the model that “{opened}” was trained from, or another one that was trained from the same model."
    if mine.model_type != config.model_type:
        raise AnalysisError(f"“{name}” is another kind of model ({config.model_type}) than “{opened}” "
                            f"({mine.model_type}), so their numbers don't match up. {advice}")
    for key, what in (("num_hidden_layers", "layers"), ("hidden_size", "numbers per word piece"),
                      ("vocab_size", "word pieces")):
        a, b = getattr(mine, key, None), getattr(config, key, None)
        if a != b:
            raise AnalysisError(f"“{name}” has {b:,} {what}, and “{opened}” has {a:,}. Only two models of the same "
                                f"size and build can be compared. {advice}")
    key = _different_setting(mine, config)
    if key:
        raise AnalysisError(f"“{name}” is built differently from “{opened}”: its setting “{key}” isn't the same. "
                            f"{advice}")


def opened_name(store) -> str:
    return system.last_part(store.model_id or "") or "the open model"


def check_words(store, name: str, folder: Path) -> bool:
    """Raise AnalysisError unless both know the same word pieces. Returns whether their chat formats are the same."""
    from transformers import AutoTokenizer

    try:
        tok = AutoTokenizer.from_pretrained(str(folder), local_files_only=True, trust_remote_code=False)
    except Exception as ex:  # noqa: BLE001 - it raises all kinds of errors
        raise AnalysisError(f"The tokenizer files of “{name}” can't be read. Get a fresh copy of the model. "
                            f"({type(ex).__name__})") from None
    if tok.get_vocab() != store.tokenizer.get_vocab():
        raise AnalysisError(f"“{name}” and “{opened_name(store)}” cut text into different word pieces, so they can't "
                            "read the same chat. Choose a model that uses the same ones, such as the one that "
                            f"“{opened_name(store)}” was trained from.")
    return tok.chat_template == store.tokenizer.chat_template


def _partners(store, tables: Tables, config, cancel) -> dict[str, str]:
    """The table of the second model that belongs to each table of the open one."""
    out = {name: tables.partner(name) for name in store.params}
    wrong = [n for n, p in store.params.items() if out[n] is None or tables.sizes[out[n]] != list(p.shape)]
    own_last = next((t for t in tables.sizes if short(t) == LAST), None)
    if not own_last and config.tie_word_embeddings is False:
        wrong.append(LAST)
    if wrong:
        raise AnalysisError(f"“{tables.name}” has no table that fits “{wrong[0]}”"
                            f"{f' and {len(wrong) - 1:,} others' if len(wrong) > 1 else ''}. Its files may be "
                            "incomplete: get a fresh copy, or choose another model.")
    if own_last and not any(short(n) == LAST for n in store.params):  # here one table does both jobs
        first = tables.partner(FIRST)
        check_cancel(cancel)
        a, b = tables.read(first), tables.read(own_last)
        if a is None or b is None:
            raise packed(tables.name)
        if a.shape != b.shape or not torch.equal(a, b.to(a.dtype)):
            raise AnalysisError(f"“{tables.name}” uses separate tables for reading and for writing words, and "
                                f"“{opened_name(store)}” uses one table for both. Close this window, open "
                                f"“{tables.name}” instead, and compare it with “{opened_name(store)}”.")
    return out


def _generation(folder: Path, config):
    """How its replies end, read the way transformers does it when it opens a model."""
    from transformers import GenerationConfig

    try:
        return GenerationConfig.from_pretrained(str(folder), local_files_only=True)
    except (OSError, ValueError, TypeError):
        return GenerationConfig.from_model_config(config)


def _ends(generation) -> list[int]:
    ends = generation.eos_token_id
    return list(ends) if isinstance(ends, (list, tuple)) else [] if ends is None else [ends]


def examine(store, where: str, progress=None, cancel=None) -> SecondModel:
    """Check that the model `where` (a model id, or a folder) can be compared with the open one, and look at every
    number of it. A LoRA is worked into the open model. Raises AnalysisError, with what to do, if it can't be compared.
    The caller holds the open model's lease."""
    problem = cant_compare(store)
    if problem:
        raise AnalysisError(problem)
    name, folder = _folder(where)
    if models.is_lora(folder):
        from .lora import examine_lora

        return examine_lora(store, where, folder, progress, cancel)
    config = _config(name, folder)
    _check_build(store, name, config)
    same_format = check_words(store, name, folder)
    check_cancel(cancel)
    store.check_room_for_second(name)
    generation = _generation(folder, config)
    if not same_format:  # it is asked in the open model's format, so it may also end a reply the way that one does
        generation.eos_token_id = list(dict.fromkeys(_ends(generation) + _ends(store.model.generation_config))) or None
    settings = [p for p in (folder / "config.json", folder / "generation_config.json") if p.is_file()]
    files = stamps(table_files(str(folder))[1] + settings)
    with open_files(str(folder)) as tables:
        tables.name = name  # a downloaded model's folder is only called after its version
        partners = _partners(store, tables, config, cancel)
        for i, table in enumerate(dict.fromkeys(partners.values())):
            check_cancel(cancel)
            if progress:
                progress(i, len(partners), "")
            t = tables.read(table)
            if t is None:
                raise packed(name)
            if not math.isfinite(t.sum(dtype=torch.float64).item()):
                raise AnalysisError(f"“{name}” is broken: some of its numbers are NaN or infinity, so its replies "
                                    "would be nonsense. Tools → Model health check shows how bad it is. Get a fresh "
                                    "copy, or choose another model.")
    return SecondModel(where, name, folder, files, partners, generation, config_limit(config), same_format)


# ----------------------------------------------------------------- which models to offer
def _settings(where: str) -> dict:
    """A model's config.json as it is, or {} if there is none to read."""
    try:
        folder = models.folder_of(where)
        found = json.loads((folder / "config.json").read_text(encoding="utf-8")) if folder else {}
    except (OSError, ValueError, RecursionError):  # SourceError is a ValueError
        return {}
    return found if isinstance(found, dict) else {}


def might_fit(store, where: str) -> bool:
    """Whether a model looks as if it could be compared with the open one. Quick: it reads no numbers."""
    theirs, mine = _settings(where), store.model.config
    return all(theirs.get(k) == getattr(mine, k, None)
               for k in ("model_type", "num_hidden_layers", "hidden_size", "vocab_size"))


def trained_from(store) -> str | None:
    """The Hugging Face name of the model that the open one says it was made from, if its files tell."""
    name = _settings(store.model_id or "").get("_name_or_path")
    return name if isinstance(name, str) and models.REPO_RE.match(name) and name != store.model_id else None
