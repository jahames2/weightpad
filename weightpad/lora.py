# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""A LoRA as the second model: a small add-on from training, worked into the open model's original numbers.

A LoRA holds two thin tables for each table it changes. Multiplied with each other they give the change. That happens
here one table at a time, whenever the second model's numbers are read, so everything that compares two models works
with a LoRA too. The result is only ever read: like a blend it never becomes an edit, a preset or a saved model. LoRAs
that remove a model's safety training exist, so saving one inside a model has to come together with a check for that.

What the files hold is described by the PEFT library. A LoRA that uses something not known here is refused, because
its replies would be wrong without anyone noticing.
"""
from __future__ import annotations

import math
import re
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path

import torch

from . import models, system
from .diff import check_cancel
from .models import LORA_SETTINGS, LORA_WEIGHTS
from .prompting import config_limit
from .reference import FIRST, LAST, SecondModel, check_words, open_files, opened_name, packed, short, stamps
from .scoring import AnalysisError

_PART = re.compile(r"(.+)\.lora_(A|B|magnitude_vector)(?:\.default)?(?:\.weight)?")
_INNER = re.compile(r"\.(?:base_layer|modules_to_save(?:\.default)?)(?=\.(?:weight|bias)$)")  # whole tables
_PREFIX = "base_model.model."
# Ways to start the training that leave the model's own numbers alone. The others change them as well.
_STARTS = (None, True, False, "gaussian", "eva", "orthogonal")
# Settings that make a LoRA calculate in another way than the one below.
_OTHER_WAYS = ("alora_invocation_tokens", "arrow_config", "kasa_config", "layer_replication", "lora_bias",
               "monteclora_config", "target_parameters", "trainable_token_indices", "use_bdlora", "use_qalora",
               "velora_config")
_SIZE_MARKS = re.compile(r"(?:\.gguf|[-_.](?:i?q\d\w*|b?f16|f32|(?:unsloth-)?bnb-4bit|4bit|8bit|gguf))+$")


@dataclass(frozen=True)
class Change:
    """What a LoRA does to one table of the open model."""
    down: str | None = None       # its two thin tables: the change is up x down x scale
    up: str | None = None
    scale: float = 1.0
    lengths: str | None = None    # DoRA: how long each row is afterwards
    whole: str | None = None      # a whole table that takes the place of the model's own, before anything else


@dataclass(frozen=True, eq=False)
class LoraModel(SecondModel):
    """The open model's original numbers with a LoRA in them, as examine_lora() found it."""
    store: object = None
    changes: dict[str, Change] | None = None  # by the open model's names; the other tables stay as they are

    @contextmanager
    def reading(self):
        self.check_files()
        with open_files(str(self.folder / LORA_WEIGHTS)) as tables:
            def get(name: str) -> torch.Tensor:
                t = tables.read(name)
                if t is None:
                    raise packed(self.name)
                return t

            def read(name: str) -> torch.Tensor:
                change = self.changes.get(name)
                own = get(change.whole) if change and change.whole else self.store.original_numbers(name)
                return _worked_in(own, change, get) if change and change.up else own

            yield read


def _worked_in(own: torch.Tensor, change: Change, get) -> torch.Tensor:
    kind = torch.float32 if own.dtype in (torch.float16, torch.bfloat16) else own.dtype
    own = own.to(kind)
    out = torch.addmm(own, get(change.up).to(kind), get(change.down).to(kind), alpha=change.scale)
    if change.lengths:
        out *= (get(change.lengths).to(kind).reshape(-1) / torch.linalg.norm(out, dim=1)).unsqueeze(1)
    return out


# --------------------------------------------------------------------------- which model it belongs to
def _plain_name(name: str) -> str:
    """A model's name without what only says how its numbers are stored."""
    return _SIZE_MARKS.sub("", system.last_part(name).lower())


def belongs_to(store, base: str) -> bool:
    """Whether the open model goes by the name of the one a LoRA was trained on. Names can't prove it."""
    return bool(base) and _plain_name(base) == _plain_name(store.model_id or "")


def might_fit(store, where: str) -> bool:
    """Whether a model id or a folder stands for a LoRA that says it was trained on the open model."""
    try:
        folder = models.folder_of(where)
    except models.SourceError:
        return False
    return folder is not None and models.is_lora(folder) and belongs_to(store, models.lora_base(folder))


def _note(store, name: str, base: str) -> str:
    if not base or belongs_to(store, base):
        return ""
    return (f"{name} says it was made for {system.last_part(base)}, and {opened_name(store)} is open. If that is "
            "another model, these replies say little about it.")


# --------------------------------------------------------------------------- checking it
def _settings(name: str, folder: Path) -> dict:
    settings = models.read_json(folder / LORA_SETTINGS)
    if settings is None:
        raise AnalysisError(f"The settings file ({LORA_SETTINGS}) of “{name}” can't be read. Get a fresh copy of it.")
    kind = settings.get("peft_type")
    if kind != "LORA":
        raise AnalysisError(f"“{name}” is an add-on of another kind ({kind or 'it does not say which'}). WeightPad can "
                            "only read LoRAs that were saved with the PEFT library. Merge it into its model with the "
                            "program that made it, then choose the merged model.")
    start = settings.get("init_lora_weights")
    special = next((key for key in _OTHER_WAYS if settings.get(key)), None)
    if special is None and start not in _STARTS:
        special = f"init_lora_weights: {start}"
    if special:
        raise AnalysisError(f"“{name}” is a special kind of LoRA ({special}) that WeightPad can't calculate yet. Merge "
                            "it into its model with the program that made it, then choose the merged model.")
    return settings


def _number(name: str, value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AnalysisError(f"The settings file ({LORA_SETTINGS}) of “{name}” is damaged: its strength (lora_alpha) "
                            "isn't a number. Get a fresh copy of it.")
    return float(value)


def _scale(name: str, settings: dict, module: str, rank: int) -> float:
    alpha, special = settings.get("lora_alpha", 8), settings.get("alpha_pattern") or {}
    try:
        key = next((k for k in special.keys() if re.match(rf"(.*\.)?({k})$", module)), None)  # the way PEFT does it
    except (re.error, AttributeError, RecursionError):
        raise AnalysisError(f"The settings file ({LORA_SETTINGS}) of “{name}” is damaged. Get a fresh copy of "
                            "it.") from None
    alpha = _number(name, alpha if key is None else special[key])
    return alpha / (math.sqrt(rank) if settings.get("use_rslora") else rank)


def _changes(store, tables, settings: dict) -> dict[str, Change]:
    """What the LoRA does to each table of the open model. Raises AnalysisError if any part of it has no place."""
    name, opened = tables.name, opened_name(store)
    own = {short(n): n for n in store.params}
    parts, whole = {}, {}
    for table in tables.sizes:
        found = _PART.fullmatch(table)
        if found:
            parts.setdefault(found[1], {})[found[2]] = table
        else:
            whole[_INNER.sub("", table)] = table

    def misfit(table: str) -> AnalysisError:
        return AnalysisError(f"“{name}” doesn't fit “{opened}”: there is no place for its table “{table}”. "
                             + _advice(settings))

    out = {}
    for module, found in parts.items():
        target = short(f"{module}.weight")
        table = own.get(target)
        if table is None and target == LAST:
            raise AnalysisError(f"“{name}” changes only one of the two jobs that a table of “{opened}” does, reading "
                                "and writing words, so WeightPad can't calculate it. Merge it into its model with the "
                                "program that made it, then choose the merged model.")
        down, up, lengths = (found.get(k) for k in ("A", "B", "magnitude_vector"))
        if table is None or down is None or up is None:
            raise misfit(next(iter(found.values())))
        a, b, shape = tables.sizes[down], tables.sizes[up], list(store.params[table].shape)
        if len(a) != 2 or len(b) != 2 or not a[0] or a[0] != b[1] or [b[0], a[1]] != shape:
            raise misfit(down)
        if lengths and math.prod(tables.sizes[lengths]) != shape[0]:
            raise misfit(lengths)
        out[table] = Change(down, up, _scale(name, settings, module.removeprefix(_PREFIX), a[0]), lengths)
    if any(bool(c.lengths) != bool(settings.get("use_dora")) for c in out.values()):
        raise AnalysisError(f"“{name}” isn't complete, or its settings don't belong to it. Get a fresh copy of it.")
    for clean, table in whole.items():
        if ".lora_embedding_" in clean:
            raise AnalysisError(f"“{name}” changes the table that turns words into numbers, which WeightPad can't "
                                "calculate for a LoRA yet. Merge it into its model with the program that made it, then "
                                "choose the merged model.")
        target = short(clean)
        shared = target == LAST and LAST not in own  # one table does both jobs; _check_word_table() looks at that
        mine = own.get(FIRST if shared else target)
        if mine is None or tables.sizes[table] != list(store.params[mine].shape):
            raise misfit(table)
        if not shared:
            out[mine] = replace(out.get(mine, Change()), whole=table)
    if not out:
        raise AnalysisError(f"“{name}” holds nothing that changes a model. Choose another LoRA.")
    return out


def _advice(settings: dict) -> str:
    base = models.base_name(settings)
    return (f"It says it was made for {system.last_part(base)}: open that model, then choose the LoRA again."
            if base else "Open the model it was trained on, then choose the LoRA again.")


def _check_word_table(store, tables):
    """In a model that reads and writes words with one table, a LoRA can still bring one for each job. They have to be
    the same then, or one of them the model's own."""
    if any(short(n) == LAST for n in store.params):
        return
    found = {short(_INNER.sub("", t)): t for t in tables.sizes}
    first, last = found.get(FIRST), found.get(LAST)
    if not first and not last:
        return
    mine = next((n for n in store.params if short(n) == FIRST), None)
    a, b = ((tables.read(t) if t else store.original_numbers(mine)) for t in (first, last))
    if a is None or b is None:
        raise packed(tables.name)
    if a.shape != b.shape or not torch.equal(a.to(torch.float32), b.to(torch.float32)):
        raise AnalysisError(f"“{tables.name}” uses separate tables for reading and for writing words, and "
                            f"“{opened_name(store)}” uses one table for both. Merge it into its model with the program "
                            "that made it, then open the merged model.")


def _name(where: str, folder: Path) -> str:
    if not system.is_path(where):
        return system.last_part(where)
    return f"{folder.parent.name}/{folder.name}" if folder.name.startswith("checkpoint-") else folder.name


def examine_lora(store, where: str, folder: Path, progress=None, cancel=None) -> LoraModel:
    """Check that a LoRA fits the open model, and look at every number of it. Called by reference.examine()."""
    name = _name(where, folder)
    if not (folder / LORA_WEIGHTS).is_file():
        raise AnalysisError(f"“{name}” is a LoRA without a file called {LORA_WEIGHTS}, so there is nothing to read. "
                            "If it only has an older .bin file, that kind can hide harmful code. Look for a version "
                            "with .safetensors files, or finish the download.")
    settings = _settings(name, folder)
    same_format = True
    if any((folder / f).is_file() for f in ("tokenizer.json", "tokenizer.model", "vocab.json")):
        same_format = check_words(store, name, folder)
    check_cancel(cancel)
    store.check_room_for_second(name)
    files = stamps([folder / LORA_WEIGHTS, folder / LORA_SETTINGS])
    with open_files(str(folder / LORA_WEIGHTS)) as tables:
        tables.name = name
        changes = _changes(store, tables, settings)
        for i, table in enumerate(tables.sizes):
            check_cancel(cancel)
            if progress:
                progress(i, len(tables.sizes), "")
            t = tables.read(table)
            if t is None:
                raise packed(name)
            if not math.isfinite(t.sum(dtype=torch.float64).item()):
                raise AnalysisError(f"“{name}” is broken: some of its numbers are NaN or infinity, so its replies "
                                    "would be nonsense. Get a fresh copy, or choose another LoRA.")
        _check_word_table(store, tables)
    return LoraModel(where, name, folder, files, {n: n for n in store.params}, store.model.generation_config,
                     config_limit(store.model.config), same_format, _note(store, name, models.base_name(settings)),
                     store, changes)
