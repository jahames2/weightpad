# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Whether a model is healthy: broken numbers, blank tables, and how much its training really changed.

It works on the open model, and on model folders and .safetensors files without opening them. Files are read one
table at a time, so a model that is far too big to be opened can still be checked.

Most models are published in 16 bits. If the one it was trained from is stored more finely, or in another 16-bit
type, saving alone moves nearly every number a little. So the older numbers are first rounded the way the newer ones
were, and only what is left counts as a change.
"""
from __future__ import annotations

import math
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch

from . import models, system
from .diff import PIECE, check_cancel
from .model_store import layer_of
from .models import SPLIT_RE, WEIGHTS_INDEX, SourceError
from .scoring import AnalysisError

HARDLY = 0.001   # training that moved the numbers by a smaller share than this did next to nothing
A_LOT = 0.5      # more than this is no longer one model trained a bit further
STEP = 1000      # progress is counted in thousands, because Qt's whole numbers end at two billion
TRY = 16         # pieces that are read to find out how long everything will take
_WRAPPERS = re.compile(r"^(?:base_model\.model\.)?(?:model\.|transformer\.)?")  # some programs save without these
OPEN = "The open model"
_ROUNDED = (torch.bfloat16, torch.float16)


@dataclass
class TableCheck:
    name: str
    shape: list[int]
    count: int
    nan: int = 0
    infinite: int = 0
    same: float | None = None  # the number that every cell of this table holds, if it is the same one everywhere

    @property
    def broken(self) -> int:
        return self.nan + self.infinite

    @property
    def blank(self) -> bool:
        """A real table of one repeated number. In a single row, such as a bias, that is quite normal."""
        return self.same is not None and sum(n > 1 for n in self.shape) > 1


@dataclass
class Change:
    """What the training did to one layer, or to one table outside the layers."""
    layer: int | None
    name: str                 # of the first table in it
    count: int = 0            # numbers compared
    changed: int = 0          # of those, the ones that differ
    squares: float = 0.0      # of the differences, added up
    before: float = 0.0       # the same of the numbers they were trained from
    broken: bool = False      # NaN or infinity on either side: there is no distance to those

    @property
    def share(self) -> float | None:
        """The size of the change compared with the size of the numbers: 0.02 is 2%. None if it can't be told."""
        if self.broken:
            return None
        if not self.before:
            return 0.0 if not self.squares else None
        return math.sqrt(self.squares / self.before)


@dataclass
class HealthResult:
    subject: str                    # what was checked, as a name
    base: str | None = None         # what it was compared with
    opened: bool = False            # it was the open model
    edited: bool = False            # and that had edits
    rounded: bool = False           # it came from a .gguf file, whose numbers are usually rounded a lot
    tables: list[TableCheck] = field(default_factory=list)
    changes: list[Change] = field(default_factory=list)  # layers in order, then the rest; empty without a base
    alone: list[str] = field(default_factory=list)       # tables that have no partner in the base
    packed: list[str] = field(default_factory=list)      # tables in a form that can't be looked into

    @property
    def broken(self) -> list[TableCheck]:
        return [t for t in self.tables if t.broken]

    @property
    def blank(self) -> list[TableCheck]:
        return [t for t in self.tables if t.blank]

    @property
    def count(self) -> int:
        return sum(t.count for t in self.tables)

    @property
    def layers(self) -> list[Change]:
        return [c for c in self.changes if c.layer is not None]

    @property
    def total(self) -> Change:
        """All changes together."""
        out = Change(None, "")
        for c in self.changes:
            out.count, out.changed = out.count + c.count, out.changed + c.changed
            out.squares, out.before = out.squares + c.squares, out.before + c.before
            out.broken |= c.broken
        return out

    @property
    def verdict(self) -> str:
        """"broken", "blank", "unchanged" (the training did next to nothing) or "healthy"."""
        if self.broken:
            return "broken"
        if self.blank:
            return "blank"
        if self.changes and self.total.share is not None and self.total.share < HARDLY:
            return "unchanged"
        return "healthy"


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
class _Tables:
    """The tables of a model by name, one at a time. read() returns None for numbers in a packed form."""

    def __init__(self, name: str, sizes: dict[str, list[int]], read):
        self.name, self.sizes, self.read = name, sizes, read
        self._short: dict[str, str | None] = {}
        for full in sizes:
            short = _short(full)
            self._short[short] = None if short in self._short else full  # two of them: can't tell which is meant

    def partner(self, name: str) -> str | None:
        """The table that `name` in another version of this model belongs to."""
        found = name if name in self.sizes else self._short.get(_short(name))
        if found is None and _short(name) == "lm_head.weight":  # many models use their first table as the last, too
            found = self._short.get("embed_tokens.weight") or self._short.get("wte.weight")
        return found


def _short(name: str) -> str:
    return _WRAPPERS.sub("", name)


@contextmanager
def _open_files(where: str):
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

        yield _Tables(name, sizes, read)
    finally:
        for handle in handles:
            handle.__exit__(None, None, None)


@contextmanager
def _tables(store, where: str | None):
    """The tables of `where`, or of the open model if that is None."""
    if where is not None:
        with _open_files(where) as tables:
            yield tables
        return
    if not store.loaded:
        raise AnalysisError("No model is open. Choose a model folder or a .safetensors file to check.")
    problem = store.damage_text()
    if problem:
        raise AnalysisError(problem)
    yield _Tables(system.last_part(store.model_id or "") or OPEN, {n: list(p.shape) for n, p in store.params.items()},
                  lambda name: store.as_2d(name).reshape(store.params[name].shape))


# -------------------------------------------------------------------------------- the check
def check_table(name: str, t: torch.Tensor, cancel=None) -> TableCheck:
    out, low, high = TableCheck(name, list(t.shape), t.numel()), math.inf, -math.inf
    for part in t.reshape(-1).split(PIECE) if out.count else ():
        check_cancel(cancel)
        part = part.float()
        if not math.isfinite(part.sum().item()):  # rare, and also true for very large numbers
            nan = int(part.isnan().sum())
            out.nan, out.infinite = out.nan + nan, out.infinite + int((~part.isfinite()).sum()) - nan
        if not out.broken:
            a, b = part.aminmax()
            low, high = min(low, a.item()), max(high, b.item())
    if out.count > 1 and not out.broken and low == high:
        out.same = low
    return out


def broken_tables(store, cancel=None) -> list[TableCheck]:
    """Only the open model's tables with broken numbers. Quick enough to do it whenever a model is opened."""
    out = []
    for name, p in store.params.items():
        check_cancel(cancel)
        if not math.isfinite(p.data.sum().item()):
            table = check_table(name, p.data, cancel)
            if table.broken:
                out.append(table)
    return out


def _compare(change: Change, now: torch.Tensor, then: torch.Tensor, cancel):
    """Add what is different between two versions of a table to `change`."""
    for a, b in zip(now.reshape(-1).split(PIECE), then.reshape(-1).split(PIECE)):
        check_cancel(cancel)
        d, old, squares = _distance(a, b.to(a.dtype))
        if squares:  # perhaps the newer numbers were rounded more than their file says: see the top of this file
            for dtype in _ROUNDED:
                if a.dtype != dtype and torch.equal(a.to(dtype).to(a.dtype), a):
                    other = _distance(a, b.to(dtype))
                    if other[2] < squares:
                        d, old, squares = other
        change.count += a.numel()
        if math.isfinite(squares):
            change.changed += int(torch.count_nonzero(d))
            change.squares += squares
            change.before += torch.dot(old, old).item()
        else:
            change.changed += int(((a != b) & ~(a.isnan() & b.isnan())).sum())
            change.broken = True


def _distance(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float]:
    """The differences, the older numbers, and the sum of the squares of the differences."""
    b = b.double()
    d = a.double() - b
    return d, b, torch.dot(d, d).item()


def _same_part(now: torch.Tensor, then: torch.Tensor, layer: int | None):
    """The parts of two tables that belong together, or None. Training can add words to the end of a word table."""
    if now.shape == then.shape:
        return now, then
    if layer is None and now.dim() == then.dim() == 2 and now.shape[1] == then.shape[1]:
        rows = min(now.shape[0], then.shape[0])
        return now[:rows], then[:rows]
    return None


def check(store, where: str | None = None, base: str | None = None, progress=None, cancel=None) -> HealthResult:
    """Look at every number of `where` (None: the open model with its edits), and compare it with `base` if given.

    Both are a folder, a .safetensors file or the name of a downloaded model. `progress` has the shape of Job.report.
    The caller holds the model's lease if it is the open one.
    """
    with _tables(store, where) as tables:
        if base is None:
            return _check(store, tables, None, where, progress, cancel)
        with _open_files(base) as older:
            return _check(store, tables, older, where, progress, cancel)


def _check(store, tables: _Tables, older: _Tables | None, where, progress, cancel) -> HealthResult:
    opened = where is None
    out = HealthResult(tables.name, older.name if older else None, opened,
                       opened and any(store.is_changed(n) for n in store.edited_names()))
    out.rounded = opened and (store.model_id or "").lower().endswith(".gguf")
    changes: dict = {}
    total, done = sum(map(math.prod, tables.sizes.values())), 0
    for name, shape in tables.sizes.items():
        check_cancel(cancel)
        if progress:
            progress(done // STEP, max(1, total // STEP), name)
        done += math.prod(shape)
        now = tables.read(name)
        if now is None:
            out.packed.append(name)
            continue
        out.tables.append(check_table(name, now, cancel))
        if older is None or not now.numel():
            continue
        partner, layer = older.partner(name), layer_of(name)
        then = older.read(partner) if partner else None
        pair = _same_part(now, then, layer) if then is not None else None
        if pair is None:
            out.alone.append(name)
            continue
        change = changes.setdefault(name if layer is None else layer, Change(layer, name))
        _compare(change, *pair, cancel)
    if not out.tables:
        raise AnalysisError(f"All numbers in “{tables.name}” are packed (quantized), and WeightPad can't look into "
                            "those. Choose the version of the model that isn't packed.")
    if older and len(out.alone) * 2 > len(out.tables):
        raise AnalysisError(f"“{tables.name}” and “{older.name}” are built differently: most of their tables don't "
                            "match. Choose the model that this one was really trained from.")
    out.changes = sorted(changes.values(), key=lambda c: math.inf if c.layer is None else c.layer)
    if progress:
        progress(max(1, total // STEP), max(1, total // STEP), "")
    return out


def estimate_seconds(store, where: str | None = None, base: str | None = None, cancel=None) -> float:
    """About how long check() will take, from a few pieces of the biggest table. Also finds most problems early."""
    with _tables(store, where) as tables:
        sizes = {name: math.prod(shape) for name, shape in tables.sizes.items()}
        name = max(sizes, key=sizes.__getitem__)
        start = time.perf_counter()
        now = tables.read(name)
        if now is None:
            return 1.0  # packed: there is hardly anything to look at
        some = now.reshape(-1)[:TRY * PIECE]
        check_table(name, some, cancel)
        if base is not None:
            with _open_files(base) as older:
                partner = older.partner(name)
                then = older.read(partner) if partner else None
                if then is not None:
                    then = then.reshape(-1)[:some.numel()]
                    _compare(Change(None, name), some[:then.numel()], then, cancel)
        return (time.perf_counter() - start) * sum(sizes.values()) / max(1, some.numel())


# ------------------------------------------------------------------------------------ words
def percent(share: float) -> str:
    """0.0213 -> 2.1%. Small ones keep enough digits to be told apart."""
    if not share:
        return "0%"
    if share < 0.00001:
        return "less than 0.001%"
    if share < 0.01:
        return f"{100 * share:.2g}%"
    return f"{100 * share:.1f}%" if share < 0.0995 else f"{100 * share:,.0f}%"


def _some(n: int, whole: int, what: str) -> str:
    """"all 290 tables", "1 of 290 tables"."""
    if n == whole:
        return f"all {whole:,} {what}s" if whole > 1 else f"its only {what}"
    return f"{n:,} of its {whole:,} {what}s"


def kinds(tables: list[TableCheck]) -> str:
    """"NaN", "infinity" or "NaN and infinity"."""
    names = [word for word, there in (("NaN", any(t.nan for t in tables)),
                                      ("infinity", any(t.infinite for t in tables))) if there]
    return " and ".join(names)


def damage(broken: list[TableCheck], tables: int, numbers: int) -> str:
    """How bad it is: "Every one of its 494,032,768 numbers is broken (NaN)."""
    n = sum(t.broken for t in broken)
    if n == numbers:
        return f"Every one of its {numbers:,} numbers is broken ({kinds(broken)})."
    return (f"{n:,} of its {numbers:,} numbers {'is' if n == 1 else 'are'} broken ({kinds(broken)}), in "
            f"{_some(len(broken), tables, 'table')}.")


def finding(result: HealthResult) -> str:
    """The verdict in one or two sentences."""
    if result.verdict == "broken":
        return f"This model is broken. {damage(result.broken, len(result.tables), result.count)}"
    if result.verdict == "blank":
        n = len(result.blank)
        zeros = all(t.same == 0 for t in result.blank)
        what = "nothing but zeros" if zeros else "the same number in every cell"
        return (f"Something is odd: {_some(n, len(result.tables), 'table')} {'holds' if n == 1 else 'hold'} {what}. "
                "No number is broken.")
    if result.verdict == "unchanged":
        if not result.total.changed:
            return (f"This is the same model as {result.base}: every number that was compared is equal. No number is "
                    "broken.")
        return (f"This is practically the same model as {result.base}. The training changed its numbers by only "
                f"{percent(result.total.share)}. No number is broken.")
    text = "This model looks healthy: no number is broken, and no table is blank."
    share = result.total.share if result.changes else None
    if share is None:
        return text
    return f"{text} The training changed its numbers by {percent(share)}."


def advice(result: HealthResult) -> str:
    """What it means and what to do about it. Empty if there is nothing to do."""
    if result.verdict == "broken":
        cause = ("If one of your edits did this, undo it. If not, it came with the model" if result.edited else
                 "It can't be repaired from here, because nothing says what the numbers should be")
        return ("NaN and infinity are what is left when a calculation goes wrong. They spread through everything the "
                f"model works out, so even a few can ruin every reply. {cause}: get a fresh copy, or an earlier save "
                "from its training.")
    if result.verdict == "blank":
        return ("A table like that passes on nothing useful. Part of the training may not have been saved, or someone "
                "switched it off on purpose. Try the model in the chat, and compare it with a fresh copy.")
    if result.verdict == "unchanged":
        return ("Either the training did next to nothing, or the wrong file was saved, for example the model as it was "
                "before. If you trained an add-on (a LoRA), check that it was really merged into the model.")
    if result.changes and (result.total.share or 0) > A_LOT:
        return (f"That is a lot. Fine-tuning usually changes far less, so check that {result.base} is really the model "
                "this one was trained from.")
    return ""


def layers_text(result: HealthResult) -> str:
    """Which layers the training changed most and least. Empty if there is nothing to tell."""
    known = [c for c in result.layers if c.share is not None]
    if len(known) < 2 or not result.total.changed:
        return ""
    most, least = max(known, key=lambda c: c.share), min(known, key=lambda c: c.share)
    if most.share == least.share:
        return f"All layers changed equally, by {percent(most.share)}."
    return (f"Layer {most.layer} changed most ({percent(most.share)}), and layer {least.layer} least "
            f"({percent(least.share)}).")


def notes(result: HealthResult) -> list[str]:
    """Smaller things that are good to know, one sentence each."""
    out = []
    if result.verdict == "healthy":
        out.append("This check looks only at the numbers. It can't say how good the model's replies are.")
    if result.rounded and result.changes:
        out.append("The open model comes from a .gguf file. Most of those are rounded to save space, and that counts "
                   "as a change here too.")
    rows = [t for t in result.tables if t.same is not None and not t.blank]
    if rows:
        one = len(rows) == 1
        out.append(f"{len(rows):,} short list{'' if one else 's'} of numbers {'holds' if one else 'hold'} the same "
                   "number throughout. That is normal for some kinds of models.")
    if result.packed:
        one = len(result.packed) == 1
        out.append(f"{len(result.packed):,} table{'' if one else 's'} couldn't be checked, because "
                   f"{'its' if one else 'their'} numbers aren't ordinary decimal numbers.")
    if result.alone:
        one = len(result.alone) == 1
        out.append(f"{len(result.alone):,} table{'' if one else 's'} couldn't be compared, because {result.base} has "
                   f"no table that fits {'it' if one else 'them'}.")
    if not result.broken and any(c.broken for c in result.changes):
        out.append(f"{result.base} has broken numbers itself, so some layers couldn't be compared with it.")
    if result.edited:
        out.append("Your edits were part of this check. The model's own files are untouched.")
    if SPLIT_RE.search(result.subject):
        out.append("This file is one piece of a bigger model. Choose the folder to check all of it.")
    return out
