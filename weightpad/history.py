# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The exact arithmetic of edits, and what makes undoing them fast.

Every state of a tensor has an id: a hash of the edits that led to it from that tensor's original.
Edits are exact (random ones carry a seed), so for one tensor the same id always means the same
numbers, bit for bit. That is why kept copies never go stale: a copy is filed under the id of
its state, and undo looks for the newest one on the way to the state it wants. When there is
none, the tensor is worked out again from its original.

A random edit draws from one generator across all its tensors. To redo a single tensor, the
generator's position at the start of each tensor is remembered with the edit.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import OrderedDict
from typing import NamedTuple

import numpy as np
import torch

from .edits import CELL_MODES, WHOLE_OPS, clamp_ranges

CHUNK = 1 << 22      # numbers handled at a time, so big tensors need little extra memory
SMALL_PIECE = 1 << 16  # the same when memory has run out; a multiple of MIN_DRAW too
MIN_DRAW = 16        # torch draws normal numbers in blocks of 16; CHUNK must be a multiple of it
SMALL_COPY = 1 << 20  # bytes; dropping copies smaller than this frees next to nothing
ORIGINAL = b"original"  # id of a tensor nobody has edited


def table_shape(t: torch.Tensor) -> tuple[int, int]:
    """Rows and columns of a tensor shown as a table; single numbers and lists are one row."""
    rows = t.shape[0] if t.dim() > 1 else 1
    return rows, t.numel() // rows if rows else 0


def as_table(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(table_shape(t))


def chunks(n: int, piece: int | None = None):
    """(start, end) pairs covering n numbers, `piece` (or else CHUNK) at a time. Drawing random numbers
    piece by piece like this gives exactly what one big draw gives, as long as no piece is shorter than MIN_DRAW."""
    start = 0
    while start < n:
        end = start + (piece or CHUNK)
        if n - end < MIN_DRAW:
            end = n
        yield start, end
        start = end


# ----------------------------------------------------------------- compact copies
def packed_dtype(t: torch.Tensor) -> torch.dtype | None:
    """A 16-bit type that holds these 32-bit numbers without changing a single bit, if there is one.

    Most models are published in 16 bits, so their originals fit in half the memory.
    """
    if t.dtype != torch.float32:
        return None
    parts = t.view(-1).split(CHUNK)
    for dtype in (torch.bfloat16, torch.float16):
        if all(torch.equal(p.to(dtype).to(torch.float32).view(torch.int32), p.view(torch.int32)) for p in parts):
            return dtype
    return None


def pack(t: torch.Tensor) -> torch.Tensor:
    dtype = packed_dtype(t)
    return t.to(dtype) if dtype else t.clone()


# -------------------------------------------------------------------- edits
class Entry:
    """One edit in the list, tied to the open model: which tensors it changes and how to redo each."""

    def __init__(self, edit: dict, shapes: dict[str, tuple[int, int]]):
        self.edit = copy.deepcopy(edit)
        self.text = entry_text(edit)
        self.op = edit["op"]
        self.random = self.op in ("random_zero", "noise")
        self.ranges: list[tuple[int, int, int, int]] = []
        self.targets: list[tuple[str, int]] = []  # tensors of this model it changes, with their sizes
        self.keys: list[bytes] = []               # for each target: a hash of exactly what is done to it
        self._measured: dict[tuple[int, bytes], float | None] = {}  # (target, state id) -> spread or threshold
        if not edit.get("off"):
            self._bind(shapes)
        self._draws: list[torch.Tensor | None] = [None] * len(self.targets)

    def _bind(self, shapes):
        e = self.edit
        if self.op == "cells":
            number = CELL_MODES[e["mode"]]
            self.ranges = clamp_ranges(e["ranges"], shapes[e["tensor"]]) if e["tensor"] in shapes else []
            names, what = [e["tensor"]] if self.ranges else [], [e["mode"], number and e[number], self.ranges]
        else:
            number = WHOLE_OPS[self.op]
            names, what = e["targets"], [number and e[number], e.get("seed", 0) if self.random else None]
        h = hashlib.blake2b(json.dumps([self.op, what]).encode(), digest_size=16)
        for name in names:
            rows, cols = shapes.get(name, (0, 0))
            if rows * cols:
                self.targets.append((name, rows * cols))
                self.keys.append(h.digest())
                if self.random:  # what this one gets depends on how much was drawn before it
                    h.update(b"%d " % (rows * cols))

    # ---------------------------------------------------------------- random numbers
    def _draw(self, gen: torch.Generator, n: int) -> torch.Tensor:
        return (torch.randn if self.op == "noise" else torch.rand)(n, generator=gen)

    def _generator(self, index: int, piece: int | None = None) -> torch.Generator:
        """The generator as it was when this edit reached its index-th tensor."""
        gen = torch.Generator()
        at = next((i for i in range(index, 0, -1) if self._draws[i] is not None), 0)
        if at:
            gen.set_state(self._draws[at])
        else:
            gen.manual_seed(self.edit.get("seed", 0))
        for i in range(at, index):
            for a, b in chunks(self.targets[i][1], piece):
                self._draw(gen, b - a)
            self._draws[i + 1] = gen.get_state()
        return gen

    # --------------------------------------------------------------------- applying
    def apply(self, index: int, state: bytes, t: torch.Tensor, original: torch.Tensor,
              piece: int | None = None) -> None:
        """Do this edit's part on one tensor, in place. `state` is the id the tensor will have afterwards.

        A small `piece` needs next to no memory, is slower and gives the same numbers.
        """
        e, op = self.edit, self.op
        if op == "cells":
            self._apply_cells(as_table(t), as_table(original))
        elif op == "fill":
            t.fill_(_plain(e["value"]))
        elif op == "scale":
            t.mul_(_plain(e["factor"]))
        elif op == "restore":
            t.copy_(original)
        elif op == "prune":
            limit = self._measure((index, state), _prune_limit, t, e["fraction"])
            if limit is not None:
                for part in t.view(-1).split(piece or CHUNK):
                    part.masked_fill_(part.abs() <= limit, 0.0)
        else:
            amount = e["strength"] * self._measure((index, state), _spread, t) if op == "noise" else None
            gen, flat = self._generator(index, piece), t.view(-1)
            for a, b in chunks(flat.numel(), piece):
                drawn = self._draw(gen, b - a)
                if op == "noise":
                    flat[a:b].add_(drawn.mul_(amount))
                else:
                    flat[a:b].masked_fill_(drawn < e["fraction"], 0.0)
            if index + 1 < len(self.targets):
                self._draws[index + 1] = gen.get_state()

    def _apply_cells(self, table, original):
        mode = self.edit["mode"]
        for r0, r1, c0, c1 in self.ranges:
            block = table[r0:r1, c0:c1]
            if mode == "set":
                block.fill_(_plain(self.edit["value"]))
            elif mode == "scale":
                block.mul_(_plain(self.edit["value"]))
            else:
                block.copy_(original[r0:r1, c0:c1])

    def _measure(self, where, fn, *args):
        if where not in self._measured:
            self._measured[where] = fn(*args)
        return self._measured[where]


def entry_text(edit: dict) -> str:
    """Two edits with the same text are the same edit. Unlike ==, tells 0.0 from -0.0."""
    return json.dumps(edit, sort_keys=True, default=repr)


def _plain(number):
    """The number as torch takes it: whole ones only up to 64 bits."""
    return number if isinstance(number, float) or abs(number) < 2**63 else float(number)


def _spread(t: torch.Tensor) -> float:
    """Standard deviation, which sets how strong noise is. Broken numbers (NaN, infinity) don't count."""
    spread = _std(t)
    if not math.isfinite(spread):
        good = t[torch.isfinite(t)]
        if good.numel() < t.numel():
            return _std(good) if good.numel() else 0.0
    return spread


def _std(t: torch.Tensor) -> float:
    return t.float().std().item() if t.numel() > 1 else abs(t.item())


def _prune_limit(t: torch.Tensor, fraction: float) -> float | None:
    """Numbers at most this far from zero are the smallest `fraction` of the tensor."""
    k = int(t.numel() * fraction)
    if k < 1:
        return None
    if t.dtype == torch.bfloat16:  # NumPy doesn't know this type
        t = t.float()
    size = np.abs(t.view(-1).numpy())
    size.partition(k - 1)  # NaN counts as largest, so it is never pruned
    limit = float(size[k - 1])
    if math.isnan(limit):  # asked for more than there are real numbers: take all of those
        size = size[~np.isnan(size)]
        return float(size.max()) if size.size else None
    return limit


# ------------------------------------------------------------------ tensor states
class Link(NamedTuple):
    """One edit's effect on one tensor. A tensor's list of links leads from its original to now."""
    id: bytes  # the state after this edit
    entry: Entry
    index: int  # which of the edit's targets this tensor is


def extend(chain: list[Link], entry: Entry, index: int) -> None:
    before = chain[-1].id if chain else ORIGINAL
    chain.append(Link(hashlib.blake2b(before + entry.keys[index], digest_size=16).digest(), entry, index))


class Step(NamedTuple):
    """One press of Undo: the edits from position `keep` on were `removed` and became `added`."""
    keep: int
    removed: list[Entry]
    added: list[Entry]
    info: dict  # what to pass to describe()


class Blocks(NamedTuple):
    """The numbers a cell edit wrote over. Putting them back leads to the state `before`."""
    before: bytes
    saved: list[tuple[tuple[int, int, int, int], torch.Tensor]]

    def put_back(self, t: torch.Tensor) -> None:
        table = as_table(t)
        for (r0, r1, c0, c1), numbers in self.saved:
            table[r0:r1, c0:c1] = numbers


class CopyCache:
    """Copies that make undo fast, within a memory budget. Losing one only makes undo slower.

    Keys are ("whole", tensor, state): the tensor in that state,
    or ("cells", tensor, state): Blocks that lead back from that state.
    """

    def __init__(self):
        self.budget = 0
        self.used = 0
        self._step = 0
        self._items: OrderedDict[tuple, list] = OrderedDict()  # key -> [bytes, step, copy], oldest first

    def clear(self) -> None:
        self._items.clear()
        self.used = 0

    def begin_step(self, budget: int) -> None:
        self._step += 1
        self.budget = budget
        self._make_room(0)

    def get(self, key: tuple):
        item = self._items.get(key)
        return item[2] if item else None

    def keep(self, key: tuple, size: int, make) -> None:
        """Store make() if the budget allows it. Copies are optional, so running out of memory is fine."""
        if key in self._items:
            self._items[key][1] = self._step  # as good as new
            self._items.move_to_end(key)
        elif self._make_room(size):
            try:
                made = make()
            except (MemoryError, RuntimeError):
                return
            self._items[key] = [size, self._step, made]
            self.used += size

    def _make_room(self, size: int) -> bool:
        """Drop the oldest copies until `size` fits, but none made for the current step."""
        if size > self.budget:
            return False
        for smallest in (SMALL_COPY, 0):
            for key, (n, step, _made) in list(self._items.items()):
                if self.used + size <= self.budget:
                    return True
                if step != self._step and n >= smallest:
                    del self._items[key]
                    self.used -= n
        return self.used + size <= self.budget
