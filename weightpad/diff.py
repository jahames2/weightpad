# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What the edits really changed, tensor by tensor, and small pictures of a big tensor.

Everything reads the numbers through the store piece by piece, so it needs little extra memory
and is right even while Compare has swapped the original numbers in.

`cancel` is a function called between pieces. When it returns True the work ends with Cancelled;
it may also raise an exception of its own (Job.check does), which is passed on.
`progress(done, total, text)` has the shape of Job.report.

Each measurement also exists as a generator (..._steps) that pauses after every piece and returns the
result at the end, so the window can do a little of it at a time between two frames.
"""
from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import numpy as np
import torch

PIECE = 1 << 20  # numbers looked at together


class Cancelled(Exception):
    """The work was stopped because cancel() returned True."""


def check_cancel(cancel) -> None:
    if cancel is not None and cancel():
        raise Cancelled


def finish(steps, cancel=None):
    """Run a ..._steps generator to its end and return its result."""
    while True:
        check_cancel(cancel)
        try:
            next(steps)
        except StopIteration as end:
            return end.value


@dataclass
class TensorDiff:
    """How far one tensor is from its original.

    The sizes of the change leave out numbers that are or were NaN or infinity, because no
    distance can be given for those. They are None when that leaves nothing to measure.
    """
    name: str
    count: int                # numbers in the tensor
    changed: int              # numbers that differ from the original
    percent: float            # changed, as a percentage of count
    largest: float | None     # the biggest change of a single number, without its sign
    l2: float | None          # all changes together: the root of the sum of their squares
    relative: float | None    # l2 divided by the same measure of the original; None if that is all zeros
    nonfinite: int            # changed numbers that are now NaN or infinity

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BlockGrid:
    """A tensor's table shrunk to a few blocks. Each block shows its number furthest from zero, with its sign.

    A block holding NaN or infinity is None. The table's rows and columns are split as evenly as possible.
    """
    name: str
    table_rows: int
    table_cols: int
    values: list[list[float | None]]

    @property
    def rows(self) -> int:
        return len(self.values)

    @property
    def cols(self) -> int:
        return len(self.values[0]) if self.values else 0

    @property
    def largest(self) -> float:
        """The furthest any block is from zero: the end of a colour scale."""
        return max((abs(v) for row in self.values for v in row if v is not None), default=0.0)

    def cell_range(self, row: int, col: int) -> tuple[int, int, int, int]:
        """The table cells behind a block: first row, end row, first column, end column."""
        r, c = _edges(self.table_rows, self.rows), _edges(self.table_cols, self.cols)
        return int(r[row]), int(r[row + 1]), int(c[col]), int(c[col + 1])

    def to_dict(self) -> dict:
        return {**asdict(self), "rows": self.rows, "cols": self.cols, "largest": self.largest}


def numbers(store, name: str, original: bool = False) -> torch.Tensor:
    """All numbers of a tensor in one line: the edited ones, or the original ones (perhaps in 16 bits)."""
    kept = store.originals.get(name) if original else None
    return (store.as_2d(name) if kept is None else kept).reshape(-1)


# ----------------------------------------------------------------------- differences
# Everything here compares the edited numbers with the original ones. With `second` (a reference.SecondModel) it
# compares them with that model's numbers. The words stay the same: "changed" then means "not as in the second model".
@contextmanager
def _compared(store, second=None):
    """A function from a tensor's name to the numbers it is compared with, or to None where nothing can differ."""
    if second is None:
        yield store.originals.get  # nobody has edited the others
        return
    with second.reading() as read:
        def numbers_of(name):
            t, kind = read(name), store.params[name].dtype
            return t.to(kind) if t.dtype == torch.float64 else t  # as it calculates; the others fit exactly

        yield numbers_of


def tensor_diff(store, name: str, cancel=None, second=None) -> TensorDiff:
    return finish(tensor_diff_steps(store, name, second), cancel)


def tensor_diff_steps(store, name: str, second=None):
    with _compared(store, second) as other:
        return (yield from _tensor_steps(name, numbers(store, name), other(name)))


def _tensor_steps(name: str, now: torch.Tensor, then: torch.Tensor | None):
    n = now.numel()
    if then is None:
        return TensorDiff(name, n, 0, 0.0, 0.0, 0.0, 0.0, 0)
    then = then.reshape(-1)
    changed = nonfinite = measured = 0
    largest = squares = original_squares = 0.0
    for a, b in zip(now.split(PIECE), then.split(PIECE)):
        yield
        a, b = a.double(), b.double()
        d = a - b
        if not math.isfinite(d.sum().item()):  # rare: something here is, or was, NaN or infinity
            differs = (a != b) & ~(a.isnan() & b.isnan())
            usable = a.isfinite() & b.isfinite()
            nonfinite += int((differs & ~a.isfinite()).sum())
            changed += int((differs & ~usable).sum())
            d = d.masked_fill_(~usable, 0.0)
            b = b.masked_fill(~b.isfinite(), 0.0)
        here = int(torch.count_nonzero(d))
        original_squares += torch.dot(b, b).item()
        if here:
            changed += here
            measured += here
            squares += torch.dot(d, d).item()
            largest = max(largest, d.abs().max().item())
    if changed and not measured:
        largest = l2 = relative = None
    else:
        l2 = math.sqrt(squares)
        relative = l2 / math.sqrt(original_squares) if original_squares else None
    return TensorDiff(name, n, changed, 100 * changed / n if n else 0.0, largest, l2, relative, nonfinite)


def diff_all(store, progress=None, cancel=None, second=None) -> list[TensorDiff]:
    """One TensorDiff for every tensor of the model, in the model's order. Progress counts those that can differ."""
    return finish(diff_all_steps(store, progress, second), cancel)


def diff_all_steps(store, progress=None, second=None):
    names = store.names()
    total, done, out = len(names) if second else sum(name in store.originals for name in names), 0, []
    with _compared(store, second) as other:
        for name in names:
            then = other(name)
            if then is not None and progress:
                progress(done, total, name)
            out.append((yield from _tensor_steps(name, numbers(store, name), then)))
            done += then is not None
    if progress:
        progress(total, total, "")
    return out


# ------------------------------------------------------------------- small pictures
def difference_blocks(store, name: str, rows: int, cols: int, cancel=None, second=None) -> BlockGrid:
    """Where the changes are: edited minus original, at most `rows` x `cols` blocks."""
    return finish(difference_blocks_steps(store, name, rows, cols, second), cancel)


def difference_blocks_steps(store, name: str, rows: int, cols: int, second=None):
    now = store.as_2d(name)
    with _compared(store, second) as other:
        then = other(name)
        if then is None:
            return (yield from _grid(name, now.shape, rows, cols))
        then = then.reshape(now.shape)
        return (yield from _grid(name, now.shape, rows, cols, lambda r, c: _difference(now[r, c], then[r, c])))


def _difference(now: torch.Tensor, then: torch.Tensor) -> torch.Tensor:
    a, b = now.double(), then.double()
    d = a - b
    if not math.isfinite(d.sum().item()):
        d[(a == b) | (a.isnan() & b.isnan())] = 0.0  # infinity minus infinity is no difference
    return d


def most_changed_cell(store, name: str, cells: tuple[int, int, int, int], second=None) -> tuple[int, int]:
    """Row and column of the biggest change in a block (see BlockGrid.cell_range). A broken number comes first."""
    r0, r1, c0, c1 = cells
    now = store.as_2d(name)
    with _compared(store, second) as other:
        then = other(name)
        if then is None:
            return r0, c0
        then = then.reshape(now.shape)
        best, at = 0.0, (r0, c0)
        tall = max(1, PIECE // max(1, c1 - c0))
        for r in range(r0, r1, tall):
            d = _difference(now[r:min(r + tall, r1), c0:c1], then[r:min(r + tall, r1), c0:c1]).abs()
            d = d.nan_to_num(nan=math.inf)
            i = int(d.argmax())
            if d.view(-1)[i] > best:
                best, at = d.view(-1)[i].item(), (r + i // (c1 - c0), c0 + i % (c1 - c0))
    return at


def overview_blocks(store, name: str, rows: int, cols: int, original: bool = False, cancel=None) -> BlockGrid:
    """The whole tensor at a glance: its numbers, at most `rows` x `cols` blocks."""
    shape = store.as_2d(name).shape
    table = numbers(store, name, original).view(shape)
    return finish(_grid(name, shape, rows, cols, lambda r, c: table[r, c].float()), cancel)


def _edges(size: int, parts: int) -> np.ndarray:
    return np.arange(parts + 1, dtype=np.int64) * size // max(parts, 1)


def _grid(name, shape, rows: int, cols: int, read=None):
    """Steps that pool read(row slice, column slice) into a BlockGrid. Without `read` every number is 0."""
    if rows < 1 or cols < 1:
        raise ValueError("A picture needs at least one row and one column of blocks.")
    table_rows, table_cols = shape
    if not table_rows or not table_cols:
        return BlockGrid(name, table_rows, table_cols, [])
    rows, cols = min(rows, table_rows), min(cols, table_cols)
    if read is None:
        return BlockGrid(name, table_rows, table_cols, [[0.0] * cols for _ in range(rows)])
    r_edges, c_edges = _edges(table_rows, rows), _edges(table_cols, cols)
    high, low = np.full((rows, cols), -np.inf), np.full((rows, cols), np.inf)
    wide = min(table_cols, PIECE)
    tall = max(1, PIECE // wide)
    for i in range(rows):
        for r in range(r_edges[i], r_edges[i + 1], tall):
            for c in range(0, table_cols, wide):
                yield
                end = min(c + wide, table_cols)
                piece = read(slice(r, min(r + tall, int(r_edges[i + 1]))), slice(c, end))
                first = int(np.searchsorted(c_edges, c, "right")) - 1
                inner = c_edges[(c_edges > c) & (c_edges < end)]
                starts = np.concatenate(([c], inner)) - c
                blocks = slice(first, first + len(starts))
                # NaN wins in every one of these steps, so it can't get lost
                high[i, blocks] = np.maximum(high[i, blocks], np.maximum.reduceat(piece.amax(0).numpy(), starts))
                low[i, blocks] = np.minimum(low[i, blocks], np.minimum.reduceat(piece.amin(0).numpy(), starts))
    good = np.isfinite(high) & np.isfinite(low)
    furthest = np.where(high >= -low, high, low) + 0.0  # + 0.0 turns -0.0 into 0.0
    values = [[float(v) if ok else None for v, ok in zip(*row)] for row in zip(furthest, good)]
    return BlockGrid(name, table_rows, table_cols, values)
