# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The numbers of one tensor in summary, and what each figure means in plain words."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .diff import PIECE, finish, numbers

SAMPLE = 1 << 20      # numbers looked at to decide what part of the number line a histogram shows
OUTLIERS = 0.0005     # share at each end that may fall outside it, so one huge number can't flatten the rest


@dataclass
class TensorStats:
    """Everything except `count` and `nonfinite` leaves out NaN and infinity.

    mean, std, minimum and maximum are None when no ordinary number is left. The histogram has one
    count per bin; `edges` has one more entry than that. The edges depend on the edited and the
    original numbers together, so both versions of a tensor always get the same ones.
    """
    name: str
    original: bool            # these are the original numbers, not the edited ones
    shape: list[int]
    count: int
    mean: float | None
    std: float | None         # of all the numbers (divided by n, not n - 1)
    minimum: float | None
    maximum: float | None
    zeros: int                # numbers that are exactly 0
    percent_zeros: float
    kurtosis: float | None    # 0 for a bell curve, higher when a few numbers lie far out; None if all are the same
    nonfinite: int            # NaN or infinity
    histogram: list[int]
    edges: list[float]
    below: int                # ordinary numbers left of the first edge
    above: int                # ordinary numbers right of the last edge

    def to_dict(self) -> dict:
        return asdict(self)


def tensor_stats(store, name: str, bins: int = 101, original: bool = False, cancel=None) -> TensorStats:
    return finish(tensor_stats_steps(store, name, bins, original), cancel)


def tensor_stats_steps(store, name: str, bins: int = 101, original: bool = False):
    """The same as a generator that pauses after every piece (see diff.py)."""
    if bins < 1:
        raise ValueError("A histogram needs at least one bin.")
    t = numbers(store, name, original)
    n = t.numel()
    good = zeros = 0
    total, low, high = 0.0, math.inf, -math.inf
    for part in _pieces(t):
        yield
        zeros += part.numel() - int(torch.count_nonzero(part))
        part = _ordinary(part)
        if part.numel():
            good += part.numel()
            total += part.sum().item()
            a, b = part.aminmax()
            low, high = min(low, a.item()), max(high, b.item())

    yield
    edges = yield from _edges(store, name, bins)
    counts, below, above = torch.zeros(bins, dtype=torch.float64), 0, 0
    mean = std = kurtosis = None
    if good:
        # adding up many equal numbers rounds a little, so take the exact answer where it is known
        mean = low if low == high else total / good
        squares = fourths = 0.0
        for part in _pieces(t):
            yield
            part = _ordinary(part)
            counts += torch.histogram(part, bins, range=(edges[0], edges[-1])).hist
            below += int((part < edges[0]).sum())
            above += int((part > edges[-1]).sum())
            d = part.sub_(mean).square_()
            squares += d.sum().item()
            fourths += torch.dot(d, d).item()
        variance = 0.0 if low == high else squares / good
        std = math.sqrt(variance)
        if variance * variance > 0:
            kurtosis = fourths / good / (variance * variance) - 3
    return TensorStats(name, original, list(store.params[name].shape), n, mean, std,
                       low if good else None, high if good else None, zeros, 100 * zeros / n if n else 0.0,
                       kurtosis, n - good, [int(c) for c in counts.tolist()], edges, below, above)


def _pieces(t: torch.Tensor):
    for part in t.split(PIECE) if t.numel() else ():
        yield part.to(torch.float64, copy=True)


def _ordinary(part: torch.Tensor) -> torch.Tensor:
    return part if math.isfinite(part.sum().item()) else part[part.isfinite()]


def _edges(store, name: str, bins: int):
    """Steps that find bin edges covering nearly all numbers of the edited and the original tensor, evenly spaced.

    They are centred on 0 when there are numbers on both sides of it, so with an odd number of
    bins the zeros sit in the middle of one.
    """
    ends = []
    for original in (False, True):
        t = numbers(store, name, original)
        if t.numel():
            ends += yield from _span(t)
        if name not in store.originals:
            break
    low, high = min(ends, default=0.0), max(ends, default=0.0)
    if low < 0 < high:
        high = max(-low, high)
        low = -high
    elif low == high:
        room = abs(low) / 2 or 0.5
        low, high = low - room, high + room
    return np.linspace(low, high, bins + 1).tolist()


def _span(t: torch.Tensor):
    """Steps that find where nearly all ordinary numbers lie; small tensors are covered completely."""
    step = -(-t.numel() // SAMPLE)
    sample = _ordinary(t[::step].double()).numpy()
    if not sample.size:
        sample = _ordinary(t.double()).numpy() if step > 1 else sample
        if not sample.size:
            return []
    yield
    low = float(np.quantile(sample, OUTLIERS, method="lower"))
    yield
    high = float(np.quantile(sample, 1 - OUTLIERS, method="higher"))
    if low == high:  # nearly all the same (a pruned tensor): show the exceptions too
        low, high = float(sample.min()), float(sample.max())
    yield
    return [low, high]


# ------------------------------------------------------------------------- in words
def show(v: float) -> str:
    """A number the way people write it: four digits that matter, no needless zeros."""
    return f"{v:,.0f}" if float(v).is_integer() and abs(v) < 1e6 else f"{v:.4g}"


def _show_percent(part: int, whole: int) -> str:
    percent = 100 * part / whole
    if 0 < percent < 0.01:
        return "less than 0.01%"
    if 99.99 < percent < 100:
        return "more than 99.99%"
    return f"{percent:.4g}%" if percent < 1 else f"{percent:.2f}".rstrip("0").rstrip(".") + "%"


def explain(stats: TensorStats) -> list[tuple[str, str, str]]:
    """(label, value, one sentence) for each figure, for someone who has never seen a model from the inside."""
    s = stats
    if not s.count:
        return [("Numbers", "0", "This table is empty.")]
    shape = f"{s.shape[0]:,} rows of {s.count // s.shape[0]:,}" if len(s.shape) > 1 else "a single row"
    out = [("Numbers", f"{s.count:,}",
            "This table holds just one number." if s.count == 1 else f"That is how many this table holds, as {shape}.")]
    if s.mean is not None:
        out.append(("Average", show(s.mean), "Add up all the numbers, divide by how many there are, and you get this."))
        out.append(("Spread", show(s.std), _spread_sentence(s)))
        out.append(("Smallest and largest", f"{show(s.minimum)} to {show(s.maximum)}",
                    "Every number lies in this range." if not s.nonfinite else
                    "Every number that isn't broken lies in this range."))
    if not s.zeros:
        zeros = "None of the numbers is exactly 0."
    else:
        many = "Every number here is" if s.zeros == s.count else (
            f"{s.zeros:,} of the {s.count:,} numbers {'is' if s.zeros == 1 else 'are'}")
        zeros = f"{many} exactly 0. Whatever gets multiplied by a 0 no longer counts."
    out.append(("Exactly zero", _show_percent(s.zeros, s.count), zeros))
    if s.kurtosis is not None:
        out.append(("Far-out numbers", f"{s.kurtosis:+.2f}", _tail_sentence(s.kurtosis)))
    if s.nonfinite:
        broken = ("These are no longer real amounts (NaN or infinity). Even one can ruin a model's replies. "
                  "If an edit made them, undo it or restore this table. If not, they came with the model, and it takes "
                  "a fresh copy to be rid of them.")
    else:
        broken = "None. A broken number is one that is no longer a real amount (NaN or infinity)."
    out.append(("Broken numbers", f"{s.nonfinite:,}", broken))
    return out


def _spread_sentence(s: TensorStats) -> str:
    if s.std == 0:
        return "There is no spread: all the numbers are the same."
    # true for any numbers whatsoever (Chebyshev), so it can't be wrong for an oddly shaped tensor
    low, high = max(s.minimum, s.mean - 2 * s.std), min(s.maximum, s.mean + 2 * s.std)
    return ("This is how far numbers typically are from the average (the standard deviation). "
            f"At least three quarters of them lie between {show(low)} and {show(high)}.")


def _tail_sentence(kurtosis: float) -> str:
    if kurtosis > 1:
        return ("A bell curve scores 0. This is higher, which means that some numbers lie much further "
                "from the average than the spread suggests.")
    if kurtosis < -1:
        return "A bell curve scores 0. This is lower, which means that hardly any numbers lie far from the average."
    return "A bell curve scores 0. This is close to that, so far-out numbers are about as rare as in a bell curve."
