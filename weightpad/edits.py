# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What an edit is allowed to look like, and how to say it in words.

An edit is a plain dict, so presets are just JSON. Presets come from other people and other
programs, so everything is checked here, once, before any number changes. Reading a preset
checks the structure only; the model store passes its table sizes too and gets back a list
of the parts that don't fit the open model.
"""
from __future__ import annotations

FLOAT32_MAX = 3.4028234663852886e38
MAX_SEED = 2**64 - 1  # the largest one torch accepts
# op -> the number it needs (None: no number)
WHOLE_OPS = {"fill": "value", "scale": "factor", "random_zero": "fraction", "noise": "strength",
             "prune": "fraction", "restore": None}
CELL_MODES = {"set": "value", "scale": "value", "restore": None}


class EditError(ValueError):
    """An edit can't be used. `user_message` is a plain sentence that can be shown as it is."""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


def is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def is_number(v) -> bool:
    """A finite number that also fits in the 32-bit numbers a model is made of."""
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    return -FLOAT32_MAX <= v <= FLOAT32_MAX  # False for NaN too


def _show(v) -> str:
    try:
        s = repr(v)
    except ValueError:  # Python refuses to print whole numbers with thousands of digits
        return "a gigantic number"
    return s if len(s) <= 40 else s[:37] + "…"


def _check_number(e: dict, key: str) -> None:
    if key not in e:
        raise EditError(f"its “{key}” is missing.")
    v = e[key]
    if not is_number(v):
        raise EditError(f"its “{key}” is {_show(v)}, but it must be an ordinary number that isn't too big for a model.")
    if key == "fraction" and not 0 <= v <= 1:
        raise EditError(f"its “fraction” is {_show(v)}, but it must be between 0 and 1.")


def _check_range(r) -> None:
    if not isinstance(r, (list, tuple)) or len(r) != 4 or not all(is_int(x) for x in r):
        raise EditError(f"{_show(r)} isn't a cell range. A range is four whole numbers: "
                        "first row, end row, first column, end column.")
    if min(r) < 0 or r[1] < r[0] or r[3] < r[2]:
        raise EditError(f"the cell range {_show(list(r))} is negative or runs backwards.")


def check_edit(e) -> None:
    """Raise EditError, saying what is wrong with it, unless `e` is well formed."""
    if not isinstance(e, dict) or not isinstance(e.get("op"), str):
        raise EditError("it doesn't say what to do.")
    op = e["op"]
    if op != "cells" and op not in WHOLE_OPS:
        raise EditError(f"WeightPad doesn't know the action {_show(op)}.")
    if not isinstance(e.get("off", False), bool):
        raise EditError("its “off” must be true or false.")
    if not isinstance(e.get("label", ""), (str, type(None))):
        raise EditError("its “label” must be text.")
    if op == "cells":
        if not isinstance(e.get("tensor"), str):
            raise EditError("it doesn't name the table it changes.")
        mode = e.get("mode")
        if not isinstance(mode, str) or mode not in CELL_MODES:
            raise EditError(f"WeightPad doesn't know the cell action {_show(mode)}.")
        if CELL_MODES[mode]:
            _check_number(e, CELL_MODES[mode])
        if not isinstance(e.get("ranges"), (list, tuple)):
            raise EditError("its list of cells is missing.")
        for r in e["ranges"]:
            _check_range(r)
        return
    targets = e.get("targets")
    if not isinstance(targets, (list, tuple)) or not all(isinstance(t, str) for t in targets):
        raise EditError("its “targets” must be a list of tensor names.")
    if WHOLE_OPS[op]:
        _check_number(e, WHOLE_OPS[op])
    seed = e.get("seed", 0)
    if not is_int(seed) or not 0 <= seed <= MAX_SEED:
        raise EditError(f"its “seed” is {_show(seed)}, but it must be a whole number, 0 or more.")


def _misfit(e: dict, shapes: dict[str, tuple[int, int]]) -> str | None:
    """Which part of a well-formed edit has no place in a model with these tables, if any."""
    if e["op"] == "cells":
        shape = shapes.get(e["tensor"])
        if shape is None:
            return f"skipped, because this model has no tensor called “{e['tensor']}”."
        if any(r1 > shape[0] or c1 > shape[1] for _r0, r1, _c0, c1 in e["ranges"]):
            return (f"the cells outside “{e['tensor']}” were skipped; in this model it has "
                    f"{shape[0]:,} rows and {shape[1]:,} columns.")
        return None
    unknown = [t for t in e["targets"] if t not in shapes]
    if not unknown:
        return None
    if len(unknown) == 1:
        return f"“{unknown[0]}” was skipped, because this model has no tensor with that name."
    return (f"{len(unknown)} of its {len(e['targets'])} tensors were skipped, because this model doesn't have them "
            f"(the first is “{unknown[0]}”).")


def validate_edits(edits, shapes: dict[str, tuple[int, int]] | None = None) -> list[str]:
    """Raise EditError if any edit is malformed.

    With `shapes` (tensor name -> rows, columns) also returns one plain sentence for every
    edit that doesn't completely fit the model. Those parts are skipped when it is applied.
    """
    if not isinstance(edits, (list, tuple)):
        raise EditError("The edits must be a list.")
    warnings = []
    for i, e in enumerate(edits, 1):
        try:
            check_edit(e)
        except EditError as ex:
            raise EditError(f"Edit {i} is malformed: {ex.user_message}") from None
        if shapes is not None and not e.get("off"):
            problem = _misfit(e, shapes)
            if problem:
                warnings.append(f"Edit {i} ({describe(e)}): {problem}")
    return warnings


def clamp_ranges(ranges, shape: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    """The parts of the ranges that lie inside a table; empty ones are dropped."""
    rows, cols = shape
    inside = ((r0, min(r1, rows), c0, min(c1, cols)) for r0, r1, c0, c1 in ranges)
    return [r for r in inside if r[0] < r[1] and r[2] < r[3]]


def describe(e: dict) -> str:
    """Short human label for an edit, shown in the edit list. Never raises."""
    try:
        return _describe(e)
    except Exception:  # noqa: BLE001 - a label is never worth an error
        return "unknown edit"


def _describe(e: dict) -> str:
    if e.get("label"):
        return str(e["label"])
    op = e["op"]
    if op == "cells":
        n = sum((r1 - r0) * (c1 - c0) for r0, r1, c0, c1 in e["ranges"])
        what = {"set": f"set to {e.get('value')}", "scale": f"× {e.get('value')}", "restore": "restored"}[e["mode"]]
        return f"{n:,} number{'' if n == 1 else 's'} {what} in {e['tensor']}"
    n = len(e["targets"])
    where = e["targets"][0] if n == 1 else f"{n} tensors"
    return {
        "fill": lambda: f"set {where} to {e.get('value')}",
        "scale": lambda: f"× {e.get('factor')} on {where}",
        "random_zero": lambda: f"zeroed random {e.get('fraction', 0) * 100:g}% of {where}",
        "noise": lambda: f"noise {e.get('strength')} on {where}",
        "prune": lambda: f"pruned smallest {e.get('fraction', 0) * 100:g}% of {where}",
        "restore": lambda: f"restored {where}",
    }.get(op, lambda: str(op or "unknown edit"))()
