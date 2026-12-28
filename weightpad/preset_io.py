# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Reading and writing preset files.

User presets live in the per-user data folder (system.data_dir()),
never inside the install folder, so pip or packaged installs work. Example presets ship
inside the package and are only ever read. A picture made by WeightPad can hold a preset, too (picture.py).
"""
from __future__ import annotations

import json
import os
import re
import stat
import unicodedata
from contextlib import suppress
from pathlib import Path

from . import picture, system
from .edits import CELL_MODES, WHOLE_OPS, EditError, is_int, is_number, validate_edits
from .prompting import LIMITS

FORMAT_VERSION = 1
MAX_INSTRUCTIONS = 20_000  # characters
MAX_NAME, MAX_LABEL, MAX_DESCRIPTION = 100, 200, 2000  # characters
# Invisible characters that change the direction of the text around them, so it can read as something else.
TURNING = re.compile("[\u061c\u200e\u200f\u202a-\u202e\u2066-\u206f]")
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"


def _between(key, whole=False):
    low, high = LIMITS[key]
    return (lambda v: (is_int if whole else is_number)(v) and low <= v <= high,
            f"a {'whole ' if whole else ''}number from {low:g} to {high:g}")


# Chat settings a preset may carry: a check, and what to say the value should be.
# All are optional. Settings not listed here are kept as they are, so newer presets still open.
CHAT_SETTINGS = {
    "max_tokens": (lambda v: is_int(v) and 1 <= v < 2**31, "a whole number above 0"),
    "temperature": (lambda v: is_number(v) and v >= 0, "a number, 0 or more"),
    "seed": (lambda v: is_int(v) and 0 <= v < 2**31, "a whole number, 0 or more"),
    "new_seed": (lambda v: isinstance(v, bool), "true or false"),
    "top_p": _between("top_p"),
    "top_k": _between("top_k", whole=True),
    "min_p": _between("min_p"),
    "repetition_penalty": _between("repetition_penalty"),
    "instructions": (lambda v: isinstance(v, str) and len(v) <= MAX_INSTRUCTIONS,
                     f"text of at most {MAX_INSTRUCTIONS:,} characters"),
}


class PresetError(ValueError):
    """A preset can't be used. The message is a plain sentence."""


class PictureError(PresetError):
    """A picture has no preset inside that could be used. The message also says what to do about it."""


def user_preset_dir(create: bool = True) -> Path:
    d = system.data_dir() / "presets"
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def make_preset(model_id, edits, chat=None, name=None, description=None) -> dict:
    data = {"weightpad_preset": FORMAT_VERSION, "model": model_id}
    if name:
        data["name"] = name
    if description:
        data["description"] = description
    data["chat"] = chat or {}
    data["edits"] = list(edits)
    return data


def write_preset(path, data: dict) -> Path:
    """Save a preset without its switched-off edits. A failure leaves an older file as it was."""
    path = Path(path)
    if path.suffix != ".json":
        path = path.with_name(path.name + ".json")
    write_atomic(path, preset_text(data))
    return path


def preset_text(data: dict) -> str:
    """What a preset file holds: everything but the switched-off edits."""
    edits = [{k: v for k, v in e.items() if k != "off"} for e in data["edits"] if not e.get("off")]
    return json.dumps({**data, "edits": edits}, indent=1)


def write_atomic(path, content: str | bytes) -> None:
    """Write a file so that it holds either all of the new content or all of the old, even after a crash.

    A file that is replaced keeps its permissions: one that only the user may read stays that way.
    """
    path = Path(os.path.realpath(path))  # replace the file a link points to, not the link
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
    except OSError:
        mode = None
    tmp.unlink(missing_ok=True)
    try:
        fd = os.open(tmp, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
                     0o666 if mode is None else mode & 0o600)
        with open(fd, "wb") as f:
            if mode is not None:
                with suppress(OSError, AttributeError):  # some disks have no permissions, and Windows works differently
                    os.fchmod(fd, mode)
            f.write(content.encode("utf-8") if isinstance(content, str) else content)
            f.flush()
            os.fsync(f.fileno())
        system.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_preset(path) -> dict:
    """Read and check a preset, or one inside a picture. Raises PresetError with a plain message if anything about it
    is wrong."""
    name = Path(path).name
    try:
        with open(path, "rb") as f:
            raw = f.read(16)
            from_picture = picture.is_picture(raw) or Path(path).suffix.lower() in picture.SUFFIXES
            raw += f.read(picture.MAX_PICTURE if from_picture else -1)
        data = picture.read(raw) if from_picture else json.loads(raw.decode("utf-8-sig"))
    except picture.NoExperiment as ex:
        raise PictureError(str(ex)) from ex
    except OSError as ex:
        raise PresetError(f"Couldn't open {name}: {ex.strerror or ex}.") from ex
    except (ValueError, RecursionError) as ex:
        raise PresetError(f"{name} is not a WeightPad preset, or it is damaged ({ex}).") from ex
    if not isinstance(data, dict) or not isinstance(data.get("edits"), list):
        raise PresetError(f"{name} is not a WeightPad preset (no edit list)")
    version = data.get("weightpad_preset", FORMAT_VERSION)
    if not is_int(version) or version < 1:
        raise PresetError(f"{name} is not a WeightPad preset (its version number is wrong)")
    if version > FORMAT_VERSION:
        raise PresetError(f"{name} was made by a newer WeightPad; please update")
    for key in ("model", "name", "description"):
        if not isinstance(data.get(key, ""), (str, type(None))):
            raise PresetError(f"{name} is damaged: its “{key}” should be text.")
    try:
        validate_edits(data["edits"])
    except EditError as ex:
        raise PresetError(f"{name} can't be used. {ex.user_message}") from ex
    _check_chat(data.get("chat", {}), name)
    _tidy(data)
    return data


def _tidy(data: dict) -> None:
    """Make the texts of a checked preset safe to show, and numbers too long for torch ordinary ones."""
    for key, longest in (("name", MAX_NAME), ("description", MAX_DESCRIPTION)):
        if data.get(key):
            data[key] = _clean(data[key], longest, lines=key == "description")
    for e in data["edits"]:
        if e.get("label"):
            e["label"] = _clean(e["label"], MAX_LABEL)
        _shorten(e, CELL_MODES[e["mode"]] if e["op"] == "cells" else WHOLE_OPS[e["op"]])
    _shorten(data.get("chat", {}), "temperature")


def _shorten(values: dict, key: str | None) -> None:
    """Python's whole numbers have no limit; torch takes them up to 64 bits, and as decimals beyond that."""
    if is_int(values.get(key)) and abs(values[key]) >= 2**63:
        values[key] = float(values[key])


def _clean(text: str, longest: int, lines: bool = False) -> str:
    """Text from someone else's preset without control and direction-changing characters, and not too long."""
    text = "\n".join(text.splitlines())
    if not lines:
        text = text.replace("\n", " ")
    text = TURNING.sub("", text.replace("\t", " "))
    text = "".join(c for c in text if c == "\n" or unicodedata.category(c) not in ("Cc", "Cs")).strip()
    return text if len(text) <= longest else text[:longest - 1].rstrip() + "…"


def _check_chat(chat, name: str) -> None:
    if not isinstance(chat, dict):
        raise PresetError(f"{name} is damaged: its chat settings can't be read.")
    for key, (fits, wanted) in CHAT_SETTINGS.items():
        if key in chat and not fits(chat[key]):
            raise PresetError(f"{name} is damaged: the chat setting “{key}” should be {wanted}.")
    for key, value in chat.items():
        if isinstance(value, float) and not is_number(value):
            raise PresetError(f"{name} is damaged: the chat setting “{key}” isn't an ordinary number.")


def example_presets() -> list[tuple[Path, dict]]:
    out = []
    for p in sorted(EXAMPLES_DIR.glob("*.json")):
        try:
            out.append((p, read_preset(p)))
        except PresetError:
            continue
    return out
