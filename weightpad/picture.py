# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Hiding a preset in a PNG picture, and finding it again.

It sits in a text part of the file ("iTXt") that picture viewers ignore. Some websites remove such parts, or make
another kind of picture out of it: then the picture is just a picture.

Pictures come from strangers. So nothing is decoded but that one part, its size is limited before and after it is
unpacked, preset_io.py checks what was in it like any other preset, and a picture can only name a model on Hugging
Face, never a place on this computer or on another one in the network.
"""
from __future__ import annotations

import json
import re
import struct
import zlib

SIGNATURE = b"\x89PNG\r\n\x1a\n"
OTHER_PICTURES = (b"\xff\xd8\xff", b"GIF8", b"BM")  # JPEG, GIF, BMP
SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")
KEYWORD = b"weightpad_preset"
MAX_PICTURE = 64 << 20  # bytes of the whole file
MAX_PRESET = 8 << 20    # bytes of the preset inside, unpacked
HUB_NAME = re.compile(r"[A-Za-z0-9][\w.-]*/[\w.-]+((/[\w.-]+)*/[\w.-]+\.gguf)?", re.A)
TOO_LARGE = ("These edits are too large for a picture. Save them with File → Save preset, and share that file "
             "instead.")


class NoExperiment(ValueError):
    """There is nothing in this picture that can be loaded, or it doesn't fit in. The message is a plain sentence."""


def is_picture(start: bytes) -> bool:
    """Whether a file that starts like this is a picture of any common kind."""
    return start.startswith((SIGNATURE, *OTHER_PICTURES)) or (start[:4] == b"RIFF" and start[8:12] == b"WEBP")


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def put_in(png: bytes, text: str) -> bytes:
    """The same PNG picture with `text` inside. NoExperiment if it is too long."""
    raw = text.encode("utf-8")
    if len(raw) > MAX_PRESET:
        raise NoExperiment(TOO_LARGE)
    at = len(SIGNATURE) + 25  # behind the first part, IHDR, which always has this size
    if not png.startswith(SIGNATURE) or png[12:16] != b"IHDR":
        raise ValueError("not a PNG file")
    # keyword, packed, how it is packed, language, translated keyword
    data = KEYWORD + b"\0\1\0\0\0" + zlib.compress(raw, 9)
    return png[:at] + _chunk(b"iTXt", data) + png[at:]


def take_out(picture: bytes) -> str:
    """The text that put_in() put there. Raises NoExperiment, with what to do, if there is none."""
    if len(picture) > MAX_PICTURE:
        raise NoExperiment("This picture is too large to have been made by WeightPad. Ask for the preset file instead.")
    if not picture.startswith(SIGNATURE):
        raise NoExperiment(_nothing("It isn't a PNG file, as WeightPad's own pictures are."))
    at, view = len(SIGNATURE), memoryview(picture)
    while at + 12 <= len(picture):
        size, kind = struct.unpack_from(">I4s", picture, at)
        end = at + 12 + size
        if end > len(picture) or kind == b"IEND":
            break
        if kind == b"iTXt" and view[at + 8:end - 4][:len(KEYWORD) + 1] == KEYWORD + b"\0":
            if zlib.crc32(view[at + 4:end - 4]) != struct.unpack_from(">I", picture, end - 4)[0]:
                raise _damaged()
            return _unpack(bytes(view[at + 8 + len(KEYWORD) + 1:end - 4]))
        at = end
    raise NoExperiment(_nothing("Some websites and apps remove it when a picture is uploaded or copied."))


def _unpack(data: bytes) -> str:
    if data[:4] != b"\1\0\0\0":
        raise _damaged()
    unpacker = zlib.decompressobj()
    try:
        raw = unpacker.decompress(data[4:], MAX_PRESET + 1)  # never more, whatever a small file claims to hold
        if len(raw) > MAX_PRESET:
            raise NoExperiment("The experiment in this picture is too large. Ask for the preset file instead.")
        if not unpacker.eof:
            raise _damaged()
        return raw.decode("utf-8")
    except (zlib.error, UnicodeDecodeError):
        raise _damaged() from None


def _nothing(why: str) -> str:
    return (f"There is no experiment inside this picture. {why} Ask whoever made it for the original picture or for "
            "the preset file.")


def _damaged() -> NoExperiment:
    return NoExperiment("The experiment in this picture is damaged. Download the picture again, or ask for the preset "
                        "file.")


def hub_name(model) -> str | None:
    """The model a preset was made for if it is a name on Hugging Face, else None."""
    ok = isinstance(model, str) and len(model) < 300 and HUB_NAME.fullmatch(model) and ".." not in model
    return model if ok else None


def read(data: bytes):
    """What was put into a picture, as it is: read_preset() checks it. The model can only be one on Hugging Face,
    and "from_picture" tells the window to ask before it uses any of it."""
    data = json.loads(take_out(data))
    if isinstance(data, dict):
        data.update(model=hub_name(data.get("model")), from_picture=True)
    return data
