# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""A preset inside a PNG file. Whatever else is in the file, reading it must end in a plain sentence."""
import json
import random
import struct
import zlib

import pytest

from weightpad import picture
from weightpad.picture import KEYWORD, NoExperiment, _chunk, hub_name, is_picture, put_in, take_out
from weightpad.preset_io import PictureError, PresetError, read_preset

PNG = (picture.SIGNATURE + _chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
       + _chunk(b"IDAT", zlib.compress(b"\0\0")) + _chunk(b"IEND", b""))
EDIT = {"op": "fill", "targets": ["a"], "value": 0.5}


def shared(tmp_path, name="x.png", **more):
    path = tmp_path / name
    path.write_bytes(put_in(PNG, json.dumps({"weightpad_preset": 1, "model": "maker/model", "edits": [EDIT], **more})))
    return path


def hidden(data):
    return PNG[:33] + _chunk(b"iTXt", KEYWORD + b"\0" + data) + PNG[33:]


def test_what_goes_in_comes_out(tmp_path, qapp):
    from PySide6.QtGui import QImage

    text = "“Ünï” 👍🏽 " * 1000
    whole = put_in(PNG, text)
    assert take_out(whole) == text and len(whole) < len(text)
    assert QImage.fromData(whole).size() == QImage.fromData(PNG).size()  # still an ordinary picture
    data = read_preset(shared(tmp_path))
    assert data["edits"] == [EDIT] and data["model"] == "maker/model" and data["from_picture"] is True
    assert read_preset(shared(tmp_path, "renamed.json"))["from_picture"] is True


@pytest.mark.parametrize("raw,words", [
    (PNG, "Some websites"), (b"\xff\xd8\xff\xe0 jpeg", "isn't a PNG"), (b"RIFF1234WEBPVP8 ", "isn't a PNG"),
    (b"", "isn't a PNG"), (b'{"edits": []}', "isn't a PNG"),
    (hidden(b""), "damaged"), (hidden(b"\0\0\0\0\0text"), "damaged"), (hidden(b"\1\0\0\0nonsense"), "damaged"),
    (hidden(b"\1\0\0\0" + zlib.compress(b"\xff\xfe")), "damaged"),
    (hidden(b"\1\0\0\0" + zlib.compress(b"x" * 1000)[:-8]), "damaged"),
    (put_in(PNG, "{}").replace(b"\x78\xda", b"\x78\xdb"), "damaged"),
    (hidden(b"\1\0\0\0" + zlib.compress(bytes(picture.MAX_PRESET + 1))), "too large"),
    (picture.SIGNATURE + b"\xff\xff\xff\xffiTXt", "Some websites")])
def test_other_pictures_say_what_to_do(tmp_path, raw, words):
    path = tmp_path / "x.png"
    path.write_bytes(raw)
    with pytest.raises(PictureError, match=words) as e:
        read_preset(path)
    assert "preset file" in str(e.value)


def test_a_huge_picture_is_not_read(tmp_path, monkeypatch):
    path = shared(tmp_path)
    monkeypatch.setattr(picture, "MAX_PICTURE", 50)
    with pytest.raises(PictureError, match="too large"):
        read_preset(path)


def test_a_bomb_is_never_unpacked_completely(monkeypatch):
    bomb, sizes, real = hidden(b"\1\0\0\0" + zlib.compress(bytes(200 << 20))), [], zlib.decompressobj

    class Watched:
        def __init__(self):
            self.it = real()

        def decompress(self, data, most):
            out = self.it.decompress(data, most)
            sizes.append(len(out))
            return out

    monkeypatch.setattr(picture.zlib, "decompressobj", Watched)
    with pytest.raises(NoExperiment, match="too large"):
        take_out(bomb)
    assert max(sizes) <= picture.MAX_PRESET + 1


def test_damage_anywhere_is_a_plain_error(tmp_path):
    good, dice, path = shared(tmp_path).read_bytes(), random.Random(1), tmp_path / "bad.png"
    for _ in range(400):
        bad = bytearray(good)
        for _ in range(dice.randint(1, 4)):
            bad[dice.randrange(len(bad))] = dice.randrange(256)
        path.write_bytes(bad[:dice.randint(1, len(bad))] if dice.random() < 0.3 else bad)
        try:
            read_preset(path)
        except PresetError:
            pass


@pytest.mark.parametrize("text", ["[1]", "nonsense", "{}", '{"edits": [{"op": "run"}]}', "[" * 100_000,
                                  '{"edits": [], "chat": {"temperature": "hot"}}', '{"edits": [], "weightpad_preset": 99}'])
def test_the_preset_inside_is_checked_like_any_other(tmp_path, text):
    path = tmp_path / "x.png"
    path.write_bytes(put_in(PNG, text))
    with pytest.raises(PresetError):
        read_preset(path)


@pytest.mark.parametrize("model", [r"\\evil\share\model", "//evil/share", "/home/me/model", "~/model", "../model", "a/..",
                                   r"C:\model", "C:/model", "https://huggingface.co/a/b", "file:///a/b", "a/b\n", "one",
                                   "a/b/../../c.gguf", "а/model", "a/" + "b" * 400, 7, None, ["a/b"]])
def test_a_picture_cannot_name_a_place_on_a_computer(tmp_path, model):
    assert hub_name(model) is None
    assert read_preset(shared(tmp_path, model=model))["model"] is None


def test_names_on_hugging_face_stay():
    for name in ("Qwen/Qwen2.5-0.5B-Instruct", "a/b_c", "maker/files/model-Q8_0.gguf", "maker/files/sub/x.gguf"):
        assert hub_name(name) == name


def test_too_much_for_a_picture():
    with pytest.raises(NoExperiment, match="Save preset"):
        put_in(PNG, "x" * (picture.MAX_PRESET + 1))
    with pytest.raises(ValueError):
        put_in(b"not a picture", "x")


def test_kinds_of_pictures():
    assert is_picture(PNG[:16]) and is_picture(b"RIFF\0\0\0\0WEBP") and is_picture(b"GIF89a")
    assert not is_picture(b'{"weightpad') and not is_picture(b"GGUF") and not is_picture(b"RIFF\0\0\0\0WAVE")
