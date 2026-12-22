# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import json
import os
import stat
import sys

import pytest

from conftest import assert_params_equal, snapshot
from test_store import BAD_EDITS, cell_edits, whole_ops
from weightpad import preset_io
from weightpad.preset_io import (PresetError, make_preset, read_preset, user_preset_dir, write_preset)


def test_round_trip(make_store, names, tmp_path):
    a = make_store()
    edits = cell_edits(names) + whole_ops(names)
    for e in edits:
        a.push(e)
    data = make_preset("tiny", a.edits, chat={"temperature": 0.7}, name="n", description="d")
    path = write_preset(tmp_path / "mine", data)
    assert path.suffix == ".json" and path.exists()
    loaded = read_preset(path)
    assert loaded == data
    assert loaded["weightpad_preset"] == preset_io.FORMAT_VERSION and loaded["model"] == "tiny"
    b = make_store()
    b.set_edits(loaded["edits"])
    assert_params_equal(b, snapshot(a))


def test_write_adds_suffix_only_when_missing(tmp_path):
    d = make_preset("m", [])
    assert write_preset(tmp_path / "a", d).name == "a.json"
    assert write_preset(tmp_path / "b.json", d).name == "b.json"
    assert write_preset(tmp_path / "c.txt", d).name == "c.txt.json"


def test_make_preset_optional_fields():
    d = make_preset("m", [{"op": "x"}])
    assert "name" not in d and "description" not in d and d["chat"] == {}


def _write(tmp_path, obj, raw=False):
    p = tmp_path / "p.json"
    p.write_text(obj if raw else json.dumps(obj))
    return p


def test_read_bad_json(tmp_path):
    with pytest.raises(PresetError):
        read_preset(_write(tmp_path, "{not json", raw=True))


def test_read_missing_file(tmp_path):
    with pytest.raises(PresetError):
        read_preset(tmp_path / "nope.json")


@pytest.mark.parametrize("obj", [{"model": "m"}, {"edits": "x"}, [1, 2], {"edits": None}])
def test_read_missing_edits(tmp_path, obj):
    with pytest.raises(PresetError, match="not a WeightPad preset"):
        read_preset(_write(tmp_path, obj))


@pytest.mark.parametrize("edit", [{"targets": []}, "fill", 3])
def test_read_edit_without_op(tmp_path, edit):
    with pytest.raises(PresetError, match="malformed"):
        read_preset(_write(tmp_path, {"edits": [{"op": "fill"}, edit]}))


def test_read_future_version(tmp_path):
    with pytest.raises(PresetError, match="newer"):
        read_preset(_write(tmp_path, {"weightpad_preset": preset_io.FORMAT_VERSION + 1, "edits": []}))


def test_read_missing_version_ok(tmp_path):
    assert read_preset(_write(tmp_path, {"edits": []}))["edits"] == []


def test_preset_error_is_value_error():
    assert issubclass(PresetError, ValueError)


def test_user_preset_dir_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    d = user_preset_dir()
    assert d == tmp_path / "weightpad" / "presets" and d.is_dir()


def test_user_preset_dir_no_create(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    d = user_preset_dir(create=False)
    assert not d.exists()


@pytest.mark.skipif(sys.platform != "linux", reason="test_system.py checks the others")
def test_user_preset_dir_default_home(monkeypatch, tmp_path):
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setattr(preset_io.Path, "home", classmethod(lambda cls: tmp_path))
    assert user_preset_dir() == tmp_path / ".local" / "share" / "weightpad" / "presets"


def test_example_presets_skips_bad_files(monkeypatch, tmp_path):
    (tmp_path / "good.json").write_text(json.dumps({"edits": []}))
    (tmp_path / "bad.json").write_text("nope")
    monkeypatch.setattr(preset_io, "EXAMPLES_DIR", tmp_path)
    res = preset_io.example_presets()
    assert [p.name for p, _ in res] == ["good.json"]


# ---------------------------------------------------------------- malformed files
@pytest.mark.parametrize("bad", BAD_EDITS.values(), ids=BAD_EDITS.keys())
def test_read_refuses_every_malformed_edit(tmp_path, bad):
    if bad == BAD_EDITS["whole number too big"]:
        bad = {"op": "scale", "targets": [], "factor": 10**400}  # the longest JSON can carry is shorter
    good = {"op": "fill", "targets": ["a"], "value": 1}
    with pytest.raises(PresetError, match="Edit 2 is malformed"):
        read_preset(_write(tmp_path, {"edits": [good, bad]}))


@pytest.mark.parametrize("extra", [
    {"weightpad_preset": "1"}, {"weightpad_preset": 1.5}, {"weightpad_preset": True}, {"weightpad_preset": None},
    {"weightpad_preset": 0}, {"weightpad_preset": [1]},
    {"chat": None}, {"chat": []}, {"chat": "x"}, {"chat": {"max_tokens": "many"}}, {"chat": {"max_tokens": 10.5}},
    {"chat": {"temperature": None}}, {"chat": {"temperature": float("nan")}}, {"chat": {"temperature": -1}},
    {"chat": {"seed": 2**40}}, {"chat": {"seed": 1.0}}, {"chat": {"later": float("inf")}},
    {"model": 3}, {"name": ["x"]}, {"description": {}},
], ids=str)
def test_read_refuses_malformed_settings(tmp_path, extra):
    with pytest.raises(PresetError) as err:
        read_preset(_write(tmp_path, {"edits": [], **extra}))
    assert "p.json" in str(err.value) and "\n" not in str(err.value)


@pytest.mark.parametrize("raw", [b"", b"\xff\xfe\x00", b"[" * 200_000, b"1" * 10_000, b"\x00" * 50, b"null"])
def test_read_refuses_files_that_are_not_presets(tmp_path, raw):
    p = tmp_path / "p.json"
    p.write_bytes(raw)
    with pytest.raises(PresetError, match="p.json"):
        read_preset(p)
    with pytest.raises(PresetError, match="Couldn't open"):
        read_preset(tmp_path)


def test_read_keeps_what_it_does_not_know(tmp_path):
    data = {"edits": [{"op": "fill", "targets": ["a"], "value": 1, "note": "x", "off": True}],
            "chat": {"system_prompt": "Hi", "top_p": 0.9}, "model": None, "extra": 1}
    assert read_preset(_write(tmp_path, data)) == data
    p = tmp_path / "bom.json"
    p.write_bytes(b"\xef\xbb\xbf" + json.dumps(data).encode())  # saved by Windows Notepad
    assert read_preset(p) == data


# ------------------------------------------------------------------------ writing
def test_switched_off_edits_are_not_saved(tmp_path):
    e = {"op": "fill", "targets": ["a"], "value": 1.0}
    data = make_preset("m", [{**e, "off": True}, {**e, "off": False, "value": 2.0}, e])
    saved = read_preset(write_preset(tmp_path / "p", data))["edits"]
    assert saved == [{**e, "value": 2.0}, e]
    assert len(data["edits"]) == 3  # the list in use is not touched


@pytest.mark.parametrize("broken", ["fsync", "replace"])
def test_failed_write_keeps_the_old_preset(tmp_path, monkeypatch, broken):
    path = write_preset(tmp_path / "p", make_preset("old", []))

    def fail(*_a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(preset_io.os, broken, fail)
    with pytest.raises(OSError):
        write_preset(path, make_preset("new", []))
    assert read_preset(path)["model"] == "old"
    assert [p.name for p in tmp_path.iterdir()] == ["p.json"]


def test_write_through_a_link_keeps_the_link(tmp_path):
    real = write_preset(tmp_path / "real", make_preset("old", []))
    link = tmp_path / "link.json"
    link.symlink_to(real)
    write_preset(link, make_preset("new", []))
    assert link.is_symlink() and read_preset(real)["model"] == "new"


def test_shipped_examples_all_open():
    assert len(preset_io.example_presets()) == len(list(preset_io.EXAMPLES_DIR.glob("*.json"))) >= 4


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has other permissions")
@pytest.mark.parametrize("mode", [0o600, 0o644, 0o400])
def test_replacing_a_file_keeps_its_permissions(tmp_path, mode):
    path = write_preset(tmp_path / "p", make_preset("old", []))
    path.chmod(mode)
    write_preset(path, make_preset("new", []))
    assert stat.S_IMODE(path.stat().st_mode) == mode and read_preset(path)["model"] == "new"


def test_new_files_get_the_usual_permissions(tmp_path):
    (tmp_path / "usual").write_text("x")
    path = write_preset(tmp_path / "p", make_preset("m", []))
    assert path.stat().st_mode == (tmp_path / "usual").stat().st_mode


def test_a_link_in_the_way_is_not_written_through(tmp_path):
    (tmp_path / "diary").write_text("keep")
    (tmp_path / f".p.json.{os.getpid()}.tmp").symlink_to(tmp_path / "diary")
    write_preset(tmp_path / "p", make_preset("m", []))
    assert (tmp_path / "diary").read_text() == "keep" and sorted(os.listdir(tmp_path)) == ["diary", "p.json"]


# -------------------------------------------------------------- numbers and texts of others
def test_whole_numbers_too_long_for_torch_become_ordinary_ones(tmp_path, store, names):
    edits = [{"op": "fill", "targets": [names["mlp"]], "value": 10**20},
             {"op": "scale", "targets": [names["norm"]], "factor": -2**63},
             {"op": "cells", "tensor": names["mlp"], "mode": "set", "value": 10**30, "ranges": [[0, 1, 0, 1]]},
             {"op": "fill", "targets": [names["embed"]], "value": 2**63 - 1}]
    data = read_preset(_write(tmp_path, {"edits": edits, "chat": {"temperature": 10**20}}))
    assert [type(e.get("value", e.get("factor"))) for e in data["edits"]] == [float, float, float, int]
    edits[2]["value"] = 1e30  # not quite 10**30
    assert data["edits"] == edits and isinstance(data["chat"]["temperature"], float)
    store.set_edits(data["edits"])


def test_texts_are_safe_to_show(tmp_path):
    e = {"op": "fill", "targets": ["a"], "value": 1, "label": "good\u202egnp.\u2066\x00 one\ttwo\nthree" + "x" * 500}
    data = {"name": " Calm\r\nmodel\x1b[31m\u200f\ud800 ", "description": "One.\r\n\x07Two.\u2028Three. " + "y" * 9000,
            "edits": [e, {**e, "label": "\u202e"}, {**e, "label": None}], "model": "a/b"}
    got = read_preset(_write(tmp_path, data))
    assert got["name"] == "Calm model[31m"
    assert got["description"].startswith("One.\nTwo.\nThree. yyy") and len(got["description"]) == 2000
    labels = [x["label"] for x in got["edits"]]
    assert labels[0].startswith("goodgnp. one two threexxx") and len(labels[0]) == 200 and labels[0].endswith("…")
    assert labels[1:] == ["", None]
    assert [{**x, "label": 0} for x in got["edits"]] == [{**x, "label": 0} for x in data["edits"]]
    assert len(read_preset(_write(tmp_path, {"name": "n" * 101, "edits": []}))["name"]) == 100


def test_ordinary_texts_stay_as_they_are(tmp_path):
    data = {"name": "Größe  10% 👩‍🔬 مرحبا", "description": "Line one.\n\nLine “two”.",
            "edits": [{"op": "fill", "targets": ["a"], "value": 1, "label": "skipped layer 3"}]}
    assert read_preset(_write(tmp_path, data)) == data
    for path in preset_io.EXAMPLES_DIR.glob("*.json"):
        assert read_preset(path) == json.loads(path.read_text(encoding="utf-8"))
