# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What is different on Windows and macOS. Most of it can be checked on any system."""
import ast
import os
import sys
from pathlib import Path

import pytest

import weightpad
from weightpad import models, report, system
from weightpad.models_dialog import safe_name

HOME = Path("home", "kim").resolve()


@pytest.fixture
def on(monkeypatch):
    """Pretend to be on another system, in a home folder without any of the variables tests normally set."""
    monkeypatch.setattr(Path, "home", lambda: HOME)
    for name in ("XDG_DATA_HOME", "XDG_CACHE_HOME", "APPDATA", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)

    def switch(name):
        monkeypatch.setattr(system, "WINDOWS", name == "windows")
        monkeypatch.setattr(system, "MAC", name == "mac")

    return switch


@pytest.mark.parametrize("name, data, cache", [
    ("linux", ".local/share", ".cache"),
    ("mac", "Library/Application Support", "Library/Caches"),
    ("windows", "AppData/Roaming", "AppData/Local")])
def test_folders(on, monkeypatch, tmp_path, name, data, cache):
    on(name)
    assert system.data_dir() == HOME / data / "weightpad" and system.cache_dir() == HOME / cache / "weightpad"
    monkeypatch.setenv("APPDATA", str(tmp_path / "moved"))
    assert (system.data_dir() == tmp_path / "moved" / "weightpad") == (name == "windows")
    monkeypatch.setenv("XDG_DATA_HOME", "not/a/full/path")
    assert "not" not in system.data_dir().parts
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert system.data_dir() == tmp_path / "xdg" / "weightpad"


def test_settings_stay_out_of_the_windows_registry(monkeypatch):
    from PySide6.QtCore import QSettings

    monkeypatch.setattr(system, "WINDOWS", True)
    s = system.settings()
    assert s.format() == QSettings.IniFormat and s.fileName().endswith(".ini")


def test_shortcuts_are_written_as_on_the_keyboard(on):
    on("windows")
    assert system.keys("Find anything   Ctrl+K") == "Find anything   Ctrl+K"
    on("mac")
    assert system.keys("Find anything   Ctrl+K") == "Find anything   ⌘K"
    assert system.keys("Ctrl+Shift+S") == "⇧⌘S" and system.keys("Alt+Up / Alt+Down") == "⌥Up / ⌥Down"


def test_paths_and_names(on):
    on("linux")
    assert sys.platform == "win32" or system.is_path("/a/b")  # Windows' own Python doesn't call that a whole path
    assert system.is_path("~/x") and system.is_path("./x") and system.is_path("../x")
    assert not system.is_path("Qwen/Qwen2.5-0.5B-Instruct")
    assert system.last_part("Qwen/Qwen2.5") == "Qwen2.5" == system.last_part("/a/Qwen2.5/")
    on("windows")
    assert system.is_path("/a/b") and system.is_path("\\\\server\\x")
    assert system.is_path("..\\x") and system.is_path(".\\x") and not system.is_path("Qwen/Qwen2.5-0.5B-Instruct")


@pytest.mark.parametrize("typed, name", [
    ("aux", "aux-model"), ("CON.v2", "CON-model.v2"), ("com1", "com1-model"), ("Constance", "Constance"),
    ("com10x", "com10x"), ("falcon", "falcon"), ("beacon.v2", "beacon.v2"), ('a:b*c?"d<e>f|g\\h', "a-b-c-d-e-f-g-h"), ("ends with a dot.", "ends-with-a-dot"),
    ("a" * 79 + ".b", "a" * 79)])
def test_model_names_that_windows_accepts(typed, name):
    assert safe_name(typed) == name


@pytest.mark.parametrize("text, shown", [
    (r"saved C:\Users\Kim Doe\models\x.gguf now", "saved x.gguf now"),
    ("file:///C:/Users/kim/models/x", "x"),
    (r"C:\Users\kim", "…"),
    ("“C:\\Users\\Kim Doe”", "“…”"),
    (r"d:\users\kim\a and C:\Users\kim\b", "a and b"),
    ("The ratio A: Users/seat", "The ratio A: Users/seat")])
def test_reports_hide_windows_folders(text, shown):
    assert report.private(text) == shown


def test_reports_know_this_windows_user(monkeypatch):
    monkeypatch.setattr(system, "WINDOWS", True)
    monkeypatch.setattr(Path, "home", lambda: r"C:\Users\Kim van Doe")
    assert report.private(r"in C:\Users\Kim van Doe, twice: c:/users/kim van doe/x") == "in …, twice: x"


def test_progress_counts_files_where_there_are_no_links():
    """Windows: a finished file is moved out of blobs/, which must not make the progress bar jump back."""
    base = models.repo_cache_dir("some/model")
    snap = base / "snapshots" / "abc" / "sub"
    snap.mkdir(parents=True)
    (base / "blobs").mkdir()
    (base / "blobs" / "f1.incomplete").write_bytes(b"x" * 10)
    (snap / "moved.safetensors").write_bytes(b"x" * 100)
    assert models.download_progress_bytes("some/model") == 110


def test_replacing_a_file_waits_for_a_virus_scanner(tmp_path, monkeypatch):
    monkeypatch.setattr(system, "WINDOWS", True)
    monkeypatch.setattr(system.time, "sleep", lambda _s: None)
    real, calls = os.replace, []

    def busy(a, b):
        calls.append(a)
        if len(calls) < 3:
            raise PermissionError(13, "in use")
        real(a, b)

    monkeypatch.setattr(os, "replace", busy)
    new, old = tmp_path / "new", tmp_path / "old"
    new.write_text("new")
    old.write_text("old")
    system.replace(new, old)
    assert old.read_text() == "new" and len(calls) == 3
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError(13, "in use")))
    with pytest.raises(PermissionError):
        system.replace(old, new)


def test_text_files_never_depend_on_the_systems_encoding():
    """Windows would read and write them in its own old encoding, and “…” would come out as nonsense."""
    bad = []
    for file in Path(weightpad.__file__).parent.glob("*.py"):
        for call in ast.walk(ast.parse(file.read_text("utf-8"))):
            if not isinstance(call, ast.Call):
                continue
            name = getattr(call.func, "attr", getattr(call.func, "id", ""))
            texts = [a.value for a in call.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
            named = any(k.arg == "encoding" for k in call.keywords) or "utf-8" in texts or "ascii" in texts
            if name in ("read_text", "write_text") and not named:
                bad.append(f"{file.name}:{call.lineno}")
            opens = isinstance(call.func, ast.Name) and name == "open" or name == "fdopen"
            if opens and not named and not any("b" in t and len(t) < 4 for t in texts):
                bad.append(f"{file.name}:{call.lineno}")
    assert not bad
