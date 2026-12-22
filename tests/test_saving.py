# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Saving over an older model never destroys anything that isn't one, and never loses the older one."""
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from weightpad import saving
from weightpad.lease import StoreBusy
from weightpad.model_store import ModelStore
from weightpad.saving import SaveError, replace_problem, save_folder


@pytest.fixture
def saved(chat_store, tmp_path):
    """A model saved in tmp_path/mine; the store has been edited since."""
    target = tmp_path / "mine"
    assert save_folder(chat_store, target) is None
    chat_store.push({"op": "fill", "targets": [first_mlp(chat_store)], "value": 0.25})
    return target


def first_mlp(store):
    return next(n for n in store.params if "mlp.down_proj" in n)


def contents(folder):
    return {p.name: p.read_bytes() for p in folder.iterdir()}


def test_save_and_replace(chat_store, saved):
    assert replace_problem(saved, "folder") is None
    assert save_folder(chat_store, str(saved)) is None
    assert [p.name for p in saved.parent.iterdir()] == ["mine"]  # nothing left over
    s = ModelStore()
    s.load(str(saved))
    assert (s.params[first_mlp(s)].data == 0.25).all()


def test_new_or_empty_folder_is_fine(chat_store, tmp_path):
    (tmp_path / "empty").mkdir()
    for name in ("empty", "deep/er/new"):
        assert replace_problem(tmp_path / name, "folder") is None
        save_folder(chat_store, tmp_path / name)
        assert (tmp_path / name / "config.json").exists()


def add_file(name):
    return lambda folder: (folder / name).write_text("my work")


def add_link(folder):
    (folder / "vocab.txt").symlink_to(folder.parent / "elsewhere.txt")


@pytest.mark.parametrize("spoil", [
    add_file("thesis.docx"), add_file("notes.txt"), add_file(".hidden"), add_file("model.safetensors.bak"),
    add_file("model-1.safetensors"), lambda f: (f / "photos").mkdir(), lambda f: (f / "vocab.json").mkdir(), add_link,
    lambda f: (f / "model.safetensors").unlink(), lambda f: (f / "config.json").write_text("{}"),
    lambda f: (f / "config.json").write_text("not json"),
], ids=["thesis", "notes", "hidden", "backup", "odd shard", "folder", "folder named like a file", "link",
        "no weights", "other config", "broken config"])
def test_folder_that_is_not_just_a_model_is_refused(chat_store, saved, spoil):
    (saved.parent / "elsewhere.txt").write_text("keep")
    spoil(saved)
    before = sorted(os.listdir(saved))
    assert replace_problem(saved, "folder")
    with pytest.raises(SaveError, match="mine"):
        save_folder(chat_store, saved)
    assert sorted(os.listdir(saved)) == before
    assert sorted(os.listdir(saved.parent)) == ["elsewhere.txt", "mine"]


def test_problem_names_the_file(saved):
    add_file("thesis.docx")(saved)
    assert "thesis.docx" in replace_problem(saved, "folder")


def test_other_kinds_of_target(saved, tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "link").symlink_to(saved)
    (tmp_path / "dangling").symlink_to(tmp_path / "gone")
    assert "file" in replace_problem(tmp_path / "a.txt", "folder")
    assert "link" in replace_problem(tmp_path / "link", "folder")
    assert "link" in replace_problem(tmp_path / "dangling", "folder")
    (tmp_path / "m.gguf").write_bytes(b"GGUF\x03")
    (tmp_path / "fake.gguf").write_bytes(b"dear diary")
    assert replace_problem(tmp_path / "m.gguf", "gguf") is None and replace_problem(tmp_path / "new", "gguf") is None
    assert "isn't a .gguf model" in replace_problem(tmp_path / "fake.gguf", "gguf")
    assert "folder" in replace_problem(saved, "gguf")


def test_sharded_model_is_recognised(saved):
    (saved / "model.safetensors").rename(saved / "model-00001-of-00002.safetensors")
    (saved / "model-00002-of-00002.safetensors").write_bytes(b"x")
    (saved / "model.safetensors.index.json").write_text("{}")
    assert replace_problem(saved, "folder") is None


# ---------------------------------------------------------------------- failures
def test_failed_export_keeps_the_old_model(chat_store, saved, monkeypatch):
    before = contents(saved)

    def export(folder):
        Path(folder, "config.json").write_text("half")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(chat_store, "export", export)
    with pytest.raises(SaveError, match="No space left.*older model there is unchanged"):
        save_folder(chat_store, saved)
    assert contents(saved) == before and os.listdir(saved.parent) == ["mine"]
    with pytest.raises(SaveError, match="Nothing was saved"):
        save_folder(chat_store, saved.parent / "new")
    assert os.listdir(saved.parent) == ["mine"]


def fail_rename(monkeypatch, *which):
    """Make the given renames (0 = old aside, 1 = new in, 2 = old back) fail."""
    real, calls = Path.rename, []

    def rename(self, to):
        calls.append(1)
        if len(calls) - 1 in which:
            raise PermissionError(13, "Permission denied")
        return real(self, to)

    monkeypatch.setattr(Path, "rename", rename)


@pytest.mark.parametrize("which", [0, 1])
def test_failed_swap_keeps_the_old_model(chat_store, saved, monkeypatch, which):
    before = contents(saved)
    fail_rename(monkeypatch, which)
    with pytest.raises(SaveError, match="unchanged"):
        save_folder(chat_store, saved)
    assert contents(saved) == before and os.listdir(saved.parent) == ["mine"]


def test_failed_rollback_says_where_the_old_model_is(chat_store, saved, monkeypatch):
    before = contents(saved)
    fail_rename(monkeypatch, 1, 2)
    with pytest.raises(SaveError) as err:
        save_folder(chat_store, saved)
    (left,) = saved.parent.iterdir()
    assert contents(left) == before and f"“{left.name}”" in err.value.user_message
    assert str(saved.parent) in err.value.user_message


def test_file_added_while_saving_survives(chat_store, saved, monkeypatch):
    real = chat_store.export

    def export(folder):
        real(folder)
        (saved / "thesis.docx").write_text("just saved this")

    monkeypatch.setattr(chat_store, "export", export)
    with pytest.raises(SaveError, match="unchanged"):
        save_folder(chat_store, saved)
    assert (saved / "thesis.docx").read_text() == "just saved this"


def test_old_copy_that_cannot_be_deleted_is_reported(chat_store, saved, monkeypatch):
    monkeypatch.setattr(saving.os, "unlink", lambda p: (_ for _ in ()).throw(PermissionError(13, "no")))
    left = save_folder(chat_store, saved)
    assert left.is_dir() and left.name == ".mine.old"
    s = ModelStore()
    s.load(str(saved))
    assert (s.params[first_mlp(s)].data == 0.25).all()


def test_names_already_taken_are_left_alone(chat_store, saved):
    for name in (".mine.partial", ".mine.old"):
        (saved.parent / name).mkdir()
        (saved.parent / name / "x").write_text("x")
    save_folder(chat_store, saved)
    assert sorted(os.listdir(saved.parent)) == [".mine.old", ".mine.partial", "mine"]
    assert (saved.parent / ".mine.old" / "x").exists()


def test_busy_model_is_not_saved(chat_store, tmp_path):
    with chat_store.acquire("save", "Saving…") as lease:
        with pytest.raises(StoreBusy):
            save_folder(chat_store, tmp_path / "m")
        save_folder(chat_store, tmp_path / "m", lease=lease)
    assert os.listdir(tmp_path) == ["m"]


def test_original_numbers_are_never_saved_by_mistake(chat_store, saved):
    before = contents(saved)
    with chat_store.original_weights():
        with pytest.raises(SaveError, match="comparison"):
            save_folder(chat_store, saved)
    assert contents(saved) == before
    assert torch.all(chat_store.params[first_mlp(chat_store)].data == 0.25)


# ------------------------------------------------------------- more than one chat template
@pytest.fixture
def two_templates(chat_store, tmp_path):
    chat_store.tokenizer.chat_template = {"default": "{{ messages }}", "tool_use": "{{ tools }}"}
    target = tmp_path / "mine"
    assert save_folder(chat_store, target) is None
    assert (target / "additional_chat_templates" / "tool_use.jinja").is_file()
    return target


def test_model_with_extra_templates_can_be_saved_over(chat_store, two_templates, monkeypatch):
    synced, real = [], os.fsync
    if sys.platform == "linux":  # which file it is can't be asked elsewhere
        monkeypatch.setattr(saving.os, "fsync",
                            lambda fd: (synced.append(os.readlink(f"/proc/self/fd/{fd}")), real(fd)))
    assert replace_problem(two_templates, "folder") is None
    assert save_folder(chat_store, two_templates) is None  # None: the older copy could be deleted
    assert os.listdir(two_templates.parent) == ["mine"]
    assert (two_templates / "additional_chat_templates" / "tool_use.jinja").read_text() == "{{ tools }}"
    assert sys.platform != "linux" or any(name.endswith("tool_use.jinja") for name in synced)


@pytest.mark.parametrize("spoil", [
    add_file("notes.txt"), lambda f: (f / "more").mkdir(), lambda f: (f / "x.jinja").mkdir(),
    lambda f: (f / "x.jinja").symlink_to("/etc/hostname"),
], ids=["notes", "folder", "folder named like a template", "link"])
def test_templates_folder_with_anything_else_is_refused(chat_store, two_templates, spoil):
    spoil(two_templates / "additional_chat_templates")
    assert "additional_chat_templates/" in replace_problem(two_templates, "folder")
    with pytest.raises(SaveError):
        save_folder(chat_store, two_templates)
    assert os.listdir(two_templates.parent) == ["mine"]


def test_link_named_like_the_templates_folder_is_refused(chat_store, saved, tmp_path):
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "a.jinja").write_text("keep")
    (saved / "additional_chat_templates").symlink_to(tmp_path / "elsewhere")
    assert replace_problem(saved, "folder")
    assert not saving._delete(saved) or (tmp_path / "elsewhere" / "a.jinja").exists()


# ------------------------------------------------------------------- after a killed save
KILLED = """
import os, signal, sys
sys.path[:0] = sys.argv[1:3]
from pathlib import Path
from conftest import build_chat_model, build_tokenizer
from weightpad import saving
from weightpad.model_store import ModelStore
s = ModelStore()
s.attach(build_chat_model(1), build_tokenizer(), "tiny")
real, renames = Path.rename, []
def die(*_):
    os.kill(os.getpid(), getattr(signal, 'SIGKILL', signal.SIGTERM))
def rename(self, to):
    if renames:
        die()
    renames.append(1)
    return real(self, to)
if sys.argv[4] == "writing":
    saving._flush = die
else:
    Path.rename = rename
saving.save_folder(s, sys.argv[3])
"""


def killed_save(target, moment):
    tests = Path(__file__).resolve().parent
    out = subprocess.run([sys.executable, "-c", KILLED, str(tests.parent), str(tests), str(target), moment],
                         capture_output=True, text=True)
    assert out.returncode in (-9, 15), out.stderr[-2000:]


def test_unfinished_copy_of_a_killed_save_is_removed(chat_store, saved):
    before = contents(saved)
    killed_save(saved, "writing")
    (saved.parent / ".mine.partial" / ".tmpAb12Cd").write_bytes(b"half a file")
    assert sorted(os.listdir(saved.parent)) == [".mine.partial", "mine"] and contents(saved) == before
    save_folder(chat_store, saved)
    assert os.listdir(saved.parent) == ["mine"]


def test_older_model_of_a_killed_save_gets_its_name_back(chat_store, saved):
    before = contents(saved)
    killed_save(saved, "swapping")
    assert sorted(os.listdir(saved.parent)) == [".mine.old", ".mine.partial"]
    assert saving.recover(saved) and not saving.recover(saved)
    assert contents(saved) == before
    killed_save(saved, "swapping")
    save_folder(chat_store, saved)  # a save brings it back too, and then replaces it
    assert os.listdir(saved.parent) == ["mine"]
    s = ModelStore()
    s.load(str(saved))
    assert (s.params[first_mlp(s)].data == 0.25).all()


def test_older_model_survives_when_the_next_save_fails_too(chat_store, saved, monkeypatch):
    before = contents(saved)
    killed_save(saved, "swapping")
    monkeypatch.setattr(chat_store, "export", lambda _folder: (_ for _ in ()).throw(OSError(28, "No space left")))
    with pytest.raises(SaveError, match="older model there is unchanged"):
        save_folder(chat_store, saved)
    assert contents(saved) == before


def test_listing_the_models_recovers_them(saved, monkeypatch):
    from weightpad import models

    monkeypatch.setattr(models, "library_dir", lambda create=False: saved.parent)
    saved.rename(saved.with_name(".mine.old2"))
    (saved.parent / ".notes.old").mkdir()
    (saved.parent / ".notes.old" / "diary.txt").write_text("x")
    assert [m.name for m in models.saved_models()] == ["mine"]
    assert sorted(os.listdir(saved.parent)) == [".notes.old", "mine"]


def test_copies_in_use_or_not_ours_are_left_alone(chat_store, saved):
    folder = saved.parent
    shutil.copytree(saved, folder / ".mine.partial")
    (folder / ".mine.partial2").symlink_to(folder / ".mine.partial")
    (folder / ".mine.partial3").write_text("a file")
    shutil.copytree(saved, folder / ".yours.old")
    with saving._claim(folder / ".mine.partial") as mine, saving._claim(folder / ".yours.old"):
        assert mine
        save_folder(chat_store, saved)
        assert not saving.recover(folder / "yours")
    assert sorted(os.listdir(folder)) == [".mine.partial", ".mine.partial2", ".mine.partial3", ".yours.old", "mine"]
    assert (folder / ".mine.partial" / "config.json").exists()
    assert saving.recover(folder / "yours")


@pytest.fixture
def windows_locks(monkeypatch):
    monkeypatch.setattr(saving, "fcntl", None)


def test_windows_locks(windows_locks, tmp_path):
    """Windows has no fcntl."""
    model, link = tmp_path / ".m.old", tmp_path / "link"
    model.mkdir()
    link.symlink_to(model)
    with saving._claim(model) as mine, saving._claim(model) as other:
        assert mine and not other
    with saving._claim(model) as again, saving._claim(link) as a_link, saving._claim(tmp_path / "gone") as gone:
        assert again and not a_link and not gone
    assert sorted(os.listdir(tmp_path)) == [".m.old", "link"]


def test_recovering_with_windows_locks(windows_locks, chat_store, saved):
    test_copies_in_use_or_not_ours_are_left_alone(chat_store, saved)


def test_saving_works_without_locks(tmp_path, monkeypatch, store):
    monkeypatch.setattr(saving, "fcntl", None)
    for _ in range(2):  # the second one replaces the first
        saving.save_folder(store, tmp_path / "m")
        with saving.partial_file(tmp_path / "m.gguf") as f:
            f.write_text("x")
            os.replace(f, tmp_path / "m.gguf")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["m", "m.gguf"]


@pytest.mark.parametrize("name", ["m", "m.gguf"])
def test_what_appears_during_a_save_is_not_replaced(tmp_path, monkeypatch, chat_store, name):
    """An agent asked to save under a free name; nobody agreed to replacing something."""
    from weightpad import gguf_export

    store, target = chat_store, tmp_path / name
    real = store.check_can_save

    def appears():
        real()
        target.write_text("someone else's")
    monkeypatch.setattr(store, "check_can_save", appears)
    with pytest.raises(SaveError, match="appeared"):
        if name == "m":
            save_folder(store, target, replace=False)
        else:
            gguf_export.export_gguf(store, target, replace=False)
    assert target.read_text() == "someone else's" and [p.name for p in tmp_path.iterdir()] == [name]


def test_a_saved_model_does_not_say_where_the_original_was(tmp_path, chat_store):
    """The path often holds the user's real name, and saved models get shared."""
    from weightpad import gguf_export

    store = chat_store
    store.model_id = "/home/jane-doe/models/tiny"
    store.model.config._name_or_path = store.tokenizer.name_or_path = store.model_id
    store.tokenizer.init_kwargs["name_or_path"] = store.model_id
    save_folder(store, tmp_path / "m")
    gguf_export.export_gguf(store, tmp_path / "m.gguf")
    for file in tmp_path.rglob("*"):
        assert file.is_dir() or b"jane-doe" not in file.read_bytes(), file.name
