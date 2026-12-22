# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Saving the edited model over an older one, without ever destroying anything else.

A folder is replaced only when every single file in it is recognisably part of a saved model.
The new copy is written next to it first; the old one is set aside, and deleted only once the
new one is in place.

If WeightPad is killed on the way, hidden copies stay behind: ".name.partial" (unfinished) and ".name.old"
(the older model, set aside). Whoever is still working on such a copy holds a lock on it, which ends with
the program. So the next save can tell which ones are abandoned: it deletes unfinished copies, and an
older model that is left only under its hidden name gets its own name back (recover()).
"""
from __future__ import annotations

import json
import os
import re
import stat
from contextlib import contextmanager, suppress
from pathlib import Path

try:
    import fcntl
except ImportError:  # Windows: see _claim_on_windows()
    fcntl = None

WEIGHTS = re.compile(r"(model|pytorch_model)(-\d{5}-of-\d{5})?\.(safetensors|bin)")
# What saving a model and its tokenizer writes. Anything else may be someone's own work.
MODEL_FILES = {
    "config.json", "generation_config.json", "model.safetensors.index.json", "pytorch_model.bin.index.json",
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
    "chat_template.jinja", "chat_template.json", "vocab.json", "vocab.txt", "merges.txt",
    "tokenizer.model", "spiece.model", "sentencepiece.bpe.model",
}
TEMPLATES = "additional_chat_templates"  # the one folder a saved model can contain; only .jinja files belong in it
UNFINISHED = re.compile(r"\.tmp\w{6}")    # what the safetensors library calls a file until it is complete


class SaveError(RuntimeError):
    """The model wasn't saved. `user_message` is plain and says what is on the disk now."""

    def __init__(self, user_message: str):
        super().__init__(user_message)
        self.user_message = user_message


def replace_problem(target: Path, fmt: str) -> str | None:
    """Why saving a "folder" or "gguf" model at `target` would destroy something else, or None if it's fine."""
    target = Path(target)
    if not os.path.lexists(target):
        return None
    if target.is_symlink():
        return f"“{target.name}” is a link to somewhere else. Choose another name."
    try:
        return _file_problem(target) if fmt == "gguf" else _folder_problem(target)
    except OSError as ex:
        return f"WeightPad can't look inside “{target.name}” ({ex.strerror or ex}). Choose another name."


def _file_problem(target: Path) -> str | None:
    if target.is_dir():
        return f"There is already a folder called “{target.name}”. Choose another name."
    if target.is_file():
        with open(target, "rb") as f:
            start = f.read(4)
        if start in (b"GGUF", b""):
            return None
    return f"“{target.name}” isn't a .gguf model, so WeightPad won't replace it. Choose another name."


def _folder_problem(target: Path) -> str | None:
    if not target.is_dir():
        return f"There is already a file called “{target.name}”. Choose another name."
    entries = sorted(os.scandir(target), key=lambda e: e.name)
    for e in entries:
        stranger = _stranger(e)
        if stranger:
            return (f"The folder “{target.name}” contains “{stranger}”, which isn't part of a saved model, so "
                    "WeightPad won't replace it. Choose another name.")
    if entries and not _is_model(target, [e.name for e in entries]):
        return f"The folder “{target.name}” isn't empty and isn't a saved model. Choose another name."
    return None


def _stranger(e: os.DirEntry) -> str | None:
    """The name of what isn't part of a saved model: this entry, or something in it. None if all of it is."""
    if e.is_file(follow_symlinks=False):
        return None if e.name in MODEL_FILES or WEIGHTS.fullmatch(e.name) else e.name
    if e.name != TEMPLATES or not e.is_dir(follow_symlinks=False):
        return e.name
    return next((f"{e.name}/{t.name}" for t in sorted(os.scandir(e.path), key=lambda t: t.name)
                 if not t.is_file(follow_symlinks=False) or not t.name.endswith(".jinja")), None)


def _is_model(folder: Path, names: list[str]) -> bool:
    if "config.json" not in names or not any(WEIGHTS.fullmatch(n) for n in names):
        return False
    try:
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except ValueError:
        return False
    return isinstance(config, dict) and ("model_type" in config or "architectures" in config)


def save_folder(store, target, lease=None, replace: bool = True) -> Path | None:
    """Save the edited model as a Hugging Face folder, replacing an older model there.

    On any failure the older one is still in place and SaveError says so. Returns None, or the
    path of the older copy in the rare case that it couldn't be deleted afterwards. Without `replace`,
    something that turned up at `target` during the save is never touched.
    """
    store.check_lease(lease)
    target = Path(target)
    recover(target)
    problem = store.damage_text() or replace_problem(target, "folder")
    if problem:
        raise SaveError(problem)
    _delete_abandoned(target, "folder")
    new = _unused(target, "partial")
    try:
        try:
            new.mkdir(parents=True)
            with _claim(new):
                store.export(str(new))
                _flush(new)
            if not _is_model(new, os.listdir(new)):
                raise OSError("the new copy is not complete")
        except Exception as ex:
            before = "The older model there is unchanged." if target.exists() else "Nothing was saved."
            raise SaveError(f"“{target.name}” couldn't be saved ({_why(ex)}). {before} "
                            "Check that there is enough free space, or choose another folder.") from ex
        if not replace and os.path.lexists(target):
            raise SaveError(appeared(target))
        return _put_in_place(new, target)
    finally:
        _delete(new)


def appeared(target: Path) -> str:
    return (f"Something called “{target.name}” appeared there during the save. It is unchanged, and the model wasn't "
            "saved. Choose another name.")


def _put_in_place(new: Path, target: Path) -> Path | None:
    with _claim(target):  # it stays claimed under its other name, so nobody "recovers" it in the meantime
        return _swap(new, target)


def _swap(new: Path, target: Path) -> Path | None:
    old = None
    if target.exists():
        aside = _unused(target, "old")
        try:
            target.rename(aside)
        except OSError as ex:
            raise SaveError(f"The older “{target.name}” couldn't be replaced ({_why(ex)}), so it is unchanged. "
                            "Choose another name.") from ex
        old = aside
    try:
        problem = _folder_problem(old) if old else None  # something may have been added while we were saving
        if problem:
            raise OSError("it was changed by something else in the meantime")
        new.rename(target)
    except BaseException as ex:
        if old is None:
            raise SaveError(f"“{target.name}” couldn't be saved ({_why(ex)}). Nothing was saved. "
                            "Choose another folder.") from ex
        try:
            old.rename(target)
        except OSError:
            raise SaveError(f"“{target.name}” couldn't be saved ({_why(ex)}). The older model is safe, but it is now "
                            f"called “{old.name}” in {old.parent}. Rename it to get it back.") from ex
        raise SaveError(f"“{target.name}” couldn't be replaced ({_why(ex)}). The older model there is unchanged. "
                        "Choose another name.") from ex
    if old is not None and not _delete(old):
        return old
    return None


def _why(ex: BaseException) -> str:
    return getattr(ex, "strerror", None) or str(ex) or type(ex).__name__


def _unused(target: Path, what: str) -> Path:
    """A free hidden name next to `target`: on the same disk, so renaming it is instant."""
    n = 1
    while os.path.lexists(path := target.with_name(f".{target.name}.{what}{n if n > 1 else ''}")):
        n += 1
    return path


# ------------------------------------------------------- what a killed save leaves behind
@contextmanager
def _claim(path: Path):
    """Hold a lock on a folder or file while working on it. Yields whether that worked: it doesn't when
    another save has it, or when it is a link or gone. The lock ends with the program, however that ends."""
    if fcntl is None:
        yield from _claim_on_windows(path)
        return
    fd = None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        free = True
    except OSError:
        free = False
    try:
        yield free
    finally:
        if fd is not None:
            os.close(fd)


def _claim_on_windows(path: Path):
    """There a folder can't be locked. Instead a small file next to it says that it is taken. Only one program can
    make that file, and Windows deletes it when the program ends, even if it is killed."""
    note, fd = path.with_name(path.name + ".busy"), None
    if path.exists() and not path.is_symlink():
        try:
            fd = os.open(note, os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_TEMPORARY", 0))
        except OSError:
            pass  # somebody has it, or this folder can't be written to
    try:
        yield fd is not None
    finally:
        if fd is not None:
            os.close(fd)
            with suppress(OSError):
                note.unlink()  # already gone on Windows


def _hidden(target: Path, what: str) -> list[Path]:
    """The hidden copies next to `target`, newest first."""
    pattern = re.compile(re.escape(f".{target.name}.{what}") + r"(\d*)")
    try:
        found = [(int(m[1] or 1), name) for name in os.listdir(target.parent) if (m := pattern.fullmatch(name))]
    except OSError:
        return []
    return [target.with_name(name) for _n, name in sorted(found, reverse=True)]


def recover(target) -> bool:
    """Give a model back its name if a killed save left it only under its hidden one. True if it did."""
    target = Path(target)
    if os.path.lexists(target):
        return False
    for old in _hidden(target, "old"):
        with _claim(old) as free:
            try:
                if free and os.listdir(old) and _folder_problem(old) is None and not os.path.lexists(target):
                    old.rename(target)
                    return True
            except OSError:
                continue
    return False


def recover_all(folder) -> None:
    """recover() every model in a folder."""
    names = {m[1] for name in os.listdir(folder) if (m := re.fullmatch(r"\.(.+)\.old\d*", name))}
    for name in names:
        recover(Path(folder) / name)


def _delete_abandoned(target: Path, fmt: str) -> None:
    """Delete unfinished copies of `target`, if they hold nothing else and no other save is busy with them."""
    for path in _hidden(target, "partial"):
        with _claim(path) as free:
            try:
                if not free:
                    continue
                if fmt == "gguf":
                    st = os.lstat(path)
                    if stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and _file_problem(path) is None:
                        path.unlink()
                elif path.is_dir() and all(UNFINISHED.fullmatch(e.name) and e.is_file(follow_symlinks=False)
                                           or not _stranger(e) for e in os.scandir(path)):
                    _delete(path)
            except OSError:
                continue


@contextmanager
def partial_file(target: Path):
    """Yield the path of a new, empty, hidden file next to `target` to write a .gguf into.

    It is never a file or link that was there before. Move it to `target` when it is complete; else it is deleted.
    """
    _delete_abandoned(target, "gguf")
    while True:
        path = _unused(target, "partial")
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), 0o666)
            break
        except FileExistsError:  # somebody was quicker
            continue
    if fcntl is None:  # Windows can't move an open file
        os.close(fd)
        try:
            with _claim(path):
                yield path
        finally:
            path.unlink(missing_ok=True)
        return
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            pass  # some network folders have no locks
        yield path
    finally:
        try:
            if os.path.samestat(os.fstat(fd), os.lstat(path)):
                path.unlink()
        except OSError:
            pass  # moved to its place
        os.close(fd)


def _flush(folder: Path) -> None:
    """Make sure the files are really on the disk before an older copy is deleted."""
    for root, _folders, names in os.walk(folder):
        for name in names:
            with open(os.path.join(root, name), "rb+") as f:
                os.fsync(f.fileno())


def _delete(folder: Path) -> bool:
    """Delete a folder of ours. Only plain files are deleted, and in subfolders only extra chat templates."""
    try:
        if folder.exists():
            for entry in list(os.scandir(folder)):
                if entry.name == TEMPLATES and entry.is_dir(follow_symlinks=False):
                    for template in list(os.scandir(entry.path)):
                        if template.name.endswith(".jinja"):
                            os.unlink(template.path)
                    os.rmdir(entry.path)
                else:
                    os.unlink(entry.path)
            folder.rmdir()
        return True
    except OSError:
        return False
