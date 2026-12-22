# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What differs between Linux, Windows and macOS. The rest of the app asks here instead of looking itself."""
from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

WINDOWS = sys.platform == "win32"
MAC = sys.platform == "darwin"
STARTER = "WeightPad.bat" if WINDOWS else "run.sh"  # what sets WeightPad up and starts it


# --------------------------------------------------------------------------- folders
def _folder(xdg: str, windows: str, mac: str, linux: str) -> Path:
    """The per-user folder this system has for it. The XDG variables count everywhere: tests set them."""
    home = Path.home()
    chosen = os.environ.get(xdg) or (os.environ.get(windows) if WINDOWS else "")
    if chosen and os.path.isabs(chosen):
        return Path(chosen)
    return home / ({"APPDATA": "AppData/Roaming", "LOCALAPPDATA": "AppData/Local"}[windows] if WINDOWS else
                   mac if MAC else linux)


def data_dir() -> Path:
    """For what the user makes: presets, and the edits that are kept between two starts."""
    return _folder("XDG_DATA_HOME", "APPDATA", "Library/Application Support", ".local/share") / "weightpad"


def cache_dir() -> Path:
    """For what can be made again at any time."""
    return _folder("XDG_CACHE_HOME", "LOCALAPPDATA", "Library/Caches", ".cache") / "weightpad"


def settings():
    """The window's settings: the usual file on Linux, and a plain .ini file elsewhere instead of the registry."""
    from PySide6.QtCore import QSettings

    if WINDOWS or MAC:
        return QSettings(QSettings.IniFormat, QSettings.UserScope, "weightpad", "weightpad")
    return QSettings("weightpad", "weightpad")


# --------------------------------------------------------------------------- paths in text
def is_path(text: str) -> bool:
    """Whether the text says where something is on this computer, and isn't a name such as Qwen/Qwen2.5-0.5B."""
    starts = ("~", "/", "\\", "./", "../", ".\\", "..\\") if WINDOWS else ("~", "./", "../")
    return os.path.isabs(text) or text.startswith(starts)


def last_part(name: str) -> str:
    """“model” for both “maker/model” and the path of a folder called model."""
    return os.path.basename(name.rstrip("/\\" if WINDOWS else "/"))


RESERVED = re.compile(r"^(?:con|prn|aux|nul|com\d|lpt\d)(?=\.|$)", re.I)


def allowed_name(name: str) -> str:
    """Windows keeps a few names for itself: it can't make a file called “aux.gguf”."""
    return RESERVED.sub(lambda m: m[0] + "-model", name)


def replace(new: Path, old: Path) -> None:
    """os.replace(), but on Windows it has some patience with a virus scanner that is just looking at the file."""
    for wait in (0.05, 0.1, 0.2, 0.4) if WINDOWS else ():
        try:
            return os.replace(new, old)
        except PermissionError:
            time.sleep(wait)
    os.replace(new, old)


# --------------------------------------------------------------------------- words
def keys(text: str) -> str:
    """A shortcut as it is written on this computer's keyboard: Ctrl+Shift+S, or ⇧⌘S on a Mac."""
    if not MAC:
        return text
    return text.replace("Ctrl+Shift+", "⇧⌘").replace("Ctrl+", "⌘").replace("Shift+", "⇧").replace("Alt+", "⌥")


# --------------------------------------------------------------------------- starting up
def before_start() -> None:
    """Called first of all when the window is going to open."""
    if not WINDOWS:
        return
    if sys.stdout is None or sys.stderr is None:  # pythonw has no console, and libraries that print would crash
        try:
            cache_dir().mkdir(parents=True, exist_ok=True)
            log = open(cache_dir() / "last-start.log", "w", encoding="utf-8", errors="replace", buffering=1)  # noqa: SIM115
        except OSError:  # another window has it, or the disk is full
            log = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
        sys.stdout, sys.stderr = sys.stdout or log, sys.stderr or log
    try:
        import ctypes

        # or the taskbar shows Python's icon, and puts WeightPad together with other Python programs
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("jahames.weightpad")
    except (AttributeError, OSError):
        pass
