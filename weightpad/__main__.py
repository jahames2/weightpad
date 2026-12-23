# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Starts the app: `python -m weightpad`, or the `weightpad` command of an installed package.
`weightpad mcp` instead starts the small program that connects an agent to the open window, and `weightpad check` and
`weightpad health` test a model in the terminal (terminal.py).

Qt needs a few libraries that come from the Linux distribution, not from pip. Without them it stops
with "could not load the Qt platform plugin" or an ImportError, so they are checked here first and
the message names the packages to install.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys

# library: its package for apt, dnf and pacman
ALWAYS = {
    "libglib-2.0.so.0": ("libglib2.0-0", "glib2", "glib2"),
    "libgthread-2.0.so.0": ("libglib2.0-0", "glib2", "glib2"),
    "libEGL.so.1": ("libegl1", "libglvnd-egl", "libglvnd"),
    "libGL.so.1": ("libgl1", "libglvnd-glx", "libglvnd"),
    "libfontconfig.so.1": ("libfontconfig1", "fontconfig", "fontconfig"),
    "libdbus-1.so.3": ("libdbus-1-3", "dbus-libs", "dbus"),
    "libgssapi_krb5.so.2": ("libgssapi-krb5-2", "krb5-libs", "krb5"),
    "libxkbcommon.so.0": ("libxkbcommon0", "libxkbcommon", "libxkbcommon"),
}
X11 = {
    "libxcb-cursor.so.0": ("libxcb-cursor0", "xcb-util-cursor", "xcb-util-cursor"),
    "libxkbcommon-x11.so.0": ("libxkbcommon-x11-0", "libxkbcommon-x11", "libxkbcommon-x11"),
    "libxcb-icccm.so.4": ("libxcb-icccm4", "xcb-util-wm", "xcb-util-wm"),
    "libxcb-image.so.0": ("libxcb-image0", "xcb-util-image", "xcb-util-image"),
    "libxcb-keysyms.so.1": ("libxcb-keysyms1", "xcb-util-keysyms", "xcb-util-keysyms"),
    "libxcb-render-util.so.0": ("libxcb-render-util0", "xcb-util-renderutil", "xcb-util-renderutil"),
    "libxcb-shape.so.0": ("libxcb-shape0", "libxcb", "libxcb"),
}
INSTALLERS = (("apt-get", "sudo apt install"), ("dnf", "sudo dnf install"), ("pacman", "sudo pacman -S"))


def _loads(library: str) -> bool:
    try:
        ctypes.CDLL(library)
        return True
    except OSError:
        return False


def startup_problem(env=os.environ) -> str | None:
    """Why the window can't open on this computer and what to do about it, or None if it can."""
    if sys.platform == "win32" and not _loads("msvcp140.dll"):
        return ("WeightPad needs a free package from Microsoft that most programs share: the “Visual C++ "
                "Redistributable”. Install it from this address, then start WeightPad again:\n\n"
                f"https://aka.ms/vs/17/release/vc_redist.{'arm64' if 'ARM' in sys.version else 'x64'}.exe")
    if not sys.platform.startswith("linux"):
        return None
    platform = env.get("QT_QPA_PLATFORM", "")
    if not (platform or env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")):
        return ("WeightPad opens a window, but there is no desktop here to show it on.\n"
                "Start it from a terminal inside your desktop session, not over a plain SSH connection.")
    needed = dict(ALWAYS)
    if platform.startswith("xcb") or not (platform or env.get("WAYLAND_DISPLAY")):
        needed.update(X11)
    missing = [lib for lib in needed if not _loads(lib)]
    if not missing:
        return None
    lines = ["WeightPad can't open its window because some system libraries are missing: " + ", ".join(missing) + "."]
    for column, (tool, command) in enumerate(INSTALLERS):
        if shutil.which(tool):
            packages = dict.fromkeys(needed[lib][column] for lib in missing)
            lines += ["Install them with:", "", f"    {command} {' '.join(packages)}", "", "then start WeightPad again."]
            break
    else:
        lines.append("Install the packages that contain them with your system's package manager, "
                     "then start WeightPad again.")
    return "\n".join(lines)


def tell_windows(problem: str) -> None:
    ctypes.windll.user32.MessageBoxW(None, problem, "WeightPad can't start", 0x10)


def main():
    if sys.argv[1:2] == ["mcp"]:  # no window, so none of the checks below
        from .agent_bridge import main as bridge

        sys.exit(bridge())
    if sys.argv[1:2] in (["check"], ["health"]):
        from .terminal import main as terminal

        started_in = os.environ.get("WEIGHTPAD_STARTED_IN")  # run.sh works in its own folder
        if started_in and os.path.isdir(started_in):
            os.chdir(started_in)
        sys.exit(terminal(sys.argv[1:]))
    from .system import before_start

    before_start()
    problem = startup_problem()
    if problem:
        print(problem, file=sys.stderr)
        # started from the app menu, nobody sees the terminal output
        if sys.platform == "win32":
            tell_windows(problem)
        elif not sys.stderr.isatty() and shutil.which("notify-send"):
            subprocess.run(["notify-send", "--app-name=WeightPad", "WeightPad can't start", problem], check=False)
        sys.exit(1)
    try:
        from .main import main as run
    except Exception as ex:
        if sys.platform == "win32":  # there is no terminal to read it in
            tell_windows(f"One of its parts couldn't be loaded. Opening WeightPad.bat again may repair it.\n\n{ex}")
        raise
    run()


if __name__ == "__main__":
    main()
