# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What run.sh is on Linux and macOS: sets WeightPad up the first time, and starts it. WeightPad.bat runs this.

The packages go into %LOCALAPPDATA%\\weightpad\\env and not into this folder: some of their paths are so long that
Windows refuses them inside a deep folder, and Documents and Desktop are often copied to OneDrive.

This may only use what comes with Python, and has to be readable for old Pythons, to tell people theirs is too old.
"""
import os
import shutil
import subprocess
import sys
import zlib

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HOME = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~/AppData/Local"), "weightpad")
ENV = os.path.join(HOME, "env")
BIN = os.path.join(ENV, "Scripts" if os.name == "nt" else "bin")
PYTHON = os.path.join(BIN, "python.exe" if os.name == "nt" else "python")
WINDOW_PYTHON = os.path.join(BIN, "pythonw.exe" if os.name == "nt" else "python")  # the one without a black window
UNFINISHED = os.path.join(HOME, "env-unfinished")  # exists while env is being changed; left behind = interrupted
INSTALLED = os.path.join(HOME, "env-installed")    # fingerprint of the package lists that were installed
SHORTCUT_FOR = os.path.join(HOME, "shortcut")      # the folder the Start menu entry points to; empty = not wanted
PACKAGES = "torch", "transformers", "accelerate", "huggingface_hub", "gguf", "numpy", "PySide6"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
OLDEST = 3, 11
FAILED, OTHER_PYTHON = 1, 9  # exit codes WeightPad.bat knows: stop, or try the next Python


class Problem(Exception):
    """Setup can't go on. The message says what to do."""


def read(path):
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except (OSError, UnicodeError):
        return None


def write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def remove(path):
    if os.path.exists(path):
        os.remove(path)


def fingerprint():
    lists = [read(os.path.join(HERE, name)) for name in ("requirements.txt", "constraints.txt")]
    if None in lists:
        raise Problem("Some of WeightPad's files are missing. If you opened WeightPad.bat inside the .zip file, "
                      "extract the whole .zip first (right-click it, “Extract All…”), then open WeightPad.bat in the "
                      "new folder.")
    return str(zlib.crc32("".join(lists).encode()))


def in_env():
    """Whether this program itself runs in WeightPad's own environment."""
    return os.path.normcase(os.path.realpath(sys.prefix)) == os.path.normcase(os.path.realpath(ENV))


def suitable():
    """Whether this Python can run WeightPad. The one from the Microsoft Store can't: Windows quietly puts what it
    writes in another place, where nothing else can find it."""
    return (sys.version_info >= OLDEST and sys.maxsize > 2 ** 32
            and "windowsapps" not in (sys.executable + sys.base_prefix).lower())


def works(*args):
    """Whether WeightPad's own Python can do this."""
    try:
        return subprocess.call([PYTHON, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) == 0
    except OSError:
        return False


def ready():
    """A quick look, without loading the big packages, at whether everything is in place."""
    return (not os.path.exists(UNFINISHED) and read(INSTALLED) == fingerprint()
            and works("-c", "import sys\nfrom importlib.util import find_spec\n"
                            "sys.exit(sys.version_info < %r or not all(find_spec(n) for n in %r))" % (OLDEST, PACKAGES)))


# ------------------------------------------------------------------------- installing
def pip(*args):
    env = dict(os.environ, PIP_USER="0")  # “user = true” in someone's pip settings makes every install here fail
    return subprocess.call([PYTHON, "-m", "pip", "install", "--disable-pip-version-check", "--no-input", *args],
                           cwd=HERE, env=env) == 0


def install_packages(*options):
    """torch in its CPU version from its own address, then everything else from PyPI."""
    torch = next(line.strip() for line in read(os.path.join(HERE, "requirements.txt")).splitlines()
                 if line.startswith("torch"))
    # --no-deps: the small packages torch needs come from PyPI in the second step
    if not pip(torch, "--no-deps", "--index-url", TORCH_INDEX, *options):
        return False
    # naming the exact build (2.x.y+cpu) keeps pip from swapping it for another one
    version = subprocess.check_output([PYTHON, "-c", "from importlib.metadata import version; print(version('torch'))"])
    return pip("-r", "requirements.txt", "torch==" + version.decode().strip(), *options)


def make_env():
    """A new, empty environment. This never runs from inside the old one, which Windows couldn't delete then."""
    try:
        if os.path.lexists(ENV):
            print("Rebuilding WeightPad's Python environment (it was unfinished, or Python has changed since).")
            shutil.rmtree(ENV)
        else:
            print("Setting up WeightPad. This happens once and usually takes a few minutes.")
        print("It downloads about 350 MB of Python packages (mostly PyTorch and Qt) and needs about 2 GB of disk "
              "space.\nYou can keep using your computer. Leave this window open.\n", flush=True)
        done = subprocess.call([sys.executable, "-m", "venv", ENV]) == 0
    except OSError as ex:
        raise Problem("WeightPad's folder for packages, %s, couldn't be prepared (%s). If WeightPad is open, close it "
                      "and try again." % (ENV, ex.strerror or ex))
    if not done:
        raise Problem("The Python environment couldn't be created in %s. The message above says why." % ENV)


def only_one():
    """An open file that no other setup can lock until it is closed: two at once would delete each other's work."""
    f = open(os.path.join(HOME, "env-lock"), "w")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise Problem("WeightPad is already being set up in another window. Wait for it to finish, then open "
                      "WeightPad.bat again.")
    return f


def setup():
    os.makedirs(HOME, exist_ok=True)
    with only_one():
        return 0 if ready() else install()  # ready: the other window finished while we were looking


def install():
    wanted = fingerprint()
    sound = not os.path.exists(UNFINISHED) and works("-m", "pip", "--version")
    if not sound and in_env():
        return OTHER_PYTHON  # it can't replace itself
    write(UNFINISHED, "")
    if sound:
        print("Installing the packages this version of WeightPad needs.", flush=True)
    else:
        make_env()
    # twice, because a short network failure shouldn't end in versions nobody has tested
    for again in "\nThat didn't work. Trying once more.", None:
        if install_packages("-c", "constraints.txt"):
            break
        if again:
            print(again, flush=True)
    else:
        print("\nThe tested package versions couldn't all be installed. Trying the newest ones that fit this computer.",
              flush=True)
        if not install_packages():
            remove(UNFINISHED)  # pip stopped by itself, so what is there is sound and needn't be downloaded again
            raise Problem("The packages couldn't be installed. The lines starting with ERROR above say why. Most often "
                          "it's one of these:\n"
                          "  - no internet connection: check it and open WeightPad.bat again; it carries on where it "
                          "stopped\n"
                          "  - a full disk: about 2 GB should be free on the drive with your user folder\n"
                          "  - WeightPad is still open: close it first")
    write(INSTALLED, wanted)
    remove(UNFINISHED)
    if not ready():
        raise Problem("The packages were installed, but some still can't be found. Delete the folder %s and open "
                      "WeightPad.bat again." % ENV)
    print("\nWeightPad is ready.\n")
    return 0


# ------------------------------------------------------------------------- Start menu
MAKE_SHORTCUT = ("$ErrorActionPreference = 'Stop'; "
                 "$file = Join-Path ([Environment]::GetFolderPath('Programs')) 'WeightPad.lnk'; "
                 "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($file); "
                 "$s.TargetPath = Join-Path $env:WEIGHTPAD_HERE 'WeightPad.bat'; "
                 "$s.WorkingDirectory = $env:WEIGHTPAD_HERE; "
                 "$s.IconLocation = Join-Path $env:WEIGHTPAD_HERE 'packaging\\windows\\weightpad.ico'; "
                 "$s.Description = 'Open a small AI model and edit its numbers'; "
                 "$s.WindowStyle = 7; $s.Save()")  # 7: the black window starts small, in the taskbar


def make_shortcut():
    """The folder's name goes through the environment, so that no character in it can mean anything to PowerShell."""
    try:
        made = subprocess.call(["powershell", "-NoProfile", "-Command", MAKE_SHORTCUT],
                               env=dict(os.environ, WEIGHTPAD_HERE=HERE)) == 0
    except OSError:
        made = False
    if made:
        write(SHORTCUT_FOR, HERE)
    return made


def offer_shortcut():
    """Asked once, right after the first setup."""
    if read(SHORTCUT_FOR) is not None or not sys.stdin or not sys.stdin.isatty():
        return
    try:
        answer = input("Add WeightPad to your Start menu? (Y/n) ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        return
    if answer in ("", "y", "yes"):
        print("Done. You'll find it there as WeightPad." if make_shortcut() else
              "That didn't work, but you can always open WeightPad.bat in this folder.")
    else:
        write(SHORTCUT_FOR, "")


def repair_shortcut():
    """The entry holds this folder's full path, so moving the folder breaks it: point it here again."""
    old = read(SHORTCUT_FOR)
    if old and old != HERE and not os.path.exists(old):
        make_shortcut()


# ------------------------------------------------------------------------------ main
def start(args):
    env = dict(os.environ, PYTHONPATH=HERE)
    detached = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    with open(os.path.join(HOME, "last-start.log"), "w") as log:  # what would be in the terminal elsewhere
        subprocess.Popen([WINDOW_PYTHON, "-P", "-m", "weightpad", *args], cwd=os.path.expanduser("~"), env=env,
                         creationflags=detached, stdin=subprocess.DEVNULL, stdout=log, stderr=log)


def main(args):
    if not suitable():
        return OTHER_PYTHON
    for stream in filter(None, (sys.stdout, sys.stderr)):
        stream.reconfigure(errors="replace")  # an old console may not know every character
    try:
        if ready():
            repair_shortcut()
        else:
            code = setup()
            if code:
                return code
            offer_shortcut()
        if args[:1] != ["--setup-only"]:
            start(args)
        return 0
    except Problem as problem:
        print("\n%s" % problem, flush=True)
    except KeyboardInterrupt:
        print("\nSetup was stopped. Open WeightPad.bat again to finish it.", flush=True)
    except OSError as ex:
        print("\nWeightPad couldn't be set up: %s" % ex, flush=True)
    return FAILED


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
