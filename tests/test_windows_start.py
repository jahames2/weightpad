# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""WeightPad.bat and packaging/windows/start.py. The second only needs Python, so it is tried out on every system:
with real virtual environments and a pretend pip, which "installs" empty packages. Nothing is downloaded."""
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from test_run_sh import FAKE_PIP

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "packaging" / "windows"


class Setup:
    def __init__(self, tmp_path, monkeypatch):
        self.log, self.here, self.monkeypatch = tmp_path / "pip.log", tmp_path / "a folder (1) & more", monkeypatch
        monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "local"))
        monkeypatch.setenv("PIP_LOG", str(self.log))
        spec = importlib.util.spec_from_file_location("windows_start", FOLDER / "start.py")
        self.start = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.start)
        (self.here / "weightpad").mkdir(parents=True)
        for name in ("requirements.txt", "constraints.txt"):
            shutil.copy(ROOT / name, self.here)
        (self.here / "weightpad" / "__main__.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "Path(__file__).with_name('new').write_text(repr(sys.argv[1:]))\n"
            "Path(__file__).with_name('new').rename(Path(__file__).with_name('started'))\n")
        monkeypatch.setattr(self.start, "HERE", str(self.here))
        self.real_call = subprocess.call
        monkeypatch.setattr(self.start.subprocess, "call", self.call)

    def call(self, command, **options):
        if "venv" in command:
            with self.log.open("a") as f:
                f.write('"venv"\n')
            code = self.real_call([*command[:3], "--without-pip", command[3]], **options)
            site = next(Path(self.start.ENV).rglob("site-packages"))
            (site / "pip").mkdir()
            (site / "pip" / "__main__.py").write_text(FAKE_PIP)
            return code
        assert "powershell" not in command
        return self.real_call(command, **options)

    def run(self, *args):
        """(exit code, what pip and venv were asked to do)"""
        self.log.write_text("")
        code = self.start.main(list(args))
        return code, [json.loads(line) for line in self.log.read_text().splitlines()]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    return Setup(tmp_path, monkeypatch)


def test_first_start_installs_and_later_ones_dont(setup):
    code, did = setup.run("--setup-only")
    assert code == 0 and did[0] == "venv" and len(did) == 3
    assert "--no-deps" in did[1] and setup.start.TORCH_INDEX in did[1] and "constraints.txt" in did[1]
    assert "torch==9.9.0+cpu" in did[2] and "requirements.txt" in did[2]
    code, did = setup.run("model.gguf")
    assert code == 0 and not did
    started, deadline = setup.here / "weightpad" / "started", time.time() + 20
    while True:
        try:
            said = started.read_text()
            break
        except (FileNotFoundError, PermissionError):  # Windows refuses for a moment while the other program renames it
            assert time.time() < deadline
            time.sleep(0.02)
    assert said == "['model.gguf']"


def test_interrupted_setup_starts_over(setup):
    setup.run("--setup-only")
    Path(setup.start.UNFINISHED).touch()
    code, did = setup.run("--setup-only")
    assert code == 0 and did[0] == "venv" and not Path(setup.start.UNFINISHED).exists()


def test_two_setups_at_once_leave_each_other_alone(setup, capfd):
    Path(setup.start.HOME).mkdir(parents=True)
    with setup.start.only_one():
        assert setup.run("--setup-only") == (1, []) and "another window" in capfd.readouterr().out
    assert setup.run("--setup-only")[0] == 0


def test_an_update_only_installs_packages(setup):
    setup.run("--setup-only")
    with (setup.here / "requirements.txt").open("a") as f:
        f.write("# changed\n")
    code, did = setup.run("--setup-only")
    assert code == 0 and "venv" not in did and len(did) == 2


def test_its_own_python_never_replaces_itself(setup):
    """Windows can't delete a program that is running; WeightPad.bat then tries the computer's own Python."""
    setup.run("--setup-only")
    Path(setup.start.UNFINISHED).touch()
    setup.monkeypatch.setattr(setup.start.sys, "prefix", setup.start.ENV)
    assert setup.run("--setup-only") == (setup.start.OTHER_PYTHON, [])
    assert Path(setup.start.PYTHON).exists()


@pytest.mark.parametrize("fails, code, tries", [("once", 0, 3), ("constrained", 0, 4), ("always", 1, 3)])
def test_failing_downloads(setup, capfd, fails, code, tries):
    setup.monkeypatch.setenv("PIP_FAILS", fails)
    result, did = setup.run("--setup-only")
    assert result == code and len(did) == 1 + tries
    assert ("no internet connection" in capfd.readouterr().out) == bool(code)
    setup.monkeypatch.delenv("PIP_FAILS")
    if code:  # what is there is kept
        result, did = setup.run("--setup-only")
        assert result == 0 and "venv" not in did


def test_pythons_that_dont_fit(setup):
    s = setup.start
    setup.monkeypatch.setattr(s.sys, "executable", r"C:\Users\kim\AppData\Local\Microsoft\WindowsApps\python.exe")
    assert setup.run() == (s.OTHER_PYTHON, [])
    setup.monkeypatch.setattr(s.sys, "executable", sys.base_prefix)
    setup.monkeypatch.setattr(s.sys, "version_info", (3, 10, 9))
    assert setup.run() == (s.OTHER_PYTHON, [])


def test_opened_inside_the_zip(setup, capfd):
    (setup.here / "constraints.txt").unlink()
    assert setup.run() == (1, []) and "extract the whole .zip" in capfd.readouterr().out


def test_shortcut_is_offered_once_and_follows_the_folder(setup, tmp_path):
    s, asked, made = setup.start, [], []
    setup.monkeypatch.setattr(s.sys, "stdin", type("Console", (), {"isatty": lambda self: True})())
    setup.monkeypatch.setattr("builtins.input", lambda text: asked.append(text) or "")
    setup.monkeypatch.setattr(s, "make_shortcut", lambda: made.append(s.HERE) or s.write(s.SHORTCUT_FOR, s.HERE) or True)
    setup.run("--setup-only")
    Path(s.UNFINISHED).touch()
    setup.run("--setup-only")
    assert len(asked) == len(made) == 1
    old = setup.here
    old.rename(tmp_path / "moved")
    setup.monkeypatch.setattr(s, "HERE", str(tmp_path / "moved"))
    setup.run("--setup-only")
    setup.run("--setup-only")
    assert made == [str(old), str(tmp_path / "moved")]


def test_a_no_to_the_shortcut_is_remembered(setup):
    s = setup.start
    setup.monkeypatch.setattr(s.sys, "stdin", type("Console", (), {"isatty": lambda self: True})())
    setup.monkeypatch.setattr("builtins.input", lambda text: "n")
    setup.monkeypatch.setattr(s, "make_shortcut", lambda: pytest.fail("not wanted"))
    setup.run("--setup-only")
    assert s.read(s.SHORTCUT_FOR) == ""
    setup.run("--setup-only")


def test_the_batch_file():
    raw = (ROOT / "WeightPad.bat").read_bytes()
    assert raw.isascii() and raw.count(b"\n") == raw.count(b"\r\n")  # cmd.exe misreads anything else
    text = raw.decode()
    assert r"packaging\windows\start.py" in text and "weightpad\\env\\Scripts\\python.exe" in text
    labels = {x.lower() for x in re.findall(r"(?m)^:(\w+)", text)}
    used = {x.lower() for x in re.findall(r"(?:goto|call) :?(\w+)", text)}
    assert used == labels, (used, labels)
    versions = re.search(r"in \(([\d. ]+)\)", text)[1].split()
    assert all((3, 11) <= tuple(map(int, v.split("."))) for v in versions)


def test_the_icon_has_every_size():
    data = (FOLDER / "weightpad.ico").read_bytes()
    assert data[:4] == b"\0\0\1\0" and data[4] == 7
    from PySide6.QtGui import QImageReader

    assert QImageReader(str(FOLDER / "weightpad.ico")).canRead()
