# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The Claude plugin in plugins/weightpad: it finds WeightPad wherever it is, and says what to do when it can't."""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import weightpad
from weightpad import agent_bridge
from weightpad.agent_tools import GUIDE, TOOLS

ROOT = Path(__file__).resolve().parents[1]
PLUGIN = ROOT / "plugins" / "weightpad"
SCRIPT = PLUGIN / "scripts" / "weightpad-mcp"
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="agents can't connect on Windows yet")


@pytest.fixture
def data(tmp_path):
    d = tmp_path / "home" / "my data"
    d.mkdir(parents=True)
    return d


def program(path: Path, says: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f'#!/bin/sh\necho {says}; for a in "$@"; do echo "[$a]"; done\n')
    path.chmod(0o755)
    return path


def start(data, *args, path="/usr/bin:/bin"):
    env = {"HOME": str(data.parent), "XDG_DATA_HOME": str(data), "PATH": path}
    return subprocess.run(["sh", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=30)


def remember(monkeypatch, data, command):
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    agent_bridge.remember_command([str(part) for part in command])


# ----------------------------------------------------------------- finding WeightPad
@pytest.mark.parametrize("folder", ["weightpad", "a b", "it's $HOME `id` \"x\" \\n *"])
def test_it_starts_what_weightpad_wrote_down(data, tmp_path, monkeypatch, folder):
    remember(monkeypatch, data, [program(tmp_path / folder / "run.sh", "found"), "-P", "mcp"])
    got = start(data)
    assert got.stdout.splitlines() == ["found", "[-P]", "[mcp]"] and not got.stderr
    assert start(data, "--check").stdout.splitlines() == ["found", "[-P]", "[mcp]", "[--check]"]


def test_a_moved_folder_is_found_through_the_app_menu(data, tmp_path, monkeypatch):
    remember(monkeypatch, data, [tmp_path / "gone" / "run.sh", "mcp"])
    runner = program(tmp_path / "new place" / "run.sh", "menu")
    (data / "applications").mkdir()
    (data / "applications" / "weightpad.desktop").write_text(f"# Added by WeightPad: {runner}\n[Desktop Entry]\n")
    assert start(data).stdout.splitlines() == ["menu", "[mcp]"]


def test_an_installed_package_is_found(data, tmp_path):
    program(tmp_path / "bin" / "weightpad", "package")
    assert start(data, path=f"{tmp_path / 'bin'}:/usr/bin:/bin").stdout.splitlines() == ["package", "[mcp]"]


@pytest.mark.parametrize("args", [(), ("--check",)])
def test_it_says_how_to_get_weightpad(data, args):
    got = start(data, *args)
    assert got.returncode == 1 and "wasn't found" in got.stderr and "github.com/jahames2/weightpad" in got.stderr
    assert not got.stdout  # that belongs to Claude


def test_remembering_never_gets_in_the_way(data, monkeypatch, tmp_path):
    remember(monkeypatch, data, ["/a", "mcp"])
    file = agent_bridge.command_file()
    assert file.read_text() == "/a\nmcp\n" and [f.name for f in file.parent.iterdir()] == [file.name]
    agent_bridge.remember_command(["/with\nbreak", "mcp"])
    assert file.read_text() == "/a\nmcp\n"
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "file"))
    (tmp_path / "file").write_text("not a folder")
    agent_bridge.remember_command(["/a", "mcp"])


# ----------------------------------------------------------------- what is still missing
def test_the_check_tells_whether_the_window_is_open(monkeypatch, capsys, request):
    short = tempfile.mkdtemp(prefix="wp-", dir="/tmp")  # a socket's path has to be short, and tmp_path isn't on a Mac
    request.addfinalizer(lambda: shutil.rmtree(short))
    monkeypatch.setenv("XDG_RUNTIME_DIR", short)
    monkeypatch.setattr(sys, "argv", ["weightpad", "mcp", "--check"])
    monkeypatch.setattr("importlib.util.find_spec", lambda name: name)
    assert agent_bridge.main() == 2 and "Let agents connect" in capsys.readouterr().out
    folder = agent_bridge.runtime_dir()
    folder.mkdir(mode=0o700)
    with socket.socket(socket.AF_UNIX) as s:
        s.bind(str(folder / agent_bridge.SOCKET_NAME))
        s.listen()
        assert agent_bridge.main() == 0 and "ready" in capsys.readouterr().out


# ----------------------------------------------------------------- the files Claude reads
def test_the_files_fit_together():
    market = json.loads((ROOT / ".claude-plugin" / "marketplace.json").read_text())
    entry, = market["plugins"]
    plugin = json.loads((PLUGIN / ".claude-plugin" / "plugin.json").read_text())
    assert (ROOT / entry["source"]).resolve() == PLUGIN
    assert plugin["name"] == entry["name"] == "weightpad" and plugin["description"] == entry["description"]
    assert plugin["version"] == weightpad.__version__  # Claude Code only updates a plugin when this changes
    server = json.loads((PLUGIN / ".mcp.json").read_text())["mcpServers"]["weightpad"]
    assert server["args"] == ["${CLAUDE_PLUGIN_ROOT}/scripts/weightpad-mcp"] and os.access(SCRIPT, os.X_OK)


def test_the_guides_only_name_what_exists():
    text = (PLUGIN / "skills" / "edit-model" / "SKILL.md").read_text()
    names = set(re.findall(r"`([a-z][a-z_-]+)`", text))
    others = {"weightpad", "setup", "which", "both", "noise", "scale"}
    assert names <= {*TOOLS, *GUIDE, *others}, names - {*TOOLS, *GUIDE, *others}
    assert {"status", "sweep", "undo", "start-here", "limits"} <= names


@pytest.mark.parametrize("skill", ["edit-model", "setup"])
def test_skills_say_when_to_use_them(skill):
    head = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n", (PLUGIN / "skills" / skill / "SKILL.md").read_text())
    assert head and head[1] == skill and "Use when" in head[2] and len(head[2]) < 1024


@pytest.mark.skipif(not shutil.which("shellcheck"), reason="shellcheck isn't installed")
def test_the_script_is_clean():
    subprocess.run(["shellcheck", "--severity=warning", str(SCRIPT)], check=True)
