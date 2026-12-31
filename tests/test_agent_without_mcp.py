# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The app works without the extra package, and `weightpad mcp` says how to get it."""
import subprocess
import sys

from agent_helpers import *  # noqa: F403
from window_helpers import *  # noqa: F403

from weightpad import agents_dialog


QUOTE = '"' if sys.platform == "win32" else "'"


def run(code):
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)


def test_the_program_explains_what_is_missing():
    got = run("import sys, importlib.util as u\nfind = u.find_spec\n"
              "u.find_spec = lambda name, *a: None if name == 'mcp' else find(name, *a)\n"
              "sys.argv = ['weightpad', 'mcp']\nfrom weightpad.__main__ import main\nmain()")
    assert got.returncode == 1 and "pip install " + QUOTE + "mcp>=2.4,<3" + QUOTE in got.stderr and "Traceback" not in got.stderr
    assert not got.stdout  # that belongs to the agent app


def test_the_app_never_imports_mcp():
    got = run("import sys\nsys.modules['mcp'] = None\nfrom weightpad import agents_dialog, agent_bridge, agent_server\n"
              "print('ok')")
    assert got.stdout.strip() == "ok", got.stderr


def test_the_window_shows_how_to_install_it(agents, monkeypatch):
    monkeypatch.setattr(agents_dialog, "find_spec", lambda name: None)
    agents.open(1)
    assert agents.dialog.missing.isVisible()
