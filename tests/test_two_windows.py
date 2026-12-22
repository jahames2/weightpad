# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Two WeightPads open at once: the first one keeps the session file until it closes, and no other one touches it."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait, session_file

pytestmark = pytest.mark.qt_smoke

ROOT = Path(__file__).resolve().parents[1]
FIRST = """
import sys, time
from PySide6.QtWidgets import QApplication
app = QApplication([])
from weightpad.main import MainWindow
w = MainWindow(autoload=False)
w.show()
w.open_model(sys.argv[1])
end = time.time() + 40
while w.loader and time.time() < end:
    app.processEvents()
    time.sleep(0.01)
name = next(n for n in w.store.names() if "layers.0.mlp.up_proj" in n)
w.apply_edit({"op": "fill", "targets": [name], "value": 0.7})
assert w.edits.save_session()
print("ready", flush=True)
sys.stdin.readline()
w.close()
app.processEvents()
print("closed" if not w.isVisible() else "still open", flush=True)
"""


def edits_on_disk(env):
    return json.loads(session_file(env).read_text())["edits"]


def test_the_edits_of_a_window_that_closed_are_safe_from_the_other_one(make_window, qtbot, env, tiny_model,
                                                                       other_model):
    a = make_window()
    open_and_wait(a, qtbot, tiny_model)
    b = make_window()
    open_and_wait(b, qtbot, other_model)
    a.apply_edit(fill(mlp(a), 0.7))
    a.close()
    assert not a.isVisible() and env.asked == []  # its edits are in the session file
    kept = session_file(env).read_text()
    b.chat.temp.setValue(0.3)
    b.apply_edit(fill(mlp(b), 0.1))
    assert not b.edits.save_session()
    qtbot.wait(b.edits.AUTOSAVE_MS + 200)
    assert session_file(env).read_text() == kept
    env.press = "Cancel"
    b.close()
    assert b.isVisible() and "discards your 1 edit" in env.asked[-1]
    env.press = "Discard edits"
    b.close()
    assert not b.isVisible() and session_file(env).read_text() == kept

    c = make_window()  # the next one started gets them back
    open_and_wait(c, qtbot, tiny_model)
    assert c.store.edits == [fill(mlp(c), 0.7)]


def test_an_empty_second_window_does_not_delete_the_session(make_window, qtbot, env, tiny_model):
    a = make_window()
    open_and_wait(a, qtbot, tiny_model)
    a.apply_edit(fill(mlp(a)))
    b = make_window()
    a.close()
    b.close()
    assert len(edits_on_disk(env)) == 1


def test_two_real_programs(make_window, qtbot, env, tiny_model, other_model):
    first = subprocess.Popen([sys.executable, "-c", FIRST, tiny_model], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                             text=True, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)})
    try:
        assert first.stdout.readline() == "ready\n"
        kept = session_file(env).read_text()
        w = make_window()
        open_and_wait(w, qtbot, other_model)
        first.stdin.write("\n")
        first.stdin.flush()
        assert first.stdout.readline() == "closed\n" and first.wait(20) == 0
        w.apply_edit(fill(mlp(w), 0.1))
        qtbot.wait(w.edits.AUTOSAVE_MS + 200)
        w.close()
        assert "discards your 1 edit" in env.asked[-1]
        assert session_file(env).read_text() == kept and edits_on_disk(env)[0]["value"] == 0.7
    finally:
        first.kill()
        first.communicate()
