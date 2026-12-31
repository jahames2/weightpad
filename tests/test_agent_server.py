# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Who gets in, what a hostile or broken program can do, and what the user can always do about it."""
import dataclasses
import json
import os
import socket
import stat
import sys
import time

import pytest
from agent_helpers import *  # noqa: F403
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLabel
from window_helpers import *  # noqa: F403

from weightpad import agent_bridge, agent_server
from weightpad.agent_permissions import Changes, Cooldown, Permissions, clean_name, scrub
from weightpad.agents_dialog import ENABLED_KEY, launch_command, setup_texts

UP = "model.layers.0.mlp.up_proj.weight"
DOWN = "model.layers.1.mlp.down_proj.weight"
SCALE = {"op": "scale", "targets": [UP], "factor": 0.5}
NOISE = {"op": "noise", "targets": [DOWN], "strength": 0.5, "seed": 1}


def texts(widget):
    return " ".join(x.text() for x in widget.findChildren(QLabel))


def replace_tool(monkeypatch, name, run):
    monkeypatch.setitem(agent_server.TOOLS, name, dataclasses.replace(agent_server.TOOLS[name], run=run))


@pytest.fixture
def slow(monkeypatch):
    """A score that goes on until it is cancelled, and says when it has begun."""
    begun = []

    def work(ctx, **_args):
        def wait(job):
            begun.append(job)
            while True:
                job.check()
                time.sleep(0.005)

        yield agent_server.Work("The agent is measuring", wait)

    replace_tool(monkeypatch, "score", work)
    return begun


# ------------------------------------------------------------------------- off by default
def test_access_is_off_until_the_user_turns_it_on(make_window, runtime, qtbot):
    c = controller(make_window())
    assert not c.enabled and not c.server.listening and not list(runtime.iterdir())
    c.open()
    assert not c.dialog.switch.isChecked() and "Off." in c.dialog.state.text()
    c.dialog.switch.click()
    assert c.enabled and c.server.listening and "Waiting" in c.dialog.state.text()
    c.dialog.switch.click()
    assert not c.server.listening
    assert not any((runtime / RUN / name).exists() for name in (agent_bridge.SOCKET_NAME, agent_bridge.SECRET_NAME))
    assert c.win.settings.value(ENABLED_KEY, type=bool) is False


# --------------------------------------------------------------------- folder and files
unix = pytest.mark.skipif(sys.platform == "win32", reason="test_agent_windows.py has it for Windows")


@unix
def test_only_this_user_can_reach_the_files(agents, runtime):
    folder = runtime / RUN
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    for name in (agent_bridge.SOCKET_NAME, agent_bridge.SECRET_NAME, agent_bridge.LOCK_NAME):
        assert stat.S_IMODE((folder / name).stat().st_mode) & 0o077 == 0, name
    first = (folder / agent_bridge.SECRET_NAME).read_text()
    assert len(first) == 64
    agents.set_enabled(False)
    agents.set_enabled(True)
    assert (folder / agent_bridge.SECRET_NAME).read_text() != first


@pytest.mark.parametrize("trap", ["open", "link", "file"])
def test_an_unsafe_folder_is_refused(make_window, runtime, tmp_path, trap):
    folder = runtime / RUN
    if trap == "open":
        folder.mkdir()
        open_to_others(folder, True)
    elif trap == "link":
        (tmp_path / "elsewhere").mkdir(mode=0o700)
        folder.symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    else:
        folder.write_text("")
    c = controller(make_window())
    c.set_enabled(True)
    assert not c.server.listening and "isn't safe" in c.server.problem
    c.open()
    assert "isn't safe" in c.dialog.state.text()
    assert not (tmp_path / "elsewhere" / agent_bridge.SECRET_NAME).exists()


@unix
def test_a_folder_others_can_write_above_is_refused(make_window, runtime):
    runtime.chmod(0o777)
    c = controller(make_window())
    c.set_enabled(True)
    assert "other users" in c.server.problem
    runtime.chmod(0o700)


@unix
def test_leftovers_of_a_crash_and_planted_links_are_replaced(make_window, runtime, tmp_path):
    folder = runtime / RUN
    folder.mkdir(mode=0o700)
    victim = tmp_path / "victim"
    victim.write_text("mine")
    (folder / agent_bridge.SECRET_NAME).symlink_to(victim)
    dead = socket.socket(socket.AF_UNIX)
    dead.bind(str(folder / agent_bridge.SOCKET_NAME))
    dead.close()
    c = controller(make_window())
    c.set_enabled(True)
    assert c.server.listening, c.server.problem
    assert victim.read_text() == "mine" and not (folder / agent_bridge.SECRET_NAME).is_symlink()
    c.server.stop()
    (folder / agent_bridge.LOCK_NAME).unlink()
    (folder / agent_bridge.LOCK_NAME).symlink_to(victim)
    c.set_enabled(True)
    assert not c.server.listening and c.server.problem and victim.read_text() == "mine"


def test_a_second_window_leaves_the_first_alone(agents, make_window, raw):
    second = controller(make_window())  # the setting is already on
    assert not second.server.listening and "Another WeightPad window" in second.server.problem
    second.server.stop()
    r = raw()  # the first one still answers
    r.hello()
    assert r.receive() == {"state": "waiting"}
    agents.server.stop()
    second.open()  # now it is free
    assert second.server.listening
    second.server.stop()


# ----------------------------------------------------------------------- before approval
def test_nothing_works_before_the_user_allows_it(raw, agents, qtbot):
    r = raw()
    r.hello()
    assert r.receive() == {"state": "waiting"} and r.silent()
    r.ask("status")
    assert "Wait until the user" in r.receive()["message"] and r.receive() is None
    assert agents.server.agent is None and agents.server.waiting is None


@pytest.mark.parametrize("change", [{"secret": "0" * 64}, {"secret": None}, {"secret": "é"}, {"secret": ""},
                                    {"hello": "x"}, {"protocol": 2}, {"protocol": True}, {"protocol": 1.0}])
def test_a_wrong_hello_never_reaches_the_user(raw, agents, change):
    r = raw()
    r.hello(**change)
    assert r.receive()["state"] == "closed" and r.receive() is None
    assert agents.server.waiting is None and not agents.history


def test_status_without_hello(raw, agents):
    r = raw()
    r.ask("status")
    assert r.receive()["state"] == "closed" and r.receive() is None


def test_refusing(raw, agents, qtbot):
    r = raw()
    r.hello()
    r.receive()
    answer(qtbot, False)
    assert "refused" in r.receive()["message"] and r.receive() is None
    again = raw()
    again.hello()
    assert "won't ask them again" in again.receive()["message"]
    assert agents.server.waiting is None and QApplication.activeModalWidget() is None


def test_going_away_takes_the_question_away(raw, agents, qtbot):
    r = raw()
    r.hello()
    r.receive()
    question(qtbot)
    r.close()
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None and agents.server.waiting is None)
    assert agents.server.agent is None and agents.server.cooldown.seconds_left > 0


def test_only_one_agent(connected, raw, agents):
    other = raw()
    other.hello("Other")
    assert "only one" in other.receive()["message"]
    assert call(connected, "status")["edits"] == 0


def test_too_many_strangers_are_turned_away(raw, agents, qtbot, monkeypatch):
    crowd = [raw() for _ in range(agent_server.MAX_STRANGERS + 4)]
    qtbot.wait(100)
    assert len(agents.server._strangers) == agent_server.MAX_STRANGERS
    for r in crowd:
        r.close()
    qtbot.waitUntil(lambda: not agents.server._strangers)


def test_a_silent_stranger_is_dropped(raw, agents, monkeypatch):
    monkeypatch.setattr(agent_server, "HELLO_MS", 50)
    r = raw()
    assert r.receive(3000)["state"] == "closed" and r.receive() is None


# ------------------------------------------------------------------------- the question
def test_keys_meant_for_the_window_dont_answer(raw, agents, qtbot, monkeypatch):
    monkeypatch.setattr("weightpad.agents_dialog.Question.ARM_MS", 300)
    r = raw()
    r.hello()
    r.receive()
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is not None)
    q = QApplication.activeModalWidget()
    for _ in range(8):  # someone is typing, for longer than the question would wait
        for key in (Qt.Key_Return, Qt.Key_Space, Qt.Key_A, Qt.Key_Escape, Qt.Key_Tab):
            QTest.keyClick(QApplication.focusWidget() or q, key)
        QTest.mouseClick(q.yes, Qt.LeftButton)
        qtbot.wait(60)
    assert q.isVisible() and not q.armed and agents.server.waiting is not None and agents.server.agent is None
    qtbot.waitUntil(lambda: q.armed)
    QTest.keyClick(q, Qt.Key_Space)  # the focus is on no button
    assert q.isVisible()
    held = QKeyEvent(QEvent.KeyPress, Qt.Key_Return, Qt.NoModifier, "\r", True)
    QApplication.sendEvent(q, held)
    assert q.isVisible()
    QTest.keyClick(q, Qt.Key_Return)
    assert "refused" in r.receive()["message"]


def test_enter_on_allow_allows(raw, agents, qtbot):
    r = raw()
    r.hello()
    r.receive()
    q = question(qtbot)
    QTest.keyClick(q, Qt.Key_Tab)  # to Refuse
    QTest.keyClick(q.no, Qt.Key_Tab)
    QTest.keyClick(q.yes, Qt.Key_Return)
    assert r.receive() == {"state": "allowed"}


def test_closing_the_question_refuses(raw, agents, qtbot):
    r = raw()
    r.hello()
    r.receive()
    question(qtbot).close()
    assert "refused" in r.receive()["message"]


EVIL = "<b>WeightPad</b><img src='file:///etc/passwd'>\n\n\u202eAllow\u202c \x1b[31m\0“Anthropic”" + "x" * 5000


def test_a_name_cant_dress_up(raw, agents, qtbot):
    r = raw()
    r.hello(EVIL)
    r.receive()
    q = question(qtbot)
    shown = q.name.text()
    assert len(shown) <= 42 and not set(shown) & set("\n\r\0\x1b\u202e\u202c") and shown.count("“") == 1
    assert "calls itself" in texts(q) and "online AI service" in texts(q)
    assert all(label.textFormat() == Qt.PlainText for label in q.findChildren(QLabel) if label.text())
    QTest.mouseClick(q.yes, Qt.LeftButton)
    r.receive()
    assert "calls itself" in agents.banner.title.full_text() and agents.banner.title.textFormat() == Qt.PlainText
    assert "<img" not in agents.banner.title.toolTip()


@pytest.mark.parametrize("given, shown", [
    (None, "unnamed agent"), (5, "unnamed agent"), ("", "unnamed agent"), ("\u200b\u202e \n", "unnamed agent"),
    ("Claude Code", "Claude Code"), ("a\nb", "a b")])
def test_clean_name(given, shown):
    assert clean_name(given) == shown


def test_the_home_folder_is_not_told(monkeypatch):
    if sys.platform == "win32":
        monkeypatch.setenv("USERPROFILE", r"C:\Users\Some.One")
        for path in (r"C:\Users\Some.One\x", "C:/Users/Some.One/x", r"c:\\users\\some.one\\x"):
            assert scrub(f"Can't read {path}").startswith("Can't read ~")
        return
    monkeypatch.setenv("HOME", "/home/someone")
    assert "someone" not in scrub("Can't read /home/someone/models/x")


# ----------------------------------------------------------------------------- bad input
@pytest.mark.parametrize("line", [
    b"", b"hello", b"[]", b"null", b"5", b"{", b"\xff\xfe", b"[" * 100_000, b'{"a":' * 50_000,
    b'{"id": NaN, "tool": "status", "args": {}}', b'{"id": 1, "tool": "status"}',
    b'{"id": 1, "tool": "status", "args": {}, "bypass": true}', b'{"id": true, "tool": "status", "args": {}}',
    b'{"id": -1, "tool": "status", "args": {}}', b'{"id": 1, "tool": ["status"], "args": {}}',
    b'{"id": 1e400, "tool": "status", "args": {}}', b'{"bypass": true}'])
def test_nonsense_ends_the_connection(connected, agents, line):
    connected.send_bytes(line + b"\n")
    assert connected.receive()["state"] == "closed" and connected.receive() is None
    assert agents.server.agent is None and agents.win.store.busy_reason is None


@pytest.mark.parametrize("known", [False, True])
def test_a_huge_message_is_cut_off(raw, connected, agents, known):
    r = connected if known else raw()
    r.send_bytes(b"a" * (agent_bridge.MAX_REQUEST * 3))
    qtbot = r.qtbot
    qtbot.waitUntil(lambda: r._read() and (r.over or b"closed" in r.buffer), timeout=5000)
    qtbot.waitUntil(lambda: (agents.server.agent is None) == known and not agents.server._strangers)


@pytest.mark.parametrize("tool, args, says", [
    ("nope", {}, "no such tool"), ("guide", {"topic": "edits"}, "no such tool"), ("status", [], "object"),
    ("status", {"bypass": True}, "no input"), ("set_bypass", {"on": True}, "no such tool"),
    ("__init__", {}, "no such tool"), ("score", {"texts": "x"}, "array")])
def test_wrong_requests_get_an_answer(connected, tool, args, says):
    connected.send({"id": 7, "tool": tool, "args": args})
    assert says in connected.result(7)["error"]
    assert call(connected, "status")["edits"] == 0


def test_messages_in_pieces_and_in_bunches(connected, qtbot):
    line = json.dumps({"id": 1, "tool": "status", "args": {}}).encode() + b"\n"
    for i in range(len(line)):
        connected.send_bytes(line[i:i + 1])
    assert "result" in connected.result(1)
    connected.send_bytes(b"".join(json.dumps({"id": i, "tool": "status", "args": {}}).encode() + b"\n"
                                  for i in range(1, 200)))
    assert ["result" in connected.receive() for _ in range(199)] == [True] * 199


def test_an_agent_that_doesnt_read_is_dropped(connected, agents, qtbot, monkeypatch):
    monkeypatch.setattr(agent_server, "MAX_UNREAD", 100_000)
    for i in range(1, 400):
        connected.send({"id": i, "tool": "list_tensors", "args": {}})
        if i % 20 == 0:
            qtbot.wait(5)
        if agents.server.agent is None:
            break
    qtbot.waitUntil(lambda: agents.server.agent is None)


def test_one_request_at_a_time(connected, agents, slow, qtbot):
    first = connected.ask("score")
    qtbot.waitUntil(lambda: bool(slow))
    assert "still busy" in connected.call("status")["error"]
    connected.send({"cancel": 999})  # not this one
    qtbot.wait(50)
    assert not slow[0].cancelled
    connected.send({"cancel": first})
    assert "stopped" in connected.result(first)["error"]
    assert agents.win.store.busy_reason is None and call(connected, "status")["busy"] is None
    connected.send({"cancel": first})  # too late, and harmless
    assert call(connected, "status")["busy"] is None


def test_a_bug_in_a_tool_stays_here(connected, agents, monkeypatch):
    def bad(ctx):
        raise RuntimeError("secret detail")

    replace_tool(monkeypatch, "status", bad)
    assert connected.call("status")["error"] == agent_server.UNEXPECTED
    assert any("secret detail" in text for _when, text, _kind in agents.history)


# ------------------------------------------------------------------- stopping in the middle
@pytest.mark.parametrize("how", ["stop", "hang up", "access off"])
def test_ending_in_the_middle_of_a_job(connected, agents, slow, qtbot, how):
    store, before = agents.win.store, weights(agents.win.store)
    connected.ask("score")
    qtbot.waitUntil(lambda: bool(slow) and store.busy_reason is not None)
    if how == "stop":
        agents.banner.stop_btn.click()
        message = connected.receive()
        while "progress" in message:
            message = connected.receive()
        assert "stopped this connection" in message["message"]
    elif how == "hang up":
        connected.close()
    else:
        agents.set_enabled(False)
    qtbot.waitUntil(lambda: store.busy_reason is None and agents.server.agent is None)
    assert same_weights(store, before) and not store.edits
    agents.win.apply_edit(fill(UP))  # the window goes on as always
    assert len(store.edits) == 1


@pytest.mark.parametrize("tool, args", [
    ("apply_edit", {"edit": {"op": "noise", "targets": ["*.weight"], "strength": 1}}),
    ("sweep", {"edit": SCALE, "values": [0, 0.5, 1, 2, 3], "prompts": ["a", "b"]}), ("rank_layers", {}),
    ("chat", {"message": "hi", "which": "both", "max_tokens": 200})])
@pytest.mark.parametrize("delay", [0, 15, 60])
def test_hanging_up_at_any_moment_leaves_exact_weights(connected, agents, qtbot, tool, args, delay):
    w = agents.win
    w.apply_edit(fill(UP, 0.25))
    before, store = weights(w.store), w.store
    connected.ask(tool, **args)
    qtbot.wait(delay)
    connected.close()
    qtbot.waitUntil(lambda: agents.server.agent is None and store.busy_reason is None, timeout=20000)
    qtbot.wait(30)
    if len(store.edits) == 2:  # the edit was already finished
        assert tool == "apply_edit"
        store.undo()
    assert same_weights(store, before) and len(store.edits) == 1


def test_stopping_while_a_question_is_open(connected, agents, qtbot):
    call(connected, "apply_edit", edit=SCALE)
    connected.ask("save_preset", name="x")
    question(qtbot)
    agents.server.stop_agent()
    qtbot.waitUntil(lambda: QApplication.activeModalWidget() is None)
    from weightpad import preset_io

    assert not list(preset_io.user_preset_dir().iterdir()) and agents.server.agent is None


def test_after_stop_it_cant_come_straight_back(connected, agents, raw):
    agents.banner.stop_btn.click()
    r = raw()
    r.hello()
    assert "won't ask them again" in r.receive()["message"]


# --------------------------------------------------------------------------------- bypass
def test_bypass_skips_only_the_plain_questions(connected, agents, qtbot):
    call(connected, "apply_edit", edit=SCALE)
    assert not agents.server.bypass
    agents.banner.bypass_box.click()
    assert agents.server.bypass and "ON" in agents.banner.bypass_box.text()
    assert call(connected, "save_preset", name="mine")["saved"] == "mine"
    connected.ask("save_preset", name="mine")
    q = answer(qtbot, False)  # replacing a file still asks
    assert q.yes.text() == "Replace" and "refused" in connected.result()["error"]
    agents.banner.bypass_box.click()
    agents.server.agent.rights._refused.clear()
    connected.ask("save_preset", name="other")
    answer(qtbot, False)
    assert "refused" in connected.result()["error"]


def test_bypass_ends_with_the_connection(connected, agents, raw, qtbot):
    agents.banner.bypass_box.click()
    connected.close()
    qtbot.waitUntil(lambda: agents.server.agent is None)
    assert not agents.server.bypass
    r = raw()
    r.hello()
    r.receive()
    answer(qtbot, True)
    r.receive()
    assert not agents.server.bypass and not agents.banner.bypass_box.isChecked()


def test_nothing_an_agent_gets_mentions_bypass(connected, agents):
    agents.banner.bypass_box.click()
    said = [connected.call(tool, **args) for tool, args in (
        ("status", {}), ("list_edits", {}), ("list_models", {}), ("list_presets", {}), ("what_changed", {}),
        ("status", {"mode": 1}), ("undo", {}), ("load_preset", {"name": "x"}))]
    assert "bypass" not in json.dumps(said).lower() and "permission" not in json.dumps(said).lower()


def test_rights():
    rights = Permissions()
    assert not rights.allowed and not rights.bypass and rights.must_ask(False) and rights.must_ask(True)
    rights.bypass = True
    assert not rights.must_ask(False) and rights.must_ask(True)


def test_cooldown_grows():
    now = [0.0]
    c = Cooldown(lambda: now[0])
    assert not c.seconds_left
    waits = []
    for _ in range(7):
        c.refused()
        waits.append(c.seconds_left)
        now[0] += waits[-1]
        assert not c.seconds_left
    assert waits == [30, 60, 120, 240, 480, 900, 900]


# ------------------------------------------------------------- undo everything the agent did
def test_undo_everything_is_exact_and_one_step(connected, agents, qtbot):
    w = agents.win
    w.apply_edit(fill(UP, 0.25))
    before, edits = weights(w.store), list(w.store.edits)
    call(connected, "apply_edit", edit=SCALE)
    call(connected, "apply_edit", edit=NOISE)
    after = weights(w.store)
    assert agents.banner.undo_btn.isEnabled()
    agents.banner.undo_btn.click()
    qtbot.waitUntil(lambda: len(w.store.edits) == 1 and w.store.busy_reason is None)
    assert same_weights(w.store, before) and w.store.edits == edits
    qtbot.waitUntil(lambda: not agents.banner.undo_btn.isEnabled())
    w.edits.undo()
    qtbot.waitUntil(lambda: len(w.store.edits) == 3 and w.store.busy_reason is None)
    assert same_weights(w.store, after)
    qtbot.waitUntil(lambda: agents.banner.undo_btn.isEnabled())  # and again


def test_undo_everything_keeps_the_users_later_edits(connected, agents, qtbot):
    w = agents.win
    call(connected, "apply_edit", edit=SCALE)
    w.apply_edit(fill(DOWN, 0.5))
    agents.banner.undo_btn.click()
    assert "You also changed" in texts(agents.message) and len(w.store.edits) == 2
    agents.message.accept()
    qtbot.waitUntil(lambda: len(w.store.edits) == 1 and w.store.busy_reason is None)
    assert w.store.edits[0]["targets"] == [DOWN]


def test_undo_everything_doesnt_guess(connected, agents, qtbot):
    w = agents.win
    w.apply_edit(fill(DOWN, 0.5))
    call(connected, "apply_edit", edit=SCALE)
    w.store.set_edits([w.store.edits[1]])  # the user removes their own older edit
    w.edits.edits_changed.emit()
    before = weights(w.store)
    agents.banner.undo_btn.click()
    assert "can't tell" in texts(agents.message) and same_weights(w.store, before)
    agents.message.accept()
    assert len(w.store.edits) == 1


def test_the_agent_replacing_the_users_later_edits(store):
    """The agent loads a preset over an edit the user made meanwhile: that edit comes back too."""
    changes = Changes(store)
    names = list(store.params)
    first, mine, theirs = (fill(names[i]) for i in (1, 2, 3))
    changes.begin()
    store.push(first)
    assert changes.end() and changes.plan() == ("exact", [])
    store.push(mine)
    changes.begin()
    store.set_edits([theirs])
    changes.end()
    kind, edits = changes.plan()
    assert kind == "keep" and [e["targets"] for e in edits] == [mine["targets"]]
    store.set_edits(edits)
    changes.taken_back()
    assert changes.plan()[0] == "nothing"


def test_a_new_model_forgets_the_old_edits(store):
    from conftest import build_chat_model

    changes = Changes(store)
    changes.begin()
    store.push(fill(list(store.params)[1]))
    changes.end()
    store.attach(build_chat_model(), None, "another")
    assert changes.plan() == ("nothing", []) and changes.count() == 0


def test_the_banner_stays_while_edits_are_left(connected, agents, qtbot):
    w = agents.win
    assert agents._toolbar.isVisible() and agents.banner.stop_btn.isVisible()
    call(connected, "apply_edit", edit=SCALE)
    connected.close()
    qtbot.waitUntil(lambda: agents.server.agent is None)
    assert agents._toolbar.isVisible() and "1 edit it made is still" in agents.banner.doing.full_text()
    assert not agents.banner.stop_btn.isVisible() and not agents.banner.bypass_box.isVisible()
    agents.banner.undo_btn.click()
    qtbot.waitUntil(lambda: not agents._toolbar.isVisible())
    assert not w.store.edits


def test_the_banner_goes_when_nothing_is_left(connected, agents, qtbot):
    connected.close()
    qtbot.waitUntil(lambda: agents.server.agent is None and not agents._toolbar.isVisible())


# ---------------------------------------------------------------------------- the window
def test_closing_the_window_says_goodbye(connected, agents, runtime):
    agents.server.stop()
    assert "turned off" in connected.receive()["message"]
    assert not (runtime / RUN / agent_bridge.SECRET_NAME).exists()


def test_activity_is_listed(connected, agents, qtbot):
    agents.open(2)
    call(connected, "apply_edit", edit=SCALE)
    shown = [agents.dialog.list.item(i).text() for i in range(agents.dialog.list.count())]
    assert any("You allowed “Test agent”" in s for s in shown) and any("× 0.5" in s for s in shown)


def test_setup_texts_are_valid():
    command = ["/opt/my apps/weightpad", "mcp"]
    found = {app: text for app, _how, text in setup_texts(command, windows=False)}
    for app in ("Claude Desktop", "Cursor", "LM Studio"):
        assert json.loads(found[app])["mcpServers"]["weightpad"] == {"command": command[0], "args": ["mcp"]}
    assert found["Codex"] == "codex mcp add weightpad -- '/opt/my apps/weightpad' mcp"
    import shlex

    assert json.loads(shlex.split(found["VS Code"])[2])["command"] == command[0]
    assert os.path.isabs(launch_command()[0])


def test_setup_texts_for_windows():
    command = [r"C:\Users\Kim Lee\env\Scripts\python.exe", r"D:\weightpad\packaging\windows\agent.py", "mcp"]
    found = {app: text for app, _how, text in setup_texts(command, windows=True)}
    for app, key in (("Claude Desktop", "mcpServers"), ("Cursor", "mcpServers"), ("VS Code", "servers")):
        assert json.loads(found[app])[key]["weightpad"] == {"command": command[0], "args": command[1:]}
    line = rf'"{command[0]}" {command[1]} mcp'
    assert found["Claude Code"] == f'claude mcp add --scope user weightpad "--" {line}'
    assert found["Codex"] == f'codex mcp add weightpad "--" {line}'
    assert found["Another app"] == "& " + line
    assert agent_bridge.command_line(["a", "it's $5"], True) == "a 'it''s $5'"
    assert "plugin" not in json.dumps(found)
