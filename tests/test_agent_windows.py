# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The private connection for agents on Windows: only this user gets in, and only through the window's own pipe."""
import asyncio
import json
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

if sys.platform != "win32":
    pytest.skip("this is how Windows does it", allow_module_level=True)

from agent_helpers import *  # noqa: E402, F403
from PySide6.QtNetwork import QLocalServer  # noqa: E402
from window_helpers import *  # noqa: E402, F403

from weightpad import agent_bridge, agent_windows as aw  # noqa: E402
from weightpad.agents_dialog import launch_command  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KEY = agent_bridge.SECRET_NAME


def rights(path):
    return subprocess.run(["icacls", str(path)], capture_output=True, text=True, check=True).stdout


def ask_window(qtbot):
    """What the bridge says when an agent makes its first call."""
    import threading

    said = []

    async def run():
        async def progress(*_):
            pass

        window = agent_bridge.Window()
        try:
            said.append(await window.call("Test", "status", {}, progress))
        except agent_bridge.WindowError as ex:
            said.append(str(ex))
        window.close()

    thread = threading.Thread(target=lambda: asyncio.run(run()), daemon=True)
    thread.start()
    qtbot.waitUntil(lambda: not thread.is_alive(), timeout=20000)
    return said[0]


# ------------------------------------------------------------------------- the folder and the key
def test_only_this_user_can_reach_the_files(agents, runtime):
    folder = runtime / RUN
    assert aw.is_private_folder(folder) and rights(folder).count(":(") == 1, rights(folder)
    first = agent_bridge.read_secret(folder)
    assert len(first) == 64 and first == agents.server.secret
    assert [f.name for f in folder.iterdir()] == [KEY]
    with pytest.raises(PermissionError):  # so no other program can take the key away or change it
        os.unlink(folder / KEY)
    with pytest.raises(PermissionError):
        open(folder / KEY, "r+")
    agents.set_enabled(False)
    assert not list(folder.iterdir())
    agents.set_enabled(True)
    assert agent_bridge.read_secret(folder) != first


def test_the_usual_folder_is_the_users_own(monkeypatch):
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    monkeypatch.delenv("XDG_CACHE_HOME")
    folder = agent_bridge.runtime_dir()
    assert folder == Path(os.environ["LOCALAPPDATA"]) / "weightpad" / "agents"
    folder.parent.mkdir(parents=True)
    aw.make_folder(folder)
    aw.make_folder(folder)
    agent_bridge.check_private(folder)


def test_a_folder_others_can_read_isnt_private(tmp_path):
    aw.make_folder(tmp_path / "a")
    assert aw.is_private_folder(tmp_path / "a")
    open_to_others(tmp_path / "a", True)
    assert not aw.is_private_folder(tmp_path / "a")
    open_to_others(tmp_path / "a", False)
    assert aw.is_private_folder(tmp_path / "a")
    (tmp_path / "file").write_text("")
    assert not aw.is_private_folder(tmp_path / "file")


def test_a_killed_window_leaves_nothing(tmp_path):
    key = tmp_path / KEY
    code = (f"from weightpad import agent_windows as aw; from pathlib import Path; fd = aw.hold_key(Path({str(key)!r}), "
            "'abc'); print('ready', flush=True); input()")
    p = subprocess.Popen([sys.executable, "-c", code], cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    assert p.stdout.readline().strip() == b"ready"
    assert aw.is_held(key) and aw.read_key(key) == "abc"
    with pytest.raises(BlockingIOError):
        aw.hold_key(key, "mine")
    p.kill()
    p.communicate()
    assert not key.exists() and not aw.is_held(key)
    with pytest.raises(FileNotFoundError):
        aw.read_key(key)


def test_a_key_left_by_a_power_cut_is_replaced_and_never_used(tmp_path):
    key, victim = tmp_path / KEY, tmp_path / "victim"
    key.write_text("old")
    with pytest.raises(FileNotFoundError):
        aw.read_key(key)  # no window has it
    os.close(aw.hold_key(key, "new"))
    victim.write_text("mine")
    key.symlink_to(victim)
    fd = aw.hold_key(key, "new")
    assert aw.read_key(key) == "new" and not key.is_symlink() and victim.read_text() == "mine"
    os.close(fd)
    assert not key.exists()


def test_a_key_others_can_read_isnt_used(tmp_path):
    key = tmp_path / KEY
    fd = aw.hold_key(key, "abc")
    open_to_others(key, True)
    assert aw.read_key(key) is None
    os.close(fd)


# ----------------------------------------------------------------------------------- the pipe
def test_the_pipe_is_private(agents, qtbot):
    pipe = Pipe(aw.pipe_name(agents.server.secret))
    assert aw.is_private(pipe.handle, aw.PIPE_OBJECT)
    assert agents.server.secret not in " ".join(os.listdir("\\\\.\\pipe\\"))
    pipe.close()
    qtbot.waitUntil(lambda: not agents.server._strangers)


def test_a_pipe_that_isnt_private_isnt_talked_to(runtime, qtbot):
    """Someone else's program has the pipe's name: the bridge must not send it the key."""
    folder = runtime / RUN
    aw.make_folder(folder)
    fd = aw.hold_key(folder / KEY, "a" * 64)
    server = QLocalServer()
    server.setSocketOptions(QLocalServer.WorldAccessOption)
    assert server.listen(aw.pipe_name("a" * 64)), server.errorString()
    assert ask_window(qtbot) == agent_bridge.NOT_OURS
    qtbot.waitUntil(server.hasPendingConnections)
    got = server.nextPendingConnection()
    qtbot.wait(100)
    assert not got.bytesAvailable()
    server.close()
    os.close(fd)


def test_programs_on_other_computers_are_turned_away(agents, qtbot):
    """Through the network, even from this computer and with this user's rights."""
    free = QLocalServer()  # shows whether this computer offers pipes to the network at all
    free.setSocketOptions(QLocalServer.WorldAccessOption)
    assert free.listen("wp-free-" + secrets.token_hex(4))
    near = Pipe(free.serverName())
    qtbot.waitUntil(free.hasPendingConnections)
    assert aw.is_on_this_computer(free.nextPendingConnection().socketDescriptor())
    near.close()
    try:
        far = Pipe(free.serverName(), "127.0.0.1")
    except OSError as ex:
        pytest.skip(f"this computer doesn't offer pipes to the network: {ex}")
    qtbot.waitUntil(free.hasPendingConnections)
    assert not aw.is_on_this_computer(free.nextPendingConnection().socketDescriptor())
    far.close()
    try:
        pipe = Pipe(aw.pipe_name(agents.server.secret), "127.0.0.1")
    except PermissionError:
        return

    def gone():
        try:
            return not pipe.recv(100)
        except BlockingIOError:
            return False
        except ConnectionResetError:
            return True

    qtbot.waitUntil(gone, timeout=5000)
    assert not agents.server._strangers and agents.server.waiting is None
    pipe.close()


# ---------------------------------------------------------------------------- another user
INTRUDER = r"""
import json, os, sys
folder, name, free, out = sys.argv[1:]
got = {}
def attempt(what, do):
    try:
        do()
        got[what] = "worked"
    except OSError as ex:
        got[what] = ex.winerror or ex.errno
import _winapi
def pipe(which, access=0xC0000000):
    return lambda: _winapi.CloseHandle(_winapi.CreateFile("\\\\.\\pipe\\" + which, access, 0, 0, 3, 0x40000000, 0))
attempt("a pipe for everyone", pipe(free))
attempt("read and write", pipe(name))
attempt("read", pipe(name, 0x80000000))
attempt("write", pipe(name, 0x40000000))
attempt("look at its rights", pipe(name, 0x20000))
attempt("one more end", lambda: _winapi.CloseHandle(_winapi.CreateNamedPipe(
    "\\\\.\\pipe\\" + name, 3 | 0x40000000, 0, 255, 0, 0, 0, 0)))
attempt("list the folder", lambda: os.listdir(folder))
attempt("read the key", lambda: open(os.path.join(folder, "agent.key")).read())
attempt("write into the folder", lambda: open(os.path.join(folder, "x"), "w"))
with open(out + ".new", "w") as f:
    json.dump(got, f)
os.replace(out + ".new", out)
"""


@pytest.fixture
def stranger():
    """Another user of this computer: (name, password). Only on GitHub's machines, which are thrown away afterwards."""
    if not os.environ.get("GITHUB_ACTIONS"):
        pytest.skip("this makes another user account, so it only runs on GitHub")
    name, password = "wp-stranger", "Aa1!" + secrets.token_hex(5)
    subprocess.run(["net", "user", name, password, "/add"], check=True, capture_output=True)
    yield name, password
    subprocess.run(["net", "user", name, "/delete"], check=False, capture_output=True)


def test_another_user_of_the_computer_gets_nowhere(agents, runtime, qtbot, stranger):
    public = Path(tempfile.mkdtemp(prefix="wp-", dir=os.environ["PUBLIC"]))
    subprocess.run(["icacls", str(public), "/grant", "*S-1-1-0:(OI)(CI)F"], check=True, capture_output=True)
    subprocess.run(["icacls", str(runtime), "/grant", "*S-1-1-0:(RX)"], check=True, capture_output=True)
    (public / "intruder.py").write_text(INTRUDER)
    free = QLocalServer()  # shows that the intruder's way of trying does work
    free.setSocketOptions(QLocalServer.WorldAccessOption)
    assert free.listen("wp-free-" + secrets.token_hex(4))
    words = [public / "intruder.py", runtime / RUN, aw.pipe_name(agents.server.secret), free.serverName(),
             public / "out.json"]
    started = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "$p = ConvertTo-SecureString $env:WP_PASSWORD -AsPlainText -Force; "
         "$c = New-Object System.Management.Automation.PSCredential($env:WP_USER, $p); "
         "Start-Process -FilePath $env:WP_PYTHON -ArgumentList $env:WP_WORDS -Credential $c "
         "-WorkingDirectory $env:WP_FOLDER -WindowStyle Hidden"],
        env={**os.environ, "WP_USER": stranger[0], "WP_PASSWORD": stranger[1], "WP_FOLDER": str(public),
             "WP_PYTHON": getattr(sys, "_base_executable", sys.executable), "WP_WORDS": " ".join(f'"{w}"' for w in words)},
        capture_output=True, text=True)
    assert started.returncode == 0, started.stderr
    qtbot.waitUntil((public / "out.json").exists, timeout=60000)
    got = json.loads((public / "out.json").read_text())
    assert got.pop("a pipe for everyone") == "worked", got
    assert len(got) == 8 and set(got.values()) <= {5, 13}, got  # access denied
    assert not agents.server._strangers and agents.server.waiting is None


# -------------------------------------------------------------------------------- the program
def test_the_check_tells_whether_the_window_is_open(agents):
    def check():
        env = {k: v for k, v in os.environ.items() if k != "PYTHONUTF8"}
        got = subprocess.run([*launch_command(), "--check"], capture_output=True, timeout=60, env=env)
        return got.returncode, got.stdout.decode("ascii", "replace")

    code, said = check()
    assert code == 0 and "ready" in said, said
    agents.set_enabled(False)
    code, said = check()
    assert code == 2 and "Let agents connect" in said, said


def test_weightpad_bat_needs_no_package(tmp_path):
    """WeightPad.bat doesn't install WeightPad itself, so an agent app starts it through agent.py."""
    got = subprocess.run([sys.executable, str(ROOT / "packaging" / "windows" / "agent.py"), "mcp", "--check"], cwd=tmp_path,
                         capture_output=True, timeout=60)
    assert got.returncode == 2 and b"Let agents connect" in got.stdout, got.stderr
