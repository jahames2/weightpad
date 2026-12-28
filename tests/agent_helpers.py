# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""For the agent tests: a window that agents can reach, and a bare program at the other end of its socket.

Use with `from window_helpers import *` and `from agent_helpers import *`.
"""
import gc
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
import shiboken6
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from conftest import build_chat_model, build_tokenizer
from weightpad import agent_bridge, agent_server
from weightpad.agents_dialog import Question

__all__ = ["runtime", "controller", "agents", "Raw", "raw", "connected", "answer", "question",
           "Pipe", "open_to_others", "call", "weights", "same_weights", "RUN"]

RUN = "weightpad"


@pytest.fixture(autouse=True)
def runtime(monkeypatch):
    """A private runtime folder with a short path: socket paths can't be longer than about 100 characters."""
    gc.collect()  # what is left of earlier windows must go on this thread, not on whichever collects next
    folder = Path(tempfile.mkdtemp(prefix="wp-"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(folder))
    monkeypatch.setattr(agent_server, "GOODBYE_MS", 200)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def controller(win):
    """The window's own."""
    return win.agents


@pytest.fixture
def agents(make_window, monkeypatch):
    """A window with a tiny chat model and agent access switched on. Its server is `.server`, its window `.win`."""
    monkeypatch.setattr(Question, "ARM_MS", 30)
    w = make_window()
    w.store.attach(build_chat_model(), build_tokenizer(), "tiny/chat")
    w.tensors.fill()
    w.model_changed()
    c = controller(w)
    c.set_enabled(True)
    assert c.server.listening, c.server.problem
    yield c
    if shiboken6.isValid(c.server):  # pytest-qt closes the window first
        c.server.stop()


class Pipe:
    """The end of a Windows pipe, with the few methods of a non-blocking socket that Raw uses."""

    def __init__(self, name, computer="."):
        import _winapi

        self.api, self.reading, self.writing = _winapi, None, None
        for _ in range(500):  # the window makes room for the next one only when it gets to it
            try:
                self.handle = _winapi.CreateFile(rf"\\{computer}\pipe\{name}", 0xC0000000, 0, 0, 3, 0x40000000, 0)
                return
            except OSError as ex:
                if ex.winerror not in (2, 231):  # no such pipe, or all of them are in use
                    raise
                problem = ex
            QApplication.processEvents()
            time.sleep(0.01)
        raise problem

    def _finish(self, job):
        try:
            count, error = job.GetOverlappedResult(False)
        except OSError:
            raise ConnectionResetError from None
        if error == 996:  # not yet
            raise BlockingIOError
        return count

    def recv(self, size):
        try:
            self.reading = self.reading or self.api.ReadFile(self.handle, size, overlapped=True)[0]
        except OSError:
            raise ConnectionResetError from None
        count = self._finish(self.reading)
        data, self.reading = bytes(self.reading.getbuffer())[:count], None
        return data

    def send(self, data):
        try:
            self.writing = self.writing or self.api.WriteFile(self.handle, data, overlapped=True)[0]
        except OSError:
            raise ConnectionResetError from None
        count = self._finish(self.writing)
        self.writing = None
        return count

    def close(self):
        if self.handle is None:
            return
        for job in filter(None, (self.reading, self.writing)):
            job.cancel()
            try:
                job.GetOverlappedResult(True)
            except OSError:
                pass
        self.api.CloseHandle(self.handle)
        self.handle = None


class Raw:
    """Speaks the bridge's side of the protocol, or whatever a test wants to send."""

    def __init__(self, qtbot, runtime):
        self.qtbot, self.folder = qtbot, runtime / RUN
        if sys.platform == "win32":
            self.sock = Pipe(agent_bridge.agent_windows.pipe_name(agent_bridge.read_secret(self.folder)))
        else:
            self.sock = socket.socket(socket.AF_UNIX)
            self.sock.connect(str(self.folder / agent_bridge.SOCKET_NAME))
            self.sock.setblocking(False)
        self.buffer, self.over, self.number = b"", False, 0

    def send(self, message):
        self.send_bytes(json.dumps(message).encode() + b"\n")

    def send_bytes(self, data):
        while data:
            try:
                data = data[self.sock.send(data):]
            except BlockingIOError:
                QApplication.processEvents()
            except (BrokenPipeError, ConnectionResetError):
                self.over = True
                return

    def _read(self):
        try:
            while data := self.sock.recv(1 << 16):
                self.buffer += data
            self.over = True
        except BlockingIOError:
            pass
        except ConnectionResetError:
            self.over = True
        return b"\n" in self.buffer or self.over

    def receive(self, timeout=20000):
        """The next message, or None when the window has hung up."""
        self.qtbot.waitUntil(self._read, timeout=timeout)
        if b"\n" not in self.buffer:
            return None
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def silent(self, ms=150):
        self.qtbot.wait(ms)
        self._read()
        return not self.buffer

    def hello(self, name="Test agent", **more):
        secret = agent_bridge.read_secret(self.folder)
        self.send({"hello": agent_bridge.HELLO, "protocol": agent_bridge.PROTOCOL, "secret": secret, "name": name,
                   **more})

    def ask(self, tool, **args):
        self.number += 1
        self.send({"id": self.number, "tool": tool, "args": args})
        return self.number

    def result(self, number=None):
        while True:
            message = self.receive()
            assert message is not None, "the window hung up"
            if message.get("id") == (number or self.number) and "progress" not in message:
                return message

    def call(self, tool, **args):
        self.ask(tool, **args)
        return self.result()

    def close(self):
        self.sock.close()


@pytest.fixture
def raw(qtbot, runtime, agents):
    made = []

    def make():
        made.append(Raw(qtbot, runtime))
        return made[-1]

    yield make
    for r in made:
        r.close()


def open_to_others(folder, yes):
    """Let everyone on this computer look into the folder, or take that back."""
    if sys.platform == "win32":  # S-1-1-0 is Everyone, whatever the language
        change = ("/grant", "*S-1-1-0:(RX)") if yes else ("/remove", "*S-1-1-0")
        subprocess.run(["icacls", str(folder), *change], check=True, capture_output=True)
    else:
        folder.chmod(0o755 if yes else 0o700)


def question(qtbot, timeout=5000):
    """The question on the screen now, once it accepts an answer."""
    def shown():
        return [q for q in QApplication.topLevelWidgets() if isinstance(q, Question) and q.isVisible()]

    qtbot.waitUntil(lambda: bool(shown()) and shown()[0].armed, timeout=timeout)
    return shown()[0]


def answer(qtbot, yes):
    q = question(qtbot)
    QTest.mouseClick(q.yes if yes else q.no, Qt.LeftButton)
    return q


@pytest.fixture
def connected(qtbot, raw):
    """An agent the user has allowed in."""
    r = raw()
    r.hello()
    assert r.receive() == {"state": "waiting"}
    answer(qtbot, True)
    assert r.receive() == {"state": "allowed"}
    return r


def call(r, tool, **args):
    message = r.call(tool, **args)
    assert "result" in message, message
    return message["result"]


def weights(store):
    return {n: p.data.clone() for n, p in store.params.items()}


def same_weights(store, before):
    return all(p.data.equal(before[n]) for n, p in store.params.items())
