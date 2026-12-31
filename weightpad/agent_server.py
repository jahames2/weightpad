# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Lets an agent into the open window, one at a time, and only while the user wants it there.

AgentServer listens on a socket in a folder that only this user can open (on Windows a named pipe, see
agent_windows.py), and only while agent access is on. Whoever connects has five seconds to show the secret of
this run, and then waits until the user has said Allow. Everything a program sends is checked here, whatever the bridge has checked already: another
program of the same user could talk to the socket directly.

The server shows nothing itself. It asks through `ask_user(question, answered)` and tells listeners what
happens; agents_dialog.py turns that into windows and the banner.
"""
from __future__ import annotations

import hmac
import json
import os
import secrets
import stat
import threading
import time
from collections.abc import Generator
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import QApplication

try:
    import fcntl
except ImportError:  # Windows: agent_windows.py does it
    fcntl = None

from .agent_bridge import (HELLO, LOCK_NAME, MAX_REPLY, MAX_REQUEST, PROTOCOL, SECRET_NAME, SOCKET_NAME, UnsafeFolder,
                           check_private, encode, runtime_dir, same_user)
from .agent_permissions import Changes, Cooldown, Permissions, clean_name, file_text
from .agent_tools import TOOLS, Ask, Background, ToolError, Wait, Work, busy_text, input_problem
from .edits import EditError
from .jobs import Job, JobCancelled
from .lease import StoreBusy
from .scoring import AnalysisError
from .system import WINDOWS

if WINDOWS:
    from . import agent_windows

HELLO_MS = 5000
GOODBYE_MS = 2000        # on Windows, how long an agent has to read why it was sent away
MAX_STRANGERS = 8        # connections that haven't shown the secret yet
MAX_UNREAD = 4 << 20     # bytes waiting for an agent that doesn't read its answers
RESULT_ROOM = 1024       # bytes kept free for what goes around a result
ERROR_LENGTH = 1000

STOPPED = "The user stopped this connection in WeightPad. Don't connect again unless they ask you to."
REFUSED = "The user refused the connection. Don't try again unless they ask you to."
CANCELLED = "This was stopped before it finished, so it changed nothing."
UNEXPECTED = "Something unexpected went wrong in WeightPad. Check status before you go on."
ANOTHER_WINDOW = ("Another WeightPad window is already open to agents. Use that one, or turn off “Let agents connect” "
                  "there first.")
DIALOG_OPEN = "The user has another WeightPad window or question open. Ask them to finish there, then try again."


class Stopped(Exception):
    """Thrown into a tool's generator when its call was cancelled, so that it doesn't go on."""


class _Thread(QObject):
    """Runs a function on another thread, then hands its outcome to `then` on this one.

    It looks now and then whether the thread has ended. So the thread never touches a Qt object, and it does no
    harm if the window goes away before it is done.
    """

    def __init__(self, fn, then, parent):
        super().__init__(parent)
        self._then = then
        self._outcome = outcome = []

        def run():
            try:
                outcome[:] = fn(), None
            except Exception as ex:  # noqa: BLE001 - passed on to the tool
                outcome[:] = None, ex

        self._thread = threading.Thread(target=run, daemon=True)
        self._look = QTimer(self, interval=20)
        self._look.timeout.connect(self._check)

    def start(self):
        self._thread.start()
        self._look.start()

    def _check(self):
        if not self._thread.is_alive():
            self._look.stop()
            self._then(*self._outcome)


class Call(QObject):
    """One tool call. Drives the tool's generator until it has a result; see agent_tools.py."""

    finished = Signal(object, object, str)  # self, result or None, error text
    progress = Signal(int, int, str)

    def __init__(self, server, connection, number: int, tool, args: dict):
        super().__init__(server)
        self.server, self.connection, self.number, self.tool, self.args = server, connection, number, tool, args
        self.win, self.store, self.changes = server.win, server.win.store, server.changes
        self.cancelled = False
        self.question = None  # the Ask the user is looking at
        self._steps: Generator | None = None
        self._stop = None     # stops what is running now

    def note(self, text: str, kind: str = "done") -> None:
        """Something worth keeping in the activity list; a "step" makes room for other lines first."""
        self.server.log(text, kind)

    def run(self) -> None:
        def begin():
            if not self.tool.read_only and QApplication.activeModalWidget() is not None:
                raise ToolError(DIALOG_OPEN)  # what the user is looking at there must stay true
            made = self.tool.run(self, **self.args)
            if not isinstance(made, Generator):
                raise StopIteration(made)
            self._steps = made
            return next(made)

        self._advance(begin)

    def cancel(self) -> None:
        if self.cancelled:
            return
        self.cancelled = True
        if self._stop:
            self._stop()

    # ------------------------------------------------------------------- the generator
    def _advance(self, step) -> None:
        self._stop = None
        try:
            wanted = step()
            if self.cancelled:
                wanted = self._steps.throw(Stopped())
        except StopIteration as end:
            self._end(end.value)
        except (ToolError, AnalysisError, EditError) as ex:
            self._end(None, getattr(ex, "user_message", None) or str(ex))
        except StoreBusy as ex:
            self._end(None, busy_text(ex.reason))
        except (Stopped, JobCancelled):
            self._end(None, CANCELLED)
        except MemoryError:
            self._end(None, "The computer ran out of memory. Try something smaller, or ask the user to close programs.")
        except Exception as ex:  # noqa: BLE001 - the agent gets a sentence and the details stay here
            self.server.log(f"{self.tool.title}: {type(ex).__name__}: {ex}", "problem")
            self._end(None, UNEXPECTED)
        else:
            {Work: self._work, Background: self._background, Ask: self._ask, Wait: self._wait}[type(wanted)](wanted)

    def _send(self, value) -> None:
        self._advance(lambda: self._steps.send(value))

    def _throw(self, error: Exception) -> None:
        self._advance(lambda: self._steps.throw(error))

    def _end(self, result, error: str = "") -> None:
        self.finished.emit(self, result, error)

    # -------------------------------------------------------------- what a tool can ask for
    def _work(self, work: Work) -> None:
        caught = []

        def run(job):
            job.check()
            try:
                return work.fn(job)
            except JobCancelled:
                raise
            except Exception as ex:  # noqa: BLE001 - Job would keep only its text
                caught.append(ex)

        def ended(how):
            if self.changes.end():
                self.win.edits.edits_changed.emit()
                self.win.edits.schedule_save()
            how()

        job = Job(self.store, "agent", work.reason, run, self)
        job.progress.connect(self.progress)
        job.done.connect(lambda value: ended(
            lambda: self._throw(caught[0]) if caught else self._send(value)))
        job.failed.connect(lambda text, _tb: ended(lambda: self._throw(RuntimeError(text))))
        job.stopped.connect(lambda: ended(lambda: self._throw(Stopped())))
        if self.store.busy_reason:
            self._throw(StoreBusy(self.store.busy_reason))
            return
        edits = self.win.edits
        self.changes.begin(edits.unsaved or any(e.get("off") for e in self.store.edits))
        job.start_job()
        self._stop = job.cancel

    def _background(self, work: Background) -> None:
        _Thread(work.fn, lambda value, ex: self._throw(ex) if ex else self._send(value), self).start()

    def _wait(self, wait: Wait) -> None:
        over = []

        def done(ok, value):
            if not over:
                over.append(True)
                self._send(value) if ok else self._throw(ToolError(value))

        def cancel():
            wait.cancel()
            if not over and self.tool.online:  # a killed download doesn't report back
                over.append(True)
                self._throw(Stopped())

        self._stop = cancel
        if wait.doing:
            self.connection.tell(wait.doing)
        wait.start(done, self.progress.emit)

    def _ask(self, ask: Ask) -> None:
        rights = self.connection.rights
        if not rights.must_ask(ask.always):
            self._send(None)
            return
        if seconds := rights.wait(ask.kind):
            self._throw(ToolError(f"The user refused this a moment ago. Don't ask again unless they bring it up; "
                                  f"WeightPad won't pass it on for another {seconds} seconds."))
            return

        def answered(yes):
            self.question = None
            if yes is None:
                self._throw(Stopped())
                return
            rights.answered(ask.kind, yes)
            self.server.log(f"You {'allowed' if yes else 'refused'} this: {ask.question}", "done" if yes else "refused")
            if yes:
                self._send(None)
            else:
                self._throw(ToolError("The user refused this. Ask them what they would like instead."))

        self.question = ask
        self.connection.tell("Waiting for the user to answer a question in the WeightPad window")
        self._stop = self.server.ask_user(self.connection.name, ask, answered)


class Connection(QObject):
    """One program at the other end of the socket, from its first byte to its last."""

    def __init__(self, server, socket):
        super().__init__(server)
        self.server, self.socket = server, socket
        self.name = ""
        self.rights = Permissions()
        self.call: Call | None = None
        self.closed = False
        self._known = False  # it has shown the secret
        self._buffer = bytearray()
        self._next = QTimer(self, singleShot=True, interval=0)
        self._next.timeout.connect(self._pump)
        socket.setParent(self)
        socket.setReadBufferSize(MAX_REQUEST + 1)
        socket.readyRead.connect(self._pump)
        socket.disconnected.connect(self._gone)
        self._impatient = QTimer(self, singleShot=True, interval=HELLO_MS)
        self._impatient.timeout.connect(self._too_slow)
        self._impatient.start()
        self._pump()

    # ------------------------------------------------------------------------- reading
    def _too_slow(self):
        self.close("Nothing was said in time.")

    def _pump(self) -> None:
        """Handle one message, then let the window breathe: a flood of them must not freeze it."""
        if self.closed or self._next.isActive():
            return
        end = self._buffer.find(b"\n")
        if end < 0 and self.socket.bytesAvailable():
            self._buffer += self.socket.read(MAX_REQUEST + 1).data()
            end = self._buffer.find(b"\n")
        if end > MAX_REQUEST or (end < 0 and len(self._buffer) > MAX_REQUEST):
            self.close("That message is too large.")
            return
        if end < 0:
            return
        line = bytes(self._buffer[:end])
        del self._buffer[:end + 1]
        self._handle(line)
        if not self.closed and (self._buffer or self.socket.bytesAvailable()):
            self._next.start()

    def _handle(self, line: bytes) -> None:
        def no(_constant):
            raise ValueError("not JSON")

        try:
            message = json.loads(line.decode("utf-8"), parse_constant=no)
        except (ValueError, RecursionError):
            message = None
        if not isinstance(message, dict):
            self.close("That isn't a message WeightPad understands.")
        elif not self._known:
            self._hello(message)
        elif not self.rights.allowed:
            self.close("Wait until the user has allowed the connection.")
        elif set(message) == {"cancel"}:
            if self.call and type(message["cancel"]) is int and message["cancel"] == self.call.number:
                self.call.cancel()
        else:
            self._request(message)

    def _hello(self, message: dict) -> None:
        secret = message.get("secret")
        if message.get("hello") != HELLO or not isinstance(secret, str) or not hmac.compare_digest(
                secret.encode("utf-8", "replace"), self.server.secret.encode()):
            self.close("This isn't a WeightPad agent connection.")
        elif message.get("protocol") != PROTOCOL or type(message["protocol"]) is not int:
            self.close("This agent program and the open WeightPad have different versions. Ask the user to restart "
                       "both.")
        else:
            self._impatient.stop()
            self._known = True
            self.name = clean_name(message.get("name"))
            self.server.introduce(self)

    def _request(self, message: dict) -> None:
        number, name, args = message.get("id"), message.get("tool"), message.get("args")
        if set(message) != {"id", "tool", "args"} or type(number) is not int or not 0 < number < 2**53 \
                or not isinstance(name, str):
            self.close("That isn't a message WeightPad understands.")
            return
        tool, problem = TOOLS.get(name), None
        if tool is None or tool.run is None:
            problem = "WeightPad has no such tool."
        elif self.call:
            problem = "WeightPad is still busy with your previous request. Wait for its answer, then try again."
        elif self.server.win.closing:
            problem = "WeightPad is closing."
        else:
            problem = input_problem(args, tool.schema)
        if problem:
            self.send({"id": number, "error": problem})
            return
        self.call = call = Call(self.server, self, number, tool, args)
        call.progress.connect(self._progress)
        call.finished.connect(self._finished)
        self.server.activity(tool.doing)
        call.run()

    # ------------------------------------------------------------------------- answering
    def send(self, message: dict) -> None:
        if self.closed:
            return
        self.socket.write(encode(message))
        if self.socket.bytesToWrite() > MAX_UNREAD:
            self.closed = True
            self.socket.abort()
            self._gone()

    def _progress(self, done: int, total: int, text: str) -> None:
        if self.call:
            self.server.progress.emit(done, total)
            self.tell(text, done, total)

    def tell(self, text: str, done: int = 0, total: int = 0) -> None:
        """What the agent's call is doing now. The bridge repeats it until there is something newer."""
        if self.call:
            self.send({"id": self.call.number, "progress": [done, total, file_text(text, 200)]})

    def _finished(self, call: Call, result, error: str) -> None:
        self.call = None
        message = {"id": call.number, "result": result}
        if not error:
            try:
                if len(encode(message)) > MAX_REPLY - RESULT_ROOM:
                    error = ("The answer is too long. Ask for less at once." if call.tool.read_only else
                             "This was done, but the answer about it is too long to send. Look at status and "
                             "list_edits before you go on.")
            except ValueError:
                error = UNEXPECTED
        if error:
            error = file_text(error, ERROR_LENGTH)
            message = {"id": call.number, "error": error}
            if not call.cancelled:
                self.server.log(f"{call.tool.title}: {error}", "problem")
        self.send(message)
        call.deleteLater()
        self.server.activity("")
        if self.closed:
            self.server.settled(self)

    # ----------------------------------------------------------------------------- ending
    def close(self, message: str) -> None:
        """Say goodbye and hang up. Whatever is running is cancelled first."""
        if self.closed:
            return
        self.send({"state": "closed", "message": message})
        self.closed = True
        self.socket.flush()
        if WINDOWS:
            self._leave_open()
        else:
            self.socket.disconnectFromServer()
        self._gone()

    def _leave_open(self) -> None:
        """Hanging up a pipe throws away what the other end hasn't read yet. So give it a moment to read the goodbye and
        hang up by itself. Nobody listens to what it says meanwhile."""
        s = self.socket
        s.readyRead.disconnect(self._pump)
        s.disconnected.disconnect(self._gone)
        if s.state() != QLocalSocket.ConnectedState:
            return  # it goes with this connection
        s.setParent(self.server)
        s.disconnected.connect(s.deleteLater)
        patience = QTimer(s, singleShot=True, interval=GOODBYE_MS)
        patience.timeout.connect(s.abort)
        patience.start()

    def _gone(self) -> None:
        self.closed = True
        self._impatient.stop()
        if self.server.forget(self) and self.call:
            self.call.cancel()
        elif not self.call:
            self.server.settled(self)


class AgentServer(QObject):
    state_changed = Signal()             # listening, waiting for an answer, connected, or none of these
    doing = Signal(str)                  # what the agent is doing now, or ""
    progress = Signal(int, int)
    logged = Signal(str, str)            # text, kind: one of agents_dialog.LOG_KINDS

    def __init__(self, win, ask_connection, ask_user):
        """`ask_connection(name, answered)` and `ask_user(name, ask, answered)` put a question on the screen and
        return a function that takes it away again; answered() then gets None instead of True or False."""
        super().__init__(win)
        self.win = win
        self.ask_user, self._ask_connection = ask_user, ask_connection
        self.secret = ""
        self.problem = ""  # why agents can't connect although access is on
        self.agent: Connection | None = None    # allowed in
        self.waiting: Connection | None = None  # the user is being asked
        self.changes = Changes(win.store)
        self.cooldown = Cooldown()
        self._strangers: set[Connection] = set()
        self._withdraw = None
        self._server: QLocalServer | None = None
        self._folder: Path | None = None
        self._lock: int | None = None

    # ----------------------------------------------------------------------- on and off
    @property
    def listening(self) -> bool:
        return self._server is not None

    @property
    def other_window(self) -> bool:
        """Whether another WeightPad window is open to agents now."""
        if self.listening:
            return False
        if WINDOWS:
            return agent_windows.is_held(runtime_dir() / SECRET_NAME)
        try:
            lock = os.open(runtime_dir() / LOCK_NAME, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC | os.O_NONBLOCK)
        except OSError:
            return False
        try:
            fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        except OSError:
            return False
        finally:
            os.close(lock)
        return False

    def start(self) -> bool:
        """Let agents connect. False, with `problem` set, if that isn't possible."""
        if self.listening:
            return True
        self.problem = ""
        try:
            self._prepare_folder()
            self._listen()
        except UnsafeFolder as ex:
            self.problem = str(ex)
        except OSError as ex:
            self.problem = f"WeightPad couldn't open its private connection for agents ({ex.strerror or ex})."
        if self.problem:
            self._clean_up()
        self.cooldown.reset()
        self.state_changed.emit()
        return not self.problem

    def stop(self) -> None:
        for connection in [*self._strangers, *filter(None, (self.waiting, self.agent))]:
            connection.close("The user turned off agent access in WeightPad.")
        self._clean_up()
        self.problem = ""
        self.state_changed.emit()

    def _prepare_folder(self) -> None:
        folder = runtime_dir()
        folder.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if WINDOWS:
            agent_windows.make_folder(folder)
            self._check_folder(folder, (SECRET_NAME,))
            self._folder = folder
            return
        above = os.stat(folder.parent)
        if above.st_uid not in (0, os.getuid()) or above.st_mode & stat.S_IWOTH and not above.st_mode & stat.S_ISVTX:
            raise UnsafeFolder(f"WeightPad can't use “{folder.parent}” for its private agent connection, because other "
                               "users could change what is in it.")
        try:
            folder.mkdir(mode=0o700)
        except FileExistsError:
            pass
        self._check_folder(folder, (LOCK_NAME, SOCKET_NAME, SECRET_NAME))
        self._folder = folder
        flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_CLOEXEC
        self._lock = os.open(folder / LOCK_NAME, flags, 0o600)
        for left in range(4, -1, -1):
            try:
                fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if left:
                    time.sleep(0.01)  # perhaps another window is only looking whether anyone has it; see other_window
        os.close(self._lock)
        self._lock = self._folder = None
        raise UnsafeFolder(ANOTHER_WINDOW)

    @staticmethod
    def _check_folder(folder: Path, names) -> None:
        check_private(folder)
        for name in names:
            if (folder / name).is_dir() and not (folder / name).is_symlink():
                raise UnsafeFolder(f"There is a folder called “{name}” in “{folder}”, where WeightPad needs a file of "
                                   "that name for its private agent connection. Delete that folder, then turn agent "
                                   "access on again.")

    def _listen(self) -> None:
        self.secret = secrets.token_hex(32)
        if WINDOWS:
            try:
                self._lock = agent_windows.hold_key(self._folder / SECRET_NAME, self.secret)
            except BlockingIOError:
                raise UnsafeFolder(ANOTHER_WINDOW) from None
            address = agent_windows.pipe_name(self.secret)
        else:
            self._write_key()
            address = str(self._folder / SOCKET_NAME)
        server = QLocalServer(self)
        server.setSocketOptions(QLocalServer.UserAccessOption)
        server.setMaxPendingConnections(MAX_STRANGERS)
        if not server.listen(address):
            raise OSError(server.errorString())
        server.newConnection.connect(self._knock)
        self._server = server
        if not WINDOWS:
            check_private(self._folder / SOCKET_NAME, stat.S_ISSOCK)

    def _write_key(self) -> None:
        """Only the holder of the lock gets here, so files that are still there belong to a WeightPad that crashed."""
        for name in (SOCKET_NAME, SECRET_NAME):
            (self._folder / name).unlink(missing_ok=True)
        fd = os.open(self._folder / SECRET_NAME, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
                     0o600)
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(self.secret)

    def _clean_up(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server.deleteLater()
            self._server = None
        if self._lock is not None:
            for name in (SOCKET_NAME, SECRET_NAME):
                try:
                    (self._folder / name).unlink(missing_ok=True)
                except OSError:
                    pass  # not a file of ours; the next start says so. On Windows closing the lock deletes the key
            os.close(self._lock)  # last, so that nobody else can be using the names yet
        self._lock = self._folder = None
        self.secret = ""

    # ---------------------------------------------------------------------- connections
    def _knock(self) -> None:
        while self._server is not None and self._server.hasPendingConnections():
            socket = self._server.nextPendingConnection()
            if len(self._strangers) >= MAX_STRANGERS or not same_user(socket.socketDescriptor()):
                socket.abort()
                socket.deleteLater()
                continue
            connection = Connection(self, socket)
            if not connection.closed and connection is not self.waiting:
                self._strangers.add(connection)

    def introduce(self, connection: Connection) -> None:
        """It knows the secret and has given a name: now it is up to the user."""
        self._strangers.discard(connection)
        if self.agent or self.waiting:
            connection.close("Another agent is already using WeightPad, and only one can connect at a time.")
        elif self.win.closing:
            connection.close("WeightPad is closing.")
        elif seconds := self.cooldown.seconds_left:
            connection.close(f"The user refused or stopped a connection a moment ago. WeightPad won't ask them again "
                             f"for another {seconds} seconds. Only try again if they want you to.")
        else:
            self.waiting = connection
            connection.send({"state": "waiting"})
            self.log(f"“{connection.name}” asks to connect", "info")
            self._withdraw = self._ask_connection(connection.name, lambda yes: self._answered(connection, yes))
            self.state_changed.emit()

    def _answered(self, connection: Connection, yes: bool | None) -> None:
        if connection is not self.waiting:
            return
        self.waiting = self._withdraw = None
        if yes:
            self.cooldown.reset()
            self.changes.new_connection()
            self.agent = connection
            connection.rights.allowed = True
            self.log(f"You allowed “{connection.name}”", "done")
            connection.send({"state": "allowed"})
        elif yes is False:
            self.cooldown.refused()
            self.log(f"You refused “{connection.name}”", "refused")
            connection.close(REFUSED)
        self.state_changed.emit()

    def forget(self, connection: Connection) -> bool:
        """The connection has ended. True if it was the agent's."""
        self._strangers.discard(connection)
        if connection is self.waiting:
            self.cooldown.withdrawn()
            self.log(f"“{connection.name}” went away before you answered", "info")
            withdraw, self.waiting, self._withdraw = self._withdraw, None, None
            if withdraw:
                withdraw()
            self.state_changed.emit()
        elif connection is self.agent:
            self.agent = None
            self.log(f"“{connection.name}” disconnected", "info")
            self.state_changed.emit()
            return True
        return False

    def settled(self, connection: Connection) -> None:
        """Nothing of this connection is running any more."""
        connection.deleteLater()

    # ------------------------------------------------------------------ the user's controls
    def stop_agent(self) -> None:
        if self.agent:
            self.cooldown.refused()
            saving = any(job.kind == "save" for job in Job.running(self.win.store))
            self.log("You stopped the agent" + (". The save that is running finishes first" if saving else ""),
                     "refused")
            self.agent.close(STOPPED)

    def set_bypass(self, on: bool) -> None:
        """Only for the switch in the banner."""
        if self.agent and self.agent.rights.bypass != on:
            self.agent.rights.bypass = on
            self.log("You turned bypass mode " + ("on: saving and downloading no longer ask" if on else "off"),
                     "bypass" if on else "done")
            self.state_changed.emit()

    @property
    def bypass(self) -> bool:
        return self.agent is not None and self.agent.rights.bypass

    # -------------------------------------------------------------------------- reporting
    def activity(self, text: str) -> None:
        if text:
            self.log(text, "info")
        self.doing.emit(text)

    def log(self, text: str, kind: str) -> None:
        self.logged.emit(text, kind)
