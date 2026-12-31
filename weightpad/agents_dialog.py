# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Everything the user sees of agents: the Agents window, the questions, and the banner while one is connected."""
from __future__ import annotations

import json
import sys
import time
from importlib.util import find_spec
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QListWidget, QListWidgetItem, QPlainTextEdit, QProgressBar, QPushButton, QScrollArea,
                               QTabWidget, QToolBar, QVBoxLayout, QWidget)

from . import icons, system, theme
from .agent_bridge import command_line, console_python, install_command
from .agent_server import ANOTHER_WINDOW, AgentServer
from .edit_controller import plural
from .jobs import Job
from .lease import StoreBusy
from .models_dialog import copy_text, make_label, set_role
from .widgets import ElidedLabel

ENABLED_KEY = "agents/enabled"
MAX_LOG = 300
# kind: icon, colour, and how much it matters. When the list is full, the least important lines go first.
LOG_KINDS = {"info": ("info", "muted", 0), "step": ("check", "success", 0), "problem": ("warning", "warning", 1),
             "done": ("check", "success", 2), "refused": ("stop", "danger", 2), "bypass": ("warning", "warning", 2)}

CAN = ("Look at the open model: its tensors, numbers, statistics and your list of edits",
       "Try edits, which you can always undo, and measure what they do",
       "Chat with the edited or the original model",
       "Open a model that is on this computer; it asks you first if you would lose edits or your chat",
       "Save a preset or a model, or download a recommended model, after asking you each time")
CANNOT = ("Connect without your OK: it has to ask every time",
          "Delete models or files, or replace one without asking you",
          "Open other files, or save outside your presets and models folders",
          "Change WeightPad's settings or its own permissions",
          "Run programs or code")


PLUGIN = "claude plugin marketplace add jahames2/weightpad && claude plugin install weightpad@weightpad"


# --------------------------------------------------------------------------- setup texts
def launch_command() -> list[str]:
    """How an agent app starts `weightpad mcp` on this computer, with full paths: it may start in any folder."""
    script = Path(sys.executable).parent / ("weightpad.exe" if system.WINDOWS else "weightpad")
    if script.is_file():
        return [str(script), "mcp"]
    folder = Path(__file__).resolve().parents[1]
    runner = folder / ("packaging/windows/agent.py" if system.WINDOWS else "run.sh")
    if runner.is_file():
        return [*([console_python()] if system.WINDOWS else []), str(runner), "mcp"]
    return [console_python(), "-P", "-m", "weightpad", "mcp"]  # -P: never import from the folder it starts in


def setup_texts(command: list[str], windows: bool = system.WINDOWS) -> list[tuple[str, str, str]]:
    """(app, what to do, text to copy), in each app's own format."""
    def line(*words):
        return command_line([*words, *command], windows)

    terminal = "PowerShell" if windows else "a terminal"
    cursor = r"%USERPROFILE%\.cursor\mcp.json" if windows else "~/.cursor/mcp.json"
    entry = {"command": command[0], "args": command[1:]}
    parts = ",\n".join(f'      "{k}": {json.dumps(v, ensure_ascii=False)}' for k, v in entry.items())
    servers = f'{{\n  "mcpServers": {{\n    "weightpad": {{\n{parts}\n    }}\n  }}\n}}'
    merge = "If the file already lists other servers, add only the “weightpad” part next to them."
    json_text = json.dumps({"name": "weightpad", "type": "stdio", **entry}, ensure_ascii=False)
    add_to_claude = line("claude", "mcp", "add", "--scope", "user", "weightpad", "--")
    if windows:  # the plugin's connection is a shell script, and Windows itself can't run those
        claude = [("Claude Code", "Run this once in PowerShell. It works in every project after that. Then start Claude "
                   "Code again.", add_to_claude)]
        vs_code = ("In VS Code press Ctrl+Shift+P, choose “MCP: Open User Configuration” and put this in the file. "
                   + merge, servers.replace('"mcpServers"', '"servers"', 1))
    else:
        claude = [("Claude Code", "Run this once in a terminal. It adds the WeightPad plugin: this connection, and "
                   "guides that teach Claude how to work here. Then start Claude Code again.", PLUGIN),
                  ("Claude Code, without the plugin", "Run this once in a terminal. It works in every project after "
                   "that.", add_to_claude)]
        vs_code = "Run this once in a terminal.", command_line(["code", "--add-mcp", json_text], windows)
    return [
        *claude,
        ("Codex", f"Run this once in {terminal}.", line("codex", "mcp", "add", "weightpad", "--")),
        ("Claude Desktop", "Open Settings → Developer → Edit Config, put this in the file, save it and restart Claude. "
         + merge, servers),
        ("Cursor", f"Put this in the file {cursor} and restart Cursor. {merge}", servers),
        ("VS Code", *vs_code),
        ("LM Studio", f"In the Program tab, choose Install → Edit mcp.json, and put this in. {merge}", servers),
        ("Another app", "Any app that supports MCP can connect. Add a local (stdio) server that runs this command.",
         line()),
    ]


# ----------------------------------------------------------------------------- questions
def fit_height(dialog):
    """As tall as its wrapped text needs at this width. Qt guesses too much or too little by itself."""
    height = dialog.layout().totalHeightForWidth(dialog.width())
    dialog.setMinimumHeight(height)
    dialog.resize(dialog.width(), height)


class Question(QDialog):
    """Asks the user something for an agent. No is the default.

    It can pop up while the user is typing somewhere else in the window. So it ignores every key until none has
    been pressed for a moment, and the button that says yes can't be clicked right away either. Keys only press
    that button after the user has gone to it with the keyboard or the mouse.
    """

    ARM_MS = 800
    answered = Signal(object)  # True, False, or None when the agent went away

    def __init__(self, parent, heading: str, name: str, parts, yes: str, warning: str = ""):
        super().__init__(parent)
        self.setWindowTitle("Agent request")
        self.setWindowModality(Qt.WindowModal)
        self.setFocusPolicy(Qt.StrongFocus)
        self._answer = False
        self._over = False
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 16)
        v.setSpacing(12)
        top = QHBoxLayout()
        top.setSpacing(12)
        picture = QLabel()
        picture.setPixmap(icons.icon("robot", "accent").pixmap(QSize(32, 32)))
        top.addWidget(picture, 0, Qt.AlignTop)
        top.addWidget(make_label(heading, "heading"), 1)
        v.addLayout(top)

        card = QFrame()
        card.setProperty("role", "card")
        inside = QVBoxLayout(card)
        inside.setContentsMargins(12, 8, 12, 8)
        inside.setSpacing(4)
        inside.addWidget(make_label("The agent calls itself", "muted"))
        self.name = make_label(f"“{name}”", "title")
        inside.addWidget(self.name)
        v.addWidget(card)
        for text, role in parts:
            v.addWidget(make_label(text, role))
        if warning:
            v.addWidget(make_label(warning, "note"))
        v.addSpacing(4)
        row = QHBoxLayout()
        row.setSpacing(8)
        row.addStretch(1)
        self.yes = QPushButton(yes)
        self.yes.setAutoDefault(False)
        self.yes.setEnabled(False)
        self.yes.clicked.connect(self.accept)
        self.no = QPushButton("Refuse")
        self.no.setProperty("role", "primary")
        self.no.setDefault(True)
        self.no.clicked.connect(self.reject)
        row.addWidget(self.yes)
        row.addWidget(self.no)
        v.addLayout(row)
        self.setTabOrder(self.no, self.yes)
        self._chosen = False  # the user went to the button that says yes; nothing else may put them there
        self._arming = QTimer(self, singleShot=True, interval=self.ARM_MS)
        self._arming.timeout.connect(self._arm)
        for w in (self, self.yes, self.no):
            w.installEventFilter(self)
        self.setMinimumWidth(min(34 * self.fontMetrics().height(), self.screen().availableSize().width() - 40))

    def showEvent(self, ev):
        super().showEvent(ev)
        fit_height(self)
        self.setFocus()
        self._arming.start()

    @property
    def armed(self) -> bool:
        return self.yes.isEnabled()

    def _arm(self):
        self.yes.setEnabled(True)

    def eventFilter(self, obj, ev):
        if obj is self.yes and ev.type() == QEvent.FocusIn:
            if ev.reason() not in (Qt.ActiveWindowFocusReason, Qt.PopupFocusReason):  # those only give it back
                self._chosen = ev.reason() in (Qt.TabFocusReason, Qt.BacktabFocusReason, Qt.MouseFocusReason)
        if ev.type() in (QEvent.KeyPress, QEvent.KeyRelease, QEvent.ShortcutOverride):
            if not self.armed or (ev.type() == QEvent.KeyPress and ev.isAutoRepeat()):
                if not self.armed:
                    self._arming.start()
                ev.accept()
                return True
            if obj is self.yes and ev.key() in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space, Qt.Key_Select):
                if not self._chosen:
                    ev.accept()
                    return True
                if ev.type() == QEvent.KeyPress and ev.key() in (Qt.Key_Return, Qt.Key_Enter):
                    self.accept()  # Enter would press the default button
                    return True
        return super().eventFilter(obj, ev)

    def accept(self):
        if self.armed:
            self._answer = True
            super().accept()

    def done(self, result):
        super().done(result)
        if not self._over:
            self._over = True
            self.answered.emit(self._answer)
            self.deleteLater()

    def withdraw(self):
        self._answer = None
        self.done(QDialog.Rejected)


# -------------------------------------------------------------------------------- banner
class AgentBanner(QFrame):
    """Under the toolbar while an agent is connected, and afterwards while something it did is still in place."""

    stop = Signal()
    undo_all = Signal()
    bypass = Signal(bool)
    dismissed = Signal()
    details = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("agentBanner")
        v = QVBoxLayout(self)
        v.setContentsMargins(12, 8, 12, 8)
        v.setSpacing(8)
        row = QHBoxLayout()
        row.setSpacing(12)
        self.picture = QLabel()
        row.addWidget(self.picture)
        words = QVBoxLayout()
        words.setSpacing(0)
        self.title = ElidedLabel()
        self.title.setTextFormat(Qt.PlainText)
        self.title.setProperty("role", "title")
        self.doing = ElidedLabel()
        self.doing.setTextFormat(Qt.PlainText)
        self.doing.setProperty("role", "muted")
        words.addWidget(self.title)
        words.addWidget(self.doing)
        row.addLayout(words, 1)
        self.bar = QProgressBar()
        self.bar.setFixedWidth(120)
        self.bar.setTextVisible(False)
        row.addWidget(self.bar)
        self.activity_btn = self._button("Activity", self.details, "Show everything the agent has done")
        self.undo_btn = self._button("Undo everything it did", self.undo_all, "")
        self.stop_btn = self._button("Stop", self.stop, "Stop what the agent is doing and disconnect it")
        self.close_btn = self._button("Close", self.dismissed, "Hide this. The edits stay as they are.")
        for b in (self.activity_btn, self.undo_btn, self.stop_btn, self.close_btn):
            row.addWidget(b)
        v.addLayout(row)
        self.earlier = ElidedLabel()
        self.earlier.setTextFormat(Qt.PlainText)
        self.earlier.setProperty("role", "muted")
        self.earlier.hide()
        v.addWidget(self.earlier)
        self.bypass_box = QCheckBox()
        self.bypass_box.setToolTip("Only for this connection. It still asks before it replaces a file, undoes your own "
                                   "steps, or opens a model when you would lose edits or your chat.")
        self.bypass_box.clicked.connect(self.bypass)
        v.addWidget(self.bypass_box)
        self._on = False
        theme.bus.changed.connect(self.restyle)
        self.restyle()

    @staticmethod
    def _button(text, signal, tip):
        b = QPushButton(text)
        b.setToolTip(tip)
        b.clicked.connect(lambda: signal.emit())
        return b

    def show_agent(self, name: str, connected: bool, bypass: bool, left: int, earlier: int = 0):
        """`left`: how many edits agents made still there; `earlier`: how many of those over other connections."""
        if connected:
            self.title.setText(f"An agent is connected. It calls itself “{name}”")
        else:
            self.title.setText(f"The agent “{name}” has disconnected")
            who, are = "agents" if earlier else "it", "is" if left == 1 else "are"
            self.set_doing(f"{plural(left, 'edit')} {who} made {are} still in place." if left
                           else "Something it changed is still in place.")
        self.earlier.setText(f"{plural(earlier, 'edit')} in the list {'comes' if earlier == 1 else 'come'} from an "
                             f"earlier connection. “{self.undo_btn.text()}” takes {'it' if earlier == 1 else 'them'} "
                             "out too.")
        self.earlier.setVisible(connected and earlier > 0)
        self.stop_btn.setVisible(connected)
        self.close_btn.setVisible(not connected)
        self.bypass_box.setVisible(connected)
        self.bypass_box.setChecked(bypass)
        self.bypass_box.setText("Bypass mode is ON: it saves and downloads without asking you" if bypass else
                                "Bypass mode: let it save and download without asking me each time")
        self._on = bypass
        self.restyle()

    def set_doing(self, text: str):
        self.doing.setText(text)
        self.bar.hide()

    def set_progress(self, done: int, total: int):
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        self.bar.show()

    def restyle(self, *_):
        role = "warning" if self._on else "accent"
        tint = theme.color(role, 40 if self._on else 22)
        self.setStyleSheet(
            f"QFrame#agentBanner {{ background: rgba({tint.red()},{tint.green()},{tint.blue()},{tint.alpha()}); "
            f"border: {2 if self._on else 1}px solid {theme.hex_(role)}; border-radius: {theme.RADIUS}px; }}"
            f"QFrame#agentBanner QLabel, QFrame#agentBanner QCheckBox {{ background: transparent; }}"
            f"QFrame#agentBanner QCheckBox {{ color: {theme.hex_('warning' if self._on else 'muted')}; "
            f"font-weight: {600 if self._on else 400}; }}")
        self.picture.setPixmap(icons.icon("warning" if self._on else "robot", role).pixmap(QSize(24, 24)))
        self.stop_btn.setIcon(icons.icon("stop", "danger"))
        self.undo_btn.setIcon(icons.icon("undo"))


# ------------------------------------------------------------------------- Agents window
class AgentsDialog(QDialog):
    """Turn agent access on or off, see what agents can do, set up an agent app, and read the activity."""

    def __init__(self, agents: "AgentsController"):
        super().__init__(agents.win)
        self.agents, self.server = agents, agents.server
        self.setWindowTitle("Agents")
        v = QVBoxLayout(self)
        v.setContentsMargins(18, 16, 18, 14)
        v.setSpacing(12)
        v.addWidget(make_label("Agents", "heading"))
        v.addWidget(make_label("An AI agent, such as Claude Code or Codex, can work in WeightPad with you: look "
                               "around the model, try an edit, measure it, and explain what happened.", "muted"))
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.tabs.addTab(self._access_page(), "Access")
        self.tabs.addTab(self._setup_page(), "Set up an agent app")
        self.tabs.addTab(self._activity_page(), "Activity")
        v.addWidget(self.tabs, 1)
        foot = QHBoxLayout()
        foot.addStretch(1)
        close = QPushButton("Close")
        close.setAutoDefault(False)
        close.clicked.connect(self.close)
        foot.addWidget(close)
        v.addLayout(foot)
        em, room = self.fontMetrics().height(), self.screen().availableSize() * 0.92
        self.resize(min(max(760, 45 * em), room.width()), min(max(600, 36 * em), room.height()))
        self.server.state_changed.connect(self.refresh)
        self._look = QTimer(self, interval=2000)  # another window can be opened, closed or switched off any time
        self._look.timeout.connect(self.refresh)
        theme.bus.changed.connect(self._retheme)
        self.refresh()
        self._retheme()

    def showEvent(self, ev):
        super().showEvent(ev)
        self._look.start()

    def hideEvent(self, ev):
        self._look.stop()
        super().hideEvent(ev)

    @staticmethod
    def _page():
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        area.setFocusPolicy(Qt.NoFocus)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 12, 8, 12)
        lay.setSpacing(12)
        area.setWidget(inner)
        return area, lay

    @staticmethod
    def _card():
        card = QFrame()
        card.setProperty("role", "card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(8)
        return card, lay

    # --- access
    def _access_page(self):
        page, v = self._page()
        card, c = self._card()
        self.switch = QCheckBox("Let agents connect")
        self.switch.clicked.connect(self.agents.set_enabled)
        c.addWidget(self.switch)
        self.state = make_label("", "muted")
        c.addWidget(self.state)
        v.addWidget(card)
        self._marks = []
        for title, rows, picture, role in (("With your OK, an agent can", CAN, "check", "success"),
                                           ("It can never", CANNOT, "close", "danger")):
            card, c = self._card()
            c.addWidget(make_label(title, "title"))
            grid = QGridLayout()
            grid.setHorizontalSpacing(8)
            grid.setVerticalSpacing(8)
            grid.setColumnStretch(1, 1)
            for i, text in enumerate(rows):
                mark = QLabel()
                mark.setFixedHeight(self.fontMetrics().height())  # in line with the first line of the text
                self._marks.append((mark, picture, role))
                grid.addWidget(mark, i, 0, Qt.AlignTop)
                grid.addWidget(make_label(text), i, 1)
            c.addLayout(grid)
            v.addWidget(card)
        card, c = self._card()
        c.addWidget(make_label("What leaves this computer", "title"))
        c.addWidget(make_label("WeightPad itself sends nothing. But most agents use an online AI service, and such an "
                               "agent sends that service whatever it reads here: names of models and presets, numbers, "
                               "your edits and the model's replies to it. It can't see your own chat or your chat "
                               "instructions."))
        v.addWidget(card)
        v.addStretch(1)
        return page

    # --- setup
    def _setup_page(self):
        page, v = self._page()
        self.missing, c = self._card()
        c.addWidget(make_label("One part still has to be installed", "title"))
        c.addWidget(make_label("Agents need a small extra package. Run this once in "
                               f"{'PowerShell' if system.WINDOWS else 'a terminal'}:"))
        c.addLayout(self._copyable(install_command(), lines=2)[1])
        v.addWidget(self.missing)
        self.missing.setVisible(find_spec("mcp") is None)

        card, c = self._card()
        row = QHBoxLayout()
        row.setSpacing(8)
        label = make_label("Agent app", "title")
        label.setWordWrap(False)
        row.addWidget(label)
        self.apps = QComboBox()
        self.apps.setAccessibleName("Agent app")
        self._texts = setup_texts(launch_command())
        self.apps.addItems([app for app, _how, _text in self._texts])
        row.addWidget(self.apps)
        row.addStretch(1)
        c.addLayout(row)
        self.how = make_label()
        c.addWidget(self.how)
        self.setup_text, lay = self._copyable("", lines=9)
        c.addLayout(lay)
        v.addWidget(card)
        card, c = self._card()
        c.addWidget(make_label("Then", "title"))
        c.addWidget(make_label("1.  Keep this window open and turn on “Let agents connect”.\n"
                               "2.  Ask your agent something like: “Show me around the model in WeightPad.”\n"
                               "3.  WeightPad asks you whether it may connect. Choose Allow."))
        v.addWidget(card)
        v.addWidget(make_label("WeightPad never changes another app's settings, so you add this text yourself.",
                               "muted"))
        v.addStretch(1)
        self.apps.currentIndexChanged.connect(self._app_chosen)
        self._app_chosen(0)
        return page

    def _copyable(self, text, lines):
        box = QPlainTextEdit(text)
        box.setReadOnly(True)
        box.setTabChangesFocus(True)
        box.setFont(theme.mono_font())
        box.setFixedHeight(lines * box.fontMetrics().lineSpacing() + 20)
        button = QPushButton("Copy")
        button.setAutoDefault(False)
        back = QTimer(button, singleShot=True, interval=1500)
        back.timeout.connect(lambda: button.setText("Copy"))

        def copy():
            copy_text(box.toPlainText())
            button.setText("Copied")
            back.start()

        button.clicked.connect(copy)
        lay = QVBoxLayout()
        lay.setSpacing(8)
        lay.addWidget(box)
        lay.addWidget(button, 0, Qt.AlignRight)
        return box, lay

    def _app_chosen(self, index):
        _app, how, text = self._texts[index]
        self.how.setText(how)
        self.setup_text.setPlainText(text)

    # --- activity
    def _activity_page(self):
        page = QWidget()
        v = QVBoxLayout(page)
        v.setContentsMargins(0, 12, 0, 0)
        v.setSpacing(8)
        v.addWidget(make_label("What agents asked for and did, and what you answered. It is forgotten when WeightPad "
                               "closes.", "muted"))
        self.nothing = make_label("Nothing yet. Once an agent connects, every step it takes shows up here.", "muted")
        self.nothing.setAlignment(Qt.AlignCenter)
        v.addWidget(self.nothing, 1)
        self.list = QListWidget()
        self.list.setWordWrap(True)
        self.list.setAccessibleName("Agent activity")
        v.addWidget(self.list, 1)
        for entry in self.agents.history:
            self._add(*entry)
        self._show_list()
        return page

    def _add(self, when, text, kind):
        self.list.addItem(QListWidgetItem(icons.icon(*LOG_KINDS[kind][:2]), f"{when}   {text}"))

    def _show_list(self):
        self.list.setVisible(self.list.count() > 0)
        self.nothing.setVisible(not self.list.count())

    def add_entry(self, when, text, kind, gone=None):
        """`gone`: the row that made room for this one."""
        bar = self.list.verticalScrollBar()
        follow = bar.value() >= bar.maximum() - 4
        self._add(when, text, kind)
        if gone is not None:
            self.list.takeItem(gone)
        self._show_list()
        if follow:
            self.list.scrollToBottom()

    # --- state
    def refresh(self):
        s = self.server
        self.switch.setChecked(s.listening)  # not the setting: all windows share that one
        if s.other_window:
            text, role = ("Off in this window. Another WeightPad window lets agents connect, so they can still get in "
                          "there. To stop that, turn off “Let agents connect” in that window."), "warning"
        elif s.problem and s.problem != ANOTHER_WINDOW:
            text, role = s.problem, "danger"
        elif not s.listening:
            text, role = "Off. No program can connect to WeightPad.", "muted"
        elif s.agent:
            text, role = f"Connected to an agent that calls itself “{s.agent.name}”.", "success"
        elif s.waiting:
            text, role = "An agent is asking to connect.", "warning"
        else:
            text, role = ("On. Waiting for an agent; you will be asked before it can do anything. This stays on until "
                          "you turn it off."), "success"
        self.state.setText(text)
        set_role(self.state, role)

    def _retheme(self, *_):
        for mark, picture, role in self._marks:
            mark.setPixmap(icons.icon(picture, role).pixmap(QSize(16, 16)))
        self.list.clear()
        for entry in self.agents.history:
            self._add(*entry)


# --------------------------------------------------------------------------- the controller
class AgentsController(QObject):
    """Ties the server to the window. The main window makes one, and opens the Agents window with open()."""

    _lease_moved = Signal()

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.server = AgentServer(win, self._ask_connection, self._ask)
        self.history: list[tuple[str, str, str]] = []
        self.dialog: AgentsDialog | None = None
        self.banner: AgentBanner | None = None
        self._toolbar: QToolBar | None = None
        self._name = ""
        self._shown = None  # the connection the banner is about
        s = self.server
        s.state_changed.connect(self._state_changed)
        s.logged.connect(self._logged)
        s.doing.connect(self._doing)
        s.progress.connect(self._progress)
        win.edits.edits_changed.connect(self._refresh_banner)
        self._lease_moved.connect(self._refresh_banner)
        win.store.on_busy_changed(self._lease_changed)
        QApplication.instance().aboutToQuit.connect(s.stop)
        if self.enabled:
            s.start()

    # ---------------------------------------------------------------------------- access
    @property
    def enabled(self) -> bool:
        self.win.settings.sync()  # another window may have changed it
        return self.win.settings.value(ENABLED_KEY, False, type=bool)

    def set_enabled(self, on: bool):
        self.win.settings.setValue(ENABLED_KEY, on)
        self.win.settings.sync()
        self.server.start() if on else self.server.stop()

    def open(self, tab: int = 0):
        """The Agents window. It doesn't block the main window, so the user can watch both."""
        if self.enabled and not self.server.listening:
            self.server.start()  # perhaps the other window that had it is closed now
        if self.dialog is None:
            self.dialog = AgentsDialog(self)
        self.dialog.tabs.setCurrentIndex(tab)
        self.dialog.refresh()
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()

    # -------------------------------------------------------------------------- questions
    def _ask_connection(self, name, answered):
        return self._show(lambda: Question(
            self.win, "Allow an agent to connect?", name, (
                ("WeightPad can't check who it really is. Allow it only if you just asked an agent to work here.",
                 None),
                ("It could then look at the model, your edits and your presets, try edits that you can undo, open "
                 "models that are on this computer and chat with them. It asks you before it saves or downloads "
                 "anything.", None),
                ("If the agent uses an online AI service, it sends that service whatever it reads here.", "warning"),
                ("Your answer is for this connection only.", "muted")), "Allow"), answered)

    def _ask(self, name, ask, answered):
        return self._show(lambda: Question(
            self.win, f"The agent wants to {ask.question}", name, ((ask.details, None),), ask.yes, ask.warning),
            answered)

    def _show(self, make, answered):
        """Put a question up as soon as nothing else is in the way. Returns a function that takes it back."""
        shown: list[Question] = []
        timer = QTimer(self, interval=250)

        def attempt():
            if QApplication.activeModalWidget() or QApplication.activePopupWidget():
                return
            timer.stop()
            question = make()
            question.answered.connect(answered)
            shown.append(question)
            question.open()
            QApplication.alert(self.win)  # the user is probably looking at the agent's window

        def withdraw():
            if shown:
                shown[0].withdraw()
            elif timer.isActive():
                timer.stop()
                answered(None)

        timer.timeout.connect(attempt)
        timer.start()
        attempt()
        return withdraw

    # ----------------------------------------------------------------------------- banner
    def _make_banner(self):
        """A toolbar row of its own, so it needs no place in the window's layout."""
        self.banner = b = AgentBanner()
        b.stop.connect(self.server.stop_agent)
        b.undo_all.connect(self.undo_all)
        b.bypass.connect(self.server.set_bypass)
        b.dismissed.connect(self._dismiss)
        b.details.connect(self._show_activity)
        bar = self._toolbar = QToolBar("Agent")
        bar.setObjectName("agent_banner")
        bar.setMovable(False)
        bar.setContextMenuPolicy(Qt.PreventContextMenu)
        bar.toggleViewAction().setVisible(False)  # it can't be hidden while an agent is connected
        b.setSizePolicy(b.sizePolicy().Policy.Expanding, b.sizePolicy().Policy.Preferred)
        bar.addWidget(b)
        self.win.addToolBarBreak(Qt.TopToolBarArea)
        self.win.addToolBar(Qt.TopToolBarArea, bar)

    def _state_changed(self):
        if self.server.agent:
            if self.banner is None:
                self._make_banner()
            if self.server.agent is not self._shown:
                self._shown, self._name = self.server.agent, self.server.agent.name
                self.banner.set_doing("Ready")
            self._toolbar.show()
        elif self.banner and self._plan() == "nothing":
            self._toolbar.hide()
        self._refresh_banner()

    def _plan(self) -> str:
        return "busy" if self.win.store.busy_reason else self.server.changes.plan()[0]

    def _lease_changed(self):
        self._lease_moved.emit()

    def _refresh_banner(self):
        if self.banner is None or not self._toolbar.isVisibleTo(self.win):
            return
        s, plan = self.server, self._plan()
        if not s.agent and plan == "nothing":
            self._toolbar.hide()
            return
        self.banner.show_agent(self._name, s.agent is not None, s.bypass, s.changes.count(), s.changes.earlier())
        self.banner.undo_btn.setEnabled(plan not in ("busy", "nothing"))
        self.banner.undo_btn.setToolTip(
            "Wait until this is finished, or press Stop first" if plan == "busy" else "It hasn't changed any numbers"
            if plan == "nothing" else "Go back to the edits from before the agent changed anything. You can undo this "
            "too. Saved files and downloaded models stay.")

    def _dismiss(self):
        self._toolbar.hide()

    def _show_activity(self):
        self.open(2)

    def _doing(self, text):
        if self.banner and self.server.agent:
            self.banner.set_doing(f"{text}…" if text else "Ready")

    def _progress(self, done, total):
        if self.banner and self.server.agent:
            self.banner.set_progress(done, total)

    def _logged(self, text, kind):
        entry, gone = (time.strftime("%H:%M"), text, kind), None
        self.history.append(entry)
        if len(self.history) > MAX_LOG:
            gone = min(range(len(self.history)), key=lambda i: LOG_KINDS[self.history[i][2]][2])  # the oldest of them
            del self.history[gone]
        if self.dialog:
            self.dialog.add_entry(*entry, gone)

    # ------------------------------------------------------------- undo everything it did
    def undo_all(self):
        """Put the edits back as they were before the agent's first change, as one step."""
        if self.win.blocked():
            return
        kind, edits = self.server.changes.plan()
        if kind == "nothing":
            return
        if kind == "exact":
            self._go_back(edits, "Everything the agent changed in the numbers is undone. Undo brings it back.")
        elif kind == "keep":
            self._tell("You made edits too", "You also changed some numbers after the agent started. WeightPad "
                       "can take out only the agent's edits and keep yours. Your edits then work on the numbers from "
                       "before the agent, so the result can differ from what you see now.", "Remove the agent's edits",
                       lambda: self._go_back(edits, "The agent's edits are gone and yours are kept. Undo brings them "
                                                    "back."))
        else:
            self._tell("This can't be undone in one go", "You also changed or removed edits from before the agent "
                       "started, so WeightPad can't tell which list you would want back. Nothing was changed. Use Undo "
                       f"({system.keys('Ctrl+Z')}) to go back step by step.")

    def _tell(self, title, text, yes="", then=None):
        box = QDialog(self.win)
        box.setWindowTitle(title)
        box.setWindowModality(Qt.WindowModal)
        box.setAttribute(Qt.WA_DeleteOnClose)
        v = QVBoxLayout(box)
        v.setContentsMargins(24, 20, 24, 16)
        v.setSpacing(12)
        v.addWidget(make_label(title, "heading"))
        v.addWidget(make_label(text))
        row = QHBoxLayout()
        row.addStretch(1)
        no = QPushButton("Cancel" if yes else "OK")
        no.setDefault(True)
        no.clicked.connect(box.reject)
        if yes:
            go = QPushButton(yes)
            go.setAutoDefault(False)
            go.clicked.connect(box.accept)
            row.addWidget(go)
            box.accepted.connect(then)
        row.addWidget(no)
        v.addLayout(row)
        box.setMinimumWidth(32 * box.fontMetrics().height())
        self.message = box
        box.open()
        fit_height(box)

    def _go_back(self, edits, text):
        changes, win = self.server.changes, self.win

        def finished(_warnings):
            changes.taken_back()
            win.edits.edits_changed.emit()
            win.edits.schedule_save()
            win.notify(text, "success", 6000)
            self.server.log("You undid everything the agent did", "done")

        def failed(error, details):
            win.show_error("Couldn't undo everything", "Nothing was changed. Close other programs to free some memory, "
                           f"then try again, or use Undo ({system.keys('Ctrl+Z')}) step by step.", f"{error}\n\n{details}")

        job = Job(win.store, "agent", "The agent's edits are being undone", lambda job: win.store.set_edits(
            edits, label="undid everything the agent did", lease=job.lease), self)
        job.done.connect(finished)
        job.failed.connect(failed)
        try:
            job.start_job()
        except StoreBusy:
            win.blocked()  # says why
