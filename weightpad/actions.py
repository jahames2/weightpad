# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Every action in the window, and the menus and toolbar that show them.

All of them are kept in one registry, `win.commands`: menus, the toolbar and the shortcuts list
are made from it, and each command knows why it can't be used right now.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6.QtCore import QEvent, QSize, Qt
from PySide6.QtGui import QAction, QActionGroup, QKeySequence
from PySide6.QtWidgets import QMenu, QSizePolicy, QToolBar, QToolButton, QWidget

from . import icons, system, theme

NO_MODEL_TIP = "Load a model first"

# Keys that the number table and the chat box handle themselves.
WIDGET_KEYS = (("Delete", "Set the selected numbers to 0"), ("Enter", "Table: change the current number"),
               ("Ctrl+C", "Table: copy the selected numbers"), ("Ctrl+V", "Table: paste numbers"),
               ("Enter", "Chat: send the message"),
               ("Shift+Enter", "Chat: start a new line"),
               ("Space", "Edits list: switch the selected edits on or off"),
               ("Delete", "Edits list: delete the selected edits"),
               ("Alt+Up / Alt+Down", "Edits list: move the selected edits"))


def try_later(reason: str) -> str:
    """What to say when something can't be done because the model is in use."""
    return f"{reason.rstrip('.…')}. Try again when that's finished."


@dataclass
class Command:
    id: str
    text: str
    action: QAction
    tip: str = ""
    icon: str | None = None
    rule: Callable[[], str | None] | None = None  # why it can't be used now, or None if it can
    tint: str = "text"
    about: str = ""  # the tip without its shortcut

    @property
    def shortcut(self) -> str:
        return self.action.shortcut().toString(QKeySequence.NativeText)

    def disabled_reason(self) -> str | None:
        return self.rule() if self.rule else None


class Commands:
    def __init__(self, win):
        self.win = win
        self._all: dict[str, Command] = {}

    def __iter__(self):
        return iter(self._all.values())

    def __getitem__(self, cid: str) -> Command:
        return self._all[cid]

    def add(self, cid, text, fn, icon=None, shortcut=None, tip=None, rule=None, checkable=False,
            tint="text") -> QAction:
        a = QAction(text, self.win)
        a.setCheckable(checkable)
        (a.toggled if checkable else a.triggered).connect(fn)
        if shortcut:
            a.setShortcut(shortcut)
        return self.adopt(cid, a, icon, tip, rule, tint=tint)

    def adopt(self, cid, action, icon=None, tip=None, rule=None, text=None, tint="text") -> QAction:
        """Register an action that something else made. `text` describes it better outside its own menu."""
        about = tip or text or action.text().replace("&", "").rstrip("…")
        c = Command(cid, text or action.text(), action, about, icon, rule, tint, about)
        if c.shortcut:
            c.tip += f"  ({c.shortcut})"
        self._all[cid] = c
        action.setToolTip(c.tip)
        return action

    def rename(self, cid: str, text: str, tip: str):
        """Call a command something else, because what it works with has changed."""
        c = self._all[cid]
        c.text, c.about = text, tip
        c.tip = f"{tip}  ({c.shortcut})" if c.shortcut else tip
        c.action.setText(text)
        c.action.setToolTip(c.tip)

    def refresh(self):
        """Enable what can be used now; the tooltip of everything else says why not."""
        for c in self:
            if c.rule:
                reason = c.disabled_reason()
                c.action.setEnabled(reason is None)
                c.action.setToolTip(f"{c.tip} — {reason}" if reason else c.tip)

    def retint(self):
        for c in self:
            if c.icon:
                c.action.setIcon(icons.icon(c.icon, c.tint))
                c.action.setIconVisibleInMenu(not c.action.isCheckable())  # there the tick box says if it is on

    def shortcuts(self) -> list[tuple[str, str]]:
        """(keys, what they do) for everything in the window that has a key, including the views' own actions."""
        rows = [(c.shortcut, c.text) for c in self if c.shortcut]
        known = {id(c.action) for c in self}
        for a in self.win.findChildren(QAction):
            if id(a) not in known and not a.shortcut().isEmpty():
                rows.append((a.shortcut().toString(QKeySequence.NativeText), a.text()))
        rows += [(system.keys(k), text) for k, text in WIDGET_KEYS]
        return [(keys, text.replace("&", "").rstrip("…")) for keys, text in rows]


# ------------------------------------------------------------------------- rules
def _rules(win):
    store = win.store

    def idle():
        return store.busy_reason

    def model():
        return store.busy_reason or (None if store.loaded else NO_MODEL_TIP)

    def undo():
        return model() or (None if store.can_undo else "Nothing to undo")

    def redo():
        return model() or (None if store.can_redo else "Nothing to redo")

    def any_edits():
        return model() or (None if store.edits else "There are no edits to revert")

    def loaded():
        return None if store.loaded else NO_MODEL_TIP

    def tensor():
        return None if win.current_tensor else "Open a tensor first"

    def tensor_changed():
        name = win.current_tensor
        return model() or ("Open a tensor first" if not name else
                           None if store.is_changed(name) else "This tensor has its original numbers")

    return idle, model, undo, redo, any_edits, loaded, tensor, tensor_changed


def build_actions(win):
    win.commands = Commands(win)
    A = win.commands.add
    idle, model, undo, redo, any_edits, loaded, tensor, tensor_changed = _rules(win)
    win.a_models = A("models", "Models…", lambda: win.open_models(), "model", "Ctrl+M",
                     "Choose, download or remove models", idle)
    win.a_open_file = A("open_file", "Open model file…", win._ask_model_file, "open", None,
                        "Open a .gguf file or a model's config.json from your computer", idle)
    win.a_open_dir = A("open_folder", "Open model folder…", win._ask_model_folder, "folder", None,
                       "Open a model folder (config.json + .safetensors) from your computer", idle)
    win.a_open_hf = A("download", "Download from Hugging Face…", lambda: win.open_models("add"), "arrow-down", None,
                      "Paste a huggingface.co link to download a model", idle)
    win.a_close_model = A("close_model", "Close model", win.close_model, "close", "Ctrl+Shift+W",
                          "Close the model and free its memory", model)
    win.a_save = A("save_preset", "Save preset…", win.save_preset, "save", QKeySequence.Save,
                   "Save your edits as a small preset file", model)
    win.a_load = A("load_preset", "Load preset…", win.load_preset, "load", QKeySequence.Open,
                   "Load a saved preset, or a picture that someone made with WeightPad", idle)
    win.a_presets = A("presets", "Browse presets…", win.edits.browse_presets, "sparkle", "Ctrl+Shift+O",
                      "See every example and saved preset, and what it did to its model", idle)
    win.a_export = A("save_model", "Save model as…", win.export_model, "export", "Ctrl+Shift+S",
                     "Save the edited model as a .gguf file or a folder, to use in other apps", model)
    win.a_quit = A("quit", "Quit", win.close, None, QKeySequence.Quit)
    win.a_undo = A("undo", "Undo", win.undo, "undo", QKeySequence.Undo, rule=undo)
    win.a_redo = A("redo", "Redo", win.redo, "redo", QKeySequence.Redo, rule=redo)
    win.a_revert_t = A("revert_tensor", "Revert this tensor", win.revert_tensor, "revert", None,
                       "Put back the original numbers of the open tensor", tensor_changed)
    win.a_revert_all = A("revert_all", "Revert all edits", win.revert_all, "revert", None,
                         "Put back every original number", any_edits)
    win.a_tools = A("tools", "Bulk tools…", win.open_tools, "tools", "Ctrl+B",
                    "Change many numbers at once", model)
    win.a_agents = A("agents", "Agents…", win.agents.open, "robot", None,
                     "Let an AI agent work in WeightPad with you")
    win.a_compare = A("compare", "Compare with original", win.chat.compare.setChecked, "compare", "Ctrl+Shift+C",
                      "Also answer with the untouched model, side by side", idle, checkable=True)
    win.chat.compare.toggled.connect(win._sync_compare)
    win.a_compare_with = A("compare_with", "Compare with another model…", win.comparison.choose, "model", None,
                           "Choose a second model, such as the one this was trained from, to chat with both and see "
                           "how they differ", win.comparison.why_not)
    win.a_stop_comparing = A("stop_comparing", "Stop comparing with another model", win.comparison.stop, "close", None,
                             "Compare with this model's own original numbers again", win.comparison.why_not_stop)
    win.a_palette = A("palette", "Find anything…", win.open_palette, "search", "Ctrl+K",
                      "Search every command, tensor, model and preset")
    win.a_find = A("find", "Search tensors", win.focus_search, "search", QKeySequence.Find,
                   "Find a tensor by its name")
    win.a_focus_chat = A("focus_chat", "Go to the chat box", win.focus_chat, None, "Ctrl+L")
    win.a_copy = A("copy_numbers", "Copy numbers", win.grid.copy, None, None,
                   "Copy the selected numbers, ready to paste into a spreadsheet", model)
    win.a_paste = A("paste_numbers", "Paste numbers", win.grid.paste, None, None,
                    "Paste numbers, starting at the current cell", model)
    win.a_go_to = A("go_to_cell", "Go to cell…", win.grid.ask_go_to, None, "Ctrl+G",
                    "Jump to a row and column of the open tensor", tensor)
    win.a_next_edit = A("next_edit", "Next changed number", win.grid.next_edit, None, "F8",
                        "Jump to the next number that differs from the original", tensor)
    win.a_prev_edit = A("previous_edit", "Previous changed number", win.grid.previous_edit, None, "Shift+F8",
                        "Jump to the previous number that differs from the original", tensor)
    win.a_heatmap = A("heatmap", "Heatmap colours", win.grid_panel.heatmap.setChecked, "heatmap", checkable=True)
    win.grid_panel.heatmap.toggled.connect(win.a_heatmap.setChecked)
    win.a_heatmap.setChecked(True)
    win.a_sci = A("scientific", "Scientific notation", win.grid_panel.fmt_btn.setChecked, checkable=True)
    win.grid_panel.fmt_btn.toggled.connect(win.a_sci.setChecked)
    win.a_fit = A("fit", "Fit column widths", win.grid.fit_columns, "fit")
    win.tab_actions = [
        A(f"tab_{cid}", text, lambda _=False, v=view: win.center.show_view(v), icon, f"Ctrl+{n}", tip)
        for n, (cid, view, text, icon, tip) in enumerate((
            ("numbers", win.numbers, "Show the numbers", "tensor", "The numbers of the open tensor"),
            ("changes", win.changes, "Show what changed", "diff",
             "Every tensor that differs from the original, or from a second model"),
            ("stats", win.stats, "Show stats", "chart", "How the numbers of the open tensor are spread"),
            ("map", win.map, "Show the model map", "map", "The whole model at a glance"),
            ("experiments", win.experiments, "Show experiments", "target", "Find out what the model can take")), 1)]
    win.experiment_actions = [
        A(f"experiment_{key}", text, lambda _=False, k=key: win.open_experiment(k), icon, None, tip,
          None if key == "health" else loaded)  # that one can also look at a model that isn't open
        for key, text, icon, tip in (
            ("health", "Model health check", "health", "Look for broken numbers, and see how much training changed"),
            ("checks", "Your own checks", "checks", "Ask your own questions and see which ones the model passes"),
            ("blend", "Blend two models", "blend", "Mix the open model with a second one and see what each can do"),
            ("sweep", "How much can it take?", "chart", "Make one change stronger until the model struggles"),
            ("layers", "Which layers matter most?", "layers", "Skip each layer in turn and see how much worse it gets"),
            ("lens", "Watch the answer form", "ladder", "See every layer's best guess for the next word"),
            ("influence", "Which words mattered?", "highlight", "See which parts of your text the answer depended on"),
            ("received", "What the model really receives", "markers",
             "See the exact text the model gets, and what a wrong chat format does to its answer"),
            ("blind", "Blind taste test", "blind", "Tell two models apart without their names"),
            ("share", "Share as a picture…", "picture",
             "A picture of an answer before and after your edits, with the edits inside the file"))]
    win.a_share = win.experiment_actions[-1]
    win.a_report = A("save_report", "Save a report…", win.save_report, "report", None,
                     "One file with your edits, what they changed and the results of your experiments", model)
    win.a_break = A("first_break", "Break your first AI", lambda: win.first_break.start(), "sparkle", None,
                    "Scramble some of a small model's numbers, ask it something, and repair it again")
    win.a_welcome = A("welcome", "Welcome tour", win.show_welcome, "sparkle", None, "Show the 4-step guide again")
    win.a_explain = A("explain", "What am I looking at?", win._explain, "help", "F1")
    win.a_shortcuts = A("shortcuts", "Keyboard shortcuts", win._shortcuts)
    win.a_about = A("about", "About WeightPad", win._about, "info")
    win.a_support = A("support", "Support WeightPad", win.open_support, "heart", None,
                      "WeightPad is powered by donations", tint="heart")
    win.a_theme = A("theme", "Switch light/dark", win._toggle_theme, "moon", None,
                    "Switch between light and dark theme")


# --------------------------------------------------------------- menus and toolbar
def _fill(menu, *items):
    """Add actions to a menu; None makes a line."""
    for a in items:
        menu.addSeparator() if a is None else menu.addAction(a)


def build_menus(win):
    mb = win.menuBar()
    f = mb.addMenu("&File")
    f.setToolTipsVisible(True)
    _fill(f, win.a_models, win.a_open_file, win.a_open_dir, win.a_open_hf)
    win.recent_models_menu = f.addMenu("Recent models")
    _fill(f, win.a_close_model, None, win.a_save, win.a_share, win.a_load, win.a_presets)
    win.recent_presets_menu = f.addMenu("Recent presets")
    for menu, fill in ((win.recent_models_menu, win.models.fill_recent_menu),
                       (win.recent_presets_menu, win.edits.fill_recent_menu)):
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(fill)
    win.examples_menu = f.addMenu("Example presets")
    win.examples_menu.setToolTipsVisible(True)
    win.examples_menu.aboutToShow.connect(win._fill_examples_menu)
    _fill(f, None, win.a_export, None, win.a_quit)

    e = mb.addMenu("&Edit")
    e.setToolTipsVisible(True)
    _fill(e, win.a_undo, win.a_redo, None, win.a_copy, win.a_paste, None, win.a_revert_t, win.a_revert_all, None,
          win.a_palette, win.a_find, win.a_go_to, win.a_next_edit, win.a_prev_edit)

    v = mb.addMenu("&View")
    _fill(v, *win.tab_actions, None)
    tm = v.addMenu("Theme")
    win.theme_group = QActionGroup(win)
    for key, label in theme.THEME_CHOICES:
        a = win.commands.adopt(f"theme_{key}", tm.addAction(label), text=f"Theme: {label}")
        a.setCheckable(True)
        a.setData(key)
        win.theme_group.addAction(a)
        a.triggered.connect(lambda _=False, k=key: win.set_theme(k))
    _fill(v, None, win.a_heatmap, win.a_sci, win.a_fit, None, win.a_compare, win.a_compare_with,
          win.a_stop_comparing, None, win.a_focus_chat, None,
          win.commands.adopt("show_model", win.model_dock.toggleViewAction(), text="Show or hide the Model list"),
          win.commands.adopt("show_edits", win.edits_dock.toggleViewAction(), text="Show or hide the Edits list"))

    t = win.tools_menu = mb.addMenu("&Tools")
    t.setToolTipsVisible(True)
    _fill(t, win.a_tools, None, *win.experiment_actions, None, win.a_report, None, win.a_agents)

    h = mb.addMenu("&Help")
    _fill(h, win.a_break, win.a_welcome, win.a_explain, win.a_shortcuts, None, win.a_support, win.a_about)


def _split_button(action, menu):
    """A toolbar button with a small arrow that opens more choices."""
    b = QToolButton()
    b.setDefaultAction(action)
    b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
    b.setPopupMode(QToolButton.MenuButtonPopup)
    b.setMenu(menu)
    return b


class MainToolbar(QToolBar):
    """Shows words next to its icons as far as there is room for them, so that no button is ever out of sight."""

    def __init__(self):
        super().__init__("Main toolbar")
        self.setObjectName("main_toolbar")  # the saved window layout refers to this name
        self.setMovable(False)
        self.toggleViewAction().setEnabled(False)  # it can't be brought back from a menu
        self.setContextMenuPolicy(Qt.PreventContextMenu)
        self.giving_up: list[QToolButton] = []  # which buttons lose their words when it gets tight, in this order

    def button(self, action) -> QToolButton:
        return self.widgetForAction(action)

    def fit(self):
        """Give every button its words, then take them away one by one until everything fits."""
        size = max(20, round(theme.line_height() * 1.05))
        if self.iconSize().width() != size:
            self.setIconSize(QSize(size, size))
        for b in self.giving_up:
            b.setIconSize(QSize(size, size))
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        shown = [self.widgetForAction(a) for a in self.actions()]
        gap = max(0, self.layout().spacing())
        need = sum(w.sizeHint().width() + gap for w in shown) + 24  # its own padding, and a little air
        for b in self.giving_up:
            if need <= self.width():
                break
            wide = b.sizeHint().width()
            b.setToolButtonStyle(Qt.ToolButtonIconOnly)
            need -= wide - b.sizeHint().width()

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.fit()

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() in (QEvent.FontChange, QEvent.StyleChange):
            self.fit()


def build_toolbar(win):
    tb = MainToolbar()
    om = QMenu(win)
    om.setToolTipsVisible(True)
    _fill(om, win.a_open_file, win.a_open_dir, win.a_open_hf, None, win.a_close_model)
    win.open_btn = _split_button(win.a_models, om)
    load_btn = _split_button(win.a_load, win.examples_menu)
    for a, short in ((win.a_compare, "Compare"), (win.a_export, "Save model"), (win.a_support, "Support"),
                     (win.a_palette, system.keys("Find anything   Ctrl+K"))):
        a.setIconText(short)  # menus and the palette keep the full text
    for a in (win.a_models, win.a_load, win.a_export, win.a_save, win.a_tools, win.a_compare, win.a_support,
              win.a_palette):
        a.setIconText(f" {a.iconText()}")  # Qt puts the icon very close to the words
    tb.addWidget(win.open_btn)
    tb.addAction(win.a_export)
    tb.addSeparator()
    tb.addAction(win.a_save)
    tb.addWidget(load_btn)
    tb.addSeparator()
    tb.addActions([win.a_undo, win.a_redo])
    tb.addSeparator()
    tb.addActions([win.a_tools, win.a_compare])
    cm = QMenu(win)
    cm.setToolTipsVisible(True)
    _fill(cm, win.a_compare_with, win.a_stop_comparing)
    tb.button(win.a_compare).setPopupMode(QToolButton.MenuButtonPopup)
    tb.button(win.a_compare).setMenu(cm)
    spacer = QWidget()
    spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
    tb.addWidget(spacer)
    tb.addActions([win.a_palette, win.a_support, win.a_theme, win.a_explain])
    for a, role in ((win.a_palette, "search"), (win.a_support, "support")):
        tb.button(a).setProperty("role", role)
        tb.button(a).setAccessibleName(a.text())
    icon_only = (win.a_undo, win.a_redo, win.a_theme, win.a_explain)
    for a in tb.actions():
        b = tb.widgetForAction(a)
        if isinstance(b, QToolButton):
            b.setToolButtonStyle(Qt.ToolButtonIconOnly if a in icon_only else Qt.ToolButtonTextBesideIcon)
    tb.giving_up = [tb.button(win.a_palette), tb.button(win.a_export), load_btn, tb.button(win.a_save),
                    tb.button(win.a_support), tb.button(win.a_compare), tb.button(win.a_tools), win.open_btn]
    win.toolbar = tb
    win.addToolBar(Qt.TopToolBarArea, tb)
