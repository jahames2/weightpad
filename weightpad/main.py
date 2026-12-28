# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""WeightPad: open a local language model, poke at its numbers, chat with the result."""
from __future__ import annotations

import sys
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QByteArray, QItemSelection, QItemSelectionModel, QPoint, Qt, QTimer, Signal
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QMainWindow, QProgressBar, QPushButton, QSplitter,
                               QVBoxLayout, QWidget)

from . import __version__, actions, help_dialogs, icons, memory, picture, system, theme
from .agent_bridge import remember_command
from .agents_dialog import AgentsController, launch_command
from .center_tabs import CenterTabs, NumbersView
from .chat import ChatPanel
from .comparison import ComparisonController
from .diff_view import DiffView
from .edit_controller import EditController
from .edits_panel import EditsPanel, plural
from .experiments_view import ExperimentsView
from .first_break import FirstBreak
from .help_dialogs import show_problem as show_error
from .jobs import Job
from .model_controller import ModelController
from .model_map import ModelMap
from .model_store import DEFAULT_MODEL, ModelStore
from .palette import CommandPalette
from .saving import save_folder  # noqa: F401 - scripts import it from here
from .stats_view import StatsView
from .support_view import StartCard, SupportDialog
from .tensor_panel import TensorPanel
from .widgets import Toast, WelcomeOverlay


class WindowToast(Toast):
    """Pop-up messages, above the line that describes the selected numbers instead of on top of it."""

    def _place(self):
        super()._place()
        win = self.parentWidget()
        strip, table = win.grid_panel.strip, win.center
        if not strip.isVisible():
            return
        width = max(table.width() - 16, theme.chars(56))
        if self.width() > width:
            self.setFixedSize(width, self.layout().totalHeightForWidth(width))
        x = table.mapTo(win, QPoint(0, 0)).x() + (table.width() - self.width()) // 2
        top = strip.mapTo(win, QPoint(0, 0)).y()
        self.move(max(16, min(x, win.width() - self.width() - 16)), min(self.y(), top - self.height() - 8))


class MainWindow(QMainWindow):
    """Assembles the parts. Edits live in `edits`, models in `models`, the tree in `tensors`.

    `store.busy_reason` is the one answer to "can this be done now?": every action, menu, shortcut
    and drop asks it, and everything is looked at again whenever the lease is taken or released.

    Other parts of the program join in through add_tool() (a command, in the Tools menu and the palette)
    and add_banner() (a strip above the table and the chat). Tabs are added to `center`.
    """

    _lease_moved = Signal()  # carries the store's callback to the UI thread

    def __init__(self, autoload=True, start_card=None):
        """`autoload` opens last time's model. `start_card` shows the start card; without a choice it goes along."""
        super().__init__()
        memory.tune_allocator()
        self.store = ModelStore()
        self.closing = False  # waiting for a job to end before the window can close
        self.settings = system.settings()
        self.setWindowTitle("WeightPad")

        # centre: number grid | chat
        self.numbers = NumbersView(self.store)
        self.grid_panel = self.numbers.panel
        self.grid = self.grid_panel.grid
        self.center = CenterTabs()
        self.chat = ChatPanel(self.store)
        self.changes = DiffView(self.store)
        self.stats = StatsView(self.store)
        self.map = ModelMap(self.store, self.changes.changes)
        self.experiments = ExperimentsView(self.store, lambda: self.chat.histories)
        for view, title, icon, tip in (
                (self.numbers, "Numbers", "tensor", "The numbers of the open tensor"),
                (self.changes, "What changed", "diff",
                 "Every tensor that differs from the original, or from a second model"),
                (self.stats, "Stats", "chart", "How the numbers of the open tensor are spread"),
                (self.map, "Map", "map", "The whole model at a glance"),
                (self.experiments, "Experiments", "target", "Find out what the model can take")):
            self.center.add_view(view, title, icon, tip)
        self.split = QSplitter(Qt.Horizontal)
        self.split.setObjectName("main_split")
        self.split.addWidget(self.center)
        self.split.addWidget(self.chat)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 2)
        self.split.setChildrenCollapsible(False)
        self._split_before = None    # where the line was before Compare made room for a second column
        self._split_chosen = False   # the user moved it while comparing: from then on it stays where they put it
        self.split.splitterMoved.connect(self._split_moved)
        self.chat.compare.toggled.connect(self._make_room)
        self.center.setMinimumWidth(330)
        self.chat.setMinimumWidth(320)
        middle = QWidget()
        self.banners = QVBoxLayout(middle)
        self.banners.setContentsMargins(0, 0, 0, 0)
        self.banners.setSpacing(0)
        self.banners.addWidget(self.split, 1)
        self.setCentralWidget(middle)

        # left: tensors, then edits
        self.tensors = self.model_dock = TensorPanel(self.store, self)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.model_dock)
        self.edits_dock = EditsPanel(self.store, self)
        self.addDockWidget(Qt.LeftDockWidgetArea, self.edits_dock)

        # large text needs more room than the 900 x 560 that is enough otherwise
        side = self.model_dock.minimumWidth() + self.center.minimumWidth() + self.chat.minimumWidth()
        self.setMinimumSize(max(900, side + 10), max(560, 24 * theme.line_height()))

        self.edits = EditController(self, self.store)
        self.models = ModelController(self, self.store)
        self.comparison = ComparisonController(self, self.store)
        self._share_names()

        self.grid.edit_requested.connect(self.edits.apply_edit)
        self.grid.edits_requested.connect(self.edits.apply_edits)
        self.grid_panel.help_requested.connect(self.show_welcome)
        self.grid_panel.models_requested.connect(self.open_models)
        self.chat.busy_changed.connect(self._set_busy)
        self.chat.status.connect(self._chat_status)
        self.tensors.opened.connect(self._tensor_opened)
        self.tensors.activated.connect(self.grid.setFocus)
        self.tensors.edit_requested.connect(self.edits.apply_edit)
        self.changes.open_tensor.connect(self.open_tensor)
        self.changes.go_to_cell.connect(self.go_to_cell)
        self.map.open_tensor.connect(self.open_tensor)
        self.experiments.open_tensor.connect(self.tensors.reveal)
        self.experiments.edit_requested.connect(self.edits.apply_edit)
        self.experiments.edits_replaced.connect(self.edits.edits_changed)
        self.experiments.scores_changed.connect(self._layers_scored)
        self.experiments.second_wanted.connect(lambda: self.a_compare_with.trigger())
        self.edits.edits_changed.connect(self._refresh_after_edit)
        self.edits.message.connect(self.notify)
        self.edits.undo_offered.connect(self._offer_undo)
        self.edits.noted.connect(self._chat_status)
        self.edits_dock.change_requested.connect(self.edits.change_list)
        self.edits_dock.jump_requested.connect(self.go_to_edit)
        self.edits_dock.save_requested.connect(self.edits.save_preset)
        self.models.message.connect(self.notify)
        self.comparison.message.connect(self.notify)
        self._lease_moved.connect(self._on_lease_moved)
        self.store.on_busy_changed(self._lease_changed)

        self.agents = AgentsController(self)
        actions.build_actions(self)
        actions.build_menus(self)
        actions.build_toolbar(self)
        self._build_statusbar()
        self.toast = WindowToast(self)
        self.welcome = WelcomeOverlay(self)
        self.welcome.break_requested.connect(self._break_wanted)
        self.welcome.closed.connect(self._welcome_closed)
        self.first_break = FirstBreak(self)
        self.start_card = StartCard(self)
        self.start_card.closed.connect(self._next_at_start)
        self.palette_card = CommandPalette(self)
        self._card_waits = self._models_wait = self._break_waits = False  # what still has to be shown at the start
        theme.bus.changed.connect(self._retheme)
        self._restore_ui()
        self._retheme()
        self.setAcceptDrops(True)
        self.model_changed()
        self.edits.stop()  # nothing has changed yet
        self.edits.read_session()
        self._start(autoload, autoload if start_card is None else start_card)

    def _start(self, autoload, start_card):
        """The model loads right away; whatever there is to read is shown in front of it, one thing at a time."""
        self._card_waits = start_card
        if not self.settings.value("ui/welcome_done", False, type=bool):
            self.show_welcome()
        if autoload:
            last = self.settings.value("last_model", DEFAULT_MODEL)
            if self.models.available(last):
                self.open_model(last, confirm=False)
            else:
                note = self.edits.waiting_note()
                if note:
                    self.notify(note, "warning", 10000)
                self._models_wait = True  # help to pick a model
        self._next_at_start()

    def _next_at_start(self):
        """First the tour (only once ever), then the start card, then the Models window if there is no model."""
        if not (self.welcome.isHidden() and self.start_card.isHidden()):
            return
        if self._card_waits:
            self._card_waits = False
            self.start_card.open()
        elif self._break_waits:  # it finds itself a model
            self._break_waits = self._models_wait = False
            QTimer.singleShot(0, self.first_break.start)
        elif self._models_wait:
            self._models_wait = False
            QTimer.singleShot(0, self.open_models)

    def _break_wanted(self):
        self._break_waits, self._card_waits = True, False  # nothing in between: the start card comes next time

    def _welcome_closed(self):
        self.settings.setValue("ui/welcome_done", True)
        self._next_at_start()

    # --------------------------------------------------- for other parts to join in
    def add_tool(self, cid, text, fn, icon=None, shortcut=None, tip=None, rule=None):
        """Add a command to the Tools menu, the palette and the shortcuts list."""
        a = self.commands.add(cid, text, fn, icon, shortcut, tip, rule)
        self.tools_menu.addAction(a)
        self.commands.retint()
        self.commands.refresh()
        return a

    def add_banner(self, widget):
        """Put a strip above the table and the chat. It takes no room while it is hidden."""
        self.banners.insertWidget(self.banners.count() - 1, widget)

    def _share_names(self):
        """The window is what tests, scripts and other parts talk to, so the common calls live on it."""
        t, e, m = self.tensors, self.edits, self.models
        self.tree, self.proxy, self.search, self.match_count = t.tree, t.proxy, t.search, t.match_count
        self.tree_items, self.group_items, self._fill_tree = t.tree_items, t.group_items, t.fill
        self.model_name, self.model_info = t.model_name, t.model_info
        self.edit_list = self.edits_dock.edit_list
        self.apply_edit, self.undo, self.redo = e.apply_edit, e.undo, e.redo
        self.revert_tensor, self.revert_all, self.open_tools = e.revert_tensor, e.revert_all, e.open_tools
        self.save_preset, self.load_preset, self.load_preset_file = e.save_preset, e.load_preset, e.load_preset_file
        self._apply_preset, self._fill_examples_menu = e.apply_preset, e.fill_examples_menu
        self.open_models, self.open_model, self.open_path = m.open_models, m.open_model, m.open_path
        self._ask_model_file, self._ask_model_folder = m.ask_model_file, m.ask_model_folder
        self.close_model, self.cancel_load = m.close_model, m.cancel_load
        self.export_model, self.save_model = m.export_model, m.save_model

    @property
    def current_tensor(self):
        return self.tensors.current

    @current_tensor.setter
    def current_tensor(self, name):
        self.tensors.current = name
        self.commands.refresh()  # "Revert this tensor" depends on it

    @property
    def loader(self):
        return self.models.loader

    @property
    def exporter(self):
        return self.models.exporter

    @property
    def quiet_save(self):
        return self.models.quiet_save

    @quiet_save.setter
    def quiet_save(self, on):
        self.models.quiet_save = on

    def _build_statusbar(self):
        sb = self.statusBar()
        self.progress = QWidget()
        pl = QHBoxLayout(self.progress)
        pl.setContentsMargins(0, 0, 8, 0)
        pl.setSpacing(12)
        self.progress_label = QLabel()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # indeterminate: transformers doesn't report load progress
        self.progress_bar.setFixedWidth(140)
        self.progress_bar.setTextVisible(False)
        self.progress_cancel = QPushButton("Cancel")
        self.progress_cancel.setProperty("role", "flat")
        self.progress_cancel.clicked.connect(self.cancel_load)
        for w in (self.progress_label, self.progress_bar, self.progress_cancel):
            pl.addWidget(w)
        self.progress.hide()
        self.state_note = QLabel()  # what goes on now; a message hides it for a few seconds
        self.state_note.setContentsMargins(4, 0, 0, 0)
        sb.addWidget(self.state_note)
        sb.addPermanentWidget(self.progress)
        self.edit_count = QLabel()
        sb.addPermanentWidget(self.edit_count)

    def begin_progress(self, text, can_cancel=False):
        self.progress_label.setText(text)
        self.progress_cancel.setVisible(can_cancel)
        self.progress.show()
        self.state_note.hide()  # the progress says it, with more detail

    def end_progress(self):
        if not self.closing:
            self.progress.hide()
            self.state_note.show()

    # ------------------------------------------------------------- persistence
    def _restore_ui(self):
        geo = self.settings.value("ui/geometry")
        if isinstance(geo, QByteArray) and self.restoreGeometry(geo):
            pass
        else:
            scr = QApplication.primaryScreen()
            if scr:
                r = scr.availableGeometry()
                self.resize(int(r.width() * 0.85), int(r.height() * 0.85))
        st = self.settings.value("ui/state")
        if not (isinstance(st, QByteArray) and self.restoreState(st)):
            self.resizeDocks([self.model_dock, self.edits_dock], [2, 1], Qt.Vertical)
            self.resizeDocks([self.model_dock], [max(284, self.model_dock.minimumWidth())], Qt.Horizontal)
        sp = self.settings.value("ui/split")
        if isinstance(sp, QByteArray):
            self.split.restoreState(sp)
        else:
            self.split.setSizes([600, 400])
        self.grid_panel.heatmap.setChecked(self.settings.value("ui/heatmap", True, type=bool))
        self.grid_panel.fmt_btn.setChecked(self.settings.value("ui/sci", False, type=bool))
        choice = self.settings.value("ui/theme", "system")
        for a in self.theme_group.actions():
            a.setChecked(a.data() == choice)

    def _save_ui(self):
        s = self.settings
        s.setValue("ui/geometry", self.saveGeometry())
        s.setValue("ui/state", self.saveState())
        s.setValue("ui/split", self._split_before or self.split.saveState())
        s.setValue("ui/heatmap", self.grid_panel.heatmap.isChecked())
        s.setValue("ui/sci", self.grid_panel.fmt_btn.isChecked())

    # ------------------------------------------------------------------ theme
    def set_theme(self, choice):
        self.settings.setValue("ui/theme", choice)
        theme.apply(QApplication.instance(), choice)
        for a in self.theme_group.actions():
            a.setChecked(a.data() == choice)

    def _toggle_theme(self):
        self.set_theme("light" if theme.name() == "dark" else "dark")

    def _retheme(self, *_):
        self.commands.retint()
        self.a_theme.setIcon(icons.icon("sun" if theme.name() == "dark" else "moon"))
        self.tensors.refresh_marks()

    # ------------------------------------------------------------------ state
    def notify(self, text, kind="info", ms=3500, action=None):
        """Toast + status bar (the status bar keeps it for screen readers and tests)."""
        self.toast.show_message(text, kind, ms, action)
        self.statusBar().showMessage(text, max(ms, 6000))

    def _offer_undo(self, text):
        self.notify(text, "success", 12000, ("Undo", self.undo))

    def _chat_status(self, text):
        self.statusBar().showMessage(text, 8000)

    def blocked(self) -> bool:
        """True, and says why, while a reply, load, save or measurement is using the model."""
        reason = self.store.busy_reason
        if reason:
            self.notify(actions.try_later(reason), "warning")
        return reason is not None

    def _lease_changed(self):
        self._lease_moved.emit()

    def _on_lease_moved(self):
        if not self.store.busy_reason or not self.store.loaded:  # without a model it says that one is being opened
            self.center.refresh()  # Compare swaps numbers; a tensor opened meanwhile may show the wrong ones
            if self.closing:
                QTimer.singleShot(0, self._close_when_free)
            else:
                QTimer.singleShot(0, self.edits.check_numbers)
        self._set_busy()

    def _set_busy(self, *_):
        """Lock or unlock everything to match the lease."""
        self.edits_dock.set_locked(self.store.busy_reason)
        self.center.set_locked(self.store.busy_reason or (None if self.store.loaded else actions.NO_MODEL_TIP))
        self.commands.refresh()
        reason = self.store.busy_reason
        self.state_note.setText(f"{reason.rstrip('.…')}…" if reason else
                                "Ready. The model's own files are never changed." if self.store.loaded else
                                "Open a model to start")

    def _make_room(self, on):
        """Two replies side by side need more width than one. Afterwards the table gets it back."""
        if not on:
            if self._split_before:
                self.split.restoreState(self._split_before)
            self._split_before = None
        elif not self._split_chosen:
            table, chat = self.split.sizes()
            room = table + chat
            want = min(self.chat.width_to_compare(), room - max(self.center.minimumWidth(), round(room * 0.42)))
            if want > chat:
                self._split_before = self.split.saveState()
                self.split.setSizes([room - want, want])

    def _split_moved(self, *_):
        if self.chat.compare.isChecked():
            self._split_before, self._split_chosen = None, True

    def _tensor_opened(self, name):
        self.center.set_tensor(name)
        self.commands.refresh()

    def focus_search(self):
        self.search.setFocus()
        self.search.selectAll()

    def focus_chat(self):
        self.chat.input.setFocus()

    def _sync_compare(self, on):
        if self.a_compare.isChecked() != on:
            self.a_compare.setChecked(on)

    def show_welcome(self):
        self.welcome.tell_needs(self.first_break.what_it_needs())
        self.welcome.open()

    def open_palette(self):
        self.palette_card.open()

    def open_tensor(self, name) -> bool:
        """Open a tensor and show its numbers. False, and says so, if this model doesn't have it."""
        if not self.tensors.reveal(name):
            self.notify(f"This model has no tensor called “{name}”" if name else "This edit isn't for any tensor",
                        "warning")
            return False
        self.center.show_view(self.numbers)
        return True

    def go_to_cell(self, name, row, column):
        if self.open_tensor(name):
            self.grid.go_to_cell(row, column)

    def open_experiment(self, key):
        """Show "health", "checks", "blend", "sweep", "layers", "lens", "influence", "received" or
        "blind"."""
        self.center.show_view(self.experiments)
        self.experiments.open_experiment(key)

    def check_health(self):
        """Look for what is wrong with the open model, as a page the user can read at leisure."""
        self.open_experiment("health")
        self.experiments.pages["health"].check_open_model()

    def save_report(self):
        self.center.show_view(self.experiments)
        self.experiments.show_landing()  # it says how the report is coming along
        self.experiments.save_report()

    def _layers_scored(self, scores):
        self.map.set_scores(scores or None)

    def open_support(self):
        SupportDialog(self).open()

    def go_to_edit(self, e, name):
        """Show the tensor an edit works on and, if it is about certain cells, those cells."""
        keyboard = self.focusWidget()
        found = self.open_tensor(name)
        if keyboard:
            keyboard.setFocus()  # the list keeps it, so that the next key still means the edit
        if not found or e["op"] != "cells" or not e["ranges"]:
            return
        self.grid.go_to_cell(e["ranges"][0][0], e["ranges"][0][2])
        table = self.grid.tmodel
        if not table.wrapped:  # a folded list shows its cells somewhere else
            chosen = QItemSelection()
            for r0, r1, c0, c1 in e["ranges"][:200]:
                chosen.select(table.index(r0, c0), table.index(r1 - 1, c1 - 1))
            self.grid.selectionModel().select(chosen, QItemSelectionModel.ClearAndSelect)

    def show_error(self, title, text, details=""):
        self.toast.hide()  # an earlier "Loaded…" would contradict the error
        self.statusBar().showMessage(title, 8000)
        show_error(self, title, text, details)

    def show_problem(self, title, text, action) -> bool:
        """An error that a button can solve. True if it was pressed."""
        self.toast.hide()
        self.statusBar().showMessage(title, 8000)
        return show_error(self, title, text, action=action)

    def model_changed(self):
        """A model was opened, closed or not opened after all: show what is there now."""
        name = self.models.display_name(self.store.model_id) if self.store.loaded else ""
        self.setWindowTitle(f"WeightPad — {name}[*]" if name else "WeightPad")
        self._show_model_info()
        self.comparison.refresh()
        self._refresh_after_edit()
        self.edits.schedule_save()

    def _show_model_info(self):
        self.grid_panel.set_no_model(not self.store.loaded)
        self.tensors.show_info(self.models.display_name(self.store.model_id) if self.store.loaded else "")

    def _refresh_after_edit(self):
        self.chat.kept.clear()  # what the model remembered of the chat belongs to the old numbers
        self.chat.refresh_state()
        memory.trim()  # undo/revert/presets free whole tensor backups
        self.center.refresh()
        unsaved = self.edits.unsaved
        self.edits_dock.refresh(self.edits.saved_note(), unsaved)
        if self.edits.only_off_unsaved:
            self.edits_dock.save_btn.hide()  # a preset leaves those out, so saving wouldn't help
        self.edit_count.setText(plural(len(self.store.edits), "edit") if self.store.edits else "")
        self.edit_count.setToolTip(self.edits.saved_note() if self.store.edits else "")
        self.setWindowModified(unsaved)
        self.tensors.refresh_marks()
        self._set_busy()

    # ------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, ev):
        if self.store.busy_reason:
            self.statusBar().showMessage(actions.try_later(self.store.busy_reason), 6000)
        elif ev.mimeData().hasUrls() and any(u.isLocalFile() for u in ev.mimeData().urls()):
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        urls = [u.toLocalFile() for u in ev.mimeData().urls() if u.isLocalFile()]
        if not urls:
            return
        ev.acceptProposedAction()
        p = Path(urls[0])
        if p.suffix.lower() in picture.SUFFIXES or p.suffix.lower() == ".json" and p.name != "config.json":
            QTimer.singleShot(0, lambda: self.load_preset_file(str(p)))  # a preset, or a picture with one inside
        else:
            QTimer.singleShot(0, lambda: self.open_path(str(p)))  # both check again that nothing is running

    # -------------------------------------------------------------------- help
    def _explain(self):
        help_dialogs.explain(self)

    def _shortcuts(self):
        help_dialogs.shortcuts(self, self.commands.shortcuts())

    def _about(self):
        help_dialogs.about(self)

    # ----------------------------------------------------------------- closing
    def closeEvent(self, ev):
        """Edits are in the session file, so there is nothing to ask. A running job has to end first."""
        self._save_ui()
        safe = self.edits.save_session()
        if self.store.busy_reason:
            ev.ignore()
            self._finish_then_close()
        elif safe or self.edits.confirm_discard("Closing WeightPad"):
            self.edits.end_session()
            super().closeEvent(ev)
        else:
            self.stay_open()
            ev.ignore()

    def _finish_then_close(self):
        """Stop what can be stopped. A save always runs to its end: half a model is no use to anyone."""
        self.closing = True
        self.chat.stop()
        for job in Job.running(self.store):
            if job.kind != "save":
                job.cancel()
        text = "Finishing… WeightPad will close by itself"
        self.begin_progress(text)
        self.notify(text, "info", 60000)

    def _close_when_free(self):
        if self.closing and not self.store.busy_reason:
            self.close()

    def stay_open(self):
        """Something needs the user's attention, so the window won't close by itself after all."""
        if self.closing:
            self.closing = False
            self.progress.hide()
            self.toast.hide()


_showing_problem = False


def report_problem(kind, value, tb):
    """Last resort for anything no other code expected: tell the user instead of failing silently."""
    global _showing_problem
    sys.__excepthook__(kind, value, tb)
    app = QApplication.instance()
    if (not issubclass(kind, Exception) or not app or _showing_problem
            or threading.current_thread() is not threading.main_thread()):
        return
    _showing_problem = True
    try:
        show_error(app.activeWindow(), "Something went wrong",
                   "WeightPad ran into a problem it didn't expect. Your edits are still here; save them as a preset to "
                   "be safe, and restart WeightPad if something looks wrong.",
                   "".join(traceback.format_exception(kind, value, tb)))
    finally:
        _showing_problem = False


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("WeightPad")
    app.setApplicationVersion(__version__)
    app.setDesktopFileName("weightpad")  # matches the installed weightpad.desktop
    sys.excepthook = report_problem
    theme.apply(app, system.settings().value("ui/theme", "system"))
    ic = icons.app_icon()
    app.setWindowIcon(ic if not ic.isNull() else QIcon.fromTheme("weightpad"))
    w = MainWindow()
    w.show()
    remember_command(launch_command())
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
