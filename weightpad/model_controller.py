# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Opening, saving and closing models, in the background and one at a time."""
from __future__ import annotations

import gc
import html
import os
from pathlib import Path

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

from . import gguf_export, health, memory, models, saving
from .actions import try_later
from .help_dialogs import give_room
from .jobs import Job
from .lease import StoreBusy
from .model_store import LoadError, ModelStore
from .models_dialog import (MODEL_FILE_FILTER, ModelsDialog, SaveModelDialog, copy_text, how_to_use,
                            remember_recent, show_in_folder)


def _fingerprint(path: Path):
    """Changes when a file or folder is replaced; None when there is nothing there."""
    try:
        st = path.stat()
    except OSError:
        return None
    return st.st_ino, st.st_mtime_ns


class RecentList:
    """The last few things opened, newest first, kept in the settings."""

    KEEP = 8

    def __init__(self, settings, key: str):
        self.settings, self.key = settings, key

    def all(self) -> list[str]:
        saved = self.settings.value(self.key, []) or []
        return [saved] if isinstance(saved, str) else [str(x) for x in saved]  # a list of one comes back as text

    def add(self, item: str):
        self.settings.setValue(self.key, [item, *(x for x in self.all() if x != item)][:self.KEEP])

    def existing(self, exists) -> list[str]:
        """Those that are still there; the others are dropped for good."""
        saved = self.all()
        there = [x for x in saved if exists(x)]
        if there != saved:
            self.settings.setValue(self.key, there)
        return there


class ModelController(QObject):
    message = Signal(str, str, int)  # text, kind, how long to show it (ms)

    def __init__(self, win, store):
        super().__init__(win)
        self.win, self.store = win, store
        self.loader: Job | None = None    # the running load, if any
        self.exporter: Job | None = None  # the running save, if any
        self.broken = ""  # what is wrong with the numbers the open model came with
        self.models_dialog = None
        self.quiet_save = False  # tests and scripts: no "Model saved" dialog
        self._recent = RecentList(win.settings, "recent/models")

    def _say(self, text, kind="info", ms=3500):
        self.message.emit(text, kind, ms)

    # ----------------------------------------------------------------- loading
    def open_models(self, tab="recommended", auto=None, then=None):
        """The Models window: recommended models, models on this computer, and adding your own.

        `auto` starts a download straight away; `then` runs once that model has been downloaded and opened.
        """
        if self.win.blocked():
            return
        dlg = ModelsDialog(self.win, self.store.model_id, tab, auto)

        def chosen(model_id, params):
            wanted = then if model_id == auto else None
            QTimer.singleShot(0, lambda: self.open_model(model_id, then=wanted, params=params))

        dlg.open_requested.connect(chosen)
        self.models_dialog = dlg
        dlg.exec()
        self.models_dialog = None
        dlg.deleteLater()

    def ask_model_file(self):
        if self.win.blocked():
            return
        f, _ = QFileDialog.getOpenFileName(self.win, "Open a model file", "", MODEL_FILE_FILTER)
        if f:
            self.open_path(f)

    def ask_model_folder(self):
        if self.win.blocked():
            return
        d = QFileDialog.getExistingDirectory(self.win, "Open model folder (with config.json + .safetensors)")
        if d:
            self.open_path(d)

    def open_path(self, path):
        if self.win.blocked():
            return
        try:
            src = models.local_source(path)
        except models.SourceError as ex:
            self.win.show_error("Can't open this model", str(ex))
            return
        self.open_model(src.model_id)

    @staticmethod
    def display_name(model_id) -> str:
        try:
            return models.parse(model_id).display_name
        except models.SourceError:
            return model_id

    @staticmethod
    def available(model_id) -> bool:
        try:
            return models.is_downloaded(models.parse(model_id))
        except Exception:  # noqa: BLE001 - unknown or broken id: just don't auto-open it
            return False

    def recent(self) -> list[tuple[str, str]]:
        """(model id, name) of the models opened lately, without the one that is open now."""
        return [(m, self.display_name(m)) for m in self._recent.existing(self.available) if m != self.store.model_id]

    def fill_recent_menu(self):
        menu, busy = self.win.recent_models_menu, self.store.busy_reason
        menu.clear()
        for model_id, name in self.recent():
            a = menu.addAction(name.replace("&", "&&"), lambda m=model_id: self.open_model(m))
            a.setToolTip(busy or model_id)
            a.setEnabled(not busy)
        if menu.isEmpty():
            menu.addAction("Models you open are listed here").setEnabled(False)

    def _memory_ok(self, model_id, params) -> bool:
        """Warn (and let the user back out) before a model that probably doesn't fit in memory."""
        params = params or models.estimate_params(model_id)
        m = models.meminfo()
        if not params or not m:
            return True
        need = models.ram_needed(params)
        free = m[1] + (self.store.size_bytes() if self.store.loaded else 0)
        if need <= free * 0.9:
            return True
        return QMessageBox.warning(
            self.win, "Not enough memory",
            f"{self.display_name(model_id)} needs about {models.gb(need)} of memory, but only about "
            f"{models.gb(free)} is free right now.\n\nOpening it could make your computer freeze. Close other "
            "programs first, or choose a smaller model.\n\nOpen it anyway?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    def open_model(self, model_id, then=None, confirm=True, params=None):
        """Open a model in the background; `then` is called once it is open."""
        if self.win.blocked():
            return
        try:
            src = models.parse(model_id)
        except models.SourceError as ex:
            self.win.show_error("Can't open this model", self._with_note(str(ex), model_id))
            return
        if src.is_local and not os.path.exists(src.ref):
            text = f"“{src.ref}” isn't there any more. It may have been moved or deleted."
            self.win.show_error("Can't open this model", self._with_note(text, model_id))
            return
        if not src.is_local and not models.is_downloaded(src):
            # Download through the Models window, which shows progress and can be cancelled.
            self.open_models("add", auto=src.model_id, then=then)
            return
        if confirm and not self.win.edits.confirm_discard():
            return
        if not self._memory_ok(model_id, params):
            return
        params = params or models.estimate_params(model_id)
        m = models.meminfo()
        if self.store.loaded and (not params or not m or models.ram_needed(params) * 1.2 > m[1]):
            self._unload()  # not enough room for both: free the old model first

        explained = []  # a LoadError is already a plain sentence
        broken = []     # tables whose numbers were NaN or infinity before anyone touched them

        def work(job):
            """Loads into a fresh store, so a cancelled load never touches the model in use."""
            s = ModelStore()
            try:
                s.load(model_id)
            except LoadError as ex:
                explained.append(str(ex))
                raise
            job.check()
            broken.extend(health.broken_tables(s, job.check))
            return s

        job = Job(self.store, "load", "A model is being opened", work)
        job.done.connect(lambda s: self._loaded(job, model_id, s, then, broken))
        job.failed.connect(lambda err, tb: self._load_failed(
            job, model_id, explained[0] if explained else models.friendly_error(err, model_id), err, tb))
        job.stopped.connect(self._load_stopped)
        self.loader = job
        if not self._start(job):
            self.loader = None
            return
        self.win.tensors.show_opening(src.display_name)
        # a .gguf is unpacked number by number, which takes about ten times as long as reading a folder
        slow = ". This can take a minute" if src.kind in ("gguf_file", "hub_gguf") else ""
        if slow:
            self.win.tensors.model_info.setText("This can take a minute…")
        self.win.begin_progress(f"Opening {src.display_name}{slow}", can_cancel=True)

    def _start(self, job) -> bool:
        try:
            job.start_job()
            return True
        except StoreBusy as ex:
            self._say(try_later(ex.reason), "warning")
            return False

    def _with_note(self, text, model_id) -> str:
        note = self.win.edits.waiting_note(model_id)
        return f"{text}\n\n{note}" if note else text

    def _unload(self):
        self.store.unload()
        self.broken = ""
        self.win.chat.clear()
        self.win.edits.forget()
        self.win.tensors.clear()
        self.win.center.set_tensor(None)
        gc.collect()
        self.win.model_changed()

    def close_model(self):
        if self.win.blocked() or not self.store.loaded:
            return
        if not self.win.edits.confirm_discard("Closing the model"):
            return
        self._unload()
        self._say("Model closed and its memory freed")

    def cancel_load(self):
        if self.loader and not self.loader.cancelled:
            self.loader.cancel()
            self.win.begin_progress("Cancelling… (finishing the current step)")

    def _load_ended(self):
        self.loader = None
        self.win.end_progress()
        memory.trim()

    def _load_stopped(self):
        self._load_ended()
        self.win.model_changed()
        self._say("Model load cancelled")

    def _load_failed(self, job, model_id, why, err, tb):
        if job.cancelled:
            self._load_stopped()
            return
        self._load_ended()
        self.win.model_changed()
        self.win.show_error("Couldn't open model", self._with_note(why, model_id), f"{err}\n\n{tb}")

    def _loaded(self, job, model_id, new_store, then, broken=()):
        if job.cancelled:  # Cancel was pressed as the last step finished
            self._load_stopped()
            return
        self._load_ended()
        if self.store.loaded:
            self._unload()
        self.store.attach(new_store.model, new_store.tokenizer, new_store.model_id)
        self.win.settings.setValue("last_model", model_id)
        remember_recent(model_id)
        self._recent.add(model_id)
        self.win.edits.forget()
        self.win.tensors.clear()
        self.win.center.set_tensor(None)
        self.win.tensors.fill()
        self.win.chat.clear()
        self.win.model_changed()
        if broken:
            self.broken = health.damage(broken, len(self.store.params), self.store.total_numbers())
            self._say("Model loaded, but some of its numbers are broken", "warning")
            # later, because whoever asked for the model shouldn't have to wait until the window is closed
            QTimer.singleShot(0, lambda: self._tell_broken(new_store.model))
        else:
            self._say("Model loaded — say hi in the chat, or open a tensor", "success")
        if then:
            then()  # a preset: it looks after the edits from last time itself, so they don't come back to be replaced
        else:
            self.win.edits.restore_session()

    def _tell_broken(self, model):
        """A model can hold NaN from the start and still open. Unexplained, that would look like WeightPad's fault."""
        if self.store.model is not model or self.win.closing:
            return
        name = self.display_name(self.store.model_id)
        text = (f"“{name}” is open, but it came with broken numbers. {self.broken}\n\nNothing you did caused this. "
                "Such a model often writes nonsense or nothing at all. If its download may have gone wrong, remove it "
                "and download it again. Otherwise it was published or saved like this, and you need another copy or "
                "another model.")
        if self.win.show_problem("This model is broken", text, "Show the health check") and self.store.model is model:
            self.win.check_health()

    # ------------------------------------------------------------------ export
    def _numbers_wrong(self) -> bool:
        """After an edit that failed halfway, a saved model would hold wrong numbers. Offers to put them right."""
        edits = self.win.edits
        if edits.damaged:
            edits.offer_restore("Some numbers don't match your edits, because memory ran out in mid-change. "
                                "A saved model would hold those wrong numbers.\n\nRestore the numbers first, then save "
                                "the model.")
            return True
        return False

    def export_model(self):
        if self.win.blocked() or not self.store.loaded or self._numbers_wrong():
            return
        dlg = SaveModelDialog(self.store, self.win, self.win.settings.value("models/save_dir") or None)
        if dlg.exec() != QDialog.Accepted:
            return
        self.win.settings.setValue("models/save_dir", str(dlg.folder))
        self.save_model(str(dlg.target), dlg.fmt, dlg.full_precision)

    def save_model(self, path, fmt="folder", full_precision=False, replace=True):
        """Save the edited model in the background: fmt is 'gguf' (one file) or 'folder'."""
        if self.win.blocked() or not self.store.loaded or self._numbers_wrong():
            return
        target = Path(path)
        problem = (gguf_export.unsupported_reason(self.store) if fmt == "gguf" else None) or \
            saving.replace_problem(target, fmt)
        if problem:
            self.win.show_error("Can't save there", problem)
            return

        explained = []  # save_folder knows exactly what is on the disk after a failure, and says so

        def work(job):
            try:
                if fmt == "gguf":
                    gguf_export.export_gguf(self.store, path, full_precision, replace=replace)
                    return None
                return saving.save_folder(self.store, target, lease=job.lease, replace=replace)
            except saving.SaveError as ex:
                explained.append(ex.user_message)
                raise

        before = _fingerprint(target)
        job = Job(self.store, "save", "The model is being saved", work)
        job.done.connect(lambda leftover: self._saved(target, fmt, leftover))
        job.failed.connect(lambda err, tb: self._save_failed(
            explained[0] if explained else self._what_is_there(target, before), err, tb))
        self.exporter = job
        if not self._start(job):
            self.exporter = None
            return
        self.win.begin_progress(f"Saving {target.name}…")  # no Cancel: a half-written model would be broken

    def _save_ended(self):
        self.exporter = None
        self.win.end_progress()
        memory.trim()

    @staticmethod
    def _what_is_there(target, before) -> str:
        """After a failed save: what the user will find at `target`, compared with before."""
        now = _fingerprint(target)
        if now is None:
            what = f"“{target.name}” couldn't be saved."
        elif now == before:
            what = f"The model couldn't be saved. “{target.name}”, which was already there, hasn't been changed."
        else:
            what = f"The model couldn't be saved completely, so don't use “{target.name}” as it is."
        return (f"{what}\n\nCheck that the disk has enough free space and that you can write to that folder, then try "
                "again or choose another place.")

    def _save_failed(self, what, err, tb):
        self._save_ended()
        self.win.stay_open()  # a close that was waiting for this save must not hide the problem
        self.win.show_error("Saving failed", f"{what}\n\nYour edits are still open here.", f"{err}\n\n{tb}")

    def _saved(self, p, fmt, leftover=None):
        self._save_ended()
        size = p.stat().st_size if p.is_file() else models.dir_size(p)
        self._say(f"Saved {p.name} ({models.gb(size)})", "success", 5000)
        if leftover:
            self.win.stay_open()  # nobody would see this otherwise
            self.win.show_error("Saved, but the older copy is still there", f"“{p.name}” was saved. The older copy "
                                "couldn't be deleted. It takes up disk space, so you may want to delete it "
                                f"yourself:\n\n{leftover}")
        if self.quiet_save or self.win.closing:
            return
        box = QMessageBox(QMessageBox.Information, "Model saved",
                          f"<p>Saved <b>{html.escape(p.name)}</b> ({models.gb(size)}) in<br>"
                          f"{html.escape(str(p.parent))}</p>" + how_to_use(p, fmt),
                          parent=self.win)
        show = box.addButton("Show in folder", QMessageBox.ActionRole)
        cp = box.addButton("Copy path", QMessageBox.ActionRole)
        box.addButton(QMessageBox.Ok)
        give_room(box)
        box.exec()
        if box.clickedButton() is show:
            show_in_folder(str(p))
        elif box.clickedButton() is cp:
            copy_text(str(p))
