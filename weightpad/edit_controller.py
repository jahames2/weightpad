# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Applying, undoing and saving edits, loading presets, and keeping the session.

The session file holds the open model's name, its edits and the chat settings (never what was
said in the chat). It is rewritten shortly after every change and when the window closes, so
closing WeightPad, or a crash, loses nothing: the edits come back once that model is open again.
"""
from __future__ import annotations

import copy
import json
import os
import traceback
from contextlib import contextmanager
from pathlib import Path

from PySide6.QtCore import QLockFile, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from . import models
from .actions import try_later
from .edits_panel import edit_words, plural
from .help_dialogs import give_room
from .jobs import Job
from .lease import StoreBusy
from .model_controller import RecentList
from .model_store import EditError
from .models_dialog import safe_name
from .preset_io import (EXAMPLES_DIR, PictureError, PresetError, _clean, example_presets, make_preset, read_preset,
                        user_preset_dir, write_atomic, write_preset)
from .preset_browser import PresetBrowser
from .tools_panel import ToolsDialog

PRESET_FILTER = "WeightPad preset (*.json)"
LOAD_FILTER = "Presets and pictures (*.json *.png);;All files (*)"
STEPS_SHOWN = 5  # of an experiment in a picture, in the question before it is loaded


@contextmanager
def wait_cursor():
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        yield
    finally:
        QApplication.restoreOverrideCursor()


def say_step(e: dict) -> str:
    """An edit, or a change of the whole list, as one short text."""
    if e.get("op") == "set_edits":
        return e["label"]
    return " · ".join(filter(None, edit_words(e)))


def _switched_on(edits: list[dict]) -> list[dict]:
    """The edits that a preset holds."""
    return [e for e in edits if not e.get("off")]


def session_path() -> Path:
    return user_preset_dir(create=False).parent / "session.json"


class EditController(QObject):
    edits_changed = Signal()
    message = Signal(str, str, int)  # text, kind, how long to show it (ms)
    noted = Signal(str)              # a small confirmation of something the user can see already
    undo_offered = Signal(str)       # a message that comes with an Undo button

    AUTOSAVE_MS = 600

    def __init__(self, win, store):
        super().__init__(win)
        self.win, self.store = win, store
        self._saved: list[dict] = []        # the edits in the preset file that was last saved or loaded
        self._saved_as = ""                 # and that preset's name, if it is known
        self._recent = RecentList(win.settings, "recent/presets")
        self._pending: dict | None = None   # a session from last time whose model isn't open yet
        self._autosave = QTimer(self, singleShot=True, interval=self.AUTOSAVE_MS)
        self._autosave.timeout.connect(self.save_session)
        self._autosave_failed = False
        self._session_lock: QLockFile | None = None
        self._owns_session = False          # decided once, in read_session()
        self._told_damaged = False          # the user knows that some numbers are wrong
        win.chat.settings_changed.connect(self.schedule_save)

    # ---------------------------------------------------------------- helpers
    def _say(self, text, kind="info", ms=3500):
        self.message.emit(text, kind, ms)

    def _changed(self):
        self.edits_changed.emit()
        self.schedule_save()

    def _change(self, title, fn):
        """Run something that changes numbers. Returns (worked, its result); problems are explained here."""
        problem = None
        try:
            with wait_cursor():
                return True, fn()
        except StoreBusy as ex:
            self._say(try_later(ex.reason), "warning")
        except EditError as ex:
            problem = ex.user_message, ""
        except MemoryError:
            problem = ("Your computer ran out of memory, so nothing was changed. Close other programs, or change "
                       "fewer numbers at once.", traceback.format_exc())
        except Exception as ex:  # noqa: BLE001 - a surprise must reach the user, not vanish in a log
            problem = ("Something unexpected went wrong, so nothing was changed. If it happens again, the details "
                       "below help to find out why.", f"{type(ex).__name__}: {ex}\n\n{traceback.format_exc()}")
        finally:
            self._changed()  # after a failure too: always show what is really there
        if self.damaged:
            self.offer_restore(problem and problem[0])
        elif problem:
            self.win.show_error(title, *problem)
        return False, None

    # -------------------------------------------------------- numbers gone wrong
    @property
    def damaged(self) -> tuple:
        """Tensors whose numbers don't match the edit list, because memory ran out in the middle of a change."""
        return getattr(self.store, "damaged", ())

    def check_numbers(self):
        """Something that used the model has ended: say so, once, if it left wrong numbers behind."""
        if self.damaged and not self._told_damaged and not self.store.busy_reason:
            self.offer_restore()

    def offer_restore(self, text: str | None = None):
        """Say that some numbers are wrong, with a button that puts them right. Until then no model can be saved."""
        self._told_damaged = True
        text = text or ("Memory ran out before the last change was finished, so some numbers don't match your edits."
                        "\n\nClose other programs, then restore the numbers. Your list of edits is safe.")
        if self.win.show_problem("Some numbers are wrong", text, "Restore the numbers") and not self.win.blocked():
            self._restore_numbers()

    def _restore_numbers(self):
        explained = []  # an EditError is already a plain sentence

        def work(job):
            try:
                self.store.rebuild(lease=job.lease)
            except EditError as ex:
                explained.append(ex.user_message)
                raise

        def ended(problem=None):
            self.win.end_progress()
            self._told_damaged = False
            self._changed()
            if self.win.closing:
                return  # the session file has the edits; the numbers go with the window
            if self.damaged:
                self.offer_restore(problem)
            elif problem:
                self.win.show_error("Couldn't restore the numbers", problem)
            else:
                self._say("The numbers match your edits again", "success")

        job = Job(self.store, "analysis", "The numbers are being restored", work)
        job.done.connect(lambda _result: ended())
        job.stopped.connect(ended)
        job.failed.connect(lambda err, _tb: ended(explained[0] if explained else (
            f"The numbers couldn't be restored. Close other programs to free some memory, then try again.\n({err})")))
        job.start_job()
        self.win.begin_progress("Restoring the numbers…")

    def _room_for(self, edits) -> bool:
        """Every changed table keeps a copy of its original numbers. Ask first when that won't fit in memory."""
        edits = [e for e in edits if not (isinstance(e, dict) and e.get("off"))]  # those change nothing
        try:
            need = max((self.store.estimate_edit_bytes(e) for e in edits), default=0)
            if len(edits) > 1:  # together they touch more tables than any one of them
                names = {n for e in edits for n in [e.get("tensor"), *e.get("targets", ())] if n in self.store.params}
                need = max(need, self.store.estimate_edit_bytes({"op": "fill", "targets": sorted(names), "value": 0.0}))
        except (ValueError, KeyError, TypeError, AttributeError):
            return True  # malformed: applying it changes nothing and explains the problem
        m = models.meminfo()
        if not m or need <= m[1] * 0.9:
            return True
        return QMessageBox.warning(
            self.win, "Not enough memory",
            f"This needs about {models.gb(need)} of memory to keep a copy of the original numbers, but only about "
            f"{models.gb(m[1])} is free right now.\n\nDoing it anyway could freeze your computer or make it close "
            "WeightPad. Close other programs first, or change fewer numbers.\n\nDo it anyway?",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No) == QMessageBox.Yes

    # ------------------------------------------------------------------ edits
    def apply_edit(self, e) -> bool:
        if self.win.blocked() or not self.store.loaded or not self._room_for([e]):
            return False
        ok, _ = self._change("Couldn't make this edit", lambda: self.store.push(e))
        if ok:
            self._say(say_step(e))
        return ok

    def apply_edits(self, edits, label) -> bool:
        """Add several edits as one step that a single Undo takes back."""
        if self.win.blocked() or not self.store.loaded or not self._room_for(edits):
            return False
        ok, _ = self._change("Couldn't make these edits",
                             lambda: self.store.set_edits([*self.store.edits, *edits], label=label))
        if ok:
            self._say(label)
        return ok

    def change_list(self, edits, label, offer_undo=False) -> bool:
        """The Edits panel switched, moved or deleted edits: make its new list real, as one step."""
        if self.win.blocked() or not self.store.loaded or not self._room_for(edits):
            return False
        ok, _ = self._change("Couldn't change the edits", lambda: self.store.set_edits(edits, label=label))
        if ok:
            (self.undo_offered if offer_undo else self.noted).emit(label[:1].upper() + label[1:])
        return ok

    def undo(self):
        self._step("Couldn't undo", self.store.undo, "Undid: ", "Nothing to undo")

    def redo(self):
        self._step("Couldn't redo", self.store.redo, "Redid: ", "Nothing to redo")

    def _step(self, title, fn, prefix, nothing):
        if self.win.blocked():
            return
        ok, e = self._change(title, fn)
        if ok:
            self._say(prefix + say_step(e) if e else nothing)

    def revert_tensor(self):
        name = self.win.current_tensor
        if not name:
            self._say("Open a tensor first", "warning")
        elif not self.store.is_changed(name):
            self._say("This tensor has its original numbers")
        else:
            self.apply_edit({"op": "restore", "targets": [name]})

    def revert_all(self):
        if self.win.blocked() or not self.store.edits:
            return
        ok, _ = self._change("Couldn't revert the edits", self.store.revert_all)
        if ok:
            self._say("All numbers are back to the original model. Undo brings your edits back.", "success", 5000)

    def open_tools(self):
        if self.win.blocked() or not self.store.loaded:
            return
        try:
            d = ToolsDialog(self.store, self.win.current_tensor, self.win)
        except Exception as ex:  # noqa: BLE001 - unusual kinds of model
            self.win.show_error("Bulk tools can't be used", "Bulk tools don't work with this kind of model yet. You "
                                "can still edit cells in the table and right-click tensors in the list.",
                                f"{type(ex).__name__}: {ex}\n\n{traceback.format_exc()}")
            return
        if d.exec() and d.result_edit:
            self.apply_edit(d.result_edit)

    # ------------------------------------------------------- saved or unsaved
    @property
    def unsaved(self) -> bool:
        """There are edits that the last saved or loaded preset file doesn't hold. Saving leaves out those that are
        switched off, so a list with such edits stays unsaved."""
        return bool(self.store.edits) and self.store.edits != self._saved

    @property
    def _off(self) -> int:
        return len(self.store.edits) - len(_switched_on(self.store.edits))

    @property
    def only_off_unsaved(self) -> bool:
        """Saving a preset now would keep nothing more: what isn't saved is switched off."""
        return self.unsaved and _switched_on(self.store.edits) in ([], self._saved)

    def saved_note(self) -> str:
        """Whether a preset holds these edits, in a few words."""
        if self.unsaved and not (self.only_off_unsaved and self._saved):
            return "Not saved yet"
        note = f"Saved as “{self._saved_as}”" if self._saved_as else "Saved as a preset"
        return f"{note}, without the {self._off} switched off" if self.unsaved else note

    def mark_saved(self, name: str):
        """write_preset() has just written these edits, all but those that are switched off, to a file called `name`."""
        self._saved, self._saved_as = copy.deepcopy(_switched_on(self.store.edits)), name
        self._changed()

    def forget(self):
        """Another model (or none) is open now."""
        self._saved, self._saved_as = [], ""

    def confirm_discard(self, what="Opening another model") -> bool:
        """Ask before throwing unsaved edits away; offers to save them as a preset first."""
        if not self.unsaved:
            return True
        off, can_save = self._off, not self.only_off_unsaved
        are, them = ("is", "it") if off == 1 else ("are", "them")
        if can_save:
            text = f"{what} discards your {plural(len(self.store.edits), 'edit')}. Save them as a preset first?"
            if off:
                text += (f"\n\nA preset leaves out the {off:,} that {are} switched off. To keep {them} too, choose "
                         f"Cancel and switch {them} on first.")
        else:
            text = f"{what} discards the {plural(off, 'edit')} that {are} switched off."
            if self._saved:
                where = f"the preset “{self._saved_as}”" if self._saved_as else "a preset"
                text += f" The others are saved as {where}."
            text += (f"\n\nPresets leave out edits that are switched off. To keep {them}, choose Cancel, switch {them} "
                     "on and save a preset.")
        box = QMessageBox(QMessageBox.Question, "Unsaved edits", text, parent=self.win)
        save = box.addButton("Save preset…", QMessageBox.AcceptRole) if can_save else None
        discard = box.addButton("Discard edits", QMessageBox.DestructiveRole)
        cancel = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(save or cancel)
        give_room(box)
        box.exec()
        if save and box.clickedButton() is save:
            return self.save_preset()
        return box.clickedButton() is discard

    # ---------------------------------------------------------------- presets
    def save_preset(self) -> bool:
        """Ask where, then save. False when nothing was saved."""
        if self.win.blocked() or not self.store.loaded:
            return False
        path, _ = QFileDialog.getSaveFileName(self.win, "Save preset",
                                              str(user_preset_dir(create=False) / "my-preset.json"), PRESET_FILTER)
        if not path:
            return False
        path = Path(path)
        if path.suffix != ".json":
            path = path.with_name(path.name + ".json")
            if path.exists() and QMessageBox.question(  # the file window only asked about the name as typed
                    self.win, "Replace preset?", f"“{path.name}” already exists. Replace it?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return False
        data = make_preset(self.store.model_id, self.store.edits, self.win.chat.settings())
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            write_preset(path, data)
        except (OSError, ValueError) as ex:
            self.win.show_error("Couldn't save preset", f"“{path.name}” couldn't be written there. Check that the disk "
                                "isn't full and that you can write to that folder, or choose another place.", str(ex))
            return False
        self._recent.add(str(path.absolute()))
        self.mark_saved(path.stem)
        text = f"Saved preset {path.name} ({plural(len(self._saved), 'edit')}"
        self._say(text + (f", without the {self._off:,} switched off)" if self._off else ")"), "success")
        return True

    def load_preset(self):
        if self.win.blocked():
            return
        path, _ = QFileDialog.getOpenFileName(self.win, "Load preset", str(user_preset_dir(create=False)),
                                              LOAD_FILTER)
        if path:
            self.load_preset_file(path)

    def fill_examples_menu(self):
        menu, busy = self.win.examples_menu, self.store.busy_reason
        menu.clear()
        menu.addAction(self.win.a_presets)
        menu.addSeparator()
        examples = example_presets()
        # those for the open model, if there are any; the others are in the preset window
        examples = [e for e in examples if e[1].get("model") == self.store.model_id] or examples
        if not examples:
            menu.addAction("(none bundled)").setEnabled(False)
        for path, data in examples:
            a = menu.addAction(data.get("name", path.stem))
            a.setToolTip(busy or data.get("description", ""))
            a.setStatusTip(data.get("description", ""))
            a.triggered.connect(lambda _=False, p=path: self.load_preset_file(p))
            a.setEnabled(not busy)

    def browse_presets(self):
        """Every example and saved preset in one window, with what was measured."""
        if self.win.blocked():
            return
        dlg = PresetBrowser(self.store, self.win)
        # after the window has closed, so that a question about unsaved edits isn't asked on top of it
        dlg.preset_chosen.connect(lambda p, sure: QTimer.singleShot(0, lambda: self.load_preset_file(p, sure=sure)))
        dlg.exec()
        dlg.deleteLater()

    def recent_presets(self) -> list[Path]:
        """Presets saved or loaded lately that still exist, newest first."""
        return [Path(p) for p in self._recent.existing(os.path.isfile)]

    def fill_recent_menu(self):
        menu, busy = self.win.recent_presets_menu, self.store.busy_reason
        menu.clear()
        for path in self.recent_presets():
            a = menu.addAction(path.stem.replace("&", "&&"), lambda p=path: self.load_preset_file(p))
            a.setToolTip(busy or str(path))
            a.setEnabled(not busy)
        if menu.isEmpty():
            menu.addAction("Presets you save or load are listed here").setEnabled(False)

    def load_preset_file(self, path, sure=False, then=None, keep_chat=False):
        """Read a preset and apply it, opening its model first if needed. `sure`: the user already agreed to that.
        `then` is called once it is applied. `keep_chat`: leave out the preset's chat settings."""
        if self.win.blocked():
            return
        try:
            data = read_preset(path)
        except PictureError as ex:
            self.win.show_error("No experiment to load", str(ex))
            return
        except PresetError as ex:
            self.win.show_error("Bad preset", "This file isn't a preset WeightPad can read. Presets are the .json "
                                "files made by File → Save preset.", str(ex))
            return
        shared = data.pop("from_picture", False)
        if shared and not self._wants_picture(data):
            return
        sure = sure or shared
        label = data.get("name") or os.path.basename(str(path))
        if Path(path).parent != EXAMPLES_DIR:  # those have their own menu
            self._recent.add(os.path.abspath(path))

        def apply():
            chat = None if keep_chat else data.get("chat", {})
            if not self.apply_preset(data["edits"], chat, label, data.get("description")):
                self.restore_session(quiet=True)  # the reason why the preset wasn't applied stays in sight
            elif then:
                then()

        model = data.get("model") or self.store.model_id
        if not model:
            self._say("Open a model first, then load this preset", "warning", 5000)
        elif model == self.store.model_id:
            apply()
        else:
            name = self.win.models.display_name(model)
            instead = " instead" if self.store.loaded else ""
            text = f"This preset was made for {name}.\nOpen that model{instead} and apply the preset?"
            if sure or QMessageBox.question(self.win, "Open the preset's model?", text,
                                            QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes) == QMessageBox.Yes:
                self.win.open_model(model, then=apply)

    def _wants_picture(self, data) -> bool:
        """Say what is inside a picture before any of it is used: it can come from a stranger."""
        edits, model, here = data["edits"], data.get("model"), self.store.model_id
        steps = []
        for e in edits[:STEPS_SHOWN]:  # what each one does, not what its maker calls it
            what, where = edit_words({k: v for k, v in e.items() if k != "label"})
            steps.append("•  " + _clean(f"{what}, {where}" if where else what, 120))
        if len(edits) > STEPS_SHOWN:
            steps.append(f"•  and {len(edits) - STEPS_SHOWN:,} more")
        parts = [f"This picture holds {plural(len(edits), 'edit')}:\n" + "\n".join(steps) if edits else
                 "This picture holds no edits, only chat settings."]
        if data.get("description"):
            parts.append(f"Its maker says: {data['description']}")
        button = "Load it"
        if model and model != here:
            text = f"It was made for the model {model}, which will be opened"
            if not self.win.models.available(model):
                text, button = f"{text}. It isn't on this computer yet, so it is downloaded from Hugging Face first", \
                    "Download and load"
            parts.append(f"{text}.")
        elif self.store.edits:
            parts.append("It takes the place of your own edits. Undo brings them back.")
        instructions = data.get("chat", {}).get("instructions", "")
        parts.append("Your chat settings will change to those in the picture." + (
            f" The model will be told: “{_clean(instructions, 300)}”" if instructions.strip() else ""))
        box = QMessageBox(QMessageBox.Question, "Load this experiment?", "\n\n".join(parts), parent=self.win)
        box.setTextFormat(Qt.PlainText)
        load = box.addButton(button, QMessageBox.AcceptRole)
        box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(load)
        give_room(box)
        box.exec()
        return box.clickedButton() is load

    def apply_preset(self, edits, chat_settings, label, description=None) -> bool:
        """Replace the edits with a preset's, as one step that Undo takes back."""
        if self.win.blocked() or not self.store.loaded:
            return False
        fitting = self._count_fitting(edits)
        if edits and not fitting:
            self._say(f"Nothing was changed: none of the tensors in “{label}” exist in this model", "warning", 8000)
            return False
        if not self._room_for(edits):
            return False
        ok, warnings = self._replace_edits(f"Couldn't load “{label}”", edits, f"loaded preset {label}", name=label)
        if not ok:
            return False
        text, kind = f"Loaded preset {label} ({plural(len(edits), 'edit')})", "success"
        if fitting < len(edits):
            n = len(edits) - fitting
            text, kind = (f"Loaded {fitting} of {plural(len(edits), 'edit')} from {label}; {n} "
                          f"{'is for a tensor' if n == 1 else 'are for tensors'} this model doesn't have"), "warning"
        elif warnings:
            text, kind = f"{text}, but not all of it fits this model. {warnings[0]}", "warning"
            if len(warnings) > 1:
                text += f" (and {len(warnings) - 1} more)"
        elif description:
            text += f" — {description}"
        if chat_settings is not None and not self._apply_chat(chat_settings):
            text, kind = text + ". Its chat settings can't be read and were left out", "warning"
        try:
            kept = self._keep_pending()
        except (OSError, TypeError, ValueError):
            kept = ""  # they are still in the session file; save_session() tries again, and says so if it can't
        if kept:
            text = f"{text.rstrip('.')}. {kept}"
        self._say(text, kind, 6000 if kind == "success" and not kept else 10000)
        return True

    def _replace_edits(self, title, edits, label, saved=True, name=""):
        """Swap the whole edit list; `saved` says whether a preset file, called `name`, holds the new one."""
        def swap():
            warnings = self.store.set_edits(edits, label=label)
            self._saved, self._saved_as = (copy.deepcopy(self.store.edits), name) if saved else ([], "")
            return warnings

        return self._change(title, swap)

    def _count_fitting(self, edits) -> int:
        """How many edits touch at least one tensor of this model (malformed ones count: they get an error)."""
        n = 0
        for e in edits:
            names = None if not isinstance(e, dict) else [e["tensor"]] if "tensor" in e else e.get("targets")
            n += not isinstance(names, (list, tuple)) or any(isinstance(x, str) and x in self.store.params
                                                             for x in names)
        return n

    def _apply_chat(self, settings) -> bool:
        try:
            self.win.chat.apply_settings(settings)
            return True
        except (AttributeError, TypeError, ValueError, OverflowError):
            return False

    # ---------------------------------------------------------------- session
    def schedule_save(self, *_):
        self._autosave.start()

    def stop(self):
        self._autosave.stop()

    def end_session(self):
        self.stop()
        if self._session_lock:
            self._session_lock.unlock()
            self._session_lock = None
        self._owns_session = False

    def _claim_session(self) -> bool:
        """Only one WeightPad at a time keeps the session file: the one that finds it free when it starts. Another one
        never touches it, not even later, when the file holds the edits of the first; it asks about its own instead."""
        path = session_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            return True  # writing will fail as well, and that is explained there
        self._session_lock = QLockFile(str(path.with_name("session.lock")))
        self._session_lock.setStaleLockTime(0)  # a lock is only stale when its program is gone
        return self._session_lock.tryLock(0) or self._session_lock.error() != QLockFile.LockFailedError

    def read_session(self):
        """At the start: pick up what was open last time. Never raises: a bad file is set aside."""
        path = session_path()
        self._owns_session = self._claim_session()
        if not self._owns_session or not path.exists():
            return
        try:
            data = read_preset(path)
            if not isinstance(data.get("model"), str):
                raise ValueError("no model name")
            self._pending = data
        except Exception:  # noqa: BLE001 - whatever is in there, WeightPad must start
            kept, n = path.with_name("session-damaged.json"), 1
            while os.path.lexists(kept):  # an earlier one may be all that is left of someone's edits
                n += 1
                kept = path.with_name(f"session-damaged-{n}.json")
            try:
                os.replace(path, kept)
            except OSError:
                kept = path
            self._say("Your edits from last time couldn't be read, so they weren't restored. "
                      f"The file is kept as {kept}", "warning", 10000)

    def waiting_note(self, model_id=None) -> str:
        """What happens to edits from last time whose model isn't open; "" when there are none (for that model)."""
        p = self._pending
        if not p or not p["edits"] or model_id not in (None, p["model"]):
            return ""
        n = len(p["edits"])
        return (f"Your {plural(n, 'edit')} for {self.win.models.display_name(p['model'])} "
                f"{'is' if n == 1 else 'are'} kept and will come back when you open that model again.")

    def restore_session(self, quiet=False) -> bool:
        """Put back last time's edits if they belong to the model that was just opened."""
        p = self._pending
        if not p or p["model"] != self.store.model_id:
            note = self.waiting_note()
            if note and not quiet:
                self._say(note, "info", 8000)
            return False
        self._apply_chat(p.get("chat", {}))
        if not p["edits"]:
            self._pending = None
            return False
        ok = warnings = None
        if self._room_for(p["edits"]):
            ok, warnings = self._replace_edits("Couldn't restore your edits", p["edits"],
                                               "restored your edits from last time", saved=not p.get("unsaved", True))
        if not ok:
            self._say(self.waiting_note(), "warning", 10000)  # the session file is only replaced by newer edits
            return False
        self._pending = None
        if quiet:
            return True
        text = f"Restored your {plural(len(self.store.edits), 'edit')} from last time"
        self.undo_offered.emit(text + (f". {warnings[0]}" if warnings else ""))
        return True

    def _keep_pending(self) -> str:
        """The session file is needed for something else now: keep last time's edits as an ordinary preset.
        Returns a sentence about it, or "" when there was nothing to keep."""
        p, note = self._pending, ""
        if p and p["edits"] and p.get("unsaved", True):
            name = self.win.models.display_name(p["model"])
            folder, stem, n = user_preset_dir(create=False), f"unsaved-edits-{safe_name(name)}", 1
            while (path := folder / f"{stem}{f'-{n}' if n > 1 else ''}.json").exists():
                n += 1
            folder.mkdir(parents=True, exist_ok=True)
            # not write_preset(), which leaves out the edits that are switched off
            write_atomic(path, json.dumps(make_preset(p["model"], p["edits"], p.get("chat", {})), indent=1))
            note = f"Your earlier edits for {name} are kept as the preset {path.name}"
        self._pending = None
        return note

    def save_session(self) -> bool:
        """Write the session file now. False if it couldn't be written."""
        self.stop()
        if not self._owns_session:
            return not self.unsaved
        path = session_path()
        try:
            if self._pending:
                if not self.store.edits:
                    return True  # the file still waits for its model, and there is nothing new to keep
                note = self._keep_pending()
                if note:
                    self._say(note, "info", 8000)
            if self.store.loaded:
                data = make_preset(self.store.model_id, self.store.edits, self.win.chat.settings())
                data["unsaved"] = self.unsaved
                path.parent.mkdir(parents=True, exist_ok=True)
                write_atomic(path, json.dumps(data))
            else:
                path.unlink(missing_ok=True)
            self._autosave_failed = False
            return True
        except (OSError, TypeError, ValueError):
            if not self._autosave_failed:
                self._say("Your edits can't be saved automatically right now. Is the disk full? Save them as a preset "
                          "to be safe.", "warning", 8000)
            self._autosave_failed = True
            return False
