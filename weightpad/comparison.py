# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Choosing a second model to compare the open one with, and going back to its own original numbers."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QDialog, QHBoxLayout, QProgressBar, QPushButton, QVBoxLayout

from . import lora, memory, models, reference, system, theme
from .actions import NO_MODEL_TIP, try_later
from .edits import EditError
from .health_view import PlaceBox, models_here
from .jobs import Job
from .lease import StoreBusy
from .models_dialog import make_label, set_role
from .scoring import AnalysisError

HOW_IT_WORKS = ("Both models answer the same questions side by side. What changed, the Map and three of the "
                "experiments then show how they differ. The second one is only read: your edits and both models' files "
                "stay as they are, and Undo still brings back your own model's numbers.")
LORAS = ("A LoRA works too. That is a small add-on that many training programs make instead of a whole model. Choose "
         "its folder, and WeightPad works it into the open model's original numbers while it answers. This is only for "
         "trying it out: a model can't be saved with a LoRA in it.")


class SecondModelDialog(QDialog):
    """Asks for the second model and checks it. After exec() returned Accepted, it is in `found`."""

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store, self.found, self.job = store, None, None
        self.setWindowTitle("Compare with another model")
        self.setModal(True)
        mine = system.last_part(store.model_id or "")
        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 20)
        v.setSpacing(12)
        v.addWidget(make_label(f"Compare {mine} with another model", "heading"))
        v.addWidget(make_label(HOW_IT_WORKS, "muted"))
        v.addWidget(make_label(LORAS, "muted"))
        label = make_label("The other model", "title")
        v.addWidget(label)
        self.place = PlaceBox("The other model", "Choose a model")
        label.setBuddy(self.place.list)
        v.addWidget(self.place)
        self.hint = make_label("", "muted")
        v.addWidget(self.hint)
        self.problem = make_label("", "warning")
        self.problem.hide()
        v.addWidget(self.problem)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setAccessibleName("Checking the model")
        self.bar.hide()
        v.addWidget(self.bar)
        row = QHBoxLayout()
        row.addStretch(1)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.reject)
        self.ok = QPushButton("Compare")
        self.ok.setProperty("role", "primary")
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.start)
        row.addWidget(self.cancel_btn)
        row.addWidget(self.ok)
        v.addLayout(row)
        self.setMinimumWidth(theme.chars(72))
        self._list_models(mine)
        self.place.changed.connect(self._chosen)
        self._chosen()

    def _list_models(self, mine: str):
        """Offer only the models that look as if they fit, and start with the one the open model was made from."""
        others = [(where, name) for where, name in models_here() if where != self.store.model_id]
        fit = [(where, name) for where, name in others if reference.might_fit(self.store, where)]
        addons = [(where, f"{name} (LoRA)") for where, name in models.loras_here() if lora.might_fit(self.store, where)]
        self.place.fill(fit + addons)
        base = reference.trained_from(self.store)
        ids = [where for where, _name in fit]
        if base in ids or len(ids) == 1:
            self.place.choose(base if base in ids else ids[0])
        lines = []
        if base and base in ids:
            lines.append(f"The files of {mine} say that it was made from {base}.")
        elif base:
            lines.append(f"The files of {mine} say that it was made from {base}, which isn't on this computer. The "
                         f"Models window can download it. After that, open {mine} again and come back here.")
        elif not fit and not addons:
            lines.append(f"None of the other models on this computer is built like {mine}. Download the one it was "
                         "trained from in the Models window, or choose a folder.")
        hidden = len(others) - len(fit)
        if fit and hidden:
            lines.append(f"{hidden} other model{'' if hidden == 1 else 's'} on this computer "
                         f"{'is' if hidden == 1 else 'are'} built differently, so "
                         f"{'it isn' if hidden == 1 else 'they aren'}'t in the list.")
        self.hint.setText("\n".join(lines))
        self.hint.setVisible(bool(lines))

    def _chosen(self):
        self._say("")
        self.ok.setEnabled(self.job is None and self.place.value() is not None)
        self.ok.setToolTip("" if self.place.value() else "Choose a model first")

    def _say(self, text: str, role: str = "warning"):
        self.problem.setText(text)
        set_role(self.problem, role)
        self.problem.setVisible(bool(text))
        self._fit()

    def _fit(self):
        """As tall as its words need."""
        self.setMinimumHeight(0)
        self.resize(self.width(), self.layout().totalHeightForWidth(self.width()))

    # --- checking what was chosen
    def start(self):
        where = self.place.value()
        if where is None or self.job is not None:
            return
        explained = []  # those messages are plain sentences already

        def work(job):
            try:
                return reference.examine(self.store, where, job.report, job.check)
            except (AnalysisError, EditError) as ex:
                explained.append(ex.user_message)
                raise

        job = Job(self.store, "analysis", "A second model is being checked", work)
        job.progress.connect(self._progress)
        job.done.connect(self._found)
        job.failed.connect(lambda err, _tb: self._failed(
            explained[0] if explained else f"“{self.place.text()}” couldn't be read. Get a fresh copy of it, or choose "
            f"another model. ({err})"))
        job.stopped.connect(self._stopped)
        try:
            job.start_job()
        except StoreBusy as ex:
            self._say(try_later(ex.reason))
            return
        self.job = job
        self.place.setEnabled(False)
        self.ok.setEnabled(False)
        self.bar.setRange(0, 0)
        self.bar.show()
        self._say("Checking that it fits, and that its numbers are in order…", "muted")

    def _progress(self, done: int, total: int, _text: str):
        self.bar.setRange(0, total)
        self.bar.setValue(done)

    def _ended(self):
        self.job = None
        self.bar.hide()
        self.place.setEnabled(True)
        self.cancel_btn.setEnabled(True)
        memory.trim()

    def _found(self, second):
        cancelled = self.job.cancelled
        self._ended()
        if cancelled:  # as the last step finished
            super().reject()
            return
        self.found = second
        self.accept()

    def _failed(self, why: str):
        self._ended()
        self._chosen()
        self._say(why)

    def _stopped(self):
        self._ended()
        super().reject()

    def reject(self):
        """Cancel, Esc and the window's own button. A check that is running has to end first."""
        if self.job is None:
            super().reject()
        elif not self.job.cancelled:
            self.job.cancel()
            self.cancel_btn.setEnabled(False)
            self._say("Stopping…", "muted")


class ComparisonController(QObject):
    """The second model, as the window sees it."""

    message = Signal(str, str, int)  # text, kind, how long to show it (ms)

    def __init__(self, win, store):
        super().__init__(win)
        self.win, self.store = win, store
        self._shown = None  # the second model that the window shows
        win.chat.stop_comparing.connect(self.stop)

    def why_not(self) -> str | None:
        """Why no second model can be chosen now, or None if one can."""
        return self.store.busy_reason or (NO_MODEL_TIP if not self.store.loaded else
                                          reference.cant_compare(self.store))

    def why_not_stop(self) -> str | None:
        return self.store.busy_reason or (None if self.store.second else "No second model is being compared")

    def choose(self):
        """Ask for a second model, and let both answer from now on."""
        if self.win.blocked():
            return
        dialog = SecondModelDialog(self.store, self.win)
        accepted = dialog.exec() == QDialog.Accepted
        found = dialog.found
        dialog.deleteLater()
        if accepted and found:
            self.compare_with(found)

    def compare_with(self, second):
        self.store.set_second(second)
        self.refresh()
        self.win.chat.compare.setChecked(True)
        if isinstance(second, lora.LoraModel):
            n = len(second.changes)
            self.message.emit(f"Comparing with {second.name}, which changes {n:,} of {len(self.store.params):,} "
                              f"table{'' if n == 1 else 's'}. Ask both something in the chat, or see how they differ "
                              "under What changed and Map.", "success", 7000)
            return
        self.message.emit(f"Comparing with {second.name}. Ask both something in the chat, or see how they differ under "
                          "What changed and Map.", "success", 7000)

    def stop(self):
        """Compare with the open model's own original numbers again, once Compare is switched on."""
        if self.store.second is None or self.win.blocked():
            return
        name = self.store.second.name
        self.store.set_second(None)
        self.refresh()
        self.message.emit(f"No longer comparing with {name}", "info", 3500)

    def refresh(self):
        """Show which model is compared with. It also changes by itself: closing the open model ends it."""
        second = self.store.second
        if second is not self._shown:
            self._shown = second
            self.win.chat.second_changed()
            if second is None:
                self.win.chat.compare.setChecked(False)
            self.win.center.refresh()
        name = second.name.replace("&", "&&") if second else "original"
        self.win.commands.rename(
            "compare", f"Compare with {name}",
            f"Also answer with {second.name}, side by side" if second else
            "Also answer with the untouched model, side by side")
        self.win.commands.refresh()
