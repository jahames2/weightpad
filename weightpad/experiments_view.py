# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The Experiments tab: a page with one card per experiment, and a page for each of them.

`chat` is a function that returns the chat as {"edited": [messages], "original": [messages]}; with it, the user
can choose to put the chat into a saved report.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, QStandardPaths, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QScrollArea,
                               QStackedWidget, QVBoxLayout, QWidget)

from . import icons, theme
from .actions import try_later
from .blend_view import BlendPage
from .blind_view import BlindPage
from .checks_view import ChecksPage
from .diff import diff_all
from .experiment_page import Problem, button, retint, text_label
from .health_view import HealthPage
from .influence_view import InfluencePage
from .jobs import Job
from .layers_view import LayersPage
from .lease import StoreBusy
from .lens_view import LensPage
from .received_view import ReceivedPage
from .report import save_report
from .scoring import AnalysisError
from .share_view import SharePage
from .sweep_view import SweepPage

CARDS = [
    ("health", "health", "Model health check",
     "Find broken numbers in any model, and see how much its training really changed."),
    ("checks", "checks", "Your own checks",
     "Write questions and what a good reply says, and see which ones your model passes."),
    ("blend", "blend", "Blend two models",
     "Slide between your model and a second one, and see what each mix wins and loses."),
    ("sweep", "chart", "How much can it take?",
     "Make one change stronger step by step and watch when the model starts to struggle."),
    ("layers", "layers", "Which layers matter most?",
     "Skip each layer in turn to find the ones the model can't do without."),
    ("lens", "ladder", "Watch the answer form",
     "See each layer's best guess for the next word, and where your edits or a second model take another path."),
    ("influence", "highlight", "Which words mattered?",
     "See which of your instructions the answer really depended on, and which ones the AI ignored."),
    ("received", "markers", "What the model really receives",
     "See the exact text the AI gets, hidden markers included, and what a wrong format does to its answer."),
    ("blind", "blind", "Blind taste test",
     "Read two replies without names and pick the one from your model."),
    ("share", "picture", "Share as a picture",
     "One answer before and after your edits, as a picture to post. Dropped into WeightPad, it brings the edits along."),
]
REPORT_FILTERS = "Web page (*.html);;Markdown text (*.md)"


class LandingCard(QFrame):
    """An icon, a title, one sentence and a button. A click anywhere on it presses the button."""

    def __init__(self, icon: str, title: str, text: str, action: str):
        super().__init__()
        self.setObjectName("landing")
        self.icon_name = icon
        lay = QHBoxLayout(self)
        lay.setContentsMargins(16, 16, 16, 16)
        lay.setSpacing(16)
        self.picture = QLabel()
        self.picture.setFixedSize(32, 32)
        self.words = QVBoxLayout()
        self.words.setSpacing(4)
        self.status = text_label()
        self.status.hide()
        for w in (text_label(title, "title"), text_label(text, "muted"), self.status):
            self.words.addWidget(w)
        self.button = button(action)
        self.button.setAccessibleName(f"{action}: {title}")
        lay.addWidget(self.picture, 0, Qt.AlignTop)
        lay.addLayout(self.words, 1)
        lay.addWidget(self.button, 0, Qt.AlignVCenter)
        self.setCursor(Qt.PointingHandCursor)
        self.restyle()

    def restyle(self):
        self.picture.setPixmap(icons.icon(self.icon_name, "accent").pixmap(QSize(32, 32)))
        self.setStyleSheet(
            f"QFrame#landing {{ background: {theme.hex_('surface')}; border: 1px solid {theme.hex_('border')};"
            f" border-radius: {theme.RADIUS + 2}px; }}"
            f"QFrame#landing:hover {{ border-color: {theme.hex_('accent')}; }}"
            "QFrame#landing QLabel, QFrame#landing QCheckBox { background: transparent; }")

    def set_status(self, text: str):
        self.status.setText(text)
        self.status.setVisible(bool(text))

    def mousePressEvent(self, event):
        event.accept()  # otherwise the release goes to the widget behind

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self.rect().contains(event.position().toPoint()):
            self.button.click()


class ExperimentsView(QWidget):
    """A view of the centre pane: set_tensor(), refresh() and set_locked() as described in center_tabs.py."""

    edit_requested = Signal(dict)
    open_tensor = Signal(str)
    scores_changed = Signal(object)  # {layer number: how much worse without it, None if broken}
    second_wanted = Signal()       # the user wants to choose a second model
    edits_replaced = Signal()      # rare: a run couldn't put the user's edits back, so every view must refresh

    def __init__(self, store, chat=None, parent=None):
        super().__init__(parent)
        self.store, self._chat = store, chat
        self.locked: str | None = None
        self.job: Job | None = None  # collects what a report needs
        self._report: tuple = ()
        self.pages = {"health": HealthPage(store), "checks": ChecksPage(store), "blend": BlendPage(store),
                      "sweep": SweepPage(store), "layers": LayersPage(store), "lens": LensPage(store),
                      "influence": InfluencePage(store), "received": ReceivedPage(store),
                      "blind": BlindPage(store), "share": SharePage(store)}
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_landing())
        for page in self.pages.values():
            self.stack.addWidget(page)
            page.back.connect(self.show_landing)
            page.edit_requested.connect(self.edit_requested)
            page.open_tensor.connect(self.open_tensor)
            page.edits_replaced.connect(self.edits_replaced)
            page.status_changed.connect(self._update)
        self.pages["blend"].questions = self.pages["checks"].wanted
        self.pages["blend"].questions_wanted.connect(self._open_checks)
        self.pages["blend"].second_wanted.connect(self.second_wanted)
        self.pages["layers"].scores_changed.connect(self.scores_changed)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.stack)
        theme.bus.changed.connect(self._on_theme)
        self._update()

    def _build_landing(self) -> QWidget:
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(12)
        lay.addWidget(text_label("Experiments", "heading"))
        self.lead = text_label("", "muted")
        lay.addWidget(self.lead)
        self.cards = {}
        for key, icon, title, text in CARDS:
            self.cards[key] = LandingCard(icon, title, text, "Open")
            lay.addWidget(self.cards[key])
        self.cards["health"].button.clicked.connect(self._open_health)
        self.cards["checks"].button.clicked.connect(self._open_checks)
        self.cards["blend"].button.clicked.connect(self._open_blend)
        self.cards["sweep"].button.clicked.connect(self._open_sweep)
        self.cards["layers"].button.clicked.connect(self._open_layers)
        self.cards["lens"].button.clicked.connect(self._open_lens)
        self.cards["influence"].button.clicked.connect(self._open_influence)
        self.cards["received"].button.clicked.connect(self._open_received)
        self.cards["blind"].button.clicked.connect(self._open_blind)
        self.cards["share"].button.clicked.connect(self._open_share)

        self.report_card = LandingCard("report", "Save a report",
                                       "One file with your edits, what they changed and the results from this page, to "
                                       "keep, print or share.", "Save…")
        self.with_chat = QCheckBox("Include the chat")
        self.with_chat.setToolTip("Off by default, because a chat can hold private things")
        self.with_chat.setVisible(self._chat is not None)
        self.report_card.words.insertWidget(2, self.with_chat)
        self.report_card.button.clicked.connect(self.save_report)
        lay.addWidget(self.report_card)
        lay.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(inner)
        return scroll

    # --- the contract with the centre pane
    def set_tensor(self, name: str | None):
        for page in self.pages.values():
            page.set_tensor(name)

    def refresh(self):
        for page in self.pages.values():
            page.refresh()
        self._update()

    def set_locked(self, reason: str | None):
        self.locked = reason
        for page in self.pages.values():
            page.set_locked(reason)
        self._update()

    # --- moving around
    def open_experiment(self, key: str):
        """Show the page of "health", "checks", "blend", "sweep" and so on, as in CARDS."""
        if key == "share" and self._chat:
            self.pages[key].suggest([m["content"] for m in self._chat()["edited"] if m["role"] == "user"])
        self.stack.setCurrentWidget(self.pages[key])
        self.pages[key].back_button.setFocus()

    def show_landing(self):
        page = self.stack.currentWidget()
        self.stack.setCurrentIndex(0)
        for key, other in self.pages.items():
            if other is page:
                self.cards[key].button.setFocus()

    def _open_health(self):
        self.open_experiment("health")

    def _open_checks(self):
        self.open_experiment("checks")

    def _open_blend(self):
        self.open_experiment("blend")

    def _open_sweep(self):
        self.open_experiment("sweep")

    def _open_layers(self):
        self.open_experiment("layers")

    def _open_lens(self):
        self.open_experiment("lens")

    def _open_influence(self):
        self.open_experiment("influence")

    def _open_received(self):
        self.open_experiment("received")

    def _open_blind(self):
        self.open_experiment("blind")

    def _open_share(self):
        self.open_experiment("share")

    def _update(self):
        loaded = self.store.loaded
        self.lead.setText("Find out what your model can take. Your own edits always stay exactly as they are."
                          if loaded else "Open a model first. Then you can find out here what it can take. The health "
                          "check also works without one.")
        for key, page in self.pages.items():
            self.cards[key].set_status(page.status())
        reason = self.locked or (None if loaded else "Open a model first")
        self.report_card.button.setEnabled(reason is None and self.job is None)
        self.report_card.button.setToolTip(reason or "")

    def _on_theme(self, _name):
        for c in (*self.cards.values(), self.report_card):
            c.restyle()
        retint(self)

    # --- the report
    def results(self) -> dict:
        """The finished results, in the shape build_report() takes."""
        pages = {key: page for key, page in self.pages.items() if page.result is not None and page.job is None}
        if "blind" in pages and not pages["blind"].finished:
            del pages["blind"]  # would give away the answers
        return {**{key: page.result for key, page in pages.items()},
                "stale": [key for key, page in pages.items() if page.is_stale]}

    def save_report(self):
        """Ask where, measure what the edits changed as a background job, then write the file."""
        if self.job or not self.store.loaded:
            return
        folder = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation) or str(Path.home())
        path, chosen = QFileDialog.getSaveFileName(self, "Save report", str(Path(folder) / "weightpad-report.html"),
                                                   REPORT_FILTERS)
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() not in (".html", ".htm", ".md"):
            path = path.with_name(path.name + (".md" if "*.md" in chosen else ".html"))
            if path.exists() and QMessageBox.question(  # the file window only asked about the name as typed
                    self, "Replace report?", f"“{path.name}” already exists. Replace it?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        store = self.store
        self._report = path, self._chat() if self._chat and self.with_chat.isChecked() else None
        self.job = Job(store, "analysis", "The report is being prepared…",
                       self._measure_changes)
        self.job.done.connect(self._write_report)
        self.job.failed.connect(self._report_failed)
        self.job.stopped.connect(self._report_stopped)
        try:
            self.job.start_job()
        except StoreBusy as ex:
            self.job = None
            self.report_card.set_status(try_later(ex.reason))
            return
        self.report_card.set_status("Preparing the report…")
        self._update()

    def _measure_changes(self, job):
        try:
            return diff_all(self.store, job.report, job.check, self.store.second)
        except AnalysisError as ex:  # the second model can't be read any more
            return Problem(ex.user_message)

    def _write_report(self, changes):
        path, chat = self._report
        self._report_stopped()
        if isinstance(changes, Problem):
            self.report_card.set_status(changes.text)
            return
        try:
            save_report(path, self.store, {**self.results(), "changes": changes}, chat)
        except OSError as ex:
            self.report_card.set_status(f"Couldn't save “{path.name}”: {ex.strerror or ex}. Choose another folder and "
                                        "try again.")
        else:
            self.report_card.set_status(f"Saved as “{path.name}”.")

    def _report_failed(self, message: str, _details: str):
        self._report_stopped()
        self.report_card.set_status(f"The report couldn't be made. ({message}) Try again.")

    def _report_stopped(self):
        self.job, self._report = None, ()
        self.report_card.set_status("")
        self._update()
