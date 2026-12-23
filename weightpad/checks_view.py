# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "Your own checks": a list of questions with a rule for each reply, and which of them the model passes.

The list is kept in the user's data folder, so it is there again at the next start. “Save as…” makes a copy of it, for
other people or for the command `weightpad check`.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtWidgets import (QFileDialog, QGridLayout, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QSizePolicy,
                               QSpinBox, QWidget)

from . import checks, icons, system, theme
from .checks import EXACTLY, HINT, LONGEST_REPLY, MOST, NEVER, RULES, SAYS, Check, CheckList, ChecksResult, Outcome
from .experiment_page import GAP, ButtonGrid, ExperimentPage, ReplyCard, ReplyPair, breakable, button, group, text_label
from .lens_view import TextBox
from .models_dialog import VersionBox
from .reference import names_of
from .scoring import AnalysisError

SAVE_AFTER = 1000  # ms without typing
FILES = "Lists of questions (*.json);;All files (*)"
SPLIT = ";"
HINTS = {SAYS: "Good answers, such as: 2; two", NEVER: "What it must not say", EXACTLY: "The whole reply, such as: yes"}


def own_file() -> Path:
    """Where the list on the page is kept."""
    return system.data_dir() / "checks.json"


class _Tokens(QSpinBox):
    """Scrolling the page must not change the number."""

    def wheelEvent(self, ev):
        ev.ignore()


class CheckRow(QWidget):
    """One question and its rule."""

    changed = Signal()
    removed = Signal(object)

    def __init__(self, check: Check):
        super().__init__()
        self.setObjectName("plain")
        self.setStyleSheet("#plain { background: transparent; }")
        self._check = check
        self.number = text_label("", "muted")
        self.number.setWordWrap(False)
        self.number.setMinimumWidth(theme.chars(3))  # so that the boxes line up from 1 to 99
        self.question = QLineEdit(check.question)
        self.question.setPlaceholderText("Type a question")
        self.rule = VersionBox()
        for key, text in RULES.items():
            self.rule.addItem(f"The reply {text}", key)
        self.rule.setCurrentIndex(self.rule.findData(check.rule))
        self.answers = QLineEdit(f"{SPLIT} ".join(check.answers))
        self.answers.setToolTip("Separate several with a semicolon. One of them is enough.")
        self._typed = self.question.text(), self.answers.text()  # what the boxes made of it
        self.remove = button("Remove", "flat", "trash")
        self.remove.clicked.connect(self._remove)
        for box in (self.question, self.answers):
            box.setCursorPosition(0)
            box.textChanged.connect(self.changed)
        self.rule.currentIndexChanged.connect(self._rule_changed)
        self._hint()
        lay = QGridLayout(self)
        lay.setContentsMargins(0, 0, 0, GAP)
        lay.setHorizontalSpacing(GAP)
        lay.setVerticalSpacing(4)
        lay.addWidget(self.number, 0, 0)
        lay.addWidget(self.question, 0, 1, 1, 2)
        lay.addWidget(self.remove, 0, 3)
        lay.addWidget(self.rule, 1, 1)
        lay.addWidget(self.answers, 1, 2, 1, 2)
        lay.setColumnStretch(2, 1)

    def set_number(self, n: int):
        self.number.setText(f"{n}.")
        for w, text in ((self.question, "Question"), (self.rule, "Rule for the reply to question"),
                        (self.answers, "What to look for in the reply to question"), (self.remove, "Remove question")):
            w.setAccessibleName(f"{text} {n}")
        self.remove.setToolTip(f"Remove question {n}")

    def value(self) -> Check:
        """What was opened stays as it was until it is changed: a file can hold line breaks and semicolons."""
        question, answers = self.question.text(), self.answers.text()
        return Check(self._check.question if question == self._typed[0] else question, self.rule.currentData(),
                     list(self._check.answers) if answers == self._typed[1] else
                     [a.strip() for a in answers.split(SPLIT) if a.strip()])

    def _hint(self):
        self.answers.setPlaceholderText(HINTS[self.rule.currentData()])

    def _rule_changed(self):
        self._hint()
        self.changed.emit()

    def _remove(self):
        self.removed.emit(self)


class OutcomeView(QWidget):
    """One question with the replies, and why they passed or failed."""

    def __init__(self, outcome: Outcome, result: ChecksResult):
        super().__init__()
        self.setObjectName("plain")
        self.setStyleSheet("#plain { background: transparent; }")
        self.good = outcome.edited.passed
        self.picture = QLabel()
        self.picture.setFixedSize(20, 20)
        self.picture.setAccessibleName("Passed" if self.good else "Failed")
        check, names = outcome.check, result.names
        lay = QGridLayout(self)
        lay.setContentsMargins(0, 0, 0, GAP)
        lay.setHorizontalSpacing(GAP)
        lay.setVerticalSpacing(4)
        lay.addWidget(self.picture, 0, 0, Qt.AlignTop)
        lay.addWidget(text_label(breakable(check.question), "title"), 0, 1)
        lay.addWidget(text_label(f"{checks.rule_text(check)}.", "muted"), 1, 1)
        if outcome.original is None:
            self.replies = ReplyCard()
            self._fill(self.replies, "Reply", outcome.edited)
        else:
            self.replies = ReplyPair()
            for box, role in ((self.replies.first, "edited"), (self.replies.second, "original")):
                self._fill(box, names.title(role), getattr(outcome, role))
        lay.addWidget(self.replies, 2, 1)
        lay.setColumnStretch(1, 1)
        self.restyle()

    @staticmethod
    def _fill(box: ReplyCard, title: str, answer):
        box.show_reply(f"{title} · {'passed' if answer.passed else 'failed'}", answer.text)
        if answer.broken:
            box.body.setText(answer.why)
        elif answer.why and answer.text.strip():
            box.layout().insertWidget(1, text_label(answer.why, "warning"))

    def restyle(self):
        icon, role = ("check", "success") if self.good else ("close", "danger")
        self.picture.setPixmap(icons.icon(icon, role).pixmap(QSize(20, 20)))


class ChecksPage(ExperimentPage):
    TITLE = "Your own checks"
    LEAD = ("Write questions that matter to you, and what a good reply says. The model answers all of them, and you "
            "see at once which ones it passes. If you have edited it, or compare it with a second model, both have to "
            "answer, so you see what got better and what broke.")
    START = "Ask them all"
    REASON = "The model is answering your questions…"
    COMPARES = True

    def __init__(self, store, parent=None):
        super().__init__(store, parent)
        self.rows: list[CheckRow] = []
        self._saver = QTimer(self)
        self._saver.setSingleShot(True)
        self._saver.setInterval(SAVE_AFTER)
        self._saver.timeout.connect(self.save_own)

        self.setup_box.addWidget(text_label("Your questions", "title"))
        self.list, self.list_box = group()
        self.setup_box.addWidget(self.list)
        self.add_button = button("Add a question", None, "plus")
        self.add_button.clicked.connect(self.add_question)
        self.open_button = button("Open…", None, "open")
        self.open_button.setToolTip("Open a list of questions from a file, in place of this one")
        self.open_button.clicked.connect(self.ask_open)
        self.save_button = button("Save as…", None, "save")
        self.save_button.setToolTip("Save these questions as a file, to share or to use without the window")
        self.save_button.clicked.connect(self.ask_save)
        self.setup_box.addWidget(ButtonGrid([self.add_button, self.open_button, self.save_button], (3, 1)))

        self.files_note = text_label("", "muted")
        self.files_note.hide()
        self.setup_box.addWidget(self.files_note)

        label = text_label("Instructions for the model, if you like", "title")
        self.instructions = TextBox("", "Instructions for the model")
        self.instructions.setPlaceholderText("Such as: Answer in one short sentence.")
        self.instructions.textChanged.connect(self._edited)
        label.setBuddy(self.instructions)
        self.setup_box.addWidget(label)
        self.setup_box.addWidget(self.instructions)
        row = QHBoxLayout()
        row.setSpacing(GAP)
        label = text_label("Longest reply, in tokens (pieces of words)")
        self.tokens = _Tokens()
        self.tokens.setRange(1, LONGEST_REPLY)
        self.tokens.setSingleStep(10)
        self.tokens.setAccessibleName("Longest reply, in tokens")
        self.tokens.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.tokens.valueChanged.connect(self._edited)
        label.setBuddy(self.tokens)
        row.addWidget(label, 1)
        row.addWidget(self.tokens)
        self.setup_box.addLayout(row)
        self.add_start_row()

        self.finding = text_label("", "title")
        self.outcomes, self.outcomes_box = group()
        self.outcomes_box.setSpacing(12)
        self.hint = text_label(HINT, "muted")
        for w in (self.finding, self.outcomes, self.hint):
            self.result_box.addWidget(w)
        self._load_own()
        self.finish_setup()

    # --- the list
    def wanted(self) -> CheckList:
        """The list as it is on the page, finished or not."""
        return CheckList([r.value() for r in self.rows], self.instructions.toPlainText(), self.tokens.value())

    def show_list(self, wanted: CheckList):
        for row in self.rows:
            self._drop(row)
        self.rows = []
        for check in wanted.checks or [Check()]:
            self._add(check)
        self.instructions.setPlainText(wanted.instructions)
        self.tokens.setValue(wanted.reply_tokens)
        self._renumber()

    def _add(self, check: Check) -> CheckRow:
        row = CheckRow(check)
        row.changed.connect(self._edited)
        row.removed.connect(self._remove)
        self.rows.append(row)
        self.list_box.addWidget(row)
        return row

    def _drop(self, row: CheckRow):
        self.list_box.removeWidget(row)
        row.hide()
        row.deleteLater()

    def add_question(self):
        row = self._add(Check())
        self._renumber()
        row.question.setFocus()

    def _remove(self, row: CheckRow):
        at = self.rows.index(row)
        self.rows.remove(row)
        self._drop(row)
        if not self.rows:
            self._add(Check())
        self._renumber()
        self.rows[min(at, len(self.rows) - 1)].question.setFocus()

    def _renumber(self):
        for i, row in enumerate(self.rows, 1):
            row.set_number(i)
        self.add_button.setEnabled(len(self.rows) < MOST)
        self.add_button.setToolTip("" if len(self.rows) < MOST else f"A list can have up to {MOST} questions")
        self._edited()

    def _edited(self):
        if self._ready:
            self.files_note.hide()
            self._saver.start()
            self._update()

    # --- files
    def _load_own(self):
        path, wanted = own_file(), checks.examples()
        if path.exists():
            try:
                wanted = checks.read_checks(path)
            except AnalysisError as ex:  # keep it: perhaps it can be repaired by hand
                kept = path.with_name("checks-unreadable.json")
                try:
                    system.replace(path, kept)
                    where = f" It is still there as {kept}."
                except OSError:
                    where = ""
                self.files_note.show()
                self.files_note.setText(f"Your questions from last time couldn't be opened, so these are the examples. "
                                        f"{ex.user_message}{where}")
        self.show_list(wanted)

    def save_own(self):
        """Keep the list for the next start."""
        self._saver.stop()
        path = own_file()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            checks.write_checks(path, self.wanted())
        except OSError as ex:
            self._say(f"Your questions couldn't be kept for next time: {ex.strerror or ex}. Use “Save as…” to save "
                      "them in another folder.")

    def hideEvent(self, event):
        super().hideEvent(event)
        if self._saver.isActive():
            self.save_own()

    def ask_open(self):
        folder = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
        path, _ = QFileDialog.getOpenFileName(self, "Open a list of questions", folder, FILES)
        if not path:
            return
        try:
            wanted = checks.read_checks(path)
        except AnalysisError as ex:
            self._say(ex.user_message)
            return
        if self.wanted() not in (checks.examples(), CheckList([Check()])) and QMessageBox.question(
                self, "Replace your questions?", f"The questions from “{Path(path).name}” take the place of the ones "
                "on this page. Save those first if you want to keep them.\n\nReplace them now?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self._say("")
        self.show_list(wanted)

    def ask_save(self):
        folder = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation) or str(Path.home())
        path, _ = QFileDialog.getSaveFileName(self, "Save these questions", str(Path(folder) / "my-checks.json"), FILES)
        if not path:
            return
        path = Path(path)
        if not path.suffix:
            path = path.with_name(path.name + ".json")
            if path.exists() and QMessageBox.question(  # the file window only asked about the name as typed
                    self, "Replace file?", f"“{path.name}” already exists. Replace it?",
                    QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
                return
        try:
            checks.write_checks(path, self.wanted())
        except OSError as ex:
            self._say(f"“{path.name}” couldn't be saved: {ex.strerror or ex}. Choose another folder and try again.")
        else:
            self._say("")
            self.files_note.setText(f"Saved as “{path.name}”.")
            self.files_note.show()

    # --- settings and run
    def why_not(self):
        return checks.why_not(self.store)

    def describe(self):
        try:
            n = len(self.prepare().checks)
        except AnalysisError as ex:
            return ex.user_message
        what = f"{n} question{'' if n == 1 else 's'}"
        if not checks.compares(self.store):
            return f"{what} for the open model. Nothing is changed."
        names = names_of(self.store)
        return f"{what} for {names.said('edited')} and {names.said('original')}. {names.note}".rstrip()

    def prepare(self) -> CheckList:
        return checks.ready(self.wanted())

    def estimate(self, job, wanted):
        return checks.estimate_seconds(self.store, wanted, job.lease, job.check)

    def run(self, job, wanted):
        return checks.run_checks(self.store, wanted, job.lease, job.report, lambda: job.cancelled)

    def begin(self, wanted):
        n = len(wanted.checks)
        self.summary.setText(f"{n} question{'' if n == 1 else 's'}")
        for w in (self.finding, self.outcomes, self.hint):
            w.hide()

    def worth_showing(self, result):
        return bool(result.outcomes)

    def headline(self):
        return checks.finding(self.result)

    def show_result(self):
        self.finding.setText(self.headline())
        while self.outcomes_box.count():
            w = self.outcomes_box.takeAt(0).widget()
            w.hide()
            w.deleteLater()
        for title, found in checks.groups(self.result):
            if found:
                self.outcomes_box.addWidget(text_label(f"{title} ({len(found)})", "heading"))
                for outcome in found:
                    self.outcomes_box.addWidget(OutcomeView(outcome, self.result))
        for w in (self.finding, self.outcomes, self.hint):
            w.show()

    def _on_theme(self, name):
        super()._on_theme(name)
        for view in self.outcomes.findChildren(OutcomeView):
            view.restyle()
