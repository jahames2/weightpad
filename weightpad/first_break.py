# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""“Break your first AI”: a small model, one of the example presets, the same question to both, and how to repair it.

It only presses the buttons a person would press, so everything it does can be undone and looked at afterwards.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QTimer
from PySide6.QtWidgets import QFrame, QHBoxLayout, QPushButton, QVBoxLayout

from . import models, theme
from .preset_io import EXAMPLES_DIR, PresetError, read_preset
from .widgets import text_label

QUESTION = "What is the capital of France?"
SETTINGS = {"max_tokens": 60, "temperature": 0.0}  # 0: the same question gets the same answer after the repair
# model: (example preset, what it did). The first one is downloaded if none of them is here.
EXAMPLES = {
    "HuggingFaceTB/SmolLM2-135M-Instruct": (
        "12-noisy-word-table.json", "The table that turns words into numbers now has random noise in it."),
    "Qwen/Qwen2.5-0.5B-Instruct": (
        "02-noise-ladder.json", "Every layer now has some random noise on its numbers, and the last layers most."),
    "HuggingFaceTB/SmolLM2-360M-Instruct": (
        "15-lose-half.json", "The smaller half of the numbers in every layer is now 0."),
}


class ResultCard(QFrame):
    """Says what just happened, below the numbers and next to the chat. It covers neither answer."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setProperty("role", "card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(20, 16, 20, 16)
        lay.setSpacing(8)
        self.heading, self.text = text_label("", "heading"), text_label("")
        lay.addWidget(self.heading)
        lay.addWidget(self.text)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.main, self.close_btn = QPushButton(), QPushButton("Close")
        self.main.setProperty("role", "primary")
        self.main.clicked.connect(lambda: self._then())
        self.close_btn.clicked.connect(self.hide)
        row.addWidget(self.main)
        row.addWidget(self.close_btn)
        row.addStretch(1)
        lay.addLayout(row)
        self._then = self.hide
        parent.installEventFilter(self)
        self.hide()

    def tell(self, heading: str, text: str, button: str = "", then=None):
        self.heading.setText(heading)
        self.text.setText(text)
        self.setAccessibleName(f"{heading}. {text}")
        self.main.setVisible(bool(button))
        self.main.setText(button)
        self._then = then or self.hide
        self.show()
        self._place()
        self.raise_()

    def _place(self):
        for w in (self, self.heading, self.text, self.main, self.close_btn):
            w.ensurePolished()
        area = self.parentWidget().rect()
        w = min(theme.chars(66), area.width() - 24)
        self.layout().invalidate()
        h = min(self.layout().totalHeightForWidth(w), area.height() - 24)
        self.setGeometry((area.width() - w) // 2, area.height() - h - 12, w, h)

    def eventFilter(self, obj, ev):
        if obj is self.parentWidget() and ev.type() == QEvent.Resize and not self.isHidden():
            self._place()
        return False


class FirstBreak(QObject):
    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.card = ResultCard(win.center)
        self._stage = ""  # "", "breaking" or "repairing": what the answer that is being written will show
        self._before = None  # the newest question before ours: still the newest if ours was stopped
        self._edits = None  # the preset's, to notice when someone changes them
        self._wait = QTimer(self, singleShot=True, interval=200, timeout=self.start)
        win.chat.busy_changed.connect(self._answered)
        win.edits.edits_changed.connect(self._edits_moved)

    # ------------------------------------------------------------------ choosing
    def model(self) -> str:
        """The one that is open if it will do, else one that is on this computer, else the smallest."""
        here = self.win.models.available
        now = self.win.store.model_id
        return now if now in EXAMPLES else next((m for m in EXAMPLES if here(m)), next(iter(EXAMPLES)))

    def what_it_needs(self) -> str:
        model = self.model()
        r = next(r for r in models.CATALOG if r.model_id == model)
        if self.win.models.available(model):
            return f"It uses {r.name}, which is on this computer already."
        return f"It first downloads {r.name}, a small model ({models.gb(r.download)})."

    # --------------------------------------------------------------------- steps
    def start(self):
        """Open the model if needed, apply the preset, and ask the question."""
        self.card.hide()
        if self.win.loader:  # last time's model is still opening; two at once would need twice the memory
            self._wait.start()
            return
        self._stage = ""
        file, edits = EXAMPLES_DIR / EXAMPLES[self.model()][0], self.win.edits
        if self.win.store.loaded and self.win.store.model_id == self.model():
            if self._is_broken(file):  # a second time on top of the first would leave Repair with half the work
                if not self.win.blocked():
                    self._ask_broken()
                return
            if not edits.confirm_discard("Breaking this model"):
                return
        edits.load_preset_file(file, sure=True, then=self._ask_broken, keep_chat=True)

    def _is_broken(self, file) -> bool:
        """Whether the model has exactly the preset's edits already, from before or from last time."""
        try:
            return self.win.store.edits == read_preset(file)["edits"]
        except PresetError:
            return False  # loading it says what is wrong

    def _ask_broken(self):
        store = self.win.store
        self._edits = list(store.edits)
        self.win.open_tensor(self._edits[0]["targets"][0])
        self._ask("breaking")

    def _ask(self, stage: str):
        """Ask both models, with settings of our own for this one question."""
        chat = self.win.chat
        chat.cancel_edit()  # or the question would replace an earlier message and all that came after it
        self._before = chat.turns[-1] if chat.turns else None
        before = chat.settings()
        chat.apply_settings(SETTINGS)
        chat.compare.setChecked(True)
        self._stage = stage
        if stage == "repairing" and chat.turns and chat.turns[-1].text == QUESTION:
            # In the same place: the edited model must not read its own broken answer, or it would go on from there.
            chat.regenerate()
        else:
            typed = chat.input.text()  # something the user had begun to write
            chat.input.setText(QUESTION)
            chat.send()
            chat.input.setText(typed)
        chat.apply_settings(before)
        if not chat.busy():
            self._stage = ""

    def _answered(self, busy: bool):
        if busy or not self._stage:
            return
        stage, self._stage = self._stage, ""
        self.win.toast.hide()  # “Loaded preset…” would lie on top of the card, which says the same
        chat = self.win.chat
        if not chat.turns or chat.turns[-1] is self._before:
            return  # stopped before there was an answer
        last = [chat.histories[side][-1] for side in ("edited", "original")]
        if any(m["role"] != "assistant" for m in last):
            return  # stopped, or it failed; the chat says so
        same = last[0]["content"].strip() == last[1]["content"].strip()
        what = EXAMPLES.get(self.win.store.model_id, ("", ""))[1]
        if stage == "breaking" and same:
            self.card.tell("It took that well", f"{what} And still both models gave the same answer. Ask something "
                           "else, or change some more numbers.", "Repair it", self._repair)
        elif stage == "breaking":
            self.card.tell("You just broke an AI", f"{what} Compare the two answers in the chat: one is from your "
                           "edited model, the other from the original.", "Repair it", self._repair)
        elif stage == "repairing" and not same:  # there is an older chat, in which they said different things
            self.card.tell("The numbers are back", "Every number is exactly what it was. The answers can still differ, "
                           "because each model also reads what it said earlier in this chat.")
        elif stage == "repairing":
            self.card.tell("Good as new", "Both answers are the same again. Undo takes back every edit exactly, so "
                           "you can't ruin anything here. Now it's your turn: select some numbers, press Delete, and "
                           "ask again.")

    def _repair(self):
        if self.win.blocked():
            return
        self.card.hide()
        self._edits = None  # this change is ours
        self.win.edits.undo()
        self._ask("repairing")

    def _edits_moved(self, *_):
        """Someone went on by themselves, so what the card says is no longer true."""
        if self._edits is not None and self.win.store.edits != self._edits:
            self._edits = None
            self.card.hide()
