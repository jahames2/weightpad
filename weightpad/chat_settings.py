# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""How the model should answer: the settings card over the chat, and the instructions field.

Every setting starts at what the model's own files ask for and follows the open model until the user
changes it. In a preset, a setting that is missing means what it meant in WeightPad 0.1.
"""
from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtWidgets import (QApplication, QCheckBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QPlainTextEdit,
                               QPushButton, QScrollArea, QSpinBox, QToolButton, QVBoxLayout, QWidget)

from . import icons, theme
from .chat_bubbles import small_font
from .preset_io import MAX_INSTRUCTIONS
from .prompting import LIMITS, SAMPLING, model_sampling, suggested_sampling
from .widgets import ElidedLabel

DEFAULT_INSTRUCTIONS = "You are a helpful assistant."
DEFAULT_LENGTH, DEFAULT_SEED = 200, 42

# key, title, what it does, size of one step, what the lowest value is called
ROWS = (
    ("max_tokens", "Longest reply", "In tokens. A token is a piece of a word, about ¾ of one.", 50, ""),
    ("temperature", "Temperature", "Randomness. At 0 the same message always gets the same reply; above 1 it "
     "gets wild.", 0.1, ""),
    ("top_p", "Top-p", "Choose only among the likeliest words that together reach this share of the chances. "
     "1 allows every word.", 0.05, ""),
    ("top_k", "Top-k", "Choose only among this many of the likeliest words.", 5, "No limit"),
    ("min_p", "Min-p", "Skip words that are less likely than this share of the likeliest one.", 0.01, "Off"),
    ("repetition_penalty", "Repetition penalty", "Above 1 discourages words that were already used. 1 does nothing.",
     0.05, ""),
    ("seed", "Seed", "Where the randomness starts. Same seed and same numbers give the same reply, which makes "
     "comparing fair.", 1, ""),
)


class _Number(QDoubleSpinBox):
    """Shows 0.8 as 0.8, not 0.800, and leaves the mouse wheel to the list it is in."""

    def textFromValue(self, value):
        return self.locale().toString(value, "g", 6)

    def wheelEvent(self, e):
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()


class _Whole(QSpinBox):
    def wheelEvent(self, e):
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()


class SettingRow(QWidget):
    """One number: its name, a box, what it does, and a way back to where it started."""

    changed = Signal()

    def __init__(self, key, title, about, step, lowest):
        super().__init__()
        self.key = key
        whole = key in ("max_tokens", "top_k", "seed")
        self.box = _Whole() if whole else _Number()
        if not whole:
            self.box.setDecimals(3)
        low, high = {"max_tokens": (8, 4096), "seed": (0, 2**31 - 1)}.get(key) or LIMITS[key]
        self.box.setRange(low, high)
        self.box.setSingleStep(step)
        self.box.setSpecialValueText(lowest)
        self.box.setAccessibleName(title)
        self.box.setAccessibleDescription(about)
        self.box.setFixedWidth(self.box.fontMetrics().horizontalAdvance("0" * 10) + 44)  # the longest seed fits
        self._default, self._changed_by_user = low, False

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        top = QHBoxLayout()
        name = QLabel(title)
        name.setBuddy(self.box)
        name.setProperty("role", "title")
        top.addWidget(name)
        top.addStretch(1)
        top.addWidget(self.box)
        lay.addLayout(top)
        note = QLabel(about)
        note.setProperty("role", "muted")
        note.setWordWrap(True)
        note.setFont(small_font(note))
        lay.addWidget(note)
        foot = QHBoxLayout()
        self.origin = QLabel()
        self.origin.setProperty("role", "muted")
        self.origin.setFont(small_font(self.origin))
        foot.addWidget(self.origin)
        foot.addStretch(1)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setProperty("role", "flat")
        self.reset_btn.setCursor(Qt.PointingHandCursor)
        self.reset_btn.setAccessibleName(f"Reset {title}")
        policy = self.reset_btn.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.reset_btn.setSizePolicy(policy)
        self.reset_btn.clicked.connect(self.reset)
        foot.addWidget(self.reset_btn)
        lay.addLayout(foot)
        self.box.valueChanged.connect(self._on_value)

    def value(self):
        return self.box.value()

    def set_default(self, value, origin: str):
        """The value to start from. A box the user hasn't changed follows it."""
        self._default = value
        name = self.box.specialValueText() if value == self.box.minimum() else ""
        self.origin.setText(f"{origin}: {name or self.box.textFromValue(value)}")
        self.reset_btn.setToolTip(f"Go back to {name or self.box.textFromValue(value)}")
        if self._changed_by_user:
            self._on_value()
        else:
            self.box.setValue(value)
            self._on_value()

    def reset(self):
        self.box.setValue(self._default)

    def _on_value(self, *_):
        self._changed_by_user = abs(self.box.value() - self._default) > 1e-9
        self.reset_btn.setVisible(self._changed_by_user)
        self.changed.emit()


class SettingsCard(QFrame):
    """All settings, on a card that floats over the chat. Esc or a click elsewhere closes it."""

    changed = Signal()
    closed = Signal()
    WIDTH = 360

    def __init__(self, panel, button):
        super().__init__(panel)
        self._button = button
        self._own, self._from = dict(SAMPLING), None
        self.setObjectName("settingsCard")
        self.setProperty("role", "card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(1, 12, 1, 12)
        lay.setSpacing(8)
        head = QHBoxLayout()
        head.setContentsMargins(15, 0, 15, 0)
        title = QLabel("Reply settings")
        title.setProperty("role", "title")
        head.addWidget(title)
        head.addStretch(1)
        self.reset_all = QPushButton("Reset all")
        self.reset_all.setProperty("role", "flat")
        self.reset_all.setToolTip("Go back to the model's own settings")
        self.reset_all.clicked.connect(self._reset_all)
        head.addWidget(self.reset_all)
        lay.addLayout(head)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        self.list = QWidget()
        self.list.setObjectName("settingsList")
        rows = QVBoxLayout(self.list)
        rows.setContentsMargins(15, 0, 15, 0)
        rows.setSpacing(12)
        self.rows: dict[str, SettingRow] = {}
        for spec in ROWS:
            row = self.rows[spec[0]] = SettingRow(*spec)
            row.changed.connect(self.changed)
            rows.addWidget(row)
        self.new_seed = QCheckBox("New seed for every reply")
        self.new_seed.setToolTip("Every reply is different, even to the same message.\n"
                                 "The seed that was used is in the tooltip of the small print under the reply.")
        self.new_seed.toggled.connect(self._new_seed_toggled)
        rows.addWidget(self.new_seed)
        self.scroll.setWidget(self.list)
        lay.addWidget(self.scroll, 1)
        self.set_model(None)
        self.hide()

    # --- values
    def set_model(self, model):
        """Start from what this model's own files ask for."""
        said, own = suggested_sampling(model), model_sampling(model)
        if (said, own) == self._from:
            return
        self._from, self._own = (said, own), own
        self.rows["max_tokens"].set_default(DEFAULT_LENGTH, "Usual")
        self.rows["seed"].set_default(DEFAULT_SEED, "Usual")
        for key, value in self._own.items():
            self.rows[key].set_default(value, "Model's own" if key in said else "Usual")

    def values(self) -> dict:
        return {**{key: row.value() for key, row in self.rows.items()}, "new_seed": self.new_seed.isChecked()}

    def _as_in_0_1(self) -> dict:
        """What 0.1 did where a preset can't say: a fixed top-p, and the model's own values for the rest."""
        return {**{k: self._own[k] for k in ("top_k", "min_p", "repetition_penalty")}, "top_p": SAMPLING["top_p"]}

    def for_preset(self) -> dict:
        now = self.values()
        out = {k: now[k] for k in ("max_tokens", "temperature", "seed")}
        out.update({k: now[k] for k, old in self._as_in_0_1().items() if abs(now[k] - old) > 1e-9})
        return {**out, "new_seed": True} if now["new_seed"] else out

    def apply(self, s: dict):
        for key, old in {"max_tokens": DEFAULT_LENGTH, "temperature": SAMPLING["temperature"], "seed": DEFAULT_SEED,
                         **self._as_in_0_1()}.items():
            self.rows[key].box.setValue(s.get(key, old))
        self.new_seed.setChecked(bool(s.get("new_seed", False)))

    def summary(self) -> str:
        seed = "a new seed each time" if self.new_seed.isChecked() else f"seed {self.rows['seed'].value()}"
        return (f"{self.rows['max_tokens'].value()} tokens, temperature {self.rows['temperature'].value():g}, {seed}")

    def _new_seed_toggled(self, on):
        self.rows["seed"].box.setEnabled(not on)
        self.changed.emit()

    def _reset_all(self):
        for row in self.rows.values():
            row.reset()
        self.new_seed.setChecked(False)

    # --- opening and closing
    def open(self):
        self.place()
        self.show()
        self.raise_()
        self.rows["max_tokens"].box.setFocus()
        QApplication.instance().installEventFilter(self)

    def place(self):
        panel = self.parentWidget()
        top = self._button.mapTo(panel, QPoint(0, self._button.height())).y() + 4
        width = min(self.WIDTH, panel.width() - 16)
        self.list.setFixedWidth(width - 12)  # room for the scroll bar; also sets how tall the texts are
        self.scroll.setFixedWidth(width - 2)
        head = self.layout().itemAt(0).sizeHint().height() + 8 + 24
        full = self.list.layout().heightForWidth(width - 12) + head + 2
        self.setGeometry(panel.width() - width - 8, top, width, min(full, panel.height() - top - 8))

    def hideEvent(self, e):
        super().hideEvent(e)
        QApplication.instance().removeEventFilter(self)
        self.closed.emit()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.hide()
            self._button.setFocus()
        else:
            super().keyPressEvent(e)

    def eventFilter(self, obj, e):
        if e.type() == QEvent.MouseButtonPress and isinstance(obj, QWidget):
            inside = obj is self or self.isAncestorOf(obj) or obj is self._button
            if not inside and obj.window() is self.window():
                self.hide()
        return False

    def restyle(self):
        self.setStyleSheet(
            f"QFrame#settingsCard {{ background: {theme.hex_('surface')}; border: 1px solid {theme.hex_('border')}; "
            f"border-radius: {theme.RADIUS + 4}px; }} QFrame#settingsCard QLabel, QWidget#settingsList, "
            f"QFrame#settingsCard SettingRow {{ background: transparent; }}")


class InstructionsField(QFrame):
    """One line that says what the model is told first, and opens into a text box."""

    changed = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("instructions")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(8)
        self.toggle = QToolButton()
        self.toggle.setText(" Instructions")
        self.toggle.setAccessibleName("Instructions")
        self.toggle.setCheckable(True)
        self.toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.toggle.setToolTip("Tell the model who it is and how it should answer")
        self.toggle.toggled.connect(self._show_box)
        head.addWidget(self.toggle)
        self.preview = ElidedLabel()
        self.preview.setProperty("role", "muted")
        head.addWidget(self.preview, 1)
        self._gap = QWidget()  # keeps the button on the left while the preview is hidden
        self._gap.hide()
        head.addWidget(self._gap, 1)
        self.reset_btn = QPushButton("Reset")
        self.reset_btn.setProperty("role", "flat")
        self.reset_btn.setToolTip(f"Go back to “{DEFAULT_INSTRUCTIONS}”")
        self.reset_btn.clicked.connect(self._reset)
        self.reset_btn.hide()
        head.addWidget(self.reset_btn)
        lay.addLayout(head)
        self.details = QWidget()
        box = QVBoxLayout(self.details)
        box.setContentsMargins(8, 0, 8, 8)
        box.setSpacing(4)
        self.box = QPlainTextEdit(DEFAULT_INSTRUCTIONS)
        self.box.setTabChangesFocus(True)
        self.box.setPlaceholderText("For example: You are a pirate. Answer in one short sentence.")
        self.box.setAccessibleName("Instructions for the model")
        self.box.setFixedHeight(4 * self.box.fontMetrics().lineSpacing() + 20)
        self.box.textChanged.connect(self._on_text)
        box.addWidget(self.box)
        hint = QLabel("The model reads this before every conversation: who it is and how it should answer. A change "
                      "counts from your next message on. It is saved with your presets.")
        hint.setProperty("role", "muted")
        hint.setWordWrap(True)
        hint.setFont(small_font(hint))
        box.addWidget(hint)
        lay.addWidget(self.details)
        self.details.hide()
        self._on_text()

    def text(self) -> str:
        return self.box.toPlainText()

    def set_text(self, text: str):
        if text != self.text():
            self.box.setPlainText(text)

    def _reset(self):
        self.box.setPlainText(DEFAULT_INSTRUCTIONS)

    def _show_box(self, on):
        self.details.setVisible(on)
        self.preview.setVisible(not on)
        self._gap.setVisible(on)
        self.reset_btn.setVisible(on and self.text() != DEFAULT_INSTRUCTIONS)
        self.restyle()
        if on:
            self.box.setFocus()

    def _on_text(self):
        text = self.text()
        if len(text) > MAX_INSTRUCTIONS:  # more could not be saved, and no small model could follow it
            self.box.setPlainText(text[:MAX_INSTRUCTIONS])
            return
        self.preview.setText(" ".join(text.split()) or "None")
        self.reset_btn.setVisible(self.toggle.isChecked() and text != DEFAULT_INSTRUCTIONS)
        self.changed.emit()

    def restyle(self):
        self.toggle.setIcon(icons.icon("chevron-down" if self.toggle.isChecked() else "prompt", "muted"))
        self.setStyleSheet(f"QFrame#instructions {{ background: {theme.hex_('surface_alt')}; border: none; "
                           f"border-radius: {theme.RADIUS}px; }} "
                           "QFrame#instructions QLabel, QFrame#instructions > QWidget { background: transparent; }")
