# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Bulk operations: change many numbers at once so the effect is visible in chat."""
from __future__ import annotations

import random

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import (QButtonGroup, QCheckBox, QDialog, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QScrollArea, QSlider, QSpinBox,
                               QVBoxLayout, QWidget)

from . import icons, theme
from .model_store import is_norm, layer_of

OPS = [
    ("random_zero", "Delete random %",
     "Sets a random share of the numbers to 0. Try 5% on the whole model, then 30%."),
    ("prune", "Delete smallest %",
     "Sets the numbers closest to 0 to 0 (real-world 'pruning'). Models often survive a lot of this."),
    ("noise", "Add noise",
     "Nudges every number by a random amount. Strength 1 = as big as the numbers' typical size."),
    ("scale", "Multiply",
     "Makes numbers bigger (above 1), smaller (below 1) or flips their sign (negative)."),
    ("fill", "Set to a value",
     "Overwrites every number with the same value. 'One layer' + value 0 wipes out a whole layer."),
    ("head", "Knock out a head",
     "Zeroes one attention 'head', a sub-unit that decides which earlier words the model looks at."),
    ("neuron", "Knock out neurons",
     "Zeroes chosen neurons in a layer's feed-forward block. Type indices like: 5, 100-120"),
]

SCOPES = [("tensor", "Selected tensor"), ("layer", "One layer"), ("match", "Name contains…"),
          ("all", "Whole model")]

# Which parameter blocks of step 3 each operation uses.
OP_PARAMS = {"random_zero": ("percent", "seed"), "prune": ("percent",), "noise": ("strength", "seed"),
             "scale": ("factor",), "fill": ("value",), "head": (), "neuron": ()}
SPECIAL_OPS = ("head", "neuron")
NEEDS = {"head": "self_attn.o_proj.weight", "neuron": "mlp.down_proj.weight"}
ARCH_TIP = "Head and neuron knockout support Llama/Qwen2-style models (self_attn.o_proj and mlp.down_proj)."
NO_SIZE_TIP = {"head": "This model doesn't say how its attention is split into heads.",
               "neuron": "This model doesn't say how many neurons its feed-forward blocks have."}
BIG_EDIT = 200 * 2**20  # bytes; from here on, the preview says how much memory an edit needs


def size_text(n: int) -> str:
    return f"{n / 2**30:.1f} GB" if n >= 2**30 else f"{n / 2**20:.0f} MB"


def parse_indices(text: str, limit: int) -> list[int]:
    out = []
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        first, dash, last = part.partition("-")
        a = int(first)
        b = int(last) if dash else a
        for i in (a, b):  # before building the list: a typo like 5-9999999999 must not fill the memory
            if not 0 <= i < limit:
                raise ValueError(f"index {i} is outside 0–{limit - 1}")
        out.extend(range(a, b + 1))
    return sorted(set(out))


def to_ranges(idx: list[int]) -> list[tuple[int, int]]:
    """[1,2,3,7] -> [(1,4),(7,8)]"""
    spans = []
    for i in idx:
        if spans and spans[-1][1] == i:
            spans[-1][1] = i + 1
        else:
            spans.append([i, i + 1])
    return [tuple(s) for s in spans]


class SliderSpin(QWidget):
    """A slider and a spin box that always show the same number.

    The slider covers the handy range ``[slider_min, slider_max]``; the spin box may accept more.
    """
    changed = Signal()

    def __init__(self, spin: QDoubleSpinBox, slider_min: float, slider_max: float, step: float, name: str):
        super().__init__()
        _plain(self)
        self.spin = spin
        self.scale = round(1 / step)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(round(slider_min * self.scale), round(slider_max * self.scale))
        self.slider.setAccessibleName(name)
        spin.setAccessibleName(name)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.slider, 1)
        lay.addWidget(spin)
        self.slider.valueChanged.connect(self._from_slider)
        spin.valueChanged.connect(self._from_spin)
        self._from_spin(spin.value(), notify=False)

    def value(self) -> float:
        return self.spin.value()

    def setValue(self, v: float):
        self.spin.setValue(v)

    def _from_slider(self, pos: int):
        self.spin.blockSignals(True)
        self.spin.setValue(pos / self.scale)
        self.spin.blockSignals(False)
        self.changed.emit()

    def _from_spin(self, v: float, notify: bool = True):
        self.slider.blockSignals(True)
        self.slider.setValue(round(v * self.scale))  # clamps when the spin box goes beyond the slider
        self.slider.blockSignals(False)
        if notify:
            self.changed.emit()


def _plain(w: QWidget) -> QWidget:
    """Let the card behind a layout-only container show through."""
    w.setObjectName("plain")
    w.setStyleSheet("#plain { background: transparent; }")
    return w


def _spin(lo, hi, decimals, value, suffix=""):
    s = QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setValue(value)
    if suffix:
        s.setSuffix(suffix)
    return s


def _label(text: str, role: str | None = None, wrap: bool = False) -> QLabel:
    lbl = QLabel(text)
    if role:
        lbl.setProperty("role", role)
    lbl.setWordWrap(wrap)
    return lbl


def _chip(text: str, checkable: bool = False) -> QPushButton:
    b = QPushButton(text)
    b.setProperty("role", "chip")
    b.setCheckable(checkable)
    return b


def _row(label: str, widget: QWidget) -> QWidget:
    """A labelled row that can be shown or hidden as one unit."""
    w = _plain(QWidget())
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lbl = QLabel(label)
    lbl.setBuddy(widget)
    lay.addWidget(lbl)
    lay.addWidget(widget, 1)
    w.label = lbl
    return w


class ToolsDialog(QDialog):
    """Three steps: what to do, where to do it, how much. A live preview says what will change."""

    def __init__(self, store, current_tensor, parent=None):
        super().__init__(parent)
        self.store = store
        self.current = current_tensor
        self.result_edit = None
        self._cards: list[QFrame] = []
        self._memory: tuple = (None, 0)
        self.setWindowTitle("Bulk tools")
        n_layers = store.num_layers()
        heads, _ = store.head_info() or (0, 0)
        neurons = store.mlp_size() or 0
        names = store.names()
        self._unsupported = {}  # operation -> why this model can't do it
        for op, suffix in NEEDS.items():
            if not any(n.endswith(suffix) and layer_of(n) is not None for n in names):
                self._unsupported[op] = ARCH_TIP
            elif not (heads if op == "head" else neurons):
                self._unsupported[op] = NO_SIZE_TIP[op]

        # The three steps scroll if the screen is too low for them; the preview and buttons always show.
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)
        self.steps = QWidget()
        root = QVBoxLayout(self.steps)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.scroll.setWidget(self.steps)
        outer.addWidget(self.scroll, 1)

        # ---- step 1: what
        what = self._card(root, "1", "What do you want to do?")
        grid = QGridLayout()
        grid.setSpacing(theme.SPACING - 2)
        self.op_group = QButtonGroup(self)
        self.op_buttons: dict[str, QPushButton] = {}
        for i, (key, label, _) in enumerate(OPS):
            b = _chip(label, True)
            if key in self._unsupported:
                b.setEnabled(False)
                b.setToolTip(self._unsupported[key])
            self.op_group.addButton(b)
            self.op_buttons[key] = b
            grid.addWidget(b, i // 4, i % 4)
            b.clicked.connect(self._update)
        what.addLayout(grid)
        self.help = _label("", "muted", wrap=True)
        what.addWidget(self.help)

        # ---- step 2: where
        where = self._card(root, "2", "Where?")
        self.scope_box = _plain(QWidget())
        sl = QHBoxLayout(self.scope_box)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(theme.SPACING - 2)
        self.scope_group = QButtonGroup(self)
        self.scope_buttons: dict[str, QPushButton] = {}
        for key, label in SCOPES:
            b = _chip(label, True)
            self.scope_group.addButton(b)
            self.scope_buttons[key] = b
            sl.addWidget(b)
            b.clicked.connect(self._update)
        sl.addStretch(1)
        if not current_tensor:
            self.scope_buttons["tensor"].setEnabled(False)
            self.scope_buttons["tensor"].setToolTip("Open a tensor first")
        where.addWidget(self.scope_box)

        self.layer = QSpinBox()
        self.layer.setRange(0, max(0, n_layers - 1))
        self.layer.setAccessibleName("Layer")
        self.layer_row = _row(f"Layer (0–{max(0, n_layers - 1)})", self.layer)
        self.match = QLineEdit()
        self.match.setPlaceholderText("e.g. mlp  or  self_attn.q_proj")
        self.match.setClearButtonEnabled(True)
        self.match_row = _row("Name contains", self.match)
        self.head = QSpinBox()
        self.head.setRange(0, max(0, heads - 1))
        self.head.setAccessibleName("Head")
        self.head_row = _row(f"Head (0–{max(0, heads - 1)})", self.head)
        self.neurons = QLineEdit()
        self.neurons.setPlaceholderText(f"0–{max(0, neurons - 1)}, e.g. 5, 100-120")
        self.neurons_row = _row("Neurons", self.neurons)
        self.norms = QCheckBox("Also change layer-norm numbers")
        self.norms.setToolTip("Norm weights are small but sensitive; leaving them alone keeps damage gradual")
        for w in (self.layer_row, self.match_row, self.head_row, self.neurons_row, self.norms):
            where.addWidget(w)

        # ---- step 3: how much
        how = self._card(root, "3", "How much?")
        self.percent = _spin(0, 100, 2, 10, " %")
        self.strength = _spin(0, 100, 3, 0.5)
        self.factor = _spin(-1000, 1000, 4, 2.0)
        self.value = _spin(-1e6, 1e6, 6, 0.0)
        self.percent_ctl = SliderSpin(self.percent, 0, 100, 0.1, "Amount in percent")
        self.strength_ctl = SliderSpin(self.strength, 0, 5, 0.01, "Noise strength")
        self.factor_ctl = SliderSpin(self.factor, -10, 10, 0.01, "Factor")
        self.value_ctl = SliderSpin(self.value, -1, 1, 0.001, "Value")
        self.seed = QSpinBox()
        self.seed.setRange(0, 2**31 - 1)
        self.seed.setValue(random.randint(0, 99999))
        self.seed.setAccessibleName("Random seed")
        self.new_seed = QPushButton(" New seed")
        self.new_seed.setIcon(icons.icon("sparkle"))
        self.new_seed.setToolTip("Pick another random seed (the same seed always gives the same result)")
        self.new_seed.clicked.connect(self._pick_seed)
        seed_box = _plain(QWidget())
        sb = QHBoxLayout(seed_box)
        sb.setContentsMargins(0, 0, 0, 0)
        sb.addWidget(self.seed)
        sb.addWidget(self.new_seed)
        sb.addStretch(1)
        self._params = {
            "percent": self._param(how, "Amount", self.percent_ctl,
                                   [(f"{v}%", v) for v in (1, 5, 10, 30, 50)], self.percent),
            "strength": self._param(how, "Noise strength", self.strength_ctl,
                                    [(f"{v:g}", v) for v in (0.1, 0.5, 1, 2)], self.strength),
            "factor": self._param(how, "Factor", self.factor_ctl,
                                  [("×0.5", 0.5), ("×0.9", 0.9), ("×1.1", 1.1), ("×2", 2), ("×−1", -1)],
                                  self.factor),
            "value": self._param(how, "Value", self.value_ctl,
                                 [("0", 0), ("1", 1), ("−1", -1), ("0.01", 0.01)], self.value),
            "seed": _row("Random seed", seed_box),
        }
        how.addWidget(self._params["seed"])
        self.nothing_to_set = _label("Nothing to set: the chosen numbers are simply set to 0.", "muted", wrap=True)
        how.addWidget(self.nothing_to_set)
        for step in (where, how):
            step.addStretch(1)  # spare room goes below the settings

        # ---- preview + buttons
        self.preview = _label("", "title", wrap=True)
        self.problem = _label("", "danger", wrap=True)
        for lbl in (self.preview, self.problem):
            lbl.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        outer.addWidget(self.preview)
        outer.addWidget(self.problem)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.reject)
        self.apply_button = QPushButton(" Apply")
        self.apply_button.setProperty("role", "primary")
        self.apply_button.setIcon(icons.icon("check", "accent_text"))
        self.apply_button.setDefault(True)
        self.apply_button.clicked.connect(self._apply)
        buttons.addWidget(self.cancel_button)
        buttons.addWidget(self.apply_button)
        outer.addLayout(buttons)

        for ctl in (self.percent_ctl, self.strength_ctl, self.factor_ctl, self.value_ctl):
            ctl.changed.connect(self._update)
        for w in (self.layer, self.head):
            w.valueChanged.connect(self._update)
        for w in (self.match, self.neurons):
            w.textChanged.connect(self._update)
        self.norms.toggled.connect(self._update)

        self.op_buttons["random_zero"].setChecked(True)
        self.scope_buttons["tensor" if current_tensor else "all"].setChecked(True)
        self._rows = [w for w in self.findChildren(QWidget) if hasattr(w, "label")]
        self._reserve_space()
        self._update()

    # ------------------------------------------------------------------ building blocks
    def _card(self, root: QVBoxLayout, number: str, title: str) -> QVBoxLayout:
        card = QFrame()
        card.setProperty("role", "card")
        self._cards.append(card)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 12, 16, 12)
        lay.setSpacing(theme.SPACING)
        lay.addWidget(_label(f"{number}   {title}", "title"))
        root.addWidget(card)
        return lay

    def _param(self, lay: QVBoxLayout, label: str, ctl: SliderSpin, quick, spin: QDoubleSpinBox) -> QWidget:
        """A slider+spin row with a line of quick-value chips below it."""
        box = _plain(QWidget())
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(theme.SPACING - 4)
        v.addWidget(_row(label, ctl))
        chips = QHBoxLayout()
        chips.setContentsMargins(0, 0, 0, 0)
        chips.addStretch(1)
        for text, val in quick:
            b = _chip(text)
            b.setToolTip(f"Set to {text}")
            b.clicked.connect(lambda _=False, s=spin, x=val: s.setValue(x))
            chips.addWidget(b)
        v.addLayout(chips)
        lay.addWidget(box)
        return box

    # ------------------------------------------------------------------ state
    def _checked(self, buttons: dict[str, QPushButton]) -> str:
        return next(k for k, b in buttons.items() if b.isChecked())

    @property
    def op_key(self) -> str:
        return self._checked(self.op_buttons)

    @property
    def scope_key(self) -> str:
        return self._checked(self.scope_buttons)

    def set_op(self, key: str):
        self.op_buttons[key].click()

    def set_scope(self, key: str):
        self.scope_buttons[key].click()

    def targets(self) -> list[str]:
        scope = self.scope_key
        names = self.store.names()
        if scope == "tensor":
            return [self.current] if self.current else []
        if scope == "layer":
            names = [n for n in names if layer_of(n) == self.layer.value()]
        elif scope == "match":
            m = self.match.text().strip()
            names = [n for n in names if m and m in n]
        if not self.norms.isChecked() and scope != "tensor":
            names = [n for n in names if not is_norm(n)]
        return names

    def _layer_tensor(self, suffix):
        L = self.layer.value()
        for n in self.store.names():
            if layer_of(n) == L and n.endswith(suffix):
                return n
        raise ValueError(f"Layer {L} has no tensor ending in '{suffix}'. {ARCH_TIP}")

    def _pick_seed(self):
        self.seed.setValue(random.randint(0, 99999))

    def _show_controls(self, op: str, scope: str):
        """Show only the settings that this operation and scope use."""
        special = op in SPECIAL_OPS
        self.help.setText(next(h for k, _, h in OPS if k == op))
        self.scope_box.setVisible(not special)
        self.layer_row.setVisible(special or scope == "layer")
        self.match_row.setVisible(not special and scope == "match")
        self.norms.setVisible(not special and scope != "tensor")
        self.head_row.setVisible(op == "head")
        self.neurons_row.setVisible(op == "neuron")
        for key, widget in self._params.items():
            widget.setVisible(key in OP_PARAMS[op])
        self.nothing_to_set.setVisible(special)

    def _reserve_space(self):
        """Give every step the room its biggest variant needs, so nothing moves while settings change."""
        fm = self.fontMetrics()
        label_width = max(fm.horizontalAdvance(w.label.text()) for w in self._rows) + 6
        for w in self._rows:
            w.label.setMinimumWidth(label_width)
        for spin in (self.percent, self.strength, self.factor, self.value, self.seed):
            spin.setMinimumWidth(fm.horizontalAdvance("-1000000.000000") + 34)
        self.help.setMinimumHeight(2 * fm.lineSpacing() + 2)
        for lbl in (self.preview, self.problem):  # one of the two is showing
            lbl.setMinimumHeight(3 * fm.lineSpacing() + 4)
        for card in self._cards:
            card.setMinimumHeight(0)
        heights = [0] * len(self._cards)
        for op, _, _ in OPS:
            for scope, _ in SCOPES:
                self._show_controls(op, scope)
                for i, card in enumerate(self._cards):
                    card.layout().invalidate()
                    heights[i] = max(heights[i], card.layout().totalMinimumSize().height())
        for card, h in zip(self._cards, heights):
            card.setMinimumHeight(h)
        margins = self.layout().contentsMargins()
        screen = self.screen().availableGeometry().height()
        gaps = self.layout().spacing()
        below = self.preview.minimumHeight() + self.apply_button.sizeHint().height() + 2 * gaps
        wanted = sum(heights) + (len(heights) - 1) * gaps + below + margins.top() + margins.bottom()
        room = int(screen * 0.92)
        gap = 4 if wanted > room else 0  # between the cards and the scroll bar
        self.steps.layout().setContentsMargins(0, 0, gap, 0)
        bar = self.scroll.verticalScrollBar().sizeHint().width() if gap else 0
        width = self.steps.minimumSizeHint().width() + bar
        self.scroll.setMinimumWidth(width)
        self.setMinimumWidth(max(540, width + margins.left() + margins.right()))
        self.resize(self.minimumWidth(), min(wanted, room))

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() in (QEvent.FontChange, QEvent.StyleChange) and hasattr(self, "_rows"):
            self._reserve_space()
            self._update()

    def _update(self):
        op = self.op_key
        self._show_controls(op, self.scope_key)
        try:
            edit, numbers, tensors = self._build_edit()
        except ValueError as ex:
            self.preview.setText("")
            self.problem.setText(str(ex))
            self.apply_button.setToolTip(str(ex))
            ok = False
        else:
            total = max(1, self.store.total_numbers())
            text = (f"Affects {numbers:,} numbers in {tensors} tensor{'s' * (tensors != 1)} "
                    f"≈ {numbers / total:.1%} of the model")
            if op in ("random_zero", "prune"):
                text += f" (about {round(numbers * self.percent.value() / 100):,} will become 0)"
            needed = self._memory_for(edit)
            if needed >= BIG_EDIT:
                text += f".\nNeeds about {size_text(needed)} of extra memory"
            self.preview.setText(text)
            self.problem.setText("")
            self.apply_button.setToolTip("")
            ok = True
        self.preview.setVisible(ok)
        self.problem.setVisible(not ok)
        self.apply_button.setEnabled(ok)

    def _memory_for(self, edit: dict) -> int:
        """Extra bytes this edit needs. Depends on what it does where, not on how much, so sliders stay smooth."""
        key = edit["op"], edit.get("tensor"), tuple(edit.get("targets", ())), self.store.revision
        if key != self._memory[0]:
            self._memory = key, self.store.estimate_edit_bytes(edit)
        return self._memory[1]

    def _build_edit(self) -> tuple[dict, int, int]:
        """The edit dict for the current settings, with how many numbers and tensors it touches.

        Raises ValueError with a short reason when the settings cannot be applied.
        """
        op = self.op_key
        if op == "head":
            heads, hd = self.store.head_info()
            h, L = self.head.value(), self.layer.value()
            name = self._layer_tensor("self_attn.o_proj.weight")
            rows = self.store.as_2d(name).shape[0]
            e = {"op": "cells", "tensor": name, "mode": "set", "value": 0.0,
                 "ranges": [[0, rows, h * hd, (h + 1) * hd]], "label": f"knocked out head {h} of layer {L}"}
            return e, rows * hd, 1
        if op == "neuron":
            L = self.layer.value()
            try:
                idx = parse_indices(self.neurons.text(), self.store.mlp_size())
            except ValueError as ex:
                if "outside" in str(ex):
                    raise
                raise ValueError("Neurons must be numbers or ranges like: 5, 100-120") from None
            if not idx:
                raise ValueError("Enter at least one neuron index.")
            name = self._layer_tensor("mlp.down_proj.weight")
            rows = self.store.as_2d(name).shape[0]
            e = {"op": "cells", "tensor": name, "mode": "set", "value": 0.0,
                 "ranges": [[0, rows, a, b] for a, b in to_ranges(idx)],
                 "label": f"knocked out {len(idx)} neuron(s) in layer {L}: {self.neurons.text().strip()}"}
            return e, rows * len(idx), 1

        scope = self.scope_key
        t = self.targets()
        if not t:
            raise ValueError({"tensor": "Open a tensor first.",
                              "match": "No tensor name contains that text." if self.match.text().strip()
                              else "Type part of a tensor name."}.get(scope, "Nothing is in scope."))
        e = {"op": op, "targets": t}
        if op in ("random_zero", "prune"):
            e["fraction"] = self.percent.value() / 100
        if op in ("random_zero", "noise"):
            e["seed"] = self.seed.value()
        if op == "noise":
            e["strength"] = self.strength.value()
        if op == "scale":
            e["factor"] = self.factor.value()
        if op == "fill":
            e["value"] = self.value.value()
        where = {"tensor": t[0], "layer": f"layer {self.layer.value()}",
                 "match": f"tensors matching '{self.match.text().strip()}'", "all": "whole model"}[scope]
        desc = {"random_zero": f"deleted random {self.percent.value():g}%",
                "prune": f"deleted smallest {self.percent.value():g}%",
                "noise": f"noise ×{self.strength.value():g}",
                "scale": f"multiplied by {self.factor.value():g}",
                "fill": f"set to {self.value.value():g}"}[op]
        e["label"] = f"{desc} — {where}"
        return e, sum(self.store.params[x].numel() for x in t), len(t)

    def _apply(self):
        try:
            e, _, _ = self._build_edit()
        except ValueError:
            return  # the Apply button is disabled in this case; nothing to do
        self.result_edit = e
        self.accept()
