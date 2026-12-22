# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Spreadsheet-style view of one tensor. Only the cells on screen are ever read.

Rows and columns in this file are the ones on screen. They are the tensor's own, except for a
one-dimensional tensor, which is folded into rows of WRAP numbers to be readable; `where()` and
`shown_at()` translate. The numbers are read from the store every time they are needed and never
kept: while Compare is answering, the store swaps the original numbers in and out.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import torch
from PySide6.QtCore import (QAbstractTableModel, QEvent, QItemSelection, QItemSelectionModel, QLineF, QModelIndex,
                            QPersistentModelIndex, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal)
from PySide6.QtGui import (QAction, QFont, QFontMetrics, QFontMetricsF, QGuiApplication, QImage, QKeySequence,
                           QLinearGradient, QPainter, QPen, QPixmap, QPolygonF)
from PySide6.QtWidgets import (QAbstractItemView, QApplication, QBoxLayout, QDialog, QDialogButtonBox, QFrame,
                               QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMenu, QPushButton, QStackedWidget,
                               QStyledItemDelegate, QTableView, QVBoxLayout, QWidget)

from . import icons, system, theme
from .edits import FLOAT32_MAX
from .widgets import OPENING, OPENING_TEXT, ElidedLabel, EmptyState

LOCKED_TIP = "Edits are locked while the model is replying"
FORMATS = {"fixed": "%.4f", "sci": "%.3e"}
WRAP = 32               # numbers per row when a one-dimensional tensor is shown
BIG = 1e5               # from here on, "fixed" switches to scientific so columns stay narrow
COPY_LIMIT = 250_000    # numbers in one copy or paste
PASTE_LIMIT = 1_000     # different numbers in one paste (each becomes its own line in a preset)

_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?", re.IGNORECASE)
_POSITION = re.compile(r"\[?\s*(\d+)\s*(?:[,;:\s]\s*(\d+)\s*)?\]?")
_LAYER = re.compile(r"(?:^|\.)(?:layers|h|blocks?)\.(\d+)\.")
_EXPERT = re.compile(r"\.experts\.(\d+)\.")


# ------------------------------------------------------------------------------- numbers as text
def exact_text(v: float) -> str:
    """The shortest text that gives back exactly the same 32-bit number."""
    return str(np.float32(v))


def parse_number(text: str) -> float:
    """What the user typed or pasted, as a number the model can hold. ValueError has a plain reason."""
    t = text.strip().replace("\u2212", "-")
    if not t:
        raise ValueError("Type a number, for example 0.004 or 1e-3.")
    if t.lstrip("+-").lower() in ("nan", "inf", "infinity"):
        raise ValueError("Only ordinary numbers work here. “nan” and “inf” would break the model.")
    if "," in t and ("." in t or t.count(",") > 1):
        raise ValueError("Use one decimal mark and no thousands separators, for example 1234.5.")
    t = t.replace(",", ".")
    if not _NUMBER.fullmatch(t):
        raise ValueError("That isn't a number. Try something like 0.004, -2 or 1e-3.")
    v = float(t)
    if abs(v) > FLOAT32_MAX:
        raise ValueError("That number is too large. The model can hold numbers up to about 3.4e38.")
    if v != 0 and np.float32(v) == 0:
        raise ValueError("That number is too close to 0 for the model to hold. Type 0 if you want zero.")
    return v


# ------------------------------------------------------------------------------- names for people
_PARTS = {
    "self_attn.q_proj": "Attention query", "self_attn.k_proj": "Attention key",
    "self_attn.v_proj": "Attention value", "self_attn.o_proj": "Attention output",
    "self_attn.q_norm": "Attention query norm", "self_attn.k_norm": "Attention key norm",
    "attn.c_attn": "Attention query, key and value", "attn.c_proj": "Attention output",
    "mlp.gate_proj": "Feed-forward gate", "mlp.up_proj": "Feed-forward input",
    "mlp.down_proj": "Feed-forward output", "mlp.gate": "Expert chooser",
    "mlp.c_fc": "Feed-forward input", "mlp.c_proj": "Feed-forward output",
    "input_layernorm": "Norm before attention", "post_attention_layernorm": "Norm after attention",
    "pre_feedforward_layernorm": "Norm before feed-forward",
    "post_feedforward_layernorm": "Norm after feed-forward",
    "ln_1": "Norm before attention", "ln_2": "Norm after attention", "ln_f": "Final norm", "norm": "Final norm",
    "embed_tokens": "Token embeddings", "wte": "Token embeddings", "wpe": "Position embeddings",
    "lm_head": "Next-word scores",
}


def friendly_name(tensor_name: str) -> str:
    """'model.layers.0.self_attn.o_proj.weight' -> 'Layer 0 · Attention output'."""
    layer, expert = _LAYER.search(tensor_name), _EXPERT.search(tensor_name)
    rest = tensor_name[layer.end():] if layer else re.sub(r"^(model|transformer)\.", "", tensor_name)
    if expert:
        rest = re.sub(r"\.experts\.\d+\.", ".", rest)
    rest, _, kind = rest.rpartition(".")
    if kind not in ("weight", "bias") or not rest:
        rest, kind = f"{rest}.{kind}".strip("."), ""
    text = _PARTS.get(rest) or rest.replace("_", " ").replace(".", " · ")
    if expert:
        text += f" (expert {expert.group(1)})"
    if kind == "bias":
        text += " (bias)"
    return f"Layer {layer.group(1)} · {text}" if layer else text


def has_token_rows(name: str) -> bool:
    """True for tables with one row per token (word piece)."""
    parts = name.split(".")
    return parts[-1] == "weight" and parts[-2:-1] in (["embed_tokens"], ["wte"], ["lm_head"])


def token_label(tokenizer, i: int) -> str | None:
    """How token `i` reads in text, in quotes so spaces are visible: 'Ġthe' -> '" the"'."""
    if i >= len(tokenizer):
        return None
    raw = tokenizer.convert_ids_to_tokens(i)
    if raw is None:
        return None
    text = tokenizer.decode([i])
    if raw.startswith("\u2581") and not text.startswith(" "):
        text = " " + text  # SentencePiece drops the leading space when it decodes a single piece
    return json.dumps(text, ensure_ascii=False)


# ---------------------------------------------------------------------------------------- model
def _heat_image(strength: np.ndarray) -> QImage:
    """One pixel per cell: the surface colour tinted by sign and size (-1..1), like theme.heat_color."""
    def rgb(role):
        c = theme.color(role)
        return np.array([c.red(), c.green(), c.blue()], float)

    base = rgb("surface")
    tint = np.where(strength[..., None] > 0, rgb("positive"), rgb("negative"))
    alpha = np.abs(strength)[..., None] * theme.HEATMAP_MAX_ALPHA / 255
    r, g, b = np.moveaxis(np.rint(base + (tint - base) * alpha).astype(np.uint32), -1, 0)
    pixels = (0xFF << 24 | r << 16 | g << 8 | b).astype(np.uint32)
    rows, cols = strength.shape
    return QImage(pixels.tobytes(), cols, rows, cols * 4, QImage.Format_RGB32).copy()


def _outline(chosen: np.ndarray, x0, y0, cw, rh) -> list[QLineF]:
    """Lines just inside every edge between chosen and other cells. `chosen` has one extra cell all round."""
    inner, out = chosen[1:-1, 1:-1], []
    for other, dx, dy in ((chosen[1:-1, :-2], 0, None), (chosen[1:-1, 2:], cw - 1, None),
                          (chosen[:-2, 1:-1], None, 0), (chosen[2:, 1:-1], None, rh - 1)):
        for r, c in np.argwhere(inner & ~other).tolist():
            x, y = x0 + c * cw, y0 + r * rh
            if dy is None:
                x += dx or 1
                out.append(QLineF(x, y, x, y + rh))
            else:
                y += dy or 1
                out.append(QLineF(x, y, x + cw, y))
    return out


def _to_ranges(cells: list[tuple[int, int]]) -> list[list[int]]:
    """Single cells -> as few [r0, r1, c0, c1] rectangles as a simple merge finds."""
    runs = []
    for r, c in sorted(cells):
        if runs and runs[-1][0] == r and runs[-1][3] == c:
            runs[-1][3] = c + 1
        else:
            runs.append([r, r + 1, c, c + 1])
    out, last = [], {}
    for run in runs:
        above = last.get((run[2], run[3]))
        if above and above[1] == run[0]:
            above[1] = run[1]
        else:
            last[run[2], run[3]] = run
            out.append(run)
    return out


def _read_table(text: str) -> list[list[float | None]]:
    """Copied spreadsheet cells -> numbers; empty cells are None. ValueError has a plain reason."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n")
    if not text.strip():
        raise ValueError("There are no copied numbers to paste.")
    if text.count("\t") + text.count("\n") >= COPY_LIMIT:
        raise ValueError(f"That is a very large block. Paste at most {COPY_LIMIT:,} numbers at a time.")
    table = []
    for r, line in enumerate(text.split("\n"), 1):
        table.append([])
        for c, cell in enumerate(line.split("\t"), 1):
            cell = cell.strip().strip('"')
            try:
                table[-1].append(parse_number(cell) if cell else None)
            except ValueError:
                raise ValueError(f"“{cell[:24]}” (row {r}, column {c} of what you copied) isn't a number "
                                 "the model can hold.") from None
    return table


def _differs(a, b):
    return (a != b) & ((a == a) | (b == b))  # nan compared with nan is not a change


class TensorTableModel(QAbstractTableModel):
    stats_changed = Signal()  # the heatmap scale or the size of the numbers changed

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.name: str | None = None
        self.scale = 0.0          # full heatmap colour at ± this; 0 when every number is 0
        self.low = self.high = 0.0
        self.heatmap = True
        self.fmt = "fixed"
        self.on_edit = None
        self.real_shape = (0, 0)  # rows and columns of the tensor itself
        self._shown_original = None

    # ---- shape
    def set_tensor(self, name: str | None):
        self.beginResetModel()
        self.name = name
        self._shown_original = None
        t = self.numbers()
        self.real_shape = tuple(t.shape) if t is not None else (0, 0)
        self._measure(t)
        self.endResetModel()
        self.stats_changed.emit()

    def refresh(self):
        """Numbers changed underneath us (edit, undo, preset, Compare...)."""
        t = self.numbers()
        if t is None:
            return
        if tuple(t.shape) != self.real_shape:
            self.set_tensor(self.name)
            return
        before = self.scale, self.low, self.high
        self._measure(t)
        self.dataChanged.emit(self.index(0, 0), self.index(self.rowCount() - 1, self.columnCount() - 1))
        if before != (self.scale, self.low, self.high):
            self.stats_changed.emit()

    def _measure(self, t):
        self.scale = self.low = self.high = 0.0
        if t is None or not t.numel():
            return
        lo, hi = torch.aminmax(t)
        self.low, self.high = lo.item(), hi.item()
        step = max(1, t.numel() // 200_000)
        while math.gcd(step, t.shape[1]) != 1:  # otherwise the sample would only see a few columns
            step += 1
        sample = t.reshape(-1)[::step].double()
        sample = sample[torch.isfinite(sample)]
        if sample.numel():
            self.scale = 3 * sample.square().mean().sqrt().item()
        if not self.scale and math.isfinite(self.high - self.low):
            self.scale = max(abs(self.low), abs(self.high))  # a few numbers that the sample missed

    def numbers(self) -> torch.Tensor | None:
        """The current numbers as rows and columns, or None when there is nothing to show."""
        return self.store.as_2d(self.name) if self.name in self.store.params else None

    def original_numbers(self) -> torch.Tensor | None:
        """The original numbers, or None if this tensor has no edits. Always asked from the store.

        The store keeps originals in 16 bits and shares an unpacked copy for as long as somebody holds
        it. Holding it here, for the tensor on screen, saves unpacking all of it for every repaint.
        """
        o = self.store.original_2d(self.name) if self.name in self.store.params else None
        self._shown_original = o
        return o

    @property
    def wrapped(self) -> bool:
        return self.real_shape[0] == 1 and self.real_shape[1] > WRAP

    @property
    def count(self) -> int:
        return self.real_shape[0] * self.real_shape[1]

    def rowCount(self, parent=QModelIndex()):
        if parent.isValid():
            return 0
        return -(-self.real_shape[1] // WRAP) if self.wrapped else self.real_shape[0]

    def columnCount(self, parent=QModelIndex()):
        if parent.isValid():
            return 0
        return WRAP if self.wrapped else self.real_shape[1]

    def where(self, r: int, c: int) -> tuple[int, int]:
        """Row and column in the tensor for a cell on screen."""
        return (0, r * WRAP + c) if self.wrapped else (r, c)

    def shown_at(self, r: int, c: int) -> tuple[int, int]:
        """The cell on screen for a row and column in the tensor."""
        return divmod(c, WRAP) if self.wrapped else (r, c)

    def exists(self, r: int, c: int) -> bool:
        """False for the blank cells after the end of a folded tensor."""
        return 0 <= r < self.rowCount() and 0 <= c < self.columnCount() and self.where(r, c)[1] < self.real_shape[1]

    def position(self, r: int, c: int) -> str:
        r, c = self.where(r, c)
        return f"[{c}]" if self.real_shape[0] == 1 else f"[{r}, {c}]"

    # ---- numbers
    def _cut(self, t, r0, r1, c0, c1) -> np.ndarray:
        if not self.wrapped:
            return t[r0:r1, c0:c1].float().numpy()
        flat = t[0, r0 * WRAP:r1 * WRAP].float().numpy()
        gap = (r1 - r0) * WRAP - flat.size
        return np.pad(flat, (0, gap), constant_values=np.nan).reshape(-1, WRAP)[:, c0:c1]

    def block(self, r0, r1, c0, c1) -> tuple[np.ndarray, np.ndarray] | None:
        """Numbers of a block of cells and which of them are edited. Blank cells are nan."""
        t = self.numbers()
        if t is None or tuple(t.shape) != self.real_shape:
            return None  # another model is being opened
        now, orig = self._cut(t, r0, r1, c0, c1), self.original_numbers()
        if orig is None:
            return now, np.zeros(now.shape, bool)
        return now, _differs(now, self._cut(orig, r0, r1, c0, c1))

    def value(self, r, c) -> float:
        return self.numbers()[self.where(r, c)].item()

    def original(self, r, c) -> float:
        o = self.original_numbers()
        return self.value(r, c) if o is None else o[self.where(r, c)].item()

    def is_edited(self, r, c) -> bool:
        return bool(_differs(self.value(r, c), self.original(r, c)))

    def format(self, v: float) -> str:
        return FORMATS["fixed" if self.fmt == "fixed" and abs(v) < BIG else "sci"] % v

    def longest_text(self) -> str:
        """A text at least as wide as any number in this tensor."""
        texts = [self.format(self.low), self.format(self.high), "-0.0000" if self.fmt == "fixed" else "-0.000e-00"]
        if self.fmt == "fixed" and not max(abs(self.low), abs(self.high)) < BIG:
            texts.append(FORMATS["fixed"] % (1 - BIG))
        return max(texts, key=len)

    # ---- Qt model
    def data(self, index, role=Qt.DisplayRole):
        if role not in (Qt.DisplayRole, Qt.EditRole, Qt.ToolTipRole) or self.numbers() is None:
            return None
        r, c = index.row(), index.column()
        if not self.exists(r, c):
            return None
        v = self.value(r, c)
        if role == Qt.DisplayRole:
            return self.format(v)
        if role == Qt.EditRole:
            return v
        real = self.where(r, c)
        tip = f"Position {real[1]}" if self.real_shape[0] == 1 else f"Row {real[0]}, column {real[1]}"
        if self.token_rows:
            token = token_label(self.store.tokenizer, r)
            tip += f"\ntoken: {token}" if token else ""
        tip += f"\nnow: {exact_text(v)}"
        if self.is_edited(r, c):
            tip += f"\noriginal: {exact_text(self.original(r, c))}  (edited)"
        return tip

    @property
    def token_rows(self) -> bool:
        return self.store.tokenizer is not None and bool(self.name) and has_token_rows(self.name)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if self.wrapped:
            return str(section * WRAP) if orientation == Qt.Vertical else f"+{section}"
        if orientation == Qt.Vertical and self.token_rows:
            token = token_label(self.store.tokenizer, section)
            return f"{section}  {token}" if token else str(section)
        return str(section)

    def setData(self, index, value, role=Qt.EditRole):
        return self.on_edit(index, value) if self.on_edit and role == Qt.EditRole else False

    def flags(self, index):
        if not self.exists(index.row(), index.column()):
            return Qt.NoItemFlags
        return Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsEditable


# ------------------------------------------------------------------------------------ cell editor
class NumberEditor(QLineEdit):
    """Edits one cell. Problems are explained in a small note next to it while it stays open."""

    def __init__(self, viewport, index):
        super().__init__(viewport)
        self.cell = QPersistentModelIndex(index)
        self.untouched = ""  # the text that means "nothing changed"
        self.setFont(theme.mono_font())
        self.setStyleSheet(f"border: 2px solid {theme.hex_('accent')}; border-radius: 2px; padding: 0 4px;")
        self.setAccessibleName("New number for this cell")
        self.note = QLabel(viewport)
        self.note.setProperty("role", "note")
        self.note.setWordWrap(True)
        self.note.setFont(QApplication.font())  # not the number font it would inherit from the grid
        self.note.hide()
        self.textEdited.connect(self.note.hide)
        self.destroyed.connect(self.note.deleteLater)

    def explain(self, text: str):
        self.note.setText(text)
        self.setAccessibleDescription(text)
        self.note.show()
        self.place_note()

    def place_note(self):
        """Below the cell, or above it when there is no room."""
        if not self.note.isVisibleTo(self.parentWidget()):
            return
        room = self.parentWidget().rect()
        w = min(300, room.width())
        self.note.setFixedSize(w, self.note.heightForWidth(w))
        y = self.geometry().bottom() + 3
        if y + self.note.height() > room.bottom():
            y = self.y() - self.note.height() - 3
        self.note.move(max(0, min(self.x(), room.right() - w)), y)
        self.note.raise_()

    def hideEvent(self, ev):
        super().hideEvent(ev)
        self.note.hide()


class CellDelegate(QStyledItemDelegate):
    """Opens NumberEditor on a cell. The grid paints the cells itself (see TensorGrid.paintEvent)."""

    def __init__(self, grid):
        super().__init__(grid)
        self.grid = grid
        self.editor: NumberEditor | None = None

    def createEditor(self, parent, option, index):
        self.editor = NumberEditor(parent, index)
        return self.editor

    def destroyEditor(self, editor, index):
        self.editor = None
        super().destroyEditor(editor, index)

    def setEditorData(self, editor, index):
        if not editor.untouched:  # never overwrite what is being typed
            editor.untouched = exact_text(index.data(Qt.EditRole))
            editor.setText(editor.untouched)
            editor.selectAll()

    def setModelData(self, editor, model, index):
        """Qt is about to close the editor, whatever we say: at least don't lose the text silently."""
        if not self.grid.commit_editor():
            self.grid.message.emit(f"“{editor.text()}” was not stored. {self.grid.why_not(editor)}", "warning")

    def updateEditorGeometry(self, editor, option, index):
        rect = QRect(option.rect)
        width = editor.fontMetrics().horizontalAdvance("-1.2345678e-38") + 20
        rect.setWidth(max(rect.width(), width))
        overflow = rect.right() - editor.parentWidget().rect().right()
        if overflow > 0:
            rect.moveLeft(max(min(rect.left(), 0), rect.left() - overflow))
        editor.setGeometry(rect)
        editor.place_note()

    def eventFilter(self, editor, ev):
        kind = ev.type()
        if kind == QEvent.ShortcutOverride and ev.key() == Qt.Key_Escape:
            ev.accept()
            return True
        if kind == QEvent.KeyPress:
            key = ev.key()
            if key == Qt.Key_Escape:
                self.closeEditor.emit(editor, QStyledItemDelegate.RevertModelCache)
                return True
            step = {Qt.Key_Return: (1, 0), Qt.Key_Enter: (1, 0), Qt.Key_Tab: (0, 1), Qt.Key_Backtab: (0, -1)}.get(key)
            if step:
                if self._finish(editor):
                    self.grid.step(*step)
                return True
        if kind == QEvent.FocusOut and editor.isActiveWindow() and ev.reason() != Qt.PopupFocusReason:
            self._finish(editor)
        return False

    def _finish(self, editor) -> bool:
        if not self.grid.commit_editor():
            return False
        self.closeEditor.emit(editor, QStyledItemDelegate.NoHint)
        return True


# ------------------------------------------------------------------------------------- questions
class AskDialog(QDialog):
    """One question with one line to answer it. `check(text)` returns the answer or raises ValueError."""

    def __init__(self, parent, title: str, question: str, check, text: str = ""):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.check = check
        self.answer = None
        lay = QVBoxLayout(self)
        label = QLabel(question)
        label.setWordWrap(True)
        self.edit = QLineEdit(text)
        self.edit.selectAll()
        self.edit.setMinimumWidth(self.fontMetrics().averageCharWidth() * 46)
        label.setBuddy(self.edit)
        self.problem = QLabel()
        self.problem.setProperty("role", "danger")
        self.problem.setWordWrap(True)
        self.problem.setMinimumHeight(2 * self.fontMetrics().height())
        self.edit.textEdited.connect(self.problem.clear)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        for w in (label, self.edit, self.problem, buttons):
            lay.addWidget(w)

    def accept(self):
        try:
            self.answer = self.check(self.edit.text())
        except ValueError as ex:
            self.problem.setText(str(ex))
            self.edit.setFocus()
            return
        super().accept()

    def ask(self):
        """The checked answer, or None when cancelled."""
        return self.answer if self.exec() else None


# ----------------------------------------------------------------------------------------- grid
class GridHeader(QHeaderView):
    """Row and column numbers, highlighted where cells are selected."""

    def __init__(self, orientation, grid):
        super().__init__(orientation, grid)
        self.grid = grid
        self._spans: list[tuple[int, int]] = []
        self.setSectionsClickable(True)
        self.setHighlightSections(False)  # Qt's own highlight asks about every cell of a selected column
        self.setSectionResizeMode(QHeaderView.Fixed)

    def sizeHint(self):
        fm = self.fontMetrics()
        if self.orientation() == Qt.Horizontal:
            return QSize(super().sizeHint().width(), fm.height() + 8)
        m = self.grid.tmodel
        chars = len(str(max(m.count if m.wrapped else m.rowCount(), 100)))
        if m.token_rows:
            chars += 14
        return QSize(fm.horizontalAdvance("0") * chars + 16, super().sizeHint().height())

    def paintEvent(self, ev):
        vertical = self.orientation() == Qt.Vertical
        self._spans = [(t, b) if vertical else (left, r) for t, b, left, r in self.grid.selected_blocks()]
        super().paintEvent(ev)

    def paintSection(self, p, rect, i):
        on = any(a <= i < b for a, b in self._spans)
        p.fillRect(rect, theme.color("selection" if on else "surface_alt"))
        p.setPen(theme.color("border"))
        p.drawLine(rect.topRight(), rect.bottomRight())
        p.drawLine(rect.bottomLeft(), rect.bottomRight())
        p.setPen(theme.color("text" if on else "muted"))
        inside = rect.adjusted(6, 0, -6, 0)
        text = p.fontMetrics().elidedText(self.model().headerData(i, self.orientation()), Qt.ElideRight, inside.width())
        p.drawText(inside, Qt.AlignVCenter | (Qt.AlignLeft if self.orientation() == Qt.Vertical else Qt.AlignHCenter),
                   text)


class TensorGrid(QTableView):
    """Emits edit requests; the main window decides whether to apply them."""

    edit_requested = Signal(dict)
    edits_requested = Signal(list, str)  # several edits that must become ONE undoable step, and its label
    cell_focused = Signal(int, int)
    selection_summary = Signal(str)
    message = Signal(str, str)           # something the user should know, and "info" or "warning"
    busy_changed = Signal()

    PAD = 8  # between a number and the edge of its cell
    NAVIGATION = (Qt.Key_Up, Qt.Key_Down, Qt.Key_Left, Qt.Key_Right, Qt.Key_Home, Qt.Key_End)

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self._locked = False
        self._places: dict[str, tuple[int, int, int, int]] = {}  # tensor -> scroll position and current cell
        self._mostly_edited = False
        self.setLayoutDirection(Qt.LeftToRight)
        self.tmodel = TensorTableModel(store, self)
        self.setHorizontalHeader(GridHeader(Qt.Horizontal, self))
        self.setVerticalHeader(GridHeader(Qt.Vertical, self))
        self.setModel(self.tmodel)
        self.delegate = CellDelegate(self)
        self.setItemDelegate(self.delegate)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
        self.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.setTabKeyNavigation(False)  # Tab leaves the grid, so the keyboard is never trapped in it
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.selectionModel().currentChanged.connect(self._current_changed)
        self._sum_timer = QTimer(self, singleShot=True, interval=80)
        self._sum_timer.timeout.connect(self._emit_summary)
        self.selectionModel().selectionChanged.connect(self._selection_changed)
        self.tmodel.on_edit = self._set_data
        self.tmodel.stats_changed.connect(self._widen_columns)
        self.setAccessibleName("Tensor numbers")
        self._apply_theme()
        theme.bus.changed.connect(self._apply_theme)
        self.busy_changed.connect(self._follow_store)  # a signal, so it also works from a worker thread
        store.on_busy_changed(self._store_busy_changed)

    def _apply_theme(self, _name=""):
        self.setFont(theme.mono_font())
        self.fit_columns()
        self.viewport().update()

    # ---- locking
    @property
    def locked(self) -> bool:
        """No edits right now: the window said so, or a job is using the model."""
        return self._locked or self.store.busy_kind is not None

    @locked.setter
    def locked(self, on: bool):
        self._locked = bool(on)
        self._lock_changed()

    def lock_reason(self) -> str:
        return (self.store.busy_reason or LOCKED_TIP).rstrip(".…")

    def _lock_changed(self):
        editor = self.delegate.editor
        if editor is None:
            return
        if self.locked:
            editor.explain(f"{self.lock_reason()}. What you typed is kept: press Enter when that has finished.")
        else:
            editor.note.hide()

    def _store_busy_changed(self):
        self.busy_changed.emit()

    def _follow_store(self):
        self._lock_changed()
        self.tmodel.refresh()
        self._sum_timer.start()

    def _refuse_if_locked(self) -> bool:
        if self.locked:
            self.message.emit(f"{self.lock_reason()}. Try again when that has finished.", "warning")
        return self.locked

    # ---- showing a tensor
    def show_tensor(self, name):
        """Open a tensor at the top left, or where the user left it."""
        if self.delegate.editor is not None:
            self.commitData(self.delegate.editor)
        if name is None:
            self._places.clear()  # the model is being closed
        elif self.tmodel.name:
            cur = self.currentIndex()
            self._places[self.tmodel.name] = (self.horizontalScrollBar().value(), self.verticalScrollBar().value(),
                                              max(0, cur.row()), max(0, cur.column()))
        self.tmodel.set_tensor(name)
        self.fit_columns()
        self.updateGeometries()  # gives the scroll bars their new ranges now
        x, y, r, c = self._places.get(name, (0, 0, 0, 0))
        if self.tmodel.exists(r, c):
            self.selectionModel().setCurrentIndex(self.tmodel.index(r, c), QItemSelectionModel.NoUpdate)
        self.horizontalScrollBar().setValue(x)
        self.verticalScrollBar().setValue(y)
        self._emit_summary()

    def set_format(self, fmt: str):
        self.tmodel.fmt = fmt
        self.fit_columns()
        self.viewport().update()

    def _needed_width(self) -> int:
        bold = QFont(self.font())
        bold.setBold(True)
        text = self.tmodel.longest_text()
        w = max(QFontMetrics(f).horizontalAdvance(text) for f in (self.font(), bold)) + 2 * self.PAD
        last_header = self.horizontalHeader().fontMetrics().horizontalAdvance(f"+{self.tmodel.columnCount()}") + 14
        return max(w, last_header)

    def _set_width(self, w: int):
        """Change every column, keeping the same column at the left edge."""
        head, bar = self.horizontalHeader(), self.horizontalScrollBar()
        before = head.defaultSectionSize()
        if w != before:
            left = bar.value() / before
            head.setDefaultSectionSize(w)
            self.updateGeometries()
            bar.setValue(round(left * w))

    def fit_columns(self):
        """Make the columns just wide enough for every number in this tensor."""
        self._set_width(self._needed_width())
        self.verticalHeader().setDefaultSectionSize(max(theme.CELL_HEIGHT, QFontMetrics(self.font()).height() + 6))

    def _widen_columns(self):
        """After an edit numbers may be longer. Never narrower here, so the table doesn't jump on undo."""
        self._set_width(max(self.horizontalHeader().defaultSectionSize(), self._needed_width()))

    # ---- painting
    def paintEvent(self, _ev):
        """Paints all visible cells from one block of numbers (Qt's way, cell by cell, is ten times slower)."""
        m = self.tmodel
        cw, rh = self.horizontalHeader().defaultSectionSize(), self.verticalHeader().defaultSectionSize()
        ox, oy = self.horizontalHeader().offset(), self.verticalHeader().offset()
        area = self.viewport().rect()
        p = QPainter(self.viewport())
        p.fillRect(area, theme.color("surface"))
        r0, r1 = oy // rh, min(m.rowCount(), (oy + area.height()) // rh + 1)
        c0, c1 = ox // cw, min(m.columnCount(), (ox + area.width()) // cw + 1)
        got = m.block(r0, r1, c0, c1) if r0 < r1 and c0 < c1 else None
        if got is None:
            return
        now, edited = got
        rows, cols = now.shape
        x0, y0 = c0 * cw - ox, r0 * rh - oy
        box = QRect(x0, y0, cols * cw, rows * rh)

        # 1) heatmap and selection
        with np.errstate(all="ignore"):
            strength = np.nan_to_num(np.clip(now / (m.scale or 1.0), -1, 1)) if m.heatmap else np.zeros(now.shape)
        if m.heatmap:
            p.drawImage(box, _heat_image(strength))
        chosen = np.zeros((rows + 2, cols + 2), bool)  # one extra cell all round, to find the outline
        tint = theme.color("selection", theme.SELECTION_ALPHA)
        for t, b, left, r in self.selected_blocks():
            chosen[max(0, t - r0 + 1):max(0, b - r0 + 1), max(0, left - c0 + 1):max(0, r - c0 + 1)] = True
            p.fillRect(QRect((left - c0) * cw + x0, (t - r0) * rh + y0, (r - left) * cw, (b - t) * rh) & box, tint)

        # 2) grid lines, then blank out what lies beyond the end of a folded tensor
        p.setPen(theme.color("border"))
        p.drawLines([QLineF(x, y0, x, box.bottom()) for x in range(x0 + cw - 1, box.right() + 1, cw)]
                    + [QLineF(x0, y, box.right(), y) for y in range(y0 + rh - 1, box.bottom() + 1, rh)])
        end = cols
        if m.wrapped and r1 == m.rowCount():
            end = min(cols, max(0, m.count - (r1 - 1) * WRAP - c0))
            chosen[rows, end + 1:] = False
            p.fillRect(QRect(x0 + end * cw, y0 + (rows - 1) * rh, (cols - end) * cw, rh), theme.color("surface"))

        # 3) numbers. Edited ones are bold and purple, unless that would shout or be hard to read
        mostly = edited.mean() > 0.5
        if mostly != self._mostly_edited:
            self._mostly_edited = mostly
            self.viewport().update()  # a partial repaint (scrolling) must not leave two styles on screen
        loud = edited & (np.abs(strength) <= theme.EDITED_TEXT_MAX) & (not mostly)
        self._draw_numbers(p, now, loud, end, x0, y0, cw, rh)
        mark = self._edit_mark(rh)
        for r, c in np.argwhere(edited).tolist():
            p.drawPixmap(QPointF(x0 + (c + 1) * cw - 1 - mark.deviceIndependentSize().width(), y0 + r * rh), mark)

        # 4) outline of the selection, and the current cell
        p.setPen(QPen(theme.color("accent"), 2))
        p.drawLines(_outline(chosen, x0, y0, cw, rh))
        cur = self.currentIndex()
        if cur.isValid() and r0 <= cur.row() < r1 and c0 <= cur.column() < c1:
            p.setPen(QPen(theme.color("accent" if self.hasFocus() else "muted"), 2 if self.hasFocus() else 1))
            p.drawRect(QRect(x0 + (cur.column() - c0) * cw, y0 + (cur.row() - r0) * rh, cw - 1, rh - 1)
                       .adjusted(1, 1, -1, -1))

    def _draw_numbers(self, p, now, loud, end, x0, y0, cw, rh):
        bold = QFont(self.font())
        bold.setBold(True)
        plain, zero, special = [], [], []
        rows, cols = now.shape
        last = (rows - 1) * cols + end  # cells after this one don't exist
        fmt, flat_loud = self.tmodel.format, loud.ravel().tolist()
        for i, v in enumerate(now.ravel().tolist()):
            if i >= last:
                break
            (special if flat_loud[i] else zero if v == 0 else plain).append((i, fmt(v)))
        for texts, font, role in ((plain, self.font(), "text"), (zero, self.font(), "zero"),
                                  (special, bold, "edited")):
            p.setFont(font)
            p.setPen(theme.color(role))
            fm = QFontMetricsF(font)
            digit = fm.horizontalAdvance("0")
            same = all(fm.horizontalAdvance(ch) == digit for ch in ".-+e19")  # really a fixed-width font?
            base = y0 + (rh + fm.ascent() - fm.descent()) / 2
            for i, text in texts:
                r, c = divmod(i, cols)
                w = len(text) * digit if same else fm.horizontalAdvance(text)
                p.drawText(QPointF(x0 + (c + 1) * cw - self.PAD - w, base + r * rh), text)

    def _edit_mark(self, rh) -> QPixmap:
        """The corner triangle of an edited cell (so edits don't rely on colour alone)."""
        size, ratio = round(min(8.0, rh / 2.5)), self.devicePixelRatioF()
        pm = QPixmap(round(size * ratio), round(size * ratio))
        pm.setDevicePixelRatio(ratio)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(theme.color("edited"))
        p.drawPolygon(QPolygonF([QPointF(0, 0), QPointF(size, 0), QPointF(size, size)]))
        p.end()
        return pm

    # ---- selection
    def selected_blocks(self) -> list[tuple[int, int, int, int]]:
        """Selected cells on screen as (top, bottom, left, right); the ends are not included."""
        return [(s.top(), s.bottom() + 1, s.left(), s.right() + 1) for s in self.selectionModel().selection()]

    def selected_ranges(self):
        """The selection as [r0, r1, c0, c1] ranges in the tensor's own rows and columns."""
        m = self.tmodel
        if not m.wrapped:
            return [list(b) for b in self.selected_blocks()]
        out = []
        for top, bottom, left, right in self.selected_blocks():
            if (left, right) == (0, WRAP):
                out.append([0, 1, top * WRAP, min(bottom * WRAP, m.count)])
            else:
                out += [[0, 1, r * WRAP + left, min(r * WRAP + right, m.count)]
                        for r in range(top, bottom) if r * WRAP + left < m.count]
        return out

    def selectAll(self):
        m = self.tmodel
        if m.count:
            everything = QItemSelection(m.index(0, 0), m.index(m.rowCount() - 1, m.columnCount() - 1))
            self.selectionModel().select(everything, QItemSelectionModel.ClearAndSelect)

    def _selection_changed(self, *_):
        self._sum_timer.start()
        for w in (self.viewport(), self.horizontalHeader().viewport(), self.verticalHeader().viewport()):
            w.update()

    def _current_changed(self, cur, _prev):
        self.cell_focused.emit(cur.row(), cur.column())

    def summary_text(self) -> str:
        ranges, t = self.selected_ranges(), self.tmodel.numbers()
        if not ranges or t is None:
            return ""
        n = zeros = 0
        total, low, high = 0.0, math.inf, -math.inf
        for r0, r1, c0, c1 in ranges:
            block = t[r0:r1, c0:c1]
            lo, hi = torch.aminmax(block)
            n += block.numel()
            zeros += block.numel() - int(torch.count_nonzero(block))
            low, high = min(low, lo.item()), max(high, hi.item())
            safe = max(-low, high) < 1e30  # adding rows as 32-bit numbers first is 15 times faster
            total += (block.sum(1) if safe else block).sum(dtype=torch.float64).item()
        if n == 1:
            return f"1 number selected · {total:.6g}"
        return (f"{n:,} selected · min {low:.4g} · max {high:.4g} · mean {total / n:.4g} · {zeros:,} zero")

    def _emit_summary(self):
        self.selection_summary.emit(self.summary_text())

    # ---- editing
    def edit(self, index, trigger=QAbstractItemView.AllEditTriggers, event=None):
        wanted = trigger == QAbstractItemView.AllEditTriggers or bool(trigger & self.editTriggers())
        if wanted and self._refuse_if_locked():
            return False
        return super().edit(index, trigger, event)

    def commit_editor(self) -> bool:
        """Store what was typed, if it was changed. False (with the reason next to the cell) if it can't be."""
        editor = self.delegate.editor
        if editor is None or editor.text().strip() == editor.untouched:
            return True
        if self.locked:
            self._lock_changed()
            return False
        problem = self.why_not(editor)
        if problem:
            editor.explain(problem)
            return False
        value = parse_number(editor.text())
        editor.untouched = editor.text().strip()  # Qt may ask again while it closes the editor
        index = QModelIndex(editor.cell)
        if np.float32(value) != np.float32(self.tmodel.value(index.row(), index.column())):
            self.tmodel.setData(index, value)
        return True

    def why_not(self, editor) -> str:
        """Why the typed text can't be stored now, or "" if it can."""
        if self.locked:
            return f"{self.lock_reason()}."
        try:
            parse_number(editor.text())
        except ValueError as ex:
            return str(ex)
        return ""

    def _set_data(self, index, value):
        try:
            value = parse_number(str(value))
        except ValueError:
            return False
        if self.locked:
            return False
        r, c = self.tmodel.where(index.row(), index.column())
        self.edit_requested.emit({"op": "cells", "tensor": self.tmodel.name, "mode": "set",
                                  "value": value, "ranges": [[r, r + 1, c, c + 1]]})
        return True

    def _cells_edit(self, mode, value=None):
        ranges = self.selected_ranges()
        if not ranges or not self.tmodel.name or self._refuse_if_locked():
            return
        e = {"op": "cells", "tensor": self.tmodel.name, "mode": mode, "ranges": ranges}
        if value is not None:
            e["value"] = value
        self.edit_requested.emit(e)

    def _delete(self):
        self._cells_edit("set", 0.0)

    def _restore(self):
        self._cells_edit("restore")

    def _ask_set(self):
        v = AskDialog(self, "Set to value", "New value for the selected numbers:", parse_number, "0").ask()
        if v is not None:
            self._cells_edit("set", v)

    def _ask_scale(self):
        v = AskDialog(self, "Multiply", "Multiply the selected numbers by:", parse_number, "2").ask()
        if v is not None:
            self._cells_edit("scale", v)

    # ---- copy and paste
    def copy(self):
        """Copy the selection as tab-separated text that spreadsheets understand, at full precision."""
        blocks = self.selected_blocks()
        if not blocks or not self.tmodel.name:
            self.message.emit("Select the numbers to copy first.", "info")
            return
        size = sum((b - t) * (r - left) for t, b, left, r in blocks)
        if size > COPY_LIMIT:
            self.message.emit(f"That is {size:,} numbers. Copy at most {COPY_LIMIT:,} at a time.", "warning")
            return
        rows = sorted({i for t, b, _, _ in blocks for i in range(t, b)})
        cols = sorted({i for _, _, left, r in blocks for i in range(left, r)})
        if len(rows) * len(cols) != size:
            self.message.emit("These cells don't line up as a table. Copy one block at a time.", "warning")
            return
        got = self.tmodel.block(rows[0], rows[-1] + 1, cols[0], cols[-1] + 1)
        if got is None:
            return
        picked = got[0][np.ix_(np.array(rows) - rows[0], np.array(cols) - cols[0])]
        lines = []
        for r, numbers in zip(rows, picked):
            have = sum(self.tmodel.exists(r, c) for c in cols) if self.tmodel.wrapped else len(cols)
            lines.append("\t".join(map(str, numbers[:have])))
        QGuiApplication.clipboard().setText("\n".join(lines))
        self.message.emit(f"Copied {len(rows)} × {len(cols)} numbers.", "info")

    def paste(self):
        """Paste tab-separated numbers with their top left corner on the selection, as one step."""
        cur = self.currentIndex()
        blocks = self.selected_blocks()
        if not self.tmodel.name or not (blocks or cur.isValid()) or self._refuse_if_locked():
            return
        try:
            table = _read_table(QGuiApplication.clipboard().text())
            if len(table) == len(table[0]) == 1 and blocks:
                self._cells_edit("set", table[0][0])  # one number fills the whole selection
                return
            top, left = min((t, x) for t, _, x, _ in blocks) if blocks else (cur.row(), cur.column())
            edits, label = self._paste_edits(table, top, left)
        except ValueError as ex:
            self.message.emit(f"{ex} Nothing was changed.", "warning")
            return
        if not edits:
            self.message.emit("These numbers are the same as the ones already there.", "info")
        elif len(edits) == 1:
            self.edit_requested.emit({**edits[0], "label": label})
        else:
            self.edits_requested.emit(edits, label)

    def _paste_edits(self, table, top, left) -> tuple[list[dict], str]:
        """One "cells" edit for each different number, leaving out cells that already hold it."""
        m = self.tmodel
        if m.wrapped and len(table) == 1:  # a long row continues on the next line, as the tensor does
            row = [None] * left + table[0]
            table, left = [row[i:i + WRAP] for i in range(0, len(row), WRAP)], 0
        bottom, right = top + len(table), left + max(map(len, table))
        if bottom > m.rowCount() or right > m.columnCount():
            raise ValueError(f"The copied block is {len(table)} × {right - left} numbers, but only "
                             f"{m.rowCount() - top} × {m.columnCount() - left} fit here.")
        now = m.block(top, bottom, left, right)[0]
        cells: dict[float, list[tuple[int, int]]] = {}
        for r, numbers in enumerate(table):
            for c, v in enumerate(numbers):
                if v is None or np.float32(v) == now[r, c]:
                    continue
                if not m.exists(top + r, left + c):
                    raise ValueError("The copied block reaches past the last number of this tensor.")
                cells.setdefault(v, []).append(m.where(top + r, left + c))
        if len(cells) > PASTE_LIMIT:
            raise ValueError(f"This block has {len(cells):,} different new numbers. WeightPad can paste "
                             f"{PASTE_LIMIT:,} at a time, so paste it in smaller pieces.")
        n = sum(map(len, cells.values()))
        return ([{"op": "cells", "tensor": m.name, "mode": "set", "value": v, "ranges": _to_ranges(at)}
                 for v, at in cells.items()],
                f"pasted {n:,} number{'s' * (n != 1)} into {friendly_name(m.name)}")

    # ---- moving around
    def step(self, down: int, right: int):
        """Move the current cell, as Enter and Tab do after typing a number."""
        cur = self.currentIndex()
        if self.tmodel.exists(cur.row() + down, cur.column() + right):
            self.setCurrentIndex(self.tmodel.index(cur.row() + down, cur.column() + right))

    def go_to_cell(self, row: int, column: int):
        """Select a cell and scroll to it. Rows and columns are the tensor's own."""
        r, c = self.tmodel.shown_at(row, column)
        if self.tmodel.exists(r, c):
            index = self.tmodel.index(r, c)
            self.setCurrentIndex(index)
            self.scrollTo(index, QAbstractItemView.PositionAtCenter)

    def ask_go_to(self):
        """Ctrl+G: ask for a cell and go there."""
        m = self.tmodel
        if not m.count:
            self.message.emit("Open a tensor first.", "info")
            return
        question = "Position (for example 12):" if m.real_shape[0] == 1 else "Row and column (for example 12, 5):"
        if m.token_rows:
            question = "Row and column (for example 12, 5), or a word:"
        cell = AskDialog(self, "Go to cell", question, self.find_cell).ask()
        if cell is not None:
            self.go_to_cell(*cell)

    def find_cell(self, text: str) -> tuple[int, int]:
        """'12, 5', '12' or, in a token table, a word -> row and column. ValueError has a plain reason."""
        rows, cols = self.tmodel.real_shape
        text = text.strip()
        found = _POSITION.fullmatch(text)
        if found:
            a, b = int(found[1]), int(found[2] or 0)
            r, c = (0, a) if rows == 1 and found[2] is None else (a, b)
            if r < rows and c < cols:
                return r, c
            if rows == 1:
                raise ValueError(f"This tensor has positions 0 to {cols - 1:,}.")
            raise ValueError(f"This tensor has rows 0 to {rows - 1:,} and columns 0 to {cols - 1:,}.")
        if not self.tmodel.token_rows or not text:
            raise ValueError("Type a position, for example 12." if rows == 1
                             else "Type a row and a column, for example 12, 5.")
        word = text.strip('"')
        tok = self.store.tokenizer
        pieces = []
        for candidate in dict.fromkeys((word, " " + word.strip())):  # most words are stored with a space in front
            pieces = tok.encode(candidate, add_special_tokens=False)
            if len(pieces) == 1 and pieces[0] < rows:
                return pieces[0], 0
        shown = ", ".join(f"{token_label(tok, i)} (row {i})" for i in pieces[:6])
        raise ValueError(f"The model reads “{word}” as several pieces: {shown}. Type one of those rows.")

    def next_edit(self) -> bool:
        """F8: go to the next edited cell, starting again at the top after the last one."""
        return self._go_to_edit(False)

    def previous_edit(self) -> bool:
        """Shift+F8: go to the edited cell before this one."""
        return self._go_to_edit(True)

    def _go_to_edit(self, backwards: bool) -> bool:
        now = self.tmodel.numbers()
        if now is None:
            self.message.emit("Open a tensor first.", "info")
            return False
        orig = self.tmodel.original_numbers()
        rows = []
        if orig is not None:  # in pieces, to need little memory for big tables
            rows = torch.cat([_differs(now[i:i + 4096], orig[i:i + 4096]).any(1)
                              for i in range(0, now.shape[0], 4096)]).nonzero().flatten().tolist()
        if not rows:
            self.message.emit("No number in this tensor has been changed.", "info")
            return False
        cur = self.currentIndex()
        here = self.tmodel.where(cur.row(), cur.column()) if cur.isValid() else (0, -1)
        pick, ahead = (max, lambda a, b: a < b) if backwards else (min, lambda a, b: a > b)

        def columns(r):
            return _differs(now[r], orig[r]).nonzero().flatten().tolist()

        same_row = [c for c in columns(here[0]) if ahead(c, here[1])]
        other_rows = [r for r in rows if ahead(r, here[0])]
        if same_row:
            cell = here[0], pick(same_row)
        else:
            r = pick(other_rows or rows)
            cell = r, pick(columns(r))
            if cell == here:
                self.message.emit("This is the only changed number in this tensor.", "info")
            elif not other_rows:
                self.message.emit("Continued from the bottom." if backwards else "Continued from the top.", "info")
        self.go_to_cell(*cell)
        return True

    # ---- keyboard and mouse
    def keyPressEvent(self, ev):
        key, ctrl = ev.key(), bool(ev.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier))
        if ev.matches(QKeySequence.Delete) or key == Qt.Key_Backspace:
            self._delete()
        elif ev.matches(QKeySequence.Copy):
            self.copy()
        elif ev.matches(QKeySequence.Paste):
            self.paste()
        elif key == Qt.Key_G and ev.modifiers() == Qt.ControlModifier:
            self.ask_go_to()
        elif key == Qt.Key_F8:
            self._go_to_edit(bool(ev.modifiers() & Qt.ShiftModifier))
        elif key in (Qt.Key_Return, Qt.Key_Enter) and not ctrl:
            self._edit_current()
        elif ev.text() and ev.text() in "0123456789.,-+\u2212" and not ctrl:
            self._edit_current(ev.text())
        else:
            super().keyPressEvent(ev)

    def _edit_current(self, typed: str = ""):
        cur = self.currentIndex()
        if not cur.isValid():
            return
        self.scrollTo(cur)
        self.edit(cur)
        if typed and self.delegate.editor is not None:
            self.delegate.editor.setText(typed)

    def keyboardSearch(self, _text):
        """Qt would search every row for the typed letter, which takes seconds and finds nothing useful."""

    def moveCursor(self, action, modifiers):
        m, cur = self.tmodel, self.currentIndex()
        edge = {QAbstractItemView.MoveUp: (0, cur.column()), QAbstractItemView.MoveLeft: (cur.row(), 0),
                QAbstractItemView.MoveDown: (m.rowCount() - 1, cur.column()),
                QAbstractItemView.MoveRight: (cur.row(), m.columnCount() - 1)}.get(action)
        if edge and cur.isValid() and modifiers & Qt.ControlModifier:
            index = m.index(*edge)
        else:
            index = super().moveCursor(action, modifiers)
        if index.isValid() and not m.exists(index.row(), index.column()):
            index = m.index(*m.shown_at(0, m.count - 1))  # blank cells after the end of a folded tensor
        return index

    def selectionCommand(self, index, event=None):
        if (event is not None and event.type() == QEvent.KeyPress and event.key() in self.NAVIGATION
                and event.modifiers() & Qt.ControlModifier):
            # as in a spreadsheet, Ctrl+Arrow and Ctrl+Home also select the cell they go to
            return (QItemSelectionModel.SelectCurrent if event.modifiers() & Qt.ShiftModifier
                    else QItemSelectionModel.ClearAndSelect)
        return super().selectionCommand(index, event)

    def mousePressEvent(self, ev):
        editor = self.delegate.editor
        if editor is not None:
            if not self.commit_editor():
                editor.setFocus()  # the note next to it says why
                return
            self.closeEditor(editor, QStyledItemDelegate.NoHint)
        super().mousePressEvent(ev)

    def _menu(self, pos):
        if not self.tmodel.name:
            return
        m = QMenu(self)
        m.setToolTipsVisible(True)
        chosen = bool(self.selected_blocks())
        for text, icon, slot, edits, on, keys in (
                ("Delete (set to 0)", "trash", self._delete, True, chosen, "Del"),
                ("Set to value…", "plus", self._ask_set, True, chosen, ""),
                ("Multiply by…", "tools", self._ask_scale, True, chosen, ""),
                ("Restore original values", "revert", self._restore, True, chosen, ""),
                (None,) * 6,
                ("Copy", "copy", self.copy, False, chosen, "Ctrl+C"),
                ("Paste", "load", self.paste, True, True, "Ctrl+V"),
                (None,) * 6,
                ("Go to cell…", "search", self.ask_go_to, False, True, "Ctrl+G"),
                ("Next edited cell", "arrow-down", self.next_edit, False, True, "F8")):
            if text is None:
                m.addSeparator()
                continue
            a = QAction(icons.icon(icon), text + (f"\t{system.keys(keys)}" if keys else ""), m)
            a.triggered.connect(slot)
            a.setEnabled(on and not (edits and self.locked))
            if edits and self.locked:
                a.setToolTip(self.lock_reason())
            m.addAction(a)
        m.exec(self.viewport().mapToGlobal(pos))


# --------------------------------------------------------------------------------------- panel
class HeatmapLegend(QWidget):
    """Colour bar explaining the heatmap: blue = negative, orange = positive."""

    BAR = 10

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scale = 0.0
        self.setToolTip("Cell colour shows sign and size: blue = negative, orange = positive.\n"
                        "Full colour at ± the value shown (3× the tensor's typical size).")
        theme.bus.changed.connect(self._retheme)
        self._fit_text()

    def _fit_text(self):
        fm = self.fontMetrics()
        self.setFixedHeight(self.BAR + fm.height() + 5)
        self.setMinimumWidth(fm.horizontalAdvance("+0.0000000+1.23e-05") + 24)

    def changeEvent(self, ev):
        super().changeEvent(ev)
        if ev.type() in (QEvent.FontChange, QEvent.StyleChange):
            self._fit_text()

    def _retheme(self, _name=""):
        self.update()

    def set_scale(self, s: float):
        self.scale = s
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        fm = p.fontMetrics()
        bar = QRectF(4, 2, self.width() - 8, self.BAR)
        g = QLinearGradient(bar.topLeft(), bar.topRight())
        g.setColorAt(0.0, theme.heat_color(-1.0))
        g.setColorAt(0.5, theme.color("surface"))
        g.setColorAt(1.0, theme.heat_color(1.0))
        p.setPen(theme.color("border"))
        p.setBrush(g)
        p.drawRoundedRect(bar, 3, 3)
        p.setPen(theme.color("muted"))
        y = int(bar.bottom()) + fm.ascent() + 2
        p.drawText(int(bar.center().x() - fm.horizontalAdvance("0") / 2), y, "0")
        if self.scale:  # when every number is 0 there is no range to show
            hi = f"+{self.scale:.3g}"
            p.drawText(int(bar.left()), y, f"\u2212{self.scale:.3g}")
            p.drawText(int(bar.right() - fm.horizontalAdvance(hi)), y, hi)


class Line(ElidedLabel):
    """One line that loses its end, not its middle, when space is short: the layer number comes first."""

    def _elide(self):
        QLabel.setText(self, self.fontMetrics().elidedText(self._full, Qt.ElideRight, max(10, self.width())))


class GridPanel(QWidget):
    """Grid plus its header (names, legend, View menu), empty state, and a strip about the selection."""

    help_requested = Signal()
    models_requested = Signal()

    LEGEND_FROM = 76     # in letters: narrower than this, the legend would squeeze the title
    ONE_LINE_FROM = 100  # and narrower than this, the strip at the bottom uses two lines

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.grid = TensorGrid(store)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 12, 12, 8)  # as in the other tabs, so nothing jumps when they change
        lay.setSpacing(8)

        self.head = QWidget()
        head = QHBoxLayout(self.head)
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(12)
        names = QVBoxLayout()
        names.setSpacing(1)
        self.title = Line()
        self.title.setProperty("role", "title")
        self.subtitle = Line()
        self.subtitle.setProperty("role", "muted")
        self.subtitle.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.shape_chip = QLabel()
        self.shape_chip.setProperty("role", "chip")
        names.addWidget(self.title)
        names.addWidget(self.subtitle)
        self.legend = HeatmapLegend()
        self.view_btn = QPushButton("View")
        self.view_btn.setProperty("role", "menu")
        self.view_btn.setToolTip("How the numbers are shown")
        self.view_btn.setMenu(self._make_view_menu())
        head.addLayout(names, 1)
        for w in (self.shape_chip, self.legend, self.view_btn):
            head.addWidget(w, 0, Qt.AlignVCenter)
        lay.addWidget(self.head)

        self.stack = QStackedWidget()
        self.empty = self._make_empty_state()
        self.set_no_model(True)
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.grid)
        lay.addWidget(self.stack, 1)

        self.strip = QFrame()
        self.strip.setProperty("role", "strip")
        sl = QVBoxLayout(self.strip)
        sl.setContentsMargins(8, 4, 8, 4)
        sl.setSpacing(2)
        self.notice = QLabel()
        self.notice.setWordWrap(True)
        self.notice.hide()
        self.summary = Line()
        self.cell_info = Line()
        self.strip_row = QBoxLayout(QBoxLayout.LeftToRight)
        self.strip_row.setSpacing(2)
        for label, share in ((self.summary, 3), (self.cell_info, 2)):
            label.setProperty("role", "muted")
            self.strip_row.addWidget(label, share)
        sl.addWidget(self.notice)
        sl.addLayout(self.strip_row)
        lay.addWidget(self.strip)
        self._notice_timer = QTimer(self, singleShot=True, interval=7000)
        self._notice_timer.timeout.connect(self.notice.hide)

        self.grid.selection_summary.connect(self._summary)
        self.grid.cell_focused.connect(self.update_cell_info)
        self.grid.message.connect(self.show_notice)
        self.grid.tmodel.stats_changed.connect(self._show_scale)
        self.grid.tmodel.dataChanged.connect(self._numbers_changed)
        self.show_tensor(None)

    def _make_view_menu(self) -> QMenu:
        """`fmt_btn` and `heatmap` are checkable, so the window's own menu can stay in step with them."""
        menu = QMenu(self)
        menu.setToolTipsVisible(True)
        self.heatmap = menu.addAction("Heatmap colours")
        self.heatmap.setToolTip("Tint cells by sign and size")
        self.heatmap.setCheckable(True)
        self.heatmap.setChecked(True)
        self.heatmap.toggled.connect(self._toggle_heatmap)
        self.fmt_btn = menu.addAction("Scientific notation (1.2e-3)")
        self.fmt_btn.setToolTip("Useful for very small values")
        self.fmt_btn.setCheckable(True)
        self.fmt_btn.toggled.connect(self._toggle_format)
        menu.addSeparator()
        self.fit_btn = menu.addAction("Fit column widths")
        self.fit_btn.setToolTip("Make the columns just wide enough for the numbers")
        self.fit_btn.triggered.connect(self.grid.fit_columns)
        return menu

    def _make_empty_state(self):
        w = EmptyState()
        self.choose_btn = QPushButton("Choose a model")
        self.choose_btn.setProperty("role", "primary")
        self.choose_btn.clicked.connect(self.models_requested)
        self.help_btn = QPushButton("Show me how")
        self.help_btn.clicked.connect(self.help_requested)
        for b in (self.choose_btn, self.help_btn):
            w.buttons.addWidget(b, 0, Qt.AlignCenter)
        return w

    def set_no_model(self, none: bool):
        """Empty state: 'choose a model' when nothing is open, 'opening' while one loads, else 'pick a tensor'."""
        self.no_model = none
        opening = none and self.store.busy_kind == "load"
        if opening:
            self.empty.show_text("model", OPENING, OPENING_TEXT)
        elif none:
            self.empty.show_text("model", "No model open",
                                 "Choose a model to explore. WeightPad can download a small one for you, or open a "
                                 ".gguf file or model folder you already have.\n"
                                 "You can also drop a model file onto this window.")
        else:
            self.empty.show_text("tensor", "Pick a tensor to see its numbers",
                                 "Click any table in the list on the left.\n"
                                 "Then select cells and press Delete to set them to 0, type a new value, "
                                 "or right-click for more. Tools → Bulk tools changes many numbers at once.")
        self.choose_btn.setVisible(none and not opening)
        self.help_btn.setVisible(not opening)

    def _toggle_heatmap(self, on):
        self.grid.tmodel.heatmap = on
        self.grid.viewport().update()
        self._arrange()

    def _toggle_format(self, on):
        self.grid.set_format("sci" if on else "fixed")

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._arrange()

    def _arrange(self):
        """Show the legend only when it means something and there is room for it."""
        letters = self.width() / max(1, self.fontMetrics().averageCharWidth())
        self.legend.setVisible(bool(self.grid.tmodel.name) and self.heatmap.isChecked()
                               and letters >= self.LEGEND_FROM)
        self.strip_row.setDirection(QBoxLayout.LeftToRight if letters >= self.ONE_LINE_FROM
                                    else QBoxLayout.TopToBottom)

    def show_tensor(self, name):
        self.grid.show_tensor(name)
        has = bool(name)
        self.stack.setCurrentWidget(self.grid if has else self.empty)
        self.head.setVisible(has)
        self.strip.setVisible(has)
        self.notice.hide()
        self._arrange()
        if has:
            p = self.store.params[name]
            self.title.setText(friendly_name(name))
            self.subtitle.setText(name)
            self.shape_chip.setText(" × ".join(map(str, p.shape)))
            tip = f"Shape of this table: {p.numel():,} numbers"
            if self.grid.tmodel.wrapped:
                tip += f"\nIt is one long list, shown here in rows of {WRAP}."
            if self.grid.tmodel.token_rows:
                tip += "\nRows are tokens: the row header shows each word piece."
            self.shape_chip.setToolTip(tip)
        else:
            self.cell_info.setText("")

    def show_notice(self, text: str, kind: str = "info"):
        """A message above the selection line, for a few seconds."""
        self.notice.setText(text)
        self.notice.setProperty("role", "warning" if kind == "warning" else "")
        theme.repolish(self.notice)
        self.notice.setAccessibleName(text)
        self.notice.show()
        self._notice_timer.start()

    def _show_scale(self):
        self.legend.set_scale(self.grid.tmodel.scale)

    def _summary(self, text):
        self.summary.setText(text or "Select cells to see their stats")

    def update_cell_info(self, r, c):
        m = self.grid.tmodel
        if m.numbers() is None or not m.exists(r, c):
            self.cell_info.setText("")
            return
        text = f"{m.position(r, c)}  {exact_text(m.value(r, c))}"
        if m.is_edited(r, c):
            text += f"  (was {exact_text(m.original(r, c))})"
        self.cell_info.setText(text)

    def _numbers_changed(self, *_):
        cur = self.grid.currentIndex()
        self.update_cell_info(cur.row(), cur.column())

    def refresh(self):
        """Call after any change to the numbers, and when a model starts or stops loading."""
        if self.no_model:
            self.set_no_model(True)
        self.grid.tmodel.refresh()
        self.grid._emit_summary()
