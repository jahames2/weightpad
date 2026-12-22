# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The "Map" tab: the whole model at a glance, one tile per tensor and one row per layer.

Text goes in at the top and passes every layer on its way down. Tiles are coloured by how much each tensor
changed or, after set_scores(), by how much each layer matters.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import SimpleNamespace

from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFontMetricsF, QLinearGradient, QPainter, QPen
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QLabel, QPushButton, QScrollArea, QVBoxLayout, QWidget

from . import theme
from .center_tabs import ChartCard, Measurement, View
from .charts import Chart, _cross, _text, _wrapped
from .diff import TensorDiff, diff_all_steps
from .diff_view import plural, size_text, strength
from .experiment_page import fingerprint
from .grid_view import friendly_name
from .model_store import is_norm, layer_of
from .reference import Names, names_of
from .stats import show

PAD = 12
SMALL = 0.38            # width of a bias (or of one expert of many) next to that of a full tile
ROW_MIN, ROW_MAX = 11, 48
TILE_MIN = 20           # width of a full tile; a map that needs more room than there is can be scrolled
STRIP_MIN = 96          # width of a tile outside the layers, which has its name above it
GROUPS = ("Attention", "Feed-forward", "Norms", "Other")
# How far a tensor has moved from its original, as a share of its size, and how strong its colour is then
STEPS = ((0.01, 0.26, "under 1%"), (0.10, 0.46, "1 to 10%"), (0.50, 0.70, "10 to 50%"), (math.inf, 1.0, "over 50%"))

_SHORT = {"q_proj": "Query", "k_proj": "Key", "v_proj": "Value", "o_proj": "Output", "c_attn": "Q, K, V",
          "qkv_proj": "Q, K, V", "query_key_value": "Q, K, V", "dense": "Output", "out_proj": "Output",
          "gate_proj": "Gate", "up_proj": "Input", "down_proj": "Output", "gate_up_proj": "Gate + in",
          "c_fc": "Input", "c_proj": "Output", "fc1": "Input", "fc2": "Output", "q_norm": "Query", "k_norm": "Key"}
_ORDINALS = ("1st", "2nd", "3rd")


# ------------------------------------------------------------------------ arrangement
@dataclass
class Column:
    key: str     # the tensor's name without its layer
    group: str
    label: str   # "" for a small one: it belongs to the tile on its left
    small: bool


@dataclass
class Layout:
    before: list[str] = field(default_factory=list)            # tensors ahead of the first layer
    columns: list[Column] = field(default_factory=list)
    layers: dict[int, dict[str, str]] = field(default_factory=dict)  # layer -> column key -> tensor
    after: list[str] = field(default_factory=list)


def group_of(rest: str) -> str:
    if is_norm(rest):
        return "Norms"
    if "attn" in rest or "attention" in rest:
        return "Attention"
    if any(word in rest for word in ("mlp", "feed_forward", "ffn", "experts", "moe")):
        return "Feed-forward"
    return "Other"


def arrange(names: list[str]) -> Layout:
    out, columns = Layout(), {}
    for name in names:
        layer = layer_of(name)
        if layer is None:
            (out.after if out.layers else out.before).append(name)
            continue
        rest = name.split(f".{layer}.", 1)[1]
        out.layers.setdefault(layer, {})[rest] = name
        columns.setdefault(rest, None)
    norms = 0
    for group in GROUPS:
        for rest in (r for r in columns if group_of(r) == group):
            module, _, kind = rest.rpartition(".")
            small = ".experts." in rest or kind == "bias" and f"{module}.weight" in columns
            label = ""
            if not small:
                part = (module or rest).rpartition(".")[2]
                label = _SHORT.get(part, "")
                if not label and group == "Norms":
                    label = _ORDINALS[norms] if norms < len(_ORDINALS) else f"{norms + 1}th"
                    norms += 1
                label = label or part.replace("_", " ").capitalize()
            out.columns.append(Column(rest, group, label, small))
    # a bias goes next to its weight, however the model lists them
    place = {c.key: i for i, c in enumerate(out.columns)}
    out.columns.sort(key=lambda c: (GROUPS.index(c.group), place.get(c.key[:-4] + "weight", place[c.key])
                                    if c.key.endswith("bias") else place[c.key], c.key.endswith("bias")))
    out.layers = dict(sorted(out.layers.items()))
    return out


# ----------------------------------------------------------------------------- colours
def _mix(a: str, b: str, share: float) -> QColor:
    x, y = theme.color(a).getRgb()[:3], theme.color(b).getRgb()[:3]
    return QColor(*(round(p + (q - p) * share) for p, q in zip(x, y)))


def change_color(d: TensorDiff | None) -> QColor:
    if d is None or not d.changed:
        return theme.color("raised")
    return _mix("raised", "edited", next(share for limit, share, _text in STEPS if strength(d) < limit
                                         or limit == math.inf))


def score_color(share: float) -> QColor:
    """share: 0 for a layer that doesn't matter, 1 for the one that matters most."""
    return _mix("raised", "ai", 0.08 + 0.92 * max(0.0, min(1.0, share)))


# --------------------------------------------------------------------------------- map
class MapChart(Chart):
    """The tiles. Mark numbers are places in `names`: embeddings, then layer by layer, then the output."""

    moved = Signal(QRectF)  # the keyboard went to the tile in this rectangle

    def __init__(self, **kw):
        self.layout_ = Layout()
        self.names: list[str] = []
        self.shapes: dict[str, tuple[int, ...]] = {}
        self.diffs: dict[str, TensorDiff] | None = None  # None: not measured yet
        self.scores: dict[int, float | None] | None = None
        self.current: str | None = None
        self.sides = Names()
        self.outdated = False
        self._lines: list[list[int]] = []
        super().__init__(empty_text="This model has no tensors.", click_hint="Click to open it", **kw)
        self.setAccessibleName("Map of the model")

    def set_model(self, shapes: dict[str, tuple[int, ...]]):
        self.shapes, self.layout_ = shapes, arrange(list(shapes))
        a = self.layout_
        order = {c.key: i for i, c in enumerate(a.columns)}
        rows = [[row[key] for key in sorted(row, key=order.get)] for row in a.layers.values()]
        self.names = [*a.before, *(name for row in rows for name in row), *a.after]
        self.diffs, self._cursor = None, None
        self._changed()

    def show_changes(self, diffs: dict[str, TensorDiff] | None, outdated: bool = False, sides: Names = Names()):
        """`outdated` fades the colours that are there until new ones arrive."""
        if diffs is not self.diffs or outdated != self.outdated or sides != self.sides:
            self.diffs, self.outdated, self.sides = diffs, outdated, sides
            self._forget()
            self._describe()

    def show_scores(self, scores: dict[int, float | None] | None):
        self.scores = scores
        self._forget()
        self._describe()

    def show_current(self, name: str | None):
        if name != self.current:
            self.current = name
            self._forget()

    # --- what the tiles say
    def count(self):
        return len(self.names)

    def _change_rows(self, name):
        if self.diffs is None or self.outdated:
            return [(None, "", "being measured…")]
        d = self.diffs[name]
        if not d.changed:
            return [(None, "", f"the same as in {self.sides.said('original')}" if self.sides.second else "not changed")]
        rows = [("edited", "All" if d.changed == d.count else f"{d.changed:,} of {d.count:,}",
                 "numbers differ" if self.sides.second else "numbers changed")]
        size, other = size_text(d), self.sides.said("original")
        rows.append((None, "", f"in {other} it is all 0" if self.sides.second else "the original was all 0")
                    if size == "was all 0" else (None, "", "it can't be measured how far") if size == "broken" else
                    (None, size, f"away from {other}"))
        if d.nonfinite:
            rows.append(("danger", f"{d.nonfinite:,}", "now broken (NaN or infinity)"))
        return rows

    def _score_rows(self, name):
        layer = layer_of(name)
        if layer not in self.scores:
            return [(None, "", "importance was not measured here")]
        v = self.scores[layer]
        if v is None:
            return [("danger", "", "without this layer the model breaks")]
        rows = [("ai", show(v), "importance of the layer")]
        if v < 0:
            rows.append((None, "", "the model did slightly better without it"))
        return rows

    def details(self, i):
        name = self.names[i]
        shape = self.shapes[name]
        rows = [(None, " × ".join(map(str, shape)) or "1", f"= {math.prod(shape):,} numbers"
                 if len(shape) > 1 else plural(math.prod(shape), "number").split()[1])]
        rows += self._change_rows(name) if self.scores is None else self._score_rows(name)
        return friendly_name(name), rows + [(None, "", name)]

    def summary(self):
        text = f"Map of {plural(self.count(), 'tensor')} in {plural(len(self.layout_.layers), 'layer')}."
        if self.diffs is not None and not self.outdated:
            text += (f" {sum(d.changed > 0 for d in self.diffs.values()):,} "
                     + (f"differ from {self.sides.said('original')}." if self.sides.second else "changed."))
        return text

    # --- where they are
    def _strips(self, w: float) -> int:
        """How many tiles fit side by side above or below the layers."""
        return max(1, int((w - 2 * PAD) // STRIP_MIN))

    def _heights(self, w: float) -> SimpleNamespace:
        """The height of everything except the layers themselves."""
        line, a = self._metrics().height(), self.layout_
        tile = max(22.0, line)
        strip = line + 4 + tile + 10
        rows = [-(-len(part) // self._strips(w)) for part in (a.before, a.after)]
        head = 2 * line + 10 if a.layers else 0
        return SimpleNamespace(line=line, tile=tile, strip=strip, head=head,
                               rest=2 * PAD + sum(rows) * strip + head + (12 if a.layers and a.after else 0))

    def _left(self) -> float:
        fm = self._metrics()
        widest = max(map(str, self.layout_.layers), key=len, default="")
        return PAD + max(fm.horizontalAdvance("Layer"), fm.horizontalAdvance(widest)) + 10

    def _shares(self) -> float:
        return sum(SMALL if c.small else 1.0 for c in self.layout_.columns)

    def _groups(self) -> int:
        return len({c.group for c in self.layout_.columns})

    GROUP_GAP, LEAST_GAP = 18, 8  # between two groups, and what is left of it in a narrow window

    def _least_width(self) -> float:
        """What tiles need that can still be pointed at."""
        gaps = max(0, self._groups() - 1) * self.LEAST_GAP
        return max(280.0, self._left() + PAD + gaps + self._shares() * TILE_MIN)

    def _group_gap(self, w: float) -> float:
        spare = (w - self._least_width()) / max(1, self._groups() - 1)
        return max(self.LEAST_GAP, min(self.GROUP_GAP, self.LEAST_GAP + spare / 2))

    def minimumSizeHint(self):
        w = self._least_width()
        return QSize(math.ceil(w), math.ceil(self._heights(w).rest + len(self.layout_.layers) * ROW_MIN))

    def sizeHint(self):
        return self.minimumSizeHint()

    def _place(self, w, h):
        a, m = self.layout_, self._heights(w)
        g = SimpleNamespace(w=w, h=h, title=None, key=[], rects=[], lines=[], names=[], heads=[], numbers=[],
                            bands=[])
        y = self._place_strip(g, a.before, PAD, m, w)
        if a.layers:
            y = self._place_layers(g, y, h - m.rest, w, m)
        self._place_strip(g, a.after, y + 12 if a.layers else y, m, w)
        self._lines = g.lines
        return g

    def _place_strip(self, g, names, y, m, w):
        """Tiles that belong to no layer, each with its name above it. Returns where the next thing starts."""
        most = self._strips(w)
        for start in range(0, len(names), most):
            part = names[start:start + most]
            width = (w - 2 * PAD + 6) / len(part)
            line = []
            for i, name in enumerate(part):
                x = PAD + i * width
                g.names.append((QRectF(x, y, width - 8, m.line), friendly_name(name)))
                line.append(len(g.rects))
                g.rects.append(QRectF(round(x), round(y + m.line + 4), round(width - 6), round(m.tile)))
            g.lines.append(line)
            y += m.strip
        return y

    def _place_layers(self, g, y, room, w, m):
        """`room`: the height there is for all layers together."""
        a, left, group_gap = self.layout_, self._left(), self._group_gap(w)
        unit = (w - left - PAD - (self._groups() - 1) * group_gap) / self._shares()
        gap = 4 if unit >= 40 else 2
        unit += gap / self._shares()  # there is no gap after the last tile
        x, group, spans = left, None, {}
        for c in a.columns:
            if group not in (None, c.group):
                x += group_gap
            group, width = c.group, unit * (SMALL if c.small else 1.0)
            spans[c.key] = (x, x + width - gap)
            first = next((r for r in g.heads if r[1] == c.group), None)
            if first:
                first[0].setRight(x + width - gap)
            else:
                g.heads.append((QRectF(x, y, width - gap, m.line), c.group, []))
            if c.label:
                g.heads[-1][2].append([QRectF(x, y + m.line + 4, width - gap, m.line), c.label])
            elif g.heads[-1][2]:  # its small neighbours lend their room to the name
                g.heads[-1][2][-1][0].setRight(x + width - gap)
            x += width
        g.layer_word = QRectF(PAD, y + m.line + 4, left - PAD - 10, m.line)
        y += m.head
        row = max(ROW_MIN, min(ROW_MAX, room / len(a.layers)))
        between = 4 if row >= 24 else 3 if row >= 16 else 2
        every = next(n for n in (1, 2, 5, 10, 20, 50) if n * row >= m.line or n == 50)
        for i, (layer, tensors) in enumerate(a.layers.items()):
            top, line = y + i * row, []
            for c in a.columns:
                if c.key in tensors:
                    x0, x1 = spans[c.key]
                    line.append(len(g.rects))
                    g.rects.append(QRectF(round(x0), round(top), max(3, round(x1) - round(x0)),
                                          max(3, round(top + row - between) - round(top))))
            g.lines.append(line)
            g.bands.append((QRectF(PAD - 4, top - between / 2, w - 2 * PAD + 8, row), line))
            if i % every == 0:
                g.numbers.append((QRectF(PAD, top + (row - between - m.line) / 2, left - PAD - 10, m.line), str(layer)))
        return y + len(a.layers) * row

    # --- drawing
    def _tile_color(self, name) -> QColor:
        if self.scores is not None:
            v = self.scores.get(layer_of(name), 0.0)
            if v is None:
                return _mix("raised", "danger", 0.45)
            top = max((s for s in self.scores.values() if s is not None), default=0.0)
            return score_color(v / top if top > 0 else 0.0) if layer_of(name) in self.scores else theme.color("raised")
        color = change_color(self.diffs[name] if self.diffs else None)
        if self.outdated:
            color.setAlpha(90)
        return color

    def _is_broken(self, name) -> bool:
        if self.scores is not None:
            return self.scores.get(layer_of(name), 0.0) is None
        return bool(self.diffs and self.diffs[name].nonfinite)

    def _draw(self, p, g):
        fm = self._metrics()
        for r, text in g.names:
            p.setPen(theme.color("muted"))
            _text(p, r, Qt.AlignLeft | Qt.AlignVCenter, fm.elidedText(text, Qt.ElideRight, r.width()))
        for r, group, labels in g.heads:
            p.setFont(self._font(bold=True, smaller=1))
            p.setPen(theme.color("text"))
            bold = QFontMetricsF(p.font())
            r = r.adjusted(0, 0, self.LEAST_GAP - 2, 0)  # a long name may reach into the gap beside its group
            if group == "Feed-forward" and bold.horizontalAdvance(group) > r.width():
                group = "MLP"  # as the filter in the list of tensors calls it
            _text(p, r, Qt.AlignLeft | Qt.AlignVCenter, bold.elidedText(group, Qt.ElideRight, r.width()))
            p.setFont(self._font(smaller=1))
            p.setPen(theme.color("muted"))
            if all(fm.horizontalAdvance(text) <= room.width() + 1 for room, text in labels):
                for room, text in labels:  # all or none: half a row of names would only confuse
                    _text(p, room, Qt.AlignLeft | Qt.AlignVCenter, text)
        if g.numbers:
            p.setPen(theme.color("muted"))
            _text(p, g.layer_word, Qt.AlignRight | Qt.AlignVCenter, "Layer")
            for r, text in g.numbers:
                _text(p, r, Qt.AlignRight | Qt.AlignVCenter, text)
        for name, r in zip(self.names, g.rects):
            self._draw_tile(p, name, r)

    def _draw_tile(self, p, name, r: QRectF):
        radius = min(4.0, r.height() / 3, r.width() / 3)
        p.setPen(QPen(theme.color("border"), 1))
        p.setBrush(self._tile_color(name))
        p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)
        if self._is_broken(name):
            _cross(p, r.center(), min(4.0, r.height() / 2 - 2, r.width() / 2 - 2))
        if name == self.current:
            p.setPen(QPen(theme.color("accent"), 2))
            p.setBrush(Qt.NoBrush)
            p.drawRoundedRect(r.adjusted(-1, -1, 1, 1), radius + 1, radius + 1)

    def _draw_active(self, p, g, i):
        r = g.rects[i]
        band = next((band for band, line in g.bands if i in line), None)
        if band is not None:
            p.setPen(Qt.NoPen)
            p.setBrush(theme.color("text", 22))
            p.drawRoundedRect(band, 4, 4)
        p.setPen(QPen(theme.color("text"), 2))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(r.adjusted(-1, -1, 1, 1), 4, 4)

    def _anchor(self, g, i):
        return g.rects[i].center()

    def _mark_at(self, g, x, y):
        """The gaps between tiles belong to them too, so the tooltip doesn't flicker."""
        for line in g.lines:
            if line and g.rects[line[0]].top() - 2 <= y < g.rects[line[0]].bottom() + 2:
                return next((i for i in line if g.rects[i].left() - 2 <= x < g.rects[i].right() + 2), None)
        return None

    # --- keyboard
    def _moved(self, key, order, at):
        rows = {Qt.Key_Up: -1, Qt.Key_Down: 1, Qt.Key_PageUp: -10, Qt.Key_PageDown: 10}.get(key)
        if rows is None or at < 0:
            return 0 if rows else super()._moved(key, order, at)
        g = self._geometry()
        lines = [line for line in g.lines if line]
        here = next(i for i, line in enumerate(lines) if at in line)
        to = lines[max(0, min(here + rows, len(lines) - 1))]
        x = g.rects[at].center().x()
        return min(to, key=lambda i: abs(g.rects[i].center().x() - x)) if to is not lines[here] else at

    def keyPressEvent(self, event):
        before = self._cursor
        super().keyPressEvent(event)
        if self._cursor is not None and self._cursor != before:
            self.moved.emit(self._geometry().rects[self._cursor])


# ------------------------------------------------------------------------------ legend
class Legend(QWidget):
    """What the colours mean, on as many lines as it takes."""

    BOX = 12

    def __init__(self, parent=None):
        super().__init__(parent)
        self._items: list[tuple[str, float, str]] = []
        policy = self.sizePolicy()
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        theme.bus.changed.connect(self._retheme)

    def _retheme(self, _name=""):
        self.update()

    def set_items(self, items: list[tuple[str, float, str]]):
        """(kind, strength of the colour, text); kind is text, change, ramp or broken."""
        self._items = items
        self.setAccessibleName("; ".join(text for _kind, _share, text in items))
        self.updateGeometry()
        self.update()

    def _place(self, width: float):
        fm, x, y, out = QFontMetricsF(self.font()), 0.0, 0.0, []
        line = max(fm.height(), self.BOX) + 4
        for kind, share, text in self._items:
            mark = {"text": 0, "ramp": 72}.get(kind, self.BOX)
            for part in _wrapped(text, fm, width) if kind == "text" else [text]:
                size = (mark + 6 if mark else 0) + fm.horizontalAdvance(part)
                if x and x + size > width:
                    x, y = 0.0, y + line
                out.append((kind, share, part, mark, QRectF(x, y, size, line)))
                x += size + 16
        return out, y + line

    def heightForWidth(self, width):
        return math.ceil(self._place(width)[1])

    def sizeHint(self):
        return QSize(400, self.heightForWidth(max(self.width(), 280)))

    def minimumSizeHint(self):
        return QSize(200, self.heightForWidth(max(self.width(), 200)))

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        for kind, share, text, mark, r in self._place(self.width())[0]:
            box = QRectF(r.left(), r.center().y() - self.BOX / 2, mark, self.BOX).adjusted(0.5, 0.5, -0.5, -0.5)
            p.setPen(QPen(theme.color("border"), 1))
            if kind == "ramp":
                shade = QLinearGradient(box.topLeft(), box.topRight())
                shade.setColorAt(0, score_color(0.0))
                shade.setColorAt(1, score_color(1.0))
                p.setBrush(shade)
            else:
                p.setBrush(_mix("raised", "danger" if kind == "broken" else "edited", share))
            if mark:
                p.drawRoundedRect(box, 3, 3)
            if kind == "broken":
                _cross(p, QPointF(box.center()), 3)
            p.setPen(theme.color("muted"))
            _text(p, r.adjusted(mark + 6 if mark else 0, 0, 1, 0), Qt.AlignLeft | Qt.AlignVCenter, text)
        p.end()


# -------------------------------------------------------------------------------- view
class ModelMap(View):
    open_tensor = Signal(str)

    def __init__(self, store, changes: Measurement | None = None, parent=None):
        """`changes`: DiffView's measurement, so that what one of them has measured the other can show."""
        super().__init__(store, parent)
        self.changes = changes or Measurement(store, self)
        self._scores: dict[int, float | None] | None = None
        self._scored_at = None  # the numbers the scores are about
        self._diffs = None    # what the chart shows, and the list it was made from
        self._against = None  # the second model it is about

        self.sentence = QLabel()
        self.sentence.setProperty("role", "title")
        self.sentence.setWordWrap(True)
        self.hint = QLabel()
        self.hint.setProperty("role", "muted")
        self.hint.setWordWrap(True)
        self.modes = QWidget()
        chips = QHBoxLayout(self.modes)
        chips.setContentsMargins(0, 0, 0, 0)
        chips.setSpacing(4)
        self.by_change, self.by_score = QPushButton("Changes"), QPushButton("Importance")
        self.by_change.setToolTip("Colour every tile by how much it changed")
        self.by_score.setToolTip("Colour every layer by how much it matters to the model")
        group = QButtonGroup(self)
        for b in (self.by_change, self.by_score):
            b.setProperty("role", "chip")
            b.setCheckable(True)
            group.addButton(b)
            chips.addWidget(b)
        self.by_change.setChecked(True)
        group.buttonClicked.connect(self._mode_changed)
        self.modes.hide()
        words = QVBoxLayout()
        words.setSpacing(4)
        words.addWidget(self.sentence)
        words.addWidget(self.hint)
        head = QHBoxLayout()
        head.setSpacing(12)
        head.addLayout(words, 1)
        head.addWidget(self.modes, 0, Qt.AlignTop)

        self.chart = MapChart()
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.chart)
        self.scroll.setFocusPolicy(Qt.NoFocus)
        self.chart.clicked.connect(self._tile_clicked)
        self.chart.moved.connect(self._follow_cursor)
        self.legend = Legend()
        lay = QVBoxLayout(self.content)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(12)
        lay.addLayout(head)
        lay.addWidget(ChartCard(self.chart, self.scroll), 1)
        lay.addWidget(self.legend)
        self.setFocusProxy(self.chart)
        self.changes.changed.connect(self.refresh)

    def set_scores(self, scores: dict[int, float | None] | None):
        """Colour the layers by importance: layer -> how much worse the model gets without it.

        None as a value means that the model breaks without that layer. None instead of a dict goes
        back to the changes. The scores are about the model as it is now; later edits are pointed out.
        """
        self._scores = None if scores is None else {
            layer: float(v) if v is not None and math.isfinite(v) else None for layer, v in scores.items()}
        self._scored_at = fingerprint(self.store)
        self.modes.setVisible(self._scores is not None)
        (self.by_change if self._scores is None else self.by_score).setChecked(True)
        self.refresh()

    def forget(self):
        self.changes.forget()
        self._diffs = None
        self.set_scores(None)
        self.chart.set_model({})

    def set_tensor(self, name):
        self.chart.show_current(name)
        super().set_tensor(name)

    def _mode_changed(self, _button):
        self.refresh()

    def show_now(self):
        if not self.store.loaded:
            self.show_no_model("map", "Choose a model with Models in the toolbar "
                               "to see all its parts at a glance.")
            return
        shapes = {name: tuple(p.shape) for name, p in self.store.params.items()}
        if shapes != self.chart.shapes:
            self.chart.set_model(shapes)
            self._diffs = None
        self.setCurrentWidget(self.content)
        if self._scores is not None and self.by_score.isChecked():
            self._show_scores()
        else:
            self._show_changes()

    # -------------------------------------------------------------------- changes
    def _show_changes(self):
        if self._against is not self.store.second:  # what is there says nothing about this comparison
            self._against, self._diffs = self.store.second, None
        m, names = self.changes, names_of(self.store)
        m.want("changes", self._measure)
        if m.error:
            self.show_failure(m.error)
            return
        if m.ready and (self._diffs is None or self._diffs[0] is not m.result):
            self._diffs = m.result, {d.name: d for d in m.result}
        self.chart.show_scores(None)
        self.chart.show_changes(self._diffs[1] if self._diffs else None, outdated=not m.ready, sides=names)
        broken = False
        if m.ready:
            changed = [d for d in m.result if d.changed]
            broken = any(d.nonfinite for d in changed)
            self.sentence.setText(where_changed(changed, len(m.result), names))
        else:
            self.sentence.setText(m.status("Measuring what changed"))
        self.hint.setText("Text goes in at the top and passes through every layer on its way down. "
                          "Each tile is one table of numbers.")
        self.legend.set_items([("text", 0, f"Moved from {names.said('original')}:"), ("change", 0.0, "not at all"),
                               *(("change", share, text) for _limit, share, text in STEPS),
                               *([("broken", 0.45, "holds broken numbers")] if broken else [])])

    def _measure(self):
        return diff_all_steps(self.store, second=self.store.second)

    # ----------------------------------------------------------------- importance
    def _show_scores(self):
        good = {layer: v for layer, v in self._scores.items() if v is not None}
        broken = [layer for layer, v in self._scores.items() if v is None]
        self.chart.show_scores(self._scores)
        if broken:
            text = f"The model breaks without {_layers(broken)}."
        elif good and max(good.values()) > 0:
            text = f"Layer {max(good, key=good.get)} matters most."
        else:
            text = "No layer stands out: the model does as well without any single one."
        self.sentence.setText(text)
        self.hint.setText("Measured before your latest edits. Measure again to see how it is now."
                          if self._scored_at != fingerprint(self.store) else
                          "Each layer was skipped in turn to see how much worse the model gets without it.")
        self.legend.set_items([("text", 0, "The layer matters:"), ("ramp", 0, "least to most"),
                               *([("broken", 0.45, "the model breaks without it")] if broken else [])])

    # ---------------------------------------------------------------------- moving
    def _tile_clicked(self, i):
        self.open_tensor.emit(self.chart.names[i])

    def _follow_cursor(self, r: QRectF):
        self.scroll.ensureVisible(round(r.center().x()), round(r.center().y()), 40, 60)


def _layers(layers: list[int]) -> str:
    """"layer 3", "layers 3 and 5", "layers 3 to 8" or "9 of the layers"."""
    layers = sorted(layers)
    if len(layers) == 1:
        return f"layer {layers[0]}"
    if len(layers) == 2:
        return f"layers {layers[0]} and {layers[1]}"
    if layers[-1] - layers[0] == len(layers) - 1:
        return f"layers {layers[0]} to {layers[-1]}"
    return f"{len(layers)} different layers"


def where_changed(changed: list[TensorDiff], total: int, names: Names = Names()) -> str:
    if not changed and names.second:
        return f"No difference: every number is the same as in {names.said('original')}."
    if not changed:
        return "Nothing has changed: this is the original model."
    layers = {layer_of(d.name) for d in changed}
    inside = [layer for layer in layers if layer is not None]
    text = f"{len(changed):,} of {plural(total, 'tensor')} " + (
        f"{'differs' if len(changed) == 1 else 'differ'} from {names.said('original')}" if names.second else "changed")
    if inside:
        text += f", in {_layers(inside)}" + (" and outside the layers" if None in layers else "")
    return text + "."
