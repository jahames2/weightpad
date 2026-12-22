# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The Model dock: the model's name, a search box, filters and the tree of its tensors."""
from __future__ import annotations

from contextlib import contextmanager

from PySide6.QtCore import QItemSelectionModel, QSortFilterProxyModel, Qt, Signal
from PySide6.QtGui import QFont, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QDockWidget, QHBoxLayout, QInputDialog, QLabel,
                               QLineEdit, QMenu, QPushButton, QTreeView, QVBoxLayout, QWidget)

from . import icons, system, theme
from .grid_view import friendly_name
from .model_store import is_norm, layer_of
from .widgets import CHIP_ROLE, EDITED_ROLE, DockTitle, FlowLayout, TreeDelegate, text_label

NAME_ROLE = Qt.UserRole + 1
SEARCH_ROLE = Qt.UserRole + 4  # what Search looks at: the tensor's full name, then its layer and name as shown
FILTERS = (("all", "All", "Every tensor in the model"),
           ("changed", "Changed", "Tensors whose numbers differ from the original"),
           ("attention", "Attention", "Which earlier words the model looks at"),
           ("mlp", "MLP", "What the model does with what it has read (also called feed-forward)"),
           ("norm", "Norms", "Small tables that keep the numbers in range"))


def kind_of(name: str) -> str:
    """Which filter a tensor belongs to: attention, mlp, norm or other."""
    low = name.lower()
    if is_norm(low):
        return "norm"
    if "attn" in low or "attention" in low:
        return "attention"
    return "mlp" if any(x in low for x in ("mlp", "feed_forward", "ffn", "experts")) else "other"


def short_number(n: int) -> str:
    """494032768 -> '494M'."""
    for size, letter in ((10**9, "B"), (10**6, "M"), (10**3, "K")):
        if n >= size:
            return f"{n / size:.3g}{letter}"
    return str(n)


class TensorFilter(QSortFilterProxyModel):
    """Shows the tensors that match both the search text and the chosen filter chip."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.kind = "all"
        self.changed: set[str] = set()  # as of the last narrowing, so rows never vanish by themselves
        self.setRecursiveFilteringEnabled(True)
        self.setFilterCaseSensitivity(Qt.CaseInsensitive)
        self.setFilterRole(SEARCH_ROLE)

    def filterAcceptsRow(self, row, parent):
        if not parent.isValid():  # a layer is only there for the tensors in it
            return False
        if self.kind != "all":
            name = self.sourceModel().index(row, 0, parent).data(NAME_ROLE)
            if not (name in self.changed if self.kind == "changed" else kind_of(name) == self.kind):
                return False
        return super().filterAcceptsRow(row, parent)


class TensorPanel(QDockWidget):
    opened = Signal(str)            # the user picked a tensor
    activated = Signal()            # ... and wants to work in it (Enter or double-click)
    edit_requested = Signal(dict)   # an edit from the right-click menu

    def __init__(self, store, parent=None):
        super().__init__("Model", parent)
        self.store = store
        self.current = None  # name of the open tensor
        self._quiet = False  # the tree is being rebuilt or filtered: the user isn't choosing anything
        self.tree_items, self.group_items = {}, {}
        self.setObjectName("model_dock")  # the saved window layout refers to this name

        self.tree_model = QStandardItemModel()
        self.proxy = TensorFilter(self)
        self.proxy.setSourceModel(self.tree_model)
        self._was_open = None  # the layers that were open before the list was narrowed down
        self.tree = QTreeView()
        self.tree.setModel(self.proxy)
        self.tree.setHeaderHidden(True)
        self.tree.setItemDelegate(TreeDelegate(self.tree))
        self.tree.setUniformRowHeights(True)
        self.tree.setAccessibleName("Tensors in the model")
        self.tree.clicked.connect(self._open_index)
        self.tree.activated.connect(self._tree_activated)
        self.tree.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        self.tree.selectionModel().currentChanged.connect(self._tree_current_changed)

        self.search = QLineEdit()
        self.search.setPlaceholderText(system.keys("Search tensors  (Ctrl+F)"))
        self.search.setClearButtonEnabled(True)
        self.search.setAccessibleName("Search tensors")
        self.search.textChanged.connect(self._search)
        self.match_count = QLabel()
        self.match_count.setProperty("role", "muted")
        self.match_count.setWordWrap(True)
        title = DockTitle("No model open")
        self.setTitleBarWidget(title)
        self.model_name = title.label
        self.model_info = QLabel()
        self.model_info.setProperty("role", "muted")
        self.model_info.setWordWrap(True)

        self.filter_row = QWidget()
        chips = FlowLayout(self.filter_row)
        self.filters: dict[str, QPushButton] = {}
        group = QButtonGroup(self)
        for key, label, tip in FILTERS:
            b = QPushButton(label)
            b.setProperty("role", "chip")
            b.setCheckable(True)
            b.setToolTip(tip)
            b.clicked.connect(self._filter)
            group.addButton(b)
            chips.addWidget(b)
            self.filters[key] = b
        self.filters["all"].setChecked(True)

        self.hidden_note = QWidget()
        hl = QHBoxLayout(self.hidden_note)
        hl.setContentsMargins(0, 0, 0, 0)
        hl.addWidget(text_label("The open tensor isn't in this list.", "muted"), 1)
        self.show_open_btn = QPushButton("Show it")
        self.show_open_btn.setToolTip("Clear the search and the filter, and go to the open tensor")
        self.show_open_btn.clicked.connect(self.show_open_tensor)
        hl.addWidget(self.show_open_btn)
        self.hidden_note.hide()

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(8, 0, 8, 8)
        ll.setSpacing(8)
        ll.addWidget(self.model_info)
        ll.addWidget(self.search)
        ll.addWidget(self.filter_row)
        ll.addWidget(self.match_count)
        ll.addWidget(self.hidden_note)
        ll.addWidget(self.tree, 1)
        self.empty_note = text_label("The model's tables of numbers will be listed here, layer by layer.", "muted",
                                     Qt.AlignHCenter)
        ll.addWidget(self.empty_note, 1)
        self.setWidget(left)
        self.setFeatures(QDockWidget.DockWidgetMovable)
        self.setMinimumWidth(max(240, min(320, theme.chars(30))))  # wider for large text, but the table needs room too

    # --------------------------------------------------------------- contents
    def show_info(self, display_name):
        """The model's name and size, or what to do when there is no model."""
        self._show_list(self.store.loaded)
        if not self.store.loaded:
            self.model_name.setText("No model open")
            self.model_info.setText("Click Models in the toolbar to choose one")
            self.model_info.setToolTip("")
            self._show_counts()
            return
        n = self.store.total_numbers()
        self.model_name.setText(display_name)
        self.model_name.setToolTip(self.store.model_id)
        self.model_info.setText(f"{short_number(n)} numbers · {len(self.store.params)} tensors")
        self.model_info.setToolTip(f"{n:,} numbers in {self.store.num_layers()} layers")

    def _show_list(self, on: bool):
        """Without a model there is nothing to filter or to list."""
        for w in (self.filter_row, self.tree):
            w.setVisible(on)
        self.empty_note.setVisible(not on)
        if not on:
            self.match_count.hide()

    def show_opening(self, display_name):
        self._show_list(self.store.loaded)
        self.model_name.setText(display_name)
        self.model_info.setText("Loading…")

    def clear(self):
        self.current = None
        with self._quietly():
            self.tree_model.clear()
        self.tree_items.clear()
        self.group_items.clear()
        self.hidden_note.hide()

    def fill(self):
        self.tree_items.clear()
        self.group_items.clear()
        with self._quietly():
            self.tree_model.clear()
            self._add_rows()
        self._was_open = None
        self.refresh_marks()
        self._narrow()

    @contextmanager
    def _quietly(self):
        """Qt moves the current row when rows come and go; that must not open another tensor."""
        self._quiet = True
        try:
            yield
        finally:
            self._quiet = False

    def _add_rows(self):
        root = self.tree_model.invisibleRootItem()
        for name, p in self.store.params.items():
            L = layer_of(name)
            gkey = f"Layer {L}" if L is not None else "Other"
            if gkey not in self.group_items:
                g = QStandardItem(gkey)
                g.setEditable(False)
                self.group_items[gkey] = g
                root.appendRow(g)
            friendly = friendly_name(name)
            it = QStandardItem(friendly.removeprefix(f"{gkey} · "))
            it.setEditable(False)
            it.setData(name, NAME_ROLE)
            it.setData(f"{name}  {gkey} {friendly}", SEARCH_ROLE)
            it.setData("×".join(str(s) for s in p.shape), CHIP_ROLE)
            it.setToolTip(f"{name}\n{' × '.join(map(str, p.shape))} = {p.numel():,} numbers")
            self.group_items[gkey].appendRow(it)
            self.tree_items[name] = it

    def refresh_marks(self):
        """Mark the tensors whose numbers differ from the original (not those merely mentioned in an edit)."""
        counts, moved = {}, False
        for name, it in self.tree_items.items():
            on = self.store.is_changed(name)
            moved |= on != bool(it.data(EDITED_ROLE))
            f = QFont(it.font())
            f.setBold(on)
            it.setFont(f)
            it.setForeground(theme.color("edited") if on else theme.color("muted"))
            it.setData(on, EDITED_ROLE)
            if on:
                g = f"Layer {layer_of(name)}" if layer_of(name) is not None else "Other"
                counts[g] = counts.get(g, 0) + 1
        for g, item in self.group_items.items():
            n = counts.get(g, 0)
            item.setData(n or None, EDITED_ROLE)
            item.setData(f"{n} edited" if n else f"{item.rowCount()}", CHIP_ROLE)
            item.setToolTip(f"{g}: {item.rowCount()} tensors" + (f", {n} edited" if n else ""))
            item.setForeground(theme.color("text"))
        self._show_counts()
        if moved and self.proxy.kind == "changed":
            self._narrow()

    def _show_counts(self):
        kinds = [kind_of(n) for n in self.tree_items]
        counts = {"all": len(kinds), "changed": sum(bool(i.data(EDITED_ROLE)) for i in self.tree_items.values())}
        for key, label, _tip in FILTERS:
            n = counts.get(key, kinds.count(key))
            self.filters[key].setText(f"{label} {n}" if self.store.loaded else label)
            self.filters[key].setEnabled(self.store.loaded)

    # ------------------------------------------------------ search and filters
    def _search(self, _text):
        self._narrow()

    def _filter(self):
        self.proxy.kind = next(k for k, b in self.filters.items() if b.isChecked())
        self._narrow()

    def _narrow(self):
        """Show only what the search and the filter allow, without losing the user's place."""
        text = self.search.text().strip()
        narrowed = bool(text) or self.proxy.kind != "all"
        picked = [self.tree_model.itemFromIndex(self.proxy.mapToSource(i))
                  for i in self.tree.selectionModel().selectedRows()]
        if narrowed and self._was_open is None:
            self._was_open = [k for k, g in self.group_items.items() if self.tree.isExpanded(self._row_of(g))]
        with self._quietly():
            self.proxy.changed = {name for name, it in self.tree_items.items() if it.data(EDITED_ROLE)}
            self.proxy.setFilterFixedString(text)  # filters again even if the text is the same
            if narrowed:
                self.tree.expandAll()
            elif self._was_open is not None:
                self.tree.collapseAll()
                for key in self._was_open:
                    self.tree.expand(self._row_of(self.group_items[key]))
                self._was_open = None
            self._reselect(picked)
        n = sum(self.proxy.rowCount(self.proxy.index(g, 0)) for g in range(self.proxy.rowCount()))
        if n:
            words = f"{n} matching tensor{'s' if n != 1 else ''}"
        elif text and self.proxy.kind != "all":
            words = f"Nothing in “{self._filter_name()}” matches. Choose All to search the whole model."
        elif text:
            words = "No tensor matches. Clear the search to see them all."
        elif self.proxy.kind == "changed":
            words = "No tensor has been changed yet."
        else:
            words = "This model has no tensors of this kind."
        self.match_count.setText(words)
        self.match_count.setVisible(self.store.loaded and (bool(text) or not n))
        self._note_hidden()

    def _filter_name(self) -> str:
        return next(label for key, label, _tip in FILTERS if key == self.proxy.kind)

    def _note_hidden(self):
        """The open tensor can always be found again, even when the list doesn't show it."""
        item = self.tree_items.get(self.current)
        self.hidden_note.setVisible(item is not None and not self._row_of(item).isValid())

    def show_open_tensor(self):
        if self.current:
            self.reveal(self.current)

    def reveal(self, name) -> bool:
        """Select a tensor by its real name, which opens it, even if the search or filter hides it now.

        The tab in front stays there. False if this model doesn't have the tensor.
        """
        item = self.tree_items.get(name)
        if item is None:
            return False
        if not self._row_of(item).isValid():
            self.filters["all"].setChecked(True)
            self.proxy.kind = "all"
            self.search.clear()
            self._narrow()
        index = self._row_of(item)
        with self._quietly():
            self.tree.expand(index.parent())
            self.tree.setCurrentIndex(index)
            self.tree.scrollTo(index)
        self._open_index(index)
        self._note_hidden()
        return True

    def _reselect(self, items):
        """Qt selects a neighbour when a selected row is filtered out. Keep only what the user picked."""
        sm = self.tree.selectionModel()
        sm.clearSelection()
        current = self.tree_items.get(self.current)
        rows = [i for i in map(self._row_of, items) if i.isValid()]
        here = self._row_of(current) if current else None
        if here is not None and here.isValid():
            sm.setCurrentIndex(here, QItemSelectionModel.NoUpdate)
            rows = rows or [here]
        for i in rows:
            sm.select(i, QItemSelectionModel.Select | QItemSelectionModel.Rows)

    def _row_of(self, item):
        return self.proxy.mapFromSource(item.index())

    # ------------------------------------------------------- right-click menu
    def _tree_targets(self):
        """(tensor names, labels, number of tensors left out) for the selected rows.

        A layer row means the tensors shown under it: what a search hides must never be changed.
        """
        names, labels, hidden = [], [], 0
        for idx in self.tree.selectionModel().selectedRows():
            name = idx.data(NAME_ROLE)
            label = friendly_name(name) if name else idx.data()
            children = [name]
            if not name:
                children = [self.proxy.index(i, 0, idx).data(NAME_ROLE) for i in range(self.proxy.rowCount(idx))]
                total = self.tree_model.rowCount(self.proxy.mapToSource(idx))
                if len(children) < total:
                    hidden += total - len(children)
                    label += f" ({len(children)} of {total} tensors)"
            new = [n for n in children if n not in names]
            if new:
                names += new
                labels.append(label)
        return names, labels, hidden

    def _tree_menu(self, pos):
        idx = self.tree.indexAt(pos)
        if not idx.isValid() or not self.store.loaded:
            return
        if not self.tree.selectionModel().isSelected(idx):
            self.tree.setCurrentIndex(idx)  # right-click on an unselected row acts on that row
        m = self.build_menu()
        if m:
            m.exec(self.tree.viewport().mapToGlobal(pos))
            m.deleteLater()

    def build_menu(self) -> QMenu | None:
        """The menu for the selected rows, or None when there is nothing to act on."""
        names, labels, hidden = self._tree_targets()
        if not names:
            return None
        what = labels[0] if len(labels) == 1 else f"{len(labels)} items"
        count = sum(self.store.params[n].numel() for n in names)
        busy = self.store.busy_reason
        m = QMenu(self)
        m.setToolTipsVisible(True)
        text = f"{what} — {count:,} numbers"
        if hidden:
            by = "search" if self.search.text().strip() else "filter"
            text += f"  (not the {hidden} tensor{'s' if hidden != 1 else ''} hidden by your {by})"
        title = m.addAction(text)
        title.setEnabled(False)
        m.addSeparator()
        a = m.addAction(icons.icon("trash"), "Delete (set all to 0)")
        a.triggered.connect(lambda: self._tree_edit(names, labels, "fill", value=0.0))
        mul = m.addMenu(icons.icon("tools"), "Multiply by")
        for f in (0.5, 0.9, 1.1, 1.5, 2.0, -1.0):
            b = mul.addAction(f"× {f:g}" + ("  (flip signs)" if f == -1 else ""))
            b.triggered.connect(lambda _=False, f=f: self._tree_edit(names, labels, "scale", factor=f))
        mul.addSeparator()
        c = mul.addAction("Custom…")
        c.triggered.connect(lambda: self._tree_scale_custom(names, labels))
        edited = [n for n in names if self.store.is_changed(n)]
        r = m.addAction(icons.icon("revert"), "Restore original numbers")
        r.setEnabled(bool(edited))
        if not edited:
            r.setToolTip("Nothing here has been edited")
        r.triggered.connect(lambda: self._tree_edit(edited, labels, "restore"))
        for act in (a, mul.menuAction(), r):
            if busy:
                act.setEnabled(False)
                act.setToolTip(busy)
        return m

    def _tree_scale_custom(self, names, labels):
        f, ok = QInputDialog.getDouble(self, "Multiply", "Multiply every number by:", 2.0, -1e6, 1e6, 4)
        if ok:
            self._tree_edit(names, labels, "scale", factor=f)

    def _tree_edit(self, names, labels, op, **params):
        where = ", ".join(labels) if len(labels) <= 3 else f"{len(labels)} items"
        desc = {"fill": "Set to 0", "scale": f"Multiplied by {params.get('factor', 0):g}",
                "restore": "Restored"}[op]
        self.edit_requested.emit({"op": op, "targets": names, **params, "label": f"{desc} — {where}"})

    # ---------------------------------------------------------------- opening
    def _open_index(self, idx):
        name = self.proxy.mapToSource(idx).data(NAME_ROLE)
        if name and name != self.current:
            self.current = name
            self._note_hidden()
            self.opened.emit(name)

    def _tree_current_changed(self, cur, _prev):
        # keyboard navigation opens tensors too (only for single, plain moves)
        if not self._quiet and cur.isValid() and len(self.tree.selectionModel().selectedRows()) <= 1:
            self._open_index(cur)

    def _tree_activated(self, idx):
        if not self.proxy.mapToSource(idx).data(NAME_ROLE):
            self.tree.setExpanded(idx, not self.tree.isExpanded(idx))
        else:
            self._open_index(idx)
            self.activated.emit()
