# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The model dock: what a search shows is what counts, what gets opened and what gets changed."""
import pytest
import torch

from conftest import assert_params_equal, snapshot
from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait

pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def win(make_window, qtbot, tiny_model):
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    return w


def select(w, item):
    w.tree.setCurrentIndex(w.proxy.mapFromSource(item.index()))


def shown(w):
    groups = [w.proxy.index(g, 0) for g in range(w.proxy.rowCount())]
    return [w.proxy.index(i, 0, g).data() for g in groups for i in range(w.proxy.rowCount(g))]


def trigger(menu, text):
    next(a for a in menu.actions() if a.text() == text).trigger()


def test_deleting_a_layer_row_leaves_hidden_tensors_alone(win):
    before = snapshot(win.store)
    win.search.setText("up_proj")
    select(win, win.group_items["Layer 0"])
    menu = win.tensors.build_menu()
    total = win.group_items["Layer 0"].rowCount()
    title = menu.actions()[0].text()
    assert f"1 of {total} tensors" in title and "hidden by your search" in title
    trigger(menu, "Delete (set all to 0)")
    changed = {n for n, v in before.items() if not torch.equal(win.store.params[n].data, v)}
    assert changed == {mlp(win)}
    assert win.edit_list.model().index(0).data() == "Set to 0 · Layer 0 · Feed-forward input"


def test_without_a_search_a_layer_row_means_the_whole_layer(win):
    select(win, win.group_items["Layer 0"])
    menu = win.tensors.build_menu()
    assert "hidden" not in menu.actions()[0].text()
    trigger(menu, "Delete (set all to 0)")
    assert all(not p.any() for n, p in win.store.params.items() if ".layers.0." in n)


def test_typing_in_search_never_switches_the_open_tensor(win):
    name = mlp(win)
    win.tree.expandAll()
    select(win, win.tree_items[name])
    assert win.current_tensor == name
    for text in ("n", "norm", "embed", "nothing like this", ""):
        win.search.setText(text)
        assert win.current_tensor == name
        assert win.grid.tmodel.name == name
    assert win.tree.currentIndex().data() == win.tree_items[name].text()


def test_search_does_not_select_rows_the_user_did_not_pick(win):
    win.tree.expandAll()
    select(win, win.tree_items[mlp(win)])
    win.search.setText("norm")
    assert win.tree.selectionModel().selectedRows() == []


@pytest.mark.parametrize("text", ["q_proj", "layers.1", "mlp.up_proj.weight", "Layer 1", "zzz", "MODEL."])
def test_match_count_is_what_the_list_shows(win, text):
    win.search.setText(text)
    n = len(shown(win))
    words = win.match_count.text()
    assert words.startswith(f"{n} matching tensor") if n else "No tensor matches" in words


@pytest.mark.parametrize("wrap", ["{}", "  {}\n"])
def test_pasting_a_full_name_finds_that_tensor(win, wrap):
    name = mlp(win, 1)
    win.search.setText(wrap.format(name))
    assert shown(win) == ["Feed-forward input"]


def test_reverted_tensor_is_no_longer_marked_as_edited(win):
    from weightpad.widgets import EDITED_ROLE

    name = mlp(win)
    before = snapshot(win.store)
    select(win, win.tree_items[name])
    win.apply_edit(fill(name))
    assert win.tree_items[name].data(EDITED_ROLE) and win.a_revert_t.isEnabled()
    win.a_revert_t.trigger()
    assert_params_equal(win.store, before)
    assert not win.tree_items[name].data(EDITED_ROLE)
    assert win.group_items["Layer 0"].data(EDITED_ROLE) is None
    assert not win.a_revert_t.isEnabled() and "original numbers" in win.a_revert_t.toolTip()


def test_menu_says_why_it_is_locked(win):
    select(win, win.tree_items[mlp(win)])
    with win.store.acquire("save", "The model is being saved"):
        menu = win.tensors.build_menu()
        delete = next(a for a in menu.actions() if a.text().startswith("Delete"))
        assert not delete.isEnabled() and "The model is being saved" in delete.toolTip()


def test_reopening_a_model_leaves_no_old_rows(win, qtbot, other_model):
    n = len(win.tree_items)
    win.search.setText("norm")
    open_and_wait(win, qtbot, other_model)
    assert len(win.tree_items) == n and win.current_tensor is None
    win.search.clear()
    assert len(shown(win)) == n


def test_models_with_other_layer_names_are_listed_completely(make_window):
    from transformers import AutoModelForCausalLM, GPT2Config

    w = make_window()
    model = AutoModelForCausalLM.from_config(GPT2Config(vocab_size=64, n_embd=16, n_layer=2, n_head=2, n_positions=32))
    w.store.attach(model, None, "tiny-gpt2")
    w._fill_tree()
    w.model_changed()
    assert len(shown(w)) == len(w.store.params) and "Attention query, key and value" in shown(w)
    w.search.setText("transformer.h.1.mlp.c_fc.weight")
    assert shown(w) == ["Feed-forward input"]


# ------------------------------------------------------------------------- filters
def choose(w, key):
    w.tensors.filters[key].click()


def names_shown(w):
    from weightpad.tensor_panel import NAME_ROLE

    groups = [w.proxy.index(g, 0) for g in range(w.proxy.rowCount())]
    return {w.proxy.index(i, 0, g).data(NAME_ROLE) for g in groups for i in range(w.proxy.rowCount(g))}


@pytest.mark.parametrize("key, part, never", [("attention", "self_attn", "norm"), ("mlp", "mlp", "norm"),
                                              ("norm", "norm", "mlp")])
def test_filters_show_one_kind_and_count_it(win, key, part, never):
    choose(win, key)
    names = names_shown(win)
    assert names == {n for n in win.store.names() if part in n} and not any(never in n for n in names)
    assert win.tensors.filters[key].text().endswith(f" {len(names)}")
    choose(win, "all")
    assert names_shown(win) == set(win.store.names())


def test_changed_filter_follows_the_edits_without_opening_anything(win):
    name = mlp(win)
    select(win, win.tree_items[name])
    choose(win, "changed")
    assert names_shown(win) == set() and "changed yet" in win.match_count.text()
    win.apply_edit(fill(name))
    win.apply_edit(fill(mlp(win, 1)))
    assert names_shown(win) == {name, mlp(win, 1)} and win.tensors.filters["changed"].text() == "Changed 2"
    win.undo()
    assert names_shown(win) == {name} and win.current_tensor == name
    win.undo()
    assert names_shown(win) == set() and win.current_tensor == name


def test_the_open_tensor_can_always_be_found_again(win):
    name = mlp(win)
    select(win, win.tree_items[name])
    assert not win.tensors.hidden_note.isVisible()
    choose(win, "norm")
    win.search.setText("post")
    assert win.tensors.hidden_note.isVisible() and win.current_tensor == name
    win.tensors.show_open_btn.click()
    assert not win.tensors.hidden_note.isVisible() and names_shown(win) == set(win.store.names())
    assert win.tree.currentIndex().data() == win.tree_items[name].text() and win.tensors.filters["all"].isChecked()


def test_a_filter_protects_hidden_tensors_too(win):
    choose(win, "norm")
    select(win, win.group_items["Layer 0"])
    menu = win.tensors.build_menu()
    assert "hidden by your filter" in menu.actions()[0].text()
    trigger(menu, "Delete (set all to 0)")
    assert win.store.edited_names() == {n for n in win.store.names() if ".layers.0." in n and "norm" in n}


def test_leaving_a_filter_puts_the_layers_back_as_they_were(win):
    def is_open(key):
        return win.tree.isExpanded(win.proxy.mapFromSource(win.group_items[key].index()))

    win.tree.expand(win.proxy.mapFromSource(win.group_items["Layer 1"].index()))
    win.search.setText("proj")
    assert is_open("Layer 0")
    win.search.clear()
    assert is_open("Layer 1") and not is_open("Layer 0")
