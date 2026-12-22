# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import copy
import random
import threading

import pytest
import torch

import replay_reference as reference
from conftest import assert_params_equal, snapshot
from weightpad import history
from weightpad.lease import StoreBusy
from weightpad.model_store import EditError, LoadError, ModelStore, describe, is_norm, layer_of


def whole_ops(names):
    t = [names["mlp"], names["norm"]]
    return [
        {"op": "fill", "targets": t, "value": 0.5},
        {"op": "scale", "targets": t, "factor": -2.0},
        {"op": "random_zero", "targets": t, "fraction": 0.4, "seed": 3},
        {"op": "noise", "targets": t, "strength": 0.5, "seed": 4},
        {"op": "prune", "targets": [names["mlp"]], "fraction": 0.3},
        {"op": "restore", "targets": t},
    ]


def cell_edits(names):
    n = names["mlp"]
    return [
        {"op": "cells", "tensor": n, "mode": "set", "value": 7.0, "ranges": [[0, 3, 0, 4], [5, 6, 1, 2]]},
        {"op": "cells", "tensor": n, "mode": "scale", "value": 3.0, "ranges": [[1, 4, 2, 6]]},
        {"op": "cells", "tensor": n, "mode": "restore", "ranges": [[0, 2, 0, 2]]},
        {"op": "cells", "tensor": names["norm"], "mode": "set", "value": 9.0, "ranges": [[0, 1, 0, 5]]},
    ]


def test_helpers(store):
    assert layer_of("model.layers.12.mlp.w") == 12
    assert layer_of("model.embed_tokens.weight") is None
    assert is_norm("model.layers.0.input_layernorm.weight") and not is_norm("x.q_proj.weight")
    assert store.num_layers() == 2 and store.loaded


# ---------------------------------------------------------------- undo / redo
def test_cell_edit_undo_redo_exact(store, names):
    for e in cell_edits(names):
        before = snapshot(store)
        store.push(e)
        after = snapshot(store)
        assert store.undo() == e
        assert_params_equal(store, before)
        assert store.redo() == e
        assert_params_equal(store, after)


def test_cells_semantics(store, names, pristine):
    n = names["mlp"]
    store.push({"op": "cells", "tensor": n, "mode": "set", "value": 7.0, "ranges": [[0, 2, 0, 2]]})
    t = store.as_2d(n)
    assert (t[0:2, 0:2] == 7.0).all()
    store.push({"op": "cells", "tensor": n, "mode": "scale", "value": 2.0, "ranges": [[0, 1, 0, 1]]})
    assert t[0, 0] == 14.0
    store.push({"op": "cells", "tensor": n, "mode": "restore", "ranges": [[0, 1, 0, 2]]})
    assert torch.equal(t[0, 0:2], pristine[n].reshape(pristine[n].shape[0], -1)[0, 0:2])
    assert t[1, 0] == 7.0


def test_1d_tensor_is_one_row(store, names):
    n = names["norm"]
    assert store.as_2d(n).shape == (1, store.params[n].numel())


@pytest.mark.parametrize("idx", range(6))
def test_whole_op_undo_redo_exact(store, names, idx):
    ops = whole_ops(names)
    for e in ops[:idx]:
        store.push(e)
    before = snapshot(store)
    store.push(ops[idx])
    after = snapshot(store)
    store.undo()
    assert_params_equal(store, before)
    store.redo()
    assert_params_equal(store, after)


def test_undo_sequence_restores_pristine(store, names, pristine):
    edits = cell_edits(names) + whole_ops(names)
    for e in edits:
        store.push(e)
    final = snapshot(store)
    for _ in edits:
        assert store.undo() is not None
    assert store.undo() is None
    assert_params_equal(store, pristine)
    for _ in edits:
        assert store.redo() is not None
    assert store.redo() is None
    assert_params_equal(store, final)


def test_new_push_clears_redo(store, names):
    store.push({"op": "scale", "targets": [names["mlp"]], "factor": 2.0})
    store.undo()
    assert store.redo_stack
    store.push({"op": "scale", "targets": [names["mlp"]], "factor": 3.0})
    assert store.redo_stack == [] and store.redo() is None


def test_undo_redo_on_empty(store):
    assert store.undo() is None and store.redo() is None


# ------------------------------------------------------------- determinism
def _rand_edit(op, name, seed):
    if op == "random_zero":
        return {"op": op, "targets": [name], "fraction": 0.3, "seed": seed}
    return {"op": op, "targets": [name], "strength": 0.5, "seed": seed}


@pytest.mark.parametrize("op", ["random_zero", "noise"])
def test_seed_determinism(make_store, names, op):
    n = names["mlp"]
    a, b, c = make_store(), make_store(), make_store()
    a.push(_rand_edit(op, n, 11))
    b.push(_rand_edit(op, n, 11))
    c.push(_rand_edit(op, n, 12))
    assert torch.equal(a.params[n].data, b.params[n].data)
    assert not torch.equal(a.params[n].data, c.params[n].data)


def test_random_zero_fraction(store):
    n = next(x for x in store.params if "embed_tokens" in x)  # 128*32 = 4096 numbers
    store.push({"op": "random_zero", "targets": [n], "fraction": 0.3, "seed": 1})
    frac = (store.params[n].data == 0).float().mean().item()
    assert abs(frac - 0.3) < 0.05


def test_random_zero_replay_is_stable(store, names):
    n = names["mlp"]
    store.push({"op": "random_zero", "targets": [n], "fraction": 0.5, "seed": 5})
    store.push({"op": "noise", "targets": [n], "strength": 0.1, "seed": 6})
    snap = snapshot(store)
    store.undo()
    store.redo()
    assert_params_equal(store, snap)
    store.undo()
    store.push({"op": "noise", "targets": [n], "strength": 0.1, "seed": 6})
    assert_params_equal(store, snap)


# ------------------------------------------------------------------- prune
@pytest.mark.parametrize("frac", [0.1, 0.5, 0.9])
def test_prune(store, names, pristine, frac):
    n = names["mlp"]
    store.push({"op": "prune", "targets": [n], "fraction": frac})
    t, o = store.params[n].data, pristine[n]
    assert (t == 0).sum().item() >= int(o.numel() * frac)
    kept = t != 0
    # everything that survived is untouched and at least as large as everything removed
    assert torch.equal(t[kept], o[kept])
    removed = o.abs()[~kept]
    if removed.numel() and kept.any():
        assert removed.max() <= o.abs()[kept].min()


def test_prune_zero_fraction_is_noop(store, names, pristine):
    store.push({"op": "prune", "targets": [names["mlp"]], "fraction": 0.0})
    assert_params_equal(store, pristine)


def test_unknown_target_is_ignored(store, pristine):
    store.push({"op": "fill", "targets": ["does.not.exist"], "value": 1.0})
    assert_params_equal(store, pristine)
    assert not store.edited_names()


# --------------------------------------------------------- original_weights
def test_original_weights(store, names, pristine):
    n = names["mlp"]
    store.push({"op": "fill", "targets": [n], "value": 1.0})
    store.push({"op": "cells", "tensor": names["norm"], "mode": "set", "value": 5.0, "ranges": [[0, 1, 0, 3]]})
    edited = snapshot(store)
    with store.original_weights():
        assert_params_equal(store, pristine)
    assert_params_equal(store, edited)
    assert store.edited_names() == {n, names["norm"]}
    # originals still pristine afterwards, so undo still works
    store.undo()
    store.undo()
    assert_params_equal(store, pristine)


def test_original_weights_restores_on_exception(store, names, pristine):
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 1.0})
    edited = snapshot(store)
    with pytest.raises(RuntimeError):
        with store.original_weights():
            raise RuntimeError("boom")
    assert_params_equal(store, edited)


def test_original_weights_no_edits(store, pristine):
    with store.original_weights():
        assert_params_equal(store, pristine)
    assert_params_equal(store, pristine)


def test_original_weights_tied_embeddings(store, names, pristine):
    emb = names["embed"]
    model = store.model
    assert model.lm_head.weight is model.get_input_embeddings().weight
    store.push({"op": "fill", "targets": [emb], "value": 2.0})
    assert torch.equal(model.lm_head.weight.data, store.params[emb].data)
    with store.original_weights():
        assert torch.equal(model.lm_head.weight.data, pristine[emb])
        assert torch.equal(model.get_input_embeddings().weight.data, pristine[emb])
    assert (model.lm_head.weight.data == 2.0).all()
    assert (model.get_input_embeddings().weight.data == 2.0).all()


def test_original_weights_forward_matches_pristine(store, names):
    ids = torch.tensor([[1, 2, 3, 4]])
    base = store.model(ids).logits.clone()
    store.push({"op": "scale", "targets": [names["mlp"], names["embed"]], "factor": 3.0})
    assert not torch.equal(store.model(ids).logits, base)
    with store.original_weights():
        assert torch.equal(store.model(ids).logits, base)


# --------------------------------------------------------------- revert_all
def test_revert_all(store, names, pristine):
    for e in cell_edits(names) + whole_ops(names):
        store.push(e)
    store.undo()
    store.revert_all()
    assert_params_equal(store, pristine)
    assert store.edits == [] and store.originals == {} and store.redo_stack == []
    assert store.edited_names() == set()


def test_set_edits_matches_push(make_store, names):
    a, b = make_store(), make_store()
    edits = cell_edits(names) + whole_ops(names)
    for e in edits:
        a.push(e)
    b.set_edits(edits)
    assert_params_equal(b, snapshot(a))
    assert b.edits == edits
    b.set_edits([])
    assert b.edits == []


def test_set_edits_invalid_op_then_revert(store, names, pristine):
    store.push({"op": "fill", "targets": [names["norm"]], "value": 1.0})
    bad = [{"op": "fill", "targets": [names["mlp"]], "value": 3.0},
           {"op": "explode", "targets": [names["mlp"]]}]
    with pytest.raises(ValueError):
        store.set_edits(bad)
    store.revert_all()
    assert_params_equal(store, pristine)
    assert store.originals == {} and store.edits == []


def test_set_edits_invalid_op_leaves_consistent_edit_list(store, names, pristine):
    """After a failed set_edits the visible edit list should match the weights (here: empty/pristine)."""
    with pytest.raises(ValueError):
        store.set_edits([{"op": "fill", "targets": [names["mlp"]], "value": 3.0},
                         {"op": "explode", "targets": [names["mlp"]]}])
    assert store.edits == []  # weights were partially modified; edits must not claim otherwise


# ----------------------------------------------------------------- describe
ALL_EDITS = lambda n: cell_edits(n) + whole_ops(n)  # noqa: E731


def test_describe_every_op(names):
    for e in ALL_EDITS(names):
        s = describe(e)
        assert isinstance(s, str) and s.strip()
    assert describe({"op": "cells", "tensor": "t", "mode": "restore", "ranges": [[0, 1, 0, 1]]})


def test_describe_singular_and_plural():
    one = {"op": "cells", "tensor": "w", "mode": "set", "value": 1.0, "ranges": [[2, 3, 4, 5]]}
    assert "1 number " in describe(one) and "numbers" not in describe(one)
    many = {**one, "ranges": [[0, 2, 0, 3]]}
    assert "6 numbers" in describe(many)


def test_describe_label_wins():
    e = {"op": "fill", "targets": ["a"], "value": 0, "label": "My custom label"}
    assert describe(e) == "My custom label"
    assert describe({"op": "cells", "tensor": "t", "mode": "set", "value": 0, "ranges": [], "label": "L"}) == "L"


def test_describe_unknown_op_falls_back():
    assert describe({"op": "mystery", "targets": ["a"]}) == "mystery"


def test_undo_to_nothing_clears_edited_marks(store, names, pristine):
    a, b = names["mlp"], names["norm"]
    store.push({"op": "cells", "tensor": a, "mode": "set", "value": 7.0, "ranges": [[0, 1, 0, 1]]})
    store.push({"op": "fill", "targets": [b], "value": 0.5})
    assert store.edited_names() == {a, b}
    store.undo()
    assert store.edited_names() == {a}
    store.undo()
    assert store.edited_names() == set() and not store.originals
    assert_params_equal(store, pristine)
    store.redo()
    store.redo()
    assert store.edited_names() == {a, b}


# ------------------------------------------------------------ all or nothing
def bits(t):
    return t.detach().contiguous().view(-1).view(torch.int32)


def assert_same_bits(store, ref):
    for n, v in ref.items():
        assert torch.equal(bits(store.params[n].data), bits(v)), n


def fail_at(monkeypatch, position, error=RuntimeError("can't allocate memory")):
    """Make the position-th draw of normal numbers fail, once."""
    real, calls = torch.randn, []

    def randn(*a, **k):
        calls.append(1)
        if len(calls) == position + 1:
            raise error
        return real(*a, **k)

    monkeypatch.setattr(torch, "randn", randn)


@pytest.mark.parametrize("budget", [None, 0])
@pytest.mark.parametrize("action", ["push", "redo", "set_edits"])
@pytest.mark.parametrize("position", range(4))
def test_failure_at_any_tensor_changes_nothing(store, names, monkeypatch, position, action, budget):
    store.undo_budget = budget
    targets = [names[k] for k in ("mlp", "norm", "mlp1", "embed")]
    noise = {"op": "noise", "targets": targets, "strength": 0.5, "seed": 1}
    store.push({"op": "scale", "targets": targets[:2], "factor": 1.5})
    if action == "redo":
        store.push(noise)
        store.undo()
    before, edits, redo = snapshot(store), list(store.edits), list(store.redo_stack)
    revision, marked = store.revision, store.edited_names()
    fail_at(monkeypatch, position)
    with pytest.raises(EditError, match="nothing was changed"):
        {"push": lambda: store.push(noise), "redo": store.redo,
         "set_edits": lambda: store.set_edits([noise])}[action]()
    assert_same_bits(store, before)
    assert store.edits == edits and store.redo_stack == redo and store.edited_names() == marked
    assert store.revision == revision and set(store.originals) == marked


@pytest.mark.parametrize("position", range(3))
def test_failure_in_undo_changes_nothing(store, names, monkeypatch, position):
    store.undo_budget = 0  # so that undo has to calculate
    targets = [names["mlp"], names["norm"], names["mlp1"]]
    store.push({"op": "noise", "targets": targets, "strength": 0.5, "seed": 1})
    store.push({"op": "scale", "targets": targets, "factor": 2.0})
    before, edits = snapshot(store), list(store.edits)
    fail_at(monkeypatch, position, MemoryError())
    with pytest.raises(EditError, match="memory"):
        store.undo()
    assert_same_bits(store, before)
    assert store.edits == edits and store.can_undo and not store.can_redo
    assert describe(store.undo()).startswith("×")


def test_interrupt_changes_nothing(store, names, pristine, monkeypatch):
    fail_at(monkeypatch, 1, KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        store.push({"op": "noise", "targets": [names["mlp"], names["norm"]], "strength": 0.5})
    assert_same_bits(store, pristine)
    assert store.edits == [] and not store.originals


# ---------------------------------------------------------------- validation
BAD_EDITS = {
    "not a dict": 3,
    "no op": {"targets": []},
    "op not text": {"op": 3, "targets": []},
    "unknown op": {"op": "explode", "targets": []},
    "no targets": {"op": "fill", "value": 1.0},
    "targets is text": {"op": "fill", "targets": "model", "value": 1.0},
    "target not text": {"op": "fill", "targets": [3], "value": 1.0},
    "no value": {"op": "fill", "targets": []},
    "value is text": {"op": "fill", "targets": [], "value": "1"},
    "value is true": {"op": "fill", "targets": [], "value": True},
    "value is NaN": {"op": "fill", "targets": [], "value": float("nan")},
    "value is infinite": {"op": "fill", "targets": [], "value": float("inf")},
    "factor too big": {"op": "scale", "targets": [], "factor": 1e39},
    "whole number too big": {"op": "scale", "targets": [], "factor": 10**5000},
    "strength too big": {"op": "noise", "targets": [], "strength": -1e39},
    "fraction above 1": {"op": "prune", "targets": [], "fraction": 1.01},
    "fraction below 0": {"op": "random_zero", "targets": [], "fraction": -0.1},
    "seed infinite": {"op": "noise", "targets": [], "strength": 1.0, "seed": float("inf")},
    "seed negative": {"op": "noise", "targets": [], "strength": 1.0, "seed": -1},
    "seed not whole": {"op": "noise", "targets": [], "strength": 1.0, "seed": 1.5},
    "seed too big": {"op": "noise", "targets": [], "strength": 1.0, "seed": 2**64},
    "seed is null": {"op": "noise", "targets": [], "strength": 1.0, "seed": None},
    "unknown mode": {"op": "cells", "tensor": "t", "mode": "add", "value": 1.0, "ranges": []},
    "mode is a list": {"op": "cells", "tensor": "t", "mode": ["set"], "value": 1.0, "ranges": []},
    "no tensor": {"op": "cells", "mode": "set", "value": 1.0, "ranges": []},
    "no ranges": {"op": "cells", "tensor": "t", "mode": "set", "value": 1.0},
    "cell value missing": {"op": "cells", "tensor": "t", "mode": "set", "ranges": []},
    "cell value too big": {"op": "cells", "tensor": "t", "mode": "set", "value": 1e39, "ranges": []},
    "short range": {"op": "cells", "tensor": "t", "mode": "set", "value": 1.0, "ranges": [[0, 1, 0]]},
    "reversed range": {"op": "cells", "tensor": "t", "mode": "set", "value": 1.0, "ranges": [[3, 1, 0, 1]]},
    "negative range": {"op": "cells", "tensor": "t", "mode": "set", "value": 1.0, "ranges": [[-2, 1, 0, 1]]},
    "range not whole": {"op": "cells", "tensor": "t", "mode": "set", "value": 1.0, "ranges": [[0, 1.5, 0, 1]]},
    "off not true or false": {"op": "fill", "targets": [], "value": 1.0, "off": 1},
    "label not text": {"op": "fill", "targets": [], "value": 1.0, "label": ["x"]},
}


@pytest.mark.parametrize("bad", BAD_EDITS.values(), ids=BAD_EDITS.keys())
def test_bad_edit_is_refused_and_nothing_changes(store, names, bad):
    if isinstance(bad, dict):  # aim it at tensors that exist, so only the fault itself can stop it
        bad = {**bad, **({"targets": [names["mlp"]]} if bad.get("targets") == [] else {}),
               **({"tensor": names["mlp"]} if "tensor" in bad else {})}
    store.push({"op": "scale", "targets": [names["norm"]], "factor": 2.0})
    before = snapshot(store)
    with pytest.raises(EditError) as err:
        store.push(bad)
    assert err.value.user_message and "\n" not in err.value.user_message
    with pytest.raises(EditError, match="Edit 2 "):
        store.set_edits([{"op": "fill", "targets": [names["mlp"]], "value": 1.0}, bad])
    assert_same_bits(store, before)
    assert len(store.edits) == 1 and isinstance(describe(bad), str)


def test_set_edits_reports_what_does_not_fit(store, names, pristine):
    n = names["mlp"]
    warnings = store.set_edits([
        {"op": "fill", "targets": [n, "gone.a", "gone.b"], "value": 2.0},
        {"op": "cells", "tensor": "gone.c", "mode": "set", "value": 1.0, "ranges": [[0, 1, 0, 1]]},
        {"op": "cells", "tensor": n, "mode": "set", "value": 3.0, "ranges": [[63, 70, 0, 2], [900, 901, 0, 1]]},
        {"op": "fill", "targets": ["gone.d"], "value": 1.0, "off": True},
        {"op": "scale", "targets": [names["norm"]], "factor": 2.0},
    ])
    assert len(warnings) == 3
    assert "Edit 1" in warnings[0] and "2 of its 3" in warnings[0] and "gone.a" in warnings[0]
    assert "gone.c" in warnings[1] and "64 rows" in warnings[2]
    t = store.as_2d(n)
    assert (t[63, :2] == 3).all() and (t[:63] == 2).all()  # the part inside is still applied, as before
    assert store.edited_names() == {n, names["norm"]}


def test_cell_edit_that_misses_the_model_is_refused(store, names):
    e = {"op": "cells", "tensor": names["mlp"], "mode": "set", "value": 1.0, "ranges": [[900, 901, 0, 1]]}
    with pytest.raises(EditError, match="outside"):
        store.push(e)
    with pytest.raises(EditError, match="no tensor"):
        store.push({**e, "tensor": "gone"})
    assert store.edits == []


def test_overflow_through_the_models_own_numbers_is_allowed(store, names):
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 1e30})
    store.push({"op": "scale", "targets": [names["mlp"]], "factor": 1e30})
    assert store.params[names["mlp"]].data.isinf().all()
    store.undo()
    assert (store.params[names["mlp"]].data == 1e30).all()


def test_describe_never_raises():
    odd = [None, 3, {}, {"op": None}, {"op": "cells"}, {"op": "cells", "mode": "add", "ranges": 3, "tensor": "t"},
           {"op": "prune", "targets": ["a"], "fraction": "x"}, {"op": "fill", "targets": 3}, {"op": ["x"]}]
    for e in odd:
        assert isinstance(describe(e), str) and describe(e)


# -------------------------------------------------------------- undoable steps
def test_set_edits_and_revert_are_single_steps(store, names, pristine):
    first = {"op": "scale", "targets": [names["mlp"]], "factor": 2.0}
    store.push(first)
    pushed = snapshot(store)
    store.set_edits(cell_edits(names) + whole_ops(names), "Loaded preset Fun")
    loaded = snapshot(store)
    store.revert_all()
    assert_same_bits(store, pristine)
    assert "original" in describe(store.undo())
    assert_same_bits(store, loaded)
    assert describe(store.undo()) == "Loaded preset Fun"
    assert_same_bits(store, pushed)
    assert store.edits == [first]
    assert store.undo() == first and not store.can_undo and store.undo() is None
    assert_same_bits(store, pristine)
    for ref in (pushed, loaded, pristine):
        assert store.can_redo and store.redo()
        assert_same_bits(store, ref)
    assert not store.can_redo


def test_nothing_to_revert_is_not_a_step(store, names):
    store.revert_all()
    assert store.set_edits([]) == [] and not store.can_undo


def test_off_edits_stay_listed_but_do_nothing(store, names, pristine):
    a = {"op": "fill", "targets": [names["mlp"]], "value": 1.0}
    b = {"op": "scale", "targets": [names["mlp"], names["norm"]], "factor": 3.0}
    store.push(a)
    store.push(b)
    both = snapshot(store)
    store.set_edits([a, {**b, "off": True}])
    assert (store.params[names["mlp"]].data == 1.0).all() and store.edits[1]["off"] is True
    assert store.edited_names() == {names["mlp"]}
    assert torch.equal(store.params[names["norm"]].data, pristine[names["norm"]])
    store.set_edits([a, b])
    assert_same_bits(store, both)


def test_changing_the_list_from_outside_is_noticed(store, names):
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 1.0})
    store.edits[0]["value"] = 5.0
    store.set_edits(store.edits)
    assert (store.params[names["mlp"]].data == 5.0).all()
    store.undo()
    assert (store.params[names["mlp"]].data == 1.0).all()


def test_revision_and_is_changed(store, names):
    n, seen = names["mlp"], {store.revision}
    store.push({"op": "scale", "targets": [n], "factor": 1.0})
    seen.add(store.revision)
    assert not store.is_changed(n) and n in store.edited_names()
    store.push({"op": "cells", "tensor": n, "mode": "set", "value": 7.0, "ranges": [[63, 64, 31, 32]]})
    seen.add(store.revision)
    assert store.is_changed(n) and not store.is_changed(names["norm"])
    with store.original_weights():
        assert store.is_changed(n)
    store.undo()
    seen.add(store.revision)
    assert not store.is_changed(n)
    store.revert_all()
    seen.add(store.revision)
    assert len(seen) == 5


# ----------------------------------------------------------- fuzz: bit for bit
class Odd(torch.nn.Module):
    """Tensors of awkward sizes and layouts: torch draws random numbers differently below 16."""

    def __init__(self):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        half = torch.randn(9, 11, generator=g).to(torch.bfloat16).float()
        half[0, 0] = -0.0
        shapes = {"single": (), "three": (3,), "fifteen": (3, 5), "sixteen": (16,), "seventeen": (17,),
                  "table": (13, 21), "empty": (0, 4)}
        for name, shape in shapes.items():
            self.register_parameter(name, torch.nn.Parameter(torch.randn(shape, generator=g)))
        self.published = torch.nn.Parameter(half)
        self.published16 = torch.nn.Parameter(torch.randn(6, 6, generator=g).half().float())
        self.turned = torch.nn.Parameter(torch.randn(7, 12, generator=g).t())
        self.cube = torch.nn.Parameter(torch.randn(5, 3, 4, generator=g).permute(2, 1, 0))


def random_edit(rng, params):
    names = [*(n for n in params if params[n].numel()), "not.there"]
    op = rng.choice(["cells"] * 4 + ["fill", "scale", "random_zero", "noise", "noise", "prune", "restore"])
    e = {"op": op}
    if op == "cells":
        e["tensor"] = rng.choice([n for n in params if params[n].numel()])
        e["mode"] = rng.choice(["set", "scale", "restore"])
        e["value"] = rng.choice([0.0, -0.0, 2.5, -1.25])
        rows, cols = reference.as_2d(params[e["tensor"]]).shape
        e["ranges"] = []
        for _ in range(rng.randint(1, 3)):  # may overlap, and may stick out of the table
            r, c = rng.randrange(rows), rng.randrange(cols)
            e["ranges"].append([r, r + rng.randint(1, 4), c, c + rng.randint(1, 5)])
        return e
    e["targets"] = rng.choices(names, k=rng.randint(1, 6))  # may repeat
    if op in ("random_zero", "prune"):
        e["fraction"] = rng.choice([0.0, 0.1, 0.5, 1.0])
    if op in ("random_zero", "noise"):
        e["seed"] = rng.randrange(5)
    if op == "noise":
        e["strength"] = rng.choice([0.1, 1.0])
    if op == "scale":
        e["factor"] = rng.choice([0.5, -1.5])
    if op == "fill":
        e["value"] = rng.choice([0.0, -0.0, 0.75])
    return e


@pytest.mark.parametrize("budget", [0, 700, 1 << 40])
def test_fuzz_matches_plain_replay(monkeypatch, budget):
    monkeypatch.setattr(history, "CHUNK", 32)
    monkeypatch.setattr(history, "SMALL_COPY", 60)
    rng = random.Random(budget)
    store = ModelStore()
    store.attach(Odd(), None, "odd")
    store.undo_budget = budget
    pristine = snapshot(store)
    lists, now = [[]], 0  # every edit list Undo and Redo can reach, and which one is current
    known = {}

    real_apply, countdown = history.Entry.apply, []

    def apply(entry, index, state, t, original, piece=None):
        if countdown and countdown[0] == 0:
            countdown[:] = countdown[1:]
            real_apply(entry, index, state, t, original, piece)
            if entry.op != "cells":
                t.fill_(123.0)  # stopped halfway: anything may be in there
            raise MemoryError
        if countdown:
            countdown[0] -= 1
        real_apply(entry, index, state, t, original, piece)

    monkeypatch.setattr(history.Entry, "apply", apply)
    failures = done = 0
    for _ in range(2000):
        current = lists[now]
        action = rng.choices(["push", "undo", "redo", "set", "toggle", "revert"], [8, 7, 4, 2, 3, 1])[0]
        if len(current) > 14:
            action = "set"  # which shortens it: keeps the reference quick
        if action == "push" or (action == "toggle" and not current):
            e = random_edit(rng, pristine)
            run, new = (lambda: store.push(e)), current + [e]
        elif action in ("undo", "redo"):
            to = now + (1 if action == "redo" else -1)
            run, new = getattr(store, action), None
            if not 0 <= to < len(lists):
                assert run() is None
                continue
        elif action == "revert":
            run, new = store.revert_all, []
        else:
            new = [dict(e) for e in current]
            if action == "toggle":
                e = rng.choice(new)
                e["off"] = not e.get("off", False)
            else:
                rng.shuffle(new)
                new = new[:rng.randint(0, 5)] + [random_edit(rng, pristine) for _ in range(rng.randint(0, 3))]
            run = lambda new=new: store.set_edits(new)  # noqa: E731
        # sometimes fail once, sometimes twice in a row (the second time while putting things back)
        countdown[:] = rng.choice([[]] * 3 + [[rng.randrange(6)], [rng.randrange(4), 0]])
        try:
            run()
        except EditError:
            failures += 1
        else:
            done += 1
            if new is None:
                now = to
            elif new or current:
                lists[now + 1:] = [new]
                now += 1
        countdown.clear()
        expected = lists[now]
        assert store.edits == expected
        assert store.can_undo == (now > 0) and store.can_redo == (now < len(lists) - 1)
        key = history.entry_text(expected)
        if key not in known:
            known[key] = reference.replay(pristine, expected)
        assert_same_bits(store, known[key])
        assert set(store.originals) == store.edited_names()
        assert store._copies.used <= budget
        for n in store.originals:
            assert torch.equal(bits(store.originals[n].float()), bits(pristine[n]))
            assert store.is_changed(n) == (not torch.equal(known[key][n], pristine[n]))
        if rng.random() < 0.1:
            with store.original_weights():
                assert_same_bits(store, pristine)
                for n in ("table", "published", "turned"):
                    assert torch.equal(store.as_2d(n), reference.as_2d(known[key][n]))
            assert_same_bits(store, known[key])
    assert failures > 30 and done > 1000


def test_random_draws_in_pieces_match_one_big_draw(monkeypatch):
    monkeypatch.setattr(history, "CHUNK", 64)
    originals = {"a": torch.randn(1003), "b": torch.randn(5), "c": torch.randn(33, 64)}
    model = torch.nn.Module()
    for n, t in originals.items():
        model.register_parameter(n, torch.nn.Parameter(t.clone()))
    store = ModelStore()
    store.attach(model, None, "m")
    edits = [{"op": op, "targets": list("abc"), "seed": 9, "strength": 0.3, "fraction": 0.3}
             for op in ("noise", "random_zero", "prune")]
    store.set_edits(edits)
    assert_same_bits(store, reference.replay(originals, edits))


@pytest.mark.parametrize("example", range(4))
def test_shipped_examples_give_the_same_numbers_as_before(example):
    from transformers import AutoModelForCausalLM, Qwen2Config

    from weightpad.preset_io import example_presets

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(Qwen2Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=24, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True))
    store = ModelStore()
    store.attach(model, None, "m")
    pristine = snapshot(store)
    edits = example_presets()[example][1]["edits"]
    store.set_edits(edits)
    assert_same_bits(store, reference.replay(pristine, edits))
    assert store.edited_names()


# ------------------------------------------------------------- memory for undo
def test_undo_copies_respect_the_budget_and_drop_the_oldest(store, names, monkeypatch):
    n = names["mlp"]  # 64 x 32 numbers of 4 bytes
    size = store.params[n].numel() * 4
    store.undo_budget = 2 * size
    for i in range(4):
        store.push({"op": "noise", "targets": [n], "strength": 0.1, "seed": i})
    assert store._copies.used <= store.undo_budget
    kept = [link for link in store._chains[n] if store._copies.get(("whole", n, link.id)) is not None]
    assert kept == store._chains[n][1:3]  # the two newest; the state before the first edit is the original
    monkeypatch.setattr(history.Entry, "apply", None)  # these two undos must not calculate anything
    store.undo()
    store.undo()


def test_default_budget(store, monkeypatch):
    from weightpad import models

    monkeypatch.setattr(models, "meminfo", lambda: (64 << 30, 2 << 30))
    assert store._undo_bytes() == int((2 << 30) * 0.15)
    monkeypatch.setattr(models, "meminfo", lambda: (64 << 30, 60 << 30))
    assert store._undo_bytes() == 1 << 30


def test_originals_are_kept_in_16_bits_when_exact(make_store, names):
    n, ref = names["mlp"], {}
    for dtype in (torch.bfloat16, torch.float16):
        s = make_store()
        s.params[n].data.copy_(s.params[n].data.to(dtype).float())
        ref = s.params[n].data.clone()
        s.push({"op": "fill", "targets": [n], "value": 1.0})
        assert s.originals[n].dtype == dtype
        first = s.original_2d(n)
        assert torch.equal(first, ref) and s.original_2d(n).data_ptr() == first.data_ptr()  # shared, not copied
        with s.original_weights():
            assert torch.equal(s.params[n].data, ref) and torch.equal(s.original_2d(n), ref)
        assert s.originals[n].dtype == dtype
    s = make_store()
    s.push({"op": "fill", "targets": [n], "value": 1.0})
    assert s.originals[n].dtype == torch.float32


def test_estimate_edit_bytes(store, names):
    n = names["mlp"]
    size = store.params[n].numel() * 4
    fill = {"op": "fill", "targets": [n, "gone"], "value": 1.0}
    assert store.estimate_edit_bytes(fill) == size
    assert store.estimate_edit_bytes({"op": "prune", "targets": [n], "fraction": 0.5}) == 2 * size
    store.push(fill)
    assert store.estimate_edit_bytes(fill) == 0
    assert store.estimate_edit_bytes({**fill, "targets": [names["norm"]], "off": True}) == 0
    with pytest.raises(EditError):
        store.estimate_edit_bytes({"op": "explode"})


# ------------------------------------------------------------- prune and noise
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.float64])
def test_prune_limit_matches_kthvalue(dtype):
    g = torch.Generator().manual_seed(0)
    tensors = [torch.randn(1000, generator=g), torch.randint(-3, 4, (1000,), generator=g).float(),  # many ties
               torch.zeros(50), torch.tensor([-0.0, 0.0, 1.0, -1.0]), torch.tensor([float("inf"), 1.0, -2.0])]
    for t in tensors:
        t = t.to(dtype)
        for fraction in (0.001, 0.1, 0.25, 0.5, 0.999, 1.0):
            k = int(t.numel() * fraction)
            limit = history._prune_limit(t, fraction)
            assert limit == (t.abs().kthvalue(k).values.item() if k else None)


def test_prune_with_nan(store, names):
    n = names["mlp"]
    flat = store.params[n].data.view(-1)
    flat[:3] = float("nan")
    store.push({"op": "prune", "targets": [n], "fraction": 1.0})
    assert flat[:3].isnan().all() and (flat[3:] == 0).all()
    store.undo()
    flat.fill_(float("nan"))
    store.push({"op": "prune", "targets": [n], "fraction": 0.5})
    assert flat.isnan().all()


def test_noise_with_nan_spares_the_other_numbers(store, names, pristine):
    n = names["mlp"]
    flat = store.params[n].data.view(-1)
    flat[0], flat[1] = float("nan"), float("inf")
    store.push({"op": "noise", "targets": [n], "strength": 0.5, "seed": 1})
    assert flat[0].isnan() and flat[1].isinf() and flat[2:].isfinite().all()
    assert not torch.equal(flat[2:], pristine[n].view(-1)[2:])


# ------------------------------------------------------ busy, and Compare's swap
def test_every_change_needs_the_lease(store, names):
    e = {"op": "fill", "targets": [names["mlp"]], "value": 1.0}
    store.push(e)
    store.push(e)
    store.undo()
    lease = store.acquire("chat", "The model is replying.")
    swap = lambda lease=None: store.original_weights(lease=lease).__enter__()  # noqa: E731
    actions = [lambda **k: store.push(e, **k), lambda **k: store.set_edits([], **k), store.revert_all, store.undo,
               store.redo, store.unload, lambda **k: store.attach(store.model, None, "x", **k), swap]
    before = snapshot(store)
    for action in actions:
        with pytest.raises(StoreBusy, match="replying"):
            action()
    assert_same_bits(store, before)
    assert len(store.edits) == 1
    store.push(e, lease=lease)
    assert store.undo(lease=lease) and store.redo(lease=lease)
    store.set_edits([e], lease=lease)
    store.revert_all(lease=lease)
    with store.original_weights(lease=lease):
        pass
    store.unload(lease=lease)
    lease.release()


def test_reads_stay_right_while_compare_swaps(store, names, pristine):
    n = names["mlp"]
    store.push({"op": "fill", "targets": [n], "value": 1.0})
    view = store.as_2d(n)
    seen = {}

    def look():
        seen["edited"], seen["original"] = store.as_2d(n).clone(), store.original_2d(n).clone()

    with store.original_weights():
        t = threading.Thread(target=look)
        t.start()
        t.join()
        assert torch.equal(store.params[n].data, pristine[n])
        assert view.data_ptr() == store.as_2d(n).data_ptr()  # what the grid shows stays valid
    assert (seen["edited"] == 1).all() and torch.equal(seen["original"], pristine[n])


def test_no_change_and_no_second_swap_during_compare(store, names):
    e = {"op": "fill", "targets": [names["mlp"]], "value": 1.0}
    store.push(e)
    edited = snapshot(store)
    with store.original_weights():
        for action in (lambda: store.push(e), store.undo, store.revert_all, store.unload,
                       lambda: store.original_weights().__enter__(), lambda: store.export("nowhere")):
            with pytest.raises(StoreBusy, match="comparison"):
                action()
    assert_same_bits(store, edited)
    store.undo()


# ----------------------------------------------------------- other architectures
def test_gpt2_style_model():
    from transformers import AutoModelForCausalLM, GPT2Config

    store = ModelStore()
    store.attach(AutoModelForCausalLM.from_config(GPT2Config(vocab_size=64, n_embd=16, n_layer=3, n_head=2)), None, "g")
    assert layer_of("transformer.h.2.attn.c_attn.weight") == 2 and store.num_layers() == 3
    assert store.head_info() == (2, 8) and store.mlp_size() is None
    assert is_norm("transformer.h.0.ln_1.weight") and is_norm("transformer.ln_f.weight")
    assert layer_of("transformer.wte.weight") is None


def test_model_without_the_usual_settings():
    store = ModelStore()
    assert store.head_info() is None and store.mlp_size() is None
    store.attach(torch.nn.Linear(3, 2), None, "plain")
    assert store.head_info() is None and store.mlp_size() is None and store.num_layers() == 0


def test_empty_tensors_are_left_alone():
    store = ModelStore()
    store.attach(Odd(), None, "odd")
    for e in whole_ops({"mlp": "empty", "norm": "three"}):
        store.push(e)
    assert store.as_2d("empty").shape == (0, 0) and store.edited_names() == {"three"}
    store.revert_all()


@pytest.mark.parametrize("name", ["single", "turned", "cube"])
def test_cell_edits_reach_odd_tensors(name):
    store = ModelStore()
    store.attach(Odd(), None, "odd")
    before = store.params[name].data.clone()
    store.push({"op": "cells", "tensor": name, "mode": "set", "value": 9.0, "ranges": [[0, 1, 0, 1]]})
    assert store.params[name].data.reshape(-1)[0] == 9.0 and store.as_2d(name)[0, 0] == 9.0
    assert (store.params[name].data == 9.0).sum() == 1
    store.undo()
    assert torch.equal(store.params[name].data, before)


# ------------------------------------------------------------------- opening
def edit_checkpoint(folder, change):
    from safetensors.torch import load_file, save_file

    tensors = load_file(folder / "model.safetensors")
    change(tensors)
    save_file(tensors, folder / "model.safetensors", metadata={"format": "pt"})


def test_incomplete_model_is_refused(chat_store, tmp_path):
    chat_store.export(str(tmp_path / "m"))
    ModelStore().load(str(tmp_path / "m"))  # tied output weights are not stored, and that is fine
    edit_checkpoint(tmp_path / "m", lambda t: t.pop("model.layers.1.mlp.up_proj.weight"))
    store = ModelStore()
    with pytest.raises(LoadError, match="incomplete.*up_proj"):
        store.load(str(tmp_path / "m"))
    assert not store.loaded


def test_old_pickle_weights_and_remote_code_are_not_used(chat_store, tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    folder = tmp_path / "m"
    chat_store.export(str(folder))
    seen = []
    for cls in (AutoModelForCausalLM, AutoTokenizer):
        real = cls.from_pretrained
        monkeypatch.setattr(cls, "from_pretrained",
                            lambda *a, real=real, **k: seen.append(k.get("trust_remote_code")) or real(*a, **k))
    ModelStore().load(str(folder))
    assert seen == [False, False]
    (folder / "model.safetensors").unlink()
    torch.save(chat_store.model.state_dict(), folder / "pytorch_model.bin")
    with pytest.raises((OSError, ValueError)):
        ModelStore().load(str(folder))


def test_whole_numbers_beyond_64_bits(store, names):
    """torch refuses them, although they fit in a model's numbers."""
    store.push({"op": "fill", "targets": [names["mlp"]], "value": 10**20})
    store.push({"op": "scale", "targets": [names["norm"]], "factor": -10**20})
    store.push({"op": "cells", "tensor": names["mlp"], "mode": "scale", "value": 2**64, "ranges": [[0, 1, 0, 1]]})
    t = store.as_2d(names["mlp"])
    assert t[0, 0] == torch.tensor(1e20 * 2**64) and t[1, 1] == torch.tensor(1e20)


# ---------------------------------------------------------------- the key of a state
def test_weights_key_names_the_numbers_not_the_moment(make_store, names):
    store = make_store()
    noise = {"op": "noise", "targets": [names["mlp"]], "strength": 0.5, "seed": 1}
    scale = {"op": "scale", "targets": [names["mlp"]], "factor": 2.0}
    fill = {"op": "fill", "targets": [names["norm"]], "value": 1.0}
    keys = [store.weights_key]
    for e in (noise, scale):
        store.push(e)
        keys.append(store.weights_key)
    assert len(set(keys)) == 3
    revision = store.revision
    with store.trial() as use:
        use([fill])
        assert store.weights_key not in keys
    assert store.weights_key == keys[2] and store.revision > revision  # the chat relies on the revision going up
    with store.original_weights():
        assert store.weights_key == keys[2]
    store.undo()
    assert store.weights_key == keys[1]
    store.redo()
    assert store.weights_key == keys[2]
    store.set_edits([{**noise, "label": "my noise"}, {**fill, "off": True}, scale])
    assert store.weights_key == keys[2]
    store.set_edits([scale, noise])
    assert store.weights_key not in keys
    store.revert_all()
    assert store.weights_key == keys[0]
    assert make_store().weights_key != keys[0]  # another model


# ------------------------------------------------------------- two edits that look the same
def test_identical_edits_stay_two(store, names):
    """The agent recognises its own edits by their Entry, so nobody else's may take that place."""
    same = {"op": "scale", "targets": [names["mlp"]], "factor": 1.5}
    other = {"op": "fill", "targets": [names["norm"]], "value": 0.5}
    for e in (same, other, same):
        store.push(e)
    mine, _between, agents = store._entries
    before = snapshot(store)

    store.set_edits([*store.edits[:1], {**store.edits[1], "off": True}, *store.edits[2:]])
    assert store._entries[0] is mine and store._entries[2] is agents
    store.set_edits(copy.deepcopy(store.edits[:1]) + [other, copy.deepcopy(store.edits[2])])  # other dicts, same places
    assert store._entries[0] is mine and store._entries[2] is agents
    assert_same_bits(store, before)

    store.set_edits([{**store.edits[0], "off": True}, *copy.deepcopy(store.edits[1:])])
    assert store._entries[0] is not mine and store._entries[2] is agents
    store.undo()
    assert store._entries[0] is mine and store._entries[2] is agents
    store.set_edits(store.edits[1:])  # the panel deletes the first one: what stays is the other one
    assert store._entries[1] is agents
    store.undo()
    store.set_edits([store.edits[2], store.edits[0]])  # and it can move them
    assert store._entries[0] is agents and store._entries[1] is mine
    store.undo()
    assert_same_bits(store, before)
    store.set_edits([same, same, same])  # one more than there were
    assert len({id(entry) for entry in store._entries}) == 3
    store.undo()
    assert_same_bits(store, before)
