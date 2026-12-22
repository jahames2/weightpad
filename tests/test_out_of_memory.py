# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Running out of memory at any moment: the numbers are what the edit list says, or the store says they aren't."""
import copy
import random
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import replay_reference as reference
from conftest import snapshot
from test_store import Odd, assert_same_bits, random_edit
from weightpad import history, model_store, saving
from weightpad.gguf_export import export_gguf, unsupported_reason
from weightpad.model_store import EditError, ModelStore, NotEnoughMemory
from weightpad.scoring import AnalysisError, perplexity


class Failing(TorchDispatchMode):
    """Every torch call from the `first`-th on fails, `count` times; `after`: when its work is done already."""

    def __init__(self, first, count, after=False):
        super().__init__()
        self.calls, self.first, self.count, self.after, self.hits = 0, first, count, after, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        now = self.first <= self.calls < self.first + self.count
        self.calls += 1
        result = None if now and not self.after else func(*args, **(kwargs or {}))
        if now:
            self.hits += 1
            raise RuntimeError("DefaultCPUAllocator: can't allocate memory")
        return result


def wrong(store, right):
    def same(a, b):
        return torch.equal(a.contiguous().view(-1).view(torch.int32), b.contiguous().view(-1).view(torch.int32))
    return {n for n, v in right.items() if not same(store.params[n].data, v)}


def odd_store(budget=0):
    store = ModelStore()
    store.attach(Odd(), None, "odd")
    store.undo_budget = budget
    return store


ALL = ["table", "published", "seventeen", "turned"]
ACTIONS = {
    "push": lambda s: s.push({"op": "noise", "targets": ALL, "strength": 0.5, "seed": 2}),
    "prune": lambda s: s.push({"op": "prune", "targets": ALL, "fraction": 0.3}),
    "undo": lambda s: s.undo(),
    "set_edits": lambda s: s.set_edits([{"op": "random_zero", "targets": ALL[::-1], "fraction": 0.5, "seed": 3}]),
    "revert": lambda s: s.revert_all(),
}


@pytest.mark.parametrize("budget", [0, 1 << 30])
@pytest.mark.parametrize("action", ACTIONS)
def test_failure_at_every_step(action, budget):
    """However many calls in a row fail, and wherever that starts."""
    damages = 0
    for count in (1, 3, 10**9):
        for after in (False, True):
            first = 0
            while True:
                store = odd_store(budget)
                pristine = snapshot(store)
                store.push({"op": "noise", "targets": ["table", "published"], "strength": 0.1, "seed": 1})
                store.push({"op": "scale", "targets": ["table"], "factor": 1.5})
                before, right, key = copy.deepcopy(store.edits), snapshot(store), store.weights_key
                revision, failing = store.revision, Failing(first, count, after)
                try:
                    with failing:
                        ACTIONS[action](store)
                except EditError as ex:
                    assert store.edits == before and len(store._undo_stack) == 2 and not store.redo_stack
                    assert wrong(store, right) <= set(store.damaged) <= set(store.originals)
                    if store.damaged:
                        damages += 1
                        assert ex.user_message == store.damage_text() and store.damaged[0] in ex.user_message
                        assert "nothing was changed" not in ex.user_message
                        assert store.revision > revision and store.weights_key != key
                        store.rebuild()
                    else:
                        assert "nothing was changed" in ex.user_message and store.revision == revision
                    assert store.damaged == () and store.weights_key == key
                    assert_same_bits(store, right)
                    ACTIONS[action](store)
                assert store.damaged == ()
                assert_same_bits(store, reference.replay(pristine, store.edits))
                assert set(store.originals) == set(store._chains)
                if not failing.hits:
                    break
                first += 1
    assert damages > 0  # otherwise nothing of this was tested


@pytest.fixture
def damaged(chat_store):
    """A store that couldn't put its numbers back, what they should be, and the name of the first table."""
    name = next(n for n in chat_store.params if "mlp.down_proj" in n)
    chat_store.undo_budget = 0
    chat_store.push({"op": "noise", "targets": [name], "strength": 0.5, "seed": 1})
    right = snapshot(chat_store)
    # the draw and everything after it fails, when the first numbers are changed already
    for first in range(1000):
        with pytest.raises(EditError), Failing(first, 10**9):
            chat_store.push({"op": "noise", "targets": [name], "strength": 0.5, "seed": 2})
        if chat_store.damaged:
            break
    assert chat_store.damaged == (name,)
    return chat_store, right, name


def test_nothing_is_saved_while_numbers_are_wrong(damaged, tmp_path):
    store, right, name = damaged
    with pytest.raises(saving.SaveError, match="wrong numbers"):
        saving.save_folder(store, tmp_path / "m")
    with pytest.raises(ValueError, match="wrong numbers"):
        export_gguf(store, tmp_path / "m.gguf")
    with pytest.raises(EditError, match="wrong numbers"):
        store.export(str(tmp_path / "m"))
    with pytest.raises(AnalysisError, match="wrong numbers"):
        perplexity(store)
    assert "wrong numbers" in unsupported_reason(store) and not list(tmp_path.iterdir())
    assert store.is_changed(name) and name in store.edited_names()
    store.rebuild()
    assert_same_bits(store, right)
    assert unsupported_reason(store) is None
    saving.save_folder(store, tmp_path / "m")


def test_any_change_repairs_the_numbers(damaged):
    store, right, _name = damaged
    other = next(n for n in store.params if "embed" in n)
    store.push({"op": "scale", "targets": [other], "factor": 2.0})
    assert store.damaged == ()
    store.undo()
    assert_same_bits(store, right)


def test_rebuild_that_fails_says_so_and_can_be_repeated(damaged):
    store, right, name = damaged
    with pytest.raises(NotEnoughMemory, match="wrong numbers"), Failing(0, 10**9):
        store.rebuild()
    assert store.damaged == (name,)
    with store.trial():  # nothing is tried, but its end is a chance to repair
        pass
    assert store.damaged == ()
    assert_same_bits(store, right)


def test_loading_another_model_forgets_the_damage(damaged):
    store, _right, _name = damaged
    store.unload()
    assert store.damaged == () and store.damage_text() is None


def test_putting_back_in_small_pieces_gives_the_same_numbers(monkeypatch):
    monkeypatch.setattr(history, "CHUNK", 1 << 30)
    monkeypatch.setattr(model_store, "SMALL_PIECE", 16)
    for op in ({"op": "noise", "strength": 0.5}, {"op": "random_zero", "fraction": 0.5},
               {"op": "prune", "fraction": 0.4}):
        store = odd_store()
        store.push({**op, "targets": ["cube", "seventeen", "table", "published"]})
        right = snapshot(store)
        for t in store.params.values():
            t.data.fill_(7.0)
        for p, name in ((store.params[n], n) for n in right if n not in store.originals):
            p.data.copy_(right[name])
        store._roll_back({name: (b"", False) for name in store.originals})
        assert store.damaged == ()
        assert_same_bits(store, right)


# ------------------------------------------------------------- a real limit, nothing simulated
LIMITED = textwrap.dedent("""
    import resource, sys, torch
    sys.path[:0] = sys.argv[2:]
    from weightpad.model_store import EditError, ModelStore
    torch.set_num_threads(1)

    class Two(torch.nn.Module):
        def __init__(self):
            super().__init__()
            torch.manual_seed(0)
            self.a = torch.nn.Parameter(torch.randn(2000, 2500))
            self.b = torch.nn.Parameter(torch.randn(4000, 5000))

    s = ModelStore()
    s.attach(Two(), None, "x")
    s.undo_budget = 0
    s.push({"op": "noise", "targets": ["a"], "strength": .1, "seed": 1})
    before, right = list(s.edits), {k: p.data.clone() for k, p in s.params.items()}
    used = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
    resource.setrlimit(resource.RLIMIT_AS, (used + int(sys.argv[1]) * 2**20, resource.RLIM_INFINITY))
    try:
        s.push({"op": "noise", "targets": ["a", "b"], "strength": .1, "seed": 2})
        result = "changed"
    except EditError as ex:
        result = ex.user_message
    resource.setrlimit(resource.RLIMIT_AS, (resource.RLIM_INFINITY, resource.RLIM_INFINITY))
    if result != "changed":
        assert s.edits == before and not s.damaged and "nothing was changed" in result, result
        assert all(torch.equal(s.params[k].data, right[k]) for k in right), "wrong numbers"
        assert set(s.originals) == {"a"}
    print(result)
""")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs Linux memory limits")
@pytest.mark.parametrize("megabytes", [40, 80, 100, 120])
def test_real_memory_limit(megabytes):
    folder = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", LIMITED, str(megabytes), str(folder)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip()


# ---------------------------------------------------------------------- random steps
@pytest.mark.parametrize("budget", [0, 700, 1 << 40])
def test_fuzz_with_failing_memory(monkeypatch, budget):
    monkeypatch.setattr(history, "CHUNK", 32)
    monkeypatch.setattr(model_store, "SMALL_PIECE", 16)
    monkeypatch.setattr(history, "SMALL_COPY", 60)
    rng = random.Random(budget + 1)
    store = odd_store(budget)
    pristine = snapshot(store)
    known, keys = {}, {}
    failures = damages = 0

    def right():
        key = history.entry_text(store.edits)
        if key not in known:
            known[key] = reference.replay(pristine, store.edits)
        return known[key]

    def step():
        action = rng.choices(["push", "undo", "redo", "set", "toggle", "revert", "trial"], [8, 7, 4, 2, 3, 1, 3])[0]
        edits = store.edits
        if len(edits) > 12:
            action = "set"
        if action == "push" or not edits and action in ("toggle", "set"):
            store.push(random_edit(rng, pristine))
        elif action in ("undo", "redo"):
            getattr(store, action)()
        elif action == "revert":
            store.revert_all()
        elif action == "trial":
            with store.trial() as use:
                for _ in range(rng.randint(1, 3)):
                    use([*edits, random_edit(rng, pristine)] if rng.random() < 0.5 else [random_edit(rng, pristine)])
        else:
            new = [dict(e) if rng.random() < 0.5 else e for e in edits]
            if action == "toggle":
                i = rng.randrange(len(new))
                new[i] = {**new[i], "off": not new[i].get("off", False)}
            else:
                rng.shuffle(new)
                new = new[:rng.randint(0, 5)] + new[:1]  # with one of them twice
            store.set_edits(new)

    for _ in range(1000):
        before, stacks = copy.deepcopy(store.edits), (len(store._undo_stack), len(store.redo_stack))
        failing = Failing(rng.randrange(80), rng.choice([1, 2, 6, 40, 10**9]), rng.random() < 0.3)
        try:
            if rng.random() < 0.5:
                with failing:
                    step()
            else:
                step()
        except EditError as ex:
            failures += 1
            if "after the test" not in ex.user_message:
                assert store.edits == before and stacks == (len(store._undo_stack), len(store.redo_stack))
        assert wrong(store, right()) <= set(store.damaged)
        if store.damaged:
            damages += 1
            if rng.random() < 0.5:
                store.rebuild()
            else:
                store.undo() or store.redo() or store.rebuild()
        assert store.damaged == () and not wrong(store, right())
        assert set(store.originals) == set(store._chains)
        # the same key, the same numbers
        assert not wrong(store, keys.setdefault(store.weights_key, right()))
        assert len({id(entry) for entry in store._entries}) == len(store._entries)
    assert failures > 50 and damages > 5


# ------------------------------------------------------------- the original model for a comparison
def test_comparison_that_would_fill_the_memory_is_refused(monkeypatch, store, names):
    size = store.params[names["mlp"]].numel()
    for n in store.params.values():
        n.data.copy_(n.data.to(torch.bfloat16))
    store.push({"op": "scale", "targets": [names["mlp"]], "factor": 2.0})
    assert store.estimate_original_bytes() == 4 * size  # 2 more bytes for each number, and the packed copy meanwhile
    need = 4 * size + model_store.SPARE_MEMORY
    edited = snapshot(store)
    monkeypatch.setattr(model_store._models, "meminfo", lambda: (need * 9, need - 1))
    with pytest.raises(EditError, match="free memory, but only") as err:
        with store.original_weights():
            raise AssertionError("it started anyway")
    assert isinstance(err.value, MemoryError) and "Close other programs" in err.value.user_message
    assert store._swapped is None
    assert_same_bits(store, edited)
    monkeypatch.setattr(model_store._models, "meminfo", lambda: (need * 9, need))
    with store.original_weights():
        pass
    monkeypatch.setattr(model_store._models, "meminfo", lambda: (need * 9, 1))
    store.undo()
    with store.original_weights():  # nothing to unpack, so nothing is needed
        pass


def test_trying_the_same_edits_repairs_the_numbers(damaged):
    store, right, _name = damaged
    with store.trial() as use:
        use(store.edits)
        assert_same_bits(store, right)
