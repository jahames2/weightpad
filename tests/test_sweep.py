# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import copy
import json

import pytest
import torch
from conftest import snapshot

from weightpad import sweep as sweeping
from weightpad.edits import EditError
from weightpad.lease import StoreBusy
from weightpad.scoring import AnalysisError, perplexity
from weightpad.sweep import at_strength, default_values, strength_key, sweep, value_text

TEXTS = ["The cat sat on the mat.", "Rain fell all day."]
UP = "model.layers.0.mlp.up_proj.weight"
DOWN = "model.layers.1.mlp.down_proj.weight"
NORM = "model.norm.weight"
PRUNE = {"op": "prune", "targets": [UP, DOWN], "fraction": 0.3}


def state(store):
    """Everything a user could notice."""
    return {"numbers": snapshot(store), "originals": {n: t.clone() for n, t in store.originals.items()},
            "edits": copy.deepcopy(store.edits), "undo": list(store._undo_stack), "redo": list(store.redo_stack),
            "changed": store.edited_names()}


def assert_same(store, before):
    after = state(store)
    for part in ("numbers", "originals"):
        assert after[part].keys() == before[part].keys()
        for n, t in before[part].items():
            assert torch.equal(after[part][n].view(torch.uint8) if t.dim() else after[part][n],
                               t.view(torch.uint8) if t.dim() else t), n
    for part in ("edits", "undo", "redo", "changed"):
        assert after[part] == before[part], part


@pytest.fixture
def edited(chat_store):
    """A store with edits of every kind, something to undo and something to redo."""
    s = chat_store
    s.push({"op": "noise", "targets": [UP, NORM], "strength": 0.2, "seed": 3})
    s.push({"op": "cells", "tensor": UP, "mode": "set", "value": 0.5, "ranges": [[1, 4, 2, 9]]})
    s.push({"op": "prune", "targets": [UP], "fraction": 0.1})
    s.push({"op": "scale", "targets": [DOWN], "factor": 1.1, "off": True})
    s.push({"op": "fill", "targets": [NORM], "value": 1.0})
    s.push({"op": "random_zero", "targets": [DOWN], "fraction": 0.2, "seed": 9})
    s.undo()
    return s


@pytest.mark.parametrize("budget", [None, 0])
@pytest.mark.parametrize("base", ["current", "original"])
@pytest.mark.parametrize("edit", [
    PRUNE, {"op": "noise", "targets": [NORM, UP], "strength": 1, "seed": 4},
    {"op": "scale", "targets": [UP], "factor": 2},
    {"op": "random_zero", "targets": [DOWN], "fraction": 0.5, "off": True},
    {"op": "cells", "tensor": UP, "mode": "scale", "value": 3.0, "ranges": [[0, 5, 0, 5]]}])
def test_leaves_no_trace(edited, edit, base, budget):
    edited.undo_budget = budget
    before, live = state(edited), edited.edits
    result = sweep(edited, edit, [0.5, 0.25], texts=TEXTS, base=base)
    assert [p.value for p in result.points] == [0.5, 0.25] and not result.cancelled
    assert_same(edited, before)
    assert edited.edits is live
    numbers = before["numbers"]
    edited.redo()
    while edited.can_undo:
        edited.undo()
    while edited.can_redo:
        edited.redo()
    edited.undo()
    assert all(torch.equal(p.data, numbers[n]) for n, p in edited.params.items())


@pytest.mark.parametrize("base", ["current", "original"])
def test_scores_are_those_of_the_ordinary_edit(edited, base, make_chat_store):
    result = sweep(edited, PRUNE, [0.0, 0.4, 0.8], texts=TEXTS, base=base)
    assert result.points[0].score == result.baseline.score
    for point in [result.baseline, *result.points]:
        other = make_chat_store()
        other.set_edits([*(edited.edits if base == "current" else []), at_strength(PRUNE, point.value)])
        assert perplexity(other, TEXTS) == point.score
    assert len({p.score.loss for p in result.points}) == 3
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["points"][1]["value"] == 0.4


@pytest.fixture
def make_chat_store():
    from conftest import build_chat_model, build_tokenizer

    from weightpad.model_store import ModelStore

    def make():
        s = ModelStore()
        s.attach(build_chat_model(), build_tokenizer(), "tiny-chat")
        return s

    return make


def test_cancel_keeps_finished_points(edited):
    before, points = state(edited), []
    result = sweep(edited, PRUNE, [0.2, 0.4, 0.6], texts=TEXTS, base="original", on_point=points.append,
                   cancel=lambda: len(points) == 2)
    assert result.cancelled and result.points == points and [p.value for p in points] == [0.2, 0.4]
    assert_same(edited, before)
    assert edited.busy_kind is None
    result = sweep(edited, PRUNE, [0.2], texts=TEXTS, cancel=lambda: True)
    assert result.cancelled and result.baseline is None and result.points == []
    assert_same(edited, before)


def test_failure_leaves_no_trace(edited, monkeypatch):
    before = state(edited)

    def boom(_point):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        sweep(edited, PRUNE, [0.2, 0.4], texts=TEXTS, on_point=boom)
    assert_same(edited, before)

    from weightpad.history import Entry

    real, calls = Entry.apply, []

    def out_of_memory(self, *args):
        real(self, *args)
        if self.edit.get("fraction") == 0.4:
            calls.append(1)
            if len(calls) == 2:  # half-way: the first tensor is done, the second one was just written to
                raise MemoryError

    monkeypatch.setattr(Entry, "apply", out_of_memory)
    with pytest.raises(EditError, match="free memory"):
        sweep(edited, PRUNE, [0.2, 0.4], texts=TEXTS)
    assert len(calls) == 2
    assert_same(edited, before)
    assert edited.busy_kind is None


def test_replies(chat_store):
    before = state(chat_store)
    random = torch.random.get_rng_state()
    result = sweep(chat_store, PRUNE, [0.0, 0.9], texts=TEXTS, prompts=["Hi", "Why?"], reply_tokens=5)
    assert torch.equal(torch.random.get_rng_state(), random)
    assert result.baseline.replies == result.points[0].replies
    assert all(len(p.replies) == 2 and all(isinstance(r, str) for r in p.replies) for p in result.points)
    again = sweep(chat_store, PRUNE, [0.9], texts=TEXTS, prompts=["Hi", "Why?"], reply_tokens=5)
    assert again.points[0] == result.points[1]
    assert_same(chat_store, before)


def test_replies_are_what_the_chat_would_say(chat_store):
    from weightpad.chat import GenWorker

    settings = {"max_tokens": 8, "temperature": 0, "seed": 0}
    worker = GenWorker(chat_store, {"edited": [{"role": "user", "content": "Hi"}]}, False, settings)
    said = []
    worker.pane_done.connect(lambda _pane, text: said.append(text))
    worker.run()
    result = sweep(chat_store, PRUNE, [0.5], texts=TEXTS, prompts=["Hi"], reply_tokens=8)
    assert result.baseline.replies == [said[0].strip()]


def test_cancel_in_the_middle_of_a_reply(chat_store):
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 5  # two texts, one prompt, then the third word of the reply

    result = sweep(chat_store, PRUNE, [0.5], texts=TEXTS, prompts=["Hi"], reply_tokens=50, cancel=cancel)
    assert result.cancelled and result.baseline is None and len(calls) == 6


def test_broken_points_have_no_replies(chat_store):
    edit = {"op": "fill", "targets": [NORM], "value": 0.0}
    result = sweep(chat_store, edit, [3e38, 0.0], texts=TEXTS, prompts=["Hi"], reply_tokens=3)
    broken, fine = result.points
    assert broken.score.broken and broken.replies == []
    assert not fine.score.broken and len(fine.replies) == 1
    assert result.baseline.value is None


def test_progress(chat_store):
    seen = []
    sweep(chat_store, PRUNE, [0.0, 0.5], texts=TEXTS, prompts=["Hi"], reply_tokens=2,
          progress=lambda *a: seen.append(a))
    done = [d for d, _t, _x in seen]
    assert done == sorted(done) and {t for _d, t, _x in seen} == {9} and done[-1] == 9
    assert "Strength 50%" in {x for _d, _t, x in seen}


def test_refuses_what_makes_no_sense(chat_store, monkeypatch):
    for edit, values, words in [
            ({"op": "restore", "targets": [UP]}, None, "no strength"),
            ({"op": "fill", "targets": [UP], "value": 1.0}, None, "Enter the values"),
            (PRUNE, [], "Enter the values"),
            ({**PRUNE, "targets": ["nothing"]}, None, "doesn't touch"),
            ({"op": "cells", "tensor": UP, "mode": "scale", "value": 1, "ranges": [[900, 901, 0, 1]]}, None, "touch")]:
        with pytest.raises(AnalysisError, match=words):
            sweep(chat_store, edit, values, texts=TEXTS)
    with pytest.raises(EditError, match="between 0 and 1"):
        sweep(chat_store, PRUNE, [0.5, 1.5], texts=TEXTS)
    monkeypatch.setattr(sweeping._models, "meminfo", lambda: (8 << 30, 1 << 20))
    with pytest.raises(AnalysisError, match="free memory"):
        sweep(chat_store, PRUNE, texts=TEXTS)
    assert chat_store.busy_kind is None and chat_store.revision == 1


def test_strengths():
    assert default_values(PRUNE)[0] == 0.0 and default_values({"op": "fill", "targets": [], "value": 1}) is None
    cells = {"op": "cells", "tensor": UP, "mode": "scale", "value": 1, "ranges": [], "label": "x", "off": True}
    assert strength_key(cells) == "value" and default_values(cells) == sweeping.DEFAULT_VALUES["scale"]
    assert at_strength(cells, 2) == {"op": "cells", "tensor": UP, "mode": "scale", "value": 2, "ranges": []}
    assert [value_text(PRUNE, 0.05), value_text(cells, 1.5), value_text({"op": "noise"}, 0.3)] == ["5%", "× 1.5", "0.3"]
    for op, values in sweeping.DEFAULT_VALUES.items():
        assert values == sorted(set(values)) and sweeping.NO_CHANGE[op] in values


# --------------------------------------------------------------- store.trial itself
def test_trial_hides_nothing_from_readers_but_the_list(edited):
    mine = copy.deepcopy(edited.edits)
    with edited.trial() as use:
        use([{"op": "fill", "targets": [UP], "value": 7.0}])
        assert edited.as_2d(UP).unique().tolist() == [7.0]
        assert edited.edited_names() == {UP}
        assert edited.edits == mine
        for change in (edited.undo, edited.redo, edited.revert_all, lambda: edited.push(PRUNE),
                       lambda: edited.trial().__enter__()):
            with pytest.raises(StoreBusy):
                change()
        assert "skipped" in use([{"op": "fill", "targets": ["no such tensor"], "value": 7.0}])[0]
    assert edited.can_undo and edited.can_redo


def test_trial_needs_the_lease(chat_store):
    with chat_store.acquire("chat", "Chatting") as lease:
        with pytest.raises(StoreBusy), chat_store.trial():
            pass
        with chat_store.trial(lease) as use:
            use([PRUNE])


def test_when_memory_runs_out_while_putting_edits_back(edited, monkeypatch):
    before = state(edited)
    real, failing = type(edited)._change, []

    def change(self, keep, added, keep_copies=True):
        if failing:
            raise EditError("There isn't enough free memory for this.")
        return real(self, keep, added, keep_copies)

    monkeypatch.setattr(type(edited), "_change", change)
    with pytest.raises(EditError, match="choose Undo"):
        with edited.trial() as use:
            use([{"op": "fill", "targets": [UP], "value": 7.0}])
            failing.append(1)
    assert edited.edits == [{"op": "fill", "targets": [UP], "value": 7.0}]  # the list says what the numbers are
    failing.clear()
    edited.undo()
    after = state(edited)
    assert after["edits"] == before["edits"]
    assert all(torch.equal(after["numbers"][n], t) for n, t in before["numbers"].items())


# ---------------------------------------------------------------------- as a background job
@pytest.mark.parametrize("stop", [False, True])
def test_as_a_background_job(qtbot, edited, stop):
    from weightpad.jobs import Job

    before, points = state(edited), []

    def work(job):
        def on_point(point):
            points.append(point)
            if stop:
                job.cancel()

        return sweep(edited, PRUNE, [0.2, 0.4], job.lease, TEXTS, prompts=["Hi"], reply_tokens=3, progress=job.report,
                     cancel=lambda: job.cancelled, on_point=on_point)

    job = Job(edited, "analysis", "Testing…", work)
    job.failed.connect(lambda *a: pytest.fail(str(a)))
    with qtbot.waitSignal(job.done, timeout=20_000) as signal:
        job.start_job()
    result = signal.args[0]
    assert result.points == points and len(points) == (1 if stop else 2) and result.cancelled == stop
    assert_same(edited, before)
    assert edited.busy_kind is None


# ---------------------------------------------------------------- estimate, original replies, words
def test_the_estimate_leaves_no_trace(edited):
    before = state(edited)
    assert sweeping.estimate_seconds(edited, PRUNE, [0.0, 0.5], prompts=["Hi"], reply_tokens=5) > 0
    assert_same(edited, before)
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 2

    with pytest.raises(sweeping.Cancelled):
        sweeping.estimate_seconds(edited, PRUNE, [0.5], cancel=cancel)
    assert_same(edited, before)
    assert edited.busy_kind is None


def test_the_original_model_answers_too(edited):
    before, seen, started = state(edited), [], []
    result = sweep(edited, PRUNE, [0.5], texts=TEXTS, prompts=["Hi"], reply_tokens=6, on_baseline=started.append,
                   progress=lambda *a: seen.append(a))
    assert_same(edited, before)
    assert started == [result]
    with edited.original_weights():
        assert result.original_replies == [sweeping.write_reply(edited, "Hi", 6)]
    done = [d for d, _t, _x in seen]
    assert done == sorted(done) and {t for _d, t, _x in seen} == {7} and done[-1] == 7
    result = sweep(edited, PRUNE, [0.5], texts=TEXTS, prompts=["Hi"], reply_tokens=6, base="original")
    assert result.original_replies == result.baseline.replies


def test_a_model_that_is_already_broken_is_refused(chat_store):
    chat_store.push({"op": "fill", "targets": [NORM], "value": 3e38})
    before = state(chat_store)
    with pytest.raises(AnalysisError, match="already broken"):
        sweep(chat_store, PRUNE, [0.5], texts=TEXTS)
    assert_same(chat_store, before)


def made_up(op, *points):
    from weightpad.scoring import Score

    def score(times):
        loss = None if times is None else sweeping.math.log(10 * times)
        return Score(None if times is None else 10 * times, loss, 9, "x", False, times is None)

    neutral = sweeping.NO_CHANGE[op]
    return sweeping.SweepResult({"op": op, "targets": [UP]}, "current", [], "x", sweeping.SweepPoint(neutral, score(1)),
                                [sweeping.SweepPoint(v, score(t)) for v, t in points])


def test_the_finding_in_words():
    finding, best = sweeping.finding, sweeping.strongest_that_holds
    r = made_up("prune", (0.0, 1), (0.1, 1.1), (0.2, 1.2), (0.3, 3), (0.4, 1))  # 40% was luck: 30% already failed
    assert finding(r) == "The model holds up well to 20%. At 30% it is 3.0 times as confused."
    assert best(r).value == 0.2
    r = made_up("prune", (0.1, None))
    assert finding(r) == "Already at 10%, the first step, the model breaks down completely." and best(r) is None
    assert "all the way to 10%" in finding(made_up("prune", (0.1, 1)))
    r = made_up("scale", (0.5, 1.5), (0.75, 1.1), (1.0, 1), (1.5, 1.1), (2.0, 9))
    assert "to × 1.5. At × 2 " in finding(r) and "to × 0.75. At × 0.5 it is 50% more" in finding(r)
    assert best(r).value == 1.5
    assert finding(made_up("prune", (0.0, 1))) == ""
