# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import json

import pytest
from conftest import snapshot
from test_scoring import TEXTS, tiny

from weightpad.importance import as_edit, layer_importance, unsupported
from weightpad.scoring import PLAIN_MODELS, AnalysisError, perplexity


def hooks(store):
    return sum(len(m._forward_hooks) for m in store.model.modules())


@pytest.mark.parametrize("model_type,extra", [
    *((m, {}) for m in PLAIN_MODELS), ("llama", {"attention_bias": True, "mlp_bias": True})])
def test_skipping_a_layer_equals_zeroing_what_it_adds(model_type, extra):
    s = tiny(model_type, **extra)
    before = snapshot(s)
    result = layer_importance(s, texts=TEXTS)
    assert [x.layer for x in result.layers] == [0, 1, 2]
    assert result.baseline == perplexity(s, TEXTS)
    for layer in result.layers:
        assert len(layer.targets) == (4 if extra else 2)
        s.push(as_edit(layer))
        zeroed = perplexity(s, TEXTS)
        assert zeroed.loss == pytest.approx(layer.score.loss, rel=1e-9)
        assert layer.rise == layer.score.loss - result.baseline.loss != 0
        s.undo()
    assert all((p.data == before[n]).all() for n, p in s.params.items())
    assert hooks(s) == 0 and s.edits == []
    json.dumps(result.to_dict(), allow_nan=False)


def test_a_dead_layer_does_not_matter():
    s = tiny("qwen2")
    names = [n for n in s.names() if ".1." in n and ("o_proj" in n or "down_proj" in n)]
    s.push({"op": "fill", "targets": names, "value": 0.0})
    rises = [x.rise for x in layer_importance(s, texts=TEXTS).layers]
    assert rises[1] == 0.0 and rises[0] and rises[2]


def test_hooks_are_removed_after_cancel_and_error():
    s, seen = tiny("qwen2"), []

    def cancel():
        assert hooks(s) in (0, 2)
        return len(seen) == 1 and hooks(s) == 2

    result = layer_importance(s, texts=TEXTS, cancel=cancel, on_layer=seen.append)
    assert result.cancelled and result.layers == seen and len(seen) == 1
    assert hooks(s) == 0 and s.busy_kind is None

    def fail():
        if hooks(s):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        layer_importance(s, texts=TEXTS, cancel=fail)
    assert hooks(s) == 0 and s.busy_kind is None


def test_progress():
    seen = []
    layer_importance(tiny("qwen2"), texts=TEXTS, progress=lambda *a: seen.append(a))
    done = [d for d, _t, _x in seen]
    assert done == sorted(done) and done[-1] == 8 and {t for _d, t, _x in seen} == {8}
    assert seen[-1][2] == "Without layer 2"


def test_other_models_get_a_plain_reason(store):
    for s in (tiny("gemma2"), tiny("gpt2", n_embd=32, n_layer=1, n_head=4, n_positions=64)):
        assert "can't skip layers" in unsupported(s.model)
        with pytest.raises(AnalysisError, match="It works with"):
            layer_importance(s, texts=TEXTS)
    assert unsupported(None) and unsupported(store.model) is None


def test_broken_baseline():
    s = tiny("qwen2")
    s.push({"op": "fill", "targets": ["model.norm.weight"], "value": 3e38})
    with pytest.raises(AnalysisError, match="already broken"):
        layer_importance(s, texts=TEXTS)
    assert hooks(s) == 0


def test_estimate_and_finding(chat_store):
    from weightpad.importance import ImportanceResult, LayerImportance, estimate_seconds, finding, ranked

    before = snapshot(chat_store)
    assert estimate_seconds(chat_store) > 0
    assert all((p.data == before[n]).all() for n, p in chat_store.params.items())
    with pytest.raises(AnalysisError, match="It works with"):
        estimate_seconds(tiny("gemma2"))

    def made_up(*rises):
        return ImportanceResult(None, [LayerImportance(i, None, r, []) for i, r in enumerate(rises)])

    result = made_up(0.1, None, -0.2)
    assert [x.layer for x in ranked(result)] == [1, 0, 2]
    assert finding(result) == ("Layer 1 matters most: without it the model breaks down completely. "
                               "Layer 2 matters least: without it the model is 18% less confused.")
    assert "matter equally" in finding(made_up(None, None)) and finding(made_up(0.1)) == ""
