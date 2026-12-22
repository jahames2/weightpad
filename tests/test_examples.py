# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The example presets: what they do never changes by accident, and what they say was measured."""
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pytest
import torch

from weightpad.edits import validate_edits
from weightpad.model_store import ModelStore
from weightpad.preset_browser import EXAMPLES as GROUP, read_entry
from weightpad.preset_io import EXAMPLES_DIR, example_presets

TOOL = Path(__file__).resolve().parents[1] / "tools" / "make_examples.py"
spec = importlib.util.spec_from_file_location("make_examples", TOOL)
tool = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = tool  # dataclasses look their module up there
spec.loader.exec_module(tool)

SHIPPED = {path.stem: data for path, data in example_presets()}
MEASURED = json.loads(tool.MEASUREMENTS.read_text(encoding="utf-8"))
KEYS = [e.key for e in tool.EXAMPLES]


@pytest.fixture(scope="module")
def outlines():
    return {model_id: tool.outline(model_id) for model_id in tool.SHAPES}


def test_there_are_sixteen_for_three_models():
    assert list(SHIPPED) == KEYS == sorted(p.stem for p in EXAMPLES_DIR.iterdir()) and len(KEYS) == 16
    assert set(Counter(e.model for e in tool.EXAMPLES)) == {tool.QWEN, tool.SMOL, tool.SMOL_360}
    assert len({e.name for e in tool.EXAMPLES}) == 16


@pytest.mark.parametrize("key, edits", [
    ("01-mild-prune-mlp", "b2b3dba5b288272cf6b9883cb77c4a55"), ("02-noise-ladder", "d2382b5b4e8357a355999cfd7ce17436"),
    ("03-knock-out-head", "9bb149f7ac2904c621a9ebefcf29e675"),
    ("04-zero-mid-layer-mlp", "2792e786df79f9c7b7aadf067a78083f")])
def test_the_examples_of_version_0_1_have_the_same_edits_byte_for_byte(key, edits):
    """The hashes come from the files as they were at commit 8c95778."""
    text = json.dumps(SHIPPED[key]["edits"], indent=1)
    assert hashlib.sha256(text.encode()).hexdigest()[:32] == edits


@pytest.mark.parametrize("example", tool.EXAMPLES, ids=KEYS)
def test_files_are_what_the_generator_writes(example, outlines):
    assert SHIPPED[example.key] == json.loads(json.dumps(tool.preset(example, outlines[example.model], MEASURED)))


@pytest.mark.parametrize("example", tool.EXAMPLES, ids=KEYS)
def test_every_edit_fits_its_model(example, outlines):
    shapes = {n: tuple(p.shape) if p.dim() == 2 else (1, p.numel()) for n, p in outlines[example.model].params.items()}
    edits = SHIPPED[example.key]["edits"]
    assert edits and validate_edits(edits, shapes) == []
    assert all(e.get("label") for e in edits)


@pytest.mark.parametrize("example", tool.EXAMPLES, ids=KEYS)
def test_claims_were_measured(example):
    found, original = MEASURED["presets"][example.key], MEASURED["models"][example.model]
    assert found["edits"] == tool.edits_hash(SHIPPED[example.key]["edits"])  # not edited since
    answers = found["replies"] + original["replies"] + [e.name for e in tool.EXAMPLES]  # or it names another one
    for quote in re.findall("“(.*?)”", SHIPPED[example.key]["description"]):
        assert any(quote in a for a in answers), quote


@pytest.mark.parametrize("key", KEYS)
def test_the_browser_understands_the_measurements(key):
    entry = read_entry(EXAMPLES_DIR / f"{key}.json", GROUP)
    assert not entry.problem and entry.level and entry.sample and entry.description
    assert entry.sample["prompt"] in MEASURED["prompts"]


def test_measured_with_the_current_texts_and_prompts():
    from weightpad import scoring

    assert MEASURED["texts"] == scoring.text_hash(scoring.score_texts())
    assert MEASURED["prompts"] == scoring.score_prompts()


def test_doubling_and_halving_really_cancels_out():
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(AutoConfig.for_model(
        "llama", vocab_size=64, hidden_size=36, intermediate_size=48, num_hidden_layers=30, num_attention_heads=9,
        num_key_value_heads=3))
    store, ids = ModelStore(), torch.arange(20)[None]
    store.attach(model, None, "tiny")
    before = model(ids).logits
    store.set_edits(SHIPPED["09-double-and-halve"]["edits"])
    assert len(store.edited_names()) == 30 * 6 and torch.equal(model(ids).logits, before)


@pytest.mark.parametrize("text, short", [("a b", "a b"), ("word " * 60, "word " * 43 + "…"),
                                         ("x" * 300, "x" * 220 + " …")])
def test_shorten(text, short):
    assert tool.shorten(text) == short
