# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""A LoRA as the second model: the same numbers as merging it by hand, no trace in the open model, clear refusals."""
import json
import math

import pytest
import torch
from conftest import assert_params_equal, build_chat_model, build_tokenizer, snapshot
from safetensors.torch import save_file
from test_comparison import ask, compare, dialog, title, window  # noqa: F401
from test_reference import alone, answers, build, edit, plenty_of_memory, save  # noqa: F401

from weightpad import comparison, lora, models, terminal
from weightpad.blend import run_blend
from weightpad.checks import SAYS, Check, CheckList
from weightpad.diff import diff_all
from weightpad.lease import StoreBusy
from weightpad.model_store import ModelStore
from weightpad.reference import examine, names_of
from weightpad.scoring import AnalysisError
from window_helpers import *  # noqa: F403

Q = "model.layers.0.self_attn.q_proj"
DOWN = "model.layers.1.mlp.down_proj"
NORM = "model.norm.weight"
FIRST, LAST = "model.embed_tokens.weight", "lm_head.weight"


def thin(module, shape, rank=2, seed=3):
    """The two thin tables of one part."""
    g = torch.Generator().manual_seed(seed)
    start = f"base_model.model.{module}.lora_"
    return {f"{start}A.weight": torch.randn(rank, shape[1], generator=g) / 2,
            f"{start}B.weight": torch.randn(shape[0], rank, generator=g) / 2}


def change_of(tables, module):
    start = f"base_model.model.{module}.lora_"
    return tables[f"{start}B.weight"] @ tables[f"{start}A.weight"]


@pytest.fixture
def parts():
    return {**thin(Q, (32, 32)), **thin(DOWN, (32, 64), rank=4, seed=4)}


@pytest.fixture
def make(tmp_path):
    def _make(tables, name="addon", **settings):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        save_file(tables, folder / models.LORA_WEIGHTS)
        (folder / models.LORA_SETTINGS).write_text(json.dumps(
            {"peft_type": "LORA", "r": 2, "lora_alpha": 4, "base_model_name_or_path": "maker/tiny-chat", **settings}))
        return folder

    return _make


def use(store, folder):
    store.set_second(examine(store, str(folder)))
    return store.second


def merged(change):
    """The numbers of the untouched model, after `change` was made to them by hand."""
    tables = {n: p.detach().clone() for n, p in build_chat_model(0).named_parameters()}
    change(tables)
    return tables


def check(store, wanted):
    with store.second_weights():
        for name, p in store.params.items():
            assert torch.allclose(p, wanted[name], rtol=1e-5, atol=1e-6), name


# --------------------------------------------------------------------------- the numbers
@pytest.mark.parametrize("settings, scales", [
    ({}, (2, 1)), ({"use_rslora": True}, (4 / math.sqrt(2), 2)),
    ({"alpha_pattern": {"q_proj": 1, r"layers\.1\..*down_proj": 8}}, (0.5, 2)),
    ({"alpha_pattern": {"proj": 9}}, (2, 1)),  # part of a name isn't enough
])
def test_it_is_worked_into_the_original_numbers(chat_store, make, parts, settings, scales):
    edit(chat_store)
    before = snapshot(chat_store)
    second = use(chat_store, make(parts, **settings))

    def by_hand(tables):
        for module, scale in zip((Q, DOWN), scales):
            tables[f"{module}.weight"] += scale * change_of(parts, module)

    check(chat_store, merged(by_hand))
    assert set(second.changes) == {f"{Q}.weight", f"{DOWN}.weight"}
    assert_params_equal(chat_store, before)
    chat_store.undo()
    chat_store.undo()
    assert_params_equal(chat_store, dict(build_chat_model(0).named_parameters()))


def test_edits_to_a_table_that_it_changes_too_are_left_out(chat_store, make, parts):
    chat_store.push({"op": "scale", "targets": [f"{Q}.weight"], "factor": 3.0})
    use(chat_store, make(parts))
    check(chat_store, merged(lambda t: (t[f"{Q}.weight"].add_(2 * change_of(parts, Q)),
                                        t[f"{DOWN}.weight"].add_(change_of(parts, DOWN)))))


def test_dora_sets_the_length_of_every_row(chat_store, make):
    parts, lengths = thin(Q, (32, 32)), torch.linspace(1, 2, 32)
    use(chat_store, make({**parts, f"base_model.model.{Q}.lora_magnitude_vector": lengths}, use_dora=True))

    def by_hand(tables):
        t = tables[f"{Q}.weight"] + 2 * change_of(parts, Q)
        tables[f"{Q}.weight"] = t / t.norm(dim=1, keepdim=True) * lengths[:, None]

    check(chat_store, merged(by_hand))


def test_whole_tables_take_the_place_of_the_models_own(chat_store, make, parts):
    norm, bias = torch.full((32,), 0.5), torch.full((32,), 0.25)
    second = use(chat_store, make({**parts, f"base_model.model.{NORM}": norm,
                                   f"base_model.model.{Q}.base_layer.bias": bias}))
    assert len(second.changes) == 4
    with chat_store.second_weights():
        assert torch.equal(chat_store.params[NORM], norm) and torch.equal(chat_store.params[f"{Q}.bias"], bias)


def test_a_model_with_two_word_tables(make):
    s, own = ModelStore(), build(seed=0, tie_word_embeddings=False)
    s.attach(own, build_tokenizer(), "two")
    parts = thin("lm_head", (264, 32))
    before, base = own.lm_head.weight.clone(), torch.randn(264, 32)
    use(s, make(parts))
    with s.second_weights():
        assert torch.allclose(s.params[LAST], before + 2 * change_of(parts, "lm_head"), atol=1e-6)
    use(s, make({**parts, "base_model.model.lm_head.base_layer.weight": base}))
    with s.second_weights():
        assert torch.allclose(s.params[LAST], base + 2 * change_of(parts, "lm_head"), atol=1e-6)


def test_a_model_with_one_word_table(chat_store, make, parts):
    own = chat_store.params[FIRST].detach().clone()
    first, last = f"base_model.model.{FIRST}", f"base_model.model.{LAST}"
    for extra in ({first: own}, {last: own}, {first: own + 1, last: own + 1}):
        use(chat_store, make({**parts, **{k: v.clone() for k, v in extra.items()}}))
        with chat_store.second_weights():
            assert torch.equal(chat_store.params[FIRST], extra.get(first, own))
    for extra in ({first: own + 1}, {last: own + 1}):
        with pytest.raises(AnalysisError, match="one table for both"):
            examine(chat_store, str(make({**parts, **extra})))
    with pytest.raises(AnalysisError, match="only one of the two jobs"):
        examine(chat_store, str(make(thin("lm_head", (264, 32)))))


# ----------------------------------------------------------------- everything that compares
def test_same_reply_as_the_merged_model(chat_store, make, parts, save):  # noqa: F811
    use(chat_store, make(parts))
    model = build_chat_model(0)
    with torch.no_grad():
        model.get_submodule(Q).weight += 2 * change_of(parts, Q)
        model.get_submodule(DOWN).weight += change_of(parts, DOWN)
    both, errors = answers(chat_store, True)
    assert not errors and both["original"] == answers(alone(save("merged", model)), False)[0]["edited"]
    assert both["original"] != both["edited"]


def test_what_changed_shows_only_its_tables_and_blends_are_its_strength(chat_store, make, parts):
    use(chat_store, make(parts))
    assert {d.name for d in diff_all(chat_store, second=chat_store.second) if d.changed} == {
        f"{Q}.weight", f"{DOWN}.weight"}
    own = chat_store.params[f"{Q}.weight"].clone()
    with chat_store.second_weights(share=0.5):
        assert torch.allclose(chat_store.params[f"{Q}.weight"], own + change_of(parts, Q), atol=1e-6)
    result = run_blend(chat_store, CheckList([Check("Hi", SAYS, ["yes"])], reply_tokens=2), texts=["One two three."])
    assert len(result.stops) == 5


def test_it_can_never_be_saved(chat_store, make, parts, tmp_path):
    before = snapshot(chat_store)
    use(chat_store, make(parts))
    with chat_store.second_weights(), pytest.raises(StoreBusy):
        chat_store.export(str(tmp_path / "out"))
    chat_store.export(str(tmp_path / "out"))
    assert_params_equal(alone(tmp_path / "out"), before)


# --------------------------------------------------------------------------- refusals
@pytest.mark.parametrize("settings, why", [
    ({"peft_type": "IA3"}, "another kind"), ({"peft_type": None}, "another kind"),
    ({"init_lora_weights": "pissa_niter_4"}, "special kind"), ({"layer_replication": [[0, 1]]}, "special kind"),
    ({"alora_invocation_tokens": [1]}, "special kind"), ({"lora_alpha": "x"}, "isn't a number"),
    ({"lora_alpha": math.nan}, "isn't a number"), ({"alpha_pattern": {"(": 1}}, "damaged"),
    ({"alpha_pattern": [1]}, "damaged"), ({"use_dora": True}, "isn't complete"),
])
def test_settings_that_cant_be_used(chat_store, make, parts, settings, why):
    with pytest.raises(AnalysisError, match=why):
        examine(chat_store, str(make(parts, **settings)))


@pytest.mark.parametrize("tables, why", [
    (thin(Q, (48, 32)), "It says it was made for tiny-chat"),
    (thin("model.layers.7.mlp.up_proj", (64, 32)), "no place"),
    (dict([*thin(Q, (32, 32)).items()][:1]), "no place"), ({"something.else": torch.zeros(2)}, "no place"),
    ({**thin(Q, (32, 32)), f"base_model.model.{Q}.lora_B.bias": torch.zeros(32)}, "no place"),
    ({"base_model.model.model.embed_tokens.lora_embedding_A": torch.zeros(2, 264)}, "words into numbers"),
    ({k: v * math.nan for k, v in thin(Q, (32, 32)).items()}, "is broken"),
    ({k: v.to(torch.int8) for k, v in thin(Q, (32, 32)).items()}, "packed"),
])
def test_tables_that_cant_be_used(chat_store, make, tables, why):
    before = snapshot(chat_store)
    with pytest.raises(AnalysisError, match=why):
        examine(chat_store, str(make(tables)))
    assert_params_equal(chat_store, before)


def test_files_that_cant_be_used(chat_store, make, parts):
    folder = make(parts)
    other = build_tokenizer()
    other.add_tokens(["extra"])
    other.save_pretrained(folder)
    with pytest.raises(AnalysisError, match="different word pieces"):
        examine(chat_store, str(folder))
    build_tokenizer().save_pretrained(folder)
    second = use(chat_store, folder / models.LORA_WEIGHTS)  # the file stands for its folder
    assert second.name == "addon" and second.same_format
    (folder / models.LORA_WEIGHTS).unlink()
    assert "moved, deleted or changed" in answers(chat_store, True)[1][0]
    with pytest.raises(AnalysisError, match="older .bin file"):
        examine(chat_store, str(folder))
    (folder / models.LORA_SETTINGS).write_text("[")
    make(parts, "b")
    (folder.parent / "b" / models.LORA_SETTINGS).write_text("[")
    with pytest.raises(AnalysisError, match="can't be read"):
        examine(chat_store, str(folder.parent / "b"))


# ----------------------------------------------------------------- which model it belongs to
@pytest.mark.parametrize("base, opened, same", [
    ("Qwen/Qwen2.5-0.5B-Instruct", "/home/me/Qwen2.5-0.5B-Instruct", True),
    ("unsloth/Qwen2.5-0.5B-Instruct-unsloth-bnb-4bit", "Qwen/Qwen2.5-0.5B-Instruct", True),
    ("Qwen/Qwen2.5-0.5B-Instruct", "bartowski/x-GGUF/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", True),
    ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct", False), ("", "Qwen/Qwen2.5-0.5B", False)])
def test_names_of_the_same_model(chat_store, base, opened, same):
    chat_store.model_id = opened
    assert lora.belongs_to(chat_store, base) == same


def test_a_lora_for_another_model_comes_with_a_note(chat_store, make, parts):
    use(chat_store, make(parts))
    assert not names_of(chat_store).note
    use(chat_store, make(parts, "checkpoint-20", base_model_name_or_path="maker/other"))
    assert "was made for other, and tiny-chat is open" in names_of(chat_store).note
    assert chat_store.second.name.endswith("/checkpoint-20")


def test_opening_it_as_a_model_says_what_to_do(make, parts):
    folder = make(parts)
    for where in (folder, folder / models.LORA_WEIGHTS):
        with pytest.raises(models.SourceError, match=r"is a LoRA.*\(tiny-chat\).*Compare with another model"):
            models.local_source(str(where))


def test_downloaded_loras_are_found_and_arent_unfinished_models(make, parts):
    base = models.repo_cache_dir("me/addon")
    (base / "refs").mkdir(parents=True)
    (base / "refs" / "main").write_text("abc")
    (base / "snapshots").mkdir()
    make(parts).rename(base / "snapshots" / "abc")
    assert models.loras_here() == [("me/addon", "addon")] and models.downloaded_models() == []


# ------------------------------------------------------------------------------ the window
def test_choosing_one_in_the_window(window, qtbot, dialog, make, parts, monkeypatch):  # noqa: F811
    folder, other = (make(parts, name, base_model_name_or_path=base) for name, base in (
        ("addon", "maker/tiny-a"), ("stranger", "maker/other")))
    monkeypatch.setattr(comparison.models, "loras_here", lambda: [(str(f), f.name) for f in (folder, other)])
    d = dialog()
    assert [d.place.list.itemText(i) for i in range(1, d.place.list.count())] == ["addon (LoRA)"]
    d.place.choose(str(folder))
    d.start()
    qtbot.waitUntil(lambda: d.found is not None, timeout=20000)
    window.comparison.compare_with(d.found)
    assert title(window, "original") == "addon" and window.chat.format_note.isHidden()
    ask(window, qtbot, "one")
    assert window.chat.histories["original"][-1]["role"] == "assistant"
    compare(window, str(other))
    assert "stranger says it was made for other" in window.chat.format_note.text()
    assert window.chat.format_note.isVisible()


def test_without_the_window(make, parts, save, tmp_path, capsys):  # noqa: F811
    folder, model = make(parts), save("mine", build_chat_model(0))
    questions = tmp_path / "ask.json"
    questions.write_text(json.dumps({"weightpad_checks": 1, "longest_reply": 4,
                                     "checks": [{"question": "Hi", "says": "yes"}]}))
    terminal.main(["check", str(model), str(questions), "--against", str(folder), "--json"])
    out, err = capsys.readouterr()
    assert "other_passed" in json.loads(out) and "was made for tiny-chat, and mine is open" in err
