# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import json
import math

import pytest
import torch
from conftest import build_model, snapshot
from safetensors.torch import save_file
from test_scoring import tiny

from weightpad import health, models
from weightpad.diff import Cancelled
from weightpad.health import advice, check, check_table, finding, layers_text, notes, percent
from weightpad.scoring import AnalysisError

UP = "model.layers.1.mlp.up_proj.weight"


def numbers(seed=0, dtype=torch.float32):
    """The tables of a small model, all of them different everywhere."""
    tables = dict(build_model().named_parameters())
    torch.manual_seed(seed)
    return {n: torch.randn_like(p).to(dtype) for n, p in tables.items()}


@pytest.fixture
def save(tmp_path):
    def _save(name, tables, file="model.safetensors"):
        folder = tmp_path / name
        folder.mkdir(exist_ok=True)
        save_file({n: t.contiguous() for n, t in tables.items()}, folder / file)
        return str(folder)

    return _save


def trained(tables, by=0.02, seed=5):
    torch.manual_seed(seed)
    return {n: t + by * torch.randn_like(t) for n, t in tables.items()}


# ------------------------------------------------------------------------------ broken numbers
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
def test_every_broken_number_is_counted(dtype, monkeypatch):
    monkeypatch.setattr(health, "PIECE", 7)
    t = torch.arange(60, dtype=dtype).view(6, 10)
    assert check_table("t", t) == health.TableCheck("t", [6, 10], 60)
    t[0, 3] = t[5, 9] = math.nan
    t[2, 2], t[4, 4], t[4, 5] = math.inf, -math.inf, math.inf
    found = check_table("t", t)
    assert (found.nan, found.infinite, found.broken, found.same) == (2, 3, 5, None)


def test_large_numbers_are_not_broken():
    t = torch.full((4, 4), 3e38)
    assert not t.sum().isfinite() and not check_table("t", t).broken


def test_tables_of_one_repeated_number(monkeypatch):
    monkeypatch.setattr(health, "PIECE", 5)
    assert check_table("t", torch.zeros(3, 4)).blank and check_table("t", torch.full((3, 4), 2.0)).same == 2.0
    late = torch.zeros(3, 4)
    late[2, 3] = 1e-30
    assert check_table("t", late).same is None
    bias = check_table("t", torch.zeros(12))
    assert bias.same == 0 and not bias.blank and not check_table("t", torch.zeros(1, 12)).blank
    assert check_table("t", torch.zeros(1)).same is None and check_table("t", torch.zeros(0, 4)).same is None


def test_a_model_of_nothing_but_nan(save):
    r = check(None, save("m", {n: t * math.nan for n, t in numbers().items()}))
    assert r.verdict == "broken" and len(r.broken) == len(r.tables)
    assert finding(r) == f"This model is broken. Every one of its {r.count:,} numbers is broken (NaN)."
    assert "fresh copy" in advice(r)


def test_one_broken_number(save):
    tables = numbers()
    tables[UP][3, 4] = math.inf
    r = check(None, save("m", tables))
    assert [t.name for t in r.broken] == [UP]
    assert f"1 of its {r.count:,} numbers is broken (infinity), in 1 of its {len(tables)} tables." in finding(r)


def test_blank_tables(save):
    tables = numbers()
    tables[UP].zero_()
    r = check(None, save("m", tables))
    assert r.verdict == "blank" and "1 of its 26 tables holds nothing but zeros" in finding(r) and advice(r)
    tables[UP].fill_(1)
    assert "the same number in every cell" in finding(check(None, save("m", tables)))


def test_a_healthy_model(save):
    tables = numbers()
    tables["model.norm.weight"].fill_(1)
    r = check(None, save("m", tables))
    assert r.verdict == "healthy" and "looks healthy" in finding(r) and not advice(r) and not layers_text(r)
    assert "how good" in notes(r)[0] and notes(r)[1:] == [
        "1 short list of numbers holds the same number throughout. That is normal for some kinds of models."]


# ------------------------------------------------------------------------------- the open model
def test_the_open_model_with_its_edits():
    s = tiny("qwen2")
    before = snapshot(s)
    r = check(s)
    assert r.opened and not r.edited and r.subject == "qwen2" and not r.broken
    s.push({"op": "fill", "targets": [UP], "value": 0.0})
    r = check(s)
    assert r.edited and [t.name for t in r.blank] == [UP] and any("Your edits" in n for n in notes(r))
    s.undo()
    assert all(torch.equal(p, before[n]) for n, p in s.params.items())
    assert health.broken_tables(s) == []
    s.params[UP].data[0, 0] = math.nan
    s.params["model.norm.weight"].data[:] = 3e38  # adds up to infinity, but nothing is broken
    assert [(t.name, t.nan) for t in health.broken_tables(s)] == [(UP, 1)]


def test_without_an_open_model():
    from weightpad.model_store import ModelStore

    with pytest.raises(AnalysisError, match="No model is open"):
        check(ModelStore())


# ------------------------------------------------------------------------- what training changed
def test_changes_are_measured_by_layer(save, monkeypatch):
    monkeypatch.setattr(health, "PIECE", 100)
    old = numbers()
    new = trained(old)
    new[UP] = old[UP] + 0.5 * torch.randn_like(old[UP])
    r = check(None, save("new", new), save("old", old))
    assert [c.layer for c in r.changes] == [0, 1, None, None] and r.base == "old" and not r.alone
    for layer in (0, 1):
        mine = [n for n in old if f".layers.{layer}." in n]
        d = torch.cat([(new[n].double() - old[n].double()).view(-1) for n in mine])
        b = torch.cat([old[n].double().view(-1) for n in mine])
        assert r.layers[layer].share == pytest.approx(float(d.norm() / b.norm()))
        assert r.layers[layer].changed == int((d != 0).sum()) and r.layers[layer].count == len(d)
    assert r.verdict == "healthy" and "The training changed its numbers by" in finding(r)
    assert layers_text(r).startswith("Layer 1 changed most") and not advice(r)


@pytest.mark.parametrize("old_type, new_type", [
    (torch.bfloat16, torch.float16), (torch.float32, torch.bfloat16), (torch.float32, torch.float16),
    (torch.bfloat16, torch.float32), (torch.float16, torch.bfloat16)])
def test_rounding_is_not_training(save, old_type, new_type):
    old = {n: (t * 0.01).to(old_type) for n, t in numbers().items()}
    new = {n: t.to(new_type) for n, t in old.items()}
    base = save("old", old)
    r = check(None, save("new", new), base)
    assert r.verdict == "unchanged" and r.total.changed == 0 and "This is the same model as old" in finding(r)
    assert "wrong file" in advice(r) and not layers_text(r)
    wide = check(None, save("wide", {n: t.float() for n, t in new.items()}), base)  # saved in 32 bits after that
    assert wide.total.changed == 0
    bigger = {n: (t.float() * 1.05).to(new_type) for n, t in new.items()}
    assert check(None, save("bigger", bigger), base).total.share == pytest.approx(0.05, rel=0.02)


def test_the_open_model_against_its_own_files(save):
    s = tiny("qwen2")
    base = save("base", {n: p.data.to(torch.bfloat16) for n, p in s.params.items()})
    for p in s.params.values():
        p.data = p.data.to(torch.bfloat16).float()
    assert check(s, None, base).total.changed == 0
    s.model_id = "/models/m.gguf"
    assert any(".gguf" in n for n in notes(check(s, None, base)))
    s.push({"op": "scale", "targets": [UP], "factor": 1.5})
    r = check(s, None, base)
    assert r.layers[0].changed == r.layers[2].changed == 0 < r.layers[1].changed


def test_training_that_did_next_to_nothing(save):
    old = numbers()
    r = check(None, save("new", trained(old, 1e-4)), save("old", old))
    assert r.verdict == "unchanged" and "practically the same model as old" in finding(r)
    assert not r.broken and "LoRA" in advice(r)


def test_names_and_sizes_that_differ_a_little(save):
    old = numbers()
    new = {f"base_model.model.{n}": t for n, t in trained(old).items()}
    words = "base_model.model.model.embed_tokens.weight"
    new["base_model.model.lm_head.weight"] = new[words].clone()  # its base has only one table for both
    new[words] = torch.cat([new[words], torch.ones(3, 32)])      # and it has learned three words
    new["base_model.model.extra.weight"] = torch.randn(4, 4)
    r = check(None, save("new", new), save("old", old))
    assert r.alone == ["base_model.model.extra.weight"] and "1 table couldn't be compared" in " ".join(notes(r))
    assert r.total.share == pytest.approx(0.02, rel=0.1) and r.total.count == sum(
        t.numel() for t in old.values()) + old["model.embed_tokens.weight"].numel()


def test_a_broken_layer_has_no_distance(save):
    old = numbers()
    new = trained(old)
    new[UP][0, 0] = math.nan
    r = check(None, save("new", new), save("old", old))
    assert r.verdict == "broken" and r.layers[1].share is None and r.layers[0].share is not None
    r = check(None, save("old", old), save("new", new))
    assert r.verdict == "healthy" and "new has broken numbers itself" in " ".join(notes(r))
    assert "The training changed" not in finding(r)


def test_not_the_model_it_was_trained_from(save):
    old = numbers()
    with pytest.raises(AnalysisError, match="built differently"):
        check(None, save("new", old), save("other", {n: torch.randn(3, 3) for n in old}))
    r = check(None, save("new", numbers(1)), save("old", old))
    assert "That is a lot" in advice(r)


# --------------------------------------------------------------------------------------- files
def test_a_model_in_several_files(save, tmp_path):
    tables = numbers()
    names = list(tables)
    parts = {f"model-0000{i + 1}-of-00002.safetensors": names[i::2] for i in range(2)}
    for file, some in parts.items():
        folder = save("split", {n: tables[n] for n in some}, file)
    index = {"weight_map": {n: file for file, some in parts.items() for n in some}}
    (tmp_path / "split" / "model.safetensors.index.json").write_text(json.dumps(index))
    assert len(check(None, folder).tables) == len(tables)
    file = tmp_path / "split" / "model-00001-of-00002.safetensors"
    r = check(None, str(file), save("whole", tables))
    assert len(r.tables) == len(parts[file.name]) and r.total.changed == 0 and "one piece" in " ".join(notes(r))
    file.unlink()
    with pytest.raises(AnalysisError, match="isn't complete: 1 of its files"):
        check(None, folder)


def test_an_add_on(save):
    """A LoRA has no config.json, and its second table starts as zeros: the training didn't reach this one."""
    name = "base_model.model.model.layers.0.self_attn.q_proj.lora_{}.weight"
    folder = save("lora", {name.format("A"): torch.randn(2, 8), name.format("B"): torch.zeros(8, 2)},
                  "adapter_model.safetensors")
    assert check(None, folder).verdict == "blank"


def test_packed_numbers(save):
    r = check(None, save("m", {"a": torch.zeros(4, 4, dtype=torch.uint8), "b": torch.randn(4, 4)}))
    assert r.packed == ["a"] and r.verdict == "healthy" and "1 table couldn't be checked" in " ".join(notes(r))
    with pytest.raises(AnalysisError, match="are packed"):
        check(None, save("m", {"a": torch.zeros(4, 4, dtype=torch.uint8)}))


def test_files_that_cannot_be_checked(save, tmp_path):
    whole = tmp_path / "x" / "model.safetensors"
    save("x", numbers())
    whole.write_bytes(whole.read_bytes()[:-1000])
    for name in ("m.gguf", "m.bin"):
        (tmp_path / name).write_bytes(b"x")
    (tmp_path / "empty").mkdir()
    (tmp_path / "packed").mkdir()
    (tmp_path / "packed" / "m.gguf").write_bytes(b"x")
    for where, words in ((tmp_path / "x", "only partly downloaded"), (tmp_path / "m.gguf", "Open it in WeightPad"),
                         (tmp_path / "m.bin", "can't be checked"), (tmp_path / "empty", "no .safetensors files"),
                         (tmp_path / "packed", "Open it in WeightPad"), (tmp_path / "gone", "isn't there any more")):
        for look in (check, health.estimate_seconds):
            with pytest.raises(AnalysisError, match=words):
                look(None, str(where))
    with pytest.raises(AnalysisError, match="isn't on this computer"):
        check(None, "someone/some-model")


def test_a_downloaded_model(save, monkeypatch):
    from pathlib import Path

    folder = save("snapshot", numbers())
    monkeypatch.setattr(models, "_snapshot", lambda repo: Path(folder) if repo == "maker/small" else None)
    assert check(None, "maker/small").subject == "small"


# --------------------------------------------------------------------------- progress and words
def test_progress_and_stopping(save):
    seen, folder = [], save("m", numbers())
    check(None, folder, folder, progress=lambda *a: seen.append(a))
    assert len(seen) == 27 and seen[-1][0] == seen[-1][1] and [s[0] for s in seen] == sorted(s[0] for s in seen)
    with pytest.raises(Cancelled):
        check(None, folder, cancel=lambda: len(seen) > 5)
    assert 0 < health.estimate_seconds(None, folder, folder) < 5


def test_percent():
    assert [percent(x) for x in (0, 1e-7, 0.00012, 0.0205, 0.099, 0.123, 14.2)] == [
        "0%", "less than 0.001%", "0.012%", "2.1%", "9.9%", "12%", "1,420%"]
