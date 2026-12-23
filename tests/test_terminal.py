# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""`weightpad check` and `weightpad health`, with tiny models in real folders."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import build_chat_model, build_tokenizer

from weightpad import terminal
from weightpad.checks import NEVER, SAYS, Check, CheckList, write_checks

ROOT = Path(__file__).resolve().parents[1]
UP = "model.layers.0.mlp.up_proj.weight"


@pytest.fixture
def folder(tmp_path):
    for name, seed in (("a", 0), ("b", 1)):
        build_chat_model(seed).save_pretrained(tmp_path / name)
        build_tokenizer().save_pretrained(tmp_path / name)
    write_checks(tmp_path / "ask.json", CheckList([Check("Hi", NEVER, ["zebra"]), Check("Why?", SAYS, ["zebra"])],
                                                 reply_tokens=3))
    return tmp_path


@pytest.fixture
def go(folder, capsys, monkeypatch):
    monkeypatch.chdir(folder)

    def _go(*args):
        code = terminal.main(list(args))
        out = capsys.readouterr()
        return code, out.out, out.err
    return _go


def test_checks(go):
    code, out, err = go("check", "a", "ask.json")
    assert code == 1 and "FAIL  Why?" in out and "Should say “zebra”." in out and "[1/2] Question 1 of 2" in err
    code, out, _err = go("check", "a", "ask.json", "--at-least", "0", "--json")
    data = json.loads(out)
    assert code == 0 and data["questions"] == 2 and data["good_enough"] and data["checks"][1]["says"] == ["zebra"]
    assert "other_passed" not in data


def test_against_another_model(go):
    code, out, _err = go("check", "a", "ask.json", "--against", "b", "--json")
    data = json.loads(out)
    assert code == 1 and data["other_passed"] <= 1 and {"reply", "passed", "why"} == set(data["checks"][0]["other"])
    out = go("check", "a", "ask.json", "--against", "b")[1]
    assert "a, failed:" in out and "b, failed:" in out


def test_with_a_preset(go, folder):
    (folder / "p.json").write_text(json.dumps({"weightpad_preset": 1, "model": "a", "edits": [
        {"op": "fill", "targets": [UP], "value": 0.5}]}))
    assert "Edited model, " in go("check", "a", "ask.json", "--preset", "p.json")[1]
    (folder / "p.json").write_text(json.dumps({"weightpad_preset": 1, "model": "a", "edits": [
        {"op": "fill", "targets": ["nothing.like.it"], "value": 0.5}]}))
    code, out, err = go("check", "a", "ask.json", "--preset", "p.json")
    assert (code, out) == (2, "") and "doesn't fit" in err


@pytest.mark.parametrize("args,words", [
    (("check", "maker/model", "ask.json"), "isn't on this computer"), (("check", "a", "none.json"), "can't be opened"),
    (("check", "./none", "ask.json"), "Can't find"), (("check", "a", "ask.json", "--at-least", "3"), "from 0 to 2"),
    (("check", "a", "ask.json", "--against", "b", "--preset", "x"), "not both"), (("health", "./none"), "isn't there")])
def test_problems_are_told_apart_from_failed_checks(go, args, words):
    code, out, err = go(*args)
    assert (code, out) == (2, "") and words in err and "Traceback" not in err


def test_health(go):
    code, out, _err = go("health", "a")
    assert code == 0 and "looks healthy" in out
    code, out, _err = go("health", "a", "--base", "a", "--json")
    assert code == 1 and json.loads(out)["verdict"] == "unchanged" and json.loads(out)["change"] == 0


def test_text_from_a_model_cannot_steer_the_terminal():
    assert terminal.clean("a\x1b[2Jb\u202ec\n\td", "  ") == "  a[2Jbc\n      d"


def test_it_needs_no_window_and_finds_files_beside_the_caller(folder):
    code = ("import sys, runpy\nsys.modules['PySide6'] = None\nsys.argv = ['weightpad', 'check', 'a', 'ask.json', "
            "'--at-least', '0']\nrunpy.run_module('weightpad', run_name='__main__')")
    got = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                         timeout=120, env={**os.environ, "WEIGHTPAD_STARTED_IN": str(folder), "PYTHONUTF8": "1"})
    assert got.returncode == 0 and "of 2 questions" in got.stdout, got.stderr
