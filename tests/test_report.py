# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import base64
import re
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest
from PySide6.QtGui import QImage
from test_sweep import DOWN, UP

from weightpad import report, theme
from weightpad.blend import BlendResult, Stop
from weightpad.blind_test import FIRST, BlindTest, Round
from weightpad.checks import Answer, Check, ChecksResult, Outcome
from weightpad.health import Change, HealthResult, TableCheck
from weightpad.importance import layer_importance
from weightpad.influence import InfluenceResult, Part, Side
from weightpad.received import Piece, ReceivedResult, Trial
from weightpad.lens import Guess, LensResult, Rung
from weightpad.reference import Names
from weightpad.report import build_markdown, build_report, private, save_report
from weightpad.scoring import Score
from weightpad.sweep import sweep

TEXTS = ["The cat sat on the mat.", "Rain fell all day."]
NASTY = "<script>alert(1)</script> [x](http://evil.example/a) www.evil.example `|*_ \"'&\n# big\n1. one\n- two"
LADDER = [Rung(0, [Guess(1, NASTY, 0.5)], [Guess(1, NASTY, 0.5)]), Rung(1, [Guess(1, "a", 0.5)], [Guess(2, "b", 0.5)]),
          Rung(2, [Guess(1, "a", 0.5)], [])]
BLEND_NAMES = Names(said_edited=NASTY)


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags, self.attrs, self.text, self.open = [], [], "", []
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        self.attrs += attrs
        if tag not in ("meta", "img"):
            self.open.append(tag)

    def handle_endtag(self, tag):
        assert self.open.pop() == tag

    def handle_data(self, data):
        self.text += data


@pytest.fixture
def results(qapp, chat_store):
    chat_store.push({"op": "prune", "targets": [UP, DOWN], "fraction": 0.3, "label": NASTY})
    chat_store.push({"op": "fill", "targets": [UP], "value": 1.0, "off": True})
    out = {"sweep": sweep(chat_store, {"op": "scale", "targets": [DOWN], "factor": 2}, [0.0, 2.0], texts=TEXTS,
                          prompts=[NASTY], reply_tokens=4),
           "layers": layer_importance(chat_store, texts=TEXTS), "lens": LensResult(NASTY, "chat", LADDER),
           "health": HealthResult(NASTY, NASTY, tables=[TableCheck(NASTY, [2, 2], 4, nan=1), TableCheck(UP, [2, 2], 4)],
                                  changes=[Change(0, UP, 4, 2, 0.01, 1.0), Change(1, DOWN, 4, 4, broken=True)]),
           "checks": ChecksResult([Outcome(Check(NASTY, "says", [NASTY]), Answer(NASTY, False, "No."),
                                           Answer("fine", True)),
                                   Outcome(Check("Hm?", "says", ["a"]), Answer("", False, "Broken.", True),
                                           Answer("b", False, "No."))], 2),
           "blend": BlendResult([Check(NASTY, "says", ["a"])], 5, [
               Stop(0.0, Score(9.0, 2.2, 5, "", False, False), [Answer("a", True)]),
               Stop(1.0, Score(None, None, 5, "", False, True), [Answer("", False, "Broken.", True)])],
               names=BLEND_NAMES),
           "influence": InfluenceResult(NASTY, "Who?", "sentences",
                                        [Part("instructions", 0, 3, NASTY), Part("question", 0, 4, "Who?")],
                                        Side(NASTY, drops=[1.8, -0.4]), Side("", cut=True, drops=[0.0, float("nan")])),
           "received": ReceivedResult("", NASTY, True, "Llama 2", [
               Trial("right", [Piece("marker", "<|im_start|>"), Piece("yours", NASTY)], 9, NASTY, True,
                     side=Side("", drops=[0.0])),
               Trial("bare", [Piece("yours", NASTY)], 5, "Hm", False, side=Side("", drops=[2.0]))]),
           "blind": BlindTest(0, [Round(NASTY, NASTY, "", True, FIRST)]), "stale": ["layers"]}
    chat_store.model_id = str(Path.home() / "secret-folder" / "my-model")
    return out


CHAT = {"edited": [{"role": "system", "content": "hidden"}, {"role": "user", "content": NASTY},
                   {"role": "assistant", "content": ""}], "original": []}


def test_web_page(chat_store, results):
    text = build_report(chat_store, results, CHAT)
    page = Page(text)
    assert not page.open and not {"script", "a", "link", "iframe", "form"} & set(page.tags)
    assert all(k not in ("href", "onclick", "onload") for k, _v in page.attrs)
    sources = [v for k, v in page.attrs if k == "src"]
    assert len(sources) == 8 and all(s.startswith("data:image/png;base64,") for s in sources)
    for s in sources:
        assert QImage.fromData(base64.b64decode(s.partition(",")[2])).width() == 2 * report.CHART_SIZE[0]
    assert sources[0] != sources[1]  # one for light, one for dark
    assert "url(" not in text and "@import" not in text
    assert page.text.count("<script>alert(1)</script>") >= 5  # shown, not run
    for words in ("my-model", "switched off", "What changed", "2 of", "Which layers matter most?", report.STALE,
                  "Watch the answer form", "After layer", "They part ways here", "a · 50%",
                  "your edited model breaks down", "This model is broken. 1 of its 8 numbers",
                  "1 of 4 numbers broken (NaN)", "10%",
                  "Your own checks", "Your edited model passes 0 of 2 questions, and the original 1 of 2.", "Broken.",
                  "Which words mattered?", "83%", "−49%", "Edited model's answer (its beginning)",
                  "What the model really receives", "<|im_start|>", "Another answer. It was still writing",
                  "1 of 1 right", "Chat with the edited model", "(the model wrote nothing)"):
        assert words in page.text, words
    assert "hidden" not in page.text and "secret-folder" not in text and str(Path.home()) not in text
    assert page.text.count(report.STALE) == 1
    assert "@media print" in text and "prefers-color-scheme: dark" in text


def test_markdown(chat_store, results):
    text = build_markdown(chat_store, results, CHAT)
    plain = re.sub(r"\(data:image/png;base64,[A-Za-z0-9+/=]+\)", "", text)
    assert "<script" not in plain.replace("\\<", "") and not re.search(r"(?<!\\)\[x", plain)
    assert "http://" not in plain and "www.evil" not in plain and "secret-folder" not in text
    assert text.count("](data:image/png;base64,") == 4
    rows = [line for line in plain.splitlines() if line.startswith("|")]
    assert rows and all(len(re.findall(r"(?<!\\)\|", r)) in (3, 4, 5, 6) for r in rows)
    assert "> \\# big" in plain and "> 1\\. one" in plain and "> \\- two" in plain
    assert "0\\." not in plain


def test_with_nothing_to_tell(qapp, chat_store):
    for build in (build_report, build_markdown):
        text = build(chat_store, {})
        assert "original model" in text and "No number differs" in text and "How much can it take" not in text


def test_the_window_keeps_its_theme(chat_store, results):
    heard = []
    theme.bus.changed.connect(heard.append)
    before = theme.name()
    build_report(chat_store, results)
    assert theme.name() == before and heard == []


@pytest.mark.skipif(sys.platform == "win32", reason="these are the paths of the other systems")
def test_private(monkeypatch):
    monkeypatch.setenv("HOME", "/srv/people/kim")
    assert private("see /srv/people/kim/models/a.gguf now") == "see a.gguf now"
    assert private("/home/kim/x/ and /home/kim and ~/y/z") == "x and … and z"
    assert private("about ~5% and a/b, model.layers.0") == "about ~5% and a/b, model.layers.0"
    assert private("/srv/people/kimberley/a") == "/srv/people/kimberley/a"
    assert report.model_name("Qwen/Qwen2.5") == "Qwen/Qwen2.5" and report.model_name("/data/m.gguf") == "m.gguf"


def test_save(chat_store, results, tmp_path, monkeypatch):
    page, notes = tmp_path / "r.html", tmp_path / "r.MD"
    assert save_report(page, chat_store, results) == page and page.read_text().startswith("<!DOCTYPE html>")
    save_report(notes, chat_store, results)
    assert notes.read_text().startswith("# WeightPad report")

    def fail(*_a):
        raise OSError("full")

    monkeypatch.setattr("weightpad.preset_io.os.replace", fail)
    with pytest.raises(OSError):
        save_report(page, chat_store, {})
    assert "How much can it take" in page.read_text() and len(list(tmp_path.iterdir())) == 2
