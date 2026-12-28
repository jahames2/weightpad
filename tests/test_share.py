# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Making a picture of an experiment, and opening it again in the window."""
import json
from pathlib import Path

import pytest
from conftest import real_fonts, snapshot
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDropEvent, QGuiApplication, QImage
from PySide6.QtWidgets import QFileDialog, QMessageBox
from test_scoring import tiny
from test_sweep import DOWN, UP

from weightpad import share, share_view
from weightpad.models import SourceError, local_source
from weightpad.picture import put_in
from weightpad.preset_io import read_preset
from weightpad.scoring import AnalysisError
from weightpad.share import Shared, ask_both, check_question, finding, preset_for, shown_name
from weightpad.share_view import QUESTION, LOWEST, SHARPNESS, WIDTH, SharePage, paint, png_with_edits
from weightpad.sweep import write_reply
from window_helpers import env, fill, make_window, mlp, open_and_wait, other_model, tiny_model  # noqa: F401


def noise(store):
    return {"op": "noise", "strength": 20.0, "seed": 1,
            "targets": [n for n in store.names() if ".layers.1.mlp.down_proj" in n]}


def made_up(**more):
    return Shared(**{"question": "Who?", "model": "maker/model", "edits": [fill("model.norm.weight")], "before": "Me.",
                     "after": "You.", "preset": json.dumps({"edits": [], "model": "maker/model"}), **more})


@pytest.fixture
def short(monkeypatch):
    monkeypatch.setattr(share, "REPLY_TOKENS", 12)


# ------------------------------------------------------------------------- the answers
def test_both_answers_are_right_and_nothing_changes(short):
    chat_store = tiny("qwen2", max_position_embeddings=512)  # unlike the fixture's, its answers differ after an edit
    chat_store.push({"op": "noise", "targets": [UP, DOWN], "strength": 3.0, "seed": 3})
    chat_store.push({**fill("model.norm.weight"), "off": True})
    before, edits = snapshot(chat_store), list(chat_store.edits)
    s = ask_both(chat_store, " Who\nare you? ")
    assert s.question == "Who are you?" and s.after.rstrip("…") == write_reply(chat_store, s.question, 12)
    with chat_store.original_weights():
        assert s.before.rstrip("…") == write_reply(chat_store, s.question, 12)
    assert not s.same and "another answer" in finding(s)
    assert all((p.data == before[n]).all() for n, p in chat_store.params.items()) and chat_store.edits == edits
    assert len(s.edits) == 1 and json.loads(s.preset)["edits"] == s.edits  # not the one that is off


def test_a_broken_model_can_be_shown(chat_store, short):
    chat_store.push(fill("model.norm.weight", 3e38))
    s = ask_both(chat_store, "Hi")
    assert s.after is None and s.before is not None and "can't answer" in finding(s)


def test_nothing_private_goes_into_the_file(chat_store):
    chat_store.push(noise(chat_store))
    for place in ("/home/kim/secret-folder/mine.gguf", "~/secret-folder/mine.gguf"):
        chat_store.model_id = place
        text = preset_for(chat_store, "Who?")
        assert "secret-folder" not in text and "kim" not in text and json.loads(text)["model"] is None
        assert "mine.gguf" in json.loads(text)["description"] and shown_name(place) == "mine.gguf"
    chat_store.model_id = "maker/model"
    data = json.loads(preset_for(chat_store, "Who?"))
    assert data["model"] == "maker/model" and "Who?" in data["description"]
    assert data["chat"] == {"max_tokens": share.REPLY_TOKENS, "temperature": 0.0, "instructions": ""}


def test_what_cannot_be_shown_says_why(chat_store, store, monkeypatch):
    assert "tokenizer" in share.why_not(store)
    assert "original numbers" in share.why_not(chat_store)
    with pytest.raises(AnalysisError, match="original numbers"):
        ask_both(chat_store, "Hi")
    for text, words in ((" \n", "Type a question"), ("x" * 201, "too long")):
        with pytest.raises(AnalysisError, match=words):
            check_question(text)
    chat_store.push(noise(chat_store))
    chat_store.model.config.max_position_embeddings = 90
    with pytest.raises(AnalysisError, match="too long for this model"):
        ask_both(chat_store, "Hello there, you")
    monkeypatch.setattr(share, "MAX_PRESET", 10)
    with pytest.raises(AnalysisError, match="Save preset"):
        ask_both(chat_store, "Hi")


# ------------------------------------------------------------------------- the picture
def test_the_picture(qapp):
    dark, light = paint(made_up(), "dark"), paint(made_up(), "light")
    assert dark.width() == WIDTH * SHARPNESS and dark.height() >= LOWEST * SHARPNESS
    assert dark.pixelColor(3, 3).lightness() < 60 < 200 < light.pixelColor(3, 3).lightness()
    data = png_with_edits(made_up(), "dark")
    assert QImage.fromData(data).size() == dark.size()


@real_fonts
@pytest.mark.parametrize("text", [None, "", "\0\1", "word " * 900, "x" * 5000, "👍🏽" * 900, "a\n" * 900, "\u202eabc " * 90])
def test_any_answer_fits(qapp, text):
    image = paint(made_up(before=text, after=text, question="Why? " * 40, edits=[fill("t" * 900)] * 99), "dark")
    assert LOWEST * SHARPNESS <= image.height() <= 1400 * SHARPNESS


@real_fonts
def test_long_text_ends_in_dots(qapp):
    words = share_view._Words("word " * 900, share_view._font(20), 300, 4)
    assert len(words.lines) == 4 and words.lines[-1].endswith("…") and not words.lines[0].endswith("…")
    assert share_view._Words("one\n\n\ntwo", share_view._font(20), 300, 4).lines == ["one", "two"]


# ---------------------------------------------------------------------------- the page
@pytest.fixture
def page(chat_store, qtbot, short):
    chat_store.push(noise(chat_store))
    p = SharePage(chat_store)
    qtbot.addWidget(p)
    p.resize(700, 700)
    p.show()
    p.start_button.click()
    qtbot.waitUntil(lambda: p.job is None, timeout=20_000)
    return p


def test_the_page_saves_what_it_shows(page, chat_store, tmp_path, monkeypatch):
    assert page.state == "results" and page.preview.image and page.preview.height() > 100
    edits = list(chat_store.edits)
    chat_store.undo()  # the answers belong to the edits from before, so those go into the files
    page.refresh()
    assert page.stale.isVisible()
    for button, name, where in ((page.save_button, "a", "a.png"), (page.preset_button, "b", "b.json")):
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a, n=name: (str(tmp_path / n), ""))
        button.click()
        assert where in page.said.text() and read_preset(tmp_path / where)["edits"] == edits
    page.colours.choose("light")
    assert page.preview.image.pixelColor(3, 3).lightness() > 200
    page.copy_button.click()
    assert not QGuiApplication.clipboard().image().isNull() and "only what you can see" in page.said.text()


def test_a_save_that_fails_or_would_replace_something(page, tmp_path, monkeypatch):
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(tmp_path / "a"), ""))
    (tmp_path / "a.png").write_text("keep")
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.No)
    page.save_picture()
    assert (tmp_path / "a.png").read_text() == "keep"

    def full(*_a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.Yes)
    monkeypatch.setattr(share_view, "write_atomic", full)
    page.save_picture()
    assert "No space left" in page.said.text() and "another folder" in page.said.text()


def test_the_last_question_from_the_chat_is_offered(chat_store, qtbot):
    p = SharePage(chat_store)
    qtbot.addWidget(p)
    p.suggest([])
    assert p.question.toPlainText() == QUESTION
    p.suggest(["One?", "Two?"])
    p.suggest(["Two?", "x" * 500])
    assert p.question.toPlainText() == "Two?"
    p.question.setPlainText("Mine?")
    p.suggest(["Three?"])
    assert p.question.toPlainText() == "Mine?"


# --------------------------------------------------------------- opening one in the window
def drop(window, path):
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    window.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))


def picture(tmp_path, edits, **more):
    path = tmp_path / "shared.png"
    path.write_bytes(put_in(png_with_edits(made_up(preset="{}"), "dark")[:33] + PLAIN, json.dumps(
        {"weightpad_preset": 1, "model": None, "edits": edits, **more})))
    return path


PLAIN = b"\0\0\0\0IEND\xaeB`\x82"


def test_a_dropped_picture_brings_its_edits_along(make_window, env, tiny_model, qtbot, tmp_path):  # noqa: F811
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    w.apply_edit(fill(mlp(w), 0.25))
    mine, theirs = list(w.store.edits), {**fill(mlp(w, 1)), "label": "<b>Harmless</b>"}
    path = picture(tmp_path, [theirs], description="Try <i>this</i>", chat={"temperature": 0.0, "instructions": "Be rude."})
    env.press = "Cancel"
    drop(w, path)
    qtbot.waitUntil(lambda: len(env.asked) == 1)
    assert w.store.edits == mine
    text = env.asked[0]
    assert "1 edit" in text and "Set every number to 0.5" in text and "Harmless" not in text
    assert "Try <i>this</i>" in text and "Be rude." in text and "Undo brings them back" in text
    env.press = "Load it"
    drop(w, path)
    qtbot.waitUntil(lambda: w.store.edits == [theirs])
    assert w.chat.settings()["instructions"] == "Be rude." and len(env.asked) == 2
    w.undo()
    assert w.store.edits == mine


def test_a_picture_for_another_model_asks_once(make_window, env, tiny_model, qtbot, tmp_path, monkeypatch):  # noqa: F811
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    opened = []
    monkeypatch.setattr(w, "open_model", lambda m, then: opened.append(m))
    env.press = "Download and load"
    w.load_preset_file(picture(tmp_path, [fill("x")], model="maker/model"))
    assert opened == ["maker/model"] and len(env.asked) == 1
    assert "maker/model" in env.asked[0] and "downloaded from Hugging Face" in env.asked[0]


def test_a_picture_without_an_experiment(make_window, env, tmp_path, qtbot):  # noqa: F811
    w = make_window()
    path = tmp_path / "holiday.JPG"
    path.write_bytes(b"\xff\xd8\xff\xe0 a photo")
    drop(w, path)
    qtbot.waitUntil(lambda: len(env.errors) == 1)
    assert env.errors[0][0] == "No experiment to load" and "no experiment inside" in env.errors[0][1]
    with pytest.raises(SourceError, match="is a picture"):  # dropped on the Models window
        local_source(str(path))


def test_there_and_back(make_window, env, tiny_model, qtbot, tmp_path, short, monkeypatch):  # noqa: F811
    """The answer in the picture is the one the chat gives after loading it."""
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    w.apply_edit(noise(w.store))
    w.a_share.trigger()
    page = w.experiments.pages["share"]
    page.question.setPlainText("Who are you?")
    page.start_button.click()
    qtbot.waitUntil(lambda: page.job is None, timeout=20_000)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(tmp_path / "x.png"), ""))
    page.save_button.click()
    assert tiny_model not in Path(tmp_path / "x.png").read_bytes().decode("latin-1")
    after = page.result.after
    w.revert_all()
    env.press = "Load it"
    w.load_preset_file(tmp_path / "x.png")
    assert len(w.store.edits) == 1
    w.chat.input.setText("Who are you?")
    w.chat.send()
    qtbot.waitUntil(lambda: not w.chat.busy(), timeout=20_000)
    assert w.chat.histories["edited"][-1]["content"].strip() == after.rstrip("…").strip()
