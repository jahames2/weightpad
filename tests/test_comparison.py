# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Choosing a second model in the window, chatting with both, and going back."""
import json
from pathlib import Path

import pytest

from conftest import assert_params_equal, build_chat_model, build_tokenizer, snapshot
from weightpad import comparison, reference
from weightpad.comparison import SecondModelDialog
from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait


@pytest.fixture
def window(make_window, qtbot, tiny_model):  # noqa: F405
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    w.chat.max_tokens.setValue(8)
    w.chat.temp.setValue(0)
    return w


@pytest.fixture
def dialog(window, qtbot, monkeypatch):
    """Makes the dialog for models that are on this computer."""
    def make(*found):
        monkeypatch.setattr(comparison, "models_here", lambda: [(str(f), Path(f).name) for f in found])
        d = SecondModelDialog(window.store, window)
        qtbot.addWidget(d)
        d.show()
        return d

    return make


def compare(w, where):
    w.comparison.compare_with(reference.examine(w.store, where))


def ask(w, qtbot, text):
    w.chat.input.setText(text)
    w.chat.send()
    qtbot.waitUntil(lambda: not w.chat.busy(), timeout=20000)


def questions(w, pane):
    return [m["content"] for m in w.chat.histories[pane] if m["role"] == "user"]


def title(w, pane):
    return w.chat.panes[pane].title.full_text()


# ------------------------------------------------------------------------------ the window
def test_choosing_chatting_and_stopping(window, qtbot, other_model):  # noqa: F405
    before = snapshot(window.store)
    assert not window.a_stop_comparing.isEnabled() and window.chat.box_o.close_btn.isHidden()
    compare(window, other_model)
    assert window.chat.compare.isChecked() and window.a_compare.text() == "Compare with tiny-b"
    assert (title(window, "edited"), title(window, "original")) == ("tiny-a", "tiny-b")
    window.chat.temp.setValue(1)  # their favourite tokens are the same
    ask(window, qtbot, "one")
    replies = {pane: h[-1]["content"] for pane, h in window.chat.histories.items()}
    assert replies["edited"] != replies["original"]
    text = window.chat.transcript(True)
    assert "## tiny-a\n" in text and "## tiny-b\n" in text and "Original" not in text
    window.chat.box_o.close_btn.click()
    assert window.store.second is None and not window.chat.compare.isChecked()
    assert window.a_compare.text() == "Compare with original" and title(window, "original") == "Original model"
    assert questions(window, "original") == [] and questions(window, "edited") == ["one"]
    assert_params_equal(window.store, before)


def test_the_new_model_answers_the_earlier_messages_too(window, qtbot, other_model):  # noqa: F405
    window.chat.compare.setChecked(True)
    ask(window, qtbot, "one")
    compare(window, other_model)
    assert "tiny-b will answer your 1 earlier message first" in window.chat.box_o.hint.text()
    assert not window.chat.box_o.bubbles()
    ask(window, qtbot, "two")
    assert questions(window, "original") == ["one", "two"] == questions(window, "edited")


def test_messages_that_are_brought_back_come_without_the_old_column(window, qtbot, other_model):  # noqa: F405
    chat = window.chat
    chat.compare.setChecked(True)
    ask(window, qtbot, "one")
    chat._removed = chat._cut_back(0)  # as after a new reply that broke off
    compare(window, other_model)
    chat._bring_back()
    assert questions(window, "edited") == ["one"] and questions(window, "original") == []
    ask(window, qtbot, "two")
    assert questions(window, "original") == ["one", "two"]


def test_edits_are_named_and_undo_works_as_ever(window, qtbot, other_model):  # noqa: F405
    before = snapshot(window.store)
    compare(window, other_model)
    window.apply_edit(fill(mlp(window)))
    assert title(window, "edited") == "tiny-a, with your edits"
    ask(window, qtbot, "one")
    window.undo()
    assert title(window, "edited") == "tiny-a"
    assert_params_equal(window.store, before)


def test_the_same_name_twice_can_be_told_apart(window, tiny_model):  # noqa: F405
    compare(window, tiny_model)
    assert title(window, "original") == "tiny-a (second model)"


def test_opening_another_model_ends_it(window, qtbot, other_model):  # noqa: F405
    compare(window, other_model)
    open_and_wait(window, qtbot, other_model, confirm=False)
    assert window.store.second is None and not window.chat.compare.isChecked()
    assert window.a_compare.text() == "Compare with original"
    window.close_model()
    assert "Load a model first" in window.a_compare_with.toolTip() and not window.a_compare_with.isEnabled()


def test_a_note_when_the_chat_formats_differ(window, tmp_path):
    tok = build_tokenizer()
    tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
    build_chat_model(1).save_pretrained(tmp_path / "c")
    tok.save_pretrained(tmp_path / "c")
    compare(window, str(tmp_path / "c"))
    note = window.chat.format_note
    assert note.isVisible() and note.text().startswith("c expects chats in another format")
    window.chat.compare.setChecked(False)
    assert note.isHidden()


def test_file_problems_show_in_the_second_column(window, qtbot, other_model):  # noqa: F405
    compare(window, other_model)
    window.store.second.files[0][0].unlink()
    ask(window, qtbot, "one")
    assert "moved, deleted or changed" in window.chat.box_o.bubbles()[-1].note()
    assert questions(window, "edited") == ["one"]


# ------------------------------------------------------------------------------ the dialog
def test_only_models_that_look_right_are_offered(dialog, window, other_model, tmp_path):  # noqa: F405
    (tmp_path / "odd").mkdir()
    (tmp_path / "odd" / "config.json").write_text(json.dumps({"model_type": "llama"}))
    d = dialog(window.store.model_id, other_model, tmp_path / "odd")
    assert [d.place.list.itemText(i) for i in range(d.place.list.count())] == ["Choose a model", "tiny-b"]
    assert d.place.value() == other_model and d.ok.isEnabled()  # the only one there is
    assert "1 other model on this computer is built differently" in d.hint.text()


def test_nothing_to_offer(dialog, tmp_path):
    d = dialog()
    assert "Models window" in d.hint.text() and not d.ok.isEnabled()
    d.place.choose(str(tmp_path / "gone"))
    assert d.ok.isEnabled()


def test_a_refusal_stays_in_the_dialog(dialog, window, qtbot, other_model, tmp_path):  # noqa: F405
    d = dialog(other_model)
    d.place.choose(str(tmp_path / "gone"))
    d.start()
    qtbot.waitUntil(lambda: d.job is None, timeout=20000)
    assert "isn't there any more" in d.problem.text() and d.isVisible() and d.ok.isEnabled()
    d.place.choose(other_model)
    assert d.problem.isHidden()
    d.start()
    qtbot.waitUntil(lambda: d.job is None, timeout=20000)
    assert d.found.name == "tiny-b" and not d.isVisible()
    assert window.store.busy_reason is None


def test_cancel_while_it_is_checked(dialog, window, qtbot, other_model):  # noqa: F405
    d = dialog(other_model)
    d.start()
    assert window.store.busy_reason == "A second model is being checked"
    d.reject()
    qtbot.waitUntil(lambda: d.job is None, timeout=20000)
    assert d.found is None and not d.isVisible() and window.store.second is None
