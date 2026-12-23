# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What the chat panel offers: settings, editing and repeating messages, comparing, saving, small print."""
import copy
import json
import threading
import time

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QFont, QFontMetrics, QGuiApplication
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog

from weightpad import chat, chat_bubbles, theme
from weightpad.chat_bubbles import CodeBlock, MessageBubble, compare_replies
from weightpad.chat_worker import KeptPrompts, ReplyInfo
from weightpad.preset_io import PresetError, make_preset, read_preset, write_preset

from test_chat_ui import FakeStore, panel, reply  # noqa: F401 - a fixture
from test_chat_worker import ask


def say(p, text, answer, original=None):
    p.input.setText(text)
    p.send()
    reply(p, "edited", answer)
    if original is not None:
        reply(p, "original", original)
    p.worker.finished_all.emit()


@pytest.fixture
def real(qtbot, chat_store):
    p = chat.ChatPanel(chat_store)
    qtbot.addWidget(p)
    p.max_tokens.setValue(8)
    p.resize(900, 600)
    p.show()
    return p


# ------------------------------------------------------------------ settings
def test_old_presets_mean_what_they_meant(panel):
    old = {"max_tokens": 200, "temperature": 0.7, "seed": 42}
    panel.apply_settings(old)
    now = panel._reply_settings()
    assert now == {**old, "top_p": 0.95, "top_k": 50, "min_p": 0.0, "repetition_penalty": 1.0,
                   "instructions": "You are a helpful assistant."}
    assert panel.settings() == old


def test_an_old_preset_keeps_its_top_p_whatever_the_model_asks_for(real):
    g = real.store.model.generation_config
    g.top_p, g.top_k, g.temperature = 0.8, 20, 0.3
    real.refresh_state()
    assert real._reply_settings()["top_p"] == 0.8 and real.temp.value() == 0.3
    assert real.settings()["top_p"] == 0.8  # a new preset says so
    real.apply_settings({"max_tokens": 200, "temperature": 0.7, "seed": 42})
    now = real._reply_settings()
    assert (now["top_p"], now["top_k"], now["temperature"]) == (0.95, 20, 0.7)


def test_new_settings_go_through_a_preset(panel, tmp_path):
    new = {"max_tokens": 77, "temperature": 0.0, "seed": 5, "top_p": 0.5, "top_k": 0, "min_p": 0.1,
           "repetition_penalty": 1.2, "new_seed": True, "instructions": "Answer like a pirate."}
    panel.apply_settings(new)
    assert panel.settings() == new
    data = read_preset(write_preset(tmp_path / "p", make_preset("m", [], panel.settings())))
    assert data["weightpad_preset"] == 1
    panel.apply_settings({})
    assert panel.settings() == {"max_tokens": 200, "temperature": 0.7, "seed": 42}
    panel.apply_settings(data["chat"])
    assert panel.settings() == new


@pytest.mark.parametrize("bad", [{"top_p": 0}, {"top_p": 1.1}, {"top_k": 1.5}, {"top_k": -1}, {"min_p": "x"},
                                 {"min_p": True}, {"repetition_penalty": 0}, {"new_seed": 1}, {"instructions": 3},
                                 {"instructions": "x" * 20_001}], ids=str)
def test_bad_new_settings_are_refused(tmp_path, bad):
    (tmp_path / "p.json").write_text(json.dumps({"edits": [], "chat": bad}))
    with pytest.raises(PresetError, match=next(iter(bad))):
        read_preset(tmp_path / "p.json")


def test_settings_follow_the_model_until_changed(real):
    rows, g = real.settings_card.rows, real.store.model.generation_config
    rows["top_k"].box.setValue(7)
    assert not rows["top_k"].reset_btn.isHidden() and rows["top_p"].reset_btn.isHidden()
    g.top_p, g.top_k = 0.8, 20
    real.refresh_state()
    assert rows["top_p"].value() == 0.8 and "Model's own: 0.8" in rows["top_p"].origin.text()
    assert rows["top_k"].value() == 7
    rows["top_k"].reset_btn.click()
    assert rows["top_k"].value() == 20 and rows["top_k"].reset_btn.isHidden()


def test_every_change_is_announced(panel):
    seen = []
    panel.settings_changed.connect(lambda: seen.append(1))
    changes = [lambda r=r: r.box.setValue(r.box.value() + r.box.singleStep())
               for k, r in panel.settings_card.rows.items() if k != "top_p"]
    changes += [lambda: panel.settings_card.rows["top_p"].box.setValue(0.5),
                lambda: panel.settings_card.new_seed.setChecked(True),
                lambda: panel.instructions.set_text("Be brief.")]
    for change in changes:
        seen.clear()
        change()
        assert seen


def test_settings_card_opens_and_closes(panel):
    panel.settings_btn.click()
    card = panel.settings_card
    assert card.isVisible() and panel.rect().contains(card.geometry())
    QTest.keyClick(card, Qt.Key_Escape)
    assert not card.isVisible() and not panel.settings_btn.isChecked()
    panel.settings_btn.click()
    QTest.mouseClick(panel.settings_btn, Qt.LeftButton)
    assert not card.isVisible()
    panel.settings_btn.click()
    QTest.mouseClick(panel.panes["edited"].scroll.viewport(), Qt.LeftButton)
    assert not card.isVisible() and not panel.settings_btn.isChecked()


def test_instructions_reach_the_model(real, qtbot, monkeypatch):
    model, texts, generate = real.store.model, [], real.store.model.generate

    def spy(**k):
        texts.append(real.store.tokenizer.decode(k["input_ids"][0]))
        return generate(**k)

    monkeypatch.setattr(model, "generate", spy)
    for text in ("You are a pirate.", "   "):
        real.instructions.set_text(text)
        ask(real, qtbot, "hi")
    assert "system\nYou are a pirate." in texts[0] and "system" not in texts[1]


def test_new_seed_every_time(real, qtbot):
    real.temp.setValue(1)
    real.settings_card.new_seed.setChecked(True)
    seeds = []
    for _ in range(2):
        ask(real, qtbot, "hi")
        seeds.append(real.turns[-1].settings["seed"])
        facts = real.panes["edited"].bubbles()[-1].facts_label
        assert str(seeds[-1]) in facts.toolTip()
    assert seeds[0] != seeds[1] and real.seed.value() == 42  # the user's own seed isn't touched


# ------------------------------------------------------------------ again, and differently
def test_regenerate(real, qtbot):
    real.temp.setValue(1.5)
    real.max_tokens.setValue(30)
    ask(real, qtbot, "one")
    ask(real, qtbot, "two")
    before = real.histories["edited"][:]
    real.input.setText("a draft")
    real.panes["edited"].bubbles()[-1].regenerate_btn.click()
    qtbot.waitUntil(lambda: not real.busy(), timeout=20000)
    after = real.histories["edited"]
    assert after[:-1] == before[:-1] and after[-1] != before[-1]
    assert len(real.panes["edited"].bubbles()) == 4 and real.input.text() == "a draft"


def test_regenerate_after_an_edit_uses_the_same_seed(real, qtbot):
    """Then the edit is the only thing that can make a difference."""
    ask(real, qtbot, "one")
    name = next(n for n in real.store.params if "mlp.up_proj" in n)
    real.store.push({"op": "scale", "targets": [name], "factor": 1.0})
    before = real.histories["edited"][-1]
    real.regenerate()
    qtbot.waitUntil(lambda: not real.busy(), timeout=20000)
    assert real.turns[-1].settings["seed"] == 42 and real.histories["edited"][-1] == before


def test_regenerate_without_randomness_says_why_nothing_changed(panel):
    panel.temp.setValue(0)
    say(panel, "hi", "hello")
    panel.regenerate()
    reply(panel, "edited", "hello")
    panel.worker.finished_all.emit()
    assert "temperature is 0" in panel.panes["edited"].bubbles()[-1].note()


def test_edit_an_earlier_message(panel):
    panel.compare.setChecked(True)
    for i in range(3):
        say(panel, f"q{i}", f"a{i}", f"o{i}")
    panel.input.setText("my draft")
    panel.panes["edited"].bubbles()[2].edit_btn.click()
    assert panel.input.text() == "q1" and panel.edit_bar.isVisible()
    QTest.keyClick(panel.input, Qt.Key_Escape)
    assert panel.input.text() == "my draft" and not panel.edit_bar.isVisible() and len(panel.turns) == 3
    panel.panes["edited"].bubbles()[2].edit_btn.click()
    say(panel, "changed", "new", "new too")
    for pane, first in (("edited", "a0"), ("original", "o0")):
        assert [m["content"] for m in panel.histories[pane][1:]][:3] == ["q0", first, "changed"]
        assert len(panel.panes[pane].bubbles()) == 4 and len(panel.histories[pane]) == 5
    assert panel.input.text() == "my draft"


def test_failed_message_comes_back_to_the_box(panel):
    say(panel, "one", "1")
    panel.input.setText("two")
    panel.send()
    panel.worker.failed.emit("There isn't enough free memory.")
    panel.worker.finished_all.emit()
    assert panel.input.text() == "two" and "memory" in panel.panes["edited"].bubbles()[-1].note()
    assert len(panel.turns) == 1
    say(panel, "two", "2")
    assert panel.panes["edited"].toPlainText() == "You: one\n\nAI: 1\n\nYou: two\n\nAI: 2"


# ------------------------------------------------------------------ nothing is lost
def everything(p):
    """All that is in the chat: what the models are given, what is on the screen, and what is saved."""
    QApplication.processEvents()  # new messages are laid out first
    return ([(t.text, t.settings, t.weights) for t in p.turns], copy.deepcopy(p.histories), dict(p.left_out),
            {k: [(id(b), b.plain_text(), b.note(), b.isVisible()) for b in col.bubbles()]
             for k, col in p.panes.items()},
            p.transcript(True))


def three_turns(p):
    p.compare.setChecked(True)
    for i in range(3):
        say(p, f"q{i}", f"a{i}", f"o{i}")


def end(p, how):
    if how == "stop":
        p.stop()
    else:
        p.worker.failed.emit("There isn't enough free memory.")
    p.worker.finished_all.emit()


@pytest.mark.parametrize("how", ["stop", "error"])
def test_regenerate_without_a_new_reply_keeps_the_old_one(panel, how):
    three_turns(panel)
    panel.instructions.set_text("Be brief.")
    panel.input.setText("a draft")
    before = everything(panel)
    panel.regenerate()
    assert len(panel.panes["edited"].bubbles()) == 6
    end(panel, how)
    assert everything(panel) == before and panel.input.text() == "a draft"
    assert panel.edit_bar.isHidden() and panel.ended.isVisible()
    assert ("memory" in panel.ended_text.text()) == (how == "error") and panel.bring_back.isHidden()
    assert panel.panes["edited"].bubbles()[-1].regenerate_btn.isEnabled()
    say(panel, "q3", "a3", "o3")  # and it goes on as if nothing had happened
    assert len(panel.turns) == 4 and panel.ended.isHidden()


@pytest.mark.parametrize("how", ["stop", "error"])
@pytest.mark.parametrize("compare", [True, False])
def test_edit_and_resend_without_a_new_reply_keeps_all_messages(panel, how, compare):
    three_turns(panel)
    panel.compare.setChecked(compare)
    panel.input.setText("my draft")
    before = everything(panel)
    panel.edit_message(panel.panes["edited"].bubbles()[0])
    panel.input.setText("rewritten")
    panel.send()
    panel.input.setText("my draft, longer")
    end(panel, how)
    assert everything(panel) == before
    assert panel.input.text() == "rewritten" and panel.edit_bar.isVisible()  # what was typed isn't lost either
    panel.cancel_edit()
    assert panel.input.text() == "my draft, longer" and everything(panel) == before


@pytest.mark.parametrize("how", ["stop", "error"])
def test_part_of_a_new_reply_can_be_exchanged_for_the_old_messages(panel, how):
    three_turns(panel)
    before = everything(panel)
    panel.edit_message(panel.panes["edited"].bubbles()[2])
    panel.input.setText("changed")
    panel.send()
    reply(panel, "edited", "half a", done=how == "stop")  # a stopped reply counts, one that broke off doesn't
    end(panel, how)
    assert "half a" in panel.panes["edited"].toPlainText() and "a2" not in panel.panes["edited"].toPlainText()
    assert len(panel.turns) == (2 if how == "stop" else 1)
    assert panel.bring_back.isVisible()
    panel.bring_back.click()
    assert everything(panel) == before and panel.ended.isHidden()
    say(panel, "q3", "a3", "o3")
    assert len(panel.turns) == 4


def test_old_messages_are_only_kept_until_the_chat_goes_on(panel):
    three_turns(panel)
    panel.regenerate()
    reply(panel, "edited", "new")
    end(panel, "stop")  # before the original model answered
    assert panel.bring_back.isVisible()
    with panel.store.acquire("save", "Saving"):
        assert not panel.bring_back.isEnabled()
    say(panel, "q3", "a3", "o3")
    assert panel.ended.isHidden() and panel._removed is None
    panel.regenerate()
    reply(panel, "edited", "new")
    end(panel, "stop")
    panel.clear()
    assert panel.ended.isHidden() and panel._removed is None and not panel.panes["edited"].bubbles()


def test_a_finished_new_reply_offers_nothing(panel):
    three_turns(panel)
    panel.regenerate()
    reply(panel, "edited", "new")
    reply(panel, "original", "new too")
    panel.worker.finished_all.emit()
    assert panel.ended.isHidden() and panel._removed is None and len(panel.turns) == 3


@pytest.mark.parametrize("how", ["stop", "error"])
def test_real_regenerate_that_ends_early(real, qtbot, monkeypatch, how):
    for text in ("one", "two"):
        ask(real, qtbot, text)
    before = everything(real)
    if how == "error":
        monkeypatch.setattr(KeptPrompts, "read", lambda *a, **k: (_ for _ in ()).throw(MemoryError()))
    else:
        read, started, stopped = KeptPrompts.read, threading.Event(), threading.Event()

        def stopped_meanwhile(*a, **k):
            started.set()
            assert stopped.wait(20)
            return read(*a, **k)

        monkeypatch.setattr(KeptPrompts, "read", stopped_meanwhile)
    written = []
    monkeypatch.setattr(real.store.model, "generate", lambda **kw: written.append(kw))
    real.regenerate()
    if how == "stop":
        qtbot.waitUntil(started.is_set)
        real.stop()
        stopped.set()
    qtbot.waitUntil(lambda: not real.busy(), timeout=20000)
    assert everything(real) == before and not written


def test_regenerate_after_an_experiment_is_not_the_same_reply(real, qtbot):
    """Edits that were only tried out leave the numbers as they were, so it is a repeat: with other luck."""
    ask(real, qtbot, "one")
    name = next(n for n in real.store.params if "mlp.up_proj" in n)
    with real.store.trial() as use:
        use([{"op": "scale", "targets": [name], "factor": 2.0}])
    real.regenerate()
    qtbot.waitUntil(lambda: not real.busy(), timeout=20000)
    assert real.turns[-1].settings["seed"] != 42


def test_the_same_reply_after_a_change_says_so(panel):
    say(panel, "hi", "hello")
    panel.store.edits = [{"op": "scale", "targets": ["x"], "factor": 1.0}]
    panel.regenerate()
    reply(panel, "edited", "hello")
    panel.worker.finished_all.emit()
    assert "makes no difference" in panel.panes["edited"].bubbles()[-1].note()


def test_message_buttons_can_be_reached_with_the_keyboard(panel, qtbot):
    say(panel, "one", "1")
    say(panel, "two", "2")
    panel.activateWindow()
    qtbot.waitUntil(panel.isActiveWindow)
    QApplication.processEvents()  # new messages are laid out first
    old = panel.panes["edited"].bubbles()[0]
    assert old.copy_btn.focusPolicy() & Qt.TabFocus and old.copy_btn.isVisible() and not old.copy_btn.shown()
    old.copy_btn.setFocus()
    assert old.copy_btn.shown() and old.edit_btn.shown()
    QTest.keyClick(old.copy_btn, Qt.Key_Space)
    assert QGuiApplication.clipboard().text() == "one"
    assert panel.panes["edited"].bubbles()[-1].copy_btn.shown()  # the latest reply always shows them
    assert all(b.accessibleName() for b in (old.copy_btn, old.edit_btn))


def test_messages_cant_be_changed_while_the_model_is_busy(panel):
    say(panel, "one", "1")
    bubble = panel.panes["edited"].bubbles()[0]
    with panel.store.acquire("save", "Saving"):
        assert not bubble.edit_btn.isEnabled() and bubble.copy_btn.isEnabled()
    assert bubble.edit_btn.isEnabled()


# ------------------------------------------------------------------ comparing
def test_word_differences():
    a, b = "The **sea** is blue today.", "The **sky** is blue and wide today."
    d = compare_replies(a, b)
    assert [a[x:y] for x, y in d.edited] == ["sea"]
    assert [b[x:y] for x, y in d.original] == ["sky", "and wide"] and d.verdict == "3 words differ"
    assert compare_replies("same", "same\n").verdict == "Identical replies"
    assert compare_replies("a b", "a\n\nb").verdict.startswith("Same words")
    assert compare_replies("one two three four", "alpha beta gamma").verdict == "Completely different replies"
    assert compare_replies("", "x").verdict == "Completely different replies"
    assert [y - x for x, y in compare_replies("海は青いです", "海は赤いです").edited] == [1]


def test_differences_of_long_replies_are_fast():
    a, b = ([f"{(i * k) % 97}" for i in range(chat_bubbles.MAX_DIFF_WORDS)] for k in (7, 11))
    start = time.perf_counter()
    compare_replies(" ".join(a), " ".join(b))
    assert compare_replies(" ".join(a * 3), " ".join(b * 3)).verdict.startswith("Different replies, too long")
    assert time.perf_counter() - start < 2


def test_marks_are_shown_and_can_be_switched_off(panel):
    panel.compare.setChecked(True)
    say(panel, "q", "the <b>cat</b> sat on the mat", "the <b>dog</b> sat on the mat")
    edited, original = (panel.panes[k].bubbles()[-1] for k in ("edited", "original"))
    assert ">cat</span>" in edited.html() and ">dog</span>" in original.html() and "<b>" not in edited.html()
    assert edited.verdict() == original.verdict() == "1 word differs" and "cat" in edited.text()
    panel.mark_differences.setChecked(False)
    assert "</span>" not in edited.html() and edited.verdict()
    panel.compare.setChecked(False)
    assert not edited.verdict()
    panel.compare.setChecked(True)
    say(panel, "q2", "same thing", "same thing")
    assert panel.panes["edited"].bubbles()[-1].verdict() == "Identical replies"


def test_columns_show_the_same_message(panel, qtbot):
    """Replies of very different lengths: the message in view must still be the same one."""
    panel.compare.setChecked(True)
    for i in range(12):
        say(panel, f"q{i}", "word " * (400 if i % 2 else 10), "word " * (10 if i % 2 else 300))
    e, o = panel.panes["edited"], panel.panes["original"]
    qtbot.waitUntil(lambda: e.scroll.verticalScrollBar().maximum() > 0)
    QApplication.processEvents()

    def in_view(col, share):
        y = col.scroll.verticalScrollBar().value() + round(share * col.scroll.viewport().height())
        return max(i for i, b in enumerate(col.bubbles()) if i == 0 or b.row.y() <= y + 2)

    bar = e.scroll.verticalScrollBar()
    for step in range(11):
        bar.setValue(bar.maximum() * step // 10)
        assert abs(in_view(e, step / 10) - in_view(o, step / 10)) <= 1
    assert o._at_bottom()
    bar.setValue(0)
    assert o.scroll.verticalScrollBar().value() == 0


# ------------------------------------------------------------------ saving the chat
@pytest.mark.parametrize("name, kind", [("talk.md", "Markdown (*.md)"), ("talk", "Plain text (*.txt)")])
def test_save_chat(panel, tmp_path, monkeypatch, name, kind):
    panel.store.model_id = "/home/someone/secret models/tiny-model"
    panel.compare.setChecked(True)
    say(panel, "hi", "hello **you**", "good day")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / name), kind))
    panel.export_btn.click()
    (path,) = tmp_path.iterdir()
    text = path.read_text()
    assert path.suffix == (".md" if name.endswith("md") else ".txt")
    assert "someone" not in text and "secret" not in text and "Chat with tiny-model" in text
    assert text.index("hi") < text.index("hello **you**") < text.index("good day")
    assert ("## You" in text) == (path.suffix == ".md")


def test_save_chat_that_cant_be_written(panel, tmp_path, monkeypatch):
    say(panel, "hi", "hello")
    shown = []
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "no" / "a.md"), ""))
    monkeypatch.setattr(chat.QMessageBox, "warning", lambda *a: shown.append(a[2]))
    panel.export_chat()
    assert "choose another place" in shown[0]


def test_settings_never_hold_what_was_said(panel):
    say(panel, "a private thought", "a private reply")
    assert "private" not in json.dumps(panel.settings())


# ------------------------------------------------------------------ limits
def test_long_chat_leaves_out_the_oldest_and_says_so(real, qtbot):
    real.instructions.set_text("Short.")
    for i in range(9):
        ask(real, qtbot, f"{i} " + "w" * 60)
    left, col = real.left_out["edited"], real.panes["edited"]
    assert 0 < left < 9 and len(real.turns) == 9
    assert real.context_label.isVisible() and "no longer sees" in real.context_label.text()
    assert col.divider.isVisible()
    assert col.column.indexOf(col.divider) == col.column.indexOf(col.bubbles()[2 * left].row) - 1
    real.clear()
    assert not real.context_label.isVisible() and not col.divider.isVisible() and not real.kept.size_bytes()


def test_message_too_long_for_the_model(real, qtbot):
    ask(real, qtbot, "w" * 700)
    assert "too long for the model" in real.panes["edited"].bubbles()[-1].note()
    assert real.input.text() == "w" * 700 and not real.turns


def test_small_print_and_endings(panel):
    for ending, words in (("length", "Settings"), ("stopped", "stopped"), ("full", "oldest"), ("finished", "")):
        panel.input.setText("hi")
        panel.send()
        info = ReplyInfo(9, prompt=50, tokens=21, wait=0.84, writing=2.0, ending=ending)
        panel.worker.writing.emit("edited", info)
        panel._update_indicator()
        assert "10.0 tokens per second" in panel.indicator.text()
        reply(panel, "edited", "text")
        panel.worker.finished_all.emit()
        bubble = panel.panes["edited"].bubbles()[-1]
        assert bubble.facts() == "10.0 tokens per second · first word after 0.8 s"
        assert words in bubble.note() and bool(words) == bool(bubble.note())


# ------------------------------------------------------------------ drawing
LONG = ("# Title\n\nSome **bold** text\nwith lines.\n\n- one\n- two\n\n```python\nx = 1\n\ny = 2\n```\n\n"
        "After `code`.\n\n```\nunfinished")


def test_streamed_and_final_drawing_show_the_same(qtbot):
    streamed, whole = (MessageBubble("ai", "AI") for _ in range(2))
    for b in (streamed, whole):
        qtbot.addWidget(b)
    for i, c in enumerate(LONG):
        streamed.append(c)
        streamed._render_new()
    whole.set_text(LONG)

    def words(b):
        return " ".join(" ".join((p.view if isinstance(p, CodeBlock) else p).toPlainText() for p in b._parts).split())

    assert words(streamed) == words(whole) and "**" not in words(whole) and "```" not in words(whole)
    streamed.flush()
    assert streamed.html() == whole.html()


def test_finished_paragraphs_are_not_drawn_again(qtbot, monkeypatch):
    b = MessageBubble("ai", "AI")
    qtbot.addWidget(b)
    drawn, render = [], chat_bubbles.render_markdown
    monkeypatch.setattr(chat_bubbles, "render_markdown", lambda t: (drawn.append(len(t)), render(t))[1])
    for _ in range(100):
        b.append("word " * 20 + "\n\n")
        b._render_new()
    assert max(drawn) < 250 and sum(drawn) < 5 * 100 * 100


def test_code_copy_button(panel):
    say(panel, "q", "Look:\n```python\nprint('hi')\n```")
    code = panel.panes["edited"].bubbles()[-1].findChild(CodeBlock)
    assert code.language.text() == "python"
    code.copy_btn.click()
    assert QGuiApplication.clipboard().text() == "print('hi')" and code.copy_btn.text().strip() == "Copied"


def test_starter_questions(panel):
    buttons = panel.panes["edited"].starters
    assert len(buttons) == 3 and all(b.isVisible() for b in buttons)
    buttons[1].click()
    assert panel.busy() and panel.turns[0].text == buttons[1].text() and not buttons[0].isVisible()
    QApplication.processEvents()  # new messages are laid out first
    assert panel.panes["edited"].bubbles()[-1].dots.isVisible()
    panel.worker.token.emit("edited", "x")
    panel.panes["edited"].bubbles()[-1].flush()
    assert not panel.panes["edited"].bubbles()[-1].dots.isVisible()


@pytest.mark.parametrize("wide", [False, True])
@pytest.mark.parametrize("scale", [1, 1.25, 1.5, 2])
def test_nothing_is_cut_off_at_larger_text(qtbot, qapp, scale, wide):
    """Seen in 0.1: “Compare with original” was cut off, and the empty box had a scroll bar."""
    old = qapp.font()
    try:
        theme.apply(qapp, "dark")
        big = qapp.font()
        big.setPointSizeF(big.pointSizeF() * scale)
        if wide:  # every letter about as wide as it is high, like the boxes Windows draws when it has no fonts
            m = QFontMetrics(big)
            big.setLetterSpacing(QFont.AbsoluteSpacing, max(0, m.height() * 0.85 - m.horizontalAdvance("Marks") / 5))
        qapp.setFont(big)
        panel = chat.ChatPanel(FakeStore())  # only now: windows that are open keep their font
        qtbot.addWidget(panel)
        panel.show()
        for width, comparing in ((w, c) for w in (320, 420, 700, 1000) for c in (False, True)):
            panel.compare.setChecked(comparing)
            panel.setMinimumWidth(320)  # as the main window does
            panel.resize(width, 700)
            QApplication.processEvents()
            assert panel.width() == width
            shown = (panel.title, panel.mark_differences, panel.settings_btn, panel.export_btn, panel.new_btn)
            assert panel.mark_differences.isVisible() == comparing and (panel.title.isVisible() or comparing)
            for w in (w for w in shown if w.isVisible()):
                assert w.width() >= w.sizeHint().width(), (width, w.text())
                assert panel.rect().contains(w.geometry()), (width, w.text())
            assert panel.input.verticalScrollBar().maximum() == 0 and not panel.input.verticalScrollBar().isVisible()
            assert panel.input.viewport().height() >= panel.input.cursorRect().bottom()
    finally:
        qapp.setFont(old)


def test_endless_word_wraps(panel):
    say(panel, "w" * 500, "v" * 900 + "\n```\n" + "c" * 900 + "\n```")
    QApplication.processEvents()
    view = panel.panes["edited"].scroll.viewport()
    for b in panel.panes["edited"].bubbles():
        assert b.mapTo(view, QPoint(b.width(), 0)).x() <= view.width()
        for part in b.findChildren(chat_bubbles.TextView):
            assert part.document().idealWidth() <= part.viewport().width() + 1
            assert part.document().size().height() <= part.height()
