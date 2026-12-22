# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Real replies from a tiny random model: fairness, stopping, errors and the one-job rule."""
import pytest
import torch

from weightpad import chat
from weightpad.lease import StoreBusy

from conftest import snapshot


@pytest.fixture
def panel(qtbot, chat_store):
    p = chat.ChatPanel(chat_store)
    qtbot.addWidget(p)
    p.max_tokens.setValue(8)
    p.temp.setValue(0)
    p.resize(900, 600)
    p.show()
    yield p
    if p.worker:
        p.stop()
        qtbot.waitUntil(lambda: not p.busy(), timeout=10000)


def ask(panel, qtbot, text):
    panel.input.setText(text)
    panel.send()
    assert panel.busy()
    qtbot.waitUntil(lambda: not panel.busy(), timeout=20000)


def edit(store):
    store.push({"op": "noise", "targets": list(store.params), "strength": 3.0, "seed": 1})


def roles(h):
    return [m["role"] for m in h]


# ------------------------------------------------------------------ one job at a time
def test_reply_holds_the_lease_and_gives_it_back(panel, qtbot):
    store = panel.store
    panel.input.setText("hi")
    panel.send()
    assert store.busy_kind == "chat"
    with pytest.raises(StoreBusy):
        store.acquire("save", "Saving")
    free_when_told = []
    panel.busy_changed.connect(lambda on: on or free_when_told.append(store.busy_kind))
    qtbot.waitUntil(lambda: not panel.busy(), timeout=20000)
    assert store.busy_kind is None and free_when_told == [None]


def test_cannot_send_while_something_else_uses_the_model(panel):
    panel.input.setText("hi")
    assert panel.send_btn.isEnabled()
    with panel.store.acquire("save", "The model is being saved"):
        assert not panel.send_btn.isEnabled() and "being saved" in panel.send_btn.toolTip()
        panel.send()
        assert not panel.busy() and panel.input.text() == "hi"  # nothing typed is lost
    assert panel.send_btn.isEnabled()


# ------------------------------------------------------------------ fair comparison
def test_compare_turned_on_later_answers_earlier_messages_first(panel, qtbot):
    edit(panel.store)
    ask(panel, qtbot, "one")
    ask(panel, qtbot, "two")
    panel.compare.setChecked(True)
    assert "2 earlier messages" in panel.panes["original"].hint.text()
    ask(panel, qtbot, "three")
    for h in panel.histories.values():
        assert roles(h) == ["system"] + ["user", "assistant"] * 3
        assert [m["content"] for m in h if m["role"] == "user"] == ["one", "two", "three"]
    assert len(panel.panes["original"].bubbles()) == 6


def test_same_replies_whether_compare_was_on_from_the_start_or_not(qtbot, chat_store):
    edit(chat_store)
    seen = []
    for late in (False, True):
        p = chat.ChatPanel(chat_store)
        qtbot.addWidget(p)
        p.max_tokens.setValue(8)
        p.compare.setChecked(not late)
        ask(p, qtbot, "one")
        p.compare.setChecked(True)
        ask(p, qtbot, "two")
        seen.append(p.histories)
    assert seen[0] == seen[1]
    assert seen[0]["edited"] != seen[0]["original"]


def test_stop_during_edited_reply_is_caught_up_next_time(panel, qtbot):
    panel.compare.setChecked(True)
    panel.max_tokens.setValue(400)
    panel.temp.setValue(1)  # its favourite tokens are invisible, and a reply with nothing in it doesn't count
    panel.input.setText("one")
    panel.send()
    qtbot.waitUntil(lambda: panel._ai_bubbles["edited"].text().strip() != "", timeout=20000)
    panel.stop()
    qtbot.waitUntil(lambda: not panel.busy(), timeout=20000)
    assert roles(panel.histories["edited"])[-1] == "assistant" and roles(panel.histories["original"]) == ["system"]
    panel.max_tokens.setValue(8)
    ask(panel, qtbot, "two")
    assert roles(panel.histories["original"]) == roles(panel.histories["edited"])
    assert len(panel.panes["original"].bubbles()) == 4 and "skipped" not in panel.panes["original"].toPlainText()


def test_weights_are_exact_after_compare_and_stop(panel, qtbot):
    edit(panel.store)
    before = snapshot(panel.store)
    panel.compare.setChecked(True)
    ask(panel, qtbot, "one")
    panel.max_tokens.setValue(400)
    panel.input.setText("two")
    panel.send()
    qtbot.waitUntil(lambda: panel._active == "original" and "original" in panel._stats, timeout=20000)
    panel.stop()
    qtbot.waitUntil(lambda: not panel.busy(), timeout=20000)
    assert all(torch.equal(panel.store.params[n].data, t) for n, t in before.items())


# ------------------------------------------------------------------ errors
def test_error_after_some_text_keeps_the_text(panel, qtbot, monkeypatch):
    model, forward, calls = panel.store.model, panel.store.model.forward, []

    def failing(*a, **k):
        calls.append(1)
        if len(calls) == 6:
            raise RuntimeError("boom")
        return forward(*a, **k)

    monkeypatch.setattr(model, "forward", failing)
    panel.input.setText("hi")
    panel.send()
    shown = []
    panel.worker.token.connect(lambda _p, t: shown.append(t))
    qtbot.waitUntil(lambda: not panel.busy(), timeout=20000)
    bubble = panel.panes["edited"].bubbles()[-1]
    assert bubble.text() == "".join(shown) and "boom" in bubble.note()
    assert roles(panel.histories["edited"]) == ["system"]  # a broken reply doesn't steer later ones
    monkeypatch.undo()
    ask(panel, qtbot, "again")
    assert roles(panel.histories["edited"]) == ["system", "user", "assistant"]


# ------------------------------------------------------------------ templates and sampling
NO_SYSTEM = ("{% for m in messages %}{% if m['role'] == 'system' %}{{ raise_exception('no system role') }}{% endif %}"
             "[{{ m['role'] }}]{{ m['content'] }}{% endfor %}")


def test_template_that_refuses_a_system_message(chat_store):
    chat_store.tokenizer.chat_template = NO_SYSTEM
    ids, _ = chat.encode_messages(chat_store.tokenizer, [{"role": "system", "content": "Be brief."},
                                                         {"role": "user", "content": "hi"}])
    text = chat_store.tokenizer.decode(ids["input_ids"][0])
    assert text == "[user]Be brief.\n\nhi"


def test_model_without_a_template_can_still_chat(panel, qtbot):
    panel.store.tokenizer.chat_template = None
    ids, stops = chat.encode_messages(panel.store.tokenizer, [{"role": "user", "content": "hi"}])
    assert panel.store.tokenizer.decode(ids["input_ids"][0]) == "User: hi\nAssistant:" and stops
    ask(panel, qtbot, "hi")
    assert roles(panel.histories["edited"])[-1] == "assistant"


@pytest.mark.parametrize("temperature", [0, 0.7])
def test_every_sampling_value_is_passed_explicitly(panel, qtbot, monkeypatch, temperature):
    """Hidden defaults from a model's own files must not change replies without the user being told."""
    model, seen = panel.store.model, {}
    model.generation_config.repetition_penalty = 1.1
    model.generation_config.top_k = 20
    generate = model.generate
    monkeypatch.setattr(model, "generate", lambda **k: (seen.update(k), generate(**k))[1])
    panel.temp.setValue(temperature)
    ask(panel, qtbot, "hi")
    assert seen["repetition_penalty"] == 1.1 and seen["do_sample"] is (temperature > 0)
    assert seen["top_k"] == (20 if temperature else None)
    penalty = panel.settings_card.rows["repetition_penalty"]
    assert penalty.value() == 1.1 and "1.1" in penalty.origin.text() and "Model" in penalty.origin.text()
