# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""“Break your first AI”: the first thing WeightPad offers to do."""
import pytest
from window_helpers import env, fill, make_window, mlp, open_and_wait, other_model, tiny_model, write_json  # noqa: F401

from weightpad import first_break, models, system
from weightpad.preset_io import EXAMPLES_DIR, read_preset

pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def tiny_example(tmp_path, monkeypatch, tiny_model):  # noqa: F811
    """The tiny model as the only one to choose, with a preset that wrecks it."""
    flip = {"op": "scale", "targets": ["model.norm.weight"], "factor": -1.0}  # what was likeliest is now unlikeliest
    preset = write_json(tmp_path / "wreck.json", tiny_model, [flip], name="Wreck")
    monkeypatch.setattr(first_break, "EXAMPLES", {tiny_model: (preset, "The last step is upside down.")})
    monkeypatch.setattr(models, "CATALOG", [models.Recommended(tiny_model, "Tiny", "", 1000, 4000, 100)])
    monkeypatch.setitem(first_break.SETTINGS, "max_tokens", 8)
    return tiny_model


def replies(w):
    return [w.chat.histories[side][-1]["content"] for side in ("edited", "original")]


def run(w, qtbot):
    w.a_break.trigger()
    qtbot.waitUntil(lambda: w.first_break.card.isVisible(), timeout=30000)


def test_every_example_is_for_its_model():
    known = {r.model_id for r in models.CATALOG}
    for model, (file, _what) in first_break.EXAMPLES.items():
        assert read_preset(EXAMPLES_DIR / file)["model"] == model and model in known
    assert next(iter(first_break.EXAMPLES)) == min(models.CATALOG, key=lambda r: r.download).model_id


def test_break_and_repair(make_window, qtbot, tiny_example):  # noqa: F811
    w = make_window()
    run(w, qtbot)
    card = w.first_break.card
    assert w.store.model_id == tiny_example and len(w.store.edits) == 1 and w.chat.compare.isChecked()
    assert card.heading.text() == "You just broke an AI" and "upside down" in card.text.text()
    edited, original = replies(w)
    assert edited != original
    card.main.click()
    qtbot.waitUntil(lambda: card.isVisible(), timeout=30000)
    assert card.heading.text() == "Good as new" and not w.store.edits
    assert replies(w) == [original, original]
    assert len(w.chat.turns) == 1  # asked again in the same place, not after its own broken answer
    assert not card.main.isVisible()
    card.close_btn.click()
    assert not card.isVisible()


def test_chat_settings_and_typed_text_are_left_alone(make_window, qtbot, tiny_example):  # noqa: F811
    w = make_window()
    open_and_wait(w, qtbot, tiny_example)
    w.chat.apply_settings({"instructions": "Talk like a pirate", "temperature": 0.2, "max_tokens": 33})
    before = w.chat.settings()
    w.chat.input.setText("half a thought")
    run(w, qtbot)
    assert w.chat.input.text() == "half a thought"
    assert w.chat.settings() == before


def say(w, qtbot, text):
    w.chat.input.setText(text)
    w.chat.send()
    qtbot.waitUntil(lambda: not w.chat.busy(), timeout=30000)


def repair(w, qtbot):
    w.first_break.card.main.click()
    qtbot.waitUntil(lambda: not w.chat.busy() and w.first_break.card.isVisible(), timeout=30000)


def test_asks_before_it_replaces_unsaved_edits(make_window, qtbot, env, tiny_example):  # noqa: F811
    w = make_window()
    open_and_wait(w, qtbot, tiny_example)
    w.edits.apply_edit(fill(mlp(w, 1)))
    mine = list(w.store.edits)
    env.press = "Cancel"
    w.a_break.trigger()
    assert len(env.asked) == 1 and "Breaking this model" in env.asked[0]
    assert w.store.edits == mine and not w.chat.busy()


def test_repair_works_after_breaking_twice(make_window, qtbot, env, tiny_example):  # noqa: F811
    w = make_window()
    run(w, qtbot)
    w.first_break.card.close_btn.click()
    run(w, qtbot)
    repair(w, qtbot)
    assert not w.store.edits and env.asked == []


def test_repair_works_after_a_restart(make_window, qtbot, tiny_example):  # noqa: F811
    w = make_window()
    run(w, qtbot)
    w.close()
    w = make_window(autoload=True)
    qtbot.waitUntil(lambda: w.store.loaded and w.loader is None, timeout=30000)
    assert w.store.edits
    run(w, qtbot)
    repair(w, qtbot)
    assert not w.store.edits


def test_an_earlier_chat_is_kept(make_window, qtbot, tiny_example):  # noqa: F811
    w = make_window()
    open_and_wait(w, qtbot, tiny_example)
    say(w, qtbot, "one")
    say(w, qtbot, "two")
    w.chat.edit_message(w.chat.panes["edited"].bubbles()[0])
    run(w, qtbot)
    assert [t.text for t in w.chat.turns] == ["one", "two", first_break.QUESTION]


def test_repair_waits_for_a_reply(make_window, qtbot, tiny_example):  # noqa: F811
    w = make_window()
    run(w, qtbot)
    w.chat.apply_settings({"max_tokens": 300})
    w.chat.input.setText("something else")
    w.chat.send()
    w.first_break.card.main.click()
    assert w.first_break.card.isVisible() and w.store.edits
    w.chat.stop()
    qtbot.waitUntil(lambda: not w.chat.busy(), timeout=30000)
    repair(w, qtbot)
    assert not w.store.edits


def test_own_edits_come_back(make_window, qtbot, tiny_example):  # noqa: F811
    w = make_window()
    open_and_wait(w, qtbot, tiny_example)
    w.edits.apply_edit(fill(mlp(w, 1)))
    mine = list(w.store.edits)
    run(w, qtbot)
    w.first_break.card.main.click()
    qtbot.waitUntil(lambda: not w.chat.busy() and w.first_break.card.isVisible(), timeout=30000)
    assert w.store.edits == mine


def test_same_answer_is_not_called_broken(make_window, qtbot, tiny_example, tmp_path, monkeypatch):  # noqa: F811
    tame = write_json(tmp_path / "tame.json", tiny_example,
                      [{"op": "scale", "targets": ["model.embed_tokens.weight"], "factor": 1.0}])
    monkeypatch.setattr(first_break, "EXAMPLES", {tiny_example: (tame, "Nothing much.")})
    w = make_window()
    run(w, qtbot)
    assert w.first_break.card.heading.text() == "It took that well"


def test_card_goes_when_someone_carries_on(make_window, qtbot, tiny_example):  # noqa: F811
    w = make_window()
    run(w, qtbot)
    w.edits.apply_edit(fill(mlp(w, 1)))
    assert not w.first_break.card.isVisible()


def test_stopping_the_answer_shows_no_card(make_window, qtbot, tiny_example, monkeypatch):  # noqa: F811
    monkeypatch.setitem(first_break.SETTINGS, "max_tokens", 400)
    w = make_window()
    open_and_wait(w, qtbot, tiny_example)
    w.chat.compare.setChecked(True)
    w.chat.apply_settings({"max_tokens": 4})
    say(w, qtbot, first_break.QUESTION)  # an older answer to the same question must not be taken for the new one
    w.a_break.trigger()
    qtbot.waitUntil(w.chat.busy, timeout=30000)
    w.chat.stop()
    qtbot.waitUntil(lambda: not w.chat.busy(), timeout=30000)
    qtbot.wait(30)
    assert not w.first_break.card.isVisible()


def test_from_the_welcome_card(make_window, qtbot, env, tiny_example):  # noqa: F811
    system.settings().setValue("ui/welcome_done", False)
    w = make_window(autoload=True)
    assert "Tiny" in w.welcome.needs.text() and "already" in w.welcome.needs.text()
    w.welcome.break_btn.click()
    qtbot.waitUntil(lambda: w.first_break.card.isVisible(), timeout=30000)
    assert not w.start_card.isVisible() and env.models_shown == []
    assert system.settings().value("ui/welcome_done", False, type=bool)


def test_waits_for_a_model_that_is_opening(make_window, qtbot, other_model, tiny_example):  # noqa: F811
    w = make_window()
    w.open_model(other_model)
    run(w, qtbot)
    assert w.store.model_id == tiny_example


def test_says_what_it_downloads(make_window, tiny_example, monkeypatch):  # noqa: F811
    w = make_window()
    monkeypatch.setattr(w.models, "available", lambda _m: False)
    assert "downloads Tiny" in w.first_break.what_it_needs()


@pytest.mark.parametrize("side", ["edited", "original"])
def test_stopping_an_answer_that_has_begun_shows_no_card(  # noqa: F811
        make_window, qtbot, tiny_example, monkeypatch, side):  # noqa: F811
    """The older answer to the same question must not be taken for the one that is missing or cut short."""
    monkeypatch.setitem(first_break.SETTINGS, "max_tokens", 400)
    monkeypatch.setitem(first_break.SETTINGS, "temperature", 1.0)  # the tiny model's favourite words are invisible
    w = make_window()
    open_and_wait(w, qtbot, tiny_example)
    w.chat.compare.setChecked(True)
    w.chat.apply_settings({"max_tokens": 4})
    say(w, qtbot, first_break.QUESTION)

    def stop(pane, _text):
        if pane == side and w.chat._ai_bubbles[side].text().strip():
            w.chat.stop()

    start = w.chat._start

    def start_and_listen(*args):
        started = start(*args)
        w.chat.worker.token.connect(stop)
        return started

    monkeypatch.setattr(w.chat, "_start", start_and_listen)
    w.a_break.trigger()
    qtbot.waitUntil(w.chat.busy, timeout=30000)
    qtbot.waitUntil(lambda: not w.chat.busy(), timeout=30000)
    assert w.chat.turns[-1].text == first_break.QUESTION and len(w.chat.turns) == 2  # what there was of it stays
    assert not w.first_break.card.isVisible()
