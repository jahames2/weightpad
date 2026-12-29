# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Where a reply got stuck: found where there is a loop and only there, shown in the chat, and tried again."""
import time

import pytest
import torch

from weightpad import chat_bubbles, theme
from weightpad.chat_worker import GenWorker, ReplyInfo
from weightpad.confidence import Recorder
from weightpad.loop_view import RoundBars, describe, explain
from weightpad.loops import LEAST, Loop, Retry, find_loop, retries

from test_chat_ui import panel, reply  # noqa: F401 - a fixture

SONG = "Rain,\n" + "A soft rain falls,\n" * 6 + "A soft"
SETTINGS = {"max_tokens": 200, "temperature": 0.0, "seed": 42, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
            "repetition_penalty": 1.0, "instructions": ""}


def said(text, loop):
    return [text[a:b].strip() for a, b in loop.rounds]


# ------------------------------------------------------------------ finding it
def test_a_loop_is_found_where_it_begins():
    loop = find_loop(SONG)
    assert said(SONG, loop) == ["A soft rain falls,"] * 6
    assert loop.start == SONG.index("A soft", 10) and loop.end == len(SONG)
    assert loop.to_the_end and not loop.counting and loop.sure == ()


def test_rounds_begin_with_a_line_or_a_sentence():
    text = "I like it. " + "It is good. We go on. " * 5
    assert said(text, find_loop(text)) == ["It is good. We go on."] * 5
    text = "So: end, the start of\n" + "one thing, the start of\n" * 5
    assert said(text, find_loop(text))[0] == "one thing, the start of"


def test_a_loop_that_ends():
    text = "the big dog and " * 5 + "then it was over."
    loop = find_loop(text)
    assert len(loop.rounds) == 5 and not loop.to_the_end


def test_only_the_numbers_change():
    text = "".join(f"{n}. Stir the soup well.\n" for n in range(1, 9))
    loop = find_loop(text)
    assert loop.counting and len(loop.rounds) == 8 and "only the numbers" in describe(text, loop)


@pytest.mark.parametrize("text", [
    "111" * 40, "ha" * 60, "“" * 60, "雨が降る" * 8, "no no " * 30, "Yes. " * 20])
def test_all_kinds_of_loops(text):
    assert find_loop(text).to_the_end


@pytest.mark.parametrize("text", [
    "", "Paris.", "No, no, no!", "hello " * 8, "The end." * 2,
    "\n".join(map(str, range(1, 21))), "\n".join(f"{n}. {n}" for n in range(1, 21)),
    "\n".join(f"7 x {n} = {7 * n}" for n in range(1, 13)),
    "| Planet | Size | Moons |\n| --- | --- | --- |\n| Mars | 2 | 2 |\n| Venus | 3 | 0 |\n| Earth | 4 | 1 |",
    "# " + "-" * 60 + "\nx = 1\n",
    "Oh rain, sweet rain.\nIt falls all day.\n\nOh rain, sweet rain.\nIt falls all night.\n\nOh rain, sweet rain.",
    "1. Monkeys\n2. Pandas\n3. Birds\n4. Frogs\n5. Cats\n6. Dogs\n7. Owls\n8. Foxes\n9. Bears\n10. Mice"])
def test_ordinary_replies_are_no_loops(text):
    assert find_loop(text) is None


def test_how_sure_it_was_in_each_round():
    text = "ab cd ef gh" + " ab cd ef gh" * 3
    tokens = [(i * 3 - (i > 0), i * 3 + 2, 0.25 if i < 4 else 0.5 if i < 8 else 1.0) for i in range(16)]
    assert find_loop(text, tokens).sure == pytest.approx((0.25, 0.5, 1, 1))
    assert find_loop(text, [(a, b, float("nan")) for a, b, _c in tokens]).sure == ()
    one = find_loop("ha" * 60, [(0, 120, 0.3)])  # a token can hold several rounds
    assert one.sure == pytest.approx((0.3,) * len(one.rounds))


def test_the_longest_replies_dont_take_long():
    generator = torch.Generator().manual_seed(1)
    words = " ".join(f"w{n}x" for n in torch.randint(50, (6000,), generator=generator).tolist())
    began = time.perf_counter()
    find_loop(words)
    assert find_loop("a " * 6000, [(2 * i, 2 * i + 2, 0.5) for i in range(6000)])
    assert time.perf_counter() - began < 5


# ------------------------------------------------------------------ what to try
def test_one_change_at_a_time():
    cold = retries(SETTINGS)
    assert [(r.key, r.value) for r in cold] == [("repetition_penalty", 1.1), ("temperature", 0.7)]
    warm = retries({**SETTINGS, "temperature": 0.7, "repetition_penalty": 1.05})
    assert [(r.key, r.value) for r in warm] == [("repetition_penalty", 1.15), ("temperature", 1.0), ("seed", None)]
    assert [r.key for r in retries({**SETTINGS, "temperature": 1.5, "repetition_penalty": 3.0})] == ["seed"]


# ------------------------------------------------------------------ in the chat
def finish(p, text, loop, ending="length", pane="edited"):
    p.worker.writing.emit(pane, ReplyInfo(1, tokens=9, loop=loop, ending=ending))
    reply(p, pane, text)
    return p.panes[pane].bubbles()[-1]


def stuck(p):
    p.input.setText("q")
    p.send()
    loop = find_loop(SONG)
    bubble = finish(p, SONG, Loop(loop.rounds, loop.end, (0.2, 0.6, 0.9, 0.99, 0.99, 0.99), True))
    p.worker.finished_all.emit()
    return bubble


def test_a_stuck_reply_says_so(panel):
    bubble = stuck(panel)
    card = bubble.loop_card
    assert not card.isHidden() and card.title.text() == "The reply got stuck" and not card.retry.isHidden()
    assert "“A soft rain falls,” 6 times" in card.what.text() and "20% in round 1, 99% in round 4" in card.why.text()
    assert "longer" not in bubble.note()  # that would only be more of the same
    assert bubble.html().count(chat_bubbles.round_color(0)) and bubble.html().count(chat_bubbles.round_color(1))
    assert bubble.text() == SONG and SONG in panel.transcript(True)
    marked = bubble.html()
    panel.sure_btn.click()  # nothing is known about its words, so the rounds stay
    assert bubble.html() == marked


def test_an_ordinary_reply_has_no_card(panel):
    panel.input.setText("q")
    panel.send()
    bubble = finish(panel, "Paris", None)
    assert bubble.loop_card is None and "longer" in bubble.note()


def test_differences_stay_marked_before_the_loop(panel):
    bubble = stuck(panel)
    bubble.set_difference("1 word differs", [(0, 4), (30, 34)])
    assert bubble.html().count(chat_bubbles._blend("edited", "surface", 0.32)) == 1


def test_layout_is_kept(panel):
    text = "- **eat** the red apple\n" * 6
    panel.input.setText("q")
    panel.send()
    bubble = finish(panel, text, find_loop(text))
    assert bubble.html().count("•") == 6 and bubble.html().count("<b>") == 6


def test_try_again_with_one_change(panel):
    first = stuck(panel)
    before = dict(panel.turns[-1].settings)
    panel.max_tokens.setValue(55)  # moved since, but only one thing may change
    menu = panel._offer_retries(first)
    assert "Temperature 0" in " ".join(a.text() for a in menu.actions()) or before["temperature"] > 0
    menu.actions()[0].trigger()
    used = panel.worker.settings
    assert {k for k in used if used[k] != before[k]} == {"repetition_penalty"}
    assert panel._reply_settings()["repetition_penalty"] == used["repetition_penalty"]  # and it stays in Settings
    finish(panel, "Rain falls.", None, "finished")
    panel.worker.finished_all.emit()
    assert "no longer gets stuck" in panel.ended_text.text() and panel.bring_back.isVisible()
    panel.bring_back.click()
    assert panel.panes["edited"].bubbles()[-1] is first and len(panel.turns) == 1
    assert panel._reply_settings()["repetition_penalty"] == before["repetition_penalty"]
    assert panel.ended.isHidden() and first.loop_card.retry.isVisible()


def test_still_stuck(panel):
    stuck(panel)
    panel.retry("edited", Retry("seed", None, "another seed", ""))
    seed = panel.seed.value()
    finish(panel, SONG, find_loop(SONG))
    panel.worker.finished_all.emit()
    assert "With another seed, the reply still gets stuck" in panel.ended_text.text() and panel.seed.value() == seed
    assert "makes no difference" in panel.panes["edited"].bubbles()[-1].note()
    panel.input.setText("next")
    panel.send()
    assert panel.ended.isHidden() and panel._trying is None and panel._removed is None
    assert not panel.panes["edited"].bubbles()[1].loop_card.retry.isEnabled()


def test_stopped_before_the_new_try_began(panel):
    first = stuck(panel)
    panel.retry("edited", retries(panel.turns[-1].settings)[0])
    panel.stop()
    panel.worker.finished_all.emit()
    assert panel.panes["edited"].bubbles()[-1] is first and panel._trying is None
    assert panel._reply_settings()["repetition_penalty"] == panel.turns[-1].settings["repetition_penalty"]


def test_the_model_beside_it_got_stuck(panel):
    panel.compare.setChecked(True)
    panel.input.setText("q")
    panel.send()
    finish(panel, "Fine.", None, "finished")
    bubble = finish(panel, SONG, find_loop(SONG), pane="original")
    panel.worker.finished_all.emit()
    assert not bubble.loop_card.retry.isHidden()
    panel.retry("original", retries(panel.turns[-1].settings)[0])
    finish(panel, "Fine too.", None, "finished")
    finish(panel, "Better.", None, "finished", pane="original")
    panel.worker.finished_all.emit()
    assert "no longer gets stuck" in panel.ended_text.text()


@pytest.mark.parametrize("name", ["dark", "light"])
def test_text_is_readable_on_the_rounds(name):
    with theme.painting_in(name):
        assert all(theme.contrast(theme.hex_("text"), chat_bubbles.round_color(i)) >= 4.5 for i in (0, 1))


def test_bars(qtbot):
    bars = RoundBars()
    qtbot.addWidget(bars)
    bars.resize(200, 36)
    bars.set_sure([0.5] * 1000)
    assert bars.shown() == 40 and not bars.grab().isNull()
    bars.set_sure([])
    assert bars.shown() == 0 and bars.isHidden()


def test_nothing_is_claimed_that_isnt_so():
    loop = find_loop(SONG)
    assert explain(loop) == ""
    flat = Loop(loop.rounds, loop.end, (0.9,) * 6, False)
    assert "surer" not in explain(flat) and "then goes on" in describe(SONG, flat)


def test_a_real_reply_that_got_stuck(chat_store, monkeypatch):
    """The words of a reply and the figures of its rounds come from the same tokens."""
    infos, tokens, find = {}, [], Recorder.tokens
    monkeypatch.setattr(Recorder, "tokens", lambda self, text: tokens.append((text, find(self, text))) or tokens[-1][1])
    monkeypatch.setattr("weightpad.chat_worker.find_loop", lambda text, t: ("looked", text, len(t)))
    w = GenWorker(chat_store, {"edited": [{"role": "user", "content": "Hi"}]}, False, {**SETTINGS, "max_tokens": 30})
    w.writing.connect(infos.__setitem__)
    w.run()
    (text, found), = tokens
    assert infos["edited"].loop == ("looked", text, len(found)) and len(found) >= LEAST
    assert found[0][0] == 0 and found[-1][1] == len(text)
    assert all(a[1] == b[0] and 0 <= a[2] <= 1 for a, b in zip(found, found[1:]))
