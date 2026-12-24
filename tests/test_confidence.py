# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""How sure the model was: the figures are right, the words are found in the text, and looking changes nothing."""
import math
from contextlib import nullcontext

import pytest
import torch
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent, QTextCursor
from PySide6.QtWidgets import QApplication, QToolTip

from weightpad import chat_bubbles, theme
from weightpad.chat_bubbles import CodeBlock, MessageBubble, describe_word, unsure_color
from weightpad.chat_worker import GenWorker, KeptPrompts, ReplyInfo
from weightpad.confidence import LONGEST, THE_END, Recorder, Word, percent

from conftest import build_chat_model, build_tokenizer
from test_chat_ui import panel, reply  # noqa: F401 - a fixture

GREEDY = {"max_tokens": 40, "temperature": 0, "seed": 3, "instructions": "Be brief.", "repetition_penalty": 3.0}
SAMPLED = {**GREEDY, "temperature": 0.9, "top_p": 0.9, "top_k": 40, "min_p": 0.02, "repetition_penalty": 1.1}
WILD = {**GREEDY, "temperature": 2.0, "top_p": 1.0, "top_k": 0}


# ------------------------------------------------------------------ looking changes nothing
def talk(store, settings, monkeypatch, watched):
    """Every token, text and word of a chat of three messages with both models."""
    tokens, texts, words, errors, generate = [], [], [], [], store.model.generate
    with monkeypatch.context() as m:
        if not watched:
            m.setattr(Recorder, "watching", lambda self: nullcontext())
        m.setattr(store.model, "generate", lambda **k: tokens.append(generate(**k)) or tokens[-1])
        kept, histories = KeptPrompts(), {"edited": [], "original": []}
        for turn, question in enumerate(["Tell me about the sea.", "Why is that?", "And the tide, then?"]):
            for h in histories.values():
                h.append({"role": "user", "content": question})
            w = GenWorker(store, histories, True, {**settings, "seed": turn}, kept=kept)
            infos = {}
            w.writing.connect(infos.__setitem__)
            w.pane_done.connect(lambda pane, text: (texts.append((pane, text)), words.append(infos[pane].words),
                                                    histories[pane].append({"role": "assistant", "content": text})))
            w.failed.connect(errors.append)
            w.run()
    assert not errors
    return tokens, texts, words


@pytest.mark.parametrize("settings", [GREEDY, SAMPLED, WILD], ids=["greedy", "sampled", "wild"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
@pytest.mark.usefixtures("safe_maths")
def test_replies_are_identical_with_and_without_it(chat_store, monkeypatch, settings, dtype):
    chat_store.attach(build_chat_model().to(dtype), build_tokenizer(), "tiny")
    chat_store.push({"op": "noise", "targets": list(chat_store.params), "strength": 1.0, "seed": 1})
    on, off = (talk(chat_store, settings, monkeypatch, watched) for watched in (True, False))
    assert len(on[0]) == 6 and all(torch.equal(a, b) for a, b in zip(on[0], off[0], strict=True))
    assert on[1] == off[1]
    assert any(on[2]) and not any(off[2])
    assert not chat_store.model._forward_hooks  # nothing stays behind


def test_the_scores_behind_a_reply_are_bit_identical(chat_store, monkeypatch):
    model, generate, seen = chat_store.model, chat_store.model.generate, []

    def spy(**k):
        out = generate(**k, output_logits=True, output_scores=True, return_dict_in_generate=True)
        seen.append((*out.logits, *out.scores))
        return out.sequences

    monkeypatch.setattr(model, "generate", spy)
    for watching in (Recorder.watching, lambda self: nullcontext()):
        monkeypatch.setattr(Recorder, "watching", watching)
        GenWorker(chat_store, {"edited": [{"role": "user", "content": "Hi"}]}, False, SAMPLED).run()
    assert len(seen[0]) == len(seen[1]) == 80 and all(torch.equal(a, b) for a, b in zip(*seen))


def test_nothing_stays_on_the_model_after_an_error(chat_store, monkeypatch):
    def fail(**_k):
        assert chat_store.model._forward_hooks
        raise RuntimeError("no")

    monkeypatch.setattr(chat_store.model, "generate", fail)
    GenWorker(chat_store, {"edited": [{"role": "user", "content": "Hi"}]}, False, GREEDY).run()
    assert not chat_store.model._forward_hooks


# ------------------------------------------------------------------ the figures
def test_figures_are_the_models_own(chat_store, monkeypatch):
    """Compared with reading the whole conversation again. Settings such as Temperature don't change them."""
    model, generate, made = chat_store.model, chat_store.model.generate, []
    recorders, init = [], Recorder.__init__
    monkeypatch.setattr(Recorder, "__init__", lambda self, *a: (init(self, *a), recorders.append(self))[0])
    monkeypatch.setattr(model, "generate", lambda **k: made.append((k["input_ids"].shape[1], generate(**k)))
                        or made[-1][1])
    GenWorker(chat_store, {"edited": [{"role": "user", "content": "Hi"}]}, False, SAMPLED).run()
    (start, ids), steps = made[0], recorders[0]._steps
    with torch.inference_mode():
        chances = model(input_ids=ids).logits[0, start - 1:-1].softmax(-1)
    written = [(i, c) for i, c in zip(ids[0, start:].tolist(), chances) if i not in recorders[0]._special]
    assert len(steps) == len(written) > 20
    for step, (token, c) in zip(steps, written):
        assert step.chance == pytest.approx(float(c[token]), rel=1e-3)
        best = [float(c[i]) for i in c.topk(5).indices.tolist() if i != token]
        assert [x for _, x in step.others] == pytest.approx(best, rel=1e-3)


class Letters:
    """A tokenizer whose tokens are given as texts."""
    all_special_ids, added_tokens_decoder = [0], {}

    def __init__(self, *texts):
        self.texts = ["</s>", "a", *texts]

    def encode(self, text, add_special_tokens):
        return [self.texts.index(text)]

    def decode(self, ids):
        return "".join(self.texts[i] for i in ids)


class Model(torch.nn.Module):
    generation_config = type("Config", (), {"eos_token_id": 0})

    def forward(self, chances):
        return type("Output", (), {"logits": torch.tensor([[chances]]).log()})


def write(tok, *steps, reply=None):
    """Write tokens, each with the chances of all: {text: chance}."""
    model, text = Model(), ""
    r = Recorder(model, tok)
    with r.watching():
        for said, chances in steps:
            model([chances.get(t, 1e-9) for t in tok.texts])
            text += said
            r.wrote(tok.texts.index(said), len(text))
    return r.words(text if reply is None else reply)


def test_a_word_of_several_tokens():
    tok = Letters("It", " is", " Par", " Lon", "is", "ma", ".", "\n")
    words = write(tok, ("It", {"It": 1.0}), (" Par", {" Par": 0.8, " Lon": 0.2}),
                  ("is", {"is": 0.5, "ma": 0.4, "</s>": 0.1}), (".", {".": 0.7, "\n": 0.3}))
    assert [(w.start, w.end) for w in words] == [(0, 2), (3, 8), (8, 9)]
    assert [w.chance for w in words] == pytest.approx([1, 0.4, 0.7])
    assert words[0].others == []
    assert [t for t, _ in words[1].others] == ["Parma", "Lon", "Par (end of the reply)"]
    assert [c for _, c in words[1].others] == pytest.approx([0.32, 0.2, 0.08])
    assert words[2].others == [("(new line)", pytest.approx(0.3))]


def test_parts_of_characters_are_not_shown_as_they_are():
    tok = Letters("\ufffd", "x")
    (word,) = write(tok, ("x", {"x": 0.6, "\ufffd": 0.4}))
    assert word.others == [("(another symbol)", pytest.approx(0.4))]


def test_the_reply_can_be_shorter_than_what_was_written():
    tok = Letters("Yes", " no", "</s")
    steps = [("Yes", {"Yes": 1.0}), (" no", {" no": 1.0})]
    assert [(w.start, w.end) for w in write(tok, *steps, reply="Yes n")] == [(0, 3), (4, 5)]
    assert write(tok, *steps, reply="") == []


def test_scores_that_are_no_numbers():
    (word,) = write(Letters("x"), ("x", {"x": math.nan}))
    assert math.isnan(word.chance) and "too extreme" in describe_word("x", word)
    assert unsure_color(math.nan) == unsure_color(0)


def test_a_word_that_never_ends_is_cut():
    words = write(Letters("b"), *[("b", {"b": 0.9})] * 40)
    assert [w.end - w.start for w in words] == [LONGEST, LONGEST, 40 - 2 * LONGEST]


@pytest.mark.parametrize("said", ["Hello there, 🏗️ friend!", "海は青いです。", "naïve  café\n\n- one\n- two",
                                  "สวัสดี"])
def test_words_are_found_in_any_text(said):
    """One character can take several tokens, and the streamer holds some back."""
    from transformers import TextStreamer

    tok, model = build_tokenizer(), Model()
    r, end = Recorder(model, tok), []

    class Emit(TextStreamer):
        def on_finalized_text(self, text, stream_end=False):
            end.append(len(text))

    s = Emit(tok)
    with r.watching():
        for i in tok.encode(said):
            model([1 / 264] * 264)
            s.put(torch.tensor([i]))
            held = tok.decode(s.token_cache)[s.print_len:].rstrip("\ufffd")
            r.wrote(i, sum(end) + len(held))
    words = r.words(said)
    assert "".join(said[w.start:w.end] for w in words) == "".join(said.split())
    assert all(a.end <= b.start for a, b in zip(words, words[1:]))
    if said.startswith("Hello"):
        assert [said[w.start:w.end] for w in words] == ["Hello", "there", ",", "🏗️", "friend", "!"]


def test_percent():
    assert [percent(c) for c in (1, 0.994, 0.5, 0.01, 0.004, 0)] == ["over 99%", "99%", "50%", "1%", "under 1%",
                                                                     "under 1%"]
    assert THE_END not in describe_word("x", Word(0, 1, 0.5, [("(end of the reply)", 0.5)]))


# ------------------------------------------------------------------ in the chat
TEXT = "# Big news\n\nThe **capital** is *Paris*, <b>I</b> think.\n\n- one\n- two\n\n```python\nx = 1\n```"


def words_of(text, chance=0.5):
    out, at = [], 0
    for piece in text.split():
        start = text.index(piece, at)
        at = start + len(piece)
        out.append(Word(start, at, chance, [("Lyon", 0.2)]))
    return out


def views(bubble):
    return [p.view if isinstance(p, CodeBlock) else p for p in bubble._parts]


def shown(bubble):
    return [v.toPlainText() for v in views(bubble)]


def say(p, text, words):
    p.input.setText("q")
    p.send()
    info = ReplyInfo(1, words=words)
    p.worker.writing.emit("edited", info)
    reply(p, "edited", text)
    p.worker.finished_all.emit()
    return p.panes["edited"].bubbles()[-1]


def test_shading_keeps_the_layout(panel):
    bubble = say(panel, TEXT, words_of(TEXT))
    plain, source = shown(bubble), bubble.html()
    assert not panel.sure_legend.isVisible() and "<a " not in source
    panel.sure_btn.click()
    assert shown(bubble) == plain and "<b>" in bubble.html() and "<i>" in bubble.html() and "•" in bubble.html()
    assert unsure_color(0.5) in bubble.html() and panel.sure_legend.isVisible()
    code = bubble.findChild(CodeBlock)
    assert code.language.text() == "python" and code._code == "x = 1"
    assert bubble.text() == TEXT and TEXT in panel.transcript(True)
    panel.sure_btn.click()
    assert bubble.html() == source


def test_new_replies_are_shaded_too(panel):
    panel.sure_btn.click()
    bubble = say(panel, "Paris", words_of("Paris"))
    assert "<a " in bubble.html()
    say(panel, "Rome", [])  # nothing is known about it


def test_shades_take_the_place_of_marks(panel):
    panel.compare.setChecked(True)
    bubble = say(panel, "the cat", words_of("the cat"))
    bubble.set_difference("1 word differs", [(4, 7)])
    mark = chat_bubbles._blend("edited", "surface", 0.32)
    assert mark in bubble.html() and panel.mark_differences.isEnabled()
    panel.sure_btn.click()
    assert mark not in bubble.html() and not panel.mark_differences.isEnabled()
    panel.sure_btn.click()
    assert mark in bubble.html() and panel.mark_differences.isEnabled()


def test_replies_that_are_put_back_follow_the_button(panel):
    bubble = say(panel, "Paris", words_of("Paris"))
    panel.regenerate()
    panel.sure_btn.click()
    panel.stop()
    panel.worker.finished_all.emit()
    assert panel.panes["edited"].bubbles()[-1] is bubble and "<a " in bubble.html()


def point(view, at):
    pos = QPointF(at)
    QApplication.sendEvent(view.viewport(), QMouseEvent(
        QMouseEvent.MouseMove, pos, QPointF(view.viewport().mapToGlobal(at)), Qt.NoButton, Qt.NoButton, Qt.NoModifier))


def test_pointing_at_a_word(panel, qtbot):
    bubble = say(panel, "It is <b>Paris", words_of("It is <b>Paris"))
    QApplication.processEvents()
    (view,) = views(bubble)
    cursor = QTextCursor(view.document())
    cursor.setPosition(8)
    spot = view.cursorRect(cursor).center() + QPoint(2, 0)
    point(view, spot)
    assert not QToolTip.isVisible()  # it is off
    panel.sure_btn.click()
    point(view, spot)
    assert "&lt;b&gt;Paris" in QToolTip.text() and "50% sure" in QToolTip.text() and "Lyon" in QToolTip.text()
    point(view, QPoint(view.viewport().width() - 2, spot.y()))
    qtbot.waitUntil(lambda: not QToolTip.isVisible())


def test_copied_words_are_only_words(panel):
    bubble = say(panel, "It is Paris", words_of("It is Paris"))
    panel.sure_btn.click()
    (view,) = views(bubble)
    view.selectAll()
    data = view.createMimeDataFromSelection()
    assert data.text() == "It is Paris" and not data.hasHtml()


@pytest.mark.parametrize("name", ["dark", "light"])
def test_text_is_readable_on_every_shade(name):
    with theme.painting_in(name):
        assert unsure_color(1) == theme.hex_("surface")
        for chance in range(0, 101, 5):
            assert theme.contrast(theme.hex_("text"), unsure_color(chance / 100)) >= 4.5, chance


def test_a_real_chat_shades_its_reply(qtbot, chat_store):
    from weightpad import chat

    p = chat.ChatPanel(chat_store)
    qtbot.addWidget(p)
    p.apply_settings({**WILD, "max_tokens": 30})
    p.show()
    p.sure_btn.click()
    p.input.setText("hi")
    p.send()
    qtbot.waitUntil(lambda: not p.busy(), timeout=20000)
    bubble = p.panes["edited"].bubbles()[-1]
    assert bubble._words and "<a " in bubble.html()
    assert "sure" in bubble._describe(0)


def test_long_replies_stay_quick(qtbot):
    import time

    bubble = MessageBubble("ai", "AI")
    qtbot.addWidget(bubble)
    text = "word " * 4000
    bubble.set_text(text)
    bubble.set_words(words_of(text))
    start = time.perf_counter()
    bubble.set_shaded(True)
    assert time.perf_counter() - start < 2
