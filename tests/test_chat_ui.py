# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Chat panel UI tests. No model is loaded and nothing is generated: a stub worker replaces GenWorker."""
import threading
from contextlib import contextmanager

import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtTest import QTest

from weightpad import chat, chat_bubbles, theme
from weightpad.lease import Leasable


class FakeStore(Leasable):
    loaded = True
    tokenizer = None
    model = None
    model_id = "tiny"
    revision = 0
    edits = []

    @property
    def weights_key(self):
        return str(self.edits)

    @contextmanager
    def original_weights(self, lease=None):
        yield


class StubWorker(QObject):
    token = Signal(str, str)
    reading = Signal(str, int, int)
    left_out = Signal(str, int)
    writing = Signal(str, object)
    pane_done = Signal(str, str)
    finished_all = Signal()
    failed = Signal(str)

    def __init__(self, store, histories, compare, settings, lease=None, queue=(), **_more):
        super().__init__()
        self.queue = list(queue)
        self.histories, self.compare, self.settings = histories, compare, settings
        self.stop_flag = threading.Event()
        self.started = False

    def start(self):
        self.started = True

    def wait(self, *_):
        return True


@pytest.fixture
def panel(qtbot, monkeypatch):
    monkeypatch.setattr(chat, "GenWorker", StubWorker)
    p = chat.ChatPanel(FakeStore())
    qtbot.addWidget(p)
    p.resize(900, 600)
    p.show()
    return p


def reply(p, pane, text, done=True):
    w = p.worker
    for piece in text.split(" "):
        w.token.emit(pane, piece + " ")
    if done:
        w.pane_done.emit(pane, text)


def test_send_adds_bubbles_and_history(panel):
    panel.input.setText("hello there")
    panel.send()
    assert panel.busy() and panel.worker.started
    assert panel.histories["edited"][-1] == {"role": "user", "content": "hello there"}
    assert len(panel.panes["edited"].bubbles()) == 2
    assert panel.panes["edited"].toPlainText().startswith("You: hello there")
    assert panel.input.text() == ""
    assert not panel.send_btn.isEnabled() and panel.stop_btn.isEnabled()
    assert "Stop" in panel.send_btn.toolTip()


def test_streamed_tokens_and_done(panel):
    panel.input.setText("capital of France?")
    panel.send()
    reply(panel, "edited", "The capital is Paris", done=False)
    assert "Paris" in panel.panes["edited"].toPlainText()
    panel.panes["edited"].bubbles()[-1].flush()
    panel.worker.pane_done.emit("edited", "The capital is Paris")
    panel.worker.finished_all.emit()
    assert not panel.busy()
    assert panel.histories["edited"][-1] == {"role": "assistant", "content": "The capital is Paris"}
    assert panel.panes["edited"].toPlainText().endswith("AI: The capital is Paris")


def test_markdown_code_and_escaping(panel):
    panel.input.setText("code")
    panel.send()
    reply(panel, "edited", "Use **this**:\n```python\nprint('<b>x</b>')\n```\nand `inline` <script>alert(1)</script>")
    body = panel.panes["edited"].bubbles()[-1].html()
    mono = chat.theme.mono_font().family()
    assert "white-space:pre" in body and mono in body and theme.hex_("raised") in body
    assert "<b>this</b>" in body
    assert "&lt;b&gt;x&lt;/b&gt;" in body
    assert "<script>" not in body and "&lt;script&gt;" in body


def test_unclosed_fence_while_streaming():
    text, code = chat_bubbles.split_blocks("text\n```py\nx = 1")
    assert not text.code and text.source == "text"
    assert code.code and code.source == "x = 1" and code.language == "py"


def test_enter_sends_shift_enter_newline(panel, qtbot):
    panel.input.setText("one")
    QTest.keyClick(panel.input, Qt.Key_Return, Qt.ShiftModifier)
    assert not panel.busy()
    assert "\n" in panel.input.text()
    QTest.keyClick(panel.input, Qt.Key_Return)
    assert panel.busy()
    assert panel.histories["edited"][-1]["content"] == "one"


def test_input_grows_then_caps(panel):
    h1 = panel.input.height()
    panel.input.setText("\n".join(["line"] * 3))
    h3 = panel.input.height()
    panel.input.setText("\n".join(["line"] * 20))
    h20 = panel.input.height()
    assert h1 < h3 < h20
    panel.input.setText("\n".join(["line"] * 6))
    assert panel.input.height() == h20


def test_compare_toggle_shows_original_column(panel):
    assert panel.panes["original"].isHidden()
    panel.compare.setChecked(True)
    assert not panel.panes["original"].isHidden()
    panel.compare.setChecked(False)
    assert panel.panes["original"].isHidden()


def test_compare_flow_and_indicator(panel):
    panel.compare.setChecked(True)
    panel.input.setText("hi")
    panel.send()
    assert len(panel.panes["original"].bubbles()) == 2
    panel._update_indicator()
    assert "Edited model" in panel.indicator.text()
    reply(panel, "edited", "a b c")
    panel._update_indicator()
    assert "Original model" in panel.indicator.text()
    reply(panel, "original", "x y")
    panel.worker.finished_all.emit()
    assert panel.indicator.isHidden()
    assert [m["role"] for m in panel.histories["original"]] == ["system", "user", "assistant"]


def test_stopped_before_original_removes_dangling_turn(panel):
    panel.compare.setChecked(True)
    panel.input.setText("hi")
    panel.send()
    reply(panel, "edited", "partial")
    panel.stop()
    assert panel.worker.stop_flag.is_set()
    panel.worker.finished_all.emit()
    assert panel.histories["original"][-1]["role"] == "system"
    assert panel.histories["edited"][-1]["role"] == "assistant"
    assert "(skipped)" in panel.panes["original"].toPlainText()


def test_copy_button_copies_reply(panel):
    panel.input.setText("hi")
    panel.send()
    reply(panel, "edited", "copy me please")
    bubble = panel.panes["edited"].bubbles()[-1]
    bubble.copy_btn.click()
    assert QGuiApplication.clipboard().text() == "copy me please"


def test_jump_button_when_scrolled_up(panel, qtbot):
    col = panel.panes["edited"]
    for i in range(30):
        panel.input.setText(f"question {i}")
        panel.send()
        reply(panel, "edited", "answer " * 30)
        panel.worker.finished_all.emit()
    bar = col.scroll.verticalScrollBar()
    qtbot.waitUntil(lambda: bar.maximum() > 0 and bar.value() == bar.maximum())
    assert col.jump_btn.isHidden()
    bar.setValue(0)
    assert not col.jump_btn.isHidden()
    panel.input.setText("more")
    panel.send()  # sending jumps to the newest message
    assert bar.value() == bar.maximum()
    bar.setValue(0)
    reply(panel, "edited", "tail " * 50)
    panel.panes["edited"].bubbles()[-1].flush()
    assert bar.value() == 0  # did not yank the view
    col.jump_btn.click()
    assert bar.value() == bar.maximum() and col.jump_btn.isHidden()


def test_scroll_sync_between_columns(panel, qtbot):
    panel.compare.setChecked(True)
    for i in range(20):
        panel.input.setText(f"q{i}")
        panel.send()
        reply(panel, "edited", "a " * 40)
        reply(panel, "original", "b " * 40)
        panel.worker.finished_all.emit()
    e = panel.panes["edited"].scroll.verticalScrollBar()
    o = panel.panes["original"].scroll.verticalScrollBar()
    qtbot.waitUntil(lambda: e.maximum() > 0 and o.maximum() > 0)
    e.setValue(e.maximum() // 2)
    assert abs(o.value() / o.maximum() - 0.5) < 0.02


def test_settings_round_trip(panel):
    panel.apply_settings({"max_tokens": 77, "temperature": 0.0, "seed": 5})
    assert panel.settings() == {"max_tokens": 77, "temperature": 0.0, "seed": 5}
    assert "77 tokens" in panel.settings_btn.toolTip() and panel.settings_btn.text().strip() == "Settings"
    panel.apply_settings({})
    assert panel.settings() == {"max_tokens": 200, "temperature": 0.7, "seed": 42}


def test_clear_empties_and_resets(panel):
    panel.input.setText("hi")
    panel.send()
    reply(panel, "edited", "yo")
    panel.worker.finished_all.emit()
    panel.clear()
    assert panel.panes["edited"].toPlainText() == ""
    assert not panel.panes["edited"].hint.isHidden()
    assert len(panel.histories["edited"]) == 1


def test_clear_ignored_while_busy(panel):
    panel.input.setText("hi")
    panel.send()
    panel.clear()
    assert len(panel.panes["edited"].bubbles()) == 2


def test_no_model_state(qtbot, monkeypatch):
    monkeypatch.setattr(chat, "GenWorker", StubWorker)
    store = FakeStore()
    store.loaded = False
    p = chat.ChatPanel(store)
    qtbot.addWidget(p)
    assert "No model" in p.input.placeholderText()
    p.input.setText("hi")
    p.send()
    assert not p.busy()
    assert not p.send_btn.isEnabled() and "No model" in p.send_btn.toolTip()


def test_theme_switch_updates_colours(panel, qapp):
    panel.input.setText("hi")
    panel.send()
    reply(panel, "edited", "`code`")
    bubble = panel.panes["edited"].bubbles()[-1]
    try:
        theme.apply(qapp, "light")
        assert theme.hex_("ai") in bubble.speaker.styleSheet()
        assert theme.palette("light")["raised"] in bubble.html()
        theme.apply(qapp, "dark")
        assert theme.palette("dark")["ai"] in bubble.speaker.styleSheet()
        assert theme.palette("dark")["raised"] in bubble.html()
    finally:
        theme.apply(qapp, "dark")
