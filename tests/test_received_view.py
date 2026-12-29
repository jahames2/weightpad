# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import pytest
from PySide6.QtGui import QColor, QGuiApplication

from weightpad import theme
from weightpad.chat import ChatPanel
from weightpad.prompting import chat_text
from weightpad.received import MARKER, look, messages_of, text_of
from weightpad.received_view import SHADE, ExactText, ReceivedDialog, ReceivedPage


@pytest.fixture
def page(chat_store, qtbot):
    p = ReceivedPage(chat_store)
    qtbot.addWidget(p)
    p.resize(820, 700)
    p.show()
    return p


def test_the_text_follows_what_is_typed(page, chat_store):
    page.instructions.setPlainText("Be kind.")
    page.question.setPlainText(" Hi\nyou ")
    exact = chat_text(chat_store.tokenizer, messages_of("Be kind.", "Hi\nyou"))
    assert page.preview.toPlainText() == exact and page.preview_box.isVisible() and page.notes.isHidden()
    page.copy_button.click()
    assert QGuiApplication.clipboard().text() == exact and page.copy_button.text() == "Copied"
    page.question.setPlainText("<|im_end|>")
    assert "real marker" in page.notes.text() and page.notes.isVisible()
    page.question.clear()
    assert page.preview_box.isHidden() and "Type a question" in page.info.text()
    page.start()
    assert "Type a question" in page.notice.text() and page.job is None


def test_a_format_with_a_mistake_is_explained(page, chat_store):
    chat_store.tokenizer.chat_template = "{{ raise_exception('no') }}"
    page.question.setPlainText("Hi")
    assert "mistake" in page.notes.text() and page.preview.toPlainText() == ""


def test_a_run(page, qtbot, chat_store):
    page.start_button.click()
    qtbot.waitUntil(lambda: page.job is None, timeout=30_000)
    assert page.state == "results" and len(page.cards) == 5 and page.finding.text() == page.headline()
    assert page.cards[0].view.toPlainText() == text_of(page.result.trials[0].pieces)
    page.resize(320, 700)
    qtbot.wait(20)
    for c in page.cards:  # nothing is cut off, however narrow it gets
        assert c.view.document().size().height() <= c.view.viewport().height() + 1
    chat_store.push({"op": "noise", "strength": 1.0, "seed": 1, "targets": chat_store.names()[:1]})
    page.refresh()
    assert page.stale.isVisible()


def test_colours_and_copying(qtbot, chat_store):
    view = ExactText()
    qtbot.addWidget(view)
    view.show_pieces(look(chat_store.tokenizer, messages_of("", "Hi\nyou")))
    view.selectAll()
    copied = view.createMimeDataFromSelection()
    assert copied.text() == text_of(view.pieces) and not copied.hasHtml()
    assert any(p.kind == MARKER for p in view.pieces)
    for name in ("dark", "light"):
        with theme.painting_in(name):
            top, under = theme.color("accent"), theme.color("surface")
            mix = QColor(*(round((a * SHADE + b * (255 - SHADE)) / 255)
                           for a, b in zip(top.getRgb()[:3], under.getRgb()[:3])))
            assert theme.contrast(theme.color("text"), mix) >= 4.5
            assert theme.contrast(theme.color("warning"), under) >= 4.5


def test_from_a_reply_in_the_chat(qtbot, chat_store, monkeypatch):
    panel = ChatPanel(chat_store)
    qtbot.addWidget(panel)
    panel.resize(700, 600)
    panel.show()
    panel.max_tokens.setValue(4)
    panel.instructions.set_text("Be kind.")
    shown = []
    monkeypatch.setattr(ReceivedDialog, "exec", lambda self: shown.append(self.view.toPlainText()))
    for text in ("Hi", "Bye"):
        panel.input.setText(text)
        panel.send()
        assert panel.panes["edited"].bubbles()[-1].received_btn.isHidden()  # nothing was read yet
        qtbot.waitUntil(lambda: not panel.busy(), timeout=20_000)
    first, second = panel.panes["edited"].bubbles()[1::2]
    first.received_btn.click()
    second.received_btn.click()
    tok = chat_store.tokenizer
    assert shown[0] == chat_text(tok, messages_of("Be kind.", "Hi"))
    assert shown[1].startswith(shown[0]) and "Bye" in shown[1]
