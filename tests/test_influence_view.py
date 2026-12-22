# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import math

import pytest
from conftest import real_fonts, snapshot
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor

from weightpad import theme
from weightpad.influence import SENTENCES, WORDS, InfluenceResult, Side, split
from weightpad.influence_view import FILL, InfluencePage, ShadedText, shade

LONG = "You work in a shoe shop 👍🏽.\nAlways answer in French, whatever they ask you. " + "Keep it short and kind. " * 12


def made_up(level=SENTENCES, edited=True, instructions=LONG):
    parts = split(instructions.strip(), "When do you close?", level)
    drops = [1.8 if "French" in p.text else -0.4 if "kind" in p.text else 0.05 for p in parts]
    return InfluenceResult(instructions.strip(), "When do you close?", level, parts, Side("À six heures.", drops=drops),
                           Side("At six.", cut=True, drops=drops[::-1]) if edited else None)


@pytest.fixture
def page(chat_store, qtbot):
    s = chat_store
    s.push({"op": "noise", "strength": 20.0, "seed": 1,
            "targets": [n for n in s.names() if ".layers.1.mlp.down_proj" in n]})
    p = InfluencePage(s)
    qtbot.addWidget(p)
    p.resize(900, 700)
    p.show()
    return p


def run(qtbot, page):
    page.start_button.click()
    qtbot.waitUntil(lambda: page.job is None, timeout=20_000)


def test_the_page(page, chat_store, qtbot):
    before = snapshot(chat_store)
    assert "5 sentences" in page.info.text() and "their own answer" in page.info.text()
    page.instructions.setPlainText(" Be kind.\nSay hi. ")
    page.question.setPlainText("Who? ")
    run(qtbot, page)
    assert page.state == "results" and page.result.instructions == "Be kind.\nSay hi." and page.shaded.count() == 3
    assert page.finding.text() == page.headline() and page.headline() in page.status()
    assert page.replies.second.isVisible() and page.replies.first.title.text().startswith("Original model's answer")
    assert page.shaded.tooltip_text(1).startswith("Without “Say hi”, the answer is; Original model: ")
    assert "Edited model: " in page.shaded.tooltip_text(1) and "its own answer" in page.hint.text()
    assert all((p.data == before[n]).all() for n, p in chat_store.params.items())

    chat_store.undo()
    page.refresh()
    assert page.stale.isVisible()
    page.again_button.click()
    page.level.choose(WORDS)
    assert "5 words" in page.info.text() and "on its own" in page.info.text()
    run(qtbot, page)
    assert page.result.level == WORDS and page.result.edited is None and page.replies.second.isHidden()
    assert page.replies.first.title.text().startswith("The answer") and "garble" in page.hint.text()


def test_text_that_cannot_be_used(page, qtbot):
    page.instructions.clear()
    assert "Choose “Word by word”" in page.info.text()
    page.start()
    assert "Choose “Word by word”" in page.notice.text() and page.job is None
    page.question.clear()
    assert "Type a question" in page.info.text()
    page.question.setPlainText("Hello there, you. " * 40)
    run(qtbot, page)
    assert "too long" in page.notice.text() and page.state == "setup"


def test_stopping_keeps_what_is_finished(page, qtbot, monkeypatch):
    def stop(_done, _total, text):
        if "part 3" in text and page.job:
            page.job.cancel()

    def run_until_part_3(job, settings, real=page.run):
        job.report = stop
        return real(job, settings)

    monkeypatch.setattr(page, "run", run_until_part_3)
    run(qtbot, page)
    assert page.state == "results" and page.result.cancelled and page.result.original is None
    assert "stopped early" in page.finding.text() and "not tested" in page.shaded.tooltip_text(4)


@real_fonts
@pytest.mark.parametrize("level", [SENTENCES, WORDS])
def test_every_part_has_its_place(qtbot, level):
    shaded = ShadedText("Title")
    qtbot.addWidget(shaded)
    shaded.set_result(made_up(level))
    for width in (300, 1100):
        shaded.resize(width, 100)
        shaded.resize(width, shaded.sizeHint().height())
        g = shaded._geometry()
        assert g.bottom <= shaded.height()
        for side, rects in enumerate(g.rects):
            assert len(rects) == shaded.count() and all(rects)
            for i, boxes in enumerate(rects):
                assert all(r.left() >= 0 and r.right() <= width for r in boxes)
                middle = boxes[0].center()
                assert shaded._mark_at(g, middle.x(), middle.y()) == i and shaded._pointed == side
    beside, column = g.rects, g.columns
    assert beside[0][0][0].top() == beside[1][0][0].top() and column[1].x > column[0].x + column[0].width
    shaded.resize(300, 100)
    below = shaded._geometry().columns
    assert below[1].x == below[0].x and below[1].name > below[0].bottom
    assert shaded._mark_at(g, 1, 1) is None


@real_fonts
def test_a_shade_covers_its_own_words(qtbot):
    """Signs that Qt counts twice, such as emojis, must not shift the shades behind them."""
    from PySide6.QtGui import QFontMetricsF

    shaded = ShadedText()
    qtbot.addWidget(shaded)
    shaded.resize(900, 200)
    shaded.set_result(made_up(WORDS, edited=False, instructions="👍🏽👍🏽 hello there"))
    boxes, fm = shaded._geometry().rects[0], QFontMetricsF(shaded.font())
    for box, word in zip(boxes[1:3], ("hello", "there")):
        assert box[0].width() - 4 == pytest.approx(fm.horizontalAdvance(word), abs=1.5)


@real_fonts
def test_the_page_scrolls_along_with_the_keyboard(page, qtbot):
    page.resize(420, 420)
    page.result = made_up()
    page._finish()
    shaded, bar = page.shaded, page.scroll.verticalScrollBar()
    qtbot.waitUntil(lambda: shaded.height() >= shaded._geometry().bottom and bar.maximum() > 0)
    shaded.setFocus()
    qtbot.keyClick(shaded, Qt.Key_Home)
    at_top = bar.value()
    qtbot.keyClick(shaded, Qt.Key_End)
    assert shaded._cursor == shaded.count() - 1 and bar.value() > at_top
    qtbot.keyClick(shaded, Qt.Key_Up)
    assert shaded._cursor == shaded.count() - 2 and "Without" in shaded.accessibleDescription()


@real_fonts
def test_the_tooltip_opens_beside_the_mouse(page, qtbot):
    page.result = made_up()
    page._finish()
    shaded = page.shaded
    qtbot.waitUntil(lambda: shaded.height() >= shaded._geometry().bottom)
    g = shaded._geometry()
    box = g.rects[1][1][0]
    qtbot.mouseMove(shaded, QPoint(round(box.center().x()), round(box.center().y())))
    assert shaded.active() == 1 and shaded._anchor(g, 1).x() == box.left()


def test_painting(qapp):
    shaded = ShadedText("Title")
    assert not shaded.render(300, 200).isNull()
    broken, stopped = made_up(), made_up(edited=False)
    broken.edited = Side("", broken=True)
    stopped.original.drops = [math.nan, 0.5]
    for result in (made_up(), made_up(WORDS), broken, stopped):
        shaded.set_result(result)
        for width in (300, 1200):
            shaded.resize(width, 100)
            assert not shaded.render(width, shaded.sizeHint().height()).isNull()
    shaded.set_result(broken)
    assert shaded.details(0)[1][1] == ("edited", "broken", "Edited model")


def test_shades():
    assert shade(0.83) == 0.83 and shade(-0.5) == shade(None) == shade(math.nan) == 0


@pytest.mark.parametrize("name", theme.PALETTES)
@pytest.mark.parametrize("role", ["original", "edited"])
def test_words_can_be_read_on_the_strongest_shade(name, role):
    p, share = theme.PALETTES[name], FILL / 255
    ground, ink = QColor(p["surface"]), QColor(p[role])
    mixed = QColor(*(round(a + (b - a) * share) for a, b in zip(ground.getRgb()[:3], ink.getRgb()[:3])))
    assert theme.contrast(p["text"], mixed) >= 4.5
