# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import pytest
from conftest import real_fonts
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from test_scoring import tiny

from weightpad import theme
from weightpad.lens import CHAT, TEXT, Guess, LensResult, Rung
from weightpad.lens_view import FILL, Ladder, LensPage


def made_up(count=24, parting=8, sure=0.5):
    def guess(word):
        return [Guess(hash(word), word, sure), Guess(1, "the", 0.1)]

    return LensResult("p", TEXT, [Rung(i, guess("Paris"), guess("Rome" if i >= parting else "Paris"))
                                  for i in range(count)])


@pytest.fixture
def store():
    s = tiny("qwen2")
    s.push({"op": "noise", "strength": 50.0, "seed": 1,
            "targets": [n for n in s.names() if ".layers.1.mlp.down_proj" in n]})
    return s


@pytest.fixture
def page(store, qtbot):
    p = LensPage(store)
    qtbot.addWidget(p)
    p.resize(700, 700)
    p.show()
    return p


def run(qtbot, page):
    page.start_button.click()
    qtbot.waitUntil(lambda: page.job is None, timeout=20_000)


def test_the_page(page, store, qtbot):
    before = {n: p.data.clone() for n, p in store.params.items()}
    assert "each read this once" in page.info.text()
    page.prompt.setPlainText("  The cat sat\non the ")
    run(qtbot, page)
    assert page.state == "results" and page.result.mode == TEXT and page.result.parting == 1
    assert page.finding.text().startswith("The two first part ways at layer 1.") and page.headline() in page.status()
    assert page.summary.text() == "Going on after “The cat sat on the”" and page.ladder.count() == 3
    assert "different guesses" in page.ladder.tooltip_text(1) and "different" not in page.ladder.tooltip_text(0)
    with qtbot.waitSignal(page.open_tensor) as got:
        page.ladder.clicked.emit(1)
    assert got.args[0] == "model.layers.1.self_attn.o_proj.weight"
    assert all((p.data == before[n]).all() for n, p in store.params.items())

    page.again_button.click()
    page.mode.choose(CHAT)
    run(qtbot, page)
    assert page.result.mode == CHAT and page.summary.text().startswith("Answering")
    store.undo()
    page.refresh()
    assert page.stale.isVisible()
    page.again_button.click()
    assert "on its own" in page.info.text()
    run(qtbot, page)
    assert not page.result.compared and page.finding.text().startswith("The next word is")


def test_text_that_cannot_be_used(page, qtbot):
    page.prompt.setPlainText(" ")
    assert "Type a few words" in page.info.text()
    page.start()
    assert "Type a few words" in page.notice.text() and page.job is None
    page.prompt.setPlainText("x " * 300)
    run(qtbot, page)
    assert "too long" in page.notice.text() and page.state == "setup"


@real_fonts
def test_the_whole_ladder_can_be_reached(page, qtbot):
    page.result = made_up()
    page._finish()
    ladder, bar = page.ladder, page.scroll.verticalScrollBar()
    qtbot.waitUntil(lambda: ladder.height() >= ladder._geometry().bottom and bar.maximum() > 0)
    g = ladder._geometry()
    assert ladder.height() >= g.bottom and g.right <= ladder.width() and bar.maximum() > 0
    assert g.ys[8] - g.ys[7] > g.ys[7] - g.ys[6] and g.ys[7] < g.band < g.ys[8]  # room for the words
    middle = g.ys[8] + g.row / 2
    assert ladder._mark_at(g, g.xs[1] + 5, middle) == 8 and ladder._mark_at(g, g.xs[1] + 5, g.band + 5) is None
    ladder.setFocus()
    qtbot.keyClick(ladder, Qt.Key_End)
    assert bar.value() > 0 and not ladder.visibleRegion().isEmpty()
    assert ladder.visibleRegion().boundingRect().bottom() >= g.ys[-1] + g.row / 2
    qtbot.keyClick(ladder, Qt.Key_Up)
    assert ladder._cursor == 22 and "After layer 22" in ladder.accessibleDescription()
    font = ladder.font()
    font.setPointSizeF(font.pointSizeF() * 1.6)
    ladder.setFont(font)
    assert ladder._geometry().bottom > g.bottom
    qtbot.waitUntil(lambda: ladder.height() >= ladder._geometry().bottom)  # the layouts around it take a few rounds


def test_painting(qapp):
    ladder = Ladder("Title")
    assert not ladder.render(300, 200).isNull()
    broken = made_up(3, 1)
    broken.rungs[2].edited = []
    for result in (made_up(), broken, LensResult("p", TEXT, [Rung(0, made_up(1).rungs[0].original)])):
        ladder.set_result(result)
        for width in (300, 1200):
            ladder.resize(width, 100)
            assert not ladder.render(width, ladder.sizeHint().height()).isNull()
    assert "broken" in Ladder.details(_with(ladder, broken), 2)[1][1][1]


def _with(ladder, result):
    ladder.set_result(result)
    return ladder


@pytest.mark.parametrize("name", theme.PALETTES)
@pytest.mark.parametrize("role", ["original", "edited"])
def test_words_can_be_read_on_their_bars(name, role):
    p, share = theme.PALETTES[name], FILL / 255
    ground, bar = QColor(p["surface_alt"]), QColor(p[role])
    mixed = QColor(*(round(a + (b - a) * share) for a, b in zip(ground.getRgb()[:3], bar.getRgb()[:3])))
    assert theme.contrast(p["text"], mixed) >= 4.5
    assert theme.contrast(p[role], p["surface"]) >= 4.5  # the names above the columns
