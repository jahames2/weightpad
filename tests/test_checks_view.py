# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import pytest
from PySide6.QtWidgets import QFileDialog, QMessageBox
from test_scoring import tiny
from test_sweep import DOWN, UP

from weightpad import checks, theme
from weightpad.checks import EXACTLY, NEVER, SAYS, Check, CheckList, examples, read_checks, write_checks
from weightpad.checks_view import ChecksPage, OutcomeView, own_file
from weightpad.experiment_page import ReplyPair, breakable


@pytest.fixture
def make(qtbot):
    store = tiny("qwen2", max_position_embeddings=512)

    def _make():
        page = ChecksPage(store)
        qtbot.addWidget(page)
        page.resize(600, 800)
        page.show()
        return page
    return _make


def run(qtbot, page):
    page.start_button.click()
    qtbot.waitUntil(lambda: page.job is None, timeout=20_000)
    assert page.state == "results", page.notice.text()


def test_the_list_can_be_changed_and_is_there_next_time(make):
    page = make()
    assert page.wanted() == examples() and "4 questions for the open model" in page.info.text()
    page.add_button.click()
    row = page.rows[-1]
    assert row.number.text() == "5." and page.start_button.isEnabled()  # an empty row doesn't count
    row.question.setText("Yes or no?")
    assert "Number 5 has nothing to look for" in page.info.text()
    page.start_button.click()
    assert page.job is None and "Number 5" in page.notice.text()
    row.rule.setCurrentIndex(row.rule.findData(EXACTLY))
    row.answers.setText("yes; no ;")
    page.rows[0].remove.click()
    assert len(page.rows) == 4 and row.number.text() == "4."
    assert row.value() == Check("Yes or no?", EXACTLY, ["yes", "no"])
    page.instructions.setPlainText("Be kind.")
    page.tokens.setValue(9)
    page.hide()  # closing the window, or going to another page
    assert make().wanted() == page.wanted() == CheckList([*examples().checks[1:], row.value()], "Be kind.", 9)


def test_removing_the_last_one_leaves_an_empty_row(make):
    page = make()
    for _ in range(4):
        page.rows[0].remove.click()
    assert page.wanted().checks == [Check()] and "no questions yet" in page.info.text()


def test_a_damaged_list_is_kept_aside(make):
    own_file().parent.mkdir(parents=True)
    own_file().write_text("{oops")
    page = make()
    assert page.wanted() == examples() and "couldn't be opened" in page.files_note.text()
    assert page.files_note.isVisible()
    assert own_file().with_name("checks-unreadable.json").read_text() == "{oops"


def test_files(make, tmp_path, monkeypatch):
    page, asked = make(), []
    odd = CheckList([Check("One\ntwo?", SAYS, ["a;b", "c"])], "x", 5)
    path = write_checks(tmp_path / "odd.json", odd)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(path), "")))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: asked.append(a[2]) or QMessageBox.No))
    page.open_button.click()
    assert page.wanted() == odd and not asked  # nothing of the user's was lost; nor is anything in the file
    page.rows[0].question.setText("Mine?")
    page.open_button.click()
    assert len(asked) == 1 and page.rows[0].value().question == "Mine?"
    path.write_text("{}")
    page.open_button.click()
    assert "isn't a list of questions" in page.notice.text() and page.rows[0].value().question == "Mine?"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "new"), "")))
    page.save_button.click()
    assert read_checks(tmp_path / "new.json") == page.wanted() and page.files_note.text() == "Saved as “new.json”."
    page.save_button.click()
    assert "already exists" in asked[-1]


def test_a_run_with_and_without_edits(make, qtbot):
    page = make()
    page.show_list(CheckList([Check("Hi", NEVER, ["zebra"]), Check("Why?", SAYS, ["zebra"])], reply_tokens=4))
    run(qtbot, page)
    views = page.outcomes.findChildren(OutcomeView)
    assert page.finding.text() == page.headline() and page.headline() in page.status()
    assert not page.result.compared and [v.good for v in views][0] is False  # what failed comes first
    page.store.push({"op": "noise", "targets": [UP, DOWN], "strength": 3.0, "seed": 3})
    page.refresh()
    assert page.stale.isVisible()
    page.again_button.click()
    assert "for your edited model and the original" in page.info.text()
    run(qtbot, page)
    qtbot.waitUntil(lambda: len(page.outcomes.findChildren(OutcomeView)) == 2)
    pair = page.outcomes.findChildren(ReplyPair)[0]
    assert page.result.compared and pair.first.title.text().startswith("Edited model · ")
    theme.bus.changed.emit("dark")


def test_an_endless_word_leaves_room_for_the_other_reply(make, qapp):
    assert breakable("Kind words stay\nas they are.") == "Kind words stay\nas they are."
    page = make()
    page.resize(900, 800)
    page.result = checks.ChecksResult([checks.Outcome(Check("?", SAYS, ["a"]), checks.Answer("nori" * 60, False, "No."),
                                                      checks.Answer("a", True))], 1)
    page._finish()
    qapp.processEvents()
    pair = page.outcomes.findChild(ReplyPair)
    assert abs(pair.first.width() - pair.second.width()) <= 2


def test_what_is_shown_for_each_kind_of_answer(make, qtbot):
    page = make()
    answers = [checks.Answer("<b>a</b>", True), checks.Answer("b", False, "It isn't “a”."),
               checks.Answer("", False, "The model wrote nothing."), checks.Answer("", False, "It is broken.", True)]
    page.result = checks.ChecksResult([checks.Outcome(Check("?", SAYS, ["a"]), a) for a in answers], 4)
    page._finish()
    texts = [v.replies.body.text() for v in page.outcomes.findChildren(OutcomeView)]
    assert texts == ["b", "The model wrote nothing.", "It is broken.", "<b>a</b>"]
