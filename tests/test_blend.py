# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Blends of two models: the exact numbers, that no trace is left, and what the page says about them."""
import pytest
import torch
from conftest import assert_params_equal, build_chat_model, snapshot
from test_reference import UP, alone, build, edit, plenty_of_memory, save  # noqa: F401

from weightpad import blend, theme
from weightpad.blend import BlendResult, Stop, best, estimate_seconds, finding, groups, run_blend, share_text
from weightpad.blend_view import BlendPage
from weightpad.checks import NEVER, SAYS, Answer, Check, CheckList, run_checks
from weightpad.checks_view import OutcomeView
from weightpad.edits import EditError
from weightpad.lease import StoreBusy
from weightpad.reference import Names, examine
from weightpad.saving import save_folder
from weightpad.scoring import AnalysisError, Score, perplexity

ASK = CheckList([Check("Hi", NEVER, ["zebra"]), Check("Why?", SAYS, ["zebra"])], reply_tokens=4)
TEXTS = ["The sea is wide and blue."]


@pytest.fixture
def pair(chat_store, save):  # noqa: F811
    folder = save("other")
    edit(chat_store)
    chat_store.set_second(examine(chat_store, str(folder)))
    return chat_store, folder


# --------------------------------------------------------------------------- the numbers
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=str)
def test_each_number_lies_that_far_on_the_way(chat_store, save, dtype):  # noqa: F811
    folder = save("other", build_chat_model(1).to(dtype))
    edit(chat_store)
    chat_store.set_second(examine(chat_store, str(folder)))
    before, theirs = snapshot(chat_store), snapshot(alone(folder))
    with chat_store.second_weights(share=0.25):
        for name, p in chat_store.params.items():
            assert torch.allclose(p.data, 0.75 * before[name] + 0.25 * theirs[name], atol=1e-6), name
    assert_params_equal(chat_store, before)
    chat_store.undo()
    chat_store.undo()
    assert_params_equal(chat_store, dict(build_chat_model(0).named_parameters()))


def test_a_blend_with_itself_changes_nothing(chat_store, save):  # noqa: F811
    chat_store.set_second(examine(chat_store, str(save("same", build_chat_model(0)))))
    before = snapshot(chat_store)
    for share in (0.1, 0.5, 0.9):
        with chat_store.second_weights(share=share):
            assert_params_equal(chat_store, before)


def test_one_table_of_the_second_model_can_meet_two_of_the_open_one(chat_store, save):  # noqa: F811
    store = alone(save("open", build(tie_word_embeddings=False)))
    store.set_second(examine(store, str(save("tied", build(seed=2, tie_word_embeddings=True)))))
    before, first = snapshot(store), "model.embed_tokens.weight"
    assert not torch.equal(before[first], before["lm_head.weight"])
    with store.second_weights():
        theirs = store.params[first].data.clone()
        assert torch.equal(theirs, store.params["lm_head.weight"].data)
    with store.second_weights(share=0.5):
        for name in (first, "lm_head.weight"):
            assert torch.allclose(store.params[name].data, (before[name] + theirs) / 2, atol=1e-6)


@pytest.mark.parametrize("share", [0, -0.5, 1.5, float("nan")])
def test_a_blend_never_goes_past_either_model(pair, share):
    with pytest.raises(ValueError), pair[0].second_weights(share=share):
        pytest.fail("it was allowed")


def test_a_reply_can_end_the_way_of_either_model(pair):
    store = pair[0]
    mine = store.model.generation_config
    mine.eos_token_id, store.second.generation.eos_token_id = 11, [12, 11]
    with store.second_weights(share=0.5):
        assert store.model.generation_config.eos_token_id == [11, 12]
    assert store.model.generation_config is mine and mine.eos_token_id == 11


def test_a_blend_cannot_be_saved(pair, tmp_path):
    store = pair[0]
    with store.second_weights(share=0.5):
        with pytest.raises(StoreBusy):
            store.export(str(tmp_path / "direct"))
        with pytest.raises(Exception, match="couldn't be saved"):
            save_folder(store, tmp_path / "saved")
    assert not (tmp_path / "direct").exists() and not (tmp_path / "saved").exists()


# ------------------------------------------------------------------------------- the run
def test_the_ends_are_both_models_by_themselves(pair):
    store, folder = pair
    before, edits, steps = snapshot(store), list(store.edits), []
    result = run_blend(store, ASK, 4, texts=TEXTS, progress=lambda *a: steps.append(a))
    assert [s.share for s in result.stops] == [0, 0.25, 0.5, 0.75, 1] and result.asked == 5
    both = run_checks(store, ASK)
    assert result.stops[0].answers == [o.edited for o in both.outcomes]
    assert result.stops[-1].answers == [o.original for o in both.outcomes]
    assert result.stops[0].score.perplexity == perplexity(store, TEXTS).perplexity
    assert result.stops[-1].score.perplexity == pytest.approx(perplexity(alone(folder), TEXTS).perplexity, rel=1e-5)
    done = [d for d, _of, _text in steps]
    assert done == sorted(done) and done[-1] == steps[0][1] == 5 * 3
    assert_params_equal(store, before)
    assert store.edits == edits and store.can_undo and store.busy_kind is None


@pytest.mark.parametrize("after, stops", [(4, 0), (7, 2), (10, 3)])
def test_stopping_keeps_what_can_be_compared(pair, after, stops):
    store, seen = pair[0], []
    before = snapshot(store)
    result = run_blend(store, ASK, 4, texts=TEXTS, progress=lambda d, *_: seen.append(d),
                       cancel=lambda: bool(seen) and seen[-1] >= after)
    assert result.cancelled and len(result.stops) == stops
    assert not stops or (result.stops[0].share, result.stops[-1].share) == (0, 1)
    assert_params_equal(store, before)


def test_what_it_needs(chat_store, pair):
    assert estimate_seconds(chat_store, ASK) > 0
    chat_store.set_second(None)
    for call in (run_blend, estimate_seconds):
        with pytest.raises(AnalysisError, match="needs a second model"):
            call(chat_store, ASK)


def test_a_file_that_changed_is_noticed(pair):
    store, folder = pair
    before = snapshot(store)
    (folder / "model.safetensors").unlink()
    with pytest.raises((AnalysisError, EditError), match="moved, deleted or changed"):
        run_blend(store, ASK, texts=TEXTS)
    assert_params_equal(store, before)


# --------------------------------------------------------------------------------- words
def made(*rows, cancelled=False, scores=None):
    """A result from strings such as "+-": which questions each stop passes."""
    n = len(rows)
    stops = [Stop(i / (n - 1), Score(s, s and 1.0, 9, "", False, s is None), [Answer("x", c == "+") for c in row])
             for i, (row, s) in enumerate(zip(rows, scores or [5.0] * n))]
    return BlendResult([Check(f"q{i}", SAYS, ["x"]) for i in range(len(rows[0]))], n, stops, cancelled,
                       Names("A", "B", "A", "B", "key"))


def test_finding():
    assert finding(made("+--", "++-", "-+-")) == ("The best blend is 50% A, 50% B: it passes 2 of 3 questions. By "
                                                  "itself, A passes 1 of 3 and B 1.")
    assert finding(made("++", "++", "-+")).startswith("No blend passes more questions than the better")
    tie = made("+-", "++", "++", "-+", scores=[5, 7, 6, 5])
    assert best(tie) is tie.stops[2]  # of two that pass as many, the less confused one
    broken = made("+", "+", scores=[None, None])
    assert best(broken) is None and "All of them are broken" in finding(broken)
    assert finding(BlendResult([], 5, cancelled=True)) == ""
    assert share_text(0.1, tie.names) == "90% A, 10% B" and share_text(0, tie.names) == "Only A"


def test_groups():
    result = made("++++----", "+-+-+-+-", "++--++--")
    found = {title: numbers for title, numbers in groups(result, result.stops[1]) if numbers}
    assert found == {"All pass": [0], "Lost: both models pass, but not this blend": [1], "Kept from A": [2],
                     "Lost from A": [3], "Kept from B": [4], "Lost from B": [5], "Won: only this blend passes": [6],
                     "All fail": [7]}
    assert dict(groups(result, result.stops[0])) == {"Failed": [4, 5, 6, 7], "Passed": [0, 1, 2, 3]}


# -------------------------------------------------------------------------------- the page
@pytest.fixture
def page(pair, qtbot):
    page = BlendPage(pair[0])
    page.questions = lambda: ASK
    qtbot.addWidget(page)
    page.resize(700, 900)
    page.show()
    return page


def test_the_page(page, qtbot, monkeypatch):
    monkeypatch.setattr(blend, "score_texts", lambda: TEXTS)
    assert "2 questions from “Your own checks” at 5 stops" in page.info.text()
    page.start_button.click()
    qtbot.waitUntil(lambda: page.job is None, timeout=20_000)
    assert page.state == "results", page.notice.text()
    assert page.finding.text() == page.headline() and "can't save a blend yet" in page.hint.text()
    assert page.slider.maximum() == 4 and page.shown() is best(page.result)
    for i, stop in enumerate(page.result.stops):
        page.slider.setValue(i)
        qtbot.waitUntil(lambda: len(page.outcomes.findChildren(OutcomeView)) == 2)
        assert page.stop_title.text() == share_text(stop.share, page.result.names)
        assert f"Passes {stop.passed} of 2" in page.stop_text.text()
    page.chart.clicked.emit(1)
    assert page.shown().share == 0.25
    theme.bus.changed.emit("dark")
    page.store.set_second(None)
    page.refresh()
    assert page.stale.isVisible() and page.result is not None


def test_without_a_second_model_it_says_what_to_do(page, qtbot):
    page.store.set_second(None)
    page.refresh()
    assert not page.start_button.isEnabled() and "Choose one" in page.info.text()
    with qtbot.waitSignal(page.second_wanted):
        page.second_button.click()
    with qtbot.waitSignal(page.questions_wanted):
        page.questions_button.click()
    page.set_locked("The model is being saved")
    assert not page.second_button.isEnabled()


def test_a_broken_stop(page):
    page.result = made("+-", "--", "-+", scores=[5.0, None, 5.0])
    page._finish()
    page.slider.setValue(1)
    assert "it is broken" in page.stop_text.text()


def test_stop_while_timing(page, qtbot):
    before = snapshot(page.store)
    page.start_button.click()
    page.stop_button.click()
    qtbot.waitUntil(lambda: page.job is None, timeout=20_000)
    assert page.state == "setup" and page.result is None and page.notice.isHidden()
    assert_params_equal(page.store, before)
