# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Every view that compares two models follows the second one, and calls both by their names."""
import math

import pytest
import torch
from conftest import assert_params_equal, build_chat_model, snapshot
from PySide6.QtCore import Qt
from test_comparison import compare
from test_reference import UP, alone, build, change_config, change_tables, edit, plenty_of_memory, save  # noqa: F401
from test_scoring import tiny

from weightpad import influence, lens
from weightpad.blind_test import BlindTest, Round, run_blind_test, verdict
from weightpad.diff import Cancelled, diff_all, difference_blocks, most_changed_cell
from weightpad.influence import InfluenceResult, Part, Side, measure
from weightpad.lens import CHAT, TEXT, Guess, LensResult, Rung, watch
from weightpad.reference import Names, examine, names_of
from weightpad.report import build_markdown
from weightpad.scoring import AnalysisError, perplexity
from weightpad.sweep import write_reply
from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait

ASK = ["Hello", "Tell me about the sea.", "What is it?"]
TEACHER = ("Be kind. Say hi.", "Who are you?")
BOTH = Names("mine, with your edits", "other", "your edited model", "other", "key", "")


@pytest.fixture
def pair(chat_store, save):  # noqa: F811
    """The open model with a second one, and the folder of the second one."""
    folder = save("other")
    chat_store.set_second(examine(chat_store, str(folder)))
    return chat_store, folder


@pytest.fixture
def twins(chat_store, save):  # noqa: F811
    """A model compared with itself."""
    chat_store.set_second(examine(chat_store, str(save("same", build_chat_model(0)))))
    return chat_store


# -------------------------------------------------------------------------- what changed
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64], ids=str)
def test_every_table_is_measured_against_the_second_model(chat_store, save, dtype):  # noqa: F811
    folder = save("other", build_chat_model(1).to(dtype))
    edit(chat_store)
    second = examine(chat_store, str(folder))
    chat_store.set_second(second)
    before, theirs = snapshot(chat_store), snapshot(alone(folder))
    steps = []
    found = diff_all(chat_store, lambda done, total, _text: steps.append((done, total)), second=second)
    assert steps[-1] == (len(found), len(found)) == (len(before), len(before))
    for d in found:
        gap = before[d.name].double() - theirs[d.name].double()
        assert d.changed == int((gap != 0).sum())  # some small tables are the same in both
        assert d.largest == gap.abs().max().item() and math.isclose(d.l2, gap.norm().item())
        assert not d.changed or math.isclose(d.relative, d.l2 / theirs[d.name].double().norm().item())
    assert sum(d.changed > 0 for d in found) == 15
    gap = before[UP] - theirs[UP]
    grid = difference_blocks(chat_store, UP, 5, 7, second=second)
    r0, r1, c0, c1 = cells = grid.cell_range(1, 2)
    part = gap[r0:r1, c0:c1]
    assert math.isclose(grid.values[1][2], part.flatten()[part.abs().argmax()].item(), rel_tol=1e-5)
    row, col = most_changed_cell(chat_store, UP, cells, second)
    assert abs(gap[row, col]) == part.abs().max()
    assert [d.name for d in diff_all(chat_store) if d.changed] == [UP]  # what agents get: the model's own original


def test_tables_that_only_one_model_shares(save, chat_store):  # noqa: F811
    folder = save("other", build(tie_word_embeddings=False))
    mine = save("mine", build(seed=1, tie_word_embeddings=True))
    s = alone(mine)

    def same_twice(tables):
        tables["lm_head.weight"] = tables["model.embed_tokens.weight"].clone()

    change_tables(folder, same_twice)
    s.set_second(examine(s, str(folder)))
    assert s.model.config.tie_word_embeddings and len(diff_all(s, second=s.second)) == len(s.params)
    other_way = alone(folder)
    other_way.set_second(examine(other_way, str(mine)))
    changes = {d.name: d for d in diff_all(other_way, second=other_way.second)}
    first = other_way.params["model.embed_tokens.weight"], s.params["model.embed_tokens.weight"]
    assert changes["lm_head.weight"].changed == int((first[0] != first[1]).sum())


def test_a_model_compared_with_itself_shows_no_change_anywhere(twins):
    assert not any(d.changed for d in diff_all(twins, second=twins.second))
    grid = difference_blocks(twins, UP, 4, 4, second=twins.second)
    assert grid.largest == 0 and most_changed_cell(twins, UP, (1, 2, 3, 4), twins.second) == (1, 3)
    seen = watch(twins, "The cat")
    assert seen.compared and seen.parting is None and all(r.original == r.edited for r in seen.rungs)
    tested = measure(twins, *TEACHER)
    assert tested.original == tested.edited
    test = run_blind_test(twins, ASK, 1, reply_tokens=4)
    assert not test.to_play() and verdict(test).title == "No difference to find"
    edit(twins)
    assert [d.name for d in diff_all(twins, second=twins.second) if d.changed] == [UP]


# --------------------------------------------------------------------------- experiments
@pytest.mark.parametrize("mode", [TEXT, CHAT])
def test_the_ladder_shows_both_models_as_they_are_alone(pair, mode):
    s, folder = pair
    edit(s)
    before, mine, theirs = snapshot(s), watch(s, "The cat", mode), alone(folder)
    s.set_second(None)
    assert [r.edited for r in mine.rungs] == [r.edited for r in watch(s, "The cat", mode).rungs]
    assert [r.original for r in mine.rungs] == [r.original for r in watch(theirs, "The cat", mode).rungs]
    assert mine.names.second and mine.names.original == "other" and mine.names.said("edited") == "your edited model"
    assert_params_equal(s, before)


def test_a_reply_ends_the_way_its_own_model_ends_it(chat_store, save):  # noqa: F811
    first = watch(chat_store, "The cat").rungs[-1].original[0].token
    twin = build_chat_model(0)
    twin.generation_config.eos_token_id = first
    folder = save("other", twin)
    chat_store.set_second(examine(chat_store, str(folder)))
    last = watch(chat_store, "The cat").rungs[-1]
    assert last.original[0].word == lens.THE_END != last.edited[0].word and not last.differs


def test_parts_are_tested_on_both_models(pair):
    s, folder = pair
    steps = []
    both = measure(s, *TEACHER, progress=lambda done, total, text: steps.append((done, total, text)))
    assert steps == sorted(steps, key=lambda x: x[0]) and steps[-1][0] == steps[-1][1]
    assert any("Bringing in other" in text for _d, _t, text in steps)
    theirs = measure(alone(folder), *TEACHER)
    s.set_second(None)
    assert both.original == theirs.original and both.edited == measure(s, *TEACHER).original


def test_no_edits_are_needed_for_the_taste_test(save):  # noqa: F811
    s, other = (tiny("qwen2", max_position_embeddings=512) for _ in range(2))  # their replies can be told apart
    other.push({"op": "noise", "targets": [UP, UP.replace("up_", "down_")], "strength": 3.0, "seed": 3})
    folder = save("other", other.model)
    s.set_second(examine(s, str(folder)))
    test, theirs = run_blind_test(s, ASK, 1, reply_tokens=6), alone(folder)
    s.set_second(None)
    assert [r.original for r in test.rounds] == [write_reply(theirs, p, 6) for p in ASK]
    assert [r.edited for r in test.rounds] == [write_reply(s, p, 6) for p in ASK] != [r.original for r in test.rounds]
    with pytest.raises(AnalysisError, match="Compare with another model"):
        run_blind_test(s, ASK, 1)


def test_the_shorter_of_the_two_limits_counts(chat_store, save):  # noqa: F811
    folder = save("other")
    change_config(folder, max_position_embeddings=64)
    text = "The cat sat on the mat again. " * 4
    watch(chat_store, text)
    measure(chat_store, "Be kind.", text)
    chat_store.set_second(examine(chat_store, str(folder)))
    for go in (lambda: watch(chat_store, text), lambda: measure(chat_store, "Be kind.", text)):
        with pytest.raises(AnalysisError, match="too long"):
            go()


def test_the_other_tests_keep_to_the_models_own_original(pair):
    s, _folder = pair
    with_second = perplexity(s, ASK, original=True)
    s.set_second(None)
    assert with_second == perplexity(s, ASK, original=True)


@pytest.mark.parametrize("run", [lambda s, stop: watch(s, "The cat", cancel=stop),
                                 lambda s, stop: measure(s, *TEACHER, cancel=stop),
                                 lambda s, stop: run_blind_test(s, ASK, 1, reply_tokens=3, cancel=stop)])
def test_stopping_or_failing_half_way_leaves_no_trace(pair, monkeypatch, run):
    s, _folder = pair
    edit(s)
    before = snapshot(s)

    def stop():
        return s._swapped is not None

    try:
        found = run(s, stop)
        assert found.cancelled
    except Cancelled:
        pass
    assert_params_equal(s, before)
    s.second.files[0][0].unlink()
    with pytest.raises(AnalysisError, match="moved, deleted or changed"):
        run(s, None)
    assert s.busy_reason is None and s._swapped is None
    assert_params_equal(s, before)


# -------------------------------------------------------------------------------- words
def test_names(chat_store, save):  # noqa: F811
    assert names_of(chat_store) == Names()
    chat_store.model_id = "me/mine"
    folder = save("other")
    first = examine(chat_store, str(folder))
    chat_store.set_second(first)
    n = names_of(chat_store)
    assert (n.edited, n.original, n.start("edited"), n.said("original")) == ("mine", "other", "mine", "other")
    assert examine(chat_store, str(folder)).key == first.key  # the same choice again changes nothing
    edit(chat_store)
    n = names_of(chat_store)
    assert (n.edited, n.start("edited"), n.answer("original")) == (
        "mine, with your edits", "Your edited model", "other: the answer")
    chat_store.model_id = "else/other"
    n = names_of(chat_store)
    assert (n.original, n.said("original")) == ("other (second model)", "the second model")
    chat_store.model_id = "x" * 70
    chat_store.undo()
    chat_store.undo()
    assert len(names_of(chat_store).said("edited")) == 40


def rungs(*pairs):
    return [Rung(i, *([Guess(ord(w), w, 0.5)] if w else [] for w in pair)) for i, pair in enumerate(pairs)]


@pytest.mark.parametrize("found,text", [
    (lens.finding(LensResult("p", TEXT, rungs("aa", "bc"), BOTH)),
     "The two first part ways at layer 1. other's next word is “b”, your edited model's is “c”."),
    (lens.finding(LensResult("p", TEXT, rungs("aa", ("b", "")), BOTH)),
     "The two first part ways at layer 1. other's next word is “b”, and your edited model breaks down."),
    (influence.finding(InfluenceResult("Be kind. Say hi.", "Who?", "sentences",
                                       [Part("instructions", 0, 8, "Be kind."), Part("instructions", 9, 16, "Say hi.")],
                                       Side("a", drops=[3.0, 0.0]), Side("b", drops=[0.0, 3.0]), names=BOTH)),
     "other's answer depended most on “Be kind”. Your edited model's depended most on “Say hi”. The biggest difference "
     "is “Be kind”: 95% in other, 0% in your edited model."),
    (verdict(BlindTest(0, [Round("p", "a", "a", True)], names=BOTH)).text,
     "Both models wrote exactly the same replies. With these prompts nobody can tell your edited model from other."),
])
def test_findings_say_the_names(found, text):
    assert found == text


def test_the_report_names_both(pair, qapp):
    s, _folder = pair
    s.model_id = "me/mine"
    chat = {k: [{"role": "user", "content": "hi"}, {"role": "assistant", "content": k}] for k in ("edited", "original")}
    test = run_blind_test(s, ASK, 1, reply_tokens=4)
    results = {"lens": watch(s, "The cat"), "influence": measure(s, *TEACHER), "blind": test, "stale": ["lens"]}
    text = build_markdown(s, results, chat)
    for words in ("Compared with a second model: other",
                  f"**15 of {len(s.params)}** tensors different from the second model",
                  "How mine differs from other", "| After layer | other | mine |  |", "Chat with other",
                  "measured before the latest edits", "**other: the answer", "> **mine**"):
        assert words in text, words
    sizes = [float(line.split(" | ")[3].rstrip("%")) for line in text.splitlines() if ".weight | " in line]
    assert len(sizes) == 15 and sizes == sorted(sizes, reverse=True)
    assert "Edited model" not in text and "Original model" not in text
    s.set_second(None)
    text = build_markdown(s, results)
    assert "from another comparison than the rest" in text and "No number differs from the original" in text


# --------------------------------------------------------------------------- in the window
@pytest.fixture
def window(make_window, qtbot, tiny_model):  # noqa: F405
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    return w


def show(w, qtbot, view):
    w.center.show_view(view)
    qtbot.waitUntil(lambda: w.changes.changes.ready or bool(w.changes.changes.error))
    return view.sentence.text()


def test_what_changed_and_the_map_follow(window, qtbot, other_model):  # noqa: F405
    w = window
    count = f"15 of {len(w.store.params)} tensors"  # the others are the same in both
    w.center.show_view(w.changes)
    assert w.changes.empty.heading.text() == "Nothing has changed"
    compare(w, other_model)
    text = show(w, qtbot, w.changes)
    assert text.startswith(f"tiny-a differs from tiny-b in {count}")
    assert "higher than in tiny-b" in w.changes.legend.text()
    assert "differ from tiny-b" in w.changes.table.changes.headerData(1, Qt.Horizontal, Qt.ToolTipRole)
    qtbot.waitUntil(lambda: w.changes.places.ready)
    with qtbot.waitSignal(w.changes.go_to_cell):
        w.changes.picture.clicked.emit(0)
    assert show(w, qtbot, w.map).startswith(f"{count} differ from tiny-b")
    assert "Moved from tiny-b" in w.map.legend.accessibleName()
    assert "away from tiny-b" in w.map.chart.tooltip_text(0)
    w.apply_edit(fill(mlp(w)))
    assert "differ from" in show(w, qtbot, w.map)
    assert show(w, qtbot, w.changes).startswith("Your edited model differs from tiny-b")
    w.comparison.stop()
    assert show(w, qtbot, w.changes).startswith("You changed 1 of") and w.changes.table.changes.rowCount() == 1
    assert "Moved from the original" in (show(w, qtbot, w.map), w.map.legend.accessibleName())[1]


def test_the_same_model_twice_shows_no_difference(window, qtbot, tiny_model):  # noqa: F405
    compare(window, tiny_model)
    show(window, qtbot, window.changes)
    assert window.changes.empty.heading.text() == "No difference"
    assert show(window, qtbot, window.map) == "No difference: every number is the same as in the second model."


def test_files_that_are_gone_are_explained(window, qtbot, other_model):  # noqa: F405
    w = window
    compare(w, other_model)
    show(w, qtbot, w.changes)
    qtbot.waitUntil(lambda: w.changes.places.ready)
    file = w.store.second.files[0][0]
    file.rename(file.with_name("elsewhere"))
    w.changes.picture.clicked.emit(0)
    assert w.changes.picture.count() == 0
    w.apply_edit(fill(mlp(w)))
    show(w, qtbot, w.changes)
    text = w.changes.empty.text.text()
    assert "moved, deleted or changed" in text and "Error" not in text
    w.comparison.stop()
    assert show(w, qtbot, w.changes).startswith("You changed 1 of")


def run(qtbot, page):
    page.start_button.click()
    qtbot.waitUntil(lambda: page.job is None, timeout=20_000)


def test_results_notice_another_second_model(window, qtbot, other_model, tiny_model):  # noqa: F405
    w, page = window, window.experiments.pages["lens"]
    w.open_experiment("lens")
    run(qtbot, page)
    assert not page.is_stale and not page.result.compared
    compare(w, other_model)
    assert page.is_stale and page.stale.isVisible() and "compare it with tiny-b" in page.stale.text()
    page.again_button.click()
    assert page.info.text() == "tiny-b and tiny-a each read this once."
    run(qtbot, page)
    assert not page.is_stale and page.result.compared and page.ladder._sides[0] == ("original", "tiny-b")
    compare(w, other_model)
    assert not page.is_stale  # the same one again
    w.comparison.stop()
    assert page.is_stale and page.stale.text().endswith("compare it with the original.")
    assert page.ladder._sides[0] == ("original", "tiny-b")  # that is still what it shows


def test_the_taste_test_asks_about_the_open_model(window, qtbot, other_model):  # noqa: F405
    w, page = window, window.experiments.pages["blind"]
    w.open_experiment("blind")
    assert not page.start_button.isEnabled()
    compare(w, other_model)
    assert page.start_button.isEnabled() and page.lead.text().startswith("tiny-a and tiny-b answer")
    run(qtbot, page)
    page.result.rounds = [Round("p", "a", "b", True), Round("q", "a", "b", False)]  # else their replies may be the same
    page.show_result()
    assert page.question.text() == "Which reply is from tiny-a?"
    assert page.guesses["first"].text() == "Reply A"
    while not page.finished:
        page.guesses["first"].click()
    titles = {card.title.text().split(" · ")[1] for card in (page.rounds[0][3].first, page.rounds[0][3].second)}
    assert titles == {"tiny-a", "tiny-b"}


def test_tests_of_one_model_say_that_the_other_plays_no_part(window, other_model):  # noqa: F405
    pages = window.experiments.pages
    assert "no part" not in pages["layers"].info.text()
    compare(window, other_model)
    window.open_experiment("layers")
    for key in ("layers", "sweep"):
        window.open_experiment(key)
        assert "tiny-b plays no part in this test" in pages[key].info.text()


def test_words_mattered_names_both(window, qtbot, other_model):  # noqa: F405
    page = window.experiments.pages["influence"]
    window.open_experiment("influence")
    compare(window, other_model)
    page.instructions.setPlainText("Be kind. Say hi.")
    page.question.setPlainText("Who?")
    assert "tiny-b and tiny-a are each tested on their own answer." in page.info.text()
    run(qtbot, page)
    assert page.replies.first.title.text().startswith("tiny-b: the answer")
    assert page.replies.second.title.text().startswith("tiny-a: the answer")


def test_a_report_without_the_second_models_files(window, qtbot, other_model, monkeypatch, tmp_path):  # noqa: F405
    from PySide6.QtWidgets import QFileDialog

    view, target = window.experiments, tmp_path / "r.md"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a: (str(target), "")))
    compare(window, other_model)
    view.save_report()
    qtbot.waitUntil(lambda: view.job is None, timeout=20_000)
    assert "Compared with a second model: tiny" in target.read_text(encoding="utf-8")
    target.unlink()
    window.store.second.files[0][0].unlink()
    view.save_report()
    qtbot.waitUntil(lambda: view.job is None, timeout=20_000)
    assert "moved, deleted or changed" in view.report_card.status.text() and not target.exists()
