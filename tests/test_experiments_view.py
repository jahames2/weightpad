# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The Experiments tab with tiny models that are really scored."""
import math

import pytest
from conftest import real_fonts
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox
from test_scoring import tiny
from test_sweep import DOWN, UP, assert_same, state

from weightpad import blind_view, experiment_page, layers_view, models, sweep_view, theme
from weightpad.blind_test import FIRST, SECOND
from weightpad.edits import EditError
from weightpad.experiment_page import breakable, duration_text, fingerprint
from weightpad.experiments_view import ExperimentsView
from weightpad.scoring import AnalysisError
from weightpad.sweep import DEFAULT_VALUES, at_strength, write_reply
from weightpad.sweep_view import parse_values

EDIT = {"op": "noise", "targets": [UP, DOWN], "strength": 3.0, "seed": 3}


@pytest.fixture(autouse=True)
def enough_memory(monkeypatch):
    monkeypatch.setattr(models, "meminfo", lambda: (16 << 30, 8 << 30))  # not whatever this computer has free now


@pytest.fixture
def edited():
    s = tiny("qwen2", max_position_embeddings=512)  # unlike chat_store's, its replies differ after an edit
    s.push(EDIT)
    s.push({"op": "fill", "targets": [UP], "value": 0.25})
    s.undo()
    return s


@pytest.fixture
def make(qtbot):
    def _make(store, **kw):
        view = ExperimentsView(store, **kw)
        qtbot.addWidget(view)
        view.resize(700, 800)
        view.show()
        view.refresh()
        view.set_locked(None if store.loaded else "Load a model first")
        return view

    return _make


@pytest.fixture
def view(make, edited):
    return make(edited)


def ended(page):
    return lambda: page.job is None


def run(qtbot, page):
    page.start_button.click()
    assert page.state == "timing" and page.job
    qtbot.waitUntil(ended(page), timeout=20_000)


def quick(view):
    """The sweep page with settings that take no time."""
    page = view.pages["sweep"]
    view.open_experiment("sweep")
    page.values.setText("0, 50, 90")
    return page


# -------------------------------------------------------------------------- words
def test_durations():
    assert [duration_text(s) for s in (0, 7, 21, 54, 58, 100, 3000, 3600, 7500)] == [
        "a few seconds", "a few seconds", "about 20 seconds", "about 55 seconds", "about 1 minute", "about 2 minutes",
        "about 50 minutes", "about 1 hour", "about 2 hours 5 minutes"]


def test_strengths_as_typed():
    assert parse_values("prune", "50 %, 7;0 7") == [0.0, 0.07, 0.5]
    assert parse_values("scale", "−1, 2, -0") == [-1.0, 0.0, 2.0]
    for op, values in DEFAULT_VALUES.items():
        assert parse_values(op, sweep_view.values_text(op, values)) == values
    for op, text, words in [("prune", "101", "between 0 and 100"), ("prune", "abc", "isn't a number"),
                            ("noise", "-1", "between 0"), ("scale", "1e9", "between"), ("scale", "nan", "isn't a"),
                            ("prune", " , ", "at least one"), ("noise", " ".join(map(str, range(31))), "at most 30")]:
        with pytest.raises(AnalysisError, match=words):
            parse_values(op, text)


def test_a_fingerprint_ignores_names_and_edits_that_are_off(chat_store):
    empty = fingerprint(chat_store)
    chat_store.push({**EDIT, "off": True})
    assert fingerprint(chat_store) == empty
    chat_store.set_edits([EDIT])
    one = fingerprint(chat_store)
    chat_store.set_edits([{**EDIT, "label": "x"}])
    assert fingerprint(chat_store) == one != empty


# -------------------------------------------------------------------------- moving around
def test_landing_page(view, qtbot):
    assert view.stack.currentIndex() == 0
    qtbot.mouseClick(view.cards["layers"], Qt.LeftButton)
    assert view.stack.currentWidget() is view.pages["layers"]
    view.pages["layers"].back_button.click()
    assert view.stack.currentIndex() == 0


def test_without_a_model(make):
    from weightpad.model_store import ModelStore

    view = make(ModelStore())
    assert "Open a model first" in view.lead.text() and not view.report_card.button.isEnabled()
    assert "No model is open" in view.pages.pop("health").info.text()  # it can check one that isn't open
    for page in view.pages.values():
        assert not page.start_button.isEnabled() and "Open a model first" in page.info.text()


def test_models_that_cannot_be_measured_say_why(make, store):
    view = make(store)
    assert view.pages.pop("health").start_button.isEnabled()  # it only looks at the numbers
    for page in view.pages.values():
        assert "tokenizer" in page.info.text() and not page.start_button.isEnabled()
    view = make(tiny("gemma2"))
    assert "can't skip layers" in view.pages["layers"].info.text()
    assert "layer by layer" in view.pages["lens"].info.text() and not view.pages["lens"].start_button.isEnabled()
    assert view.pages["sweep"].start_button.isEnabled()


def test_locked_while_something_else_runs(view, edited):
    page = quick(view)
    view.set_locked("A reply is being written…")
    assert not page.start_button.isEnabled() and page.info.text() == "A reply is being written…"
    view.set_locked(None)
    with edited.acquire("chat", "A reply is being written…"):  # the lock has the last word
        page.start()
    assert "Try again when" in page.notice.text() and page.state == "setup" and page.job is None


# -------------------------------------------------------------------------- how much can it take
def test_sweep(view, edited, qtbot):
    page, before = quick(view), state(edited)
    page.start_button.click()
    qtbot.waitUntil(lambda: page.state == "running", timeout=20_000)
    assert view.cards["sweep"].status.text() == "Running…" and not page.setup.isVisible()
    qtbot.waitUntil(ended(page), timeout=20_000)
    assert page.state == "results" and page.notice.isHidden()
    assert_same(edited, before)
    assert page.chart.xs == [0.0, 0.5, 0.9] and page.finding.text() and page.stale.isHidden()
    page.chart.clicked.emit(1)
    with edited.original_weights():
        original = write_reply(edited, sweep_view.SAMPLE_PROMPT, 40)
    assert page.result.original_replies == [original] != page.result.baseline.replies
    assert page.replies.first.title.text() == "Original model" and page.replies.second.title.text() == "At 50%"
    said = page.result.points[1].replies[0]
    assert page.replies.second.body.text() == (breakable(said) or "The model wrote nothing.")
    assert page.replies.second.body.textFormat() == Qt.PlainText

    with qtbot.waitSignal(view.edit_requested) as got:
        page.use.click()
    edit = got.args[0]
    assert edit["fraction"] == 0.5 and edit["label"] == "deleted smallest 50% — whole model"
    assert not any("norm" in n for n in edit["targets"])
    edited.push(edit)  # an ordinary edit
    view.refresh()
    assert page.stale.isVisible() and view.results()["stale"] == ["sweep"]
    edited.undo()
    view.refresh()
    assert page.stale.isHidden()  # the same edits as during the run
    page.chart.clicked.emit(0)
    assert not page.use.isEnabled() and "changes nothing" in page.use.toolTip()


@pytest.mark.parametrize("scope,targets", [("layer", ".layers.1."), ("part", ".mlp.down_proj."), ("tensor", UP)])
def test_where(view, edited, scope, targets):
    page = quick(view)
    page.scope.choose(scope)
    if scope == "tensor":
        assert "Open a tensor" in page.info.text()
        page.start()
        assert "Open a tensor" in page.notice.text() and page.job is None
        view.set_tensor(UP)
    page.layer.setValue(1)
    page.part.setCurrentText("Feed-forward output")
    chosen = page.prepare().edit["targets"]
    assert chosen and all(targets in n for n in chosen)
    assert len(chosen) == {"layer": sum(".layers.1." in n and "norm" not in n for n in edited.names()),
                           "part": 3, "tensor": 1}[scope]


def test_each_action_remembers_its_strengths(view, qtbot):
    page = quick(view)
    page.values.clear()
    qtbot.keyClicks(page.values, "3, 4")
    page.action.choose("scale")
    assert page.values.text().startswith("0, 0.25") and page.prepare().edit["factor"] == 3
    page.action.choose("prune")
    assert page.values.text() == "3, 4"
    page.reset.click()
    assert page.values.text().startswith("0, 10")
    page.values.setText("ten")
    page.start()
    assert "isn't a number" in page.notice.text() and page.job is None


def test_stop_keeps_finished_points(view, edited, qtbot):
    page, before = quick(view), state(edited)
    real = page.on_live

    def stop_after_two(item):
        real(item)
        if len(page.chart.xs) == 2:
            page.stop_button.click()

    page.on_live = stop_after_two
    page.values.setText(", ".join(map(str, range(1, 31))))
    run(qtbot, page)
    assert page.state == "results" and 2 <= len(page.result.points) < 30 and page.result.cancelled
    assert page.finding.text().startswith("Stopped after") and len(page.chart.xs) == len(page.result.points)
    assert_same(edited, before)
    assert edited.busy_kind is None


@pytest.mark.parametrize("key", ["checks", "sweep", "layers", "lens", "influence", "blind", "share"])
def test_stop_while_timing(view, edited, qtbot, key):
    page, before = view.pages[key], state(edited)
    page.start_button.click()
    page.stop_button.click()
    qtbot.waitUntil(ended(page), timeout=20_000)
    assert page.state == "setup" and page.result is None and page.start_button.isEnabled()
    assert_same(edited, before)


@pytest.mark.parametrize("key", ["checks", "sweep", "layers", "lens", "influence", "blind", "share"])
def test_stop_during_the_last_step_of_the_timing(view, edited, qtbot, monkeypatch, key):
    page, before, ran = view.pages[key], state(edited), []
    monkeypatch.setattr(page, "estimate", lambda job, _s: job.cancel() or 1.0)  # Stop, and then it still finishes
    monkeypatch.setattr(page, "run", lambda *_a: ran.append(1))
    page.start_button.click()
    qtbot.waitUntil(ended(page), timeout=20_000)
    assert not ran and page.state == "setup" and page.start_button.isEnabled() and page.notice.isHidden()
    assert_same(edited, before)


def test_stop_before_the_first_point(view, edited, qtbot, monkeypatch):
    page, before = quick(view), state(edited)
    monkeypatch.setattr(sweep_view, "estimate_seconds", lambda *a, **k: 1.0)
    real = sweep_view.sweep

    def stopped(*a, **k):
        page.job.cancel()
        return real(*a, **k)

    monkeypatch.setattr(sweep_view, "sweep", stopped)
    run(qtbot, page)
    assert page.state == "setup" and page.result is None and page.notice.isHidden()
    assert_same(edited, before)


@pytest.mark.parametrize("yes", [True, False])
def test_a_long_run_asks_first(view, qtbot, monkeypatch, yes):
    page = quick(view)
    monkeypatch.setattr(sweep_view, "estimate_seconds", lambda *a, **k: 400.0)
    run(qtbot, page)
    assert page.state == "confirm" and "about 7 minutes" in page.strip_text.text() and page.store.busy_kind is None
    if not yes:
        page.stop_button.click()
        assert page.state == "setup" and page.result is None
        return
    page.confirm_button.click()
    qtbot.waitUntil(ended(page), timeout=20_000)
    assert page.state == "results"


@pytest.mark.parametrize("error,words", [
    (RuntimeError("boom"), "unexpected"), (MemoryError(), "free memory"),
    (RuntimeError("can't allocate memory"), "free memory"), (EditError("Close other programs."), "Close other")])
def test_failure(view, edited, qtbot, monkeypatch, error, words):
    page, before = quick(view), state(edited)

    def fail(*_a, **_k):
        raise error

    monkeypatch.setattr(sweep_view, "sweep", fail)
    run(qtbot, page)
    assert words in page.notice.text() and page.state == "setup" and page.start_button.isEnabled()
    assert_same(edited, before)
    monkeypatch.undo()
    run(qtbot, page)
    assert page.state == "results" and page.notice.isHidden()


def test_a_failure_halfway_keeps_finished_points(view, edited, qtbot, monkeypatch):
    page, before, real = quick(view), state(edited), sweep_view.sweep

    def fail_late(*a, on_point, **k):
        def tell(point):
            on_point(point)
            if point.value == 0.5:
                raise RuntimeError("boom")

        return real(*a, on_point=tell, **k)

    monkeypatch.setattr(sweep_view, "sweep", fail_late)
    run(qtbot, page)
    assert "boom" in page.notice.text() and page.state == "results" and page.chart.xs == [0.0, 0.5]
    assert_same(edited, before)


def test_edits_that_could_not_be_put_back_are_announced(view, edited, qtbot, monkeypatch):
    page = quick(view)

    def lose(*_a, **_k):
        edited.edits.pop()
        raise EditError("Choose Undo: that brings them back.")

    monkeypatch.setattr(sweep_view, "sweep", lose)
    with qtbot.waitSignal(view.edits_replaced, timeout=20_000):
        page.start_button.click()
    assert "Choose Undo" in page.notice.text()


def test_another_model_clears_the_results(view, edited, qtbot):
    from conftest import build_chat_model, build_tokenizer

    page = quick(view)
    run(qtbot, page)
    page.again_button.click()
    assert page.last_button.isVisible()
    page.last_button.click()
    assert page.state == "results" and page.chart.xs
    edited.attach(build_chat_model(1), build_tokenizer(), "other")
    view.refresh()
    assert page.state == "setup" and page.result is None and view.results() == {"stale": []}
    edited.unload()
    view.refresh()
    assert not page.start_button.isEnabled()


def test_a_broken_model_gets_a_reason(make, chat_store, qtbot):
    chat_store.push({"op": "fill", "targets": ["model.norm.weight"], "value": 3e38})
    view = make(chat_store)
    for key in ("sweep", "layers"):
        run(qtbot, view.pages[key])
        assert "already broken" in view.pages[key].notice.text()


# -------------------------------------------------------------------------- layers
def test_layers(view, edited, qtbot):
    page, before, scores = view.pages["layers"], state(edited), []
    view.scores_changed.connect(scores.append)
    view.open_experiment("layers")
    run(qtbot, page)
    assert_same(edited, before)
    assert page.state == "results" and "matters most" in page.finding.text()
    assert scores[-1] == {x.layer: x.rise for x in page.result.layers} and set(scores[-1]) == {0, 1, 2}
    with qtbot.waitSignal(view.open_tensor) as got:
        page.chart.clicked.emit(1)
    assert ".layers.1." in got.args[0] and "Without layer 1" in page.layer_text.text()
    with qtbot.waitSignal(view.edit_requested) as got:
        page.skip.click()
    assert got.args[0]["label"] == "skipped layer 1" and got.args[0]["value"] == 0.0
    edited.push(got.args[0])
    edited.unload()
    view.refresh()
    assert scores[-1] == {}


def test_layers_not_tested_yet_are_not_called_harmless(view):
    from weightpad.importance import ImportanceResult

    page = view.pages["layers"]
    layers_view.fill_layers_chart(page.chart, ImportanceResult(), 2)
    assert "not tested yet" in page.chart.tooltip_text(0)
    page.chart.clicked.emit(0)
    assert page.chosen is None
    assert layers_view._value_text(0.0) == "just as sure as before"


def test_stopping_the_layers(view, edited, qtbot, monkeypatch):
    page, before = view.pages["layers"], state(edited)
    real = layers_view.layer_importance

    def stop_early(*a, on_layer, **k):
        def tell(layer):
            on_layer(layer)
            page.job.cancel()

        return real(*a, on_layer=tell, **k)

    monkeypatch.setattr(layers_view, "layer_importance", stop_early)
    run(qtbot, page)
    assert page.state == "results" and page.finding.text() == "Stopped after 1 of 3 layers."
    assert_same(edited, before)


# -------------------------------------------------------------------------- blind taste test
def test_blind_needs_an_edit(make, chat_store):
    view = make(chat_store)
    page = view.pages["blind"]
    assert "Change some numbers first" in page.info.text() and not page.start_button.isEnabled()
    chat_store.push(EDIT)
    page.refresh()
    assert page.start_button.isEnabled()


def test_blind(view, edited, qtbot):
    page, before = view.pages["blind"], state(edited)
    view.open_experiment("blind")
    page.prompts.setPlainText("Hi\nWhy?\nTell me more")
    run(qtbot, page)
    assert_same(edited, before)
    assert page.state == "results" and not page.finished and "blind" not in view.results()
    assert "Your turn" in view.cards["blind"].status.text()
    shown = [page.pair.first.title.text(), page.pair.second.title.text()]
    assert shown == ["Reply A", "Reply B"] and page.outcome.isHidden()
    while page.current:
        page.guesses[FIRST if page.current.edited_first else SECOND].click()
    rounds = page.result.to_play()
    assert page.finished and page.verdict_title.text() == f"{len(rounds)} of {len(rounds)} right"
    assert view.results()["blind"] is page.result and page.play.isHidden()


def test_blind_checks_the_prompts(view):
    page = view.pages["blind"]
    page.prompts.setPlainText("one")
    assert "3 to 5" in page.info.text()
    page.start()
    assert "3 to 5" in page.notice.text() and page.job is None


def test_blind_stopped(view, edited, qtbot, monkeypatch):
    page, before, real = view.pages["blind"], state(edited), blind_view.run_blind_test

    def stop_early(*a, progress, **k):
        def tell(done, total, text):
            progress(done, total, text)
            if done == 6:
                page.job.cancel()

        return real(*a, progress=tell, **k)

    monkeypatch.setattr(blind_view, "run_blind_test", stop_early)
    run(qtbot, page)
    assert page.result.cancelled and len(page.result.rounds) == 1 and page.state == "results"
    assert_same(edited, before)


# -------------------------------------------------------------------------- report and theme
@pytest.fixture
def choose(monkeypatch):
    def _choose(path, chosen="Web page (*.html)"):
        monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(path), chosen)))

    return _choose


def test_saving_a_report(make, edited, qtbot, tmp_path, choose, monkeypatch):
    chat = {"edited": [{"role": "user", "content": "a secret"}], "original": []}
    view = make(edited, chat=lambda: chat)
    run(qtbot, quick(view))
    view.show_landing()
    choose(tmp_path / "mine")
    view.report_card.button.click()
    qtbot.waitUntil(lambda: view.job is None, timeout=20_000)
    text = (tmp_path / "mine.html").read_text()
    assert "How much can it take?" in text and "a secret" not in text
    assert view.report_card.status.text() == "Saved as “mine.html”."

    view.with_chat.setChecked(True)
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    view.save_report()  # "mine" would replace mine.html, and the file window didn't ask about that
    assert view.job is None and (tmp_path / "mine.html").read_text() == text
    choose(tmp_path / "notes", "Markdown text (*.md)")
    view.save_report()
    qtbot.waitUntil(lambda: view.job is None, timeout=20_000)
    assert "a secret" in (tmp_path / "notes.md").read_text()

    choose(tmp_path / "missing" / "x.html")
    view.save_report()
    qtbot.waitUntil(lambda: view.job is None, timeout=20_000)
    assert "Couldn't save" in view.report_card.status.text()


@real_fonts
def test_theme_and_big_text(view, qtbot):
    page = quick(view)
    run(qtbot, page)
    theme.bus.changed.emit("light")
    font = view.font()
    font.setPointSizeF(font.pointSizeF() * 1.5)
    view.setFont(font)
    view.resize(420, 700)
    for key in view.pages:
        view.open_experiment(key)
        qtbot.wait(20)
        scroll = view.pages[key].scroll
        assert scroll.widget().width() <= scroll.viewport().width(), key  # nothing is cut off at the side


def test_time_left(view):
    page = view.pages["sweep"]
    page.state, page._expected, page._started = "running", 100.0, experiment_page.time.monotonic() - 30
    page.job = type("J", (), {"cancelled": False})()
    page._on_progress(5, 100, "x")
    assert page.strip_text.text() == "x · about 2 minutes left"  # too early to go by what was measured
    page._on_progress(50, 100, "x")
    assert page.strip_text.text() == "x · about 30 seconds left"
    page._on_progress(100, 100, "")
    assert page.strip_text.text() == "Finishing"
    page.job = None


def test_use_gives_the_numbers_that_were_tested(view, edited, qtbot):
    from weightpad.scoring import perplexity

    page = quick(view)
    page.action.choose("noise")
    page.values.setText("0.5")
    run(qtbot, page)
    with qtbot.waitSignal(view.edit_requested) as got:
        page.use.click()
    edited.push(got.args[0])
    assert perplexity(edited).loss == page.result.points[0].score.loss
    assert {k: v for k, v in got.args[0].items() if k != "label"} == at_strength(page.result.edit, 0.5)
    assert math.isfinite(page.result.points[0].score.loss)
