# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The page "Model health check", and what happens when a broken model is opened."""
import math

import pytest
import torch
from PySide6.QtWidgets import QFileDialog
from safetensors.torch import load_file, save_file
from test_health import UP, numbers, save, trained  # noqa: F401 - a fixture
from test_scoring import tiny
from window_helpers import *  # noqa: F403

from weightpad import health_view, models, theme
from weightpad.health_view import HealthPage
from weightpad.model_store import ModelStore
from weightpad.models import LocalModel


@pytest.fixture
def make(qtbot):
    def _make(store):
        p = HealthPage(store)
        qtbot.addWidget(p)
        p.resize(700, 700)
        p.show()
        return p

    return _make


def run(qtbot, page):
    page.start_button.click()
    qtbot.waitUntil(lambda: page.job is None, timeout=20_000)


def test_the_open_model(make, qtbot):
    store = tiny("qwen2")
    page = make(store)
    assert "qwen2" in page.subject.text() and page.base.text() == "Don't compare"
    run(qtbot, page)
    assert page.state == "results" and "looks healthy" in page.finding.text() and page.finding.text() in page.status()
    assert not page.chart_card.isVisible() and not page.open_button.isVisible() and not page.list.isVisible()
    store.push({"op": "fill", "targets": [UP], "value": 0.0})
    page.refresh()
    assert page.stale.isVisible()
    page.again_button.click()
    run(qtbot, page)
    assert "Something is odd" in page.finding.text() and "nothing but zeros" in page.list.text()
    with qtbot.waitSignal(page.open_tensor) as got:
        page.open_button.click()
    assert got.args[0] == UP
    before = page.picture.pixmap().toImage()
    theme.bus.changed.emit("light")
    assert not before.isNull() and not page.picture.pixmap().isNull()


def test_a_model_that_is_not_open(make, qtbot, save, monkeypatch):  # noqa: F811
    old = numbers()
    new = trained(old)
    new[UP][0, 0] = math.nan
    new, old = save("new", new), save("old", old)
    page = make(ModelStore())
    page.set_locked("Load a model first")  # what the window says to every page
    assert "No model is open" in page.info.text() and not page.start_button.isEnabled()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *_a: new)
    page.subject.folder.click()
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *_a: (old + "/model.safetensors", ""))
    page.base.file.click()
    assert page.subject.value() == new and page.start_button.isEnabled() and "how far" in page.info.text()
    run(qtbot, page)
    assert "This model is broken" in page.finding.text() and "Layer 1" in page.list.text()
    assert page.chart_card.isVisible() and page.chart.values[1] is None
    assert page.chart.values[0] == pytest.approx(2, 0.1)
    assert not page.open_button.isVisible() and not page.chart.click_hint and not page.is_stale
    page.chart.clicked.emit(0)  # there is no table to go to
    assert "compared with model.safetensors" in page.summary.text()
    page.again_button.click()
    page.base.choose(new)
    page.start()
    assert "same model twice" in page.notice.text() and page.job is None
    page.subject.choose(None)
    page.subject.choose(old + "/gone")
    run(qtbot, page)
    assert "isn't there any more" in page.notice.text()


def test_the_list_of_models(make, monkeypatch):
    here = [LocalModel("maker/a", "a", "Downloaded", 1),
            LocalModel("maker/b", "b", "Downloaded", 1, state="unfinished"),
            LocalModel("maker/c/c.gguf", "c", "Downloaded", 1)]
    asked = []
    monkeypatch.setattr(models, "downloaded_models", lambda: asked.append(1) or list(here))
    store = tiny("qwen2")
    page = make(store)
    assert [page.base.list.itemData(i) for i in range(page.base.list.count())] == [None, "maker/a"]
    page.base.choose("maker/a")
    page.subject.choose("/some/folder")
    page.hide()
    here.append(LocalModel("maker/d", "d", "Downloaded", 1))
    with store.acquire("save", "The model is being saved"):
        page.show()
        page.set_locked("The model is being saved")
        assert len(asked) == 1 and not page.start_button.isEnabled()
    page.set_locked(None)
    assert len(asked) == 2 and page.base.value() == "maker/a" and page.subject.value() == "/some/folder"
    assert page.base.list.findData("maker/d") > 0
    del here[0]
    page.hide()
    page.show()
    assert page.base.value() is None  # it was removed


def test_table_text():
    t = health_view.TableCheck("t", [2, 3], 6, nan=6)
    assert health_view.table_text(t) == "all 6 numbers broken (NaN)"


# ----------------------------------------------------------------------- opening a broken model
def damage(folder, everything=True):
    file = f"{folder}/model.safetensors"
    tables = load_file(file)
    for name, t in tables.items():
        if everything or name == UP:
            t.view(-1)[slice(None) if everything else 0] = math.nan
    save_file(tables, file, {"format": "pt"})


def test_a_broken_model_says_so_when_it_is_opened(make_window, qtbot, env, tiny_model, other_model, monkeypatch):
    damage(tiny_model)
    w = make_window()
    monkeypatch.setattr(type(w), "show_problem", lambda _w, *a: env.errors.append(a) or True)
    open_and_wait(w, qtbot, tiny_model)  # noqa: F405
    qtbot.waitUntil(lambda: bool(env.errors), timeout=5000)
    title, text, action = env.errors[0]
    assert title == "This model is broken" and "Every one of its" in text and "Nothing you did caused this" in text
    page = w.experiments.pages["health"]
    assert action == "Show the health check" and w.experiments.stack.currentWidget() is page
    qtbot.waitUntil(lambda: page.job is None and page.result is not None, timeout=20_000)
    assert page.result.verdict == "broken" and w.models.broken

    w.chat.temp.setValue(0.7)
    w.chat.input.setText("Hello")
    w.chat.send()
    qtbot.waitUntil(lambda: not w.chat.busy(), timeout=20_000)
    said = w.chat.panes["edited"].toPlainText() + w.statusBar().currentMessage()
    assert "Undo" not in said and "own numbers are broken" in said

    open_and_wait(w, qtbot, other_model)  # noqa: F405
    qtbot.wait(50)
    assert len(env.errors) == 1 and not w.models.broken


def test_a_single_broken_number_is_enough(make_window, qtbot, env, tiny_model, monkeypatch):  # noqa: F405, F811
    damage(tiny_model, everything=False)
    w = make_window()
    monkeypatch.setattr(type(w), "show_problem", lambda _w, *a: env.errors.append(a))
    open_and_wait(w, qtbot, tiny_model)  # noqa: F405
    qtbot.waitUntil(lambda: bool(env.errors), timeout=5000)
    assert "1 of its" in env.errors[0][1] and torch.isnan(w.store.params[UP]).sum() == 1
