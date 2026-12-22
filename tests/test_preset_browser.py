# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import json

import pytest
from PySide6.QtCore import QEvent, Qt
from PySide6.QtGui import QFont, QKeyEvent
from PySide6.QtTest import QTest

from weightpad import preset_browser, preset_io, theme
from weightpad.preset_browser import ENTRY_ROLE, EXAMPLES, YOURS, PresetBrowser, find_presets

EDIT = {"op": "scale", "targets": ["model.layers.0.mlp.up_proj.weight"], "factor": 2.0}


@pytest.fixture
def folders(tmp_path, monkeypatch):
    """Empty folders for the examples and the user's presets."""
    monkeypatch.setattr(preset_io, "EXAMPLES_DIR", tmp_path / "examples")
    (tmp_path / "examples").mkdir()
    return tmp_path / "examples", preset_io.user_preset_dir()


@pytest.fixture
def browse(qapp, store):
    """Opens the window; `chosen` collects what it asks for."""
    theme.apply(qapp, "dark")

    def _open(current="tiny"):
        store.model_id = current
        w = PresetBrowser(store)
        w.chosen = []
        w.preset_chosen.connect(lambda path, sure: w.chosen.append((path, sure)))
        w.show()
        return w

    return _open


def put(folder, file, model="tiny", edits=(EDIT,), **more):
    path = folder / f"{file}.json"
    path.write_text(json.dumps({"weightpad_preset": 1, "model": model, "edits": list(edits), **more}))
    return path


def names(w):
    return [e.name for e in w.shown()]


def select(w, name):
    for i in range(w.list.count()):
        e = w.list.item(i).data(ENTRY_ROLE)
        if e and e.name == name:
            w.list.setCurrentRow(i)
            return e
    raise AssertionError(f"{name} isn't listed")


def test_examples_come_first_and_everything_is_found_by_words(folders, browse):
    examples, mine = folders
    put(examples, "02", name="Second", description="Damps the MLPs")
    put(examples, "01", name="First", model="org/Other")
    put(mine, "zebra")
    put(mine, "b", name="Apple")
    w = browse()
    assert names(w) == ["First", "Second", "Apple", "zebra"]
    assert [e.group for e in w.shown()] == [EXAMPLES, EXAMPLES, YOURS, YOURS]
    w.search.setText("mlps DAMPS")
    assert names(w) == ["Second"]
    w.search.setText("other")
    assert names(w) == ["First"]
    w.search.clear()
    w.source.setCurrentIndex(w.source.findData(YOURS))
    assert names(w) == ["Apple", "zebra"]


def test_model_filter_offers_the_open_model_first(folders, browse):
    put(folders[0], "1", name="A", model="org/Aaa")
    put(folders[0], "2", name="B", model="Qwen/Qwen2.5-0.5B-Instruct")
    w = browse("Qwen/Qwen2.5-0.5B-Instruct")
    texts = [w.model_filter.itemText(i) for i in range(w.model_filter.count())]
    assert texts == ["All models", "Qwen2.5 0.5B (open now)", "Aaa"]
    w.model_filter.setCurrentIndex(2)
    assert names(w) == ["A"]
    w.reload()
    assert names(w) == ["A"]  # the choice survives


def test_apply_closes_and_only_says_which_preset(folders, browse, store):
    path = put(folders[0], "1", name="A")
    w = browse()
    assert w.apply.text() == "Apply" and not w.details.fits.isHidden()
    w.apply.click()
    assert w.chosen == [(str(path), False)] and not w.isVisible()
    assert store.edits == []


def test_a_preset_for_another_model_says_so(folders, browse):
    path = put(folders[0], "1", name="A", model="HuggingFaceTB/SmolLM2-135M-Instruct")
    w = browse()
    assert w.apply.text() == "Open model and apply" and w.details.fits.isHidden()
    assert "SmolLM2 135M" in w.note.text()
    w.list.itemDoubleClicked.emit(w.list.currentItem())
    assert w.chosen == [(str(path), True)]  # the button has asked already


def test_a_preset_without_a_model_needs_an_open_one(folders, browse, store):
    put(folders[1], "1", model=None)
    w = browse()
    assert w.apply.isEnabled() and w.details.fits.isHidden() and w.details.model.text() == "Any model"
    store.unload()
    w = browse(None)
    assert not w.apply.isEnabled() and w.note.text() == "Open a model first."


def test_nothing_can_be_applied_while_the_model_is_busy(folders, browse, store):
    put(folders[0], "1")
    w = browse()
    with store.acquire("chat", "The model is writing an answer."):
        assert not w.apply.isEnabled() and w.note.text() == "The model is writing an answer."
        w.choose()
    assert w.apply.isEnabled() and w.chosen == []


def test_says_that_edits_are_replaced(folders, browse, store):
    put(folders[0], "1")
    store.push(EDIT)
    assert "Undo" in browse().note.text()


def test_unreadable_files_are_listed_last_and_explained(folders, browse):
    (folders[1] / "a-broken.json").write_text("{not json")
    put(folders[1], "too-new", weightpad_preset=99)
    put(folders[1], "good", name="Z good")
    (folders[1] / "folder.json").mkdir()
    w = browse()
    assert names(w) == ["Z good", "a-broken.json", "too-new.json"]
    select(w, "a-broken.json")
    assert not w.apply.isEnabled() and "not a WeightPad preset" in w.details.description.text().replace("\u200b", "")
    assert w.details.effect.isHidden() and w.details.edits.isHidden() and not w.folder.isHidden()
    w.choose()
    assert w.chosen == []


def test_no_presets_at_all(folders, browse):
    w = browse()
    assert w.left.currentWidget() is w.empty and w.empty_title.text() == "No presets yet"
    assert not w.apply.isEnabled() and w.clear.isHidden() and w.folder.isHidden()


def test_the_user_folder_is_not_created_by_looking(browse, tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "new"))
    browse()
    assert not (tmp_path / "new").exists()


def test_empty_results_offer_a_way_back(folders, browse):
    put(folders[0], "1", name="A")
    w = browse()
    w.source.setCurrentIndex(w.source.findData(YOURS))
    assert w.empty_title.text() == "No presets of your own yet"
    w.search.setText("nothing like this")
    w.source.setCurrentIndex(0)
    assert w.empty_title.text() == "No preset matches" and not w.apply.isEnabled()
    w.clear.click()
    assert names(w) == ["A"] and w.apply.isEnabled()


@pytest.mark.parametrize("times, level, words", [
    (1.0, 1, "just as sure"), (0.97, 1, "3% less"), (1.2, 2, "20% more"), (0.6, 3, "40% less"), (1.9, 3, "90% more"),
    (4, 4, "4.0 times"), (1e5, 5, "1,000 times"), (None, 5, "breaks down")])
def test_measured_change(folders, browse, times, level, words):
    put(folders[0], "1", measured={"times_as_confused": times})
    w = browse()
    e = w.current()
    assert e.level == level and w.details.meter.level == level
    assert w.details.level.text() == preset_browser.LEVELS[level - 1][1] and words in w.details.score.text()


@pytest.mark.parametrize("measured", [None, 3, [], {}, {"times_as_confused": "2"}, {"times_as_confused": 0},
                                      {"times_as_confused": -1}, {"times_as_confused": True},
                                      {"times_as_confused": 10**400}])
def test_odd_measurements_count_as_not_measured(folders, browse, measured):
    put(folders[1], "1", measured=measured)
    w = browse()
    assert w.current().level is None and w.details.level.text() == "Not measured"


def test_example_answer(folders, browse):
    put(folders[0], "1", name="A", measured={"times_as_confused": 2,
                                             "sample": {"prompt": "Q?", "before": "<b>Paris</b>", "after": ""}})
    put(folders[0], "2", name="B", measured={"times_as_confused": 2, "sample": {"prompt": "Q?"}})
    w = browse()
    d = w.details
    assert (d.prompt.text(), d.before.text(), d.after.text()) == ("“Q?”", "<b>Paris</b>", "(no answer)")
    assert d.before.textFormat() == Qt.PlainText and not d.sample.isHidden()
    select(w, "B")
    assert d.sample.isHidden() and w.current().level == 3


def test_a_model_file_that_is_gone_is_called_by_its_name(folders, browse):
    put(folders[1], "1", model="/gone/WeightPad Models/poet.gguf")
    assert browse().current().model_name == "poet.gguf"


def test_long_edit_lists_are_shortened(folders, browse):
    put(folders[1], "1", edits=[{**EDIT, "label": f"edit {i}"} for i in range(1200)])
    w = browse()
    assert w.details.count.text() == "1,200 edits"
    lines = w.details.edit_list.text().split("\n")
    assert lines[0] == "edit 0" and lines[-1] == "… and 1,192 more" and len(lines) == preset_browser.EDITS_SHOWN + 1


def test_arrow_keys_work_from_the_search_field_and_enter_applies(folders, browse):
    put(folders[0], "1", name="A")
    second = put(folders[0], "2", name="B")
    w = browse()
    QTest.keyClick(w.search, Qt.Key_Down)
    assert w.current().name == "B"
    QTest.keyClick(w.search, Qt.Key_Return)
    assert w.chosen == [(str(second), False)]


def test_the_choice_stays_while_typing_if_it_still_matches(folders, browse):
    for n in ("Aa", "Ab", "Ac"):
        put(folders[0], n, name=n)
    w = browse()
    select(w, "Ab")
    w.search.setText("a")
    assert w.current().name == "Ab"
    w.search.setText("ac")
    assert w.current().name == "Ac"


def test_three_hundred_presets_open_and_filter_quickly(folders, browse):
    import time

    for i in range(300):
        put(folders[1], f"p{i:03}", name=f"Preset {i:03}", model=f"org/model-{i % 7}")
    start = time.perf_counter()
    w = browse()
    assert len(w.shown()) == 300
    w.search.setText("preset 29")
    assert len(w.shown()) == 13  # 29, 129, 229 and 290 to 299
    assert time.perf_counter() - start < 3  # about 0.3 s; the test computer may be busy


def test_show_in_folder(folders, browse, monkeypatch):
    from weightpad import models_dialog

    path, asked = put(folders[1], "1"), []
    monkeypatch.setattr(models_dialog, "show_in_folder", asked.append)
    browse().folder.click()
    assert asked == [str(path)]


@pytest.mark.parametrize("choice", ["dark", "light"])
@pytest.mark.parametrize("scale", [1, 1.5])
def test_everything_fits_at_large_text(folders, browse, qapp, choice, scale):
    """Nothing is wider than its place, and the footer's buttons show their whole text."""
    put(folders[0], "1", name="A long name for a preset that has to wrap somewhere " * 2, model="org/" + "m" * 60,
        description="word " * 80, edits=[{"op": "fill", "value": 0, "targets": ["model.layers.0." + "x" * 90]}] * 6,
        measured={"times_as_confused": 3, "sample": {"prompt": "p " * 30, "before": "b " * 90, "after": "a " * 90}})
    before = qapp.font()
    font = QFont(before)
    font.setPointSizeF(before.pointSizeF() * scale)
    try:
        qapp.setFont(font)
        theme.apply(qapp, choice)
        w = browse()
        w.resize(1000, 640)
        qapp.processEvents()
        d = w.details
        for label in (d.name, d.description, d.score, d.before, d.after, d.edit_list):
            assert label.height() >= label.heightForWidth(label.width()) > 0
        assert d.widget().width() <= d.viewport().width()
        assert d.verticalScrollBar().maximum() and d.effect.geometry().right() <= d.widget().width() - 8
        for b in (w.close_button, w.apply):
            assert b.width() >= b.sizeHint().width()
        assert w.grab().height() == w.height()
    finally:
        qapp.setFont(before)


def test_find_presets_with_a_missing_examples_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(preset_io, "EXAMPLES_DIR", tmp_path / "gone")
    assert find_presets() == []


def test_the_shipped_examples_are_shown(browse, qapp):
    w = browse(None)
    assert len(w.shown()) == len(preset_io.example_presets())
    assert not any(e.problem for e in w.shown())
    qapp.sendEvent(w, QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier))
    assert not w.isVisible() and w.chosen == []


def test_nothing_is_cut_off_with_large_text(folders, browse, qapp):
    before, large = qapp.font(), qapp.font()
    large.setPointSizeF(before.pointSizeF() * 1.5)
    qapp.setFont(large)
    try:
        put(folders[1], "One", edits=(EDIT,) * 1234, model="Qwen/Qwen2.5-0.5B-Instruct")
        w = browse("Qwen/Qwen2.5-0.5B-Instruct")
        w.resize(w.minimumSizeHint())
        select(w, "One")
        qapp.processEvents()
        d = w.details
        assert d.widget().width() <= d.viewport().width()
        for chip in (d.model, d.count, d.fits):
            assert chip.width() >= chip.sizeHint().width() and chip.geometry().right() < d.viewport().width()
    finally:
        qapp.setFont(before)


def test_an_empty_list_does_not_ask_to_choose_from_it(folders, browse):
    put(folders[0], "one")
    w = browse()
    assert w.right.isVisible()
    w.search.setText("zebra")
    assert not w.right.isVisible() and w.empty.isVisible()
    w.search.setText("")
    assert w.right.isVisible()
