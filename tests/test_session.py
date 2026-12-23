# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Nothing the user did is lost: session restore, unsaved edits, presets as undoable steps."""
import json
import os
import shutil

import pytest
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox

from conftest import assert_params_equal, build_chat_model, build_tokenizer, snapshot
from weightpad import models, system
from weightpad.model_store import LoadError, ModelStore
from window_helpers import *  # noqa: F403
from window_helpers import fill, mlp, open_and_wait, session_file, write_json

pytestmark = pytest.mark.qt_smoke


@pytest.fixture
def win(make_window, qtbot, tiny_model):
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    return w


def status(w):
    return w.statusBar().currentMessage()


# ---------------------------------------------------------------- the session
def test_edits_come_back_after_a_restart_and_can_be_undone(win, make_window, qtbot, env, tiny_model):
    original = snapshot(win.store)
    win.apply_edit(fill(mlp(win)))
    win.apply_edit({"op": "noise", "targets": [mlp(win, 1)], "strength": 0.3, "seed": 5})
    win.chat.seed.setValue(77)
    edited = snapshot(win.store)
    win.close()
    assert not win.isVisible() and env.asked == []  # nothing is lost, so there is nothing to ask

    w = make_window(autoload=True)
    qtbot.waitUntil(lambda: w.loader is None and w.store.loaded, timeout=30000)
    assert w.store.model_id == tiny_model
    assert_params_equal(w.store, edited)
    assert w.chat.seed.value() == 77 and w.edits.unsaved
    assert "Restored your 2 edits" in status(w) and env.errors == []
    assert w.toast.button.isVisible() and w.toast.button.text() == "Undo"
    w.toast.button.click()
    assert_params_equal(w.store, original)
    assert not w.toast.button.isVisible()


def test_session_is_written_shortly_after_a_change_without_chat_text(win, qtbot, env):
    win.chat.input.setText("a secret thought")  # not "private": temporary folders on a Mac are in /private
    win.apply_edit(fill(mlp(win)))
    qtbot.waitUntil(lambda: session_file(env).exists() and json.loads(session_file(env).read_text())["edits"] != [],
                    timeout=5000)
    text = session_file(env).read_text()
    assert set(json.loads(text)) == {"weightpad_preset", "model", "chat", "edits", "unsaved"}
    assert "secret" not in text


def test_edits_saved_as_a_preset_are_still_saved_after_a_restart(win, make_window, qtbot, tmp_path, tiny_model,
                                                                 monkeypatch):
    win.apply_edit(fill(mlp(win)))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "p.json"), "")))
    assert win.edits.unsaved
    assert win.save_preset() is True
    assert not win.edits.unsaved
    win.close()
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    assert len(w.store.edits) == 1 and not w.edits.unsaved


@pytest.mark.parametrize("junk", [b"", b"{", b"[]", b"\xff\xfe\x00", b'{"edits": 5}', b'{"edits": []}',
                                  b'{"model": 3, "edits": [{"op": "fill"}]}', b"[" * 200000])
def test_a_damaged_session_never_blocks_starting(make_window, qtbot, env, tiny_model, junk):
    session_file(env).parent.mkdir(parents=True, exist_ok=True)
    session_file(env).write_bytes(junk)
    w = make_window()
    assert "couldn't be read" in status(w)
    assert (session_file(env).parent / "session-damaged.json").read_bytes() == junk
    open_and_wait(w, qtbot, tiny_model)
    assert w.store.edits == []


def test_every_damaged_session_is_kept(make_window, env):
    folder = session_file(env).parent
    folder.mkdir(parents=True, exist_ok=True)
    for i, junk in enumerate(("first", "second", "third"), 1):
        session_file(env).write_text(junk)
        w = make_window()
        name = "session-damaged.json" if i == 1 else f"session-damaged-{i}.json"
        assert (folder / name).read_text() == junk and name in status(w)
        w.close()
    assert (folder / "session-damaged.json").read_text() == "first"


def test_session_whose_edits_do_not_apply_is_kept(make_window, qtbot, env, tiny_model):
    session_file(env).parent.mkdir(parents=True, exist_ok=True)
    write_json(session_file(env), tiny_model, [{"op": "bogus", "targets": ["x"]}])
    text = session_file(env).read_text()
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    w.close()
    assert session_file(env).exists() or (session_file(env).parent / "session-damaged.json").read_text() == text


def test_session_is_kept_and_mentioned_when_its_model_is_gone(win, make_window, qtbot, env, tiny_model):
    win.apply_edit(fill(mlp(win)))
    win.close()
    kept = session_file(env).read_text()
    shutil.rmtree(tiny_model)
    w = make_window(autoload=True)
    qtbot.wait(50)
    assert env.models_shown == [] and w.start_card.isVisible()  # one thing at a time
    w.start_card.close_overlay()
    qtbot.waitUntil(lambda: env.models_shown == [None])  # the Models window opens to help pick another
    assert "Your 1 edit for" in status(w) and "is kept" in status(w)
    w.open_model(tiny_model)
    assert "moved or deleted" in env.errors[-1][1] and "Your 1 edit for" in env.errors[-1][1]
    w.close()
    assert session_file(env).read_text() == kept


def test_editing_another_model_keeps_the_waiting_edits_as_a_preset(win, make_window, qtbot, env, tiny_model,
                                                                   other_model):
    win.apply_edit(fill(mlp(win), 0.25))
    edits = list(win.store.edits)
    win.close()
    w = make_window()
    open_and_wait(w, qtbot, other_model)
    assert w.store.edits == [] and "Your 1 edit for tiny-a" in status(w)
    assert w.edits.save_session() and json.loads(session_file(env).read_text())["model"] == tiny_model
    w.apply_edit(fill(mlp(w)))
    assert w.edits.save_session()
    assert json.loads(session_file(env).read_text())["model"] == other_model
    kept = list((env.data / "weightpad" / "presets").glob("unsaved-edits-*.json"))
    assert len(kept) == 1
    data = json.loads(kept[0].read_text())
    assert data["model"] == tiny_model and data["edits"] == edits


def test_a_failed_write_keeps_the_old_session_and_closing_asks(win, env, monkeypatch):
    win.apply_edit(fill(mlp(win)))
    assert win.edits.save_session()
    good = session_file(env).read_text()
    win.apply_edit(fill(mlp(win, 1)))

    def full(*_a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", full)
    assert win.edits.save_session() is False
    assert "can't be saved automatically" in status(win)
    assert session_file(env).read_text() == good
    assert [p.name for p in session_file(env).parent.iterdir() if p.suffix != ".lock"
            and p.is_file()] == ["session.json"]
    env.press = "Cancel"
    win.close()
    assert win.isVisible() and "Closing WeightPad discards your 2 edits" in env.asked[-1]
    env.press = "Discard edits"
    win.close()
    assert not win.isVisible()


def test_switched_off_edits_survive_a_restart(win, make_window, qtbot, tiny_model):
    edits = [fill(mlp(win)), {**fill(mlp(win, 1), 0.1), "off": True}]
    win.store.set_edits(edits)
    win.close()
    w = make_window()
    open_and_wait(w, qtbot, tiny_model)
    assert w.store.edits == edits and not w.store.is_changed(mlp(w, 1))


def test_closing_the_model_on_purpose_forgets_its_session(win, env):
    win.apply_edit(fill(mlp(win)))
    win.edits.save_session()
    win.close_model()
    assert "discards your 1 edit" in env.asked[-1]
    win.edits.save_session()
    assert not session_file(env).exists()


# ------------------------------------------------------------- unsaved edits
def test_cancel_and_save_in_the_unsaved_edits_question(win, qtbot, env, tmp_path, other_model, tiny_model, monkeypatch):
    win.apply_edit(fill(mlp(win)))
    env.press = "Cancel"
    win.open_model(other_model)
    assert win.loader is None and win.store.model_id == tiny_model
    env.press = "Save preset…"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
    win.open_model(other_model)  # the file window was cancelled, so nothing may be discarded
    assert win.loader is None and len(win.store.edits) == 1
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "mine"), "")))
    open_and_wait(win, qtbot, other_model)  # saved, and then it carries on
    assert len(json.loads((tmp_path / "mine.json").read_text())["edits"]) == 1


def test_no_question_when_the_edits_are_saved(win, qtbot, env, tmp_path, other_model, monkeypatch):
    win.apply_edit(fill(mlp(win)))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "p.json"), "")))
    win.save_preset()
    open_and_wait(win, qtbot, other_model)
    assert env.asked == []


def test_saving_asks_before_replacing_a_file_the_file_window_did_not_mention(win, env, tmp_path, monkeypatch):
    (tmp_path / "mine.json").write_text("precious")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(tmp_path / "mine"), "")))
    env.answer = QMessageBox.No
    assert win.save_preset() is False
    assert "“mine.json” already exists" in env.asked[-1] and (tmp_path / "mine.json").read_text() == "precious"


def off(e):
    return {**e, "off": True}


@pytest.fixture
def preset(tmp_path, monkeypatch):
    """The file that the "Save preset" window answers with."""
    path = tmp_path / "mine.json"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(path), "")))
    return path


def test_the_question_says_that_a_preset_leaves_out_switched_off_edits(win, env, qtbot, other_model, preset):
    win.store.set_edits([fill(mlp(win)), off(fill(mlp(win, 1))), off(fill(mlp(win, 1), 0.1))])
    env.press = "Cancel"
    win.open_model(other_model)
    text = env.asked[-1]
    assert "discards your 3 edits" in text and "leaves out the 2 that are switched off" in text
    assert win.loader is None and len(win.store.edits) == 3
    env.press = "Save preset…"
    open_and_wait(win, qtbot, other_model)
    assert len(json.loads(preset.read_text())["edits"]) == 1 and len(env.asked) == 2


def test_switched_off_edits_are_not_saved_by_a_preset(win, env, other_model, preset):
    win.store.set_edits([fill(mlp(win)), off(fill(mlp(win, 1)))])
    assert win.edits.saved_note() == "Not saved yet"
    win.save_preset()
    assert win.edits.unsaved and win.isWindowModified()
    assert win.edits.saved_note() == "Saved as “mine”, without the 1 switched off"
    assert win.edits_dock.save_btn.isHidden()
    env.press = "Cancel"
    win.open_model(other_model)
    assert "discards the 1 edit that is switched off" in env.asked[-1] and "“mine”" in env.asked[-1]
    assert win.loader is None and len(win.store.edits) == 2
    win.edits.change_list([fill(mlp(win))], "deleted 1 edit")
    assert not win.edits.unsaved and win.edits.saved_note() == "Saved as “mine”"


def test_a_list_with_only_switched_off_edits_does_not_offer_a_preset(win, env, other_model, monkeypatch):
    offered = []

    def run_box(box):
        offered.extend(b.text() for b in box.buttons())
        env.asked.append(box.text())
        next(b for b in box.buttons() if "Cancel" in b.text()).click()

    monkeypatch.setattr(QMessageBox, "exec", run_box)
    win.store.set_edits([off(fill(mlp(win)))])
    win.open_model(other_model)
    assert "discards the 1 edit that is switched off" in env.asked[-1] and "Save preset…" not in offered
    assert win.loader is None


def test_an_agent_that_saved_a_preset_did_not_save_what_is_off(win):
    win.store.set_edits([fill(mlp(win)), off(fill(mlp(win, 1)))])
    win.edits.mark_saved("by-agent")  # what agent_tools.py calls after write_preset()
    assert win.edits.unsaved and win.edits.saved_note() == "Saved as “by-agent”, without the 1 switched off"
    win.store.set_edits([fill(mlp(win))])
    win.edits.mark_saved("by-agent")
    assert not win.edits.unsaved


def test_a_preset_that_does_hold_switched_off_edits_counts_as_saved(win, tmp_path, tiny_model):
    """The files that keep the edits of an earlier session hold those too."""
    edits = [fill(mlp(win)), off(fill(mlp(win, 1)))]
    win.load_preset_file(write_json(tmp_path / "p.json", tiny_model, edits, name="Kept"))
    assert win.store.edits == edits and not win.edits.unsaved and win.edits.saved_note() == "Saved as “Kept”"


# ------------------------------------------------------------------- presets
def test_loading_a_preset_and_revert_all_can_be_undone(win, tmp_path, tiny_model):
    win.apply_edit(fill(mlp(win), 0.1))
    mine = snapshot(win.store)
    win.load_preset_file(write_json(tmp_path / "p.json", tiny_model, [fill(mlp(win, 1), 0.2)], name="Two"))
    assert status(win) == "Loaded preset Two (1 edit)" and not win.edits.unsaved
    win.a_undo.trigger()
    assert_params_equal(win.store, mine)
    assert win.edits.unsaved
    win.a_revert_all.trigger()
    assert win.store.edits == [] and not win.a_revert_all.isEnabled()
    win.a_undo.trigger()
    assert_params_equal(win.store, mine)


def test_preset_for_another_model_asks_about_unsaved_edits(win, env, tmp_path, tiny_model, other_model):
    win.apply_edit(fill(mlp(win)))
    env.press = "Cancel"
    win.load_preset_file(write_json(tmp_path / "p.json", other_model, []))
    assert "discards your 1 edit" in env.asked[-1]
    assert win.loader is None and win.store.model_id == tiny_model and len(win.store.edits) == 1


def test_preset_with_no_model_open_offers_to_open_its_model(make_window, qtbot, env, tmp_path, tiny_model):
    w = make_window()
    name = "model.layers.0.mlp.up_proj.weight"
    path = write_json(tmp_path / "p.json", tiny_model, [fill(name)])
    assert w.a_load.isEnabled()
    env.answer = QMessageBox.No
    w.load_preset_file(path)
    assert "made for tiny-a" in env.asked[-1] and w.loader is None
    env.answer = QMessageBox.Yes
    w.load_preset_file(path)
    qtbot.waitUntil(lambda: w.loader is None and w.store.loaded, timeout=30000)
    assert w.store.edits == [fill(name)]


def kept_presets(env):
    return list((env.data / "weightpad" / "presets").glob("unsaved-edits-*.json"))


@pytest.mark.parametrize("from_other", [False, True])
def test_a_preset_does_not_replace_the_edits_from_last_time_unasked(win, make_window, qtbot, env, tmp_path, tiny_model,
                                                                    other_model, from_other):
    win.apply_edit(fill(mlp(win), 0.7))
    mine = list(win.store.edits)
    win.close()
    w = make_window()
    if from_other:
        open_and_wait(w, qtbot, other_model)
    w.load_preset_file(write_json(tmp_path / "p.json", tiny_model, [fill("model.layers.0.mlp.up_proj.weight", 0.1)],
                                  name="New"))
    qtbot.waitUntil(lambda: w.loader is None and w.store.model_id == tiny_model, timeout=20000)
    assert [e["value"] for e in w.store.edits] == [0.1] and len(env.asked) == 1  # "Open the preset's model?"
    kept, = kept_presets(env)
    assert json.loads(kept.read_text())["edits"] == mine
    assert "Loaded preset New" in status(w) and kept.name in status(w)
    w.close()
    assert json.loads(session_file(env).read_text())["edits"][0]["value"] == 0.1


def test_edits_from_last_time_come_back_when_the_preset_does_not_fit(win, make_window, qtbot, env, tmp_path,
                                                                    tiny_model):
    win.apply_edit(fill(mlp(win), 0.7))
    win.close()
    w = make_window()
    w.load_preset_file(write_json(tmp_path / "p.json", tiny_model, [fill("no.such.tensor")], name="Odd"))
    qtbot.waitUntil(lambda: w.loader is None and w.store.loaded, timeout=20000)
    assert [e["value"] for e in w.store.edits] == [0.7] and w.edits.unsaved and kept_presets(env) == []
    assert "Nothing was changed" in status(w)


def test_edits_from_last_time_that_a_preset_holds_are_not_kept_twice(win, make_window, qtbot, env, tmp_path, tiny_model,
                                                                     preset):
    win.apply_edit(fill(mlp(win), 0.7))
    win.save_preset()
    win.close()
    w = make_window()
    w.load_preset_file(write_json(tmp_path / "p.json", tiny_model, [fill("model.layers.0.mlp.up_proj.weight", 0.1)]))
    qtbot.waitUntil(lambda: w.loader is None and w.store.loaded, timeout=20000)
    assert kept_presets(env) == [] and [e["value"] for e in w.store.edits] == [0.1]


def test_preset_waits_for_its_model_to_download(make_window, qtbot, tmp_path, monkeypatch):
    from weightpad import model_controller, models
    from weightpad.model_store import ModelStore

    have = []

    class Dialog(QDialog):
        open_requested = Signal(str, object)

        def __init__(self, parent, current, tab, auto):
            super().__init__(parent)
            self.auto = auto

        def exec(self):
            have.append(self.auto)  # "downloaded"
            self.open_requested.emit(self.auto, None)

    monkeypatch.setattr(model_controller, "ModelsDialog", Dialog)
    monkeypatch.setattr(models, "is_downloaded", lambda src: src.model_id in have)
    monkeypatch.setattr(ModelStore, "load",
                        lambda s, mid: s.attach(build_chat_model(), build_tokenizer(), mid))
    w = make_window()
    e = fill("model.layers.0.mlp.up_proj.weight")
    w.load_preset_file(write_json(tmp_path / "p.json", "someone/tiny-model", [e]))
    qtbot.waitUntil(lambda: w.store.loaded and w.loader is None, timeout=10000)
    assert w.store.model_id == "someone/tiny-model" and w.store.edits == [e]


def test_partly_fitting_preset_says_what_was_left_out(win, tmp_path, tiny_model):
    good = [fill(mlp(win), v) for v in (0.1, 0.2, 0.3)]
    win.load_preset_file(write_json(tmp_path / "p.json", tiny_model, [*good, fill("no.such.tensor")], name="Mix"))
    assert "Loaded 3 of 4 edits from Mix; 1 is for a tensor this model doesn't have" in status(win)


def test_preset_that_fits_nothing_changes_nothing(win, tmp_path, tiny_model):
    win.apply_edit(fill(mlp(win)))
    mine = snapshot(win.store)
    win.load_preset_file(write_json(tmp_path / "p.json", tiny_model, [fill("no.such.tensor")], name="Odd"))
    assert "Nothing was changed" in status(win) and "Loaded" not in status(win)
    assert_params_equal(win.store, mine)
    assert len(win.store.edits) == 1


def test_preset_with_odd_chat_settings_loads_or_is_refused_politely(win, env, tmp_path, tiny_model):
    path = write_json(tmp_path / "p.json", tiny_model, [fill(mlp(win))], name="Odd", chat={"seed": "x"})
    win.load_preset_file(path)
    if env.errors:  # the preset reader refused the file
        assert env.errors[0][0] == "Bad preset" and win.store.edits == []
    else:
        assert len(win.store.edits) == 1 and "chat settings can't be read" in status(win)


# ------------------------------------------------------- problems with edits
def test_an_edit_that_does_not_fit_in_memory_asks_first(win, env, monkeypatch):
    from weightpad import models

    seen = []

    def warning(*a, **_k):
        seen.append((a[2], a[-1]))
        return QMessageBox.No

    monkeypatch.setattr(QMessageBox, "warning", staticmethod(warning))
    monkeypatch.setattr(models, "meminfo", lambda: (10**9, 100))
    before = snapshot(win.store)
    win.apply_edit(fill(mlp(win)))
    assert_params_equal(win.store, before)
    text, default = seen[0]
    assert "free right now" in text and default == QMessageBox.No


def test_problems_with_an_edit_are_explained_not_raised(win, env, monkeypatch):
    before = snapshot(win.store)
    win.apply_edit({"op": "bogus", "targets": [mlp(win)]})
    assert len(env.errors) == 1
    monkeypatch.setattr(type(win.store), "push", lambda *a, **k: 1 / 0)
    win.apply_edit(fill(mlp(win)))
    assert len(env.errors) == 2 and "nothing was changed" in env.errors[1][1]
    assert_params_equal(win.store, before)
    with win.store.acquire("analysis", "The model is being measured"):
        for do in (lambda: win.apply_edit(fill(mlp(win))), win.undo, win.redo, win.revert_all, win.open_tools,
                   win.close_model, win.save_preset, win.load_preset, win.export_model):
            win.statusBar().clearMessage()
            do()
            assert status(win).startswith("The model is being measured")
    assert_params_equal(win.store, before)


def test_a_load_error_is_shown_as_it_is(win, qtbot, env, other_model, monkeypatch):
    from weightpad.model_store import LoadError, ModelStore

    def incomplete(*_a, **_k):
        raise LoadError("This model is incomplete: some of its numbers are missing.")

    monkeypatch.setattr(ModelStore, "load", incomplete)
    win.open_model(other_model)
    qtbot.waitUntil(lambda: win.loader is None, timeout=10000)
    assert env.errors == [("Couldn't open model", "This model is incomplete: some of its numbers are missing.")]


def test_edits_that_are_switched_off_need_no_memory(win, env, monkeypatch):
    from weightpad import models

    monkeypatch.setattr(models, "meminfo", lambda: (10**9, 100))
    assert win.edits._room_for([{**fill(mlp(win)), "off": True}] * 2) and env.asked == []


def test_settings_remember_the_model(win, tiny_model):
    assert system.settings().value("last_model") == tiny_model


def test_an_error_does_not_leave_an_old_success_message(win, env, tmp_path, tiny_model):
    win.load_preset_file(write_json(tmp_path / "p.json", tiny_model, [fill(mlp(win))], name="Good"))
    assert "Loaded preset" in status(win)
    (tmp_path / "junk.json").write_text("{not json")
    win.load_preset_file(tmp_path / "junk.json")
    assert env.errors and "Loaded preset" not in status(win) and not win.toast.isVisible()


def test_busy_messages_are_whole_sentences(win, monkeypatch):
    reason = "The original model is being used for a comparison. Wait until it has finished."
    with win.store.acquire("analysis", reason):
        win.undo()
        assert ".." not in status(win) and status(win).endswith(".")


# ----------------------------------------------------------- two windows, one session
def test_a_second_window_leaves_the_session_alone_and_asks_about_its_edits(win, make_window, qtbot, env, other_model):
    win.apply_edit(fill(mlp(win)))
    win.edits.save_session()
    before = session_file(env).read_text()
    second = make_window()
    open_and_wait(second, qtbot, other_model)
    second.apply_edit(fill(mlp(second)))
    env.press = "Cancel"
    second.close()
    assert "Closing WeightPad discards your 1 edit" in env.asked[-1] and second.isVisible()
    env.press = "Discard edits"
    second.close()
    assert not second.isVisible() and session_file(env).read_text() == before


# ------------------------------------------------------------------------ pasting
def test_pasting_different_numbers_is_one_undo_step(win, qapp):
    name = mlp(win)
    win.tensors.opened.emit(name)
    win.grid.setCurrentIndex(win.grid.model().index(0, 0))
    before = win.store.as_2d(name).clone()
    qapp.clipboard().setText("1\t2\n3\t4")
    win.a_paste.trigger()
    assert win.store.as_2d(name)[:2, :2].tolist() == [[1, 2], [3, 4]]
    win.undo()
    assert win.store.as_2d(name).equal(before) and not win.store.can_undo


# --------------------------------------------------------------- what the window says
@pytest.mark.parametrize("width", [900, 1280])
def test_messages_leave_the_selected_numbers_in_sight(win, qapp, width):
    win.resize(width, 700)
    win.open_tensor(mlp(win))
    win.toast.show_message("Loaded preset Sleepy model (3 edits). Your earlier edits are kept as a preset. " * 2)
    qapp.processEvents()
    strip = win.grid_panel.strip
    assert strip.isVisible() and win.toast.isVisible()
    line = strip.rect().translated(strip.mapTo(win, strip.rect().topLeft()))
    assert not win.toast.geometry().intersects(line) and win.rect().contains(win.toast.geometry())


@pytest.mark.parametrize("source, slow", [
    (("gguf_file", "x.gguf"), True), (("hub_gguf", "org/small", "x.gguf"), True), (("folder", ""), False)])
def test_opening_a_gguf_says_that_it_takes_a_while(win, qtbot, env, tmp_path, monkeypatch, source, slow):
    def load(*_a, **_k):
        raise LoadError("Not today.")

    kind, ref, *file = source
    (tmp_path / "x.gguf").touch()
    ref = ref if kind == "hub_gguf" else str(tmp_path / ref)
    monkeypatch.setattr(models, "parse", lambda _text: models.Source(kind, ref, *file))
    monkeypatch.setattr(models, "is_downloaded", lambda _src: True)
    monkeypatch.setattr(ModelStore, "load", load)
    said, begin = [], win.begin_progress
    monkeypatch.setattr(win, "begin_progress", lambda text, **k: (said.append(text), begin(text, **k)))
    win.open_model("anything", params=1000)
    qtbot.waitUntil(lambda: win.loader is None, timeout=30000)
    assert len(said) == 1 and said[0].startswith("Opening") and ("can take a minute" in said[0]) == slow
    assert "Not today." in str(env.errors)
