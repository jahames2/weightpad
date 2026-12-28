# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Every tool an agent has, over the real socket and with the real window."""
import json

import pytest
from agent_helpers import *  # noqa: F403
from window_helpers import *  # noqa: F403

from weightpad import models, preset_io
from weightpad.agent_tools import GUIDE, GUIDE_DIR, TOOLS, input_problem

UP = "model.layers.0.mlp.up_proj.weight"
SCALE = {"op": "scale", "targets": [UP], "factor": 0.5}


# ------------------------------------------------------------------------------- the table
def test_every_tool_is_described_and_marked():
    assert set(TOOLS) == {
        "guide", "status", "list_models", "open_model", "list_tensors", "tensor_stats", "read_cells", "what_changed",
        "list_edits", "apply_edit", "undo", "redo", "chat", "score", "sweep", "rank_layers", "list_presets",
        "load_preset", "save_preset", "save_model", "download_model"}
    changing = {n for n, t in TOOLS.items() if not t.read_only}
    assert changing == {"open_model", "apply_edit", "undo", "redo", "load_preset", "save_preset", "save_model",
                        "download_model"}
    assert {n for n, t in TOOLS.items() if t.online} == {"download_model"}
    for t in TOOLS.values():
        assert 40 < len(t.description) < 700 and t.schema["additionalProperties"] is False


def test_agents_are_never_told_about_bypass():
    everything = json.dumps([[t.description, t.schema] for t in TOOLS.values()])
    everything += "".join(p.read_text() for p in GUIDE_DIR.glob("*.md"))
    from weightpad import agent_bridge

    everything += agent_bridge.INSTRUCTIONS + str(agent_bridge.PROMPTS)
    assert "bypass" not in everything.lower()


def test_guide_pages_match_the_topics():
    assert {p.stem for p in GUIDE_DIR.glob("*.md")} == set(GUIDE)
    for topic in GUIDE:
        assert len((GUIDE_DIR / f"{topic}.md").read_text(encoding="utf-8")) > 1000


@pytest.mark.parametrize("tool, args, says", [
    ("status", {"x": 1}, "no input called"), ("status", [], "must be an object"),
    ("read_cells", {}, "missing"), ("read_cells", {"tensor": 5}, "must be a string"),
    ("read_cells", {"tensor": "a", "rows": 21}, "between"), ("read_cells", {"tensor": "a", "rows": True}, "integer"),
    ("read_cells", {"tensor": "a", "row": -1}, "between"), ("chat", {"message": ""}, "characters"),
    ("chat", {"message": "a" * 9000}, "characters"), ("chat", {"message": "a", "temperature": float("nan")}, "between"),
    ("chat", {"message": "a", "which": "bypass"}, "one of"), ("apply_edit", {"edit": {"op": "eval"}}, "one of"),
    ("apply_edit", {"edit": {"op": "fill", "off": True}}, "no input called"),
    ("apply_edit", {"edit": {"op": "fill", "label": "Safe!"}}, "no input called"),
    ("apply_edit", {"edit": {"op": "cells", "ranges": [[1, 2, 3]]}}, "items"),
    ("apply_edit", {"edit": {"op": "fill", "targets": ["a"] * 1001}}, "items")])
def test_inputs_are_checked(tool, args, says):
    assert says in input_problem(args, TOOLS[tool].schema)


# -------------------------------------------------------------------------------------- look
def test_status_and_lists(connected, agents):
    s = call(connected, "status")
    assert s["model"] == "tiny/chat" and s["layers"] == 2 and s["edits"] == 0 and s["busy"] is None
    found = call(connected, "list_tensors", contains="MLP", layer=1)
    assert found["found"] == 3 and all("layers.1.mlp" in t["name"] for t in found["tensors"])
    page = call(connected, "list_tensors", limit=2, offset=1)
    assert len(page["tensors"]) == 2 and page["next_offset"] == 3
    assert call(connected, "list_edits")["edits"] == []


def test_status_without_a_model(connected, agents):
    agents.win.store.unload()
    assert call(connected, "status")["model"] is None
    for tool in ("list_tensors", "what_changed", "score", "undo", "list_edits"):
        assert "open_model" in connected.call(tool)["error"]


def test_the_path_of_a_model_is_never_told(connected, agents, tmp_path):
    agents.win.store.model_id = str(tmp_path)
    assert call(connected, "status")["model"] == tmp_path.name


def test_read_cells(connected, agents):
    store = agents.win.store
    got = call(connected, "read_cells", tensor=UP, row=2, column=3, rows=2, columns=2)
    assert got["edited"][1][0] == pytest.approx(store.as_2d(UP)[3, 3].item(), rel=1e-4)
    assert got["rows_and_columns"] == [64, 32]
    call(connected, "apply_edit", edit=SCALE)
    both = call(connected, "read_cells", tensor=UP, rows=1, columns=1, which="both")
    assert both["edited"][0][0] == pytest.approx(both["original"][0][0] / 2, rel=1e-4)
    assert len(call(connected, "read_cells", tensor=UP, row=60, rows=20)["edited"]) == 4
    assert "outside" in connected.call("read_cells", tensor=UP, row=64)["error"]
    assert "list_tensors" in connected.call("read_cells", tensor="nope")["error"]


def test_broken_numbers_are_still_valid_json(connected, agents):
    agents.win.store.params[UP].data[0, 0] = float("nan")
    agents.win.store.params[UP].data[0, 1] = float("inf")
    assert call(connected, "read_cells", tensor=UP, rows=1, columns=2)["edited"] == [["nan", "inf"]]
    assert call(connected, "tensor_stats", tensor=UP)["edited"]["broken_numbers"] == 2


def test_stats_and_what_changed(connected):
    call(connected, "apply_edit", edit=SCALE)
    both = call(connected, "tensor_stats", tensor=UP, which="both")
    assert both["edited"]["spread"] == pytest.approx(both["original"]["spread"] / 2, rel=1e-3)
    changed = call(connected, "what_changed")
    assert changed["changed_tensors"] == 1 and changed["largest_first"][0]["relative_change"] == pytest.approx(0.5)


# --------------------------------------------------------------------------------------- try
def test_edit_undo_redo(connected, agents):
    w, before = agents.win, weights(agents.win.store)
    got = call(connected, "apply_edit", edit={"op": "prune", "targets": ["model.layers.*.mlp.*"], "fraction": 0.3})
    assert got["tensors"] == 6 and len(w.store.edits) == 1 and w.edit_list.model().rowCount() == 1
    after = weights(w.store)
    assert not same_weights(w.store, before)
    call(connected, "undo")
    assert same_weights(w.store, before)
    call(connected, "redo")
    assert same_weights(w.store, after) and w.store.busy_reason is None
    call(connected, "undo")
    assert "nothing to undo" in connected.call("undo")["error"]


@pytest.mark.parametrize("edit, says", [
    ({"op": "scale", "targets": [UP]}, "factor"), ({"op": "fill", "value": 1}, "targets"),
    ({"op": "fill", "targets": ["nope.*"], "value": 1}, "list_tensors"),
    ({"op": "fill", "targets": [UP], "value": 1e39}, "too big"),
    ({"op": "cells", "tensor": UP, "mode": "set", "value": 0, "ranges": [[0, 65, 0, 1]]}, "64 rows"),
    ({"op": "cells", "tensor": UP, "mode": "set", "value": 0, "ranges": [[5, 2, 0, 1]]}, "backwards")])
def test_bad_edits_change_nothing(connected, agents, edit, says):
    before = weights(agents.win.store)
    assert says in connected.call("apply_edit", edit=edit)["error"]
    assert same_weights(agents.win.store, before) and not agents.win.store.edits


def test_an_edit_that_doesnt_fit_in_memory_is_refused(connected, monkeypatch):
    monkeypatch.setattr(models, "meminfo", lambda: (1 << 30, 100))
    assert "memory" in connected.call("apply_edit", edit=SCALE)["error"]


def test_undoing_the_users_step_asks_first(connected, agents, qtbot):
    w = agents.win
    w.apply_edit(fill(UP))
    connected.ask("undo")
    q = answer(qtbot, False)
    assert "yourself" in " ".join(x.text() for x in q.findChildren(type(q.name)))
    assert "refused" in connected.result()["error"] and len(w.store.edits) == 1
    assert "refused this a moment ago" in connected.call("undo")["error"]
    agents.server.agent.rights._refused.clear()
    connected.ask("undo")
    answer(qtbot, True)
    assert "result" in connected.result() and not w.store.edits
    connected.ask("redo")  # it is still the user's step
    answer(qtbot, True)
    assert "result" in connected.result() and len(w.store.edits) == 1


def test_chat(connected, agents):
    w = agents.win
    call(connected, "apply_edit", edit={"op": "noise", "targets": ["*.mlp.*"], "strength": 3})
    before = weights(w.store)
    got = call(connected, "chat", message="hello", which="both", max_tokens=8)
    assert set(got["replies"]) == {"edited", "original"} and got["replies"]["edited"] != got["replies"]["original"]
    assert got == call(connected, "chat", message="hello", which="both", max_tokens=8)
    warm = call(connected, "chat", message="hello", max_tokens=8, temperature=1.5, seed=3)
    assert warm == call(connected, "chat", message="hello", max_tokens=8, temperature=1.5, seed=3)
    assert same_weights(w.store, before) and w.store.busy_reason is None
    assert not w.chat.turns  # the user's own chat is left alone


def test_score_sweep_and_rank(connected, agents):
    w = agents.win
    w.apply_edit(fill(UP, 0.1))
    before, edits, steps = weights(w.store), list(w.store.edits), len(w.store._undo_stack)
    both = call(connected, "score", which="both", texts=["The cat sat on the mat."])
    assert both["edited"]["perplexity"] > 1 and both["original"]["perplexity"] != both["edited"]["perplexity"]
    got = call(connected, "sweep", edit={"op": "scale", "targets": ["*.o_proj.weight"]}, values=[0, 1, 2],
               prompts=["hi"])
    assert [p["value"] for p in got["points"]] == [0, 1, 2] and len(got["points"][0]["replies"]) == 1
    layers = call(connected, "rank_layers")["most_important_first"]
    assert {x["layer"] for x in layers} == {0, 1}
    assert same_weights(w.store, before) and w.store.edits == edits and len(w.store._undo_stack) == steps
    assert "no strength" in connected.call("sweep", edit={"op": "restore", "targets": [UP]})["error"]


def test_long_work_reports_progress(connected):
    connected.ask("rank_layers")
    seen = []
    while "progress" in (message := connected.receive()):
        seen.append(message["progress"])
    assert "result" in message and seen[-1][0] == seen[-1][1] > 0
    assert [p[0] for p in seen] == sorted(p[0] for p in seen)


def test_a_busy_model_is_explained(connected, agents):
    with agents.win.store.acquire("chat", "A reply is being written"):
        for tool, args in (("score", {}), ("apply_edit", {"edit": SCALE}), ("read_cells", {"tensor": UP})):
            assert "A reply is being written. Wait" in connected.call(tool, **args)["error"]
        assert call(connected, "status")["busy"] == "A reply is being written"


def test_nothing_changes_behind_a_window_the_user_has_open(connected, agents, qtbot):
    from PySide6.QtWidgets import QDialog

    d = QDialog(agents.win)
    d.open()
    assert "question open" in connected.call("apply_edit", edit=SCALE)["error"]
    assert call(connected, "status")["edits"] == 0  # looking is fine
    d.close()
    call(connected, "apply_edit", edit=SCALE)


# --------------------------------------------------------------------------- models and presets
def test_open_a_saved_model(connected, agents, qtbot, env):
    w = agents.win
    folder = models.library_dir(create=True) / "mine"
    w.store.export(str(folder))
    listed = call(connected, "list_models")
    assert [m["id"] for m in listed["downloaded"]] == ["saved:mine"] and str(folder.parent) not in json.dumps(listed)
    assert len(listed["recommended"]) == len(models.CATALOG)
    call(connected, "apply_edit", edit=SCALE)
    connected.ask("open_model", model="saved:mine")
    answer(qtbot, False)
    assert "refused" in connected.result()["error"] and w.store.model_id == "tiny/chat"
    call(connected, "undo")
    assert call(connected, "open_model", model="saved:mine")["model"] == "mine"  # nothing to lose: no question
    assert w.store.model_id == str(folder) and not env.errors


@pytest.mark.parametrize("model", ["../secret", "/etc", "file:///etc/passwd", "someone/unknown", "saved:../x", "~"])
def test_only_listed_models_open(connected, agents, model):
    assert "isn't on this computer" in connected.call("open_model", model=model)["error"]
    assert agents.win.store.model_id == "tiny/chat"


def test_a_model_that_is_too_big_isnt_opened(connected, agents, monkeypatch):
    agents.win.store.export(str(models.library_dir(create=True) / "mine"))
    monkeypatch.setattr(models, "meminfo", lambda: (1 << 30, 1 << 20))
    assert "memory" in connected.call("open_model", model="saved:mine")["error"]


def test_presets(connected, agents, qtbot):
    w, before = agents.win, weights(agents.win.store)
    call(connected, "apply_edit", edit=SCALE)
    after = weights(w.store)
    connected.ask("save_preset", name="half up", description="Half\nof it")
    q = answer(qtbot, True)
    assert not q.no.autoDefault() or q.no.isDefault()
    assert connected.result()["result"]["saved"] == "half up"
    path = preset_io.user_preset_dir() / "half up.json"
    assert preset_io.read_preset(path)["description"] == "Half of it"
    call(connected, "undo")
    settings = w.chat.settings()
    listed = call(connected, "list_presets")["presets"]
    assert {"half up"} == {p["name"] for p in listed if p["fits_open_model"]}
    assert sum(p["name"].startswith("example:") for p in listed) == len(preset_io.example_presets())
    call(connected, "load_preset", name="half up")
    assert same_weights(w.store, after) and w.chat.settings() == settings
    call(connected, "undo")
    assert same_weights(w.store, before)
    assert "made for Qwen/" in connected.call("load_preset", name="example:01-mild-prune-mlp")["error"]
    assert "list_presets" in connected.call("load_preset", name="../../session")["error"]


def test_linked_presets_are_not_followed(connected, tmp_path):
    outside = tmp_path / "outside.json"
    outside.write_text('{"edits": []}')
    folder = preset_io.user_preset_dir()
    (folder / "link.json").symlink_to(outside)
    assert "link" not in [p["name"] for p in call(connected, "list_presets")["presets"]]
    assert "list_presets" in connected.call("load_preset", name="link")["error"]
    call(connected, "apply_edit", edit=SCALE)
    assert "already exists" in connected.call("save_preset", name="link")["error"]
    assert outside.read_text() == '{"edits": []}'


BAD_NAMES = ["", ".", "..", "../x", "a/b", "/tmp/x", "a\\b", ".hidden", "a\0b", "a\nb", " a", "a ", "-rf", "x" * 81,
             "a:b", "~", "name.", "\u202ename", "😀" * 60]


@pytest.mark.parametrize("name", BAD_NAMES)
def test_tricky_names_are_refused(connected, agents, name):
    call(connected, "apply_edit", edit=SCALE)
    for tool in ("save_preset", "save_model"):
        assert "ame" in connected.call(tool, name=name)["error"]
    assert not list(preset_io.user_preset_dir().iterdir()) and not models.library_dir().exists()


@pytest.mark.parametrize("fmt", ["folder", "gguf"])
def test_save_model(connected, agents, qtbot, fmt):
    w = agents.win
    w.quiet_save = False
    connected.ask("save_model", name="mine", format=fmt)
    answer(qtbot, True)
    got = connected.result()
    target = models.library_dir() / ("mine.gguf" if fmt == "gguf" else "mine")
    assert got["result"]["saved"] == target.name and target.exists()
    assert w.quiet_save is False and w.store.busy_reason is None
    stamp = target.stat().st_mtime_ns
    connected.ask("save_model", name="mine", format=fmt)
    q = answer(qtbot, False)
    assert q.yes.text() == "Replace"
    assert "refused" in connected.result()["error"] and target.stat().st_mtime_ns == stamp


def test_save_model_goes_only_to_the_chosen_folder(connected, agents, qtbot, tmp_path):
    agents.win.settings.setValue("models/save_dir", str(tmp_path / "chosen"))
    connected.ask("save_model", name="mine", format="folder")
    answer(qtbot, True)
    assert "result" in connected.result() and (tmp_path / "chosen" / "mine" / "config.json").is_file()


def test_something_elses_folder_is_never_replaced(connected):
    mine = models.library_dir(create=True) / "photos"
    mine.mkdir()
    (mine / "cat.jpg").write_text("meow")
    assert "won't replace" in connected.call("save_model", name="photos", format="folder")["error"]


def test_download_only_recommended_models_and_only_after_a_yes(connected, agents, qtbot, monkeypatch):
    from weightpad import models_dialog

    started = []

    class FakeDownload(models_dialog.DownloadJob):
        def start(self):
            started.append(self.repo)
            self.progress.emit(40, "Downloading… 1 of 2")
            monkeypatch.setattr(models, "is_downloaded", lambda src: True)
            self.finished.emit(True, "")

    monkeypatch.setattr(models_dialog, "DownloadJob", FakeDownload)
    monkeypatch.setattr(models, "free_disk", lambda path: 10**12)
    monkeypatch.setattr(models, "hub_check", lambda src: models.HubInfo(src, 100, 100, "x", ["*"]))
    assert "Only recommended" in connected.call("download_model", model="evil/model")["error"]
    wanted = models.CATALOG[0].model_id
    connected.ask("download_model", model=wanted)
    answer(qtbot, False)
    assert "refused" in connected.result()["error"] and not started
    agents.server.agent.rights._refused.clear()
    connected.ask("download_model", model=wanted)
    answer(qtbot, True)
    assert connected.result()["result"]["downloaded"] == wanted and started == [wanted]


def test_absurd_numbers(connected, agents):
    before = weights(agents.win.store)
    for value in (10**400, -10**400, 1e308):
        assert "too big" in connected.call("apply_edit", edit={**SCALE, "factor": value})["error"]
    assert same_weights(agents.win.store, before)


def test_stop_lets_a_save_finish(connected, agents, qtbot):
    """Half a model is no use to anyone, and the user already said yes to it."""
    w = agents.win
    w.quiet_save = False
    connected.ask("save_model", name="mine", format="folder")
    answer(qtbot, True)
    qtbot.waitUntil(lambda: w.store.busy_reason is not None, timeout=5000)
    agents.server.stop_agent()
    assert any("finishes first" in text for _when, text, _kind in agents.history)
    qtbot.waitUntil(lambda: w.store.busy_reason is None, timeout=20000)
    qtbot.wait(50)
    assert (models.library_dir() / "mine" / "config.json").is_file()
    assert agents.server.agent is None and w.quiet_save is False


def test_the_step_that_was_asked_about_is_the_one_undone(connected, agents, qtbot):
    w = agents.win
    w.apply_edit(fill(UP))
    connected.ask("undo")
    q = question(qtbot)
    w.store.push(fill(UP, 0.5))  # something else ended up on top meanwhile
    q.yes.click()
    assert "changed in the meantime" in connected.result()["error"] and len(w.store.edits) == 2


def test_chat_says_where_a_reply_got_stuck(connected, monkeypatch):
    monkeypatch.setattr("weightpad.agent_tools._reply", lambda *_a: "So. " + "It is a dog. " * 5)
    assert call(connected, "chat", message="hello")["got_stuck"] == {
        "edited": {"from_character": 17, "times": 5, "to_the_end": True}}
    monkeypatch.setattr("weightpad.agent_tools._reply", lambda *_a: "Paris.")
    assert "got_stuck" not in call(connected, "chat", message="hello")
