# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""End-to-end smoke test of the real app with the real default model.

Usage (from the project root; loads ~2 GB, takes a few minutes):
    QT_QPA_PLATFORM=offscreen .venv/bin/python tools/smoke_app.py

With `--pictures FOLDER` it also saves pictures of the window: with the welcome card, and after the first answer.

Uses a temporary folder in ~/.cache (deleted afterwards) as XDG_DATA_HOME so your real presets are never touched, and answers every
dialog automatically. Prints PASS/FAIL per check and exits non-zero on any failure.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
# not /tmp: on many Linux systems /tmp lives in RAM, and the export step writes ~2 GB
_CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
_CACHE.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="weightpad-smoke-", dir=_CACHE))
os.environ["XDG_DATA_HOME"] = str(TMP)
os.environ["XDG_CONFIG_HOME"] = str(TMP / "config")  # keep the real app settings untouched

import psutil  # noqa: E402 - accelerate brings it along
import torch  # noqa: E402
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox  # noqa: E402,F401

import weightpad.main as WM  # noqa: E402
from _common import answer_questions, on_error  # noqa: E402
from weightpad import theme  # noqa: E402
from weightpad.preset_io import user_preset_dir  # noqa: E402

dialogs: list[tuple[str, str]] = []
answer_questions()
for kind in ("critical", "information"):
    setattr(QMessageBox, kind, staticmethod(lambda *a, k=kind: dialogs.append((k, a[1])) or QMessageBox.Ok))


def error_shown(title, text, details):
    dialogs.append(("critical", text))
    if "sav" in title.lower():
        print("DETAILS:", details[-1500:])


on_error(error_shown)

failures = []


def rss_gb():
    return psutil.Process().memory_info().rss / 1e9


def check(name, ok, detail=""):
    print(f"[{rss_gb():4.1f} GB] ", end="")
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        failures.append(name)


def ask(w, q, compare=False):
    """Send one chat message and block until the reply is done."""
    w.chat.compare.setChecked(compare)
    w.chat.clear()
    w.chat.input.setText(q)
    w.chat.send()
    while w.chat.busy():
        QApplication.processEvents()
    return {k: p.toPlainText() for k, p in w.chat.panes.items()}


def wait(until, seconds=400):
    """Keep the window alive until something is true."""
    end = time.monotonic() + seconds
    while not until():
        if time.monotonic() > end:
            raise TimeoutError("waited too long")
        QApplication.processEvents()
        time.sleep(0.005)


def settle(seconds):
    end = time.monotonic() + seconds
    wait(lambda: time.monotonic() > end)


def run(w, app):
    st = w.store
    check("model loads", st.loaded and st.num_layers() == 24, st.model_id)
    w.chat.temp.setValue(0)
    w.chat.max_tokens.setValue(30)
    base = ask(w, "What is the capital of France?")["edited"]
    check("chat answers", "Paris" in base, base.splitlines()[-1][:60])
    if "--pictures" in sys.argv:
        folder = Path(sys.argv[sys.argv.index("--pictures") + 1])
        size = w.size()
        w.resize(1280, 800)
        settle(1)
        saved = w.grab().save(str(folder / "welcome.png"))
        w.welcome.close_overlay()
        settle(6)  # until the message at the bottom has gone
        check("pictures saved", w.grab().save(str(folder / "window.png")) and saved)
        w.resize(size)

    # grid
    name = "model.layers.0.mlp.down_proj.weight"
    w.current_tensor = name
    w.grid.show_tensor(name)
    m = w.grid.tmodel
    check("grid shows tensor", (m.rowCount(), m.columnCount()) == (896, 4864))
    before = st.as_2d(name)[2, 3].item()
    w.grid.selectionModel().select(m.index(2, 3), w.grid.selectionModel().SelectionFlag.ClearAndSelect)
    w.grid._cells_edit("set", 0.0)
    check("delete cell", st.as_2d(name)[2, 3].item() == 0 and m.is_edited(2, 3))
    w.undo()
    check("undo", st.as_2d(name)[2, 3].item() == before)
    w.redo()
    check("redo", st.as_2d(name)[2, 3].item() == 0)

    # bulk prune -> differs from original in compare mode
    w.apply_edit({"op": "random_zero", "targets": [n for n in st.names() if ".mlp." in n and n.split(".")[2] in "01234567"],
                  "fraction": 0.3, "seed": 7, "label": "smoke: delete 30% of eight MLPs"})
    out = ask(w, "What is the capital of France?", compare=True)
    check("compare differs", out["edited"] != out["original"] and "Paris" in out["original"],
          " | ".join(f"{k}: {v[-90:]!r}" for k, v in out.items()))

    # save / revert / load preset in the user folder
    ud = user_preset_dir()
    check("presets go to user folder", str(ud).startswith(str(TMP)), str(ud))
    snap = st.params["model.layers.3.mlp.up_proj.weight"].clone()
    w.chat.seed.setValue(7)
    QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (str(ud / "t1"), ""))
    w.save_preset()
    check("preset saved", (ud / "t1.json").exists())
    w.revert_all()
    w.chat.seed.setValue(1)
    w.load_preset_file(ud / "t1.json")
    check("preset reload exact", torch.equal(st.params["model.layers.3.mlp.up_proj.weight"], snap)
          and w.chat.seed.value() == 7 and len(st.edits) == 2,
          f"seed={w.chat.seed.value()} edits={len(st.edits)}")

    # a preset that fails halfway must change nothing and not claim success
    bad = ud / "bad.json"
    bad.write_text(json.dumps({"weightpad_preset": 1, "model": st.model_id, "chat": {"seed": 999}, "edits": [
        {"op": "cells", "tensor": name, "mode": "set", "value": 0, "ranges": [[0, 1, 0, 1]]},
        {"op": "bogus", "targets": [name]}]}))
    n_dialogs = len(dialogs)
    kept = list(st.edits)
    kept_val = st.params["model.layers.3.mlp.up_proj.weight"].clone()
    w.load_preset_file(bad)
    check("bad preset rejected cleanly",
          len(dialogs) == n_dialogs + 1 and st.edits == kept and w.chat.seed.value() != 999
          and torch.equal(st.params["model.layers.3.mlp.up_proj.weight"], kept_val)
          and "Loaded preset" not in w.statusBar().currentMessage(),
          f"dialogs+{len(dialogs) - n_dialogs} edits={len(st.edits)} originals={len(st.originals)} "
          f"seed={w.chat.seed.value()} status={w.statusBar().currentMessage()[:40]!r}")
    (ud / "junk.json").write_text("{not json")
    w.load_preset_file(ud / "junk.json")
    check("junk preset rejected", dialogs[-1][0] == "critical")

    # example presets from the menu
    w.examples_menu.aboutToShow.emit()
    acts = [a for a in w.examples_menu.actions() if a.isEnabled() and not a.isSeparator() and a is not w.a_presets]
    check("example presets listed", len(acts) == 8, ", ".join(a.text() for a in acts))
    acts[0].trigger()
    check("example preset applies", len(st.edits) == 1 and "Loaded preset" in w.statusBar().currentMessage())

    # the tabs and the experiments; the weights must be the same afterwards
    kept = {n: st.params[n].clone() for n in (name, "model.layers.3.mlp.up_proj.weight", "model.norm.weight")}
    for view in w.center.views():
        w.center.show_view(view)
        settle(1.5)
    check("every tab opens", w.center.views()[-1].isVisible())
    w.center.show_view(w.changes)
    wait(lambda: not st.busy_reason and w.changes.changes.ready)
    check("What changed lists the changed tensors", len(w.changes.table.changes.rows) == len(st.edited_names()),
          f"{len(st.edited_names())} tensors")
    page = w.experiments.pages["sweep"]
    w.open_experiment("sweep")
    page.scope.choose("layer")
    page.values.setText("5, 10")
    page.start()
    wait(lambda: page.job is None and page.state in ("confirm", "results", "setup"))
    if page.state == "confirm":
        page._launch()
        wait(lambda: page.job is None)
    check("sweep gives a result", page.result is not None and page.state == "results",
          page.headline() if page.result else f"{page.state}: {page.notice.text()}")
    page.start()
    settle(0.5)
    page.stop()
    wait(lambda: page.job is None)
    check("sweep can be stopped", not st.busy_reason)
    check("experiments put every number back", all(torch.equal(st.params[n], v) for n, v in kept.items())
          and len(st.edits) == 1)
    del kept

    # save as a folder and as .gguf, then reopen the .gguf in the app
    w.quiet_save = True
    w.chat.temp.setValue(0)
    w.chat.max_tokens.setValue(30)
    edited_reply = ask(w, "What is the capital of France?")
    exp = TMP / "export"
    w.save_model(str(exp), "folder")
    while w.exporter:
        QApplication.processEvents()
    check("save as folder writes safetensors", any(exp.glob("*.safetensors")),
          f"files={sorted(p.name for p in exp.glob('*'))[:4]} last dialog={dialogs[-1][1][:80] if dialogs else ''}")
    g = TMP / "edited.gguf"
    w.save_model(str(g), "gguf")
    while w.exporter:
        QApplication.processEvents()
    check("save as .gguf", g.exists() and 0.9e9 < g.stat().st_size < 1.1e9,
          f"{g.stat().st_size / 1e9:.2f} GB" if g.exists() else (dialogs[-1][1][:120] if dialogs else ""))
    w.open_model(str(g), confirm=False)
    while w.loader:
        QApplication.processEvents()
    w.chat.temp.setValue(0)
    w.chat.max_tokens.setValue(30)
    r = ask(w, "What is the capital of France?")
    check("saved .gguf answers like the edited model", r["edited"] == edited_reply["edited"])
    check("saved .gguf reopens and chats", w.store.model_id == str(g.resolve()) and "Paris" in r["edited"],
          r["edited"][-80:].replace("\n", " "))
    w.close_model()
    check("close model frees memory", not w.store.loaded)
    app.quit()


def main():
    app = QApplication(sys.argv)
    theme.apply(app, "dark")
    w = WM.MainWindow(start_card=False)
    w.show()

    def wait_loaded():
        if w.loader:
            return QTimer.singleShot(200, wait_loaded)
        try:
            run(w, app)
        except Exception as ex:  # noqa: BLE001
            check("no crash", False, f"{type(ex).__name__}: {ex}")
            app.quit()

    QTimer.singleShot(200, wait_loaded)
    app.exec()
    print(f"\n{'ALL PASSED' if not failures else f'{len(failures)} FAILED: ' + ', '.join(failures)}")
    w.close()  # saves its settings now, before the temp folder is removed
    w.settings.sync()
    w = None  # noqa: F841 - drop the window before deleting its settings folder
    shutil.rmtree(TMP, ignore_errors=True)  # includes the ~2 GB export
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
