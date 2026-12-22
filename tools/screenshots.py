# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Make the README's pictures: the real app with the real default model, offscreen.

Usage (from the project root; needs about 3 GB of free memory and two minutes):
    QT_QPA_PLATFORM=offscreen .venv/bin/python tools/screenshots.py [OUT_DIR]

Writes start.png, chat-compare.png, answer-form.png, experiments.png and map.png.
Settings and presets go to a temporary folder in ~/.cache that is deleted afterwards.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
_CACHE = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
_CACHE.mkdir(parents=True, exist_ok=True)
TMP = Path(tempfile.mkdtemp(prefix="weightpad-shots-", dir=_CACHE))
os.environ["XDG_DATA_HOME"] = str(TMP)
os.environ["XDG_CONFIG_HOME"] = str(TMP / "config")
os.environ.setdefault("QT_SCALE_FACTOR", "2")  # sharp letters on every screen

from PySide6.QtCore import QItemSelection, QItemSelectionModel, QPoint, QRect, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from _common import answer_questions  # noqa: E402
from weightpad import theme  # noqa: E402
from weightpad.main import MainWindow  # noqa: E402
from weightpad.preset_io import example_presets  # noqa: E402

SIZE = (1280, 800)
QUESTION = "Write one sentence about the sea."


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "docs" / "screenshots")
    out.mkdir(parents=True, exist_ok=True)
    app = QApplication(sys.argv)
    answer_questions()  # closing the window with edits in place asks about them
    theme.apply(app, "dark")
    w = MainWindow(start_card=False)
    w.resize(*SIZE)
    w.show()

    def settle(seconds=0.5):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.005)

    def wait(until, seconds=900):
        end = time.monotonic() + seconds
        while not until():
            if time.monotonic() > end:
                raise TimeoutError("waited too long")
            settle(0.05)

    def shot(name, view):
        w.center.show_view(view)
        settle(1.5)
        wait(lambda: not w.store.busy_reason)
        w.toast.hide()
        app.focusWidget() and app.focusWidget().clearFocus()
        settle()
        w.grab().save(str(out / f"{name}.png"))
        print("saved", out / f"{name}.png", flush=True)

    def preset(part):
        w.load_preset_file(next(p for p, _ in example_presets() if part in p.stem))

    def ask(question):
        w.chat.temp.setValue(0)
        w.chat.max_tokens.setValue(60)
        w.chat.input.setText(question)
        w.chat.send()
        wait(lambda: not w.chat.busy())

    def show_tensor(name, row, column):
        w.tree.expand(w.proxy.mapFromSource(w.tree_items[name].index()).parent())
        w.open_tensor(name)
        settle()
        w.grid.setCurrentIndex(w.grid.tmodel.index(row, column))

    def run():
        if w.loader:
            return QTimer.singleShot(200, safe_run)
        w.welcome.close_overlay()

        # one number out of 494 million, and what it does to the chat
        preset("one-number")
        edit = w.store.edits[0]
        row, _, column, _ = edit["ranges"][0]
        show_tensor(edit["tensor"], row, column)
        w.a_compare.setChecked(True)
        ask(QUESTION)
        shot("chat-compare", w.numbers)

        # the same edit, layer by layer: the whole page, in a taller window
        w.resize(SIZE[0], 1180)
        w.open_experiment("lens")
        lens = w.experiments.pages["lens"]
        lens.start()
        wait(lambda: lens.job is None and lens.result)
        settle(1.5)
        app.focusWidget() and app.focusWidget().clearFocus()
        end = lens.hint.mapTo(lens, QPoint(0, lens.hint.height())).y()
        lens.grab(QRect(0, 0, lens.width(), end + 16)).save(str(out / "answer-form.png"))
        print("saved", out / "answer-form.png", flush=True)
        w.resize(*SIZE)

        # a few edits and a normal chat
        w.a_compare.setChecked(False)
        w.chat.clear()
        preset("knock-out-head")
        name = "model.layers.0.self_attn.o_proj.weight"
        show_tensor(name, 4, 66)
        g = w.grid
        g.selectionModel().select(QItemSelection(g.tmodel.index(2, 65), g.tmodel.index(5, 68)),
                                  QItemSelectionModel.ClearAndSelect)
        g._cells_edit("set", 0.0)
        ask("What is the capital of France?")
        ask(QUESTION)
        shot("start", w.numbers)

        # which layers matter most, and the map coloured by it
        # (the smallest model here: this edit changes every table, so the original of each has to be kept as well)
        w.revert_all()
        opened = []
        w.edits.load_preset_file(next(p for p, _ in example_presets() if "smallest-thirty" in p.stem), sure=True,
                                 then=lambda: opened.append(True))
        wait(lambda: opened)
        w.open_experiment("layers")
        page = w.experiments.pages["layers"]
        page.start()
        wait(lambda: page.job is None and page.state != "timing")
        if page.state == "confirm":
            page._launch()
            wait(lambda: page.job is None)
        shot("experiments", w.experiments)
        shot("map", w.map)
        app.quit()

    def safe_run():
        try:
            run()
        except Exception:  # noqa: BLE001 - never leave a hidden app running
            import traceback
            traceback.print_exc()
            app.exit(1)

    QTimer.singleShot(200, safe_run)
    app.exec()
    w.close()
    w.settings.sync()
    w = None  # noqa: F841 - drop the window before deleting its settings folder
    shutil.rmtree(TMP, ignore_errors=True)


if __name__ == "__main__":
    main()
