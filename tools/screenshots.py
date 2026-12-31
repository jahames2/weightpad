# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Make the README's pictures: the real app with real models, offscreen.

Usage (from the project root; needs about 5 GB of free memory and three minutes):
    QT_QPA_PLATFORM=offscreen .venv/bin/python tools/screenshots.py [OUT_DIR]

Writes start.png, chat-compare.png, answer-form.png, checks.png, experiments.png, map.png, two-models.png, words.png,
received.png, share.png and stuck.png. share.png has the edits inside, like every picture shared from WeightPad.
Qwen/Qwen2.5-0.5B-Instruct, Qwen/Qwen2.5-0.5B, HuggingFaceTB/SmolLM2-360M-Instruct and
HuggingFaceTB/SmolLM2-135M-Instruct have to be downloaded already.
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
from weightpad import reference, theme  # noqa: E402
from weightpad.checks import Check, CheckList  # noqa: E402
from weightpad.main import MainWindow  # noqa: E402
from weightpad.preset_io import example_presets  # noqa: E402
from weightpad.share_view import png_with_edits  # noqa: E402

SIZE = (1280, 800)
QUESTION = "Write one sentence about the sea."
TRAINED, BASE, SMALL = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-0.5B", "HuggingFaceTB/SmolLM2-360M-Instruct"
SMALLEST = "HuggingFaceTB/SmolLM2-135M-Instruct"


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

    def ask(question, tokens=60):
        w.chat.temp.setValue(0)
        w.chat.max_tokens.setValue(tokens)
        w.chat.input.setText(question)
        w.chat.send()
        wait(lambda: not w.chat.busy())

    def open_model(model_id):
        opened = []
        w.models.open_model(model_id, then=lambda: opened.append(True), confirm=False)
        wait(lambda: opened)

    def page_shot(name, key, last=lambda page: page.hint):
        """Run an experiment and take its page only, down to the last line, or to another part of it."""
        w.open_experiment(key)
        page = w.experiments.pages[key]
        page.start()
        wait(lambda: page.job is None and page.result)
        settle(1.5)
        app.focusWidget() and app.focusWidget().clearFocus()
        end = last(page).mapTo(page, QPoint(0, last(page).height())).y()
        page.grab(QRect(0, 0, page.width(), end + 16)).save(str(out / f"{name}.png"))
        print("saved", out / f"{name}.png", flush=True)
        return page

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
        page_shot("answer-form", "lens")

        # your own checks: what the same edit broke, with the chat narrow so that the replies stand side by side
        w.a_compare.setChecked(False)
        w.experiments.pages["checks"].show_list(CheckList([
            Check("What is the capital of France?", answers=["Paris"]),
            Check("What color is the sky on a clear day?", answers=["blue"]),
            Check("I have three apples and eat one. How many are left?", answers=["2", "two"])], reply_tokens=40))
        page_shot("checks", "checks")
        w.resize(*SIZE)

        # a few edits and a normal chat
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

        # a trained model beside the one it was trained from, and what the training changed
        w.chat.clear()
        open_model(TRAINED)
        w.comparison.compare_with(reference.examine(w.store, BASE))
        w.a_compare.setChecked(True)
        ask("Give me three names for a cat.")
        w.center.show_view(w.changes)
        wait(lambda: w.changes.changes.ready and w.changes.places.ready)
        shot("two-models", w.changes)
        w.a_stop_comparing.trigger()
        w.a_compare.setChecked(False)

        # which instruction the answer depended on
        open_model(SMALL)
        page_shot("words", "influence")

        # the exact text of a question, and the first of the wrong formats
        open_model(TRAINED)
        w.resize(SIZE[0], 1180)
        page_shot("received", "received", lambda page: page.cards[1])

        # an experiment to share, with its edits inside the file
        open_model(SMALLEST)
        preset("noisy-word-table")
        page = page_shot("share", "share")
        (out / "share.png").write_bytes(png_with_edits(page.result, "dark"))

        # a reply that got stuck, without any edits
        w.revert_all()
        w.chat.clear()
        w.chat.settings_card.rows["repetition_penalty"].box.setValue(1)
        w.chat.instructions.set_text("")
        ask("Write a short poem about rain.", tokens=100)
        settle(1.5)
        reply = w.chat.panes["edited"].bubbles()[-1]
        top, end = (reply.mapTo(w.chat, QPoint(0, y)).y() for y in (0, reply.height()))
        w.chat.grab(QRect(0, top - 8, w.chat.width(), end - top + 16)).save(str(out / "stuck.png"))
        print("saved", out / "stuck.png", flush=True)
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
