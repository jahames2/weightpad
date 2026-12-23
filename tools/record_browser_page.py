# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Record the answers for the web page in docs/, where people can break a model without installing anything.

Usage (from the project root, takes about 15 minutes and needs Qwen2.5 0.5B downloaded):
    .venv/bin/python tools/record_browser_page.py

It deletes numbers the way Bulk tools does with “Whole model”, asks the same questions each time, and writes what the
model said to docs/recordings.js. Nothing is chosen or corrected by hand, so the page shows whatever comes out.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from make_examples import REPLY_TOKENS, THREADS, reply  # noqa: E402

from weightpad import memory, models, scoring  # noqa: E402
from weightpad.model_store import ModelStore, is_norm  # noqa: E402
from weightpad.preset_io import write_atomic  # noqa: E402

OUT = ROOT / "docs" / "recordings.js"
MODEL = models.DEFAULT_MODEL
QUESTIONS = ["What is the capital of France?", "I have three apples and I eat one. How many are left?",
             "How do I make a cup of tea?", "Write a two-line poem about the moon."]
SMALLEST = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
RANDOM = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1, 0.2]
SEED = 1
# The part of a table that the page shows. The example “One number out of 494 million” deletes row 62, column 813.
TABLE, ROWS, COLUMNS = "model.layers.2.mlp.down_proj.weight", (60, 66), (809, 817)


def main():
    memory.tune_allocator()
    torch.set_num_threads(THREADS)
    store = ModelStore()
    store.load(MODEL)
    tables = [n for n in store.names() if not is_norm(n)]  # what Bulk tools changes unless told otherwise

    def numbers() -> list[float]:
        return store.as_2d(TABLE)[slice(*ROWS), slice(*COLUMNS)].flatten().tolist()

    def look(name: str) -> dict:
        score = scoring.perplexity(store)
        out = {"loss": None if score.broken else round(score.loss, 4), "replies": [reply(store, q) for q in QUESTIONS]}
        print(name, out, flush=True)
        return out

    before = numbers()
    data = {"about": "Written by tools/record_browser_page.py. loss: scoring.perplexity on weightpad/score_set.json. "
                     "replies: the model's favourite answer to each question; … at the end means it was cut off there.",
            "model": MODEL, "total": store.total_numbers(), "reply_tokens": REPLY_TOKENS, "seed": SEED,
            "table": TABLE, "rows": ROWS, "columns": COLUMNS, "numbers": [float(f"{x:.3g}") for x in before],
            "typical": round(store.as_2d(TABLE).abs().median().item(), 4),
            "questions": QUESTIONS, "original": look("original"), "smallest": [], "random": [], "one": []}
    with store.trial() as use:
        for way, edit, shares in (("smallest", {"op": "prune"}, SMALLEST),
                                  ("random", {"op": "random_zero", "seed": SEED}, RANDOM)):
            for share in shares:
                use([{**edit, "targets": tables, "fraction": share}])
                gone = [i for i, x in enumerate(numbers()) if x == 0]
                data[way].append({"share": share, "gone": gone, **look(f"{way} {share}")})
        for row in range(*ROWS):
            for col in range(*COLUMNS):
                use([{"op": "cells", "tensor": TABLE, "mode": "set", "value": 0.0,
                      "ranges": [[row, row + 1, col, col + 1]]}])
                data["one"].append(look(f"row {row}, column {col}"))
    write_atomic(OUT, f"window.RECORDINGS = {json.dumps(data, indent=1, ensure_ascii=False)};\n")


if __name__ == "__main__":
    main()
