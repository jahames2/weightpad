# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Measure what docs/blend-story/README.md tells: three real pairs of models, blended and asked 40 + 40 questions.

    python tools/blend_story.py              every pair, with both lists of questions (about 40 minutes)
    python tools/blend_story.py weightpad    the first pair again, with the app's own test (about 25 minutes)

The models have to be downloaded already. The first way asks 20 questions at once, which is much faster than the app
and can change a word here and there. The second way is exactly what the page “Blend two models” does. Everything goes
to docs/blend-story/results.json, and what is in there already isn't measured again. Nothing is chosen by hand.
"""
from __future__ import annotations

import json
import sys
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from weightpad import blend, checks, memory, reference  # noqa: E402
from weightpad.model_store import ModelStore  # noqa: E402
from weightpad.preset_io import write_atomic  # noqa: E402
from weightpad.prompting import model_sampling  # noqa: E402

FOLDER = ROOT / "docs" / "blend-story"
OUT = FOLDER / "results.json"
SECOND = "Qwen/Qwen2.5-0.5B-Instruct"
PAIRS = ["Qwen/Qwen2.5-Coder-0.5B-Instruct", "KingNish/Reasoning-0.5b", "zaydsyed/TactLM-Math-ProcessGRPO-Qwen2.5-0.5B"]
LISTS = ["first", "second"]
SHARES = [0.0, 0.25, 0.5, 0.75, 1.0]  # of the second model
BATCH = 20


def open_pair(name: str) -> ModelStore:
    store = ModelStore()
    store.load(name)
    store.set_second(reference.examine(store, SECOND))
    return store


def distance(store) -> float:
    """How far the two models are apart, as a share of how big the second one's numbers are."""
    apart = size = 0.0
    with store.second.reading() as read:
        for name, p in store.params.items():
            other = read(store.second.partners[name]).to(p.dtype)
            apart += float((p.data - other).double().square().sum())
            size += float(other.double().square().sum())
    return (apart / size) ** 0.5


def ask(store, wanted: checks.CheckList) -> list[dict]:
    """The model's favourite reply to every question, a batch at a time."""
    tok = store.tokenizer
    tok.padding_side = "left"
    texts = [tok.apply_chat_template([{"role": "user", "content": c.question}], add_generation_prompt=True,
                                     tokenize=False) for c in wanted.checks]
    order, answers = sorted(range(len(texts)), key=lambda i: len(texts[i])), {}
    for start in range(0, len(order), BATCH):
        part = order[start:start + BATCH]
        inputs = tok([texts[i] for i in part], return_tensors="pt", padding=True, add_special_tokens=False)
        out = store.model.generate(
            **inputs, max_new_tokens=wanted.reply_tokens, max_length=None, do_sample=False, temperature=None,
            top_p=None, top_k=None, repetition_penalty=model_sampling(store.model)["repetition_penalty"],
            pad_token_id=tok.pad_token_id)
        for i, reply in zip(part, out[:, inputs["input_ids"].shape[1]:]):
            text = tok.decode(reply, skip_special_tokens=True).strip()
            answers[i] = {"passed": checks.judge(wanted.checks[i], text).passed, "text": text}
    return [answers[i] for i in range(len(texts))]


def save(data: dict):
    write_atomic(OUT, json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def main():
    memory.tune_allocator()
    data = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {"pairs": {}}
    lists = {name: checks.ready(checks.read_checks(FOLDER / f"{name}.json")) for name in LISTS}
    if sys.argv[1:] == ["weightpad"]:
        store, wanted = open_pair(PAIRS[0]), lists["first"]
        before = store.weights_key
        result = blend.run_blend(store, wanted, progress=lambda done, of, text: print(done, of, text, flush=True))
        assert store.weights_key == before, "the open model should be as it was"
        data["in_weightpad"] = {"open": PAIRS[0], "second": SECOND, "reply_tokens": wanted.reply_tokens,
                                **result.to_dict()}
        save(data)
        print(blend.finding(result))
        return
    for pair in PAIRS:
        found = data["pairs"].setdefault(pair, {})
        missing = [(name, share) for name in LISTS for share in SHARES if str(share) not in found.get(name, {})]
        if not missing and "distance" in found:
            continue
        store = open_pair(pair)
        found["distance"] = round(distance(store), 4)
        for name, share in missing:
            with store.second_weights(share=share) if share else nullcontext(), torch.inference_mode():
                answers = ask(store, lists[name])
            found.setdefault(name, {})[str(share)] = answers
            save(data)
            print(pair, name, share, sum(a["passed"] for a in answers), "of", len(answers), flush=True)
        save(data)


if __name__ == "__main__":
    main()
