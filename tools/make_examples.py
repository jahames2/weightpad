# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Regenerate the bundled example presets in weightpad/examples/.

Usage (from the project root):
    .venv/bin/python tools/make_examples.py                    write the presets again; quick, opens no model
    .venv/bin/python tools/make_examples.py --measure [MODEL]  first measure them with the real, downloaded models

What the presets claim comes from tools/example_measurements.json, which --measure writes: the score of each
preset next to the untouched model's, how many numbers it changes, and what both models answer to three fixed
prompts. In a description {change} stands for the measured change of the score, {share} for the share of the
numbers that change, and every text in “quotes” has to be in the measured answers of that preset or of the
untouched model, or be the name of another example. tests/test_examples.py checks that, and that no preset was
edited after it was measured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from weightpad import memory, models, scoring  # noqa: E402
from weightpad.model_store import ModelStore, is_norm, layer_of  # noqa: E402
from weightpad.preset_io import make_preset, write_atomic, write_preset  # noqa: E402

OUT_DIR = ROOT / "weightpad" / "examples"
MEASUREMENTS = ROOT / "tools" / "example_measurements.json"
CHAT = {"max_tokens": 200, "temperature": 0.7, "seed": 42}
REPLY_TOKENS = 60
SAMPLE_CHARS = 220  # a longer answer is shortened in the preset; the measurements keep all of it
THREADS = 4
SPARE = 1.5e9  # bytes that have to stay free next to a model while measuring

QWEN = models.DEFAULT_MODEL
SMOL, SMOL_360 = "HuggingFaceTB/SmolLM2-135M-Instruct", "HuggingFaceTB/SmolLM2-360M-Instruct"
# The parts of each model's settings that decide which tensors it has and how big they are.
SHAPES = {
    QWEN: ("qwen2", dict(vocab_size=151936, hidden_size=896, intermediate_size=4864, num_hidden_layers=24,
                         num_attention_heads=14, num_key_value_heads=2)),
    SMOL: ("llama", dict(vocab_size=49152, hidden_size=576, intermediate_size=1536, num_hidden_layers=30,
                         num_attention_heads=9, num_key_value_heads=3)),
    SMOL_360: ("llama", dict(vocab_size=49152, hidden_size=960, intermediate_size=2560, num_hidden_layers=32,
                             num_attention_heads=15, num_key_value_heads=5)),
}


@dataclass(frozen=True)
class Example:
    key: str           # file name; the number decides the order
    model: str
    name: str
    description: str
    sample: int        # which of the three prompts the browser shows
    build: Callable[[ModelStore], list[dict]]


def outline(model_id: str) -> ModelStore:
    """The model's tensors with their names and sizes, but without any numbers."""
    from transformers import AutoConfig, AutoModelForCausalLM

    kind, sizes = SHAPES[model_id]
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(AutoConfig.for_model(kind, tie_word_embeddings=True, **sizes))
    store = ModelStore()
    store.attach(model, None, model_id)
    return store


# ------------------------------------------------------------------- choosing tensors
def parts(store, *words, layers=None) -> list[str]:
    """Tensors whose names contain one of the words, without normalisation tensors."""
    return [n for n in store.names() if any(w in n for w in words) and not is_norm(n)
            and (layers is None or layer_of(n) in layers)]


def weights(store, *words, layers=None) -> list[str]:
    return [n for n in parts(store, *words, layers=layers) if n.endswith(".weight")]


# ------------------------------------------------------------------------- the edits
def mild_prune(store):
    return [{"op": "prune", "targets": weights(store, ".mlp."), "fraction": 0.2,
             "label": "Prune smallest 20% of every MLP weight"}]


def noise_ladder(store):
    ladder, n_layers = [], store.num_layers()
    for L in range(n_layers):
        strength = round(0.02 + (0.5 - 0.02) * L / max(1, n_layers - 1), 4)
        ladder.append({"op": "noise", "targets": parts(store, "", layers=[L]), "strength": strength,
                       "seed": 1000 + L,
                       "label": f"Layer {L}: noise strength {strength:g}"})
    return ladder


def knock_out_head(store):
    o_proj, head_dim = "model.layers.0.self_attn.o_proj.weight", store.head_info()[1]
    return [{"op": "cells", "tensor": o_proj, "mode": "set", "value": 0.0,
             "ranges": [[0, store.as_2d(o_proj).shape[0], 0, head_dim]],
             "label": "Layer 0, attention head 0: output set to 0"}]


def zero_mid_mlp(store):
    mid = store.num_layers() // 2
    return [{"op": "fill", "targets": weights(store, ".mlp.", layers=[mid]), "value": 0.0,
             "label": f"Layer {mid}: MLP set to 0"}]


def skip_layer(layer: int):
    """A layer adds the results of its attention and its MLP to what came in; now it adds nothing."""
    def build(store):
        return [{"op": "fill", "targets": weights(store, "o_proj", "down_proj", layers=[layer]), "value": 0.0,
                 "label": f"Skip layer {layer}: what it adds is set to 0"}]
    return build


def one_number(tensor: str, row: int, col: int):
    def build(_store):
        return [{"op": "cells", "tensor": tensor, "mode": "set", "value": 0.0, "ranges": [[row, row + 1, col, col + 1]],
                 "label": f"{tensor}: row {row}, column {col} set to 0"}]
    return build


def halve_final_norm(_store):
    return [{"op": "scale", "targets": ["model.norm.weight"], "factor": 0.5, "label": "Final norm × 0.5"}]


def louder_mlps(store):
    return [{"op": "scale", "targets": weights(store, "down_proj"), "factor": 1.5,
             "label": "Output of every MLP × 1.5"}]


def double_and_halve(store):
    """Each pair is multiplied together in the model, so × 2 and × 0.5 cancel out, exactly, as they are powers of 2."""
    double, half = ("up_proj", "q_proj", "o_proj"), ("down_proj", "k_proj", "v_proj")
    return [{"op": "scale", "targets": weights(store, *double), "factor": 2.0,
             "label": "up, query and output matrices × 2"},
            {"op": "scale", "targets": weights(store, *half), "factor": 0.5,
             "label": "down, key and value matrices × 0.5"}]


def random_one_percent(store):
    return [{"op": "random_zero", "targets": weights(store, ".mlp.", ".self_attn."), "fraction": 0.01, "seed": 1,
             "label": "Random 1% of every layer's numbers set to 0"}]


def prune_layers(fraction: float):
    def build(store):
        return [{"op": "prune", "targets": weights(store, ".mlp.", ".self_attn."), "fraction": fraction,
                 "label": f"Smallest {fraction:.0%} of every layer's numbers set to 0"}]
    return build


def noisy_embeddings(store):
    return [{"op": "noise", "targets": weights(store, "embed_tokens"), "strength": 0.3, "seed": 1,
             "label": "Word table: noise strength 0.3"}]


def noisy_layers(first: int, last: int):
    def build(store):
        return [{"op": "noise", "targets": weights(store, ".mlp.", ".self_attn.", layers=range(first, last + 1)),
                 "strength": 0.3, "seed": 1, "label": f"Layers {first} to {last}: noise strength 0.3"}]
    return build


EXAMPLES = [
    Example("01-mild-prune-mlp", QWEN, "Mild prune: 20% of MLP numbers",
            "Sets the smallest 20% of the numbers in every MLP matrix to 0, {share} of the whole model. On our test "
            "texts the model {change}, but it still gets all three test questions right; only the wording of two "
            "answers changed.", 1, mild_prune),
    Example("02-noise-ladder", QWEN, "Noise ladder",
            "Adds random noise to every layer, from 0.02 in layer 0 up to 0.5 in the last one. In our test all three "
            "answers turned into gibberish, and on our test texts the model {change}.", 1, noise_ladder),
    Example("03-knock-out-head", QWEN, "Knock out layer 0, attention head 0",
            "Silences one of the 14 attention heads in the first layer. All three test questions still got good "
            "answers, two of them in other words, but on our test texts the model {change}. That is a lot for one "
            "head out of 336.", 1, knock_out_head),
    Example("04-zero-mid-layer-mlp", QWEN, "Remove a middle layer's MLP",
            "Sets the MLP of layer 12 to 0. On our test texts the model {change}, and it still knows the capital of "
            "France. But asked about three apples, it introduced itself instead of counting: “Hello! "
            "I'm Qwen”.", 1, zero_mid_mlp),
    Example("05-one-number", QWEN, "One number out of 494 million",
            "Sets a single number in layer 2 to 0 and leaves the other 494 million alone. On our test texts the model"
            " {change}, and none of our three test questions got a fitting answer. A few numbers matter far more than"
            " all the rest.", 1, one_number("model.layers.2.mlp.down_proj.weight", 62, 813)),
    Example("06-skip-middle-layer", QWEN, "Skip layer 11",
            "Skips layer 11 of 24 completely. In our test all three answers were still fine, two of them much "
            "shorter than before, and on our test texts the model {change}. Some layers in the middle are hardly "
            "missed.", 1, skip_layer(11)),
    Example("07-same-words-less-sure", QWEN, "Same words, less sure",
            "Halves the 896 numbers of the very last normalisation. The model's favourite next word stays the same, "
            "so all three test answers were identical, but it is far less sure of it: on our test texts the model "
            "{change}. In the chat, where some luck is involved, you may notice it.", 1, halve_final_norm),
    Example("08-louder-mlps", QWEN, "Turn every MLP up",
            "Makes the output of every MLP one and a half times as strong. On our test texts the model {change}, and "
            "its reasoning slips: with three apples and one eaten, it concludes that "
            "one is left.", 2, louder_mlps),
    Example("09-double-and-halve", SMOL, "Big change, no effect",
            "Doubles half of the matrices in every layer and halves the ones they work together with. That changes "
            "{share} of all numbers, yet the two cancel out exactly: all three test answers were identical, and the "
            "model {change}. What counts is how the numbers work together.", 1, double_and_halve),
    Example("10-random-one-percent", SMOL, "Lose a random 1%",
            "Sets a random 1% of every layer's numbers to 0. On our test texts the model {change}. It still knows the"
            " capital of France, but the apple question sends it round in circles. Compare it with “Lose the smallest"
            " 30%”.", 2, random_one_percent),
    Example("11-smallest-thirty-percent", SMOL, "Lose the smallest 30%",
            "Sets the smallest 30% of every layer's numbers to 0. That is 30 times as many as in “Lose a random 1%”, "
            "yet the damage isn't 30 times as big: on our test texts the model {change}. It does start to repeat "
            "itself.", 0, prune_layers(0.3)),
    Example("12-noisy-word-table", SMOL, "Noise in the word table",
            "Adds noise only to the table that turns words into numbers. The sentences still sound like English, but "
            "the facts are gone: the capital of France becomes “St. Louis Cathedral”. On our test texts the model "
            "{change}.", 0, noisy_embeddings),
    Example("13-noise-in-first-layers", SMOL_360, "Noise in the first four layers",
            "Adds noise of strength 0.3 to layers 0 to 3 of 32. On our test texts the model {change}, and it no "
            "longer answers any of our three questions. An early mistake is passed on through all later layers. "
            "Compare it with the same noise in the last four layers.", 0, noisy_layers(0, 3)),
    Example("14-noise-in-last-layers", SMOL_360, "The same noise in the last four layers",
            "The same strength of noise as in “Noise in the first four layers”, but in layers 28 to 31. All three "
            "test questions still got good answers, and on our test texts the model {change}. Late layers have less "
            "left to spoil.", 1, noisy_layers(28, 31)),
    Example("15-lose-half", SMOL_360, "Keep only the largest half",
            "Sets the smaller half of every layer's numbers to 0. That is too much for this model: all three test "
            "answers were scraps of words, and on our test texts the model {change}.", 0, prune_layers(0.5)),
    Example("16-skip-last-layer", SMOL_360, "Skip the last layer",
            "Skips the last of 32 layers. The model still writes good English and knows the capital of France, but it"
            " can't count any more: “three minus one, which is three”. On our test texts the model "
            "{change}.", 2, skip_layer(31)),
]


# ------------------------------------------------------------------------- measuring
def edits_hash(edits: list[dict]) -> str:
    return hashlib.blake2b(json.dumps(edits, sort_keys=True).encode(), digest_size=8).hexdigest()


def reply(store, prompt: str) -> str:
    """The model's favourite answer. Ends with … if it was still going on."""
    from weightpad.sweep import write_reply

    steps = []
    text = write_reply(store, prompt, REPLY_TOKENS, cancel=lambda: steps.append(1))
    return text + " …" if len(steps) >= REPLY_TOKENS else text


def look(store, lease=None) -> dict:
    score = scoring.perplexity(store, lease=lease)
    return {"confusion": None if score.broken else round(score.perplexity, 3),
            "loss": None if score.broken else round(score.loss, 5),
            "replies": [] if score.broken else [reply(store, p) for p in scoring.score_prompts()]}


def measure(model_id: str) -> tuple[dict, dict]:
    """The untouched model, and each of its examples by key."""
    from weightpad.diff import diff_all

    params = next(m.params for m in models.CATALOG if m.model_id == model_id)
    free = models.meminfo()
    if free and free[1] < models.ram_needed(params) + SPARE:
        sys.exit(f"{model_id} needs {models.gb(models.ram_needed(params) + SPARE)} of free memory to be measured, "
                 f"but only {models.gb(free[1])} is free. Close other programs, then try again.")
    store = ModelStore()
    store.load(model_id)
    if {n: p.shape for n, p in store.params.items()} != {n: p.shape for n, p in outline(model_id).params.items()}:
        sys.exit(f"The tensors of {model_id} aren't those in SHAPES.")
    original, found = look(store), {}
    print(model_id, original, flush=True)
    for example in (e for e in EXAMPLES if e.model == model_id):
        edits = example.build(store)
        with store.trial() as use:
            use(edits)
            changed = sum(d.changed for d in diff_all(store))
            found[example.key] = {"edits": edits_hash(edits), "changed": changed, **look(store)}
        print(example.key, found[example.key], flush=True)
    return {"numbers": store.total_numbers(), **original}, found


def save_measurements(chosen: list[str]) -> None:
    memory.tune_allocator()
    torch.set_num_threads(THREADS)
    data = json.loads(MEASUREMENTS.read_text(encoding="utf-8")) if MEASUREMENTS.exists() else {}
    prompts, texts = scoring.score_prompts(), scoring.text_hash(scoring.score_texts())
    if data.get("prompts") != prompts or data.get("texts") != texts or data.get("reply_tokens") != REPLY_TOKENS:
        data = {}  # measured in another way, so nothing can be kept
    originals, found = data.get("models", {}), data.get("presets", {})
    for model_id in chosen:
        originals[model_id], new = measure(model_id)
        found.update(new)
        known = {e.key for e in EXAMPLES}
        data = {"about": "Written by tools/make_examples.py --measure. confusion: scoring.perplexity on the texts in "
                         "weightpad/score_set.json; null means that the model broke down. replies: the model's "
                         "favourite answer to each prompt; … at the end means it was cut off there.",
                "texts": texts, "reply_tokens": REPLY_TOKENS, "prompts": prompts, "models": originals,
                "presets": {key: found[key] for key in sorted(found) if key in known}}
        write_atomic(MEASUREMENTS, json.dumps(data, indent=1, ensure_ascii=False) + "\n")


# --------------------------------------------------------------------------- writing
def shorten(text: str) -> str:
    if len(text) <= SAMPLE_CHARS:
        return text
    cut = text[:SAMPLE_CHARS]
    return (cut.rsplit(None, 1)[0] if " " in cut[-40:] else cut).rstrip() + " …"


def share_text(part: float) -> str:
    return f"{part:.0%}" if part >= 0.095 else f"{part:.1%}"


def preset(example: Example, store: ModelStore, data: dict) -> dict:
    """The finished preset, with its claims filled in from the measurements."""
    edits, found, original = example.build(store), data["presets"][example.key], data["models"][example.model]
    if found["edits"] != edits_hash(edits):
        sys.exit(f"{example.key} was changed after it was measured. Run this with --measure {example.model}.")
    rise = None if found["loss"] is None else found["loss"] - original["loss"]
    measured = {"times_as_confused": None if rise is None else round(math.exp(rise), 3)}
    if found["replies"]:
        measured["sample"] = {"prompt": data["prompts"][example.sample],
                              "before": shorten(original["replies"][example.sample]),
                              "after": shorten(found["replies"][example.sample])}
    text = example.description.format(change=scoring.confusion_change(rise),
                                      share=share_text(found["changed"] / original["numbers"]))
    return {**make_preset(example.model, edits, dict(CHAT), example.name, text), "measured": measured}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measure", nargs="*", metavar="MODEL", choices=list(SHAPES),
                    help="measure these models first (without a name: all three, one after the other)")
    args = ap.parse_args()
    if args.measure is not None:
        save_measurements(args.measure or list(SHAPES))
    data = json.loads(MEASUREMENTS.read_text(encoding="utf-8"))
    outlines = {model_id: outline(model_id) for model_id in SHAPES}
    for example in EXAMPLES:
        if example.key not in data["presets"]:
            print(f"left out {example.key}: it has to be measured first, with --measure {example.model}")
            continue
        print("wrote", write_preset(OUT_DIR / f"{example.key}.json", preset(example, outlines[example.model], data)))


if __name__ == "__main__":
    main()
