# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Which layers matter most: skip each one in turn and see how much worse the model gets.

A layer works by adding something to what came in, once from its attention part and once from its MLP part.
Skipping it means adding 0 both times. That is done on the fly, without changing or copying any numbers.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch

from .diff import Cancelled, check_cancel
from .scoring import (AnalysisError, Score, confusion_change, encode_passages, is_plain, passage_seconds, perplexity, rise,
                      score_texts, using)


@dataclass
class LayerImportance:
    layer: int
    score: Score          # of the model without this layer
    rise: float | None    # how much the loss went up; below 0 the model did better without it. None if broken
    targets: list[str]    # the tensors that make up what the layer adds

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ImportanceResult:
    baseline: Score | None = None
    layers: list[LayerImportance] = field(default_factory=list)
    cancelled: bool = False  # stopped early: the layers are those finished by then

    def to_dict(self) -> dict:
        return asdict(self)


def unsupported(model) -> str | None:
    """Why layers can't be skipped in this model, as a plain sentence, or None if they can."""
    if model is None:
        return "Open a model first."
    parts = [(getattr(layer.self_attn, "o_proj", None), getattr(layer.mlp, "down_proj", None))
             for layer in model.model.layers] if is_plain(model) else []
    if not parts or any(a is None or b is None for a, b in parts):
        return ("This model is built in a way that WeightPad can't skip layers in. "
                "It works with Llama, Qwen, Mistral, Phi-3 and SmolLM models.")
    return None


def layer_importance(store, lease=None, texts: list[str] | None = None, progress=None, cancel=None,
                     on_layer=None) -> ImportanceResult:
    """Score the model as it is now, then without each of its layers.

    `on_layer(LayerImportance)` is called on this thread after each one. When cancel() returns True, the
    result holds the layers finished so far.
    """
    texts, result = score_texts() if texts is None else list(texts), ImportanceResult()
    with using(store, lease, "The layers are being tested one by one…") as held:
        reason = unsupported(store.model)
        if reason:
            raise AnalysisError(reason)
        layers, names = store.model.model.layers, {id(p): name for name, p in store.params.items()}
        each = len(encode_passages(store, texts))
        total, done = each * (len(layers) + 1), 0

        def measure(name: str) -> Score:
            def report(i, _n, _text):
                if progress:
                    progress(done + i, total, name)

            return perplexity(store, texts, lease=held, cancel=cancel, progress=report)

        try:
            result.baseline = measure("The whole model")
            if result.baseline.broken:
                raise AnalysisError("The model's numbers are already broken (NaN or infinity), so its layers can't "
                                    "be compared. Undo the edit that broke it, then try again.")
            for i, layer in enumerate(layers):
                done += each
                check_cancel(cancel)
                parts, hooks = (layer.self_attn.o_proj, layer.mlp.down_proj), []
                try:
                    for part in parts:
                        hooks.append(part.register_forward_hook(_add_nothing))
                    score = measure(f"Without layer {i}")
                finally:
                    for hook in hooks:
                        hook.remove()
                targets = [names[id(p)] for part in parts for p in part.parameters()]
                result.layers.append(LayerImportance(i, score, rise(score, result.baseline), targets))
                if on_layer:
                    on_layer(result.layers[-1])
        except Cancelled:
            result.cancelled = True
    return result


def estimate_seconds(store, lease=None, cancel=None) -> float:
    """About how long layer_importance() will take, from timing one small step of it."""
    with using(store, lease, "Checking how long the test will take…") as held:
        reason = unsupported(store.model)
        if reason:
            raise AnalysisError(reason)
        steps = len(encode_passages(store, score_texts())) * (len(store.model.model.layers) + 1)
        return steps * passage_seconds(store, held, cancel)


def ranked(result: ImportanceResult) -> list[LayerImportance]:
    """The tested layers, the one that matters most first."""
    return sorted(result.layers, key=lambda x: math.inf if x.rise is None else x.rise, reverse=True)


def finding(result: ImportanceResult) -> str:
    """The most and the least important layer in plain words; empty if there is nothing to compare."""
    if len(result.layers) < 2:
        return ""
    order = ranked(result)
    most, least = order[0], order[-1]
    if most.rise == least.rise:
        return "All tested layers matter equally: " + (
            "without any one of them the model breaks down completely." if most.rise is None
            else f"without any one of them the model {confusion_change(most.rise)}.")
    among = " of those tested" if result.cancelled else ""
    return (f"Layer {most.layer} matters most{among}: without it the model {confusion_change(most.rise)}. "
            f"Layer {least.layer} matters least: without it the model {confusion_change(least.rise)}.")


def _add_nothing(_module, _inputs, output):
    return torch.zeros_like(output)


def as_edit(layer: LayerImportance) -> dict:
    """The ordinary edit that does the same as skipping this layer."""
    return {"op": "fill", "value": 0.0, "targets": list(layer.targets), "label": f"skipped layer {layer.layer}"}
