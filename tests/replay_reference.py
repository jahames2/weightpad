# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""How WeightPad 0.1 worked out an edited model: replay the whole edit list from the originals.

Slow and simple, and what every saved preset was made with. The store must match it bit for bit.
"""
import torch


def as_2d(t):
    return t.view(1, -1) if t.dim() < 2 else t.reshape(t.shape[0], -1)


def apply(params, originals, e):
    op = e["op"]
    if op == "cells":
        if e["tensor"] not in params:
            return
        t, orig = as_2d(params[e["tensor"]]), as_2d(originals[e["tensor"]])
        for r0, r1, c0, c1 in e["ranges"]:
            block = t[r0:r1, c0:c1]
            if e["mode"] == "set":
                block.fill_(e["value"])
            elif e["mode"] == "scale":
                block.mul_(e["value"])
            elif e["mode"] == "restore":
                block.copy_(orig[r0:r1, c0:c1])
        return
    gen = torch.Generator().manual_seed(int(e.get("seed", 0)))
    for name in e["targets"]:
        if name not in params:
            continue
        t = params[name]
        if op == "fill":
            t.fill_(e["value"])
        elif op == "scale":
            t.mul_(e["factor"])
        elif op == "random_zero":
            mask = torch.rand(t.shape, generator=gen) < e["fraction"]
            t.masked_fill_(mask, 0.0)
        elif op == "noise":
            std = t.float().std().item() if t.numel() > 1 else abs(t.item())
            t.add_(torch.randn(t.shape, generator=gen) * (e["strength"] * std))
        elif op == "prune":
            k = int(t.numel() * e["fraction"])
            if k > 0:
                thresh = t.abs().flatten().kthvalue(k).values
                t.masked_fill_(t.abs() <= thresh, 0.0)
        elif op == "restore":
            t.copy_(originals[name])
        else:
            raise ValueError(f"unknown op {op}")


def replay(originals, edits):
    """The numbers of every tensor after `edits`, leaving out those that are switched off."""
    params = {n: t.clone(memory_format=torch.contiguous_format) for n, t in originals.items()}
    for e in edits:
        if not e.get("off"):
            apply(params, originals, e)
    return params
