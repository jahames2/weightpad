# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""A trial, not a feature: can the layers that broke a model be found by putting them back one at a time?

Usage (from the project root; the models must be downloaded already):
    .venv/bin/python tools/blame_trial.py planted MODEL            20 faults planted in a working model
    .venv/bin/python tools/blame_trial.py pair HEALTHY CHANGED     a model and a fine-tuned version of it
Both print what they find and add it to the JSON file named with --out.

A check is a prompt with a good and a bad answer. Its margin is how much likelier the model finds the good one, on
average per word piece. A check is passed when the margin is above 0.

The rules below were written down before any result was seen. Planted faults: every layer also gets a little noise,
as if it had been trained, or finding the fault would be trivial. The fault counts as found only if its layer comes
first. Fine-tuned models: layers are chosen on half of the checks that got worse, and judged on the other half.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from weightpad.model_store import is_norm, layer_of  # noqa: E402
from weightpad.prompting import encode_messages  # noqa: E402

FAULTS = 20
DRIFT = 0.02        # noise in every layer of a planted fault, as a share of each table's spread
LEAST_HARM = 0.05   # a planted fault that lowers the average margin by less is no fault: draw another
CHANGED = 0.1       # a check got worse or better if its margin moved at least this much
MOST_LAYERS = 3     # so many layers may be put back…
LEADS = 10          # …after the first, chosen from the layers that did best alone
WIN_BACK = 0.5      # go: this share of the loss comes back, on checks that weren't used to choose the layers…
KEEP = 0.8          # …and this share of what the training improved stays
BATCH = 24
WORDS = "words"     # the unit of everything outside the layers: word tables and the last norm


def load_checks() -> list[list[str]]:
    return json.loads((ROOT / "tools" / "blame_checks.json").read_text(encoding="utf-8"))


class Checks:
    """The checks as batches of word pieces, and the margin of each for whatever numbers a model has now.

    Each row holds a prompt, its good answer and its bad one. The bad answer can't see the good one and counts its
    places from the end of the prompt, so the prompt is read once and both answers score as if they stood alone.
    """

    def __init__(self, tok, checks):
        rows = []
        space = "" if getattr(tok, "chat_template", None) else " "
        for i, (prompt, *answers) in enumerate(checks):
            start = encode_messages(tok, [{"role": "user", "content": prompt}])[0]["input_ids"][0].tolist()
            rows.append((i, start, *(tok(space + a, add_special_tokens=False)["input_ids"] for a in answers)))
        self.n, self.batches = len(checks), []
        rows.sort(key=lambda r: sum(map(len, r[1:])))
        for at in range(0, len(rows), BATCH):
            part = rows[at:at + BATCH]
            width = max(sum(map(len, r[1:])) for r in part)
            ids, places = torch.zeros(2, len(part), width, dtype=torch.long)
            sees = torch.ones(width, width, dtype=torch.bool).tril().repeat(len(part), 1, 1)
            where = []  # (check, sign, row, where the answer's guesses are made, the right pieces)
            for r, (i, start, good, bad) in enumerate(part):
                n, end = len(start), len(start) + len(good)
                ids[r, :end + len(bad)] = torch.tensor(start + good + bad)
                places[r] = torch.arange(width)
                places[r, end:] -= len(good)
                sees[r, end:, n:end] = False
                where.append((i, 1, r, list(range(n - 1, end - 1)), good))
                where.append((i, -1, r, [n - 1, *range(end, end + len(bad) - 1)], bad))
            self.batches.append((ids, places, sees[:, None], where))

    @torch.inference_mode()
    def margins(self, model, first: int = 0, starts: list | None = None, keep: list | None = None) -> torch.Tensor:
        """With `keep`, remember what goes into every layer. With such a list as `starts`, begin at layer `first`: that
        gives the same margins as long as nothing before that layer has changed, and takes half the time on average."""
        out, core = torch.zeros(self.n), model.model
        for b, (ids, places, sees, where) in enumerate(self.batches):
            hidden = core.embed_tokens(ids) if starts is None else starts[b][first]
            turns = core.rotary_emb(hidden, places)
            seen = []
            for layer in core.layers[first:]:
                seen.append(hidden)
                hidden = layer(hidden, attention_mask=sees, position_embeddings=turns)
            if keep is not None:
                keep.append(seen)
            hidden = core.norm(hidden)
            picked = torch.cat([hidden[r, spots] for _i, _sign, r, spots, _right in where])
            right = torch.tensor([piece for *_, pieces in where for piece in pieces])
            chance = -torch.nn.functional.cross_entropy(model.lm_head(picked).float(), right, reduction="none")
            for (i, sign, *_), pieces in zip(where, chance.split([len(w[-1]) for w in where])):
                out[i] += sign * pieces.mean().item()
        return torch.nan_to_num(out, nan=-50.0, posinf=-50.0, neginf=-50.0)  # numbers that ran off are a failure


class Mix:
    """One model whose layers can come from either of two sets of numbers. Nothing is copied."""

    def __init__(self, model, healthy: dict, changed: dict):
        self.params, self.sets = dict(model.named_parameters()), (changed, healthy)
        self.model = model
        self.units: dict = {}
        for name in self.params:
            layer = layer_of(name)
            self.units.setdefault(WORDS if layer is None else layer, []).append(name)

    def use(self, healthy_units):
        for unit, names in self.units.items():
            source = self.sets[unit in healthy_units]
            for name in names:
                self.params[name].data = source[name]
        return self.model

    @property
    def layers(self) -> list[int]:
        return [u for u in self.units if u != WORDS]


def numbers(model) -> dict:
    return {name: p.data for name, p in model.named_parameters()}


def back(now, bad, good, which) -> float:
    """The share of the loss (or gain) on the checks in `which` that has come back: 0 as in `bad`, 1 as in `good`."""
    return ((now - bad)[which].mean() / (good - bad)[which].mean()).item()


# ------------------------------------------------------------------------------------------ planted faults
FAULT_KINDS = (("noise", 0.5), ("noise", 1.0), ("lose", 0.2), ("lose", 0.5), ("quiet attention", 0.0),
               ("quiet mlp", 0.0), ("scale", 1.5))


def plant(healthy: dict, layer: int, kind: str, strength: float, gen) -> dict:
    changed = {}
    for name, t in healthy.items():
        if is_norm(name) or t.dim() < 2:
            changed[name] = t
            continue
        new = t + torch.randn(t.shape, generator=gen) * t.std() * DRIFT
        if layer_of(name) == layer:
            if kind == "noise":
                new += torch.randn(t.shape, generator=gen) * t.std() * strength
            elif kind == "lose":
                new *= torch.rand(t.shape, generator=gen) >= strength
            elif kind == "scale":
                new *= strength
            elif ("o_proj" if kind == "quiet attention" else "down_proj") in name:
                new *= 0
        changed[name] = new
    return changed


def planted(model, checks: Checks, seed: int = 0) -> dict:
    healthy = numbers(model)
    layers = Mix(model, healthy, healthy).layers
    good = checks.margins(model)
    pick, gen = random.Random(seed), torch.Generator().manual_seed(seed)
    rows, harmless = [], 0
    # the control: two versions that are the same must show no culprit
    same = Mix(model, healthy, dict(healthy))
    control = max((checks.margins(same.use({u})) - good).abs().max().item() for u in layers[::6])
    while len(rows) < FAULTS and harmless < 3 * FAULTS:
        layer, (kind, strength) = pick.choice(layers), pick.choice(FAULT_KINDS)
        mix = Mix(model, healthy, plant(healthy, layer, kind, strength, gen))
        starts = []
        bad = checks.margins(mix.use(()), keep=starts)
        if (good - bad).mean() < LEAST_HARM:
            harmless += 1
            continue
        gains = {u: (checks.margins(mix.use({u}), u, starts) - bad).mean().item() for u in layers}
        order = sorted(layers, key=gains.get, reverse=True)
        rows.append({"layer": layer, "kind": kind, "strength": strength, "harm": (good - bad).mean().item(),
                     "place": order.index(layer) + 1, "first": order[0], "gain": gains[layer],
                     "next_best": max(gains[u] for u in layers if u != layer)})
        print(f"{len(rows):2}. {kind} {strength:g} in layer {layer}: place {rows[-1]['place']} of {len(layers)}, "
              f"harm {rows[-1]['harm']:.2f}, won back {gains[layer]:.2f}, next best {rows[-1]['next_best']:.2f}",
              flush=True)
    mix = Mix(model, healthy, healthy)
    mix.use(())
    found = sum(r["place"] == 1 for r in rows)
    print(f"Found {found} of {len(rows)}. Redrawn because they did no harm: {harmless}. "
          f"Largest difference between two equal models: {control:g}")
    return {"found": found, "faults": rows, "harmless": harmless, "control": control}


# ------------------------------------------------------------------------------------------ real pairs
def split_checks(good, bad) -> tuple[list[int], list[int], list[int]]:
    """Checks that got worse, half to choose the layers and half to judge them, and those that got better."""
    lost = [i for i in torch.argsort(bad - good).tolist() if good[i] - bad[i] >= CHANGED]
    return lost[::2], lost[1::2], [i for i in range(len(good)) if bad[i] - good[i] >= CHANGED]


def pair(model, healthy: dict, changed: dict, checks: Checks, tries: int = 20) -> dict:
    mix = Mix(model, healthy, changed)
    starts = []
    good, bad = checks.margins(mix.use(set(mix.units))), checks.margins(mix.use(()), keep=starts)
    choose, unseen, better = split_checks(good, bad)
    out = {"passed_healthy": int((good > 0).sum()), "passed_changed": int((bad > 0).sum()), "checks": len(good),
           "worse": len(choose) + len(unseen), "better": len(better)}
    print(f"Healthy passes {out['passed_healthy']}, changed passes {out['passed_changed']} of {len(good)}. "
          f"{out['worse']} checks got worse, {len(better)} better.")
    if len(unseen) < 4:
        print("Too few checks got worse, so this pair can't be judged.")
        return {**out, "go": None}
    cache = {}

    def measure(units) -> dict:
        key = frozenset(units)
        if key not in cache:
            now = (checks.margins(mix.use(key)) if WORDS in key else
                   checks.margins(mix.use(key), min(key), starts))
            cache[key] = {"choose": back(now, bad, good, choose), "unseen": back(now, bad, good, unseen),
                          "kept": back(now, good, bad, better) if better else None, "passed": int((now > 0).sum())}
        return cache[key]

    everything = [*mix.units]
    leads = sorted(everything, key=lambda u: measure({u})["choose"], reverse=True)[:LEADS]
    singles = {str(u): measure({u}) for u in everything}
    for u in leads[:MOST_LAYERS]:  # the other way round: how much breaks when only this layer comes from the bad one?
        singles[str(u)]["alone_breaks"] = 1 - back(checks.margins(mix.use(set(everything) - {u})), bad, good, choose)
    chosen, steps = set(), []
    for _ in range(MOST_LAYERS):  # the best layer, then the best one to add to it, and again
        best = max((u for u in leads if u not in chosen), key=lambda u: measure(chosen | {u})["choose"])
        chosen |= {best}
        steps.append({"units": [str(u) for u in chosen], **measure(chosen)})
        s = steps[-1]
        kept = "nothing to keep" if s["kept"] is None else f"{s['kept']:.0%} of the improvement kept"
        print(f"Put back {', '.join(s['units'])}: {s['choose']:.0%} won back, {s['unseen']:.0%} on unseen checks, {kept}",
              flush=True)
    pick = random.Random(0)
    luck = [measure(pick.sample(everything, MOST_LAYERS))["unseen"] for _ in range(tries)]
    out |= {"singles": singles, "steps": steps, "random_three": sum(luck) / len(luck), "random_best": max(luck),
            "go": any(s["unseen"] >= WIN_BACK and (s["kept"] is None or s["kept"] >= KEEP) for s in steps)}
    print(f"Three layers picked at random win back {out['random_three']:.0%} on average, {out['random_best']:.0%} at best "
          f"of {tries}. " + ("GO" if out["go"] else "NO-GO"))
    return out


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=("planted", "pair"))
    parser.add_argument("models", nargs="+")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    def load(name):
        return AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, use_safetensors=True).eval()

    start = time.perf_counter()
    tok, model = AutoTokenizer.from_pretrained(args.models[0]), load(args.models[0])
    checks = Checks(tok, load_checks())
    if args.what == "planted":
        result = planted(model, checks)
    else:
        other = load(args.models[1])
        healthy, changed = numbers(model), numbers(other)
        if {n: t.shape for n, t in healthy.items()} != {n: t.shape for n, t in changed.items()}:
            sys.exit("These two models don't have the same tables.")
        if not all(t.isfinite().all() for t in [*healthy.values(), *changed.values()]):
            sys.exit("One of these models has broken numbers in it (NaN or infinity).")
        result = pair(model, healthy, changed, checks)
    result = {"what": args.what, "models": args.models, "seconds": round(time.perf_counter() - start), **result}
    if args.out:
        done = json.loads(args.out.read_text()) if args.out.exists() else []
        args.out.write_text(json.dumps(done + [result], indent=1) + "\n")


if __name__ == "__main__":
    main()
