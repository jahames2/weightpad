# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Loads a model and owns every change made to its numbers.

Edits are plain dicts (so presets are just JSON). Every change goes through `_change`, which
swaps the end of the edit list for another one and is all-or-nothing: if anything goes wrong,
the numbers, the edit list and the undo history are as they were. history.py explains how the
numbers of an earlier state are found again, bit for bit.

Putting numbers back can itself run out of memory. The tensors this leaves with wrong numbers are listed
in `damaged`; the model can't be saved until rebuild(), or any later change, has worked them out again.
"""
from __future__ import annotations

import copy
import hashlib
import re
import secrets
import threading
import traceback
import weakref
from contextlib import contextmanager

import numpy as np
import torch

from . import models as _models
from .diff import check_cancel
from .edits import EditError, check_edit, describe, validate_edits
from .history import (CHUNK, ORIGINAL, SMALL_PIECE, Blocks, CopyCache, Entry, Link, Step, as_table, entry_text, extend,
                      pack, packed_dtype, table_shape)
from .lease import Leasable, StoreBusy

__all__ = ["DEFAULT_MODEL", "EditError", "LoadError", "ModelStore", "NotEnoughMemory", "describe", "is_norm",
           "layer_of"]

DEFAULT_MODEL = _models.DEFAULT_MODEL
MAX_UNDO_BYTES = 1 << 30
SPARE_MEMORY = 512 << 20  # bytes left free for the model's own work and for other programs

_LAYER_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)\.")
_NORM_RE = re.compile(r"norm|(?:^|\.)ln_", re.IGNORECASE)


class LoadError(ValueError):
    """A model can't be opened. The message is a plain sentence."""


class NotEnoughMemory(EditError, MemoryError):
    """There is too little free memory for this. `user_message` says how to go on."""


def layer_of(name: str) -> int | None:
    m = _LAYER_RE.search(name)  # model.layers.3. (Llama, Qwen), transformer.h.3. (GPT-2), transformer.blocks.3.
    return int(m.group(1)) if m else None


def is_norm(name: str) -> bool:
    return bool(_NORM_RE.search(name))


class ModelStore(Leasable):
    def __init__(self):
        super().__init__()
        self.model = None
        self.tokenizer = None
        self.model_id: str | None = None
        self.params: dict[str, torch.nn.Parameter] = {}
        self.originals: dict[str, torch.Tensor] = {}  # edited tensors only, in 16 bits where that is exact
        self.edits: list[dict] = []  # for reading; change it with push() and set_edits()
        self.redo_stack: list[Step] = []
        self.revision = 0
        self.undo_budget: int | None = None  # bytes for undo copies; None: depends on free memory
        self._undo_stack: list[Step] = []
        self._entries: list[Entry] = []  # the edit list, tied to this model
        self._chains: dict[str, list[Link]] = {}  # edited tensors only: how each got to its current state
        self._copies = CopyCache()
        self._swapped: dict[str, torch.Tensor] | None = None  # edited numbers, while the originals are swapped in
        self._swap_lock = threading.RLock()
        self._trying = False  # trial() is running: the numbers belong to an edit list that isn't the user's
        self._unpacked: dict[str, weakref.ref] = {}
        self._differs: dict[str, tuple[bytes, bool]] = {}
        self._damaged: set[str] = set()  # their originals are always kept
        self._opened = b""  # tells one opened model from the next
        self.second = None  # a reference.SecondModel to compare with; None: compare with the original numbers

    # ------------------------------------------------------------------ loading
    def load(self, model_id: str, lease=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .models import load_args

        self._check_free(lease)
        where, kw = load_args(model_id)  # hub id, folder or .gguf; uses the downloaded copy if there is one
        kw["trust_remote_code"] = False
        tok = AutoTokenizer.from_pretrained(where, **kw)
        if "gguf_file" not in kw:
            kw["use_safetensors"] = True  # the older .bin format can run hidden code
        kw["output_loading_info"] = True
        try:
            model, info = AutoModelForCausalLM.from_pretrained(where, dtype=torch.float32, **kw)
        except TypeError:  # older transformers
            model, info = AutoModelForCausalLM.from_pretrained(where, torch_dtype=torch.float32, **kw)
        # transformers fills missing tensors with random numbers and carries on. Tied tensors are
        # stored once, and named_parameters() lists them once.
        missing = sorted(set(info["missing_keys"]) & {n for n, _ in model.named_parameters()})
        if missing:
            raise LoadError(f"This model is incomplete: some of its numbers are missing (“{missing[0]}”"
                            f"{' and others' if len(missing) > 1 else ''}). Remove it and download it again.")
        if "gguf_file" in kw:
            from .gguf_export import restore_generation

            # All numbers are ordinary 32-bit ones by now. transformers would still refuse to save the model.
            model.hf_quantizer = None
            for leftover in ("quantization_config", "quantization_method", "is_quantized"):
                for owner in (model, model.config):
                    vars(owner).pop(leftover, None)
            path = _models.gguf_path(model_id)
            if path is not None:
                restore_generation(model, path)
        self.attach(model, tok, model_id, lease)

    def attach(self, model, tokenizer, model_id: str, lease=None):
        """Use an already-built model (tests use a tiny random one, no download)."""
        self._check_free(lease)
        model.eval()
        model.requires_grad_(False)
        self._forget_edits()
        self.model, self.tokenizer, self.model_id = model, tokenizer, model_id
        # named_parameters() skips tied duplicates (e.g. lm_head sharing embeddings)
        self.params = dict(model.named_parameters())

    def unload(self, lease=None):
        """Forget the model and every edit, so its memory can be given back."""
        self._check_free(lease)
        self._forget_edits()
        self.model = self.tokenizer = self.model_id = None
        self.params = {}

    def _forget_edits(self):
        for held in (self.originals, self.edits, self.redo_stack, self._undo_stack, self._entries, self._chains,
                     self._copies, self._unpacked, self._differs, self._damaged):
            held.clear()
        self._opened = secrets.token_bytes(8)
        self.second = None
        self.revision += 1

    def _check_free(self, lease=None):
        """Raise StoreBusy if someone else is using the model, or if Compare has swapped its numbers."""
        self.check_lease(lease)
        self.check_not_swapped()
        if self._trying:
            raise StoreBusy("Different edits are being tried out on this model. Wait until that has finished.")

    def check_not_swapped(self):
        """Raise StoreBusy while other numbers are swapped in: whoever saves now would save those."""
        if self._swapped is not None:
            raise StoreBusy("Another set of numbers is being used for a comparison. Wait until it has finished.")

    def check_can_save(self):
        """Raise StoreBusy or EditError unless the numbers in the model are exactly what the edit list says."""
        self.check_not_swapped()
        problem = self.damage_text()
        if problem:
            raise EditError(problem)

    @property
    def damaged(self) -> tuple[str, ...]:
        """Tensors left with wrong numbers because there was no memory to put them back. Normally empty."""
        return tuple(name for name in self.params if name in self._damaged)

    def damage_text(self) -> str | None:
        """What is wrong and what to do about it, or None if every number is as it should be."""
        names = self.damaged
        if not names:
            return None
        more = f" and {len(names) - 1} other table{'' if len(names) == 2 else 's'}" if len(names) > 1 else ""
        return (f"A change was stopped half way, and there wasn't enough free memory to put “{names[0]}”{more} back, "
                "so the model holds wrong numbers now. It can't be saved like this. Close other programs, then choose "
                "Undo or make the change again: either one also repairs the numbers.")

    @property
    def weights_key(self) -> str:
        """Names the current state of the edited numbers. Two keys are the same only for the same numbers.

        Unlike `revision` it comes back when the numbers do: after undo and redo, and after a trial. Labels,
        switched-off edits and the order of edits to different tensors play no part. During a trial it is
        the key of the list being tried. It is never the same for two opened models.
        """
        h = hashlib.blake2b(self._opened, digest_size=16)
        for name, chain in sorted(list(self._chains.items())):
            h.update(f"{name}\0".encode() + _state(chain))
        if self._damaged:
            h.update(b"damaged %d" % self.revision)
        return h.hexdigest()

    # ------------------------------------------------------------------ the model
    @property
    def loaded(self) -> bool:
        return self.model is not None

    def names(self) -> list[str]:
        return list(self.params)

    def num_layers(self) -> int:
        layers = {layer_of(n) for n in self.params}
        layers.discard(None)
        return max(layers) + 1 if layers else 0

    def total_numbers(self) -> int:
        return sum(p.numel() for p in self.params.values())

    def size_bytes(self) -> int:
        return sum(p.numel() * p.element_size() for p in self.params.values())

    def head_info(self) -> tuple[int, int] | None:
        """(attention heads, numbers per head), or None if this kind of model doesn't say."""
        cfg = getattr(self.model, "config", None)
        heads = getattr(cfg, "num_attention_heads", None)
        if not isinstance(heads, int) or heads < 1:
            return None
        size = getattr(cfg, "head_dim", None) or (getattr(cfg, "hidden_size", None) or 0) // heads
        return (heads, size) if size else None

    def mlp_size(self) -> int | None:
        size = getattr(getattr(self.model, "config", None), "intermediate_size", None)
        return size if isinstance(size, int) and size > 0 else None

    # ------------------------------------------------------------ reading numbers
    def _numbers(self, name: str) -> torch.Tensor:
        """The edited numbers, even while the originals are swapped in."""
        with self._swap_lock:
            if self._swapped and name in self._swapped:
                return self._swapped[name]
            p = self.params[name]
            if not p.data.is_contiguous():  # a view such as a transpose: edits to a table of it would be lost
                p.data = p.data.contiguous()
            return p.data

    def as_2d(self, name: str) -> torch.Tensor:
        """The edited numbers as a table. It is a live view: later edits show up in it."""
        return as_table(self._numbers(name))

    def original_2d(self, name: str) -> torch.Tensor | None:
        """The original numbers as a table, or None if no edit touches this tensor. Read only."""
        with self._swap_lock:
            o = self.originals.get(name)
            if o is None:
                return None
            if o.dtype == self.params[name].dtype:
                return as_table(o)
            ref = self._unpacked.get(name)
            full = ref() if ref else None  # shared with whoever still shows it, instead of unpacked again
            if full is None:
                full = np.empty(tuple(o.shape), np.float32)
                torch.from_numpy(full).copy_(o)
                self._unpacked[name] = weakref.ref(full)
            return as_table(torch.from_numpy(full))

    def original_numbers(self, name: str) -> torch.Tensor:
        """The original numbers in the tensor's own shape and type, edited or not. Read only."""
        with self._swap_lock:
            o = self.originals.get(name)
            return self._numbers(name) if o is None else o.to(self.params[name].dtype)

    def edited_names(self) -> set[str]:
        """Tensors that an edit in the list works on, and damaged ones."""
        return set(self._chains) | self._damaged

    def is_changed(self, name: str) -> bool:
        """Whether any number really differs from the original (multiplying by 1 changes nothing)."""
        if name in self._damaged:
            return True
        chain = self._chains.get(name)
        if not chain:
            return False
        known = self._differs.get(name)
        if known is None or known[0] != chain[-1].id:
            with self._swap_lock:
                now, then = self._numbers(name).view(-1), self.originals[name].view(-1)
            known = self._differs[name] = (chain[-1].id, _differ(now, then))
        return known[1]

    # ------------------------------------------------------------- public edits
    @property
    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    @property
    def can_redo(self) -> bool:
        return bool(self.redo_stack)

    def push(self, e: dict, lease=None):
        """Apply one edit and add it to the list. Raises EditError and changes nothing if it can't be done."""
        self._check_free(lease)
        entry = self._entry(e)
        if entry.op == "cells" and not entry.targets and e["ranges"] and not e.get("off"):
            raise EditError(f"This model has no tensor called “{e['tensor']}”." if e["tensor"] not in self.params else
                            f"Those cells are outside “{e['tensor']}”, so there is nothing to change.")
        self._do(Step(len(self._entries), [], [entry], entry.edit))

    def set_edits(self, edits: list[dict], label: str | None = None, lease=None) -> list[str]:
        """Replace the whole edit list as one undoable step, or change nothing and raise EditError.

        Returns a plain sentence for every edit that doesn't completely fit this model; those
        parts are skipped. Going from no edits to no edits is not a step.
        """
        self._check_free(lease)
        new, warnings = self._entries_for(edits)
        n = len(new)
        self._replace(new, label or f"replaced the edit list ({n} edit{'' if n == 1 else 's'})")
        return warnings

    def revert_all(self, lease=None):
        """Put every number back to the original, as one undoable step."""
        self._check_free(lease)
        self._replace([], "put every number back to the original")

    def undo(self, lease=None) -> dict | None:
        """Take back the last step. Returns something describe() can put into words, or None."""
        self._check_free(lease)
        if not self._undo_stack:
            return None
        step = self._undo_stack[-1]
        self._change(step.keep, step.removed, keep_copies=False)
        self.redo_stack.append(self._undo_stack.pop())
        return copy.deepcopy(step.info)

    def redo(self, lease=None) -> dict | None:
        self._check_free(lease)
        if not self.redo_stack:
            return None
        step = self.redo_stack[-1]
        self._change(step.keep, step.added)
        self._undo_stack.append(self.redo_stack.pop())
        return copy.deepcopy(step.info)

    def rebuild(self, lease=None):
        """Work out the damaged tensors again from their originals. Raises EditError if that can't be done yet."""
        self._check_free(lease)
        if self._damaged:
            try:
                self._change(len(self._entries), [])
            except EditError:
                if self._damaged:  # otherwise putting things back has done the job
                    raise

    def estimate_edit_bytes(self, e: dict) -> int:
        """Extra memory needed to apply `e`: backups of tensors not edited before, and working space.

        Undo copies are left out, because they only ever use a share of the memory that is free.
        """
        entry = self._entry(e)
        backups = working = 0
        for name, n in dict(entry.targets).items():
            t = self._numbers(name)
            if name not in self.originals:
                backups += n * (2 if packed_dtype(t.view(-1)[:CHUNK]) else t.element_size())
            if entry.op == "prune":
                working = max(working, 4 * n)
            elif entry.random:
                working = max(working, 5 * min(n, CHUNK))
        return backups + working

    # ------------------------------------------------------------ changing numbers
    def _check_open(self):
        if not self.loaded:
            raise EditError("Open a model first.")

    def _shapes(self) -> dict[str, tuple[int, int]]:
        return {name: table_shape(p) for name, p in self.params.items()}

    def _entry(self, e: dict) -> Entry:
        self._check_open()
        try:
            check_edit(e)
        except EditError as ex:
            raise EditError(f"This edit can't be used: {ex.user_message}") from None
        return Entry(e, self._shapes())

    def _entries_for(self, edits: list[dict]) -> tuple[list[Entry], list[str]]:
        """An edit list tied to this model, and set_edits()'s warnings. Edits already in the list are reused."""
        self._check_open()
        shapes = self._shapes()
        warnings = validate_edits(edits, shapes)
        return [entry or Entry(e, shapes) for e, entry in zip(edits, self._reusable(edits))], warnings

    def _reusable(self, edits: list[dict]) -> list[Entry | None]:
        """For each edit its Entry if it is in the list already.

        Each Entry is used once: two identical edits, perhaps one by the user and one by an agent, stay two.
        Which is which is told by the dict itself if it comes from `edits`, else by its place.
        """
        old, texts, found = self._entries, [entry_text(e) for e in edits], [None] * len(edits)
        free = dict(enumerate(old))

        def take(i, j):
            if found[i] is None and j in free and old[j].text == texts[i]:
                found[i] = free.pop(j)
            return found[i] is not None and found[i] is old[j]

        if not self._trying:
            places = {id(e): j for j, e in enumerate(self.edits[:len(old)])}
            for i, e in enumerate(edits):
                if id(e) in places:
                    take(i, places[id(e)])
        shorter = min(len(old), len(edits))
        for i in range(shorter):  # what comes before the difference
            if not take(i, i):
                break
        for i in range(1, shorter + 1):  # and after it
            if not take(len(edits) - i, len(old) - i):
                break
        rest: dict[str, list[int]] = {}
        for j in free:
            rest.setdefault(old[j].text, []).append(j)
        for i, text in enumerate(texts):
            if found[i] is None and rest.get(text):
                take(i, rest[text].pop(0))
        return found

    def _in_common(self, new: list[Entry]) -> int:
        """How many edits at the start of the list are the same in `new`."""
        keep = 0
        while keep < min(len(self._entries), len(new)) and self._entries[keep] is new[keep]:
            keep += 1
        return keep

    def _replace(self, new: list[Entry], label: str):
        old = self._entries
        if not old and not new:
            self.rebuild()
            return
        keep = self._in_common(new)
        self._do(Step(keep, old[keep:], new[keep:], {"op": "set_edits", "label": label}))

    def _do(self, step: Step):
        self._change(step.keep, step.added)
        self._undo_stack.append(step)
        self.redo_stack.clear()

    def _change(self, keep: int, added: list[Entry], keep_copies: bool = True):
        """Make the edit list its first `keep` edits plus `added`, and the numbers match it. All or nothing."""
        chains = self._plan(keep, added)
        for name in self._damaged:  # every change repairs them too
            chains.setdefault(name, list(self._chains.get(name, ())))
        edits = [copy.deepcopy(entry.edit) for entry in added]
        self._copies.begin_step(self._undo_bytes())
        # tensors worked on: state id, and whether it is complete
        at: dict[str, tuple[bytes, bool]] = {name: (b"", False) for name in self._damaged}
        try:
            for name, chain in chains.items():
                if name in self._damaged or _state(chain) != _state(self._chains.get(name)):
                    self._bring_to(name, chain, at, keep_copies)
        except BaseException as ex:
            traceback.clear_frames(ex.__traceback__)  # they hold on to working space that is needed now
            self._roll_back(at)
            if not isinstance(ex, Exception):
                raise
            if self._damaged:
                raise NotEnoughMemory(self.damage_text()) from ex
            if isinstance(ex, MemoryError) or "allocate" in str(ex):
                raise NotEnoughMemory("There isn't enough free memory for this, so nothing was changed. "
                                      "Close other programs or change fewer tensors at once, then try again.") from ex
            raise EditError(f"Something went wrong, so nothing was changed. ({type(ex).__name__}: {ex})") from ex
        for name, chain in chains.items():
            if chain:
                self._chains[name] = chain
            else:  # back to its original numbers: free the backup
                self._chains.pop(name, None)
                self.originals.pop(name, None)
        self._damaged.clear()
        self._entries[keep:] = added
        if not self._trying:
            self.edits[keep:] = edits
        self.revision += 1

    def _plan(self, keep: int, added: list[Entry]) -> dict[str, list[Link]]:
        """The new chain of every tensor that the edits being removed or added work on."""
        chains = {}
        for entry in self._entries[keep:]:
            for name, _size in entry.targets:
                chains.setdefault(name, list(self._chains[name])).pop()
        for entry in added:
            for index, (name, _size) in enumerate(entry.targets):
                extend(chains.setdefault(name, list(self._chains.get(name, ()))), entry, index)
        return chains

    def _undo_bytes(self) -> int:
        if self.undo_budget is not None:
            return self.undo_budget
        memory = _models.meminfo()
        free = memory[1] + self._copies.used if memory else MAX_UNDO_BYTES
        return min(MAX_UNDO_BYTES, int(free * 0.15))

    def _bring_to(self, name: str, chain: list[Link], at: dict, keep_copies: bool = False,
                  piece: int | None = None):
        """Give one tensor the numbers at the end of `chain`, in place."""
        t = self._numbers(name)
        if name not in at:
            at[name] = _state(self._chains.get(name)), True
        if name not in self.originals:
            self.originals[name] = pack(t)
        if keep_copies and at[name][1]:
            self._keep_copy(name, t, chain)
        for link in chain[self._go_back(name, t, chain, at):]:
            at[name] = link.id, False
            link.entry.apply(link.index, link.id, t, self.originals[name], piece)
            at[name] = link.id, True

    def _keep_copy(self, name: str, t: torch.Tensor, chain: list[Link]):
        """Before `t` changes, keep what a later undo needs to get it back quickly."""
        now, size = _state(self._chains.get(name)), t.numel() * t.element_size()
        if chain and _state(chain[:-1]) == now and chain[-1].entry.op == "cells":
            ranges = chain[-1].entry.ranges
            blocks = sum((r1 - r0) * (c1 - c0) for r0, r1, c0, c1 in ranges) * t.element_size()
            if blocks < size:
                table = as_table(t)
                self._copies.keep(("cells", name, chain[-1].id), blocks,
                                  lambda: Blocks(now, [(r, table[r[0]:r[1], r[2]:r[3]].clone()) for r in ranges]))
                return
        if now != ORIGINAL:  # the original is kept anyway
            dtype = packed_dtype(t) if size // 2 <= self._copies.budget else None
            self._copies.keep(("whole", name, now), size // 2 if dtype else size,
                              lambda: t.to(dtype) if dtype else t.clone())

    def _go_back(self, name: str, t: torch.Tensor, chain: list[Link], at: dict) -> int:
        """Bring `t` to the latest state on `chain` that can be had without calculating.
        Returns how many links of the chain are done then."""
        place = {ORIGINAL: 0, **{link.id: i for i, link in enumerate(chain, 1)}}
        state, complete = at[name]
        back = []  # cell edits to take back, newest first
        while not (complete and state in place):
            blocks = self._copies.get(("cells", name, state))
            if blocks is None:
                break
            back.append(blocks)
            state, complete = blocks.before, True
        reached = place[state] if complete and state in place else -1
        for done in range(len(chain), reached, -1):
            whole = self._copies.get(("whole", name, chain[done - 1].id)) if done else self.originals[name]
            if whole is not None:
                at[name] = b"", False
                t.copy_(whole)
                break
        else:
            done = reached
            if back:
                at[name] = b"", False
            for blocks in back:
                blocks.put_back(t)
        at[name] = _state(chain[:done]), True
        return done

    def _roll_back(self, at: dict):
        """Put every tensor in `at` back to the state the edit list says it is in.

        Memory is probably short. So tensors without edits come first: that takes no memory, and frees their
        backups. What still fails is tried again without the undo copies and in small pieces. Tensors
        that can't be put back even so stay in `_damaged`, with their originals.
        """
        self._damaged.update(name for name in at if name in self.originals)  # the backup is made before anything else
        try:
            for piece in (None, SMALL_PIECE):
                if piece and self._damaged:
                    self._copies.clear()
                for name in sorted(self._damaged, key=lambda name: name in self._chains):
                    try:
                        self._bring_to(name, self._chains.get(name, []), at, piece=piece)
                    except Exception:  # noqa: BLE001 - the others may still work, and free some memory
                        continue
                    self._damaged.discard(name)
                    if name not in self._chains:
                        del self.originals[name]
        finally:
            if self._damaged:
                self.revision += 1

    # ------------------------------------------------------------ trying things out
    @contextmanager
    def trial(self, lease=None):
        """Try out other edit lists without a trace: `with store.trial(lease) as use: use(edits)`.

        use(edits) makes the numbers match that list and returns set_edits()'s warnings; call it as often
        as you like. Afterwards the numbers are the user's again, bit for bit, whatever happened inside.
        Undo and redo never notice, and `edits` lists the user's own edits all along. Reading numbers
        inside the block (as_2d, is_changed, edited_names) gives those of the list being tried.
        """
        self._check_free(lease)
        self._check_open()
        mine, kept = list(self._entries), False

        def use(edits: list[dict]) -> list[str]:
            nonlocal kept
            new, warnings = self._entries_for(edits)
            keep = self._in_common(new)
            if self._damaged or not keep == len(new) == len(self._entries):
                self._change(keep, new[keep:], keep_copies=not kept)  # only the user's own numbers are worth a copy
                kept = True
            return warnings

        self._trying = True
        try:
            yield use
        finally:
            try:
                self._end_trial(mine)
            finally:
                self._trying = False

    def _end_trial(self, mine: list[Entry]):
        keep = self._in_common(mine)
        same = keep == len(mine) == len(self._entries)
        if same and not self._damaged:  # nothing was tried
            return
        try:
            self._change(keep, mine[keep:], keep_copies=False)
        except EditError:
            self._copies.clear()  # they only make things faster, and memory is short
            try:
                self._change(keep, mine[keep:], keep_copies=False)
            except EditError as ex:
                if same:
                    if self._damaged:
                        raise
                    return
                tried = self._entries[keep:]
                self.edits[keep:] = [copy.deepcopy(entry.edit) for entry in tried]
                self._undo_stack.append(Step(keep, mine[keep:], tried, {"op": "set_edits", "label": "a test"}))
                self.redo_stack.clear()
                raise EditError("There isn't enough free memory to put your own edits back after the test. "
                                "Close other programs, then choose Undo: that brings them back.") from ex

    # ----------------------------------------------------------- original numbers
    def estimate_original_bytes(self) -> int:
        """Extra memory original_weights() needs: originals kept in 16 bits are unpacked, one after the other."""
        sizes = [(o.numel() * self.params[name].element_size(), o.numel() * o.element_size())
                 for name, o in self.originals.items() if o.dtype != self.params[name].dtype]
        return sum(full - small for full, small in sizes) + max((small for _full, small in sizes), default=0)

    def _check_room_for_originals(self):
        """Refuse before anything has happened: a computer with full memory freezes instead of failing."""
        need, memory = self.estimate_original_bytes(), _models.meminfo()
        if not need or memory is None:
            return
        need += SPARE_MEMORY
        if memory[1] < need:
            raise NotEnoughMemory(f"Bringing back the original model for a comparison needs about {_models.gb(need)} "
                                  f"of free memory, but only {_models.gb(memory[1])} is free. Close other programs, or "
                                  "undo edits that change many tables, then try again.")

    @contextmanager
    def original_weights(self, lease=None):
        """Temporarily swap the untouched numbers back in. as_2d() and original_2d() stay correct."""
        with self._swap_lock:
            self._check_free(lease)
            self._check_room_for_originals()
            swapped = self._swapped = {}
        types = {}
        try:
            for name, o in list(self.originals.items()):
                p = self.params[name]
                try:
                    full = o.to(p.dtype)
                except (MemoryError, RuntimeError) as ex:
                    raise NotEnoughMemory("There isn't enough free memory to bring back the original model for a "
                                          "comparison. Close other programs, then try again.") from ex
                with self._swap_lock:
                    types[name] = o.dtype
                    swapped[name], p.data, self.originals[name] = p.data, full, full
            yield
        finally:
            for name, edited in swapped.items():
                p = self.params[name]
                with self._swap_lock:
                    p.data = edited
                try:
                    self.originals[name] = self.originals[name].to(types[name])
                except (MemoryError, RuntimeError):
                    pass  # it stays in 32 bits: the same numbers, only bigger
            self._swapped = None

    # ------------------------------------------------------------ a second model
    def set_second(self, second, lease=None):
        """Compare with this model (from reference.examine()), or with the original numbers again if it is None."""
        self._check_free(lease)
        self.second = second

    def check_room_for_second(self, name: str):
        """Refuse before anything has happened: while a second model answers, both are in memory."""
        memory = _models.meminfo()
        if memory is None:
            return
        largest = max((p.numel() * p.element_size() for p in self.params.values()), default=0)
        need = self.size_bytes() + largest + SPARE_MEMORY
        if memory[1] < need:
            raise NotEnoughMemory(f"While “{name}” answers, the numbers of both models are in memory. That takes "
                                  f"another {_models.gb(need)}, but only {_models.gb(memory[1])} is free. Close other "
                                  "programs, then try again, or compare smaller models.")

    @contextmanager
    def second_weights(self, lease=None, progress=None, cancel=None, share: float = 1.0):
        """Temporarily swap the second model's numbers in, read from its files. as_2d() and original_2d() stay correct.

        With a `share` below 1 it is a blend: that much of the second model, and the rest of the open one with its
        edits. Nothing can be saved while other numbers are in. `progress(done, total, text)` and `cancel()` are for
        the reading, which can take a while.
        """
        if not 0 < share <= 1:
            raise ValueError("share must be above 0 and at most 1")
        second = self.second
        if second is None:
            raise EditError("There is no second model to compare with. Choose one first.")
        with self._swap_lock:
            self._check_free(lease)
            second.check_files()
            self.check_room_for_second(second.name)
            swapped = self._swapped = {}
        generation, shared = self.model.generation_config, {}
        try:
            with second.reading() as read:
                for i, (name, p) in enumerate(self.params.items()):
                    check_cancel(cancel)
                    if progress:
                        progress(i, len(self.params), "")
                    partner = second.partners[name]
                    if share < 1:
                        shared.clear()  # one table of the second model can meet two different ones of the open model
                    if partner not in shared:
                        numbers = read(name)
                        try:  # a copy of its own: what read() returns can still be the file itself
                            numbers = numbers.to(p.dtype, copy=True)
                            shared[partner] = numbers if share == 1 else torch.lerp(p.data, numbers, share, out=numbers)
                        except (MemoryError, RuntimeError) as ex:
                            raise NotEnoughMemory(f"There isn't enough free memory to read “{second.name}”. Close "
                                                  "other programs, then try again.") from ex
                    with self._swap_lock:
                        swapped[name], p.data = p.data, shared[partner]
            self.model.generation_config = second.generation if share == 1 else both_ends(generation, second.generation)
            yield
        finally:
            self.model.generation_config = generation
            for name, mine in swapped.items():
                with self._swap_lock:
                    self.params[name].data = mine
            self._swapped = None

    def compared_weights(self, lease=None, progress=None, cancel=None):
        """What the open model is compared with: the second model if there is one, or else its own original numbers."""
        return self.second_weights(lease, progress, cancel) if self.second else self.original_weights(lease)

    def export(self, folder: str):
        """Write the edited model as a Hugging Face folder. saving.save_folder() does this safely."""
        self.check_can_save()
        self.model.save_pretrained(folder)
        if self.tokenizer is not None:
            self.tokenizer.save_pretrained(folder)


def both_ends(mine, other):
    """The settings of `mine`, with a reply also ending where the other model would end it."""
    out, ends = copy.deepcopy(mine), []
    for config in (mine, other):
        found = config.eos_token_id
        ends += found if isinstance(found, (list, tuple)) else [] if found is None else [found]
    out.eos_token_id = list(dict.fromkeys(ends)) or None
    return out


def _state(chain: list[Link] | None) -> bytes:
    return chain[-1].id if chain else ORIGINAL


def _differ(a: torch.Tensor, b: torch.Tensor) -> bool:
    for x, y in zip(a.split(CHUNK), b.split(CHUNK)):
        y = y.to(x.dtype)
        different = x != y
        if different.any() and (different & ~(x.isnan() & y.isnan())).any():
            return True
    return False
