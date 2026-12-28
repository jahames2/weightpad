# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Writing replies off the UI thread, and remembering what the model has already read.

Reading a long conversation again for every message takes most of the time on a processor, so the
model's notes on it (its KV cache) are kept from one message to the next. That must never change a
reply. Rounding depends on how many tokens are read at once, so the text is always read in the same
blocks, kept or not, and only notes on whole blocks are used again: the numbers are the same, bit for
bit. A model's own reply was written one token at a time, so it is read again, as a block, next time.
"""
from __future__ import annotations

import copy
import threading
import time
import weakref
from dataclasses import dataclass, field

import torch
from PySide6.QtCore import QThread, Signal

from . import models
from .confidence import Recorder, Word
from .diff import Cancelled
from .edits import EditError
from .loops import Loop, find_loop
from .prompting import PromptTooLong, context_limit, fit_prompt, model_sampling
from .scoring import AnalysisError

BLOCK = 64                # tokens read at once; Stop is looked at in between
SPARE_MEMORY = 512 << 20  # bytes: with less free than this, nothing is kept


class Stopped(Exception):
    """Stop was pressed before the model had read the message."""


# ------------------------------------------------------------------------ kept notes
@dataclass
class _Kept:
    model: weakref.ref
    revision: int
    second: object  # the model to compare with at that time, if any
    ids: torch.Tensor
    cache: object


class KeptPrompts:
    """What each model (the edited one and the one beside it) made of the chat so far. Only ever in memory."""

    def __init__(self):
        self._kept: dict[str, _Kept] = {}

    def clear(self):
        self._kept.clear()

    def size_bytes(self) -> int:
        return sum(t.nbytes for k in self._kept.values() for layer in k.cache.layers
                   for t in (layer.keys, layer.values) if t is not None)

    def make_room(self):
        """Forget everything when the computer is short of memory."""
        memory = models.meminfo()
        if memory and memory[1] < SPARE_MEMORY + self.size_bytes():
            self.clear()

    def read(self, store, pane: str, inputs: dict, stopped, progress):
        """Read all blocks but the last, which generate() reads. Returns (cache, tokens that were already known).

        The cache is None for the few models that can't continue from one; generate() then reads everything.
        """
        model, ids = store.model, inputs["input_ids"]
        cache, known = _new_cache(model), 0
        old = self._kept.pop(pane, None)
        if cache is None:
            return None, 0
        end = (ids.shape[1] - 1) // BLOCK * BLOCK  # at least one token has to be left for generate()
        if old and old.model() is model and old.revision == store.revision and old.second is store.second:
            known = _shared(old.ids, ids[0, :end]) // BLOCK * BLOCK
            if known and _shorten(old.cache, old.ids.shape[0] - known):
                cache = old.cache
            else:
                known = 0
        del old
        extra = {"logits_to_keep": 1} if model._supports_logits_to_keep() else {}
        mask, done = inputs.get("attention_mask"), known
        try:
            while done < end:
                if stopped():
                    raise Stopped
                part = {"attention_mask": mask[:, :done + BLOCK]} if mask is not None else {}
                model(input_ids=ids[:, done:done + BLOCK], cache=cache, use_cache=True, **part, **extra)
                done += BLOCK
                progress(done, ids.shape[1])
        finally:
            if done and cache.get_seq_length() == done:  # not after an error in the middle of a block
                self._kept[pane] = _Kept(weakref.ref(model), store.revision, store.second, ids[0, :done].clone(),
                                         _copy(cache))
        return cache, known


def _new_cache(model):
    """An empty cache, or None if this kind of model can't simply go on from an earlier one."""
    from transformers import DynamicCache
    from transformers.cache_utils import DummyLayer, DynamicLayer, DynamicSlidingWindowLayer

    if (model.config.is_encoder_decoder or not model._supports_default_dynamic_cache()
            or model.generation_config.cache_implementation not in (None, "hybrid", "dynamic")):
        return None
    cache = DynamicCache(config=model.config.get_text_config(decoder=True))
    plain = (DynamicLayer, DynamicSlidingWindowLayer, DummyLayer)
    return cache if cache.layers and all(type(layer) in plain for layer in cache.layers) else None


def _copy(cache):
    """A cache that stays as it is while the other one grows. Layers replace their tensors, so those are shared."""
    twin = copy.copy(cache)
    twin.layers = [copy.copy(layer) for layer in cache.layers]
    return twin


def _shorten(cache, tokens: int) -> bool:
    """Take the last `tokens` off. False if that can't be done: sliding layers have dropped older ones."""
    if tokens and any(layer.is_sliding for layer in cache.layers if hasattr(layer, "is_sliding")):
        return False
    if tokens:
        cache.crop(-tokens)
    return True


def _shared(a: torch.Tensor, b: torch.Tensor) -> int:
    """How many tokens two texts have in common at the start."""
    n = min(a.shape[0], b.shape[0])
    differ = (a[:n] != b[:n]).nonzero()
    return int(differ[0]) if len(differ) else n


# ------------------------------------------------------------------------ one reply
@dataclass
class ReplyInfo:
    """How a reply went. The worker keeps it up to date while it writes."""

    seed: int
    prompt: int = 0                # tokens read
    known: int = 0                 # of those, how many it still knew from the message before
    limit: int | None = None       # how many tokens the model can take in at once
    tokens: int = 0                # tokens written
    wait: float | None = None      # seconds from the start until the first word
    writing: float = 0.0           # seconds from the first token to the last
    ending: str = "finished"       # or "stopped", "length" (the length setting), "full" (the model's limit)
    messages: list[dict] = field(default_factory=list)  # what it answered, without what no longer fitted
    words: list[Word] = field(default_factory=list)  # how sure it was of each, once the reply is there
    loop: Loop | None = None       # where it got stuck and only repeated itself

    @property
    def speed(self) -> float | None:
        """Tokens per second. The first one is left out: it comes out of reading the message."""
        return (self.tokens - 1) / self.writing if self.tokens > 1 and self.writing > 0 else None

    @property
    def fullness(self) -> float | None:
        return (self.prompt + self.tokens) / self.limit if self.limit else None


def explain_error(ex: Exception, edited: bool = True, second: str | None = None) -> str:
    """What went wrong and what to do about it, in plain words. `edited`: the numbers aren't the original ones.
    `second`: the name of the second model, if that was the one answering."""
    text = str(ex)
    if isinstance(ex, PromptTooLong):
        return text
    if isinstance(ex, (EditError, AnalysisError)):
        return ex.user_message
    if isinstance(ex, MemoryError) or "allocate memory" in text or "out of memory" in text:
        return ("There isn't enough free memory for this reply. Close other programs, or start a new chat, and try "
                "again.")
    if "probability tensor" in text and second:
        return (f"The numbers of “{second}” are broken or far too large, so it can't work out a next word. Tools → "
                "Model health check can say what is wrong with it. Stop comparing with it, or choose another model.")
    if "probability tensor" in text and not edited:
        return ("This model's own numbers are broken or far too large, so it can't work out a next word. Your edits "
                "didn't cause this. Choose Tools → Model health check to see what is wrong with it.")
    if "probability tensor" in text:
        return ("The edited numbers are so extreme that the model can no longer work out a next word. Undo the last "
                "edit, or make it weaker, and try again.")
    return f"Something unexpected went wrong. Try again, or start a new chat. ({type(ex).__name__}: {text})"


class GenWorker(QThread):
    """Writes one reply per pane. A pane that is behind (Compare was just turned on, or a reply was
    stopped) first answers the earlier messages it missed, so both models have had the same conversation."""

    # The pane is "edited", or "original" for the model beside it, also when that is a second model.
    token = Signal(str, str)         # pane, text
    reading = Signal(str, int, int)  # pane, tokens read, tokens to read; before that, tables of the second model
    left_out = Signal(str, int)      # pane, how many of the oldest questions the model no longer sees
    writing = Signal(str, object)    # pane, ReplyInfo, when the first token is there; it stays up to date
    pane_done = Signal(str, str)     # pane, full reply (once per answered message)
    finished_all = Signal()
    failed = Signal(str)

    def __init__(self, store, histories, compare, settings, lease=None, queue=(), original_settings=None,
                 kept=None, left_out=None):
        """`settings` belong to the newest message. `queue` has (text, settings) for each later message the
        original model still has to answer; `original_settings` are for the first one it is behind with."""
        super().__init__()
        self.store, self.compare, self.settings, self.lease = store, compare, settings, lease
        self.original_settings = original_settings or settings
        self.histories = {k: list(h) for k, h in histories.items()}  # ours: the panel edits its own on the UI thread
        self.queue = list(queue)
        self.kept = kept or KeptPrompts()
        self._left_out = dict(left_out or {})
        self.model, self.tokenizer = store.model, store.tokenizer
        self.second = store.second if compare else None
        self.stop_flag = threading.Event()

    def _prompt(self, pane, messages, s):
        """The conversation as model inputs, under the instructions that are set now."""
        if "instructions" in s:
            messages = [m for m in messages if m["role"] != "system"]
            if s["instructions"].strip():
                messages.insert(0, {"role": "system", "content": s["instructions"]})
        before = self._left_out.get(pane, 0)
        limit = self.second.limit if self.second and pane == "original" else context_limit(self.model)
        prompt = fit_prompt(self.tokenizer, messages, limit, s["max_tokens"], before)
        if prompt.left_out != before:
            self._left_out[pane] = prompt.left_out
            self.left_out.emit(pane, prompt.left_out)
        return prompt

    def _generate(self, pane, messages, settings) -> str | None:
        """The reply, or None if it was stopped before there was any."""
        from transformers import StoppingCriteria, StoppingCriteriaList, TextStreamer

        worker, tok, model = self, self.tokenizer, self.model
        pieces, start, first = [], time.perf_counter(), []
        s = {**model_sampling(model), **settings}
        info = ReplyInfo(s["seed"])
        sure = Recorder(model, tok)

        class Emit(TextStreamer):
            size = 0  # characters written

            def put(self, value):
                writing = not self.next_tokens_are_prompt
                if writing:
                    now = time.perf_counter()
                    first.append(now) if not first else None
                    info.tokens, info.writing = info.tokens + 1, now - first[0]
                    if info.tokens == 1:
                        worker.writing.emit(pane, info)
                super().put(value)
                if writing:  # some characters are held back until it is clear what they are; those count too
                    held = tok.decode(self.token_cache, **self.decode_kwargs)[self.print_len:].rstrip("\ufffd")
                    sure.wrote(int(value[-1]), self.size + len(held))

            def on_finalized_text(self, text, stream_end=False):
                if text:
                    if info.wait is None and text.strip():
                        info.wait = time.perf_counter() - start
                    pieces.append(text)
                    self.size += len(text)
                    worker.token.emit(pane, text)

        class Stopper(StoppingCriteria):
            def __call__(self, *a, **k):
                return worker.stop_flag.is_set()

        prompt = self._prompt(pane, messages, s)
        info.prompt, info.limit, info.messages = prompt.size, prompt.limit, prompt.messages
        longest = s["max_tokens"] if prompt.limit is None else min(s["max_tokens"], prompt.limit - prompt.size)
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        kw = dict(prompt.inputs, max_new_tokens=longest, streamer=Emit(tok, skip_prompt=True, skip_special_tokens=True),
                  stopping_criteria=StoppingCriteriaList([Stopper()]), pad_token_id=0 if pad is None else pad,
                  repetition_penalty=s["repetition_penalty"])
        if prompt.stops:
            kw.update(stop_strings=prompt.stops, tokenizer=tok)
        if s["temperature"] > 0:
            kw.update(do_sample=True, **{k: s[k] for k in ("temperature", "top_p", "top_k")}, min_p=s["min_p"] or None)
        else:
            kw.update(do_sample=False, temperature=None, top_p=None, top_k=None, min_p=None)
        self.kept.make_room()
        with torch.inference_mode():
            try:
                cache, info.known = self.kept.read(self.store, pane, prompt.inputs, self.stop_flag.is_set,
                                                   lambda done, of: self.reading.emit(pane, done, of))
            except Stopped:
                return None
            if self.stop_flag.is_set():  # there was nothing left to read, so read() didn't look
                return None
            if cache is not None:
                kw["cache"] = cache
            torch.manual_seed(s["seed"])
            with sure.watching():
                ids = model.generate(**kw)
        self.kept.make_room()
        out = "".join(pieces)
        cut = min((out.find(text) for text in prompt.stops if text in out), default=len(out))
        ends = model.generation_config.eos_token_id
        if self.stop_flag.is_set():
            info.ending = "stopped"
        elif cut == len(out) and int(ids[0, -1]) not in (ends if isinstance(ends, list) else [ends]):
            info.ending = "length" if longest == s["max_tokens"] else "full"
        info.words = sure.words(out[:cut])
        info.loop = find_loop(out[:cut], sure.tokens(out[:cut]))
        return None if info.ending == "stopped" and not out[:cut].strip() else out[:cut]

    def _answer(self, pane, settings, queue=()):
        messages, queue = self.histories[pane], list(queue)
        while not self.stop_flag.is_set():
            out = self._generate(pane, messages, settings)
            if out is None:
                break
            self.pane_done.emit(pane, out)
            if not queue:
                break
            text, settings = queue.pop(0)
            messages += [{"role": "assistant", "content": out}, {"role": "user", "content": text}]

    def run(self):
        edited, second = any(self.store.is_changed(name) for name in self.store.edited_names()), None
        try:
            self._answer("edited", self.settings)
            if self.compare and not self.stop_flag.is_set():
                edited, second = False, self.second.name if self.second else None
                with self.store.compared_weights(
                        self.lease, lambda done, of, _text: self.reading.emit("original", done, of),
                        self.stop_flag.is_set):
                    self._answer("original", self.original_settings, self.queue)
        except Cancelled:
            pass  # Stop was pressed before the second model was there
        except Exception as ex:  # noqa: BLE001 - shown to the user
            self.failed.emit(explain_error(ex, edited, second))
        self.finished_all.emit()
