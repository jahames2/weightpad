# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Turning a conversation into what a model reads. No Qt here: the experiments use it too."""
from __future__ import annotations

from dataclasses import dataclass

from .edits import is_int, is_number

# What WeightPad uses where a model's own files say nothing.
SAMPLING = {"temperature": 0.7, "top_p": 0.95, "top_k": 50, "min_p": 0.0, "repetition_penalty": 1.0}
# The smallest and largest value of each setting that makes sense.
LIMITS = {"temperature": (0.0, 2.0), "top_p": (0.01, 1.0), "top_k": (0, 1000), "min_p": (0.0, 1.0),
          "repetition_penalty": (0.5, 3.0)}
MIN_REPLY = 16      # tokens: with less room than this for a reply, there is no point in starting one
AFTER_CUT = 0.75    # leaving out older messages makes some extra room, so it isn't needed again for every message


class PromptTooLong(ValueError):
    """Even the latest message alone doesn't fit in the model. The text is a plain sentence."""


def encode_messages(tok, messages):
    """(model inputs, texts that end a reply) for a conversation.

    Some models refuse a system message and some have no chat format at all; both can still chat.
    """
    if not getattr(tok, "chat_template", None):
        enc, stops = tok(chat_text(tok, messages), return_tensors="pt"), ["\nUser:"]
    else:
        enc = _use_template(tok, messages, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        stops = []
    return {k: enc[k] for k in ("input_ids", "attention_mask") if k in enc}, stops


def chat_text(tok, messages, start: bool = True) -> str:
    """The same conversation as the text those inputs stand for. `start`: with the sign that a reply comes next."""
    if getattr(tok, "chat_template", None):
        return _use_template(tok, messages, add_generation_prompt=start, tokenize=False)
    names = {"system": "", "user": "User: ", "assistant": "Assistant: "}
    return "\n".join(names[m["role"]] + m["content"] for m in messages) + ("\nAssistant:" if start else "")


def _use_template(tok, messages, **kw):
    try:
        return tok.apply_chat_template(messages, **kw)
    except Exception:  # noqa: BLE001 - templates raise all kinds of errors
        if messages[0]["role"] != "system" or len(messages) < 2:
            raise
        first = {**messages[1], "content": messages[0]["content"] + "\n\n" + messages[1]["content"]}
        return tok.apply_chat_template([first, *messages[2:]], **kw)


@dataclass
class Prompt:
    inputs: dict        # what model.generate() takes
    stops: list[str]    # texts that end a reply
    left_out: int       # how many of the oldest questions, with their replies, didn't fit
    size: int           # in tokens
    limit: int | None   # how many tokens the model can read at once, if it says so
    messages: list[dict]  # the ones that did fit


def fit_prompt(tok, messages, limit: int | None, reply_tokens: int, left_out: int = 0) -> Prompt:
    """The conversation as model inputs, without its oldest messages if it is too long for the model.

    `messages` may start with a system message, which always stays, and ends with the user message to answer.
    `left_out` is how many questions were left out last time: they stay out, so the start of the text is the same.
    """
    system = [m for m in messages[:1] if m["role"] == "system"]
    rest = messages[len(system):]
    most = len(rest) // 2

    def encode(n):
        kept = system + rest[2 * n:]
        inputs, stops = encode_messages(tok, kept)
        return Prompt(inputs, stops, n, inputs["input_ids"].shape[1], limit, kept)

    prompt = encode(min(left_out, most))
    if limit is None:
        return prompt
    room = limit - min(reply_tokens, limit // 4)
    if prompt.size > room and prompt.left_out < most:
        low, high = prompt.left_out + 1, most
        while low < high:
            middle = (low + high) // 2
            if encode(middle).size <= room * AFTER_CUT:
                high = middle
            else:
                low = middle + 1
        prompt = encode(low)
    if prompt.size > limit - min(MIN_REPLY, limit // 4):
        raise PromptTooLong(
            f"This message is too long for the model. Together with the instructions it is {prompt.size:,} tokens "
            f"(pieces of words), and this model can read {limit:,} at once. Make it shorter and send it again.")
    return prompt


def context_limit(model) -> int | None:
    """How many tokens the model can take in at once, or None if its files don't say."""
    return config_limit(getattr(model, "config", None))


def config_limit(config) -> int | None:
    limit = getattr(config.get_text_config(), "max_position_embeddings", None) if config is not None else None
    return limit if is_int(limit) and limit > 1 else None


def suggested_sampling(model) -> dict:
    """The sampling values a model's own files ask for, without those that make no sense."""
    config = getattr(model, "generation_config", None)
    out = {}
    for key, (low, high) in LIMITS.items():
        value = getattr(config, key, None)
        if (is_int if key == "top_k" else is_number)(value) and low <= value <= high:
            out[key] = value if key == "top_k" else float(value)
    return out


def model_sampling(model) -> dict:
    """The sampling values to use with a model unless the user chose others."""
    return {**SAMPLING, **suggested_sampling(model)}
