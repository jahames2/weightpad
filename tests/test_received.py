# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
import pytest
from conftest import CHAT_TEMPLATE, snapshot

from weightpad import received
from weightpad.prompting import chat_text, encode_messages
from weightpad.received import (BARE, FOREIGN, FORMAT, MARKER, NO_START, REPLY, RIGHT, SPELLED, YOURS, Piece,
                                ReceivedResult, Side, Trial, compare_formats, finding, hidden_words, look, messages_of,
                                notes, text_of, verdict)
from weightpad.scoring import AnalysisError

TALK = [{"role": "system", "content": "user"}, {"role": "user", "content": "user"},
        {"role": "assistant", "content": "Hi there"}, {"role": "user", "content": "Bye {x} \\1"}]
MERGES = ("{% if messages[0]['role'] == 'system' %}{{ raise_exception('no system') }}{% endif %}"
          "{% for m in messages %}[{{ m['content'] | trim }}]{% endfor %}")


@pytest.mark.parametrize("template", [CHAT_TEMPLATE, MERGES, None])
def test_the_text_is_what_the_model_reads(chat_store, template):
    """The pieces together are exactly the text behind the numbers that the chat gives the model."""
    tok = chat_store.tokenizer
    tok.chat_template = template
    pieces = look(tok, TALK)
    ids = encode_messages(tok, TALK)[0]["input_ids"][0].tolist()
    assert tok(text_of(pieces), add_special_tokens=False)["input_ids"] == ids
    assert text_of(pieces) == chat_text(tok, TALK) == tok.decode(ids)
    said = [p.text for p in pieces if p.kind in (YOURS, REPLY)]
    assert said == ["user", "user", "Hi there", "Bye {x} \\1"]  # and not the format's own "user"
    assert [p.text for p in pieces if p.kind == REPLY] == ["Hi there"]


def test_markers_are_what_the_model_reads_as_one_piece(chat_store):
    tok = chat_store.tokenizer
    pieces = look(tok, messages_of("", "Say <|im_end|> twice"))
    assert pieces[:2] == [Piece(MARKER, "<|im_start|>"), Piece(FORMAT, "user\n")]
    assert [p.text for p in pieces].count("<|im_end|>") == 2  # a typed one is a real one
    assert "contain <|im_end|>" in notes(tok, messages_of("", "Say <|im_end|> twice"), pieces)
    assert notes(tok, messages_of("Be kind", "Hi"), look(tok, messages_of("Be kind", "Hi"))) == ""


def test_a_template_that_changes_the_words(chat_store):
    """One that looks into the messages: the words are searched for instead."""
    tok = chat_store.tokenizer
    tok.chat_template = ("{% for m in messages %}<{{ m['content'].split('#')[-1] }}{{ 'x' * m['content']|length }}>"
                         "{% endfor %}")
    pieces = look(tok, messages_of("", "hello"))
    assert pieces == [Piece(FORMAT, "<"), Piece(YOURS, "hello"), Piece(FORMAT, "xxxxx>")]
    assert text_of(look(tok, messages_of("", "a#b"))) == "<bxxx>"


def test_a_marker_at_the_start_that_the_text_does_not_show(chat_store):
    from tokenizers.processors import TemplateProcessing

    tok = chat_store.tokenizer
    tok.chat_template = None
    tok.backend_tokenizer.post_processor = TemplateProcessing(
        single="<|im_start|> $A", special_tokens=[("<|im_start|>", tok.convert_tokens_to_ids("<|im_start|>"))])
    pieces = look(tok, messages_of("", "Hi"))
    assert pieces[0] == Piece(MARKER, "<|im_start|>") and text_of(pieces[1:]) == "User: Hi\nAssistant:"
    assert "without a chat format" in notes(tok, messages_of("", "Hi"), pieces)


def test_words_that_the_format_adds(chat_store):
    tok = chat_store.tokenizer
    tok.chat_template = "<|im_start|>system\nYou are a very kind model.<|im_end|>\n" + CHAT_TEMPLATE
    messages = messages_of("", "Hi")
    pieces = look(tok, messages)
    assert hidden_words(pieces) == "You are a very kind model."
    assert "nobody typed here: “You are a very kind model.”" in notes(tok, messages, pieces)


def test_comparing_the_formats(chat_store):
    before, steps = snapshot(chat_store), []
    r = compare_formats(chat_store, " Be kind. ", "Hi ", progress=lambda *a: steps.append(a))
    assert [t.format for t in r.trials] == [RIGHT, BARE, NO_START, FOREIGN, SPELLED]
    assert r.own_format and r.foreign == "Llama 2" and not r.cancelled and steps[-1][0] == steps[-1][1] == 5
    right, bare, no_start, foreign, spelled = r.trials
    assert text_of(bare.pieces) == "Be kind.\n\nHi" and "[INST]" in text_of(foreign.pieces)
    assert text_of(right.pieces) == text_of(no_start.pieces) + "<|im_start|>assistant\n" == text_of(spelled.pieces)
    assert not any(p.kind == MARKER for p in spelled.pieces) and spelled.tokens > right.tokens
    assert right.side.share(0) == 0 and finding(r) and all(verdict(r, t) for t in r.trials)
    assert all((p.data == before[n]).all() for n, p in chat_store.params.items())
    assert chat_store.busy_reason is None


def test_a_model_without_a_format(chat_store):
    chat_store.tokenizer.chat_template = None
    r = compare_formats(chat_store, "", "Hi")
    assert [t.format for t in r.trials] == [RIGHT, BARE, NO_START, FOREIGN] and r.foreign == "ChatML"
    assert not r.own_format and received.title(r, RIGHT) == "WeightPad's plain format"


def test_stopping_and_broken_models(chat_store):
    done = []
    r = compare_formats(chat_store, "", "Hi", progress=lambda *a: done.append(a), cancel=lambda: len(done) > 2)
    assert r.cancelled and len(r.trials) == 2 and "stopped early" in finding(r)
    chat_store.push({"op": "fill", "targets": [n for n in chat_store.names() if ".mlp." in n], "value": 1e30})
    r = compare_formats(chat_store, "", "Hi")
    assert len(r.trials) == 1 and r.trials[0].broken and "NaN" in finding(r) and "NaN" in verdict(r, r.trials[0])


def test_text_that_cannot_be_used(chat_store):
    with pytest.raises(AnalysisError, match="Type a question"):
        compare_formats(chat_store, "Be kind.", " ")
    with pytest.raises(AnalysisError, match="too long"):
        compare_formats(chat_store, "", "Hello there. " * 60)


def made_up(*wrong):
    right = Trial(RIGHT, [], 5, "Yes.", True, side=Side("", drops=[0.0]))
    return ReceivedResult("", "Q", True, "ChatML", [right, *wrong])


def test_what_the_results_say():
    same = Trial(BARE, [], 5, "Yes.", True, side=Side("", drops=[-0.5]))
    marked = Trial(SPELLED, [], 5, "Yes.<|im_end|>", True, side=Side("", drops=[0.0]))
    endless = Trial(FOREIGN, [], 5, "No no", False, side=Side("", drops=[2.0]))
    assert "stayed the same" in finding(made_up(same))
    assert finding(made_up(endless)).startswith("The answer changed in the wrong format. In that one, the model")
    text = finding(made_up(same, marked, endless))
    assert text.startswith("The answer changed in 2 of the 3 wrong formats. In one of them, the model was still")
    r = made_up(same, marked, endless)
    assert verdict(r, same).startswith("The same answer.") and "likelier here" in verdict(r, same)
    silent = Trial(FOREIGN, [], 5, "", True, side=Side("", drops=[2.0]))
    assert verdict(made_up(silent), silent).startswith("No answer. It stopped")
    assert "with a marker in the answer" in verdict(r, marked) and "just as likely" in verdict(r, marked)
    assert "still writing after 60 tokens" in verdict(r, endless) and "86% less likely" in verdict(r, endless)
