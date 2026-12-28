# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""`weightpad check` and `weightpad health`: your own checks and the health check without the window.

For scripts and automatic tests: results go to stdout, everything else to stderr, and the exit code says how it went.
Only models that are on this computer are used, so nothing is ever downloaded. No Qt in here.
"""
from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from contextlib import redirect_stdout

GOOD, BAD, NOT_DONE = 0, 1, 2
CODES = "exit codes: 0 = passed, 1 = not passed, 2 = it couldn't be done"


class Problem(Exception):
    """This can't be done. The message is a plain sentence."""


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")  # a model may write letters that this terminal doesn't have
    args = _parser().parse_args(argv)
    from .edits import EditError
    from .scoring import AnalysisError

    out = sys.stdout
    try:
        with redirect_stdout(sys.stderr):  # whatever a library prints isn't part of the result
            text, code = args.run(args)
    except (AnalysisError, EditError) as ex:
        problem = ex.user_message
    except Problem as ex:
        problem = str(ex)
    except MemoryError:
        problem = "There isn't enough free memory for this. Close other programs, or choose a smaller model."
    except KeyboardInterrupt:
        problem = "Stopped."
    else:
        print(text, file=out)
        return code
    print(problem, file=sys.stderr)
    return NOT_DONE


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="weightpad", description="WeightPad without its window.", epilog=CODES)
    commands = parser.add_subparsers(required=True, metavar="check | health")
    where = "a model folder, a .gguf file, or the name of a downloaded model"
    p = commands.add_parser("check", help="ask a model your own questions and see which ones it passes", epilog=CODES)
    p.add_argument("model", help=where)
    p.add_argument("questions", help="a file made with “Save as…” on the page “Your own checks”")
    p.add_argument("--against", metavar="MODEL", help="ask this model, or the first one with this LoRA, too, and show "
                                                     "what got better and what broke")
    p.add_argument("--preset", metavar="FILE", help="make the edits of this preset first, and compare with the "
                                                    "original numbers")
    p.add_argument("--at-least", type=int, metavar="N", help="how many have to pass (all of them if you don't say)")
    p.add_argument("--json", action="store_true", help="print the result as JSON, for other programs")
    p.set_defaults(run=_check)
    p = commands.add_parser("health", help="look for broken numbers and blank tables in a model", epilog=CODES)
    p.add_argument("model", help="a model folder, a .safetensors file, or the name of a downloaded model")
    p.add_argument("--base", metavar="MODEL",
                   help="the model it was trained from, to see how much the training changed")
    p.add_argument("--json", action="store_true", help="print the result as JSON, for other programs")
    p.set_defaults(run=_health)
    return parser


def _say(text: str):
    print(text, file=sys.stderr, flush=True)


def clean(text: str, indent: str = "") -> str:
    """Text from a model or a file, without the invisible characters that can change what a terminal shows."""
    lines = "\n".join(text.splitlines()).replace("\t", "    ").split("\n")
    return "\n".join(indent + "".join(c for c in line if unicodedata.category(c) not in ("Cc", "Cf", "Cs"))
                     for line in lines)


def _here(name: str) -> str:
    """A folder or file of this name comes first; anything else is the name of a downloaded model."""
    from . import models

    twin = models.local_twin(name)
    return str(twin) if twin else name


# ------------------------------------------------------------------------------- check
def _open(name: str):
    """The model, opened. It has to be on this computer."""
    import transformers

    from . import models
    from .model_store import LoadError, ModelStore

    transformers.utils.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    model_id = _here(name)
    try:
        source = models.parse(model_id)
    except models.SourceError as ex:
        raise Problem(str(ex)) from None
    if not models.is_downloaded(source):
        raise Problem(f"“{name}” isn't on this computer. Download it in WeightPad's Models window first, or give the "
                      "path of a model folder.")
    _say(f"Opening {source.display_name}…")
    store = ModelStore()
    try:
        store.load(model_id)
    except LoadError as ex:
        raise Problem(str(ex)) from None
    except MemoryError:
        raise
    except Exception as ex:  # noqa: BLE001 - the libraries raise all kinds of errors
        raise Problem(models.friendly_error(ex, model_id)) from None
    return store, source.display_name


def _is_lora(name: str) -> bool:
    from . import models

    try:
        folder = models.folder_of(_here(name))
        return folder is not None and models.is_lora(folder.parent if folder.is_file() else folder)
    except models.SourceError:
        return False


def _progress(done: int, total: int, text: str):
    if text:
        _say(f"[{done + 1}/{total}] {text}")


def _check(args) -> tuple[str, int]:
    from . import checks
    from .preset_io import PresetError, read_preset
    from .reference import Names, examine

    if args.against and args.preset:
        raise Problem("Use --against or --preset, not both: each of them already says what to compare with.")
    wanted = checks.ready(checks.read_checks(args.questions))
    n = len(wanted.checks)
    least = n if args.at_least is None else args.at_least
    if not 0 <= least <= n:
        raise Problem(f"--at-least should be from 0 to {n}, the number of questions in this file.")
    edits = []
    if args.preset:
        try:
            edits = read_preset(args.preset)["edits"]
        except PresetError as ex:
            raise Problem(str(ex)) from None
    store, name = _open(args.model)
    if edits:
        warnings = store.set_edits(edits)
        if warnings:
            raise Problem(f"This preset doesn't fit this model. {' '.join(warnings)}")
    addon = bool(args.against) and _is_lora(args.against)
    if addon:
        _say("Checking that the LoRA fits…")
        store.set_second(examine(store, _here(args.against)))
    result = checks.run_checks(store, wanted, progress=_progress)
    if addon and result.names.note:
        _say(clean(result.names.note))
    if args.against and not addon:
        store.unload()  # one after the other: two models don't have to fit in memory, or be built the same way
        store, other = _open(args.against)
        if other == name:
            name, other = f"{name} (first)", f"{name} (second)"
        for outcome, o in zip(result.outcomes, checks.run_checks(store, wanted, progress=_progress).outcomes):
            outcome.original = o.edited
        result.names = Names(name, other, name, other, "other")
    code = GOOD if result.passed() >= least else BAD
    if args.json:
        return _json(_check_data(result, code)), code
    return _check_text(result), code


def _check_data(result, code: int) -> dict:
    def side(answer):
        return {"reply": None if answer.broken else answer.text, "passed": answer.passed, "why": answer.why}

    out = {"passed": result.passed(), "questions": len(result.outcomes), "good_enough": code == GOOD}
    if result.compared:
        out["other_passed"] = result.passed("original")
    out["checks"] = [{"question": o.check.question, o.check.rule: o.check.answers, **side(o.edited),
                      **({"other": side(o.original)} if o.original else {})} for o in result.outcomes]
    return out


def _check_text(result) -> str:
    from . import checks

    lines = []
    for title, found in checks.groups(result):
        if not found:
            continue
        lines += [f"{clean(title)} ({len(found)})", ""]
        for o in found:
            lines += [clean(f"{'PASS' if o.edited.passed else 'FAIL'}  {' '.join(o.check.question.split())}"),
                      clean(f"      {checks.rule_text(o.check)}.")]
            sides = [("Reply", o.edited)] if not result.compared else [
                (result.names.edited, o.edited), (result.names.original, o.original)]
            for name, answer in sides:
                reply = answer.why if answer.broken else answer.text or "(nothing)"
                if result.compared:
                    name += f", {'passed' if answer.passed else 'failed'}"
                lines += [clean(f"{name}:", " " * 6), clean(reply, " " * 8)]
            lines.append("")
    return "\n".join([*lines, clean(checks.finding(result))])


# ------------------------------------------------------------------------------ health
def _health(args) -> tuple[str, int]:
    from . import health
    from .model_store import ModelStore

    _say("Looking at every number…")
    result = health.check(ModelStore(), _here(args.model), _here(args.base) if args.base else None)
    code = GOOD if result.verdict == "healthy" else BAD
    if args.json:
        return _json(_health_data(result)), code
    parts = [health.finding(result), health.advice(result), health.layers_text(result)]
    found = result.broken or result.blank
    parts.append("\n".join(f"- {t.name}: {_wrong(t)}" for t in found))
    parts.append("\n".join(health.notes(result)))
    return clean("\n\n".join(filter(None, parts))), code


def _wrong(table) -> str:
    if table.broken:
        return f"{table.broken:,} of {table.count:,} numbers broken"
    return f"every number is {table.same:g}"


def _health_data(result) -> dict:
    from . import health

    out = {"model": result.subject, "verdict": result.verdict, "finding": health.finding(result),
           "broken": {t.name: t.broken for t in result.broken}, "blank": [t.name for t in result.blank]}
    if result.base:
        out |= {"base": result.base, "change": result.total.share,
                "layers": {str(c.layer): c.share for c in result.layers}}
    return out


def _json(data: dict) -> str:
    return json.dumps(data, indent=1, ensure_ascii=False)
