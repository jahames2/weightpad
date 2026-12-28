# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""A report about the open model and its edits, as one web page or one Markdown file.

`results` holds what there is to tell, every part of it optional:

    changes   list of TensorDiff, from diff.diff_all(); measured here if it is missing
    sweep     SweepResult              layers    ImportanceResult          blind    BlindTest
    lens      LensResult               health    HealthResult
    influence InfluenceResult          checks    ChecksResult
    blend     BlendResult              received  ReceivedResult
    stale     names of the results that were measured before the latest edits, or with another second model

If there is a second model, its numbers take the place of the original ones wherever two models are compared.

`chat` is {"edited": [messages], "original": [messages]}. The file needs nothing else: pictures are inside it, and
it has no scripts and no links. Whatever comes from a model or a preset is escaped, and folders on this computer
are left out. The charts are widgets, so all of this belongs on the UI thread.
"""
from __future__ import annotations

import base64
import html
import re
from datetime import date
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice

from . import __version__, blend, checks, health, influence, lens, received, sweep, system, theme
from . import importance as layers
from .blend_view import fill_blend_chart
from .blind_test import verdict
from .blind_view import pick_text
from .charts import BarChart, Chart, LineChart
from .confidence import percent
from .diff import diff_all
from .diff_view import size_text, strength
from .edits import describe
from .experiment_page import CONFUSION, score_text
from .grid_view import friendly_name
from .health_view import fill_health_chart, table_text
from .influence_view import HEADS, hint_text
from .layers_view import fill_layers_chart
from .preset_io import write_atomic
from .reference import Names, names_of
from .scoring import confusion_change
from .stats import show
from .sweep_view import fill_sweep_chart, original_title

MOST_ROWS = 60
STALE = "These results were measured before the latest edits."
OTHER = "These results are from another comparison than the rest of this report."
CHART_SIZE = 720, 300


# ----------------------------------------------------------------------------- privacy
# C:\Users\Kim Doe\models\x. A name can have spaces in it, but without a folder after it nobody can tell where it ends.
WINDOWS_FOLDER = re.compile(r"""(?:file:///?)?\b[A-Za-z]:[\\/]+Users[\\/]+
                                (?:[^\\/\n“”"'<>|:*?]+([\\/]+[^\s“”"'<>|:*?]*) |
                                [^\\/\n“”"'<>|:*?]+(?=[”"'>]) | [^\s\\/“”"'<>|:*?,;)]+)""", re.I | re.X)


def private(text: str) -> str:
    """Replace folders on this computer by the last part of their path, so no user name gets out."""
    home = str(Path.home())
    own = f"|{re.escape(home)}(?![^/\\s])" if len(home) > 1 else ""
    if system.WINDOWS:  # this user's own name is known, spaces and all
        for folder in (home, home.replace("\\", "/")):
            text = re.sub(re.escape(folder) + r"(?!\w)", lambda _: r"C:\Users\me", text, flags=re.I)
    text = WINDOWS_FOLDER.sub(lambda m: re.split(r"[\\/]", m[0].rstrip("\\/"))[-1] if m[1] else "…", text)
    return re.sub(rf"(?:file://)?(?:~|(?:/run)?/(?:home|Users|media)/[^/\s]+{own})((?:/[^/\s“”\"'<>]*)*)", _last_part,
                  text)


def _last_part(match) -> str:
    path = match.group(1)
    if match.group(0) == "~":  # just a tilde, not a folder
        return "~"
    return path.rstrip("/").rpartition("/")[2] or "…"


def model_name(model_id: str | None) -> str:
    """Hugging Face names stay; of a file or folder only the last part is told."""
    if not model_id:
        return "Unnamed model"
    return system.last_part(model_id) if system.is_path(model_id) else private(model_id)


# ------------------------------------------------------------------------------ charts
def _png(chart: Chart, palette: str) -> str:
    data = QByteArray()
    buffer = QBuffer(data)
    buffer.open(QIODevice.WriteOnly)
    with theme.painting_in(palette):
        chart.render(*CHART_SIZE).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(data.data()).decode()


# ----------------------------------------------------------------------------- content
def _content(store, results: dict, chat) -> list[tuple]:
    """The report as a list of blocks, which both formats know how to write."""
    changes = results.get("changes")
    changes, names = diff_all(store, second=store.second) if changes is None else changes, names_of(store)
    # training moves nearly every number, so there the size of the change tells more than how many there are
    changed = sorted((c for c in changes if c.changed), key=strength if names.second else lambda c: c.percent,
                     reverse=True)
    total, touched = sum(c.count for c in changes), sum(c.changed for c in changes)
    active = [e for e in store.edits if not e.get("off")]
    differ = "different from the second model" if names.second else "changed"
    out = [("title", "WeightPad report"), ("lead", model_name(store.model_id)),
           *([("text", f"Compared with a second model: {names.original}")] if names.second else []),
           ("figures", [(f"{len(active)}", "edit" if len(active) == 1 else "edits"),
                        (f"{len(changed):,} of {len(changes):,}", f"tensors {differ}"),
                        (_percent(touched, total), f"of all numbers {differ}")])]
    out += _edits(store.edits) + _changes(changed, names)
    stale = results.get("stale", ())
    for key, write in (("health", _health), ("checks", _checks), ("blend", _blend), ("sweep", _sweep),
                       ("layers", _layers), ("lens", _lens), ("influence", _influence), ("received", _received),
                       ("blind", _blind)):
        if results.get(key) is not None:
            other = getattr(results[key], "names", names).second != names.second
            out += write(results[key], [("note", OTHER if other else STALE)] if key in stale else [],
                         *([original_title(store)] if key == "sweep" else []))
    if chat:
        out += _chat(chat, names)
    return [*out, ("foot", f"Made with WeightPad {__version__} on {date.today().isoformat()}. The original model "
                           "files were not changed.")]


def _percent(part: int, whole: int) -> str:
    share = 100 * part / whole if whole else 0.0
    if 0 < share < 0.01:
        return "under 0.01%"
    return "over 99.99%" if 99.99 < share < 100 else f"{share:.2f}".rstrip("0").rstrip(".") + "%"


def _edits(edits: list[dict]) -> list[tuple]:
    if not edits:
        return [("heading", "Edits"), ("text", "There are no edits: this is the original model.")]
    items = []
    for e in edits:
        text, exact = describe(e), describe({k: v for k, v in e.items() if k != "label"})
        if exact != text:
            text += f" ({exact})"
        items.append(text + (" · switched off" if e.get("off") else ""))
    return [("heading", "Edits"), ("text", "Applied in this order:"), ("steps", items)]


def _changes(changed: list, names: Names) -> list[tuple]:
    out = [("heading", "What changed")]
    if not changed:
        return [*out, ("text", f"No number differs from {names.said('original')}.")]
    if names.second:
        out.append(("text", f"How {names.said('edited')} differs from {names.said('original')}:"))
    rows = [(friendly_name(c.name), c.name, f"{c.changed:,}",
             size_text(c) if names.second else _percent(c.changed, c.count),
             "broken" if c.largest is None else show(c.largest)) for c in changed[:MOST_ROWS]]
    out.append(("table", ("Part", "Tensor", "Numbers changed", "Size of change" if names.second else "Share",
                          "Largest change"), rows))
    if len(changed) > MOST_ROWS:
        out.append(("text", f"And {len(changed) - MOST_ROWS:,} more tensors with smaller "
                            f"{'changes' if names.second else 'shares'}."))
    if names.second:
        out.append(("small", "Size of change: all changes in the table together, next to the size of the numbers in "
                             f"{names.said('original')}."))
    return out


def _health(result, notes) -> list[tuple]:
    compared = f", compared with {result.base}" if result.base else ""
    out = [("heading", "Model health check"), *notes, ("text", f"Checked: {result.subject}{compared}"),
           ("text", health.finding(result))]
    if health.advice(result):
        out.append(("text", health.advice(result)))
    found = result.broken or result.blank
    if found:
        out.append(("table", ("Part", "Tensor", "What is wrong"),
                    [(friendly_name(t.name), t.name, table_text(t)) for t in found[:MOST_ROWS]]))
        if len(found) > MOST_ROWS:
            out.append(("text", f"And {len(found) - MOST_ROWS:,} more tensors like these."))
    known = [c for c in result.layers if c.share is not None]
    if any(c.share for c in known):
        chart = BarChart("How much the training changed each layer")
        fill_health_chart(chart, result)
        out += [("chart", chart, health.layers_text(result) or "How much the training changed each layer"),
                ("table", ("Layer", "Change", "Numbers that differ"),
                 [(f"{c.layer}", "broken" if c.share is None else health.percent(c.share),
                   _percent(c.changed, c.count)) for c in result.layers])]
    return out + [("small", text) for text in health.notes(result)]


def _checks(result, notes) -> list[tuple]:
    roles = ("edited", "original") if result.compared else ("edited",)
    names, one = result.names, not result.compared
    out = [("heading", "Your own checks"), *notes, ("text", checks.finding(result)),
           ("table", ("Question", "Rule", *(["Result"] if one else map(names.title, roles))),
            [(o.check.question, checks.rule_text(o.check),
              *("passed" if getattr(o, role).passed else "failed" for role in roles)) for o in result.outcomes])]
    for o in result.outcomes:
        failed = [role for role in roles if not getattr(o, role).passed]
        if failed:
            out += [("subheading", o.check.question), *(
                ("reply", "Reply" if one else names.title(role), answer.why if answer.broken else answer.text)
                for role in failed if (answer := getattr(o, role)))]
    return [*out, ("small", " ".join(filter(None, (checks.HINT, names.note))))]


def _blend(result, notes) -> list[tuple]:
    chart = LineChart("Confusion of each blend")
    fill_blend_chart(chart, result)
    n = len(result.checks)
    return [("heading", "Blend two models"), *notes, ("text", blend.finding(result)),
            ("chart", chart, "How confused each blend is"),
            ("table", ("Blend", "Questions passed", "Confusion"),
             [(blend.share_text(s.share, result.names), f"{s.passed} of {n}",
               "broken" if s.score.broken else score_text(s.score.perplexity)) for s in result.stops]),
            ("small", CONFUSION), ("small", " ".join(filter(None, (blend.HINT, result.names.note))))]


def _sweep(result, notes, original: str) -> list[tuple]:
    chart = LineChart("Confusion at each strength")
    fill_sweep_chart(chart, result)
    out = [("heading", "How much can it take?"), *notes,
           ("text", f"Tested: {_action(result.edit)}, at {len(result.points)} "
                    f"strength{'' if len(result.points) == 1 else 's'}."
                    + (" The test was stopped early." if result.cancelled else ""))]
    found = sweep.finding(result)
    if found:
        out.append(("text", found))
    out += [("chart", chart, found or "Confusion at each strength"), ("small", CONFUSION)]
    rows = [("Without this edit", score_text(result.baseline.score.perplexity), "")]
    for p in result.points:
        rows.append((sweep.value_text(result.edit, p.value),
                     "broken" if p.score.broken else score_text(p.score.perplexity),
                     f"The model {confusion_change(sweep.point_rise(result, p))}"))
    out.append(("table", ("Strength", "Confusion score", "In words"), rows))
    for i, prompt in enumerate(result.prompts):
        out += [("subheading", f"Replies to “{prompt}”"),
                ("reply", original, result.original_replies[i])]
        out += [("reply", f"At {sweep.value_text(result.edit, p.value)}",
                 p.replies[i] if p.replies else "(broken, no reply)") for p in result.points]
    return out


def _action(edit: dict) -> str:
    what = {"prune": "deleting the smallest numbers", "random_zero": "deleting random numbers",
            "noise": "adding noise", "scale": "multiplying the numbers"}.get(edit["op"], "changing numbers")
    targets = edit.get("targets", [edit.get("tensor", "")])
    return f"{what} in " + (friendly_name(targets[0]) if len(targets) == 1 else f"{len(targets):,} tensors")


def _layers(result, notes) -> list[tuple]:
    chart = BarChart("How much worse the model gets without each layer")
    fill_layers_chart(chart, result)
    found = layers.finding(result)
    out = [("heading", "Which layers matter most?"), *notes]
    if found:
        out.append(("text", found + (" The test was stopped early." if result.cancelled else "")))
    rows = [(f"{x.layer}", f"The model {confusion_change(x.rise)}") for x in layers.ranked(result)]
    return [*out, ("chart", chart, found or "How much worse the model gets without each layer"),
            ("small", "The taller the bar, the more the layer matters. A bar below the line means the model did better "
                      "without that layer."),
            ("table", ("Without layer", "Most important first"), rows)]


def _lens(result, notes) -> list[tuple]:
    def cell(guesses):
        return f"{guesses[0].word} · {percent(guesses[0].chance)}" if guesses else "broken"

    names, how = result.names, "Answering" if result.mode == lens.CHAT else "Going on after"
    out = [("heading", "Watch the answer form"), *notes, ("text", f"{how} “{result.prompt}”"),
           ("text", lens.finding(result))]
    head = ("After layer", names.original) + ((names.edited, "") if result.compared else ())
    rows = [(f"{r.layer}", cell(r.original)) + (
        (cell(r.edited), "They part ways here" if r.layer == result.parting else "≠" if r.differs else "")
        if result.compared else ()) for r in result.rungs]
    note = f" {names.note}" if names.note and result.mode == lens.CHAT else ""
    return [*out, ("table", head, rows), ("small", "The best guess for the next word after every layer. The last one is "
                                                   f"the model's own answer.{note}")]


def _influence(result, notes) -> list[tuple]:
    parts = list(enumerate(result.parts))
    if len(parts) > MOST_ROWS:  # the ones that mattered most, still in the order of the text
        def weight(row):
            return max((abs(s) for _role, side in result.sides if (s := side.share(row[0])) is not None and s == s),
                       default=0.0)

        parts = sorted(sorted(parts, key=weight, reverse=True)[:MOST_ROWS])
    out = [("heading", "Which words mattered?"), *notes, ("text", influence.finding(result)),
           ("table", ("Left out", "Part of", *(result.names.title(role) for role, _side in result.sides)),
            [(part.text, HEADS[part.where], *("broken" if side.broken else influence.share_text(side.share(i))
                                              for _role, side in result.sides)) for i, part in parts])]
    if len(result.parts) > MOST_ROWS:
        out.append(("text", f"And {len(result.parts) - MOST_ROWS:,} more that mattered less."))
    out += [("reply", result.names.answer(role) + (" (its beginning)" if side.cut else ""), side.reply)
            for role, side in result.sides]
    return [*out, ("small", hint_text(result))]


def _received(result, notes) -> list[tuple]:
    out = [("heading", "What the model really receives"), *notes, ("text", received.finding(result))]
    for t in result.trials:
        out += [("subheading", received.title(result, t.format)), ("text", received.about(result, t.format)),
                ("reply", "What the model received", received.text_of(t.pieces)),
                ("reply", "Its answer", "(broken, no reply)" if t.broken else t.reply),
                ("text", received.verdict(result, t))]
    return [*out, ("small", received.HINT)]


def _blind(test, notes) -> list[tuple]:
    v, names = verdict(test), test.names
    out = [("heading", "Blind taste test"), *notes, ("text", f"{v.title}. {v.text}")]
    for i, r in enumerate(test.rounds, 1):
        out += [("subheading", f"Round {i}: {r.prompt}"), ("text", pick_text(r)),
                ("reply", names.edited, r.edited), ("reply", names.original, r.original)]
    return [*out, ("small", names.note)] if names.note else out


def _chat(chat: dict, names: Names) -> list[tuple]:
    out = []
    titles = (f"Chat with {names.edited}", f"Chat with {names.original}") if names.second else (
        "Chat with the edited model", "Chat with the original model")
    for key, title in zip(("edited", "original"), titles):
        messages = [m for m in chat.get(key, ()) if m.get("role") in ("user", "assistant")]
        if messages:
            out.append(("heading", title))
            out += [("reply", "You" if m["role"] == "user" else "Model", m["content"]) for m in messages]
    return out


# -------------------------------------------------------------------------------- HTML
def _css() -> str:
    def variables(name):
        return " ".join(f"--{role.replace('_', '-')}: {value};" for role, value in theme.PALETTES[name].items()
                        if role in ("bg", "surface", "surface_alt", "border", "text", "muted", "accent", "warning"))

    return f"""
:root {{ color-scheme: light; {variables("light")} }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; padding: 32px 16px; background: var(--bg); color: var(--text);
  font: 16px/1.55 system-ui, sans-serif; }}
main {{ max-width: 800px; margin: 0 auto; }}
h1 {{ margin: 0; font-size: 28px; line-height: 1.25; }}
h2 {{ margin: 48px 0 12px; padding-bottom: 8px; border-bottom: 1px solid var(--border); font-size: 21px; }}
h3 {{ margin: 24px 0 8px; font-size: 16px; }}
p {{ margin: 0 0 12px; }}
h1, h2, h3, p, li, blockquote, td {{ overflow-wrap: anywhere; }}
.lead {{ margin: 4px 0 24px; color: var(--muted); font-size: 18px; }}
.small, footer {{ color: var(--muted); font-size: 14px; }}
.note {{ color: var(--warning); }}
.figures {{ display: flex; flex-wrap: wrap; gap: 12px; }}
.figures div {{ flex: 1 1 180px; padding: 16px; background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; }}
.figures strong {{ display: block; font-size: 24px; line-height: 1.3; }}
.figures span {{ color: var(--muted); }}
ol {{ margin: 0; padding-left: 28px; }}
li {{ margin-bottom: 4px; }}
.table {{ overflow-x: auto; margin: 0 0 16px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 14px; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 6px 12px 6px 0; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
td:nth-child(n+3) {{ overflow-wrap: normal; }}
th {{ color: var(--muted); font-weight: 600; }}
img {{ display: block; width: 100%; height: auto; border: 1px solid var(--border); border-radius: 8px; }}
img.dark {{ display: none; }}
figure {{ margin: 16px 0 12px; }}
blockquote {{ margin: 0 0 12px; padding: 12px 16px; background: var(--surface); border: 1px solid var(--border);
  border-radius: 8px; white-space: pre-wrap; }}
blockquote b {{ display: block; margin-bottom: 4px; color: var(--muted); font-size: 14px; }}
footer {{ margin-top: 48px; padding-top: 12px; border-top: 1px solid var(--border); }}
@media screen and (prefers-color-scheme: dark) {{
  :root {{ color-scheme: dark; {variables("dark")} }}
  img.light {{ display: none; }}
  img.dark {{ display: block; }}
}}
@media print {{
  body {{ padding: 0; background: none; font-size: 11pt; }}
  main {{ max-width: none; }}
  h2, h3 {{ break-after: avoid; }}
  figure, blockquote, tr, .figures {{ break-inside: avoid; }}
}}
"""


def _tag(name: str, text: str, css: str = "") -> str:
    return f"<{name}{f' class={chr(34)}{css}{chr(34)}' if css else ''}>{html.escape(private(text))}</{name}>"


def _html_block(kind: str, *parts) -> str:
    simple = {"title": ("h1", ""), "lead": ("p", "lead"), "heading": ("h2", ""), "subheading": ("h3", ""),
              "text": ("p", ""), "small": ("p", "small"), "note": ("p", "note"), "foot": ("footer", "")}
    if kind in simple:
        name, css = simple[kind]
        return _tag(name, parts[0], css)
    if kind == "figures":
        return '<div class="figures">' + "".join(
            f"<div>{_tag('strong', value)}{_tag('span', name)}</div>" for value, name in parts[0]) + "</div>"
    if kind == "steps":
        return "<ol>" + "".join(_tag("li", item) for item in parts[0]) + "</ol>"
    if kind == "table":
        head, rows = parts
        return ('<div class="table"><table><thead><tr>' + "".join(_tag("th", h) for h in head) + "</tr></thead><tbody>"
                + "".join("<tr>" + "".join(_tag("td", c) for c in row) + "</tr>" for row in rows)
                + "</tbody></table></div>")
    if kind == "chart":
        chart, alt = parts
        alt = html.escape(private(alt), quote=True)
        return "<figure>" + "".join(f'<img class="{name}" src="{_png(chart, name)}" alt="{alt}">'
                                    for name in ("light", "dark")) + "</figure>"
    who, text = parts  # a reply
    return f"<blockquote>{_tag('b', who)}{html.escape(private(text or '(the model wrote nothing)'))}</blockquote>"


def build_report(store, results: dict, chat: dict | None = None) -> str:
    """The report as a web page. It follows the reader's light or dark setting and prints in light colours."""
    body = "\n".join(_html_block(*block) for block in _content(store, results, chat))
    title = html.escape(f"WeightPad report: {model_name(store.model_id)}")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>{_css()}</style>
</head>
<body>
<main>
{body}
</main>
</body>
</html>
"""


# ---------------------------------------------------------------------------- Markdown
def _md(text: str) -> str:
    """Text that shows up as it is: no formatting, no HTML, and web addresses don't turn into links."""
    text = re.sub(r"([\\`*_{}\[\]<>#|~&@!$])", r"\\\1", private(text))
    text = text.replace("://", ":\\/\\/").replace("www.", "www\\.")
    return re.sub(r"(?m)^(\s*)([-+=]|\d+(?=[.)](?:\s|$)))", lambda m: m[1] + (
        f"\\{m[2]}" if not m[2].isdigit() else m[2] + "\\"), text)


def _md_line(text: str) -> str:
    return _md(" ".join(text.split()))


def _md_block(kind: str, *parts) -> str:
    before = {"title": "# ", "lead": "", "heading": "## ", "subheading": "### ", "text": "", "small": "", "note": "",
              "foot": "---\n\n"}
    if kind in before:
        return before[kind] + _md_line(parts[0])
    if kind == "figures":
        return "\n".join(f"- **{_md_line(value)}** {_md_line(name)}" for value, name in parts[0])
    if kind == "steps":
        return "\n".join(f"{i}. {_md_line(item)}" for i, item in enumerate(parts[0], 1))
    if kind == "table":
        head, rows = parts
        lines = ["| " + " | ".join(map(_md_line, row)) + " |" for row in (head, *rows)]
        return "\n".join([lines[0], "|" + " --- |" * len(head), *lines[1:]])
    if kind == "chart":
        chart, alt = parts
        return f"![{_md_line(alt)}]({_png(chart, 'light')})"
    who, text = parts  # a reply
    lines = _md(text or "(the model wrote nothing)").splitlines()
    return f"> **{_md_line(who)}**\n>\n" + "\n".join(f"> {line}\\" if line.strip() else ">" for line in lines[:-1]
                                                    ) + ("\n" if len(lines) > 1 else "") + f"> {lines[-1]}"


def build_markdown(store, results: dict, chat: dict | None = None) -> str:
    """The same report as Markdown, for notes and README files."""
    return "\n\n".join(_md_block(*block) for block in _content(store, results, chat)) + "\n"


def save_report(path, store, results: dict, chat: dict | None = None) -> Path:
    """Write the report as Markdown if the name ends in .md, else as a web page. An older file is replaced whole."""
    path = Path(path)
    build = build_markdown if path.suffix.lower() == ".md" else build_report
    write_atomic(path, build(store, results, chat))
    return path
