# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The web page in docs/: complete recordings, the app's own colours and words, and nothing from other sites."""
import json
import math
import re
from pathlib import Path

from weightpad import models, theme

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGE = (DOCS / "index.html").read_text(encoding="utf-8")
SCRIPT = (DOCS / "recordings.js").read_text(encoding="utf-8")
DATA = json.loads(SCRIPT.removeprefix("window.RECORDINGS = ").rstrip().removesuffix(";"))


def test_every_step_has_an_answer_to_every_question():
    assert DATA["model"] == models.DEFAULT_MODEL
    rows, columns = (range(*DATA[side]) for side in ("rows", "columns"))
    assert len(DATA["numbers"]) == len(DATA["one"]) == len(rows) * len(columns) == 48
    for step in [DATA["original"], *DATA["smallest"], *DATA["random"], *DATA["one"]]:
        assert len(step["replies"]) == len(DATA["questions"]) == 4


def test_more_is_deleted_at_every_step():
    for way in ("smallest", "random"):
        shares = [step["share"] for step in DATA[way]]
        assert shares == sorted(set(shares)) and shares[0] > 0
        for less, more in zip(DATA[way], DATA[way][1:]):
            assert set(less["gone"]) <= set(more["gone"]) <= set(range(48))


def test_it_has_the_colours_of_the_app():
    colours = re.findall(r"--(\w+): light-dark\((#\w+), (#\w+)\);", PAGE)
    assert len(colours) == 15
    for role, light, dark in colours:
        assert (theme.PALETTES["light"][role], theme.PALETTES["dark"][role]) == (light, dark), role


def test_it_loads_nothing_from_other_sites():
    loaded = re.findall(r'<(?:script|img|link|iframe)\b[^>]*?\b(?:src|href)="([^"]+)"', PAGE)
    assert sorted(loaded) == ["icon.svg", "icon.svg", "recordings.js"]
    assert all((DOCS / name).is_file() for name in loaded)
    assert not re.search(r"\bfetch\(|XMLHttpRequest|sendBeacon|@import|url\(", PAGE)
    assert (DOCS / re.search(r"weightpad/(screenshots/[\w.-]+)", PAGE).group(1)).is_file()


def test_what_the_page_says_about_the_recordings_is_true():
    smallest, random = ({step["share"]: step["replies"][0] for step in DATA[way]} for way in ("smallest", "random"))
    assert "The capital of France is Paris" in smallest[0.3]
    assert re.search("[\u4e00-\u9fff]", random[0.04]) and "Paris" not in random[0.04]
    assert (DATA["smallest"][3 - 1]["share"], DATA["random"][5 - 1]["share"]) == (0.3, 0.04)  # where its links lead
    worse = [i for i, step in enumerate(DATA["one"]) if step["loss"] - DATA["original"]["loss"] > math.log(2)]
    assert len(worse) == 1 and "Paris" not in DATA["one"][worse[0]]["replies"][0]
