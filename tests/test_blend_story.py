# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The story in docs/blend-story says what was measured, and its lists of questions open in the app."""
import json
import re
from pathlib import Path

import pytest

from weightpad import checks

FOLDER = Path(__file__).resolve().parents[1] / "docs" / "blend-story"
STORY = (FOLDER / "README.md").read_text(encoding="utf-8")
DATA = json.loads((FOLDER / "results.json").read_text(encoding="utf-8"))
LISTS = {name: checks.ready(checks.read_checks(FOLDER / f"{name}.json")) for name in ("first", "second")}


@pytest.mark.parametrize("pair", DATA["pairs"])
def test_the_table_has_the_measured_numbers(pair):
    found = DATA["pairs"][pair]
    for name, wanted in LISTS.items():
        for answers in found[name].values():
            assert [checks.judge(c, a["text"]).passed for c, a in zip(wanted.checks, answers, strict=True)] == [
                a["passed"] for a in answers]
    cells = [", ".join(str(sum(a["passed"] for a in found[name][share])) for name in LISTS)
             for share in ("0.0", "0.25", "0.5", "0.75", "1.0")]
    row = next(line for line in STORY.splitlines() if line.startswith("| [") and f"/{pair})" in line)
    assert [c.strip() for c in row.strip("|").split("|")][2:] == cells
    share = float(row.split("|")[2].strip(" %")) / 100
    assert share == pytest.approx(found["distance"], abs=0.0005)


def test_the_clip_shows_the_apps_own_test_of_the_first_list():
    result = DATA["in_weightpad"]
    assert [c["question"] for c in result["checks"]] == [c.question for c in LISTS["first"].checks]
    passed = [sum(a["passed"] for a in s["answers"]) for s in result["stops"]]
    assert f"Alone they pass {passed[0]} and {passed[4]} of 40 questions. Half and half passes {passed[2]}," in STORY


def test_links_lead_somewhere():
    for target in re.findall(r"\]\(([^)\s]+)\)", STORY):
        assert "://" in target or (FOLDER / target).is_file(), target
