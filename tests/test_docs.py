# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The README and the changelog say what the code does, where that can be checked."""
import json
import re
from pathlib import Path

import pytest

import weightpad
from weightpad import models
from weightpad.agent_bridge import INSTALL
from weightpad.agents_dialog import setup_texts

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def anchors(text):
    """The names GitHub gives to the headings of a page."""
    return {re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", text, re.M)}


def test_the_changelog_starts_with_this_version():
    first = re.search(r"^## (\S+)", (ROOT / "CHANGELOG.md").read_text(encoding="utf-8"), re.M)
    assert first.group(1) == weightpad.__version__


def test_the_readme_has_the_recommended_models_with_their_real_figures():
    rows = [f"| {m.name} | {models.gb(m.download)} | {models.gb(models.ram_needed(m.params, m.cache_per_token))} | "
            f"{models.gb(models.ram_comfortable(m.params, m.cache_per_token))} |" for m in models.CATALOG]
    assert "\n".join(rows) in README
    assert {m.licence for m in models.CATALOG} == {"Apache-2.0"}


def test_the_readme_sets_up_agents_like_the_app_does():
    assert f"python -m pip install '{INSTALL}'" in README
    texts = {app: text for app, _how, text in setup_texts(["/path/to/weightpad/run.sh", "mcp"], windows=False)}
    assert texts["Claude Code"] in README and texts["Claude Code, without the plugin"] in README and texts["Codex"] in README
    block = re.search(r"```json\n(.*?)```", README, re.S).group(1)
    for app in ("Claude Desktop", "Cursor", "LM Studio"):
        assert json.loads(block) == json.loads(texts[app])


@pytest.mark.parametrize("page", ["README.md", "CONTRIBUTING.md", "CHANGELOG.md"])
def test_links_inside_the_project_lead_somewhere(page):
    text = (ROOT / page).read_text(encoding="utf-8")
    for target in re.findall(r"(?<!!)\[[^\]]+\]\(([^)\s]+)\)", text):
        if "://" not in target:
            name, _, anchor = target.partition("#")
            assert (ROOT / (name or page)).is_file(), target
            assert not anchor or anchor in anchors((ROOT / (name or page)).read_text(encoding="utf-8")), target
