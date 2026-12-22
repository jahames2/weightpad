# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The links for supporting WeightPad, and the only code that opens them.

WeightPad is free and funded by donations. It says so in two places (support_view.py): a friendly
card at every start, and the window behind the heart button. Nothing else asks for money. No feature
is locked, and nothing is tracked: whether someone opened a link is neither sent nor remembered, and
never changes what is shown. A link opens in the user's own browser, and only when they click it.

The page name is also in .github/FUNDING.yml. While an address below is empty (or isn't exactly the
kind of address it should be) nothing is opened: the donate button says the page is coming soon, and the GitHub
buttons aren't shown.
"""
from __future__ import annotations

import re

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices

SUPPORT_URLS: dict[str, str] = {
    "Ko-fi": "https://ko-fi.com/jahames1",
}
PROJECT_URL = "https://github.com/jahames2/weightpad"

# The whole address has to match, so a typo can never send anyone to somebody else's page.
_KOFI_PAGE = re.compile(r"https://(www\.)?ko-fi\.com/\w+/?", re.ASCII)
_GITHUB_PROJECT = re.compile(r"https://(www\.)?github\.com/[\w-]+/[\w.-]+/?", re.ASCII)


def donate_url() -> str:
    """The Ko-fi page, or "" while there is none."""
    url = SUPPORT_URLS.get("Ko-fi", "")
    return url if _KOFI_PAGE.fullmatch(url) else ""


def project_url() -> str:
    """The public source code, or "" while there is none."""
    return PROJECT_URL if _GITHUB_PROJECT.fullmatch(PROJECT_URL) else ""


def open_link(url: str) -> bool:
    """Open one of the two addresses above in the user's browser. False if that didn't work."""
    return url in (donate_url(), project_url()) and url != "" and QDesktopServices.openUrl(QUrl(url))
