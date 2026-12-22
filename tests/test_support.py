# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Donations: one friendly card at every start, one heart button, only our own links, nothing remembered."""
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QLabel, QPushButton

from weightpad import support, support_view, system

from window_helpers import *  # noqa: F403

ROOT = Path(__file__).resolve().parents[1]
REAL_KOFI = support.SUPPORT_URLS["Ko-fi"]
KOFI, GITHUB = "https://ko-fi.com/example", "https://github.com/example/weightpad"


@pytest.fixture(autouse=True)
def opened(monkeypatch):
    """The addresses that were opened. No links are set up unless a test does it."""
    monkeypatch.setattr(support, "SUPPORT_URLS", {"Ko-fi": ""})
    monkeypatch.setattr(support, "PROJECT_URL", "")
    seen = []
    monkeypatch.setattr(support.QDesktopServices, "openUrl", staticmethod(lambda u: seen.append(u.toString()) or True))
    return seen


@pytest.fixture
def links(monkeypatch):
    monkeypatch.setitem(support.SUPPORT_URLS, "Ko-fi", KOFI)
    monkeypatch.setattr(support, "PROJECT_URL", GITHUB)


def words(widget):
    return " ".join(w.text() for kind in (QLabel, QPushButton) for w in widget.findChildren(kind))


# -------------------------------------------------------------------------- the links
def test_configured_links_open(opened, links):
    assert support.donate_url() == KOFI and support.project_url() == GITHUB
    assert support.open_link(KOFI) and support.open_link(GITHUB) and opened == [KOFI, GITHUB]


@pytest.mark.parametrize("url", ["", "http://ko-fi.com/x", "https://evil.example/ko-fi.com", "javascript:alert(1)",
                                 "https://ko-fi.com.evil.example/x", "file:///etc/passwd", "https://ko-fi.com",
                                 "https://ko-fi.com/", "https://ko-fi.com/<name>", "https://ko-fi.com@evil.example/x",
                                 "https://ko-fi.com:81/x", "https://github.com/a/b", "https://ko-fi.com/a\n"])
def test_wrong_donation_links_count_as_not_set_up(opened, monkeypatch, url):
    monkeypatch.setitem(support.SUPPORT_URLS, "Ko-fi", url)
    assert support.donate_url() == "" and not support.open_link(url)
    assert opened == []


@pytest.mark.parametrize("url", ["http://github.com/a/weightpad", "https://github.com/a", "https://ko-fi.com/a",
                                 "https://github.com.evil.example/a/b", "https://github.com/<name>/weightpad"])
def test_wrong_project_links_count_as_not_set_up(monkeypatch, url):
    monkeypatch.setattr(support, "PROJECT_URL", url)
    assert support.project_url() == ""


def test_our_own_page_is_set_up_the_same_everywhere():
    assert REAL_KOFI == "https://ko-fi.com/jahames1" and support._KOFI_PAGE.fullmatch(REAL_KOFI)
    assert f"ko_fi: {REAL_KOFI.rsplit('/', 1)[1]}" in (ROOT / ".github" / "FUNDING.yml").read_text("utf-8").splitlines()
    assert REAL_KOFI in (ROOT / "README.md").read_text("utf-8")


def test_only_the_two_addresses_can_be_opened(opened, links):
    assert not support.open_link("https://ko-fi.com/somebodyelse") and opened == []


# --------------------------------------------------------------------- the start card
@pytest.mark.qt_smoke
def test_card_at_every_start_whatever_was_clicked_before(make_window, opened, links):
    for _ in range(3):
        w = make_window(autoload=True)
        card = w.start_card
        assert card.isVisible() and card.donate_btn.isEnabled() and card.start_btn.isEnabled()
        card.donate_btn.click()
        assert opened.pop() == KOFI and "Thank you" in card.note.text()
        card.start_btn.click()
        assert not card.isVisible()
        w.close()
    assert not [k for k in system.settings().allKeys() if "support" in k or "donat" in k]


@pytest.mark.qt_smoke
def test_card_is_honest_and_short(make_window):
    text = words(make_window(autoload=True).start_card)
    assert "WeightPad is free and powered by donations" in text and len(text) < 350
    for claim in ("nothing is locked", "nothing you do is tracked"):
        assert claim in text


@pytest.mark.qt_smoke
def test_without_a_page_the_button_says_coming_soon_and_opens_nothing(make_window, opened):
    card = make_window(autoload=True).start_card
    assert card.isVisible() and "Ko-fi (coming soon)" in card.donate_btn.text() and card.donate_btn.isEnabled()
    card.donate_btn.click()
    assert opened == [] and "coming soon" in card.note.text() and card.isVisible()


@pytest.mark.qt_smoke
@pytest.mark.parametrize("how", ["esc", "enter", "outside", "button"])
def test_ways_to_close_the_card(make_window, qtbot, opened, links, how):
    w = make_window(autoload=True)
    card = w.start_card
    if how == "outside":
        qtbot.mouseClick(card, Qt.LeftButton, pos=QPoint(5, 5))
    elif how == "button":
        card.start_btn.click()
    else:
        qtbot.keyClick(w.focusWidget(), Qt.Key_Escape if how == "esc" else Qt.Key_Return)
    assert not card.isVisible() and opened == []


@pytest.mark.qt_smoke
def test_card_can_be_used_with_the_keyboard_only(make_window, qtbot, opened, links):
    w = make_window(autoload=True)
    assert w.focusWidget() is w.start_card.start_btn
    qtbot.keyClick(w.focusWidget(), Qt.Key_Tab)
    assert w.focusWidget() is w.start_card.donate_btn
    qtbot.keyClick(w.focusWidget(), Qt.Key_Return)
    assert opened == [KOFI]
    qtbot.keyClick(w.focusWidget(), Qt.Key_Tab)
    assert w.focusWidget() is w.start_card.start_btn


@pytest.mark.qt_smoke
def test_last_model_loads_behind_the_card(make_window, qtbot, tiny_model):
    system.settings().setValue("last_model", tiny_model)
    w = make_window(autoload=True)
    assert w.start_card.isVisible() and w.loader is not None
    qtbot.waitUntil(lambda: w.store.loaded, timeout=30000)
    assert w.start_card.isVisible()


@pytest.mark.qt_smoke
def test_first_launch_shows_tour_then_card_then_models(make_window, qtbot, env):
    system.settings().setValue("ui/welcome_done", False)
    w = make_window(autoload=True)
    assert w.welcome.isVisible() and not w.start_card.isVisible()
    w.welcome.ok_btn.click()
    assert not w.welcome.isVisible() and w.start_card.isVisible()
    qtbot.wait(30)
    assert env.models_shown == []
    w.start_card.start_btn.click()
    qtbot.waitUntil(lambda: env.models_shown == [None])
    w.a_welcome.trigger()  # looking at the tour again brings nothing else back
    w.welcome.close_overlay()
    qtbot.wait(30)
    assert not w.start_card.isVisible() and env.models_shown == [None]


@pytest.mark.qt_smoke
def test_scripts_get_no_card_unless_they_ask(make_window, qtbot):
    from weightpad.main import MainWindow

    assert not make_window(autoload=False).start_card.isVisible()
    w = MainWindow(autoload=False, start_card=True)
    qtbot.addWidget(w)
    w.show()
    assert w.start_card.isVisible()


# ----------------------------------------------------------------- the heart button
def dialog(w):
    w.a_support.trigger()
    return w.findChild(support_view.SupportDialog)


@pytest.mark.qt_smoke
def test_heart_button_opens_the_support_window(make_window, qapp, opened, links):
    w = make_window()
    assert w.toolbar.button(w.a_support).property("role") == "support"
    d = dialog(w)
    assert d.isVisible()
    donate, star, friend = d.links
    donate.click()
    star.click()
    assert opened == [KOFI, GITHUB]
    friend.click()
    assert qapp.clipboard().text() == GITHUB and "copied" in d.note.text()


@pytest.mark.qt_smoke
def test_support_window_without_links(make_window, opened):
    d = dialog(make_window())
    assert [b.accessibleName() for b in d.links] == ["Donate on Ko-fi (coming soon)"]
    d.donate_btn.click()
    assert opened == [] and "coming soon" in d.note.text()


@pytest.mark.qt_smoke
def test_when_the_browser_does_not_open_the_address_is_shown(make_window, monkeypatch, links):
    monkeypatch.setattr(support.QDesktopServices, "openUrl", staticmethod(lambda u: False))
    d = dialog(make_window())
    d.donate_btn.click()
    assert KOFI in d.note.text()


@pytest.mark.qt_smoke
def test_nothing_asks_when_closing(make_window, env, opened):
    w = make_window()
    w.close()
    assert not w.isVisible() and env.asked == [] and opened == []


# ------------------------------------------------------------------ licensing
def test_license_file_is_agpl3():
    text = (ROOT / "LICENSE").read_text()
    assert text.splitlines()[0].strip() == "GNU AFFERO GENERAL PUBLIC LICENSE"
    assert "Version 3, 19 November 2007" in text
    assert len(text.splitlines()) == 661


def test_every_python_file_has_spdx_header():
    missing = []
    for folder in ("weightpad", "tests", "tools"):
        for p in (ROOT / folder).glob("*.py"):
            head = p.read_text().splitlines()[:3]
            if "# SPDX-License-Identifier: AGPL-3.0-or-later" not in head:
                missing.append(str(p.relative_to(ROOT)))
    assert missing == []


def test_pyproject_declares_license():
    s = (ROOT / "pyproject.toml").read_text()
    assert 'license = "AGPL-3.0-or-later"' in s
