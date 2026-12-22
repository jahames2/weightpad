# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The Models and Save windows: row states, downloads, removal and keyboard use (synthetic files, no network)."""
import re
import sys
import threading
from pathlib import Path

import pytest
from conftest import real_fonts
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractButton, QApplication, QLabel, QMessageBox, QPushButton
from test_models import CFG, fake_cached_repo, index_of, isolated, make_folder, shard  # noqa: F401

from weightpad import models, models_dialog, system, theme
from weightpad.models import HubInfo, Source, SourceError
from weightpad.models_dialog import DownloadJob, ModelsDialog, SaveModelDialog, how_to_use

pytestmark = pytest.mark.qt_smoke
SMOL, QWEN = "HuggingFaceTB/SmolLM2-135M-Instruct", models.DEFAULT_MODEL
READY = {"config.json": CFG, "model.safetensors": b"x" * 3000, "tokenizer.json": b"{}"}
HALF = {"config.json": CFG, "model.safetensors.index.json": index_of(shard(1, 2), shard(2, 2)), shard(1, 2): b"x" * 500}


@pytest.fixture(autouse=True)
def quiet(isolated, monkeypatch):  # noqa: F811
    """Plenty of memory and disk, and no question waits for an answer (each test sets its own)."""
    monkeypatch.setattr(models, "meminfo", lambda: (16 * 10**9, 12 * 10**9))
    monkeypatch.setattr(models, "free_disk", lambda p: 10**12)
    asked = []

    def ask(answer):
        def _ask(parent, title, text, *a, **k):
            asked.append(text)
            return answer
        return staticmethod(_ask)

    # Tests never use the real Trash.
    monkeypatch.setattr(models_dialog.QFile, "moveToTrash", staticmethod(lambda p: Path(p).rename(p + ".trash")))
    monkeypatch.setattr(QMessageBox, "question", ask(QMessageBox.Yes))
    monkeypatch.setattr(QMessageBox, "warning", ask(QMessageBox.Yes))
    return asked


@pytest.fixture
def dialog(qtbot):
    made = []

    def _make(**kw):
        d = ModelsDialog(None, **kw)
        qtbot.addWidget(d)
        d.opened = []
        d.open_requested.connect(lambda mid, params: d.opened.append(mid))
        made.append(d)
        return d
    yield _make
    for d in made:
        if d.job:
            d.job.cancel()
            d.job = None


@pytest.fixture
def child(isolated, monkeypatch):  # noqa: F811
    """Replace the program that downloads: child("shell script")."""
    def _child(script):
        if sys.platform == "win32":  # the few commands that are used here, for its own kind of script
            p = isolated / "child.bat"
            script = re.sub(r"sleep (\d+)", r"ping -n \1 127.0.0.1 >nul", script.replace("exit ", "exit /b "))
            p.write_text("@echo off\n" + script.replace("; ", "\n").replace("'", "") + "\n")
        else:
            p = isolated / "child.sh"
            p.write_text("#!/bin/sh\n" + script)
            p.chmod(0o755)
        monkeypatch.setattr(sys, "executable", str(p))
    return _child


def row_of(layout, title):
    rows = [layout.itemAt(i).widget() for i in range(layout.count())]
    return next(r for r in rows if r is not None and hasattr(r, "title") and title in r.title.text())


def texts(row):
    return [b.text().strip() for b in row.findChildren(QPushButton)]


def button(row, text):
    return next(b for b in row.findChildren(QPushButton) if b.text().strip() == text)


def smol_info(size=1000.0):
    return HubInfo(models.parse(SMOL), size, 1000, "Apache-2.0", ["*"])


# ------------------------------------------------------------------ row states
def test_unfinished_model_offers_to_finish_not_to_open(dialog, isolated):  # noqa: F811
    fake_cached_repo(isolated, SMOL, HALF)
    d = dialog()
    for lay, name in ((d.rec_list, "SmolLM2 135M"), (d.local_list, "SmolLM2-135M")):
        row = row_of(lay, name)
        assert "Finish download" in texts(row)
        assert "Open" not in texts(row) and "Download and open" not in texts(row)
        assert row.chip.text() == "Not finished"


def test_every_state_is_named(dialog, isolated):  # noqa: F811
    fake_cached_repo(isolated, SMOL, READY)
    fake_cached_repo(isolated, QWEN, READY)
    fake_cached_repo(isolated, "a/broken", {**READY, "config.json": b"[1, 2]"})
    d = dialog(current=QWEN)
    chips = {row.title.text(): row.chip.text() for row in d._rows_in(d.rec_list)}
    assert chips["SmolLM2 135M"] == "On this computer" and chips["Qwen2.5 0.5B"] == "Open now"
    assert chips["SmolLM2 360M"] == "Recommended"
    broken = row_of(d.local_list, "broken")
    assert broken.chip.text() == "Can't be opened" and "damaged" in broken.status.text()
    assert texts(broken) == ["Show folder", "Remove"]


def test_notes_of_a_recommended_model_are_shown(dialog, monkeypatch):
    from dataclasses import replace

    monkeypatch.setattr(models, "CATALOG", [replace(models.CATALOG[0], notes=("Thinks before answering.",))])
    row = row_of(dialog().rec_list, "SmolLM2")
    assert any("Thinks before answering." in lb.text() for lb in row.findChildren(QLabel))


def test_window_opens_with_a_damaged_config_around(dialog, isolated):  # noqa: F811
    fake_cached_repo(isolated, "a/odd", {**READY, "config.json": b"[1, 2]"})
    (make_folder(models.library_dir(create=True), "mine") / "config.json").write_text('{"architectures": 5}')
    assert dialog().tabs.tabText(1) == "On this computer (2)"


def test_one_remembered_model_survives_a_restart(dialog, isolated):  # noqa: F811
    """QSettings gives a list with one entry back as plain text."""
    g = isolated / "own.gguf"
    g.write_bytes(b"GGUF")
    system.settings().setValue(models_dialog.RECENT_KEY, str(g))
    assert [m.model_id for m in models_dialog.recent_models(set())] == [str(g)]


# ------------------------------------------------------------- names are not HTML
@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such names")
def test_names_are_shown_as_text_not_as_html(dialog, isolated, quiet):  # noqa: F811
    make_folder(models.library_dir(create=True), "<b>bold & <img src=x>")
    d = dialog()
    row = row_of(d.local_list, "bold")
    assert row.title.textFormat() == Qt.PlainText
    assert all(lb.textFormat() == Qt.PlainText for lb in row.findChildren(QLabel))
    assert "<img" not in row.toolTip()
    d.remove(row.local)
    assert Path(row.local.path + ".trash").exists()
    assert "&lt;b&gt;bold" in quiet[-1] and "<img" not in quiet[-1]
    assert all(lb.textFormat() == Qt.PlainText for lb in (d.add_error, d.machine, d.foot_note))


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no such names")
def test_how_to_use_escapes_the_path():
    path = Path("/home/me/<b>x</b> & \"y\"")
    for fmt in ("gguf", "folder"):
        html = how_to_use(path, fmt)
        assert "<b>x</b>" not in html and "&lt;b&gt;x&lt;/b&gt; &amp;" in html


# ---------------------------------------------------------------- checking a link
class SlowCheck:
    """models.hub_check that answers when told to."""

    def __init__(self, monkeypatch, result):
        self.go, self.result = threading.Event(), result
        monkeypatch.setattr(models, "hub_check", self)

    def __call__(self, source, api=None):
        self.go.wait(10)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def test_closing_during_a_check_starts_nothing(qtbot, dialog, monkeypatch):
    slow = SlowCheck(monkeypatch, smol_info())
    started = []
    monkeypatch.setattr(DownloadJob, "start", lambda self: started.append(self.repo))
    d = dialog(auto=SMOL)
    qtbot.waitUntil(lambda: d.checker is not None)
    threading.Timer(0.2, slow.go.set).start()
    d.reject()
    qtbot.wait(500)
    assert started == [] and d.job is None and d.opened == []


def test_closing_does_not_wait_for_the_check(qtbot, dialog, monkeypatch):
    import time

    slow = SlowCheck(monkeypatch, smol_info())
    d = dialog()
    d.link.setText("a/b")
    d.check_link()
    t = time.monotonic()
    d.reject()
    assert time.monotonic() - t < 1
    slow.go.set()


def test_link_check_shows_versions_with_sizes(qtbot, dialog, monkeypatch):
    info = HubInfo(Source("hub", "a/g"), choices=[("g-Q8_0.gguf", 145e6), ("g-Q4_K_M.gguf", 100e6)])
    slow = SlowCheck(monkeypatch, info.with_file("g-Q8_0.gguf"))
    slow.go.set()
    d = dialog()
    d.link.setText("a/g")
    d.check_link()
    qtbot.waitUntil(lambda: d.add_result.count() > 0)
    row = d.add_result.itemAt(0).widget()
    assert [row.versions.itemText(i) for i in range(2)] == ["g-Q8_0.gguf · 145 MB · suggested",
                                                            "g-Q4_K_M.gguf · 100 MB"]
    started = []
    monkeypatch.setattr(d, "download", lambda info: started.append(info.source.model_id))
    row.versions.setCurrentIndex(1)
    assert "100 MB" in row.meta.text()
    button(row, "Download and open").click()
    assert started == ["a/g/g-Q4_K_M.gguf"]


def test_check_error_is_shown(qtbot, dialog, monkeypatch):
    SlowCheck(monkeypatch, SourceError("There's no public model called that.")).go.set()
    d = dialog()
    d.link.setText("a/b")
    d.check_link()
    qtbot.waitUntil(lambda: not d.add_error.isHidden())
    assert "no public model" in d.add_error.text() and d.check_btn.isEnabled()


def test_same_name_here_and_on_hugging_face_asks(qtbot, dialog, isolated, monkeypatch):  # noqa: F811
    monkeypatch.chdir(isolated)
    (isolated / "a").mkdir()
    folder = make_folder(isolated / "a", "b")
    asked = []
    monkeypatch.setattr(models, "hub_check", lambda s, api=None: asked.append(s.ref) or HubInfo(s, 5.0, 5))
    d = dialog()
    d.link.setText("a/b")
    d.check_link()
    assert d.opened == [] and asked == []  # nothing happens before the choice
    cards = [d.add_result.itemAt(i).widget() for i in range(d.add_result.count())]
    assert [texts(c) for c in cards] == [["Use this one"], ["Open this one"]]
    button(cards[0], "Use this one").click()
    qtbot.waitUntil(lambda: asked == ["a/b"] and d.checker is None)
    d.check_link()
    button(d.add_result.itemAt(1).widget(), "Open this one").click()
    assert d.opened == [str(folder)]


# ------------------------------------------------------------------- downloads
def test_download_that_cannot_start_says_so(qtbot, dialog, monkeypatch):
    monkeypatch.setattr(sys, "executable", "/no/such/python")
    d = dialog()
    d.download(smol_info())
    qtbot.waitUntil(lambda: d.job is None, timeout=3000)
    row = row_of(d.rec_list, "SmolLM2 135M")
    assert "couldn't start" in row.status.text() and not row.status.isHidden()
    assert button(row, "Download and open").isEnabled() and d.opened == []


@pytest.mark.parametrize("script", ["kill -9 $$", "exit 3", "echo '[1, 2]'", "echo 'not json'; exit 0"])
@pytest.mark.skipif(sys.platform == "win32", reason="needs a shell script")
def test_download_that_dies_says_so(qtbot, dialog, child, script):
    child(script)
    d = dialog()
    d.download(smol_info())
    qtbot.waitUntil(lambda: d.job is None, timeout=5000)
    assert "stopped unexpectedly" in row_of(d.rec_list, "SmolLM2 135M").status.text()
    assert d.opened == []


@pytest.mark.skipif(sys.platform == "win32", reason="needs a shell script")
def test_job_reports_exactly_once(qtbot, child):
    child("kill -9 $$")
    job = DownloadJob(smol_info())
    seen = []
    job.finished.connect(lambda ok, err: seen.append(ok))
    job.start()
    qtbot.waitUntil(lambda: bool(seen), timeout=5000)
    qtbot.wait(100)
    assert seen == [False] and not job.timer.isActive()


def test_reason_from_the_child_is_shown(qtbot, dialog, child):
    child("""echo '{"ok": false, "error": "OSError: x", "message": "The disk is full, free some space."}'; exit 1""")
    d = dialog()
    d.download(smol_info())
    qtbot.waitUntil(lambda: d.job is None, timeout=5000)
    assert row_of(d.rec_list, "SmolLM2 135M").status.text() == "The disk is full, free some space."


def test_finished_download_opens(qtbot, dialog, child, isolated):  # noqa: F811
    child("""echo '{"ok": true, "path": "x"}'""")
    d = dialog()
    fake_cached_repo(isolated, SMOL, READY)
    d.download(smol_info())
    qtbot.waitUntil(lambda: bool(d.opened), timeout=5000)
    assert d.opened == [SMOL] and d.job is None


def test_done_but_still_incomplete_is_not_opened(qtbot, dialog, child, isolated):  # noqa: F811
    """Without a connection, the library can report an old partial copy as finished."""
    child("""echo '{"ok": true, "path": "x"}'""")
    fake_cached_repo(isolated, SMOL, HALF)
    d = dialog()
    d.download(smol_info())
    qtbot.waitUntil(lambda: d.job is None, timeout=5000)
    assert d.opened == [] and "still missing" in row_of(d.rec_list, "SmolLM2 135M").status.text()


def test_real_child_without_a_connection(qtbot, dialog, isolated, monkeypatch):  # noqa: F811
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(isolated / "hub"))
    d = dialog()
    d.download(smol_info())
    qtbot.waitUntil(lambda: d.job is None, timeout=30000)
    assert "Check your internet connection" in row_of(d.rec_list, "SmolLM2 135M").status.text()


def test_cancel_says_what_was_kept(qtbot, dialog, child, isolated):  # noqa: F811
    child("sleep 20")
    d = dialog()
    d.download(smol_info())
    d.cancel_download()
    assert "nothing was kept" in row_of(d.rec_list, "SmolLM2 135M").status.text()
    base = fake_cached_repo(isolated, SMOL, {**HALF, shard(1, 2): b"x" * 3_000_000})
    (base / "blobs" / "zz.1.incomplete").write_bytes(b"h" * 100)
    d.download(smol_info())
    d.cancel_download()
    row = row_of(d.rec_list, "SmolLM2 135M")
    assert "are kept (3 MB)" in row.status.text() and "Nothing" not in row.status.text()
    assert "Finish download" in texts(row) and not (base / "blobs" / "zz.1.incomplete").exists()


def test_other_version_already_here_does_not_count_as_progress(dialog, isolated, child):  # noqa: F811
    child("sleep 20")
    fake_cached_repo(isolated, "a/g", {"g-Q8_0.gguf": b"G" * 900})
    job = DownloadJob(HubInfo(Source("hub_gguf", "a/g", "g-Q4_0.gguf"), 1000, 5, None, ["g-Q4_0.gguf"]))
    seen = []
    job.progress.connect(lambda pct, text: seen.append(pct))
    job.start()
    job.cancel()
    assert seen == [0]


def test_not_enough_disk_counts_only_what_is_missing(dialog, isolated, monkeypatch, child):  # noqa: F811
    child("sleep 20")
    monkeypatch.setattr(models, "free_disk", lambda p: 10**9)
    d = dialog()
    d.download(smol_info(2e9))
    assert d.job is None and "Not enough free disk space" in row_of(d.rec_list, "SmolLM2 135M").status.text()
    monkeypatch.setattr(models, "download_progress_bytes", lambda repo: int(1.9e9))
    d.download(smol_info(2e9))
    assert d.job is not None


def test_finish_download_of_another_model(qtbot, dialog, isolated, monkeypatch):  # noqa: F811
    fake_cached_repo(isolated, "a/half", HALF)
    info = HubInfo(Source("hub", "a/half"), 5000, 5, None, ["*"])
    monkeypatch.setattr(models, "hub_check", lambda s, api=None: info)
    started = []
    monkeypatch.setattr(DownloadJob, "start", lambda self: started.append(self.repo))
    d = dialog(tab="local")
    button(row_of(d.local_list, "half"), "Finish download").click()
    qtbot.waitUntil(lambda: started == ["a/half"])
    assert row_of(d.local_list, "half").chip.text() == "Downloading"


def test_removing_during_a_download_keeps_its_row(qtbot, dialog, child, isolated):  # noqa: F811
    child("sleep 20")
    fake_cached_repo(isolated, SMOL, HALF)
    fake_cached_repo(isolated, "a/other", READY)
    d = dialog()
    d.download(smol_info())
    assert not button(row_of(d.local_list, "other"), "Open").isEnabled()
    button(row_of(d.local_list, "other"), "Remove").click()
    assert not models.repo_cache_dir("a/other").exists()
    for lay, name in ((d.rec_list, "SmolLM2 135M"), (d.local_list, "SmolLM2-135M")):
        row = row_of(lay, name)
        assert row.chip.text() == "Downloading" and texts(row) == ["Cancel"] and not row.bar.isHidden()
    d.job._poll()  # progress reaches the new rows
    assert "Downloading" in row_of(d.rec_list, "SmolLM2 135M").status.text()
    button(row_of(d.rec_list, "SmolLM2 135M"), "Cancel").click()
    assert d.job is None and "Cancel" not in texts(row_of(d.rec_list, "SmolLM2 135M"))


def test_opening_during_a_download_explains(dialog, child, isolated):  # noqa: F811
    child("sleep 20")
    (isolated / "x.gguf").write_bytes(b"GGUF")
    d = dialog()
    d.download(smol_info())
    d.open_path(str(isolated / "x.gguf"))
    assert d.opened == [] and "cancel it first" in d.add_error.text() and not d.add_error.isHidden()


def test_closing_stops_the_download(dialog, child):
    child("sleep 20")
    d = dialog()
    d.download(smol_info())
    job = d.job
    d.reject()
    assert not job.running() and d.job is None


# ---------------------------------------------------------------------- remove
def test_remove_lists_every_version_that_goes(dialog, isolated, quiet):  # noqa: F811
    fake_cached_repo(isolated, "c/g-GGUF", {"g-Q8_0.gguf": b"G" * 5_000_000, "g-Q4_0.gguf": b"g" * 3_000_000})
    d = dialog()
    row = row_of(d.local_list, "g-GGUF")
    assert row.versions.count() == 2
    button(row, "Remove").click()
    text = quiet[-1]
    assert "g-Q8_0.gguf (5 MB)" in text and "g-Q4_0.gguf (3 MB)" in text and "frees 8 MB" in text
    assert not models.repo_cache_dir("c/g-GGUF").exists()


def test_open_model_cannot_be_removed_through_another_version(dialog, isolated):  # noqa: F811
    fake_cached_repo(isolated, "c/g-GGUF", {"g-Q8_0.gguf": b"G" * 50, "g-Q4_0.gguf": b"g" * 30})
    d = dialog(current="c/g-GGUF/g-Q4_0.gguf")
    row = row_of(d.local_list, "g-")
    assert not button(row, "Remove").isEnabled() and row.chip.text() == "Open now"


def test_long_file_lists_name_everything(isolated):  # noqa: F811
    d = make_folder(models.library_dir(create=True), "mine")
    for i in range(20):
        (d / f"note{i}.txt").write_text("x")
    (m,) = models.saved_models()
    text = models_dialog.removal_text(m, models.removal_plan(m))
    assert all(f"note{i}.txt" in text for i in range(20)) and "Trash" in text


def test_removing_a_link_says_that_nothing_is_freed(dialog, isolated, quiet):  # noqa: F811
    lib = models.library_dir(create=True)
    real = make_folder(isolated, "elsewhere")
    (lib / "linked").symlink_to(real)
    d = dialog()
    button(row_of(d.local_list, "linked"), "Remove").click()
    assert "frees no disk space" in quiet[-1] and str(real) in quiet[-1]
    assert not (lib / "linked").is_symlink() and (real / "config.json").exists()


# -------------------------------------------------------------- keyboard and size
def test_enter_in_the_link_field_only_checks(qtbot, dialog, monkeypatch):
    d = dialog(tab="add")
    d.show()
    calls = []
    monkeypatch.setattr(d, "download", lambda info: calls.append("download"))
    monkeypatch.setattr(d, "_open_or_check", lambda src: calls.append(src.ref))
    d.link.setFocus()
    d.link.setText("a/b")
    qtbot.keyClick(d.link, Qt.Key_Return)
    assert calls == ["a/b"] and d.isVisible()


def test_buttons_work_with_enter_and_focus_stays_in_the_row(qtbot, dialog, child):
    child("sleep 20")
    d = dialog()
    d.show()
    row = row_of(d.rec_list, "SmolLM2 135M")
    b = button(row, "Download and open")
    b.setFocus()
    qtbot.keyClick(b, Qt.Key_Return)
    assert d.job is not None and d.focusWidget().text().strip() == "Cancel"
    qtbot.keyClick(d.focusWidget(), Qt.Key_Space)
    assert d.job is None and d.focusWidget().text().strip() == "Download and open"
    assert d.focusWidget().accessibleName() == "Download and open: SmolLM2 135M"


@pytest.fixture(params=["dark", "light"])
def large_font(request):
    """150% text size in one theme."""
    app = QApplication.instance()
    before, sheet, palette, was = app.font(), app.styleSheet(), app.palette(), theme.name()
    font = app.font()
    font.setPointSizeF(font.pointSizeF() * 1.5)
    app.setFont(font)
    theme.apply(app, request.param)
    yield
    theme.apply(app, was)
    app.setFont(before)
    app.setPalette(palette)
    app.setStyleSheet(sheet)


def assert_nothing_cut_off(window, widgets):
    for w in widgets:
        if not w.isVisible() or not w.width():
            continue
        assert w.mapTo(window, w.rect().topRight()).x() < window.width(), w.text()
        if isinstance(w, QAbstractButton):
            assert w.width() >= w.sizeHint().width() - 1, w.text()
        elif w.wordWrap():
            assert w.height() >= w.heightForWidth(w.width()) - 1, w.text()


@real_fonts
def test_models_window_is_readable_with_large_text(qtbot, large_font, dialog, isolated):  # noqa: F811
    fake_cached_repo(isolated, SMOL, HALF)
    fake_cached_repo(isolated, "a/a-model-with-a-rather-long-name-Instruct", READY)
    d = dialog()
    d.show()
    for i in range(3):
        d.tabs.setCurrentIndex(i)
        page = d.tabs.widget(i)
        for width in (d.minimumWidth(), d.width(), 1000):
            d.resize(width, 640)
            qtbot.wait(20)
            assert_nothing_cut_off(d, page.findChildren(QPushButton) + page.findChildren(QLabel))


def test_save_window_is_readable_with_large_text(qtbot, large_font, isolated, make_store):  # noqa: F811
    (isolated / "out" / "tiny").mkdir(parents=True)
    (isolated / "out" / "tiny" / "a-file-with-quite-a-long-name.txt").write_text("x")
    d = SaveModelDialog(make_store(), None, folder=str(isolated / "out"))
    qtbot.addWidget(d)
    d.show()
    for name in ("free", "tiny"):
        d.name.setText(name)
        qtbot.wait(20)
        assert_nothing_cut_off(d, d.findChildren(QAbstractButton) + d.findChildren(QLabel))


def test_theme_change_reaches_the_open_window_only(qtbot, dialog):
    d = dialog()
    sheet = d.styleSheet()
    d.reject()
    d.refresh = lambda: pytest.fail("a closed window must not rebuild itself")
    theme.bus.changed.emit(theme.name())
    assert d.styleSheet() == sheet


# ------------------------------------------------------------------------ saving
def test_save_refuses_to_replace_personal_files(qtbot, isolated, make_store):  # noqa: F811
    out = isolated / "out"
    (out / "tiny").mkdir(parents=True)
    (out / "tiny" / "diary.txt").write_text("mine")
    d = SaveModelDialog(make_store(), None, folder=str(out))
    qtbot.addWidget(d)
    assert not d.ok.isEnabled() and d.ok.text() == "Save"
    assert "diary.txt" in d.info.text() and "isn't part of a saved model" in d.info.text()
    d.name.setText("free-name")
    assert d.ok.isEnabled() and d.ok.text() == "Save"


def test_save_says_exactly_what_is_replaced(qtbot, isolated, make_store):  # noqa: F811
    out = isolated / "out"
    out.mkdir()
    old = make_folder(out, "tiny")
    (old / "model.safetensors").write_bytes(b"x" * 3_000_000)
    s = make_store()
    d = SaveModelDialog(s, None, folder=str(out))
    qtbot.addWidget(d)
    assert d.ok.isEnabled() and d.ok.text() == "Replace"
    assert "the model folder “tiny”" in d.info.text() and "3 files, 3 MB" in d.info.text()
    s.model_id = str(old)
    d.name.setText("tiny")
    d._update()
    assert "the model you have open" in d.info.text()


def test_save_names_are_not_html(qtbot, isolated, make_store):  # noqa: F811
    d = SaveModelDialog(make_store(), None, folder=str(isolated / "<b>x</b>"))
    qtbot.addWidget(d)
    assert d.where.textFormat() == Qt.PlainText and str(Path("<b>x</b>")) in d.where.text()


def test_save_offers_a_folder_when_gguf_would_lose_numbers(qtbot, isolated):  # noqa: F811
    from conftest import build_tokenizer
    from transformers import AutoModelForCausalLM, LlamaConfig

    from weightpad.model_store import ModelStore

    cfg = LlamaConfig(vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=2, attention_bias=True)
    s = ModelStore()
    s.attach(AutoModelForCausalLM.from_config(cfg), build_tokenizer(), "tiny-llama")
    d = SaveModelDialog(s, None, folder=str(isolated / "out"))
    qtbot.addWidget(d)
    assert not d.r_gguf.isEnabled() and "bias" in d.gguf_note.text() and not d.gguf_note.isHidden()
    assert d.fmt == "folder" and d.ok.isEnabled()
