# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The Models window (pick, download, add, remove models) and the Save model window."""
from __future__ import annotations

import json
import re
import sys
import threading
from html import escape
from pathlib import Path

from PySide6.QtCore import QFile, QObject, QProcess, QProcessEnvironment, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QApplication, QBoxLayout, QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog,
                               QFrame, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton,
                               QRadioButton, QScrollArea, QTabWidget, QVBoxLayout, QWidget)

from . import gguf_export, icons, models, theme
from .models import Fit, HubInfo, LocalModel, Source, SourceError, gb
from .saving import recover, replace_problem

FIT_ROLE = {"ok": "success", "tight": "warning", "too_big": "danger", "unknown": "muted"}
RECENT_KEY = "models/recent"
MODEL_FILE_FILTER = "Model files (*.gguf config.json *.safetensors);;All files (*)"


def _recent_ids() -> list[str]:
    saved = QSettings("weightpad", "weightpad").value(RECENT_KEY, []) or []
    return [saved] if isinstance(saved, str) else list(saved)  # a list of one comes back as plain text


def remember_recent(model_id: str) -> None:
    """Remember models opened from the user's own files, for the 'On this computer' list."""
    try:
        if not models.parse(model_id).is_local:
            return
    except SourceError:
        return
    recent = [m for m in _recent_ids() if m != model_id]
    QSettings("weightpad", "weightpad").setValue(RECENT_KEY, [model_id] + recent[:9])


def forget_recent(model_id: str) -> None:
    QSettings("weightpad", "weightpad").setValue(RECENT_KEY, [m for m in _recent_ids() if m != model_id])


def recent_models(exclude: set[str]) -> list[LocalModel]:
    out = []
    for mid in _recent_ids():
        if mid in exclude:
            continue
        try:
            src = models.parse(mid)
            p = Path(src.ref)
            size = p.stat().st_size if p.is_file() else models.dir_size(p)
        except (SourceError, OSError):
            continue
        out.append(LocalModel(mid, src.display_name, "Opened before", size, models.estimate_params(mid), False,
                              str(p)))
    return out


def show_in_folder(path: str) -> None:
    p = Path(path)
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(p if p.is_dir() else p.parent)))


# ------------------------------------------------------------------ helpers
def make_label(text: str = "", role: str | None = None) -> QLabel:
    """A wrapping label that shows its text as it is: names and paths must never act as HTML."""
    lb = QLabel()
    lb.setTextFormat(Qt.PlainText)
    lb.setWordWrap(True)
    lb.setText(text)
    if role:
        lb.setProperty("role", role)
    return lb


def set_role(widget: QWidget, role: str) -> None:
    widget.setProperty("role", role)
    theme.repolish(widget)


def plain_tip(text: str) -> str:
    """Tooltip text that is shown literally (tooltips have no plain-text switch)."""
    return f"<span>{escape(text)}</span>" if "<" in text or "&" in text else text


# ------------------------------------------------------------------ workers
class HubCheck(QObject):
    """Asks Hugging Face about one model without blocking the window.

    A daemon thread, because the answer can take a while without a good connection and neither
    closing the window nor quitting should have to wait for it.
    """

    done = Signal(object, str)  # HubInfo or None, error text
    _running: set = set()  # keeps a check alive until its thread has ended

    def __init__(self, source: Source):
        super().__init__()
        self.source = source
        self.done.connect(self._ended)

    def start(self):
        HubCheck._running.add(self)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            info, err = models.hub_check(self.source), ""
        except SourceError as ex:
            info, err = None, str(ex)
        except Exception as ex:  # noqa: BLE001 - e.g. an answer in an unexpected form
            info, err = None, models.friendly_error(ex, self.source.ref)
        self.done.emit(info, err)

    def _ended(self):
        HubCheck._running.discard(self)


class DownloadJob(QObject):
    """Downloads in a child process (so Cancel is instant) and reports progress from the disk."""

    progress = Signal(int, str)  # percent (-1 = unknown), text
    finished = Signal(bool, str)  # ok, error text; exactly once, unless cancelled

    def __init__(self, info: HubInfo, parent=None):
        super().__init__(parent)
        self.info = info
        self.repo = info.source.ref
        # Other .gguf versions of the same model that are already here aren't part of this download.
        self.before = models.download_progress_bytes(self.repo) if info.source.kind == "hub_gguf" else 0
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.SeparateChannels)
        self.proc.finished.connect(self._exited)
        self.proc.errorOccurred.connect(self._process_error)
        self.timer = QTimer(self, interval=500, timeout=self._poll)
        self.cancelled = False

    def start(self):
        env = QProcessEnvironment.systemEnvironment()
        # The child must import this same weightpad package, wherever it is installed.
        pkg_parent = str(Path(__file__).resolve().parents[1])
        env.insert("PYTHONPATH", pkg_parent + (":" + env.value("PYTHONPATH") if env.value("PYTHONPATH") else ""))
        self.proc.setProcessEnvironment(env)
        self.timer.start()
        self._poll()
        self.proc.start(sys.executable, ["-m", "weightpad.fetch", self.repo, *self.info.allow_patterns])

    def running(self) -> bool:
        return self.proc.state() != QProcess.NotRunning

    def cancel(self):
        self.cancelled = True
        self.timer.stop()
        if self.running():
            self.proc.kill()
            self.proc.waitForFinished(5000)
        models.clean_partial_download(self.repo)

    def bytes_here(self) -> int:
        """How much of this download is on the disk."""
        return max(0, models.download_progress_bytes(self.repo) - self.before)

    def _poll(self):
        total, have = self.info.download, self.bytes_here()
        if total > 0:
            pct = max(0, min(99, int(100 * have / total)))
            self.progress.emit(pct, f"Downloading… {gb(have)} of {gb(total)}")
        else:
            self.progress.emit(-1, f"Downloading… {gb(have)}")

    def _process_error(self, error):
        # Every other error is followed by finished(); a program that never started isn't.
        if error == QProcess.FailedToStart and not self.cancelled:
            self.timer.stop()
            self.finished.emit(False, "The download couldn't start. Close WeightPad, start it again and try once "
                                      "more. If that doesn't help, reinstall it.")

    def _exited(self, code, status):
        self.timer.stop()
        if self.cancelled:
            return
        result = {}
        for line in reversed(bytes(self.proc.readAllStandardOutput()).decode(errors="replace").splitlines()):
            try:
                result = json.loads(line)
            except ValueError:
                continue
            if isinstance(result, dict):
                break
            result = {}
        if status == QProcess.NormalExit and code == 0 and result.get("ok"):
            self.progress.emit(100, "Downloaded")
            self.finished.emit(True, "")
            return
        models.clean_partial_download(self.repo)
        self.finished.emit(False, result.get("message") or (
            "The download stopped unexpectedly, perhaps because the computer ran low on memory. Try again; files "
            "that were finished are kept."))


# --------------------------------------------------------------------- rows
class VersionBox(QComboBox):
    """Chooses between .gguf versions. Scrolling the list of models must not change the choice."""

    def wheelEvent(self, ev):
        ev.ignore()


class ModelRow(QFrame):
    """One model: name, state, description, size and memory fit, and its buttons.

    `key` is the model's repository on Hugging Face (or its path): rows with the same key show the same
    download. `state` is what is on the disk: "available", "here", "unfinished" or "bad".
    """

    def __init__(self, key: str, title: str, blurb: str = "", state: str = "here", home: str = "",
                 info: HubInfo | None = None, local: LocalModel | None = None):
        super().__init__()
        self.key, self.state, self.home, self.info, self.local = key, state, home, info, local
        self.setProperty("role", "card")
        self.outer = QBoxLayout(QBoxLayout.LeftToRight, self)
        self.outer.setContentsMargins(16, 12, 16, 12)
        self.outer.setSpacing(12)
        text = QVBoxLayout()
        text.setSpacing(3)
        self.title = make_label(title, "title")
        text.addWidget(self.title)
        if blurb:
            text.addWidget(make_label(blurb, "muted"))
        self.versions = VersionBox()
        self.versions.setAccessibleName(f"Version of {title}")
        self.versions.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.versions.setMinimumContentsLength(20)
        self.versions.hide()
        text.addWidget(self.versions)
        facts = QHBoxLayout()
        facts.setSpacing(8)
        self.chip = make_label("", "chip")
        self.chip.setWordWrap(False)
        self.meta = make_label("", "muted")
        facts.addWidget(self.chip, 0, Qt.AlignTop)
        facts.addWidget(self.meta, 1)
        text.addLayout(facts)
        self.fit_label = make_label()
        self.fit_label.hide()
        text.addWidget(self.fit_label)
        self.status = make_label()
        self.status.hide()
        text.addWidget(self.status)
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setAccessibleName(f"Download of {title}")
        self.bar.hide()
        text.addWidget(self.bar)
        self.outer.addLayout(text, 1)
        self.side = QWidget()
        self.side.setObjectName("side")
        self.side.setStyleSheet("#side { background: transparent; }")
        self.buttons = QHBoxLayout(self.side)
        self.buttons.setContentsMargins(0, 0, 0, 0)
        self.buttons.setSpacing(8)
        self.outer.addWidget(self.side, 0, Qt.AlignVCenter)

    def add_button(self, text, fn, primary=False, icon=None, tip=None, enabled=True):
        b = QPushButton(f" {text}" if icon else text)  # Qt puts the icon very close to the words
        b.setProperty("role", "primary" if primary else "flat")
        b.setAccessibleName(f"{text}: {self.title.text()}")
        if icon:
            b.setIcon(icons.icon(icon, "accent_text" if primary else "muted"))
        if tip:
            b.setToolTip(plain_tip(tip))
        b.setEnabled(enabled)
        b.clicked.connect(fn)
        self.buttons.addWidget(b)
        return b

    def all_buttons(self) -> list[QPushButton]:
        return [self.buttons.itemAt(i).widget() for i in range(self.buttons.count())]

    def clear_buttons(self):
        for b in self.all_buttons():
            self.buttons.removeWidget(b)
            b.hide()
            b.setParent(None)
            b.deleteLater()

    def set_fit(self, fit: Fit | None):
        self.fit_label.setVisible(fit is not None)
        if fit:
            self.fit_label.setText(fit.text)
            set_role(self.fit_label, FIT_ROLE[fit.level])

    def show_message(self, text, role):
        self.bar.hide()
        self.status.setText(text)
        set_role(self.status, role)
        self.status.setVisible(bool(text))

    def show_progress(self, pct, text):
        self.show_message(text, "muted")
        self.bar.setRange(0, 0 if pct < 0 else 100)
        if pct >= 0:
            self.bar.setValue(pct)
        self.bar.show()

    def place_buttons(self):
        """Beside the text when there is room, below it with large fonts or in a narrow window."""
        room = self.width() - self.side.sizeHint().width()
        beside = room > 20 * self.fontMetrics().height()
        self.outer.setDirection(QBoxLayout.LeftToRight if beside else QBoxLayout.TopToBottom)
        self.outer.setAlignment(self.side, Qt.AlignVCenter if beside else Qt.AlignLeft)

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self.place_buttons()


class DropZone(QFrame):
    dropped = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setProperty("role", "dropzone")
        self.setAcceptDrops(True)
        self.setMinimumHeight(120)
        v = QVBoxLayout(self)
        v.setContentsMargins(14, 14, 14, 14)
        self.icon = QLabel()
        for w in (self.icon, make_label("Drop a .gguf file or a model folder here", "title"),
                  make_label("For example a file you downloaded, or one from LM Studio or GPT4All", "muted")):
            w.setAlignment(Qt.AlignCenter)
            v.addWidget(w)
        self.retheme()

    def retheme(self):
        self.icon.setPixmap(icons.icon("load", "muted").pixmap(32, 32))

    def _active(self, on):
        self.setProperty("active", "true" if on else "false")
        theme.repolish(self)

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()
            self._active(True)

    def dragLeaveEvent(self, ev):
        self._active(False)

    def dropEvent(self, ev):
        self._active(False)
        urls = [u for u in ev.mimeData().urls() if u.isLocalFile()]
        if urls:
            ev.acceptProposedAction()
            self.dropped.emit(urls[0].toLocalFile())


# ------------------------------------------------------------ models dialog
STATE_TEXT = {"downloading": "Downloading", "open": "Open now", "here": "On this computer",
              "unfinished": "Not finished", "bad": "Can't be opened"}
BUSY_TIP = "Wait for the download to finish, or cancel it first"


class ModelsDialog(QDialog):
    """Everything about choosing a model, for people who have never heard of Hugging Face."""

    open_requested = Signal(str, object)  # model id, parameter count (or None)
    TABS = ("recommended", "local", "add")

    def __init__(self, parent=None, current: str | None = None, tab: str = "recommended", auto: str | None = None):
        super().__init__(parent)
        self.setWindowTitle("Models")
        self.setModal(True)
        self.current = current
        self.job: DownloadJob | None = None
        self.checker: HubCheck | None = None
        self.messages: dict[str, tuple[str, str]] = {}  # row key -> (text, role); survives rebuilding the lists
        self._after_check = None  # what to do with the answer of self.checker
        self._auto_download = False
        self._progress = (-1, "")
        self._scroll = QTimer(self, singleShot=True, interval=50, timeout=self._show_answer)

        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 20)
        v.setSpacing(12)
        v.addWidget(make_label("Models", "heading"))
        v.addWidget(make_label("Pick a model to explore. Everything runs on this computer; nothing you type is sent "
                               "anywhere.", "muted"))
        self.machine = make_label("", "muted")
        v.addWidget(self.machine)

        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(True)
        self.tabs.tabBar().setDrawBase(False)
        self.rec_page, self.rec_list = self._scroll_page()
        self.local_page, self.local_list = self._scroll_page()
        self.add_page = self._build_add_page()
        self.tabs.addTab(self.rec_page, "Recommended")
        self.tabs.addTab(self.local_page, "On this computer")
        self.tabs.addTab(self.add_page, "Add your own")
        v.addWidget(self.tabs, 1)

        foot = QHBoxLayout()
        self.foot_note = make_label("", "muted")
        foot.addWidget(self.foot_note, 1)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        foot.addWidget(close)
        v.addLayout(foot)

        em = self.fontMetrics().height()
        room = self.screen().availableSize() * 0.92
        self.setMinimumWidth(min(28 * em, room.width()))
        self.resize(min(max(760, 45 * em), room.width()), min(max(620, 36 * em), room.height()))
        self.setAcceptDrops(True)
        self._retheme()
        theme.bus.changed.connect(self._retheme)
        self.tabs.setCurrentIndex(self.TABS.index(tab) if tab in self.TABS else 0)
        if auto:
            self.tabs.setCurrentWidget(self.add_page)
            self.link.setText(auto)
            self._auto_download = True
            QTimer.singleShot(0, self.check_link)

    # ---------------------------------------------------------------- layout
    def _scroll_page(self):
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)  # rows wrap instead
        area.setFrameShape(QFrame.NoFrame)
        area.setFocusPolicy(Qt.NoFocus)  # Tab goes from button to button, and the page scrolls along
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(0, 10, 6, 10)
        lay.setSpacing(8)
        lay.addStretch(1)
        area.setWidget(inner)
        return area, lay

    def _build_add_page(self):
        page, v = self._scroll_page()
        v.takeAt(0)
        v.setSpacing(10)
        self.drop = DropZone()
        self.drop.dropped.connect(self.open_path)
        v.addWidget(self.drop)
        row = QHBoxLayout()
        self.file_btn = QPushButton(" Choose a model file…")
        self.file_btn.setToolTip("A .gguf file, or the config.json inside a model folder")
        self.file_btn.clicked.connect(self.choose_file)
        self.folder_btn = QPushButton(" Choose a model folder…")
        self.folder_btn.clicked.connect(self.choose_folder)
        row.addWidget(self.file_btn)
        row.addWidget(self.folder_btn)
        row.addStretch(1)
        v.addLayout(row)
        v.addSpacing(8)
        v.addWidget(make_label("Or download one from Hugging Face", "title"))
        v.addWidget(make_label("Find a model on huggingface.co, copy the link from your browser's address bar and "
                               "paste it here. Small “Instruct” or “Chat” models under 2B parameters work best.",
                               "muted"))
        row = QHBoxLayout()
        self.link = QLineEdit()
        self.link.setAccessibleName("Link to a model on Hugging Face")
        self.link.setPlaceholderText("https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct")
        self.link.setClearButtonEnabled(True)
        self.link.returnPressed.connect(self.check_link)
        self.check_btn = QPushButton("Check")
        self.check_btn.clicked.connect(self.check_link)
        row.addWidget(self.link, 1)
        row.addWidget(self.check_btn)
        v.addLayout(row)
        self.add_error = make_label("", "danger")
        self.add_error.hide()
        v.addWidget(self.add_error)
        self.add_result = QVBoxLayout()
        v.addLayout(self.add_result)
        v.addStretch(1)
        return page

    def _retheme(self, *_):
        self.drop.retheme()
        self.file_btn.setIcon(icons.icon("open"))
        self.folder_btn.setIcon(icons.icon("folder"))
        self.refresh()

    def _machine_text(self):
        m = models.meminfo()
        disk = models.free_disk(models.hf_cache_dir())
        parts = []
        if m:
            parts.append(f"This computer: {gb(m[0])} memory ({gb(m[1])} free)")
        if disk is not None:
            parts.append(f"{gb(disk)} free disk space")
        return " · ".join(parts)

    # ------------------------------------------------------------- contents
    @staticmethod
    def _rows_in(lay) -> list[ModelRow]:
        found = [lay.itemAt(i).widget() for i in range(lay.count())]
        return [w for w in found if isinstance(w, ModelRow)]

    def _rows(self) -> list[ModelRow]:
        return [r for lay in (self.rec_list, self.local_list, self.add_result) for r in self._rows_in(lay)]

    @staticmethod
    def _clear(lay):
        for i in reversed(range(lay.count())):  # keep the trailing stretch
            if w := lay.itemAt(i).widget():
                lay.takeAt(i)
                w.hide()
                w.deleteLater()

    def refresh(self):
        """Look at the disk again and rebuild both lists, keeping a running download and the keyboard focus."""
        focus = self._focused_row()
        # Opening a model closes the current one first if needed, so its memory counts as free.
        m = models.meminfo()
        freed = 4 * (models.estimate_params(self.current) or 0) if self.current else 0
        self._memory = (m[0], min(m[0], m[1] + freed)) if m else None
        self._fill_recommended()
        self._fill_local()
        self._dress_all()
        self.machine.setText(self._machine_text())
        if focus:
            lay, index, key = focus
            rows = self._rows_in(lay)
            same = [r for r in rows if r.key == key] or rows[index:index + 1] or rows[-1:]
            self._focus_row(same[0] if same else None)

    def _focused_row(self):
        """(list, position, key) of the row that has the keyboard focus, or None."""
        w = self.focusWidget()
        for lay in (self.rec_list, self.local_list):
            for i, row in enumerate(self._rows_in(lay)):
                if w and row.isAncestorOf(w):
                    return lay, i, row.key
        return None

    def _focus_row(self, row: ModelRow | None):
        button = next((b for b in row.all_buttons() if b.isEnabled()), None) if row else None
        if button:
            row.show()  # new widgets are shown a moment later, and until then they can't take the focus
            button.show()
        (button or self.tabs.tabBar()).setFocus()

    def _fit(self, params, cache_per_token) -> Fit:
        total, free = self._memory or (None, None)
        return models.fit(params, total, free, cache_per_token)

    def _fill_recommended(self):
        self._clear(self.rec_list)
        for e in models.CATALOG:
            src = models.parse(e.model_id)
            state = ("here" if models.is_downloaded(src) else
                     "unfinished" if models.is_unfinished(src) else "available")
            info = HubInfo(src, e.download, e.params, e.licence, list(models.HUB_PATTERNS), e.cache_per_token)
            row = ModelRow(e.model_id, e.name, "\n".join((e.blurb, *e.notes)), state, "Recommended", info)
            self.rec_list.insertWidget(self.rec_list.count() - 1, row)

    def local_models(self) -> list[LocalModel]:
        found = models.downloaded_models() + models.saved_models() + models.other_app_models()
        return found + recent_models({m.model_id for m in found})

    def _fill_local(self):
        self._clear(self.local_list)
        items = self.local_models()
        used = sum(m.size for m in items if m.where == "Downloaded")
        self.foot_note.setText(f"Downloaded models use {gb(used)} of disk" if used else "")
        self.tabs.setTabText(1, f"On this computer ({len(items)})" if items else "On this computer")
        if not items:
            e = make_label("No models on this computer yet.\nDownload a recommended one, or add your own.", "muted")
            e.setAlignment(Qt.AlignCenter)
            self.local_list.insertWidget(0, e)
            return
        for m in items:
            key = models.parse(m.model_id).ref if m.where == "Downloaded" else m.model_id
            row = ModelRow(key, m.name, "", "here" if m.state == "ready" else m.state, local=m)
            row.setToolTip(plain_tip(m.path or m.model_id))
            if len(m.choices) > 1:
                chosen = next((f for f, _ in m.choices if f"{key}/{f}" == self.current), m.choices[0][0])
                m.model_id = f"{key}/{chosen}"
                self._offer_versions(row, m.choices, chosen, best=None)
            self.local_list.insertWidget(self.local_list.count() - 1, row)

    def _offer_versions(self, row, choices, chosen, best):
        for f, size in choices:
            row.versions.addItem(f"{f} · {gb(size)}" + (" · suggested" if f == best else ""), f)
        row.versions.setCurrentIndex(row.versions.findData(chosen))
        row.versions.setToolTip("All versions need the same memory once they are open.\n"
                                "A bigger file is a little more exact.")
        row.versions.currentIndexChanged.connect(lambda _=0, r=row: self._version_chosen(r))
        row.versions.show()

    def _version_chosen(self, row):
        file = row.versions.currentData()
        if row.info:
            row.info = row.info.with_file(file)
        else:
            row.local.model_id = f"{row.key}/{file}"
        self._dress(row)

    # ------------------------------------------------------- what a row shows
    def _state(self, row: ModelRow) -> str:
        if self.job and self.job.repo == row.key:
            return "downloading"
        if row.local:
            is_open = row.local.holds(self.current)
        else:
            is_open = row.info.source.model_id == self.current
        return "open" if is_open else row.state

    def _dress_all(self):
        for row in self._rows():
            self._dress(row)

    def _dress(self, row: ModelRow):
        """Show a row's state, sizes, message and buttons as they are right now."""
        had_focus = self.focusWidget() in row.all_buttons()
        state = self._state(row)
        row.chip.setText(row.home if state == "available" else STATE_TEXT[state])
        row.versions.setEnabled(state != "downloading")
        info, local = row.info, row.local
        if local:
            row.meta.setText(f"{local.where} · {gb(local.size)}")
            params, cache = local.params, local.cache_per_token
        else:
            size = "" if state in ("here", "open") else f" · {gb(info.download)} download"
            about = f"{info.params / 1e9:.2f}B parameters" if info.params else "Size unknown"
            row.meta.setText(about + size + (f" · {info.licence} licence" if info.licence else ""))
            params, cache = info.params, info.cache_per_token
        row.set_fit(None if state in ("open", "bad") else self._fit(params, cache))
        if state == "downloading":
            row.show_progress(*self._progress)
        elif row.key in self.messages:
            row.show_message(*self.messages[row.key])
        elif local and local.problem:
            row.show_message(local.problem, "danger" if state == "bad" else "warning")
        else:
            row.show_message("", "muted")
        row.clear_buttons()
        self._add_buttons(row, state)
        row.place_buttons()
        if had_focus:
            self._focus_row(row)

    def _add_buttons(self, row: ModelRow, state: str):
        if state == "downloading":
            row.add_button("Cancel", self.cancel_download, icon="close", tip="Stop the download")
            return
        free, m = self.job is None, row.local
        if state == "here":
            row.add_button("Open", lambda _=False, r=row: self._open_row(r), True, "open",
                           None if free else BUSY_TIP, free)
        elif state == "unfinished":
            row.add_button("Finish download", lambda _=False, r=row: self.finish_download(r), True, "arrow-down",
                           "Downloads the missing files, then opens the model" if free else BUSY_TIP,
                           free and self.checker is None)
        elif state == "available":
            tip = f"Downloads {gb(row.info.download)} from huggingface.co"
            row.add_button("Download and open", lambda _=False, r=row: self.download(r.info), True, "arrow-down",
                           tip if free else BUSY_TIP, free)
        if m is None:
            return
        if m.path:
            row.add_button("Show folder", lambda _=False, p=m.path: show_in_folder(p), icon="folder",
                           tip="Show where this model is stored")
        if m.removable:
            row.add_button("Remove", lambda _=False, x=m: self.remove(x), icon="trash", enabled=state != "open",
                           tip="This model is open. Open another model first to remove it." if state == "open" else
                           "Delete this model from your computer. You'll see what goes before anything happens.")
        elif m.where == "Opened before":
            row.add_button("Forget", lambda _=False, x=m: self.forget(x),
                           tip="Remove from this list (the files are not touched)")

    def _say(self, key: str, text: str, role: str = "danger"):
        """Show a message on every row of a model."""
        self.messages[key] = (text, role)
        for row in self._rows():
            if row.key == key:
                self._dress(row)

    # --------------------------------------------------------------- actions
    def _open(self, model_id, params):
        if self.job:
            self._add_error(BUSY_TIP + ".")
            return
        self.open_requested.emit(model_id, params)
        self.accept()

    def _open_row(self, row: ModelRow):
        if row.local:
            self._open(row.local.model_id, row.local.params)
        else:
            self._open(row.info.source.model_id, row.info.params)

    def open_path(self, path):
        self.add_error.hide()
        try:
            src = models.local_source(path)
        except (SourceError, OSError) as ex:
            self._add_error(str(ex) if isinstance(ex, SourceError) else models.friendly_error(ex, str(path)))
            return
        self._open(src.model_id, models.estimate_params(src.model_id))

    def choose_file(self):
        f, _ = QFileDialog.getOpenFileName(self, "Choose a model file", str(Path.home()), MODEL_FILE_FILTER)
        if f:
            self.open_path(f)

    def choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Choose a model folder", str(Path.home()))
        if d:
            self.open_path(d)

    def forget(self, m: LocalModel):
        forget_recent(m.model_id)
        self.refresh()

    def _add_error(self, text):
        self.add_error.setText(text)
        self.add_error.show()
        self._scroll.start()

    def _show_answer(self):
        """Scroll to the answer below the link field (self._scroll waits until it has its size)."""
        n = self.add_result.count()
        self.add_page.ensureWidgetVisible(self.add_result.itemAt(n - 1).widget() if n else self.add_error)

    # ------------------------------------------------------- links and checks
    def check_link(self):
        if self.checker:
            return
        self.add_error.hide()
        self._clear(self.add_result)
        try:
            src = models.parse(self.link.text())
        except SourceError as ex:
            self._auto_download = False
            self._add_error(str(ex))
            return
        if src.is_local:
            self.open_path(src.ref)
            return
        twin = None if self._auto_download else models.local_twin(self.link.text())
        if twin:
            self._ask_which(src, twin)
        else:
            self._open_or_check(src)

    def _ask_which(self, src: Source, twin: Path):
        """A folder here has the same name as a model on Hugging Face: let the person say which one they mean."""
        self._clear(self.add_result)
        for title, blurb, fn, button in (
                (f"{src.model_id} on Hugging Face", "The model with this name on huggingface.co.",
                 lambda: self._open_or_check(src), "Use this one"),
                (str(twin), "A file or folder with the same name on this computer.",
                 lambda: self.open_path(str(twin)), "Open this one")):
            box = QFrame()
            box.setProperty("role", "card")
            lay = QHBoxLayout(box)
            text = QVBoxLayout()
            text.addWidget(make_label(title, "title"))
            text.addWidget(make_label(blurb, "muted"))
            lay.addLayout(text, 1)
            b = QPushButton(button)
            b.setAccessibleName(f"{button}: {title}")
            b.clicked.connect(fn)
            lay.addWidget(b)
            self.add_result.addWidget(box)
        self._scroll.start()

    def _open_or_check(self, src: Source):
        self._clear(self.add_result)
        if models.is_downloaded(src):
            self._auto_download = False
            self._open(src.model_id, models.estimate_params(src.model_id))
            return
        self.check_btn.setEnabled(False)
        self.check_btn.setText("Checking…")
        self._check(src, self._checked)

    def _check(self, src: Source, then):
        self.checker = HubCheck(src)
        self._after_check = then
        self.checker.done.connect(self._check_done)
        self.checker.start()

    def _check_done(self, info, err):
        if self.checker is None:  # the window was closed in the meantime
            return
        self.checker = None
        self.check_btn.setEnabled(True)
        self.check_btn.setText("Check")
        self._after_check(info, err)
        self._dress_all()

    def _checked(self, info, err):
        auto, self._auto_download = self._auto_download, False
        if err:
            self._add_error(err)
            return
        src = info.source
        choices = info.choices
        title = src.ref if choices else src.model_id
        blurb = ("This model comes in several versions. The suggested one is a good choice for most people."
                 if len(choices) > 1 else "")
        state = "unfinished" if models.is_unfinished(src) else "available"
        row = ModelRow(src.ref, title, blurb, state, "On Hugging Face", info)
        if choices:
            self._offer_versions(row, choices, src.file, best=src.file if len(choices) > 1 else None)
        self.add_result.addWidget(row)
        self._dress(row)
        self._scroll.start()
        if auto:
            self.download(info)

    # -------------------------------------------------------------- download
    def finish_download(self, row: ModelRow):
        """Get the files an interrupted download left out."""
        if self.job or self.checker:
            return
        if row.info is None:
            row.info = next((r.info for r in self._rows_in(self.rec_list) if r.key == row.key), None)
        if row.info:
            self.download(row.info)
            return
        key = row.key
        self._check(Source("hub", key), lambda info, err: self._finish_checked(key, info, err))
        self._say(key, "Checking what is missing…", "muted")
        self._dress_all()

    def _finish_checked(self, key, info, err):
        self.messages.pop(key, None)
        if err:
            self._say(key, err)
        else:
            self.download(info)

    def download(self, info: HubInfo):
        if self.job:
            return
        key = info.source.ref
        free = models.free_disk(models.hf_cache_dir())
        have = models.download_progress_bytes(key) if info.source.kind == "hub" else 0
        rest = max(0, info.download - have)
        if free is not None and free < rest * 1.1 + 200e6:
            self._say(key, f"Not enough free disk space: this needs {gb(rest)} more, and only {gb(free)} is free. "
                           "Remove a model you don't use, or free some space another way, then try again.")
            return
        if info.fit.level == "too_big" and QMessageBox.warning(
                self, "Very large model", f"{info.fit.text}.\n\nOpening it would probably freeze your computer. "
                "Download it anyway?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        self.messages.pop(key, None)
        self._progress = (-1, "Starting the download…")
        self.job = DownloadJob(info, self)
        self.job.progress.connect(self._downloading)
        self.job.finished.connect(self._downloaded)
        self._dress_all()
        self.job.start()

    def _downloading(self, pct, text):
        self._progress = (pct, text)
        for row in self._rows():
            if self.job and row.key == self.job.repo:
                row.show_progress(pct, text)

    def cancel_download(self):
        job = self.job
        if not job:
            return
        job.cancel()
        kept = job.bytes_here()
        self._job_over(job, "Download stopped. " + (
            f"The files that were finished are kept ({gb(kept)}), so only the rest is downloaded next time." if kept
            else "No file was finished yet, so nothing was kept."), "warning")

    def _job_over(self, job: DownloadJob, text: str, role: str = "danger"):
        self.job = None
        job.deleteLater()
        self.messages[job.repo] = (text, role)
        for row in self._rows_in(self.add_result):
            if row.key == job.repo:
                row.state = "unfinished" if models.is_unfinished(row.info.source) else "available"
        self.refresh()

    def _downloaded(self, ok, err):
        job = self.job
        src = job.info.source
        if ok and not models.is_downloaded(src):  # offline, the library can call an old, partial copy "done"
            ok, err = False, ("Some files are still missing. Check your internet connection, then try again; "
                              "finished files are kept.")
        if not ok:
            self._job_over(job, err)
            return
        self.job = None
        job.deleteLater()
        self._open(src.model_id, job.info.params)

    # ---------------------------------------------------------------- remove
    def remove(self, m: LocalModel):
        try:
            text = removal_text(m, models.removal_plan(m))
        except OSError:  # already gone
            self.refresh()
            return
        if QMessageBox.question(self, "Remove model", text, QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            if m.where == "Downloaded":
                models.remove_downloaded(m)
            elif Path(m.path).is_symlink():
                Path(m.path).unlink()
            elif not QFile.moveToTrash(m.path):
                raise OSError("the Trash isn't available for this folder")
        except OSError as ex:
            QMessageBox.warning(self, "Couldn't remove model", rich(
                f"{m.name} couldn't be removed completely ({ex.strerror or ex}). Use “Show folder” to delete it "
                "yourself."))
        self.messages.clear()
        self.refresh()

    # ---------------------------------------------------- keys, drag & close
    def keyPressEvent(self, ev):
        # Enter presses the focused button. Anywhere else it must not press a button the person didn't choose.
        if ev.key() in (Qt.Key_Return, Qt.Key_Enter):
            ev.accept()
            return
        super().keyPressEvent(ev)

    def dragEnterEvent(self, ev):
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev):
        urls = [u for u in ev.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.tabs.setCurrentWidget(self.add_page)
            self.open_path(urls[0].toLocalFile())

    def reject(self):
        if self.job and QMessageBox.question(
                self, "Stop the download?", "A model is still downloading. Stop the download and close this window?"
                "\n\nFiles that were finished are kept.",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        if self.isVisible() or not self.result():  # the download can finish, and close this, during the question
            super().reject()

    def done(self, result):
        """However the window closes, nothing may go on in the background or start later."""
        if self.job:
            self.job.cancel()
            self.job = None
        self.checker = None
        self._auto_download = False
        theme.bus.changed.disconnect(self._retheme)
        super().done(result)


def rich(text: str) -> str:
    """Plain text for a message box, which would otherwise guess whether it is HTML."""
    return "<p>" + escape(text).replace("\n", "<br>") + "</p>"


def removal_text(m: LocalModel, plan: models.Removal, listed: int = 12, named: int = 60) -> str:
    """The question before removing a model: exactly which files go, and what that frees."""
    trash = m.where != "Downloaded"
    name = models.parse(m.model_id).ref if m.where == "Downloaded" else m.name
    verb = "Move" if trash and plan.files else "Remove"
    out = [f"<p>{verb} <b>{escape(name)}</b> {'to the Trash' if verb == 'Move' else 'from this computer'}?</p>"]
    if plan.files:
        if len(m.choices) > 1:
            out.append(f"<p>All {len(m.choices)} downloaded versions of this model go together.</p>")
        out.append("<p>These files go:</p><ul>")
        out += [f"<li>{escape(f)} ({gb(size)})</li>" for f, size in plan.files[:listed]]
        rest = plan.files[listed:]
        if rest:
            more = f" and {len(rest) - named:,} others" if len(rest) > named else ""
            names = escape(", ".join(f for f, _ in rest[:named]))
            out.append(f"<li>{len(rest):,} smaller files ({gb(sum(s for _, s in rest))} together): {names}{more}</li>")
        out.append("</ul>")
    if plan.note:
        out.append(f"<p>{escape(plan.note)}</p>")
    if plan.files:
        if not plan.frees:
            frees = "This frees no disk space."
        elif trash:
            frees = f"You can restore it from the Trash. Emptying the Trash frees {gb(plan.frees)}."
        else:
            frees = f"This frees {gb(plan.frees)} of disk space."
        out.append(f"<p>{frees}{'' if trash else ' You can download the model again any time.'}</p>")
    return "".join(out)


# -------------------------------------------------------------- save dialog
GGUF_USE = "LM Studio, Ollama, Jan or llama.cpp"
FOLDER_USE = "Python and Hugging Face tools, or WeightPad"


def safe_name(text: str) -> str:
    n = re.sub(r"[^\w.+-]+", "-", text.strip()).strip("-.")
    return n[:80] or "my-model"


class SaveModelDialog(QDialog):
    """Save the edited model as a .gguf file or a Hugging Face folder."""

    def __init__(self, store, parent=None, folder: str | None = None):
        super().__init__(parent)
        self.store = store
        self.setWindowTitle("Save model")
        self.setModal(True)
        self.folder = Path(folder) if folder else models.library_dir()
        try:
            base = models.parse(store.model_id).display_name
        except SourceError:
            base = (store.model_id or "model").rstrip("/").split("/")[-1]
        base = re.sub(r"\.gguf$", "", base, flags=re.I)

        v = QVBoxLayout(self)
        v.setContentsMargins(24, 20, 24, 20)
        v.setSpacing(12)
        v.addWidget(make_label("Save model", "heading"))
        n = len(store.edits)
        v.addWidget(make_label(
            f"Saves a copy of the model with your {n} edit{'s' if n != 1 else ''}, to use in other apps." if n else
            "Saves a copy of the model to use in other apps. (You haven't edited it yet.)", "muted"))

        v.addWidget(make_label("Name", "title"))
        self.name = QLineEdit(safe_name(f"{base}-edited" if n else base))
        self.name.setAccessibleName("Name")
        self.name.textChanged.connect(self._update)
        v.addWidget(self.name)

        v.addWidget(make_label("Where will you use it?", "title"))
        self.group = QButtonGroup(self)
        self.gguf_reason = gguf_export.unsupported_reason(store)
        self.r_gguf = QRadioButton(f"{GGUF_USE}  —  one .gguf file")
        self.r_folder = QRadioButton(f"{FOLDER_USE}  —  a folder of .safetensors files")
        for i, r in enumerate((self.r_gguf, self.r_folder)):
            self.group.addButton(r, i)
            v.addWidget(r)
        self.gguf_note = make_label(self.gguf_reason or "", "muted")
        self.gguf_note.setVisible(bool(self.gguf_reason))
        v.addWidget(self.gguf_note)
        self.r_gguf.setEnabled(not self.gguf_reason)
        (self.r_folder if self.gguf_reason else self.r_gguf).setChecked(True)
        self.full = QCheckBox("Full precision (twice the size; only needed for exact comparisons)")
        self.full.setProperty("role", "muted")
        v.addWidget(self.full)
        self.group.idToggled.connect(lambda *_: self._update())
        self.full.toggled.connect(self._update)

        v.addWidget(make_label("It will be saved as", "title"))
        row = QHBoxLayout()
        self.where = make_label()
        row.addWidget(self.where, 1)
        ch = QPushButton("Change folder…")
        ch.clicked.connect(self._choose_folder)
        row.addWidget(ch)
        v.addLayout(row)
        self.info = make_label()
        v.addWidget(self.info)

        btns = QHBoxLayout()
        btns.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.ok = QPushButton("Save")
        self.ok.setProperty("role", "primary")
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        btns.addWidget(cancel)
        btns.addWidget(self.ok)
        v.addLayout(btns)
        widest = max(r.sizeHint().width() for r in (self.r_gguf, self.r_folder))
        self.setMinimumWidth(max(560, widest + 48))
        self.resize(self.minimumWidth(), 0)
        self._update()

    @property
    def fmt(self) -> str:
        return "gguf" if self.r_gguf.isChecked() else "folder"

    @property
    def full_precision(self) -> bool:
        return self.fmt == "gguf" and self.full.isChecked()

    @property
    def target(self) -> Path:
        n = safe_name(self.name.text())
        return self.folder / (n + ".gguf" if self.fmt == "gguf" else n)

    def estimated_size(self) -> int:
        if self.fmt == "gguf":
            return gguf_export.estimated_size(self.store, self.full_precision)
        return int(sum(p.numel() for p in self.store.params.values()) * 4 + 15e6)

    def _choose_folder(self):
        d = QFileDialog.getExistingDirectory(self, "Save the model in…", str(self.folder))
        if d:
            self.folder = Path(d)
            self._update()

    def _replaces(self) -> tuple[str, bool]:
        """What saving here does to the file or folder that has this name already, and whether that is allowed."""
        target = self.target
        problem = replace_problem(target, self.fmt)
        if problem:
            return problem, False
        try:
            if target.is_dir():
                n = sum(1 for p in target.rglob("*") if not p.is_dir())
                what = (f"the model folder “{target.name}” that is there now, with everything in it "
                        f"({n} file{'' if n == 1 else 's'}, {gb(models.dir_size(target))})")
            else:
                what = f"the file “{target.name}” that is there now ({gb(target.stat().st_size)})"
        except OSError as ex:
            return models.friendly_error(ex, str(target)), False
        opened = self.store.model_id or ""
        if opened.startswith("/") and Path(opened).resolve() == target.resolve():
            return f"This is the model you have open. Saving replaces its original: {what}.", True
        return f"Saving replaces {what}.", True

    def _update(self):
        self.full.setVisible(self.fmt == "gguf")
        self.where.setText(str(self.target))
        size = self.estimated_size()
        free = models.free_disk(self.folder)
        recover(self.target)  # what a killed save set aside is a model that would be replaced
        exists = self.target.exists() or self.target.is_symlink()
        ok, text, role = True, f"About {gb(size)}" + (f" · {gb(free)} free" if free is not None else ""), "muted"
        if not self.name.text().strip():
            ok, text, role = False, "Type a name for the model.", "danger"
        elif exists:
            replaces, ok = self._replaces()
            role = "warning" if ok else "danger"
            text = f"{replaces} The new one takes about {gb(size)}." if ok else replaces
        if ok and free is not None and free < size * 1.05:
            ok, text, role = False, (f"Not enough free disk space here: needs about {gb(size)}, {gb(free)} free. "
                                     "Choose another folder, or free some space."), "danger"
        self.info.setText(text)
        set_role(self.info, role)
        self.ok.setText("Replace" if ok and exists else "Save")
        self.ok.setEnabled(ok)
        self._make_room()

    def _make_room(self):
        """Grow with the text: Qt doesn't do that by itself for lines that wrap."""
        lay = self.layout()
        lay.activate()
        self.setMinimumHeight(lay.totalHeightForWidth(self.width()))

    def resizeEvent(self, ev):
        super().resizeEvent(ev)
        self._make_room()


def how_to_use(path: Path, fmt: str) -> str:
    """Instructions for the saved model, as HTML."""
    if fmt == "gguf":
        return ("<p>How to use it:</p><ul>"
                "<li><b>LM Studio</b>: run <code>lms import</code> followed by the file's path in a terminal, "
                "or put the file inside LM Studio's models folder.</li>"
                "<li><b>Ollama</b>: make a text file called <code>Modelfile</code> containing "
                f"<code>FROM {escape(str(path))}</code>, then run "
                "<code>ollama create my-model -f Modelfile</code>.</li>"
                "<li><b>Jan</b> and <b>llama.cpp</b>: open or import the .gguf file.</li>"
                "<li><b>WeightPad</b>: it's listed under Models → On this computer.</li></ul>")
    return ("<p>How to use it:</p><ul>"
            "<li><b>WeightPad</b>: it's listed under Models → On this computer.</li>"
            "<li><b>Python</b>: <code>AutoModelForCausalLM.from_pretrained("
            + escape(json.dumps(str(path), ensure_ascii=False)) + ")</code></li>"
            "<li>To use it in LM Studio or Ollama, save it again as a .gguf file.</li></ul>")


def copy_text(text: str) -> None:
    QApplication.clipboard().setText(text)
