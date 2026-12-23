# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What the pages of the Experiments tab have in common.

A page first shows its settings. Start times one small step, so that a long run can be announced and asked
about, then runs the experiment as a background job with progress and Stop, then shows the result. Results stay
until the model changes; when only the edits or the second model changed, a quiet note says so.
"""
from __future__ import annotations

import math
import re
import time
import weakref

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (QBoxLayout, QButtonGroup, QFrame, QGridLayout, QHBoxLayout, QLabel,
                               QProgressBar, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)

from . import icons, theme
from .actions import try_later
from .center_tabs import ChartCard
from .charts import Chart
from .edits import EditError
from .jobs import Job
from .lease import StoreBusy
from .reference import names_of
from .scoring import AnalysisError

LONG = 60  # seconds; from here on, ask before starting
GAP = theme.SPACING
CONFUSION = ("The confusion score says how many words the model is torn between at each step: 1 would be always "
             "sure and right, and higher means more confused.")


# ------------------------------------------------------------------------------- words
def duration_text(seconds: float) -> str:
    if seconds < 8:
        return "a few seconds"
    if seconds < 55:
        return f"about {5 * round(seconds / 5)} seconds"
    minutes = max(1, round(seconds / 60))
    if minutes < 60:
        return f"about {minutes} minute{'' if minutes == 1 else 's'}"
    hours, rest = divmod(5 * round(minutes / 5), 60)
    return f"about {hours} hour{'' if hours == 1 else 's'}" + (f" {rest} minutes" if rest else "")


def score_text(value: float) -> str:
    if not math.isfinite(value) or value >= 1e6:
        return "over a million"
    return f"{value:,.1f}" if value < 1000 else f"{value:,.0f}"


def fingerprint(store) -> str:
    """The same for edit lists that give the same numbers: names and switched-off edits play no part."""
    return store.weights_key


def breakable(text: str) -> str:
    """Damaged models write endless words. A label can't wrap those, so it gets invisible places to do it."""
    return re.sub(r"\S{25,}", lambda m: "\u200b".join(re.findall(r".{1,12}", m[0])), text)


# ----------------------------------------------------------------------------- widgets
def text_label(text: str = "", role: str | None = None) -> QLabel:
    """Plain text that wraps: whatever a model or a preset says is shown, never interpreted."""
    label = QLabel(text)
    label.setTextFormat(Qt.PlainText)
    label.setWordWrap(True)
    if role:
        label.setProperty("role", role)
    return label


def button(text: str, role: str | None = None, icon: str | None = None) -> QPushButton:
    b = QPushButton(f" {text}" if icon else text)  # Qt puts the icon very close to the words
    b.setAccessibleName(text)
    if role:
        b.setProperty("role", role)
    if icon:
        b.setIcon(icons.icon(icon, "brand_text" if role == "primary" else "text"))
        b.icon_name = icon
    return b


def retint(widget: QWidget):
    """Give every button made by button() its icon in the colours of the new theme."""
    for b in widget.findChildren(QPushButton):
        if hasattr(b, "icon_name"):
            b.setIcon(icons.icon(b.icon_name, "brand_text" if b.property("role") == "primary" else "text"))


def card(margin: int = 12) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setProperty("role", "card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(margin, margin, margin, margin)
    lay.setSpacing(GAP)
    return frame, lay


def group() -> tuple[QWidget, QVBoxLayout]:
    """Widgets that are shown and hidden together, without a look of their own."""
    w = QWidget()
    w.setObjectName("plain")
    w.setStyleSheet("#plain { background: transparent; }")
    lay = QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(GAP)
    return w, lay


class ButtonGrid(QWidget):
    """Buttons of equal width next to each other, in fewer columns when there is little room."""

    def __init__(self, buttons: list[QPushButton], columns: tuple[int, ...]):
        """`columns`: the numbers of columns to choose from, highest first."""
        super().__init__()
        self.setObjectName("plain")
        self.setStyleSheet("#plain { background: transparent; }")
        self._buttons, self._choices, self._columns = buttons, columns, 0
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(GAP)
        self._arrange()

    def _widest(self) -> int:
        return max(b.sizeHint().width() for b in self._buttons)

    def _arrange(self):
        fit = (self.width() + GAP) // (self._widest() + GAP)
        columns = next((n for n in self._choices if n <= fit), self._choices[-1])
        if columns == self._columns:
            return
        self._columns = columns
        for i, b in enumerate(self._buttons):
            self._grid.addWidget(b, i // columns, i % columns)
        for i in range(self._choices[0]):
            self._grid.setColumnStretch(i, 1 if i < columns else 0)

    def minimumSizeHint(self) -> QSize:
        return QSize(self._widest(), super().minimumSizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._arrange()


class ChipRow(ButtonGrid):
    """Buttons of which one is chosen."""

    chosen = Signal(str)

    def __init__(self, options: list[tuple[str, str]], name: str):
        self.buttons: dict[str, QPushButton] = {}
        for key, text in options:
            self.buttons[key] = button(text, "chip")
            self.buttons[key].setCheckable(True)
        super().__init__(list(self.buttons.values()), (4, 2, 1))
        self.setAccessibleName(name)
        self._group = QButtonGroup(self)
        for b in self.buttons.values():
            self._group.addButton(b)
            b.clicked.connect(self._clicked)
        next(iter(self.buttons.values())).setChecked(True)

    def value(self) -> str:
        return next(key for key, b in self.buttons.items() if b.isChecked())

    def choose(self, key: str):
        self.buttons[key].click()

    def _clicked(self):
        self.chosen.emit(self.value())


class ReplyCard(QFrame):
    """One reply with a title. The text can be selected and copied."""

    def __init__(self, title: str = ""):
        super().__init__()
        self.setProperty("role", "card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 12)
        lay.setSpacing(4)
        self.title, self.body = text_label(title, "muted"), text_label()
        self.body.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.title)
        lay.addWidget(self.body)
        lay.addStretch(1)

    def show_reply(self, title: str, text: str | None):
        """None: there is no reply because the model broke."""
        self.title.setText(title)
        said = text if text else ("The model is broken at this strength, so it can't answer." if text is None
                                  else "The model wrote nothing.")
        self.body.setProperty("role", None if text else "muted")
        theme.repolish(self.body)
        self.body.setText(breakable(said))


class ReplyPair(QWidget):
    """Two replies next to each other, or below each other when there is little room."""

    def __init__(self):
        super().__init__()
        self.setObjectName("plain")
        self.setStyleSheet("#plain { background: transparent; }")
        self.first, self.second = ReplyCard(), ReplyCard()
        self._lay = QBoxLayout(QBoxLayout.LeftToRight, self)
        self._lay.setContentsMargins(0, 0, 0, 0)
        self._lay.setSpacing(GAP)
        for c in (self.first, self.second):
            c.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            self._lay.addWidget(c, 1)

    def minimumSizeHint(self) -> QSize:
        return QSize(round(theme.letter_width(self.fontMetrics()) * 20), super().minimumSizeHint().height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        narrow = event.size().width() < theme.letter_width(self.fontMetrics()) * 56
        self._lay.setDirection(QBoxLayout.TopToBottom if narrow else QBoxLayout.LeftToRight)


def framed(chart: Chart) -> QFrame:
    """A chart with the same border as the cards around it, as high as it likes to be."""
    chart.setMinimumHeight(chart.sizeHint().height())
    return ChartCard(chart)


class Problem:
    """What a job returns when it can't be done, with a sentence for the user."""

    def __init__(self, text: str):
        self.text = text


# -------------------------------------------------------------------------------- page
class ExperimentPage(QWidget):
    """Subclasses fill `setup_box` and `result_box` and implement the methods below."""

    edit_requested = Signal(dict)
    open_tensor = Signal(str)
    back = Signal()
    status_changed = Signal()    # running, finished or cleared: the landing page shows it
    edits_replaced = Signal()    # rare: the user's edits couldn't be put back, and the list says what is there now
    _live = Signal(object, object)  # job, something finished; carries it from the job's thread to this one

    TITLE = LEAD = START = REASON = ""
    COMPARES = False             # with the second model, if there is one, or else with the original numbers
    _ready = False               # subclasses call finish_setup() when all their widgets exist

    # --- for subclasses
    def why_not(self) -> str | None:
        """Why this experiment can't be done with the open model and edits, or None."""
        raise NotImplementedError

    def prepare(self):
        """The chosen settings, or AnalysisError with what to change."""
        raise NotImplementedError

    def estimate(self, job, settings) -> float:
        """Seconds the run will take. Called in the job's thread, like run()."""
        raise NotImplementedError

    def run(self, job, settings):
        raise NotImplementedError

    def begin(self, settings):
        """The run is starting: clear the result area."""
        raise NotImplementedError

    def on_live(self, item):
        """Something finished while the run goes on."""

    def worth_showing(self, result) -> bool:
        """Whether a run that was stopped got far enough."""
        raise NotImplementedError

    def show_result(self):
        """Fill the result area from self.result; also called when the theme or the lock changes."""
        raise NotImplementedError

    def model_changed(self):
        """Another model is open, or none: rebuild settings that depend on it."""

    def headline(self) -> str:
        """The result in one sentence."""
        raise NotImplementedError

    def update_buttons(self):
        """Enable what can be done now; self.locked says why not."""

    # --- building
    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.result = None
        self.state = "setup"          # setup, timing, confirm, running or results
        self.locked: str | None = None
        self.job: Job | None = None
        self.settings = None          # of the run that is going on, or of the last one
        self._tested = "", ""         # the edits and the second model that the result belongs to
        self._model = None            # weak reference to the model the page was built for
        self._edits_before: list = []
        self._expected = 0.0
        self._started = 0.0

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        head = QHBoxLayout()
        head.setContentsMargins(12, 12, 12, 8)
        head.setSpacing(12)
        self.back_button = button("← Back")
        self.back_button.setToolTip("Back to all experiments")
        self.back_button.clicked.connect(self.back)
        heading = text_label(self.TITLE, "heading")
        head.addWidget(self.back_button, 0, Qt.AlignTop)
        head.addWidget(heading, 1)
        outer.addLayout(head)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QWidget()
        lay = QVBoxLayout(inner)
        lay.setContentsMargins(12, 4, 12, 12)
        lay.setSpacing(12)
        self.lead = text_label(self.LEAD, "muted")
        self.notice = text_label("", "note")
        self.notice.hide()
        self.setup, self.setup_box = card()
        self.results, self.result_box = group()
        self.result_box.setSpacing(12)
        self.stale = text_label("", "muted")
        self.stale.hide()
        again = QHBoxLayout()
        again.setSpacing(GAP)
        self.summary = text_label("", "muted")
        self.again_button = button("Run again…", None, "regenerate")
        self.again_button.setToolTip("Go back to the settings to run this again")
        self.again_button.clicked.connect(self._show_setup)
        again.addWidget(self.summary, 1)
        again.addWidget(self.again_button, 0, Qt.AlignTop)
        self.result_box.addLayout(again)
        self.result_box.addWidget(self.stale)
        for w in (self.lead, self.notice, self.setup, self._build_strip(), self.results):
            lay.addWidget(w)
        lay.addStretch(1)
        self.scroll.setWidget(inner)
        outer.addWidget(self.scroll, 1)
        self._live.connect(self._on_live)
        theme.bus.changed.connect(self._on_theme)

    def _build_strip(self) -> QFrame:
        """Progress and Stop, or the question before a long run."""
        self.strip, lay = card()
        self.strip_text = text_label()
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setAccessibleName("Progress")
        row = QHBoxLayout()
        row.setSpacing(GAP)
        self.confirm_button = button("Start", "primary", "play")
        self.confirm_button.clicked.connect(self._launch)
        self.stop_button = button("Stop", None, "stop")
        self.stop_button.clicked.connect(self.stop)
        row.addWidget(self.bar, 1)
        row.addStretch(0)
        row.addWidget(self.confirm_button)
        row.addWidget(self.stop_button)
        lay.addWidget(self.strip_text)
        lay.addLayout(row)
        return self.strip

    def add_start_row(self):
        """The last line of the settings: what is being tested, any problem, and the Start button."""
        row = QHBoxLayout()
        row.setSpacing(12)
        self.info = text_label("", "muted")
        self.last_button = button("Show last result")
        self.last_button.clicked.connect(self._show_last)
        self.start_button = button(self.START, "primary", "play")
        self.start_button.clicked.connect(self.start)
        row.addWidget(self.info, 1)
        row.addWidget(self.last_button, 0, Qt.AlignBottom)
        row.addWidget(self.start_button, 0, Qt.AlignBottom)
        self.setup_box.addLayout(row)

    def finish_setup(self):
        self._ready = True
        self.refresh()

    # --- what the tab calls
    def refresh(self):
        """Numbers, edits or the model may have changed."""
        # a closed model is gone from memory, so its reference gives None, just like "no model"
        same = self._model() is self.store.model and self.store.loaded if self._model else not self.store.loaded
        if not same and not self.job:
            self._model = weakref.ref(self.store.model) if self.store.loaded else None
            self.result = self.settings = None
            self._say("")
            self.model_changed()
            self._set_state("setup")
            self.status_changed.emit()
        self._update()

    def set_locked(self, reason: str | None):
        self.locked = reason
        self._update()

    def set_tensor(self, name: str | None):
        """Another tensor was opened."""

    @property
    def is_stale(self) -> bool:
        return self.result is not None and self._tested != self._now()

    def _now(self) -> tuple[str, str]:
        return fingerprint(self.store), self.store.second.key if self.COMPARES and self.store.second else ""

    def _stale_text(self) -> str:
        if self._tested[1] == self._now()[1]:
            return "Your edits have changed since this run. Run it again to see what they do now."
        return ("This run compared your model with something else. Run it again to compare it with "
                f"{names_of(self.store).said('original')}.")

    def status(self) -> str:
        """One line for the landing page."""
        if self.job:
            return "Running…"
        if self.state == "confirm":
            return "Waiting for your answer…"
        return f"Last result: {self.headline()}" if self.result is not None else ""

    # --- running
    def start(self):
        """Time one small step first, then run, or ask if it will take long."""
        reason = self.locked or self.why_not()
        if reason:
            self._say(reason)
            return
        self._say("")
        try:
            self.settings = self.prepare()
        except AnalysisError as ex:
            self._say(ex.user_message)
            return
        settings = self.settings

        def work(job):
            return self.estimate(job, settings)

        self._start_job("timing", work, "Checking how long this takes…")

    def _launch(self):
        settings = self.settings

        def work(job):
            return self.run(job, settings)

        if self._start_job("running", work, f"Starting. This takes {duration_text(self._expected)}."):
            self.result = None
            self._tested = self._now()
            self._started = time.monotonic()
            self.begin(settings)
            self._update()

    def _start_job(self, state: str, work, text: str) -> bool:
        def guarded(job):
            try:
                return work(job)
            except (AnalysisError, EditError) as ex:
                return Problem(ex.user_message)
            except StoreBusy as ex:
                return Problem(try_later(ex.reason))
            except (MemoryError, RuntimeError) as ex:
                if isinstance(ex, RuntimeError) and "allocate" not in str(ex):
                    raise
                return Problem("There isn't enough free memory for this test. Close other programs, then try again. "
                               "Your edits are as they were.")

        job = Job(self.store, "analysis", self.REASON, guarded)
        job.progress.connect(self._on_progress)
        job.done.connect(self._on_done)
        job.failed.connect(self._on_failed)
        job.stopped.connect(self._on_stopped)
        self._edits_before = [dict(e) for e in self.store.edits]
        self.job = job  # before starting: taking the lease makes the window call set_locked()
        try:
            job.start_job()
        except StoreBusy as ex:
            self.job = None
            self._say(try_later(ex.reason))
            self._set_state("setup")
            return False
        self.strip_text.setText(text)
        self.bar.setRange(0, 0)
        self._set_state(state)
        self.status_changed.emit()
        return True

    def stop(self):
        """Stop the run, keeping what is finished, or answer "no" to the question before a long one."""
        if self.job:
            self.job.cancel()
            self.stop_button.setEnabled(False)
            self.strip_text.setText("Stopping…")
        else:
            self._set_state("results" if self.result is not None else "setup")
            self.status_changed.emit()

    def _on_progress(self, done: int, total: int, text: str):
        if not self.job or self.job.cancelled or self.state != "running":
            return
        self.bar.setRange(0, total)
        self.bar.setValue(done)
        if not total or done >= total:
            left = "Finishing"
        else:
            used = time.monotonic() - self._started
            seconds = used * (total - done) / done if done >= 0.15 * total else self._expected * (1 - done / total)
            left = f"{duration_text(seconds)} left"
        self.strip_text.setText(f"{text} · {left}" if text else left)

    def _on_live(self, job, item):
        if job is self.job and job is not None:
            self.on_live(item)

    def _on_done(self, value):
        timing, stopped = self.state == "timing", self.job.cancelled
        self._ended()
        if timing and stopped:  # as the last step finished
            self._set_state("setup")
            self.status_changed.emit()
        elif isinstance(value, Problem):
            self._fail(value.text)
        elif timing:
            self._expected = value
            if value > LONG:
                self.strip_text.setText(f"This will take {duration_text(value)}. You can keep working in other "
                                        "programs, and stop at any time without losing what is finished.")
                self._set_state("confirm")
                self.status_changed.emit()
            else:
                self._launch()
        elif not self.worth_showing(value):
            self.result = None  # stopped before there was anything to show
            self._set_state("setup")
            self.status_changed.emit()
        else:
            self.result = value
            self._finish()

    def _on_stopped(self):
        self._ended()
        self._set_state("setup")
        self.status_changed.emit()

    def _on_failed(self, message: str, _details: str):
        self._ended()
        self._fail(f"Something unexpected went wrong, and the test ended. ({message}) Your edits are as they were. Try "
                   "again; if it keeps happening, restart WeightPad.")

    def _ended(self):
        self.job = None
        if self.store.edits != self._edits_before:
            self.edits_replaced.emit()

    def _fail(self, text: str):
        """Say what happened; anything that was finished by then stays."""
        self._say(text)
        if self.result is not None and self.worth_showing(self.result):
            self.result.cancelled = True
            self._finish()
        else:
            self.result = None
            self._set_state("setup")
            self.status_changed.emit()

    def _finish(self):
        self._set_state("results")
        self.show_result()
        self.status_changed.emit()

    # --- showing
    def _say(self, text: str):
        self.notice.setText(text)
        self.notice.setVisible(bool(text))
        if text:
            self.scroll.verticalScrollBar().setValue(0)

    def _show_setup(self):
        self._say("")
        self._set_state("setup")
        self.start_button.setFocus()

    def _show_last(self):
        self._say("")
        self._set_state("results")

    def _set_state(self, state: str):
        self.state = state
        self._update()
        if state in ("timing", "confirm"):
            QTimer.singleShot(0, self._reveal_strip)  # once the new layout is in place

    def _reveal_strip(self):
        self.scroll.ensureWidgetVisible(self.strip, 0, 12)
        if self.state == "confirm" and self.isVisible():
            self.confirm_button.setFocus()

    def _update(self, *_):
        if not self._ready:
            return
        state, reason = self.state, self.why_not()
        self.lead.setText(self.lead_text())
        self.lead.setVisible(state in ("setup", "timing", "confirm"))
        self.setup.setVisible(state in ("setup", "timing", "confirm"))
        self.setup.setEnabled(state == "setup")
        self.strip.setVisible(state in ("timing", "confirm", "running"))
        self.bar.setVisible(state in ("timing", "running"))
        self.confirm_button.setVisible(state == "confirm")
        self.confirm_button.setEnabled(not self.locked and not reason)
        self.confirm_button.setToolTip(self.locked or reason or "")
        self.stop_button.setText("Not now" if state == "confirm" else "Stop")
        self.stop_button.icon_name = "close" if state == "confirm" else "stop"
        self.stop_button.setIcon(icons.icon(self.stop_button.icon_name))
        self.stop_button.setEnabled(not (self.job and self.job.cancelled))
        self.results.setVisible(state in ("running", "results"))
        self.again_button.setVisible(state == "results")
        self.stale.setText(self._stale_text())
        self.stale.setVisible(state == "results" and self.is_stale)
        self.last_button.setVisible(state == "setup" and self.result is not None)
        blocked = reason or (self.locked if state == "setup" else None)
        self.info.setText(blocked or self.describe())
        self.start_button.setEnabled(not blocked)
        self.start_button.setToolTip(blocked or "")
        self.update_buttons()

    def describe(self) -> str:
        """What Start will do with the settings as they are."""
        return ""

    def lead_text(self) -> str:
        return self.LEAD

    def alone(self) -> str:
        """For a test of the open model only: says so if there is a second one, to go behind another sentence."""
        names = names_of(self.store)
        return f" {names.start('original')} plays no part in this test." if names.second else ""

    def _on_theme(self, _name):
        retint(self)
