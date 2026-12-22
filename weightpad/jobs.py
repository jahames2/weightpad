# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Background jobs that need the model: one at a time, with progress and cancel.

    job = Job(store, "analysis", "Measuring what changed…", work)
    job.progress.connect(...); job.done.connect(...); job.failed.connect(...)
    job.start_job()          # raises StoreBusy if the model is in use

`work(job)` runs on another thread. It reports with job.report(done, total, text), checks
job.cancelled (or calls job.check()) between steps, and passes job.lease to any store method
that changes numbers. It must not touch widgets. Exactly one of done, failed or stopped is
emitted, on the UI thread, after the thread has ended and the lease has been released, so a
slot connected to them may start the next job straight away.
"""
from __future__ import annotations

import threading
import traceback

from PySide6.QtCore import QObject, QThread, Signal


class JobCancelled(Exception):
    """Raised by Job.check() to leave the work early."""


class Job(QThread):
    progress = Signal(int, int, str)  # done, total (0 = unknown), text
    done = Signal(object)             # what work() returned
    failed = Signal(str, str)         # one-line error, traceback
    stopped = Signal()                # cancelled by the user

    _running: set = set()             # keeps a job alive until its thread has ended

    def __init__(self, store, kind: str, reason: str, work, parent: QObject | None = None):
        super().__init__(parent)
        self.store, self.kind, self.reason = store, kind, reason
        self._work = work
        self._cancel = threading.Event()
        self._outcome: tuple = ("stopped",)
        self.lease = None
        self.finished.connect(self._finish)

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def cancel(self) -> None:
        """Ask the work to stop; it ends at its next check."""
        self._cancel.set()

    @classmethod
    def running(cls, store) -> list["Job"]:
        """Jobs that are using this store now."""
        return [job for job in cls._running if job.store is store]

    def check(self) -> None:
        if self._cancel.is_set():
            raise JobCancelled

    def report(self, done: int, total: int = 0, text: str = "") -> None:
        self.progress.emit(done, total, text)

    def start_job(self) -> None:
        """Take the model and start. Call on the UI thread; raises StoreBusy if it's in use."""
        self.lease = self.store.acquire(self.kind, self.reason)
        Job._running.add(self)
        self.start()

    def run(self) -> None:
        try:
            self._outcome = ("done", self._work(self))
        except JobCancelled:
            self._outcome = ("stopped",)
        except Exception as ex:  # noqa: BLE001 - shown to the user
            self._outcome = ("failed", f"{type(ex).__name__}: {ex}", traceback.format_exc())

    def _finish(self) -> None:
        self.wait()
        Job._running.discard(self)
        self.lease.release()
        kind, *args = self._outcome
        self._outcome = ("stopped",)  # don't keep a big result alive
        getattr(self, kind).emit(*args)
