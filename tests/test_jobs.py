# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The lease (one job at a time on a model) and background jobs."""
import gc
import threading

import pytest

from weightpad.jobs import Job
from weightpad.lease import Leasable, StoreBusy


def test_second_job_is_refused_until_release():
    s = Leasable()
    a = s.acquire("chat", "A reply is being written")
    assert a.active and s.busy_kind == "chat"
    with pytest.raises(StoreBusy) as e:
        s.acquire("save", "Saving")
    assert e.value.reason == "A reply is being written"
    a.release()
    a.release()  # harmless
    b = s.acquire("save", "Saving")
    a.release()  # an old lease can't free someone else's
    assert b.active and s.busy_reason == "Saving"


def test_check_lease():
    s = Leasable()
    s.check_lease()
    with s.acquire("analysis", "Measuring") as lease:
        s.check_lease(lease)
        with pytest.raises(StoreBusy):
            s.check_lease()
    with pytest.raises(StoreBusy), s.acquire("save", "Saving"):
        s.check_lease(lease)  # expired
    assert s.busy_reason is None


def test_released_when_the_block_raises():
    s = Leasable()
    with pytest.raises(ZeroDivisionError), s.acquire("save", "Saving"):
        1 / 0
    assert s.busy_kind is None


def test_only_one_of_many_threads_gets_it():
    s, won, gate = Leasable(), [], threading.Barrier(16)

    def go():
        gate.wait()
        try:
            won.append(s.acquire("chat", "x"))
        except StoreBusy:
            pass

    ts = [threading.Thread(target=go) for _ in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert len(won) == 1


def test_listeners_are_told_and_not_kept_alive():
    class L:
        calls = []

        def changed(self):
            self.calls.append(s.busy_kind)

    s, listener = Leasable(), L()
    s.on_busy_changed(listener.changed)
    s.acquire("chat", "x").release()
    assert L.calls == ["chat", None]
    del listener
    gc.collect()
    s.acquire("chat", "x").release()
    assert L.calls == ["chat", None] and not s._busy_listeners


def test_job_reports_and_frees_the_model_before_done(qtbot):
    s, seen, busy_at_done = Leasable(), [], []

    def work(job):
        s.check_lease(job.lease)
        job.report(1, 2, "half")
        return 42

    j = Job(s, "analysis", "Measuring", work)
    j.progress.connect(lambda *a: seen.append(a))
    j.done.connect(lambda _: busy_at_done.append(s.busy_kind))
    with qtbot.waitSignal(j.done, timeout=5000) as sig:
        j.start_job()
        assert s.busy_reason == "Measuring"
        with pytest.raises(StoreBusy):
            Job(s, "save", "Saving", work).start_job()
    assert sig.args == [42] and seen == [(1, 2, "half")] and busy_at_done == [None]
    assert j not in Job._running


def test_job_failure_and_cancel(qtbot):
    s = Leasable()
    j = Job(s, "analysis", "x", lambda job: 1 / 0)
    with qtbot.waitSignal(j.failed, timeout=5000) as sig:
        j.start_job()
    assert sig.args[0].startswith("ZeroDivisionError") and "Traceback" in sig.args[1]

    started = threading.Event()

    def forever(job):
        started.set()
        while True:
            job.check()

    j = Job(s, "analysis", "x", forever)
    with qtbot.waitSignal(j.stopped, timeout=5000):
        j.start_job()
        assert started.wait(5)
        j.cancel()
    assert s.busy_kind is None
