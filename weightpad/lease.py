# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""One job at a time on a model.

Chat, saving, loading and the analysis tools all need the model's numbers to hold still, and
Compare even swaps the original numbers in for a while. Whoever needs the model takes a lease;
until it is released, nobody else can start a job and no edit can be made without that lease.

The UI thread takes the lease *before* starting a worker thread and releases it after the worker
has finished, so there is no moment in between when something else could slip in.
"""
from __future__ import annotations

import threading
import weakref


class StoreBusy(RuntimeError):
    """The model is in use. `reason` is a plain sentence that can be shown to the user."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Lease:
    """Permission to use the model. Use as a context manager, or call release() (safe to repeat)."""

    def __init__(self, owner: "Leasable", kind: str, reason: str):
        self._owner = owner
        self.kind = kind
        self.reason = reason

    @property
    def active(self) -> bool:
        return self._owner._lease is self

    def release(self) -> None:
        self._owner._release(self)

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *_exc) -> None:
        self.release()


class Leasable:
    """Mixin for ModelStore. `kind` is one of: chat, load, save, analysis, agent."""

    def __init__(self):
        self._lease: Lease | None = None
        self._lease_lock = threading.Lock()
        self._busy_listeners: list = []

    def acquire(self, kind: str, reason: str) -> Lease:
        """Take the lease, or raise StoreBusy straight away (never waits)."""
        with self._lease_lock:
            if self._lease is not None:
                raise StoreBusy(self._lease.reason)
            lease = self._lease = Lease(self, kind, reason)
        self._notify_busy()
        return lease

    def _release(self, lease: Lease) -> None:
        with self._lease_lock:
            if self._lease is not lease:
                return
            self._lease = None
        self._notify_busy()

    def check_lease(self, lease: Lease | None = None) -> None:
        """Raise StoreBusy unless the model is free or `lease` is the one being held."""
        held = self._lease
        if held is not None and held is not lease:
            raise StoreBusy(held.reason)

    @property
    def busy_kind(self) -> str | None:
        held = self._lease
        return held.kind if held else None

    @property
    def busy_reason(self) -> str | None:
        held = self._lease
        return held.reason if held else None

    def on_busy_changed(self, method) -> None:
        """Call `method()` whenever the lease is taken or released, on the thread that did it.

        Pass a bound method: only a weak reference is kept, so closed windows are never called.
        """
        self._busy_listeners.append(weakref.WeakMethod(method))

    def _notify_busy(self) -> None:
        for ref in list(self._busy_listeners):
            fn = ref()
            if fn is None:
                self._busy_listeners.remove(ref)
            else:
                fn()
