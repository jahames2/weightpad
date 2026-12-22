# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Keep WeightPad's memory use honest on Linux.

Edits keep a backup copy of every tensor they touch, so bulk edits allocate and free
gigabytes. glibc's default allocator raises its mmap threshold after large frees and then
keeps freed tensor memory inside the process, so repeated revert/load cycles kept growing
until the machine ran out of RAM. A fixed threshold makes large blocks go straight back to
the OS when freed. Both helpers silently do nothing where glibc isn't available.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import sys

_M_MMAP_THRESHOLD = -3
_libc = None


def _glibc():
    global _libc
    if _libc is None:
        _libc = False
        if sys.platform.startswith("linux"):
            try:
                lib = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
                lib.mallopt  # noqa: B018 - presence check
                _libc = lib
            except (OSError, AttributeError):
                pass
    return _libc or None


def tune_allocator(threshold: int = 1 << 20) -> bool:
    """Allocations of `threshold` bytes or more are returned to the OS when freed."""
    lib = _glibc()
    return bool(lib and lib.mallopt(_M_MMAP_THRESHOLD, threshold))


def trim() -> None:
    """Hand any free memory at the top of the heap back to the OS."""
    lib = _glibc()
    if lib:
        lib.malloc_trim(0)
