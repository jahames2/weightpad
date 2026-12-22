# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Download a model from Hugging Face. Runs as its own process so Cancel can stop it at once.

    python -m weightpad.fetch REPO PATTERN [PATTERN ...]

Prints one JSON line at the end: {"ok": true, "path": ...}, or {"ok": false, "error": ..., "message": ...}
where "message" explains the problem in plain words.

If this is stopped half-way, files that were finished stay and aren't downloaded again next time. The file
it was busy with starts from the beginning: huggingface_hub 2 can only continue inside a file while the same
process is running (it retries by itself when the connection drops for a moment).
"""
from __future__ import annotations

import json
import os
import sys

from .models import friendly_error, no_telemetry


def main(argv: list[str]) -> int:
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    no_telemetry()
    if len(argv) < 2:
        print(json.dumps({"ok": False, "error": "usage: python -m weightpad.fetch REPO PATTERN...",
                          "message": "The download couldn't start. Try again."}))
        return 2
    repo, patterns = argv[0], argv[1:]
    try:
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo, allow_patterns=patterns)
        print(json.dumps({"ok": True, "path": path}), flush=True)
        return 0
    except Exception as ex:  # noqa: BLE001 - reported to the app
        print(json.dumps({"ok": False, "error": f"{type(ex).__name__}: {ex}", "message": friendly_error(ex, repo)}),
              flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
