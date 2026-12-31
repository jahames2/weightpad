# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What an agent app starts on Windows, with WeightPad's own Python: `python.exe agent.py mcp`.

WeightPad.bat doesn't install WeightPad as a package, so Python has to be told where it is. On Linux run.sh does that.
"""
import os
import sys

sys.path[0] = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # instead of this folder

from weightpad.__main__ import main  # noqa: E402

main()
