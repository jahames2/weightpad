#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
#
# For a Mac: double-click this file to start WeightPad. The first time, it sets WeightPad up.
# run.sh is given to Bash to read, because macOS can refuse to start a second downloaded program.
exec /bin/bash "$(dirname -- "$0")/run.sh" "$@"
