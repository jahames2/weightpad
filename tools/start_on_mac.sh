#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
#
# For the test Macs (mac.yml and codemagic.yaml): sets WeightPad up from nothing with WeightPad.command, in a folder
# with spaces, and checks that it stays open. Leaves start.log and mac.png, a picture of the screen, in a folder.
#
#     tools/start_on_mac.sh RESULTS_FOLDER
set -eu -o pipefail

mkdir -p "$1"
results=$(cd -- "$1" && pwd)
log=$results/start.log
cd -- "$(dirname -- "$0")/.."
folder="$(mktemp -d)/a folder with spaces"
mkdir -p "$folder"
git archive HEAD | tar -xf - -C "$folder"
cd -- "$folder"

{ sw_vers; uname -m; python3 --version; } >"$log" 2>&1 || true
./WeightPad.command >>"$log" 2>&1 &
started=$!
for _ in $(seq 1 900); do
  sleep 1
  if grep -q "WeightPad is ready" "$log" || ! kill -0 "$started" 2>/dev/null; then break; fi
done
sleep 40  # long enough to open the window, or to crash
screencapture -x "$results/mac.png" || true
cat "$log"
if ! grep -q "WeightPad is ready" "$log" || ! kill "$started"; then
  echo "::error::It didn't start or didn't stay open.%0A$(tail -n 40 "$log" | awk '{printf "%s%%0A", $0}')"
  exit 1
fi
echo "WeightPad started and stayed open." | tee -a "$log"
