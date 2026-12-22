# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Run every test file in a process of its own, a few at a time. Works on Linux, Windows and macOS.

    python tools/run_tests.py [-j 4] [tests/test_one.py ...]

On GitHub it also puts the failures on the run's page, where they can be read without logging in.
"""
import argparse
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES, NOTE_SIZE = 9, 30_000  # GitHub shows ten notes for a step, of a limited length


def run(file: Path) -> tuple[Path, int, str]:
    try:
        p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(file)], cwd=ROOT,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900,
                           env={"OMP_NUM_THREADS": "1", **os.environ})
        code, output = p.returncode, p.stdout
    except subprocess.TimeoutExpired as ex:
        code, output = -1, (ex.stdout or b"") + b"\nIt took more than 15 minutes, so it was stopped."
    output = output.decode("utf-8", "replace").replace("\r\n", "\n")
    print(f"=== {file.name}\n{output}", flush=True)
    return file, code, output


def short(file: Path, code: int, output: str) -> str:
    """What matters of a failing file: where each test failed, and how."""
    lines = [x for x in output.splitlines() if re.match(r"E  |>  |_{3,} |FAILED|ERROR|\S+\.py:\d+: |Fatal|\d+ failed", x)]
    return f"=== {file.name} (exit code {code})\n" + "\n".join(x[:300] for x in lines or output.splitlines()[-40:])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-j", type=int, default=4, help="how many files at a time")
    parser.add_argument("files", nargs="*", type=Path)
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")
    files = args.files or sorted((ROOT / "tests").glob("test_*.py"), key=lambda f: -f.stat().st_size)
    with ThreadPoolExecutor(args.j) as pool:
        results = list(pool.map(run, files))
    bad = [r for r in results if r[1]]
    print(f"\n{len(results) - len(bad)} of {len(results)} test files passed.", *(f"  failed: {f.name}" for f, *_ in bad),
          sep="\n", flush=True)
    if bad and os.environ.get("GITHUB_ACTIONS"):
        text = "\n".join(short(*r) for r in bad)
        for at in range(0, min(len(text), NOTES * NOTE_SIZE), NOTE_SIZE):
            part = text[at:at + NOTE_SIZE].replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
            print(f"::error title=Failing tests::{part}", flush=True)
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
