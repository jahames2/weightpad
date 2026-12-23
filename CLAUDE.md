# WeightPad

A desktop app (Python 3.11+, PySide6, torch on the CPU, transformers) that opens a small language model, lets people
edit its numbers and compares the result with the original. `CONTRIBUTING.md` has the map of files ("Where things
are"), the style and the full test instructions. Read only the files the task needs.

## Rules that never bend

- Undo is exact to the last bit. A change must never alter what an old preset does.
- Plain words in everything a user sees. Every error says what to do next.
- No telemetry, no new network requests, no new dependency without asking.
- Nothing that removes or bypasses a model's safety training.
- The README, `CHANGELOG.md` and the version change only in a release.

## How it is built

- The engine has no Qt: `model_store`, `edits`, `history`, `diff`, `stats`, `scoring`, `sweep`, `importance`, `lens`,
  `influence`, `confidence`, `health`, `checks`, `blend`, `terminal`, `reference`, `prompting`, `models`, `saving`,
  `gguf_export`, `preset_io`, `agent_tools`. Keep it that way.
- `ModelStore.trial()` tries edits and puts everything back. `original_weights()` swaps the original numbers in.
  `second_weights()` does the same with a second model's (`reference.py`), and `compared_weights()` picks the right one.
- What compares two models takes both names from `names_of()`, and its page sets `COMPARES`. Undo, the marks on changed
  cells, the strength test and the agents always mean the open model's own original.
- Whoever uses the model holds a lease (`lease.py`). Long work runs as a `Job` (`jobs.py`), never on the UI thread.
- Code that hooks into layers works only where `scoring.is_plain(model)` is true.
- A new experiment is an engine module plus a page built on `experiment_page.py`, a card and a page in
  `experiments_view.py`, a command in `actions.py`, a part in `report.py`, and tests. `lens.py` and `lens_view.py` are
  the best example.
- Colours, sizes and fonts come from `theme.py`, icons from `icons.py`.

## Testing

- While working, run only the related file: `python -m pytest -q tests/test_lens.py`. Once at the end:
  `python tools/run_tests.py -j 4`.
- Without a screen, set `QT_QPA_PLATFORM=offscreen`. On a bare Linux machine Qt also needs the packages listed as
  `QT_LIBRARIES` in `.github/workflows/ci.yml`.
- In a Claude cloud thread, `tests/test_run_sh.py` fails with or without your change; GitHub runs it properly.
- `tools/smoke_app.py` and `tools/screenshots.py` use real models. If a download stops, set `HF_HUB_DISABLE_XET=1`.
- GitHub often has no Mac free. A Mac check that never started says nothing about your change.

## Releasing

Set the version in `weightpad/__init__.py`, `plugins/weightpad/.claude-plugin/plugin.json` and the placeholder in
`.github/ISSUE_TEMPLATE/bug_report.yml`, start a section in `CHANGELOG.md`, update the README and its pictures, and run
all tests. The README's download link points at `main`, so what is merged there reaches people at once.
