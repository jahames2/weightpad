# Contributing to WeightPad

Bug reports, ideas and pull requests are all welcome.

## Reporting a problem

Open an issue and tell us:

- what you did, what you expected, and what happened instead;
- your WeightPad version (Help → About WeightPad), your system, and the model you had open;
- the text from **Copy details**, if an error window appeared. It can contain folder names with your user
  name, so check it before you post it.

## Principles

- **Undo is exact.** Every edit can be taken back to the last bit. Random edits carry a seed, and presets
  replay them exactly, so a change must never alter what an old preset does.
- **Plain words.** People with no coding or AI background use WeightPad. Every error says what to do next.
- **No telemetry.** WeightPad only goes online to install itself and for models the user asks for.
- **Nothing locked.** The start card and the heart button are the only places that mention donations.
- **No uncensoring.** Features or presets that remove or bypass a model's safety training ("abliteration",
  "uncensoring") won't be merged. WeightPad is for learning how weights affect a model.

## Setting up

You need Python 3.11 or newer. The commands below are for Linux and macOS.

```bash
./run.sh          # the first run sets up .venv, then starts the app
.venv/bin/python -m pip install -c constraints.txt pytest pytest-qt pyflakes
```

## Running the tests

```bash
.venv/bin/python -m pytest -q                        # everything
.venv/bin/python tools/run_tests.py -j 4             # everything, faster: four files at a time
.venv/bin/python -m pytest -q tests/test_store.py    # one file
.venv/bin/python -m pyflakes weightpad tests tools   # finds misspelt names and leftovers
```

The tests use tiny random models and need no downloads or display. Each test gets its own empty home,
settings and cache folders, and a test that tries to use the network fails. Any file, or any single test,
must pass on its own.

On Linux without a screen, set `QT_QPA_PLATFORM=offscreen`. A bare system also needs the packages listed as `QT_LIBRARIES`
in `.github/workflows/ci.yml`.

Pyflakes always reports some imports as unused or redefined, because it doesn't know about pytest's fixtures
and names that are passed on. Look for anything else.

A bug fix starts with a test that fails without it.

### Agent tests

The part that talks to agent apps needs one extra package. Without it, `tests/test_agent_bridge.py` is
skipped, and the other agent tests still run.

```bash
.venv/bin/python -m pip install 'mcp>=2.4,<3'
.venv/bin/python -m pytest -q tests/test_agent_bridge.py tests/test_agent_server.py \
    tests/test_agent_tools.py tests/test_agent_without_mcp.py
```

The checks on GitHub install this package and run these too.

### Tests with real models

Before larger changes, also run these. They need several gigabytes of memory.

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python tools/smoke_app.py     # needs Qwen2.5 0.5B downloaded
QT_QPA_PLATFORM=offscreen .venv/bin/python tools/check_models.py  # downloads about 420 MB, then removes it
```

### On GitHub

Every pull request runs the tests with Python 3.11 to 3.14 (`.github/workflows/ci.yml`).
Tests on a Mac are separate (`mac.yml`), because GitHub often has no Mac free: a run where no job got a Mac says
nothing about your change. `codemagic.yaml` does the same on a Mac from Codemagic, started by hand.

## Where things are

| Path | What is in it |
|---|---|
| `weightpad/main.py`, `actions.py` | The window, and every command in its menus and toolbar |
| `weightpad/model_store.py`, `edits.py`, `history.py` | The open model, the edits, and exact undo |
| `weightpad/lease.py`, `jobs.py` | One job at a time on a model, and work in the background |
| `weightpad/grid_view.py`, `tensor_panel.py`, `edits_panel.py`, `tools_panel.py` | The table of numbers, both lists on the left, and Bulk tools |
| `weightpad/chat*.py`, `confidence.py`, `loop*.py`, `prompting.py` | The chat, its settings, writing replies, how sure the model was of each word, and where a reply got stuck |
| `weightpad/reference.py`, `lora.py`, `comparison.py` | A second model, or a LoRA, to compare the open one with: reading and checking it, and choosing it |
| `weightpad/diff*.py`, `stats*.py`, `model_map.py` | The What changed, Stats and Map tabs |
| `weightpad/scoring.py`, `sweep*.py`, `importance.py`, `layers_view.py`, `lens*.py`, `influence*.py`, `received*.py`, `blind_*.py`, `health*.py`, `checks*.py`, `blend*.py`, `report.py` | The experiments and the report |
| `weightpad/share*.py`, `picture.py` | A picture of an experiment to post, and the preset hidden inside it |
| `weightpad/models*.py`, `fetch.py`, `saving.py`, `gguf_export.py`, `preset_io.py` | Finding, downloading and saving models, and preset files |
| `weightpad/agent*.py`, `agent_guide/` | The connection for AI agents, its rules, and the guide agents read |
| `weightpad/terminal.py` | `weightpad check` and `weightpad health`, which work without the window |
| `weightpad/theme.py`, `icons.py`, `widgets.py` | Colours, sizes, fonts, icons and shared parts of the interface |
| `weightpad/support.py`, `support_view.py` | The donation links, the start card and the heart button |
| `tests/`, `tools/` | The tests, and scripts for checks with real models, example presets and pictures |
| `docs/index.html`, `recordings.js` | The web page that breaks a model in the browser, and its answers, recorded by `tools/record_browser_page.py` |
| `docs/blend-story/` | What happened when we blended real models. `tools/blend_story.py` measures it and `tools/make_blend_clip.py` records the clip |

## How it is built

- The parts that calculate don't use Qt, so they work without a window: `model_store`, `edits`, `history`, `diff`, `stats`,
  `scoring`, `sweep`, `importance`, `lens`, `influence`, `received`, `confidence`, `loops`, `health`, `checks`, `blend`, `terminal`, `reference`,
  `lora`, `prompting`, `models`, `saving`, `gguf_export`, `preset_io`, `share`, `picture` and `agent_tools`. Please
  keep it that way.
- `ModelStore.trial()` tries edits and puts everything back. `original_weights()` swaps the original numbers in,
  `second_weights()` does the same with a second model's, and `compared_weights()` picks the right one.
- What compares two models takes both names from `names_of()`, and its page sets `COMPARES`. Undo, the marks on changed
  cells, the strength test and the agents always mean the open model's own original.
- Whoever uses the model holds a lease (`lease.py`). Long work runs as a `Job` (`jobs.py`), never on the UI thread.
- Code that hooks into layers works only where `scoring.is_plain(model)` is true.
- A new experiment is a module that calculates, a page built on `experiment_page.py`, a card and a page in
  `experiments_view.py`, a command in `actions.py`, a part in `report.py`, and tests. `lens.py` and `lens_view.py` are the best
  example.

## Style

- Match the code around you: lines up to 120 characters, and short comments that say why.
- Colours, sizes and fonts come from `weightpad/theme.py`. Don't hard-code them in widgets.
- New Python files start with the two-line licence header used everywhere else.

## Dependencies

- `requirements.txt` is the only list of what the app needs; `pyproject.toml` reads it.
- `constraints.txt` pins the exact versions that were tested, and `run.sh` installs those. After trying newer
  ones, run the tests and update the pins (`.venv/bin/python -m pip list` shows the versions).
- A weekly run on GitHub ignores the pins, so a library release that breaks WeightPad shows up there.
- Please discuss a new dependency in an issue first.

## Releases

The README, the changelog and the version change only in a release. The version is in `weightpad/__init__.py`,
`plugins/weightpad/.claude-plugin/plugin.json` and `.github/ISSUE_TEMPLATE/bug_report.yml`. `tools/screenshots.py` makes
the README's pictures. The README's download link points at `main`, so what is merged there reaches people at once.

## Licence

By contributing, you agree that your contribution is licensed under the GNU Affero General Public License,
version 3 or later, like the rest of WeightPad.
