# Changelog

All notable changes to WeightPad. Dates are YYYY-MM-DD.

## 0.7.0 — 2026-12-31

- **“Share as a picture”.** One picture shows the answers from before and after your edits, with the edits inside the file.
  Whoever drops it on WeightPad gets the same edits and the same answer, after a question. Some websites remove the hidden
  part, so you can save a preset file as well. Your chat and its instructions stay out of the picture.
- **“Where it got stuck” in the chat.** When a reply says the same thing over and over, the repeats are coloured, and a card
  shows how sure the model was in each round. *Try again with one change* writes the reply again with one other setting
  and says whether that helped. You can bring the old reply back.
- **“What the model really receives”, a new experiment.** See the exact text behind a chat, with the markers and
  instructions that the model's format adds, and what four wrong formats do to the answer. A button on each reply shows
  the text it was written from.
- **Compare with a LoRA**, the small add-on that many training programs make instead of a whole model. The chat, What
  changed, the Map, the experiments, the report and `./run.sh check --against` all work with it, and “Blend two models”
  sets its strength. A LoRA can be tried out, but not saved into a model.
- **AI agents can connect on Windows**, as on Linux and macOS. It is off until you switch it on, WeightPad asks before
  an agent connects, and other accounts on the computer are kept out. *Tools → Agents…* shows the command for your app.
  Nobody has tried it with a real agent app on Windows yet, so please tell us how it goes.
- Opening a LoRA as if it were a model now explains what it is, and a downloaded one is no longer listed as an interrupted
  download.

## 0.6.0 — 2026-12-24

- **“Your own checks”, a new experiment.** Write questions and what a good reply says, and see which ones the model
  passes. An edited model is asked beside its original, or beside a second model, so you see what got better and what
  broke. You can save the questions as a file and share them.
- **“Blend two models”, a new experiment.** Move a slider between the open model and a second one, and see which of your
  questions each mix wins and loses. Blends can be tried out, but not saved. We tried it on real models, and
  [one mix knew nothing](docs/blend-story/README.md).
- **Two commands for the terminal.** `./run.sh check` asks a model your questions, and `./run.sh health` looks for broken
  numbers. Both work without the window and can write their result as JSON for other programs.
- **[Break an AI in your browser](https://jahames2.github.io/weightpad/).** A web page with real recorded answers, for
  trying the idea without installing anything.
- **WeightPad has now run on a real Mac**, with an M2 chip. It set itself up from nothing, and all its tests passed.
- The tabs above the table could overlap when the window went from narrow to wide at once.

## 0.5.0 — 2026-12-23

- **Compare two models.** Choose *Compare with another model…* in the View menu, for example the model yours was trained
  from. Both answer side by side in the chat, and What changed, the Map, three experiments and the report show how they
  differ. The second model is only read, never changed. It needs the same size and the same word pieces as the open
  one, as a folder with `.safetensors` files, and enough free memory for both.
- **“Which words mattered?”, a new experiment.** See which sentences or words of your instructions and your question the
  answer depended on. It shows whether the AI followed an instruction or ignored it.
- **“Model health check”, a new experiment.** It looks at every number of a model for signs that it is broken. If you
  also choose the model it was trained from, it shows how much the training changed each layer. It can check a model that
  you haven't opened.
- Opening a model that is already broken now says so. Before, the chat blamed edits you never made.
- Stop, pressed just before a new reply began, could still write a piece of a word. Now it writes nothing.
- WeightPad still hasn't run on a real Mac.

## 0.4.0 — 2026-12-22

- **“How sure” in the chat.** Press it and every word is shaded by how sure the AI was of it. Point at a word to see what
  the AI nearly said. This shows damage that the text itself hides. It also works on replies that are already there, and
  next to the original.
- **“Watch the answer form”, a new experiment.** Type a text and see every layer's best guess for the next word: the
  original model beside your edited one, with a line where they first part ways. The result is also in the report. It
  works with Llama, Qwen, Mistral, Phi-3 and SmolLM models.
- After you stopped “Break your first AI”, it could still show a result with an old or cut-off answer. Now it shows none.
- On a Mac, starting WeightPad twice during its first setup could damage the installation. The second window now
  asks you to wait, as on Linux. WeightPad still hasn't run on a real Mac.

## 0.3.0 — 2026-12-22

- **WeightPad runs on Windows.** Double-click `WeightPad.bat`: it sets everything up the first time, offers to
  install Python if there is none, and can add WeightPad to the Start menu.
- **A first version for Macs with an Apple chip.** Double-click `WeightPad.command`. It hasn't run on a real Mac
  yet, so please tell us how it goes.
- **“Break your first AI.”** The first start now offers to scramble some of a small AI's numbers, show its new
  answer next to the old one, and repair it again. It is also in the Help menu.
- A look of its own: a new icon, orange and blue as WeightPad's colours, and purple only for what you changed.
- When there was no room left for a `.gguf` file, Windows named the wrong reason and kept the half-written file.
- Reports leave out Windows folder names too, so your user name doesn't end up in them.
- The donate button opens WeightPad's page on Ko-fi.
- Windows is new and only tested automatically so far. AI agents can't connect on Windows yet.

## 0.2.1 — 2026-12-22

- A plugin for Claude Code: open a model, then tell Claude what to do with it. It finds WeightPad by itself,
  teaches Claude how to run careful experiments, and helps with what is missing. See
  [the README](README.md#let-an-ai-agent-help).
- An agent app that starts WeightPad's connection before WeightPad is set up no longer begins a large download
  without a word. It is told what to do instead.
- If a system library is missing, WeightPad names the package to install. This now covers every library its
  window needs.
- Replies side by side have enough room with wider fonts, such as Ubuntu's.

## 0.2.0 — 2026-12-22

### Your work is safer
These problems in 0.1.0 could lose or change work. All are fixed:

- Closing the window threw away your edits without asking. WeightPad now saves them as you work and brings
  them back at the next start.
- Loading a preset and *Revert all edits* couldn't be undone. Each is now one step that Undo takes back.
  Opening a preset for another model also discarded your edits without saying so; now it asks first.
- Saving a model as a folder replaced everything in a folder with that name, including files that had
  nothing to do with the model. WeightPad now refuses if it finds anything else in there, and keeps the
  old copy until the new one is in place.
- Closing the window during a long save could cut it off. The window now waits until the save is done.
- Chatting with Compare on while a model was being saved could put original numbers into the saved copy.
  Only one job at a time can use the model now.
- Opening a cell and pressing Enter rounded its number to two decimals. The editor now shows and keeps the
  exact number.
- Deleting or multiplying a whole layer while a search was active also changed the tables that the search
  had hidden. Now only the tables you can see change.
- Numbers above 65,504 became infinity in a 16-bit `.gguf` file. Those tables are now saved in 32 bits.
- A model with missing files could open with random numbers in their place. It is now refused, and the
  Models window offers to finish the download.
- An edit or preset that failed half-way could leave some numbers changed. Now either all of it is applied or
  nothing is.

- Running out of memory during an edit could leave wrong numbers behind. They are now put back, and if even that
  needs more memory, WeightPad says so, offers to restore them and won't save the model until they are right.
- A `.gguf` file saved by WeightPad contained the original model's location on your computer. Now it only has
  its name.

### New: see what you did
- Five tabs: Numbers, What changed, Stats, Map and Experiments.
- Experiments: *How much can it take?*, *Which layers matter most?* and a *Blind taste test*.
- A report with your edits, what they changed and your results, as a web page or Markdown file. The chat is
  only included if you tick it.

### Presets
- Sixteen example presets for three small models, up from four. Each says what it did when it was measured.
- *Browse presets* shows examples and your own presets in one window, with a search.

### Editing
- Type straight into a cell, and copy and paste blocks of numbers to and from a spreadsheet.
- Go to a cell, or to a word in the token table, with Ctrl+G. Jump between changed numbers with F8.
- In the edits list you can switch edits off, move them and delete them.
- Tables have readable names, such as "Attention output", and filters. The original names still work in the
  search and are shown when you point at a table.
- Ctrl+K finds any command, table, model or preset.

### Chat
- Set instructions for the model, and more reply settings: top-p, top-k, min-p, repetition penalty and a new
  seed for every reply.
- Write a reply again, edit an earlier message, and save the chat as a file.
- Compare marks the words that differ. If you switch it on later, the original model first answers the
  messages it missed, so both have had the same conversation.
- If you stop a rewritten reply, you can bring the old messages back.
- A saved `.gguf` file keeps the model's recommended reply settings, so it answers the same when you open it again.
- An error keeps the text written so far. Models without a chat format can chat too.

### AI agents
- An AI agent such as Claude Code or Codex can work in the open window with you. This is off until you switch
  it on, needs a small extra package, and asks before an agent connects, saves or downloads. See
  [the README](README.md#let-an-ai-agent-help).

### Faster
Measured on a test model with 49 million numbers:

- Undoing a prune of the whole model: 0.77 s before, 0.03 s now. Applying it: 0.92 s before, 0.52 s now.

And in the window:

- Repainting the table of numbers: 228 ms before, 13 ms now.
- Drawing a reply of 2,000 tokens: 57 s of the window's time before, 2.1 s now.

### Installing
- `run.sh` repairs an installation that was interrupted, moved or made by an older Python, and installs the
  exact library versions WeightPad was tested with.
- `./run.sh --install-desktop` adds WeightPad to your app menu.
- If a system library is missing, WeightPad names the package to install.

### Changed
- WeightPad is now powered by donations, and a card says so at every start. Version 0.1.0 promised no pop-ups
  or reminders; that promise no longer holds. Every feature is still free, and nothing is tracked.
- Replies start from the model's own recommended settings. Older presets keep the top-p they were made with.
- Models with only the older `.bin` weight files are refused, because that format can contain hidden code.
- The minimum library versions are higher: torch 2.6, transformers 5.27, accelerate 1.1, huggingface_hub 1.0,
  gguf 0.19 and numpy 1.26. `run.sh` takes care of this. PySide6 is replaced by the smaller
  PySide6-Essentials.
- Presets from 0.1.0 still open and give exactly the same numbers.

### Removed
- Python 3.10 is no longer supported, because the libraries WeightPad needs have dropped it. Use 3.11 or newer.

## 0.1.0 — 2026-12-14

First version.

### Models
- Models window: six recommended small models with download size and a memory check for
  this computer, one-click download with progress and Cancel, a list of models already on the
  computer (including LM Studio and GPT4All files) with disk use, and Remove.
- Open a `.gguf` file, a model folder, or a huggingface.co link; drag and drop onto the window.
- Save model as a single `.gguf` file (LM Studio, Ollama, Jan, llama.cpp) or a Hugging Face
  folder, with instructions for each app.
- Close model frees its memory. Opening a model that may not fit asks first.

### Editing and chat
- Spreadsheet-style view of every tensor with heatmap, edited-cell markers and selection stats.
- Delete, type, multiply and restore cells; right-click whole tensors or layers.
- Bulk tools: delete a random or smallest share, add noise, multiply, set a value, knock out
  attention heads or MLP neurons, with a live preview.
- Chat with the edited model, optionally side by side with the original, same seed.
- Undo/redo, presets (small JSON files) and four example presets.

### Interface
- Dark and light themes, original icon set, welcome tour, keyboard shortcuts, friendly errors.
- Optional "Support" link (no pop-ups or reminders).
