<img src="packaging/icons/hicolor/128x128/apps/weightpad.png" width="88" align="left" alt="">

# WeightPad

**Change an AI's mind, one number at a time.**
<br clear="left">

**[Try it in your browser](https://jahames2.github.io/weightpad/)**, with nothing to install, or [get the app](#quick-start).

![“Break your first AI” is clicked. The edited model says the capital of France is St. Louis, the original says Paris. After “Repair it”, both say Paris again.](docs/screenshots/break.gif)

Open a small AI model, change its numbers like a spreadsheet, and chat with the result. WeightPad shows the
edited model's answers next to the original's, so you can see for yourself what your changes did.

An AI chat model is a big pile of numbers. In one test with Qwen2.5 0.5B, we set the **smallest 30%** of
the numbers in every table to zero, and it still answered "The capital of France is Paris." With a
**random 10%** set to zero instead, it wrote nonsense. WeightPad is for trying things like that yourself.

- Free and open source, for Linux, Windows and macOS.
- Runs on your own computer, without a graphics card or an account.
- No coding or AI knowledge needed.
- You can undo every edit, and the model's own files are never changed.

## Quick start

**Windows and Mac:** [download the .zip](https://github.com/jahames2/weightpad/archive/refs/heads/main.zip) and
extract it. On a Mac, also install Python from [python.org](https://www.python.org/downloads/). Then double-click **WeightPad.bat** on Windows, or **WeightPad.command** on a Mac.

**Linux:**

```bash
git clone https://github.com/jahames2/weightpad.git
cd weightpad
./run.sh
```

The first start downloads about 350 MB of Python packages, which usually takes a few minutes. If something is
missing on your computer, such as Python, WeightPad tells you what to install.

<details>
<summary>Windows or your Mac warns you about the file?</summary>

Both warn about programs from makers they don't know, and a small free project like this one hasn't paid to be
known. The files are plain text, so you can open them in an editor and read what they do first.

- **Windows:** in the blue window, choose *More info*, then *Run anyway*.
- **Mac:** choose *Done* in the warning, not *Move to Trash*. Then open *System Settings → Privacy & Security*,
  scroll down, choose *Open Anyway* and enter your password. If Terminal asks whether it may use your Downloads
  folder, allow it.

</details>

On a Mac, leave the Terminal window open while you use WeightPad, and press ⌘ wherever this page says Ctrl.

When the window opens, click **Break your first AI**. WeightPad gets a small model (270 MB), scrambles some of its numbers, and asks it
and the original the same question. **Repair it** puts every number back.

To do it yourself:

1. In the **Models** window, click **Download and open** next to a model. Qwen2.5 0.5B is a good first
   choice, and half of the example presets are made for it.
2. Open **Bulk tools** (Ctrl+B) and choose *Delete smallest %*, *Whole model* and 30%.
3. Tick **Compare with original** in the chat and ask: *What is the capital of France?*
4. Press Ctrl+Z to undo, and try *Delete random %* with 10%.

## What you can do

![The WeightPad window: the model's parts on the left, a table of its numbers in the middle, the chat on the right](docs/screenshots/start.png)

**Change numbers.** Click a cell and type, paste a block from a spreadsheet, or select cells and press
Delete. Bulk tools change thousands or millions at once: delete a share of the numbers, add noise,
multiply, or switch off a single attention head. Every edit goes into a list, where you can switch it
off, move it or delete it.

**Chat and compare.** Ask both models the same question with the same random seed and see where the
words differ. You can set the instructions, the temperature and other reply settings.

![The edited and the original model answering the same question side by side](docs/screenshots/chat-compare.png)

**See how sure it was.** Press **How sure** in the chat, and each word is shaded: the stronger the orange, the less
sure the AI was. Point at a word to see what it nearly said. This shows damage that the text hides. Below, both
replies are the same word for word, but the edited model on the left was only 32% sure of "Paris".

<img src="docs/screenshots/how-sure.png" width="575" alt="Two identical replies. The edited model's words have much stronger shades, and a note on “Paris” says 32% sure.">

**See where it got stuck.** Small models sometimes say the same thing over and over, above all after an edit. The chat
colours the repeats and shows how the model gets surer of them round by round. *Try again with one change* writes the
reply again with one other setting and says whether that helped.

<img src="docs/screenshots/stuck.png" width="396" alt="A poem that repeats “A gentle rain, a soothing melody”. A card says: 10 times in a row, 23% sure in round 1, 99% in round 7.">

**Compare two models.** Choose *Compare with another model…* in the View menu, for example the model yours was trained
from. Both answer side by side, and *What changed* shows how far apart their numbers are. Below, the trained model on the
left gives three names and stops. The one it was trained from doesn't know when to stop, and rambles on. The second one can also be a **LoRA**, the small add-on that many training
programs make instead of a whole model.

![A trained model and the one it was trained from, answering the same question. In the middle, a list of what the training changed](docs/screenshots/two-models.png)

**See the whole model.** The middle of the window has five tabs:

| Tab | What it shows |
|---|---|
| **Numbers** | One table of the model, with colours for size and sign |
| **What changed** | Every table that differs from the original or from a second model, and where |
| **Stats** | How the numbers of the open table are spread, in plain words |
| **Map** | The whole model at a glance, one tile per table |
| **Experiments** | Tests that show what the model can take |

![The Map tab: every layer of the model as a row of tiles](docs/screenshots/map.png)

**Run experiments.** *How much can it take?* makes one change stronger step by step and measures when
the model starts to struggle. *Which layers matter most?* skips each layer in turn. In the *Blind taste
test*, you guess which reply came from your edited model. You can save the results as a report.

![The Experiments tab with the results of a test](docs/screenshots/experiments.png)

**Watch the answer form.** A model works in layers, one after the other. This experiment shows what each layer would
have said next, the original beside your edited model, and where the two first part ways. Here, a single number out of
494 million was set to 0. The two models split at layer 3, and "Paris" never appears in the edited one.

<img src="docs/screenshots/answer-form.png" width="420" alt="A ladder of 24 layers after “The capital of France is”. The original ends at “Paris”, the edited model at “to”.">

**See which words mattered.** Did the AI follow your instruction, or ignore it? This experiment leaves out one sentence
at a time and measures how much less likely the same answer becomes. Here, a small model did answer in French, and that
instruction counted most.

<img src="docs/screenshots/words.png" width="595" alt="Instructions with shades. “Always answer in French” has 84%, “The shop closes at six” 73%, “Keep it short” only 1%.">

**See what the model really receives.** A chat model never gets just your words. Its chat format adds markers that say who
is speaking and where the answer starts. This experiment shows the exact text, and what a wrong format does to the answer,
which is a common reason why a good model acts up in an app.

<img src="docs/screenshots/received.png" width="595" alt="The exact text for a question with its markers, and the answer. Below, the same question without the markers gets a longer answer that doesn't stop.">

**Check a model's health.** Some models are broken before anyone has touched them, and some were hardly trained at all.
The *Model health check* looks at every number and tells you, even for a model you haven't opened.

**Ask your own questions.** In *Your own checks* you write questions and what a good reply says, and see at once which
ones the model passes. Here, a single number was set to 0, and the model lost two of three questions that the original
gets right. The list is kept for next time, and you can save it as a file to share.

<img src="docs/screenshots/checks.png" width="595" alt="Three questions with the replies of the edited and the original model. The edited model passes one, the original all three.">

**Blend two models.** A slider mixes the open model with a second one and shows which of your questions each mix wins
and loses. We tried it on real models: [two that both worked made a mix that knew nothing](docs/blend-story/README.md).
You can try blends out, but not save them.

**Keep what you made.**

- A **preset** is a small file with your list of edits. Anyone with the same model can load it and get
  the same numbers. Sixteen examples are included for three of the models
  below, and each says what it did when we measured it (File → Browse presets).
- **Share as a picture…** (in the File menu) paints the answers from before and after your edits, and puts the edits inside
  the file. Try it: save the picture below and drop it on WeightPad. It asks first, and then you have the same broken model.
  Some websites remove the edits from pictures, so you can save them as a preset, too.
- **Save model as…** writes a complete copy of the edited model: one `.gguf` file for LM Studio,
  Ollama, Jan or llama.cpp, or a folder for Python tools.

<img src="docs/screenshots/share.png" width="600" alt="“What is the capital of France?” Before: Paris. After 1 edit to its numbers: St. Louis Cathedral. Below, what was changed.">

WeightPad saves your unfinished edits as you work and brings them back at the next start.

## Requirements

- **Linux, Windows 10 or 11, or a Mac with an Apple chip** (M1 or newer) and macOS 14 or newer.
- **Python 3.11 or newer.** On Windows, WeightPad.bat offers to install it. The Python from the Microsoft Store
  doesn't work for this.
- **Memory:** 8 GB is enough for the smaller models below.
- **Disk:** about 2 GB free for the installation (it uses about 1.4 GB), plus the models.

WeightPad is developed on Linux. The Windows and Mac versions are newer. Every change is tested on Windows
automatically, and on a real Mac with an M2 chip WeightPad set itself up and passed all its tests, but nobody has worked
with it on either for long. If something doesn't work, please [tell us](CONTRIBUTING.md#reporting-a-problem).

These are the recommended models. All have the Apache-2.0 licence and download without an account.

| Model | Download | Memory to run it | With room for big edits |
|---|---|---|---|
| SmolLM2 135M | 270 MB | 1.2 GB | 1.8 GB |
| SmolLM2 360M | 720 MB | 2.2 GB | 3.7 GB |
| Qwen2.5 0.5B | 1.0 GB | 2.6 GB | 4.6 GB |
| TinyLlama 1.1B Chat | 2.2 GB | 5.1 GB | 9.5 GB |
| Qwen2.5 1.5B | 3.1 GB | 6.9 GB | 13.1 GB |
| SmolLM2 1.7B | 3.4 GB | 8.3 GB | 15.1 GB |

The memory figures are estimates. The Models window compares them with your computer and warns you
about models that don't fit.

## Without the window

Two commands test a model in the terminal, for scripts and automatic tests. They only use models that are already on your
computer, and the exit code says whether the model passed.

```bash
./run.sh check Qwen/Qwen2.5-0.5B-Instruct my-checks.json   # ask the questions you saved from “Your own checks”
./run.sh health Qwen/Qwen2.5-0.5B-Instruct                 # look for broken numbers
```

`check` can also compare with a second model or a LoRA (`--against`) or try a preset first (`--preset`). Add `--json` to either for a
result that other programs can read, or `--help` for everything they can do. This is for Linux and macOS.

## App menu entry

```bash
./run.sh --install-desktop   # add WeightPad to your app menu
./run.sh --remove-desktop    # take it out again
```

This is for Linux. It works without admin rights and only affects your own user account. On Windows, WeightPad.bat
asks after the first setup whether you want it in the Start menu.

**To uninstall WeightPad**, remove the menu entry and delete the project folder. On Windows, also delete the folder
`%LOCALAPPDATA%\weightpad`, which holds the Python packages. These stay until you delete them:

- Your presets, in `~/.local/share/weightpad` (Windows: `%APPDATA%\weightpad`, Mac:
  `~/Library/Application Support/weightpad`).
- Downloaded models, in Hugging Face's folder, usually `.cache/huggingface` in your home folder. You can remove
  them in the Models window first.

## Use your own model

In the Models window, open **Add your own** and either:

- drop in a `.gguf` file, for example one from LM Studio or GPT4All;
- drop in a model folder (with `config.json` and `.safetensors` files);
- paste a link to a model on huggingface.co.

Good to know:

- **Choose small models.** WeightPad uses full 32-bit numbers, so a model needs about 4 bytes of memory
  per number, even if its file is compressed. Models under 2 billion numbers ("2B") work best.
- **Models that need a login** can't be downloaded in WeightPad. Download them in your browser and open
  the folder.
- **Saving as `.gguf`** works for Llama- and Qwen2-style models, including all the recommended ones.
  Other models can be saved as a folder. Files are saved in 16 bits, or in 32 bits if you ask for it.
- **Comparing two models** works with the same kinds of models as *Watch the answer form*, when both are built the
  same way and use the same word pieces, such as a model and the one it was trained from. The second one has to be a
  folder or a download with `.safetensors` files. While it answers, WeightPad needs memory for both.
- **LoRAs** are chosen in the same place, by their folder. They have to be made for the model you have open. You can try
  one out and see what it changed, but not save a model with it inside. A few special kinds don't work, and WeightPad says
  so.
- **Switching off heads and neurons** needs a Llama- or Qwen2-style model. The layer test and
  *Watch the answer form* work with
  Llama, Qwen, Mistral, Phi-3 and SmolLM models.
- **A model's licence** also applies to your edited copy. Check it before you share one.

## Let an AI agent help

An AI agent, such as Claude Code or Codex, can work in the open window with you. It can look around the
model, try an edit, measure it and explain what happened. This is off until you switch it on. On Windows it is
new: it passes automatic tests there, but nobody has used it with a real agent app yet.

**What it can do, with your OK**

- Look at the open model: its tables, numbers, statistics and your list of edits
- Try edits, which you can always undo, and measure what they do
- Chat with the edited or the original model, but not see your own chat
- Open a model that is on your computer
- Save a preset or a model, or download a recommended model, after asking you each time

**What it can't do**

- Connect without your OK: it has to ask every time
- Delete models or files, or replace one without asking you
- Open other files, or save outside your presets and models folders
- Change WeightPad's settings or its own permissions
- Run programs or code through WeightPad

While an agent is connected, a banner has buttons to stop it and to undo everything it did. The banner
also has a bypass switch, which lets that one connection save and download without asking. Replacing
files, discarding unsaved edits and undoing your own steps still need your OK.

> **What leaves your computer:** WeightPad itself sends nothing. But most agents use an online AI
> service, and such an agent sends that service whatever it reads in WeightPad: names of models and
> presets, numbers, your edits and the model's replies to it.

**Set it up on Windows**

1. In WeightPad, choose **Tools → Agents…** and turn on **Let agents connect**.
2. Under **Set up an agent app**, choose your app and copy the text it shows. For Claude Code and Codex it is one command
   for PowerShell. If a part is still missing, the window shows the command for that first.
3. Start your agent app again and ask: *Show me around the model in WeightPad.* WeightPad then asks you whether it may
   connect.

The two lists below are for Linux and macOS.

**Set it up with Claude Code**

1. Start WeightPad once with `./run.sh`.
2. Add the plugin. It brings the connection, and guides that teach Claude how to work in WeightPad:

   ```bash
   claude plugin marketplace add jahames2/weightpad && claude plugin install weightpad@weightpad
   ```

3. Start Claude Code and say: *Set up WeightPad.* It finds out what is still missing and helps you with it.
4. Tell it what to do, such as *Show me around this model*, *Which layers matter most?* or *Make it ramble a
   bit*. WeightPad then asks you whether it may connect.

**Set it up with another app, or by hand**

1. Start WeightPad once with `./run.sh`. Then install the extra package, in the project folder:

   ```bash
   .venv/bin/python -m pip install 'mcp>=2.4,<3'
   ```

2. In WeightPad, choose **Tools → Agents…** and turn on **Let agents connect**.
3. Connect your agent app. The **Set up an agent app** tab has the text for each app, ready to copy with
   the right path. For Codex, and Claude Code without the plugin, it is one command:

   ```bash
   codex mcp add weightpad -- /path/to/weightpad/run.sh mcp
   claude mcp add --scope user weightpad -- /path/to/weightpad/run.sh mcp
   ```

   Claude Desktop, Cursor and LM Studio use this text in their settings file:

   ```json
   {
     "mcpServers": {
       "weightpad": {
         "command": "/path/to/weightpad/run.sh",
         "args": ["mcp"]
       }
     }
   }
   ```

4. Keep WeightPad open and ask your agent: *Show me around the model in WeightPad.* WeightPad then asks
   you whether it may connect.

## What editing weights can't do

- **Teach facts.** A fact isn't stored in one place that you could write to.
- **Add skills.** No edit here makes a small model better at maths or at a new language.
- **Replace training.** Fine-tuning is a different process, and WeightPad doesn't do it.
- **Make a model smaller or faster.** Zeros take as much room as other numbers.
- **Change only one thing.** The same numbers do many jobs, so most edits have side effects.

Most edits make a model a little worse, and many break it. That is what makes it a good way to learn
which parts matter. WeightPad has no features for removing a model's safety training.

## Privacy

There is no telemetry, no account and no update check. Your chats stay on your computer, and WeightPad
only keeps them if you save them.

WeightPad goes online only for these:

- **Installing:** the starter (`run.sh` or `WeightPad.bat`) downloads packages from pytorch.org and pypi.org at the first start, and
  again when an update needs different ones or the installation has to be repaired.
- **Models:** it contacts huggingface.co when you check a link or download a model, and when an agent
  downloads one for you. Opening a model that is already on your computer doesn't go online.

Donation and project links open in your browser, and only when you click them. Agents are separate
programs with their own connections (see [the note above](#let-an-ai-agent-help)).

## Support WeightPad

WeightPad is powered by donations. A friendly card says so at every start, and there is a heart button in
the toolbar. No feature is locked, and WeightPad doesn't track whether you give. You can
[donate on Ko-fi](https://ko-fi.com/jahames1).

## More

- [What's new](CHANGELOG.md)
- [Contributing and reporting problems](CONTRIBUTING.md)

<details>
<summary>Installing without run.sh (Linux)</summary>

```bash
python3 -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install .
.venv/bin/weightpad
```

Installing PyTorch first, from its own address, avoids a much larger download for graphics cards that
WeightPad doesn't use.

</details>

<details>
<summary>How undo and compare stay exact</summary>

Edits are stored as a list of small steps, and every random step keeps its seed. WeightPad keeps the
original numbers of each table you change, so it can work out any earlier state again, bit for bit.
Compare puts those originals back while the original model answers, so it doesn't need a second copy of the whole model.
A second model is read from its own files each time it answers, and the open model's numbers come back exactly.
"Deleting" a number sets it to 0, because the tables have a fixed shape.

</details>

## Licence

Copyright © 2026 jahames. WeightPad is free software under the
[GNU Affero General Public License, version 3 or later](LICENSE) (AGPL-3.0-or-later). The icons were
drawn for this project and have the same licence; see [NOTICE](NOTICE).
