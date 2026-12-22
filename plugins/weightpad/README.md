# WeightPad plugin for Claude Code

Open a small AI model in [WeightPad](https://github.com/jahames2/weightpad), then tell Claude what to do with it:
*"show me around this model"*, *"make it ramble a bit"*, *"which layers matter most?"*, *"undo that"*. You see every
step in the WeightPad window.

## Install

In Claude Code:

```text
/plugin marketplace add jahames2/weightpad
/plugin install weightpad@weightpad
```

Then ask Claude to *set up WeightPad*. It checks what is still missing and helps with that step.

## What is in it

- The connection to WeightPad. A small script finds WeightPad on your computer and starts its own `weightpad mcp`.
- `/weightpad:edit-model`: how to run careful experiments, and what editing can't do.
- `/weightpad:setup`: finds out what is missing and helps you fix it.

## You stay in charge

Agent access is off until you turn it on in WeightPad, and WeightPad asks you every time Claude wants to connect. You can
stop it, or undo everything it did, with one click. Claude can't delete models or files through WeightPad.

WeightPad itself sends nothing, but Claude is an online service: it receives whatever it reads in WeightPad, such as
names of models, numbers, your edits and the model's replies to it.
