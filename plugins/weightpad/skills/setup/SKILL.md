---
name: setup
description: Get WeightPad connected to Claude. Use when the user wants to install or set up WeightPad, when the WeightPad tools are missing or its MCP server failed, or when a tool says that WeightPad can't be reached.
---

# Connecting WeightPad

On Windows, go to *On Windows* below first. On Linux and a Mac, find out what is missing, then help with that step only. This check changes nothing:

```bash
sh "${CLAUDE_PLUGIN_ROOT}/scripts/weightpad-mcp" --check
```

| It says | What to do |
| :- | :- |
| Everything is ready | If you have the WeightPad tools, call `status`. If not, reconnect (below). |
| WeightPad wasn't found | If the user has it, ask them to open it once: that is how the plugin learns where it is. If not, see *Installing* below. |
| WeightPad isn't set up yet | Ask the user to run the command it names, once, in their own terminal. |
| Agent support isn't installed | Show the user the command it gives, say that it adds a small package to WeightPad's own folder, and run it if they agree. Then reconnect. |
| WeightPad can't be reached | Ask the user to open WeightPad, choose **Tools → Agents…** and turn on **Let agents connect**. No need to reconnect: just try again. |

**Reconnect:** ask the user to type `/mcp`, choose the WeightPad server and reconnect it. You can't do that for them.

## Installing

WeightPad needs Python 3.11 or newer, on Linux or a Mac with an Apple chip. It downloads about 350 MB and uses about 1.4 GB of disk space, all in its own folder. Ask before you install it, and ask where it should go. Then:

```bash
git clone https://github.com/jahames2/weightpad.git
cd weightpad
./run.sh --install-desktop
```

On a Mac, leave out `--install-desktop`: the user starts WeightPad by double-clicking `WeightPad.command` in that folder. On Linux they start it from their app menu. In it they pick a model to download, and turn on **Tools → Agents… → Let agents connect**. Run the check again to see what is left.

## On Windows

This plugin's own connection is a shell script, which Windows can't start, so WeightPad is added to Claude Code directly:

1. If the user doesn't have WeightPad yet, they download it from https://github.com/jahames2/weightpad and open `WeightPad.bat`. It needs about 2 GB of disk space.
2. They open **Tools → Agents…** in WeightPad and turn on **Let agents connect**.
3. In the same window, under **Set up**, they choose Claude Code. It shows one command to run in PowerShell, and first another one if a part is still missing.
4. They start Claude Code again.

## Leave to the user

- Turning on agent access, and answering WeightPad's questions, are the user's to do. Never click those for them or change WeightPad's settings files.
- Don't use `sudo`. If a system package is missing, WeightPad names the command, and the user runs it.
