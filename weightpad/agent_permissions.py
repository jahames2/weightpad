# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What a connected agent may do, and which changes were its own. No windows here, only the rules.

Everything an agent says about itself is untrusted text, so its name is cleaned before anyone sees it.
Bypass is a plain attribute that only the switch in the banner sets: no message from an agent leads to it.
"""
from __future__ import annotations

import math
import os
import re
import time
import unicodedata
from pathlib import Path

from .system import WINDOWS

NAME_LENGTH = 40
UNNAMED = "unnamed agent"
FILE_NAME_LENGTH = 80


def clean_text(text, limit: int) -> str:
    """Untrusted text as one short line: nothing invisible, nothing that changes the reading direction."""
    if not isinstance(text, str):
        return ""
    kept, marks = [], 0
    for ch in unicodedata.normalize("NFC", text[:limit * 20]):
        kind = unicodedata.category(ch)
        marks = marks + 1 if kind in ("Mn", "Me") else 0
        if kind[0] == "Z" or ch in "\t\r\n\v\f":
            kept.append(" ")
        elif kind[0] != "C" and marks < 3:  # stacked accents could cover the lines above
            kept.append(ch)
    line = " ".join("".join(kept).split())
    return line if len(line) <= limit else line[:limit - 1].rstrip() + "…"


def clean_name(name) -> str:
    """What an agent calls itself, safe to show between “ and ”: it can't close the quotes and go on."""
    text = clean_text(name, NAME_LENGTH)
    for quote in "“”„‟\"«»‹›":
        text = text.replace(quote, "'")
    return text if any(ch.isalnum() for ch in text) else UNNAMED


def file_name_problem(name: str) -> str | None:
    """Why an agent can't use this name for a file, or None. It must be a bare name, never a path."""
    if not name or name != name.strip() or len(name) > FILE_NAME_LENGTH or len(name.encode("utf-8", "replace")) > 200:
        return f"The name must have 1 to {FILE_NAME_LENGTH} characters, without spaces at the start or end."
    if name[0] in ".-" or name.endswith(".") or not all(ch.isalnum() or ch in " ._+-" for ch in name):
        return ("A name can only have letters, digits, spaces and . _ + - in it, and can't start with a dot or a dash. "
                "It is a name, not a path: WeightPad chooses the folder.")
    return None


def scrub(text: str) -> str:
    """Leave the user's home folder, and so often their real name, out of what an agent gets to read."""
    home = str(Path.home())
    for folder in {home, os.path.realpath(home)}:
        if len(folder) > 1 and WINDOWS:  # there / and \\ mean the same, and so do small and capital letters
            parts = map(re.escape, re.split(r"[\\/]+", folder))
            text = re.sub(r"[\\/]+".join(parts), "~", text, flags=re.IGNORECASE)
        elif len(folder) > 1:
            text = text.replace(folder, "~")
    return text


def file_text(text, limit: int) -> str:
    """Text that may come from a file, for an agent to read: one clean line without the user's home folder."""
    if not isinstance(text, str):
        return ""
    # cleaned before it is scrubbed, or an invisible character could hide the folder; and before that too,
    # so that shortening can't leave a part of it
    return clean_text(scrub(clean_text(scrub(text[:limit * 20]), limit * 20)), limit)


class Cooldown:
    """After a refusal, how long the next request is turned away without bothering the user."""

    FIRST, LONGEST, WITHDRAWN = 30.0, 900.0, 5.0

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.reset()

    def reset(self) -> None:
        self._until, self._next = 0.0, self.FIRST

    def refused(self) -> None:
        self._until = self._clock() + self._next
        self._next = min(self._next * 2, self.LONGEST)

    def withdrawn(self) -> None:
        """The agent went away before the user answered."""
        self._until = max(self._until, self._clock() + self.WITHDRAWN)

    @property
    def seconds_left(self) -> int:
        return max(0, math.ceil(self._until - self._clock()))


class Permissions:
    """One connection's rights. A new connection always starts with none."""

    def __init__(self):
        self.allowed = False
        self.bypass = False  # only AgentServer.set_bypass() changes this, and only the banner's switch calls that
        self._refused: dict[str, Cooldown] = {}

    def must_ask(self, always: bool) -> bool:
        return always or not self.bypass

    def wait(self, kind: str) -> int:
        """Seconds until this kind of question may be put to the user again."""
        return self._refused[kind].seconds_left if kind in self._refused else 0

    def answered(self, kind: str, yes: bool) -> None:
        if yes:
            self._refused.pop(kind, None)
        else:
            self._refused.setdefault(kind, Cooldown()).refused()


# --------------------------------------------------------------- whose change is it?
BEFORE, AGENT, EARLIER, USER = "before", "agent", "earlier", "user"
AGENTS = AGENT, EARLIER  # EARLIER: made by an agent too, but over a connection that has ended


def _same_edit(a, b) -> bool:
    """The same edit, whether or not one of them is switched off."""
    from .history import entry_text  # imports torch, which the bridge must not

    a, b = ({k: v for k, v in e.edit.items() if k != "off"} for e in (a, b))
    return entry_text(a) == entry_text(b)


class Changes:
    """Knows which edits in the list came from the agent, so that exactly those can be taken back.

    The store keeps the same Entry and Step objects through undo and redo, so an edit is recognised by
    being the very same object. It only reads the store; whoever undoes something goes through set_edits().

    One of these lasts as long as the window. An agent that connects again finds its earlier edits still its own.
    """

    def __init__(self, store):
        self.store = store
        self._working = False  # between begin() and end(), when what changes is the agent's doing
        self._start()

    def _start(self) -> None:
        self._model = self.store.model
        self._before: list | None = None  # the edits when the agent first changed something
        self._rows: list[tuple] = []      # (entry, owner), as the list was when last looked at
        self._owners: dict[int, tuple] = {}  # id(entry) -> (entry, owner); holding the entry keeps its id its own
        self._lost: list = []             # the user's later edits that something the agent did took out of the list
        self._taken: list = []            # all the user's edits that it took out while they were saved nowhere
        self._steps: list = []            # the undo steps that are the agent's
        self._separable = True

    def _now(self) -> list:
        return self.store._entries

    def _user_edited(self) -> None:
        """Work out what the user did to the list since the agent's last change.

        Not while the model is in use: the list may be the agent's half-way, or one that is only being tried out.
        """
        if self._working or self.store.busy_reason:
            return
        if self.store.model is not self._model:
            self._start()  # another model: nothing of the old edits is left
        if self._before is None:
            return
        now, keep = self._now(), 0
        while keep < min(len(now), len(self._rows)) and now[keep] is self._rows[keep][0]:
            keep += 1
        if keep == len(now) == len(self._rows):
            return
        gone, rows = self._rows[keep:], self._rows[:keep]
        for entry in now[keep:]:
            known = self._owners.get(id(entry))
            if known is None:  # switching an edit off or on makes a new one of it
                known = next((row for row in gone if _same_edit(row[0], entry)), None)
                if known and known[1] == BEFORE:
                    self._separable = False
            owner = known[1] if known else USER
            if known in gone:
                gone.remove(known)
            self._lost = [e for e in self._lost if e is not entry]
            self._taken = [e for e in self._taken if e is not entry]
            self._owners[id(entry)] = (entry, owner)
            rows.append((entry, owner))
        if any(owner == BEFORE for _entry, owner in gone):
            self._separable = False  # the user also changed what was there before the agent
        self._rows = rows

    # ------------------------------------------------------------ around the agent's own changes
    def new_connection(self) -> None:
        """What agents did so far was over an earlier connection."""
        self._user_edited()

        def older(rows):
            return ((entry, EARLIER if owner == AGENT else owner) for entry, owner in rows)

        self._rows = list(older(self._rows))
        self._owners = {id(row[0]): row for row in older(self._owners.values())}

    def begin(self, at_risk: bool = True) -> None:
        """`at_risk`: the list has edits that no preset holds."""
        self._user_edited()
        self._working, self._at_risk = True, at_risk
        # with nothing of an agent's left, the list as it is now is what there is to go back to
        self._first = self._before is None or self._plan()[0] == "nothing"
        self._older = self._before, self._rows, self._owners, self._lost, self._separable
        if self._first:
            self._start_from_here()
        self._known_steps = [*self.store._undo_stack, *self.store.redo_stack]

    def end(self) -> bool:
        """Call after the agent's work, whatever came of it. True if the edit list is different now."""
        self._working = False
        now, old = self._now(), self._rows
        changed = len(now) != len(old) or any(a is not b[0] for a, b in zip(now, old))
        if not changed:
            self._before, self._rows, self._owners, self._lost, self._separable = self._older
            return False
        here = {id(entry) for entry in now}
        if self._at_risk:
            self._taken += [entry for entry, owner in old if owner not in AGENTS and id(entry) not in here]
        self._taken = [entry for entry in self._taken if id(entry) not in here]
        self._lost += [entry for entry, owner in old if owner == USER and id(entry) not in here]
        self._lost = [entry for entry in self._lost if id(entry) not in here]
        for entry in now:
            self._owners.setdefault(id(entry), (entry, AGENT))
        self._rows = [self._owners[id(entry)] for entry in now]
        stack = self.store._undo_stack  # undo and redo only move steps about; anything else makes a new one
        if stack and not any(stack[-1] is step for step in self._known_steps):
            self._steps.append(stack[-1])
        return True

    def taken_back(self) -> None:
        """The edits of plan() are in place now. If the user undoes that, the agent's edits are known again."""
        self._start_from_here()

    def _start_from_here(self) -> None:
        # what was there before an earlier starting point is the user's own if it comes back
        self._owners = {key: (entry, USER if owner == BEFORE else owner)
                        for key, (entry, owner) in self._owners.items()}
        self._before = list(self._now())
        self._rows = [(entry, BEFORE) for entry in self._before]
        self._owners.update((id(entry), (entry, BEFORE)) for entry in self._before)
        self._lost, self._separable = [], True

    def owns_undo(self) -> bool:
        return self._owns(self.store._undo_stack)

    def owns_redo(self) -> bool:
        return self._owns(self.store.redo_stack)

    def _owns(self, stack) -> bool:
        return bool(stack) and any(step is stack[-1] for step in self._steps)

    # ------------------------------------------------------------------- taking it all back
    def count(self) -> int:
        """How many of the agent's edits are in the list now."""
        self._user_edited()
        return sum(owner in AGENTS for _entry, owner in self._rows) if self._before is not None else 0

    def earlier(self) -> int:
        """How many of them were made over an earlier connection."""
        self._user_edited()
        return sum(owner == EARLIER for _entry, owner in self._rows) if self._before is not None else 0

    def taken(self) -> int:
        """How many edits of the user's the agent took out of the list, so that only Undo can bring them back."""
        self._user_edited()
        return len(self._taken)

    def plan(self) -> tuple[str, list[dict]]:
        """How to undo everything the agent did: what kind of undo it is, and the edits to go back to.

        "nothing": there is nothing of the agent's to undo. "exact": back to precisely how things were.
        "keep": the user edited too; their later edits stay. "mixed": they also changed the older
        edits, so there is no list that is surely what they want.
        """
        self._user_edited()
        return self._plan()

    def _plan(self) -> tuple[str, list[dict]]:
        if self._before is None:
            return "nothing", []
        now, here = self._now(), {id(entry) for entry in self._now()}
        theirs = [*self._lost, *(entry for entry, owner in self._rows if owner == USER)]
        agents = any(owner in AGENTS for _entry, owner in self._rows)
        target = [*self._before, *theirs]
        if not agents and not self._lost and (not self._separable or all(id(entry) in here for entry in self._before)):
            return "nothing", []
        if not self._separable:
            return "mixed", []
        if len(target) == len(now) and all(a is b for a, b in zip(target, now)):
            return "nothing", []
        return "keep" if theirs else "exact", [entry.edit for entry in target]
