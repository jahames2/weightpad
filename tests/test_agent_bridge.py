# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""`weightpad mcp`: what an agent app sees, in memory and through the real program."""
import asyncio
import json
import os
import subprocess
import sys
import threading

import pytest
from agent_helpers import *  # noqa: F403
from window_helpers import *  # noqa: F403

from weightpad import agent_bridge

mcp = pytest.importorskip("mcp")
from mcp import Client, types  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

from weightpad.agent_tools import GUIDE, TOOLS  # noqa: E402

UP = "model.layers.0.mlp.up_proj.weight"
SCALE = {"op": "scale", "targets": [UP], "factor": 0.5}


class FakeWindow:
    def __init__(self):
        self.calls = []

    async def call(self, agent, tool, args, progress):
        self.calls.append((agent, tool, args))
        await progress(1, 2, "half")
        await progress(1, 2, "still half")
        if tool == "undo":
            raise agent_bridge.WindowError("Ask the user.")
        return {"tool": tool, "name": "é“x”"}


def in_memory(work):
    window = FakeWindow()

    async def run():
        info = types.Implementation(name="tester", version="1")
        async with Client(agent_bridge.make_server(window), client_info=info) as c:
            return await work(c)

    return window, asyncio.run(run())


def text(result):
    return result.content[0].text


# ------------------------------------------------------------------------------ in memory
def test_tools_are_listed_with_their_marks():
    _w, listed = in_memory(lambda c: c.list_tools())
    assert [t.name for t in listed.tools] == list(TOOLS)
    for t in listed.tools:
        assert t.annotations.read_only_hint is TOOLS[t.name].read_only
        assert t.annotations.destructive_hint is TOOLS[t.name].destructive
        assert t.input_schema == TOOLS[t.name].schema
    assert "bypass" not in listed.model_dump_json().lower()


def test_guide_resources_and_prompts():
    async def work(c):
        pages = await c.list_resources()
        page = await c.read_resource("weightpad://guide/limits")
        prompts = await c.list_prompts()
        prompt = await c.get_prompt("make-my-own-version")
        topic = await c.call_tool("guide", {"topic": "limits"})
        with pytest.raises(Exception, match="no such page"):
            await c.read_resource("weightpad://guide/../../secret")
        return pages, page, prompts, prompt, topic

    window, (pages, page, prompts, prompt, topic) = in_memory(work)
    assert {str(r.uri).rsplit("/", 1)[1] for r in pages.resources} == set(GUIDE)
    assert "teach facts" in page.contents[0].text and text(topic) == page.contents[0].text
    assert [p.title for p in prompts.prompts] == [
        "Show me around this model", "Help me make my own version", "Explain what this edit did"]
    assert "one change at a time" in prompt.messages[0].content.text
    assert not window.calls  # reading the guide doesn't connect to the window


def test_calls_are_passed_on_and_checked():
    seen = []

    async def work(c):
        async def progress(done, total, message):
            seen.append((done, total, message))

        good = await c.call_tool("read_cells", {"tensor": "a"}, progress_callback=progress)
        return good, await c.call_tool("undo", {}), await c.call_tool("read_cells", {"tensor": 5}), \
            await c.call_tool("nope", {}), await c.call_tool("guide", {"topic": "../secret"})

    window, (good, refused, wrong, unknown, topic) = in_memory(work)
    assert json.loads(text(good)) == {"tool": "read_cells", "name": "é“x”"} and not good.is_error
    assert refused.is_error and text(refused) == "Ask the user."
    assert wrong.is_error and unknown.is_error and topic.is_error
    assert window.calls == [("tester", "read_cells", {"tensor": "a"}), ("tester", "undo", {})]
    assert len(seen) == 2 and seen[0][0] < seen[1][0]


# -------------------------------------------------------------------------- the real thing
class Agent:
    """An agent app in another thread, talking to a real `weightpad mcp` process."""

    def __init__(self, qtbot, runtime):
        self.qtbot, self.runtime = qtbot, runtime
        self.loop = asyncio.new_event_loop()
        self.ready, self.end = threading.Event(), None
        self.error = None
        self.thread = threading.Thread(target=self.loop.run_until_complete, args=(self._run(),), daemon=True)
        self.thread.start()
        qtbot.waitUntil(lambda: self.ready.is_set() or self.error is not None, timeout=20000)
        assert not self.error, self.error

    async def _run(self):
        self.end = asyncio.Event()
        kept = ("PATH", "HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME", "USERPROFILE", "SYSTEMROOT", "LOCALAPPDATA")
        env = {k: os.environ[k] for k in kept if k in os.environ}
        params = StdioServerParameters(command=sys.executable, args=["-m", "weightpad", "mcp"],
                                       env={**env, "XDG_RUNTIME_DIR": str(self.runtime)}, cwd=os.getcwd())
        try:
            async with Client(stdio_client(params), client_info=types.Implementation(
                    name="real-agent", version="1", title="Real <b>agent</b>")) as self.client:
                self.ready.set()
                await self.end.wait()
        except BaseException as ex:  # noqa: BLE001 - shown by the test
            self.error = ex

    def start(self, tool, **args):
        return asyncio.run_coroutine_threadsafe(self.client.call_tool(tool, args), self.loop)

    def wait(self, future, timeout=30000):
        self.qtbot.waitUntil(future.done, timeout=timeout)
        return future.result()

    def call(self, tool, **args):
        return self.wait(self.start(tool, **args))

    def close(self):
        self.loop.call_soon_threadsafe(self.end.set)
        self.qtbot.waitUntil(lambda: not self.thread.is_alive(), timeout=20000)


@pytest.fixture
def agent(qtbot, runtime):
    a = Agent(qtbot, runtime)
    yield a
    a.close()


def test_a_whole_session(agents, agent, qtbot):
    w, before = agents.win, weights(agents.win.store)
    assert agents.server.waiting is None  # starting the program asks nothing yet
    first = agent.start("status")
    q = answer(qtbot, True)
    assert q.name.text() == "“Real <b>agent</b>”"
    assert json.loads(text(agent.wait(first)))["model"] == "tiny/chat"
    assert json.loads(text(agent.call("apply_edit", edit=SCALE)))["tensors"] == 1
    assert not same_weights(w.store, before) and w.edit_list.model().rowCount() == 1
    both = json.loads(text(agent.call("score", which="both")))
    assert both["edited"]["perplexity"] != both["original"]["perplexity"]
    json.loads(text(agent.call("undo")))
    assert same_weights(w.store, before)
    bad = agent.call("read_cells", tensor="nope")
    assert bad.is_error and "list_tensors" in text(bad)
    agents.banner.stop_btn.click()
    gone = agent.call("status")
    assert gone.is_error and "stopped" in text(gone)
    assert "won't ask them again" in text(agent.call("status"))


def test_cancelling_from_the_agents_side(agents, agent, qtbot):
    first = agent.start("status")
    answer(qtbot, True)
    agent.wait(first)
    store, before = agents.win.store, weights(agents.win.store)
    long = agent.start("chat", message="hi", which="both", max_tokens=400, temperature=1.0)
    qtbot.waitUntil(lambda: store.busy_reason is not None)
    long.cancel()
    qtbot.waitUntil(lambda: store.busy_reason is None and agents.server.agent.call is None)
    assert same_weights(store, before)
    assert json.loads(text(agent.call("status")))["busy"] is None  # the connection is still good


def test_a_late_answer_can_be_asked_for_again(agents, qtbot, runtime, monkeypatch):
    """The user takes longer than an agent app waits: the question stays, and the next call goes through."""
    monkeypatch.setattr(agent_bridge, "ANSWER_WAIT", 0.2)
    results = []

    async def run():
        window = agent_bridge.Window()

        async def progress(*_):
            pass

        for _ in range(2):
            try:
                results.append(await window.call("Slow", "status", {}, progress))
            except agent_bridge.WindowError as ex:
                results.append(str(ex))
                while agents.server.agent is None:
                    await asyncio.sleep(0.01)
        window.close()

    thread = threading.Thread(target=lambda: asyncio.run(run()), daemon=True)
    thread.start()
    qtbot.waitUntil(lambda: len(results) == 1, timeout=10000)
    assert "choose Allow or Refuse" in results[0] and agents.server.waiting is not None
    answer(qtbot, True)
    qtbot.waitUntil(lambda: not thread.is_alive(), timeout=10000)
    assert results[1]["model"] == "tiny/chat"


@pytest.mark.parametrize("state", ["closed", "off", "unsafe"])
def test_without_a_window_the_agent_is_told_to_ask(state, agents, agent, runtime):
    if state != "unsafe":
        agents.set_enabled(False)
    if state == "closed":
        for left in (runtime / RUN).iterdir():
            left.unlink()
        (runtime / RUN).rmdir()
    elif state == "unsafe":
        open_to_others(runtime / RUN, True)
    got = agent.call("status")
    assert got.is_error and ("isn't safe" if state == "unsafe" else "Ask the user to open WeightPad") in text(got)
    assert not agent.call("guide", topic="edits").is_error
    open_to_others(runtime / RUN, False) if state == "unsafe" else None


# ------------------------------------------------------------------------------ the program
def python(code, *args):
    return subprocess.run([sys.executable, *args, "-c", code], capture_output=True, text=True, timeout=60)


def test_the_program_is_light():
    got = python("import sys\nfrom weightpad import agent_bridge\nagent_bridge.make_server()\n"
                 "print([m for m in ('torch', 'PySide6', 'transformers', 'numpy') if m in sys.modules])")
    assert got.stdout.strip() == "[]", got.stdout + got.stderr
