# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The download helper process: one line of JSON, with a reason people can act on (no network)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from weightpad import fetch


@pytest.fixture
def run(monkeypatch, capsys):
    """Run fetch.main() with a stand-in for the Hugging Face library; returns (exit code, its JSON answer)."""
    def _run(argv, result):
        def fake(repo, allow_patterns):
            if isinstance(result, Exception):
                raise result
            return f"{result}/{repo}/{len(allow_patterns)}"

        monkeypatch.setattr("huggingface_hub.snapshot_download", fake)
        code = fetch.main(argv)
        return code, json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    return _run


def test_success(run):
    assert run(["a/b", "*.json", "*.safetensors"], "/hub") == (0, {"ok": True, "path": "/hub/a/b/2"})


@pytest.mark.parametrize("exc,needle", [
    (OSError(28, "No space left on device"), "disk is full"),
    (PermissionError(13, "Permission denied"), "isn't allowed"),
    (type("ConnectError", (Exception,), {})("no route to host"), "Check your internet connection"),
    (MemoryError(), "ran out of memory"),
])
def test_failure_is_explained_by_type(run, exc, needle):
    code, answer = run(["a/b", "*"], exc)
    assert code == 1 and answer["ok"] is False
    assert needle in answer["message"] and type(exc).__name__ in answer["error"]


def test_missing_arguments(run):
    code, answer = run(["a/b"], "/hub")
    assert code == 2 and not answer["ok"] and answer["message"]


HEADERS = """
import json, sys
sys.path.insert(0, sys.argv[1])
exec(sys.argv[2])
import huggingface_hub
from huggingface_hub.utils import _detect_agent, _headers
_detect_agent._get_registry = lambda: {"standardEnvVars": ["AI_AGENT"], "harnesses": {}}  # it would be downloaded
from huggingface_hub import HfApi
from weightpad import models
sent = []
class Api(HfApi):
    def model_info(self, repo, **_kw):
        sent.append(self._build_hf_headers())
        raise OSError("offline")
def check(**kw):
    try:
        models.hub_check(models.Source("hub", "a/b"), **kw)
    except models.SourceError:
        pass
huggingface_hub.HfApi = Api
check()
from transformers.utils.hub import http_user_agent
print(json.dumps([sent[0]["user-agent"], http_user_agent({"which": "model"})]))
"""


@pytest.mark.parametrize("first", ["import weightpad.models", "import weightpad.model_store", "import weightpad.fetch",
                                   "import huggingface_hub.constants, weightpad.models"])
def test_nothing_about_this_computer_is_sent(first):
    """What would go out with a request: no torch version, no name of an agent, even if the settings ask for it."""
    folder = Path(__file__).resolve().parents[1]
    out = subprocess.run([sys.executable, "-c", HEADERS, str(folder), first], capture_output=True, text=True,
                         env={**os.environ, "AI_AGENT": "some-agent", "HF_HUB_DISABLE_TELEMETRY": "0"})
    assert out.returncode == 0, out.stderr[-2000:]
    hub, transformers = json.loads(out.stdout.splitlines()[-1])
    assert "hf_hub/" in hub and "torch" not in hub and "agent" not in hub.replace("user-agent", "")
    assert "telemetry/off" in transformers and "which" not in transformers


def test_every_module_that_uses_the_library_turns_it_off_first():
    """A module that imports the Hugging Face libraries must import weightpad.models before that happens."""
    for path in (Path(__file__).resolve().parents[1] / "weightpad").glob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.startswith(("import transformers", "from transformers", "import huggingface_hub",
                                "from huggingface_hub")):
                pytest.fail(f"{path.name} imports it at the top: {line}")
