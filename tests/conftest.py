# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Shared fixtures, and the walls that keep tests away from the real computer.

Every test gets its own empty home, settings, cache and Hugging Face folders. A test that tries to
reach the network fails, even if the code under test swallows the error. After each test all
windows are deleted and the theme is reset, so tests pass in any order.
"""
import atexit
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

FOLDERS = {"HOME": "", "USERPROFILE": "", "APPDATA": "roaming", "LOCALAPPDATA": "local",
           "XDG_CONFIG_HOME": "config", "XDG_DATA_HOME": "data", "XDG_CACHE_HOME": "cache",
           "XDG_STATE_HOME": "state", "HF_HOME": "hf"}
# Some libraries read these once, when they are imported; that must not find the real ones either.
_import_home = tempfile.mkdtemp(prefix="weightpad-tests-")
atexit.register(shutil.rmtree, _import_home, ignore_errors=True)  # first registered, so it runs last
for _var, _sub in FOLDERS.items():
    os.environ[_var] = os.path.join(_import_home, _sub) if _sub else _import_home
for _var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
    os.environ.pop(_var, None)
# Web requests go to a port nobody listens on. no_network() below reports those made by a test itself;
# for child processes and Rust code, which it can't see, this makes sure nothing leaves the computer.
DEAD_PROXY = ("127.0.0.1", 9)
for _var in ("http_proxy", "https_proxy", "all_proxy"):
    os.environ[_var] = os.environ[_var.upper()] = "http://%s:%d" % DEAD_PROXY
os.environ["no_proxy"] = os.environ["NO_PROXY"] = "localhost,127.0.0.1,::1"

import pytest
import torch
from huggingface_hub import constants as hf_constants


# GitHub's tests run a second time there with the real thing, for these.
real_fonts = pytest.mark.skipif(sys.platform == "win32" and os.environ["QT_QPA_PLATFORM"] == "offscreen",
                                reason="without a screen, Windows gives Qt no fonts to measure")


@pytest.fixture
def safe_maths(dtype):
    """For tests that let a bfloat16 model answer. On some Windows machines with an Intel Xeon 8573C, a library in torch
    (oneDNN) crashes Python with an illegal instruction then, so those cases use torch's own code. WeightPad itself
    always opens models in float32, which works there."""
    if dtype != torch.bfloat16:
        yield
        return
    before = torch.backends.mkldnn.set_flags(False)[0]
    try:
        yield
    finally:
        torch.backends.mkldnn.set_flags(before)


@pytest.fixture(autouse=True)
def private_home(tmp_path_factory, monkeypatch):
    """Fresh home, settings, cache and model folders for this test only."""
    home = tmp_path_factory.mktemp("home")
    for var, sub in FOLDERS.items():
        monkeypatch.setenv(var, str(home / sub) if sub else str(home))
    for name, value in vars(hf_constants).copy().items():  # it read the environment when it was imported
        if isinstance(value, str) and value.startswith(_import_home + os.sep):
            monkeypatch.setattr(hf_constants, name, value.replace(_import_home, str(home), 1))
    from PySide6.QtCore import QSettings

    for fmt in (QSettings.NativeFormat, QSettings.IniFormat):
        QSettings.setPath(fmt, QSettings.UserScope, str(home / "config"))


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Only this computer can be reached. Anything else raises, and fails the test at the end."""
    import socket

    attempts = []
    real = {n: getattr(socket.socket, n) for n in ("connect", "connect_ex")}
    real_lookup = socket.getaddrinfo

    def refuse(host):
        attempts.append(str(host))
        raise OSError(f"tests can't use the network (tried {host})")

    def is_local(host, port=None):
        if isinstance(host, bytes):
            host = host.decode()
        return (host in (None, "", "localhost", "::1") or host.startswith("127.")) and port != DEAD_PROXY[1]

    def guarded(name):
        def call(sock, address):
            if isinstance(address, tuple) and not is_local(*address[:2]):
                refuse("a web address" if address[:2] == DEAD_PROXY else address[0])
            return real[name](sock, address)
        return call

    def lookup(host, *args, **kwargs):
        if not is_local(host):
            refuse(host)
        return real_lookup(host, *args, **kwargs)

    for name in real:
        monkeypatch.setattr(socket.socket, name, guarded(name))
    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    yield
    if attempts:
        pytest.fail("the test tried to use the network: " + ", ".join(dict.fromkeys(attempts)), pytrace=False)


@pytest.fixture(autouse=True)
def clean_desktop():
    """Delete windows a test left behind and forget its theme, so neither reaches the next test."""
    yield
    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        return
    for w in QApplication.topLevelWidgets():
        w.hide()
        w.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    theme = sys.modules.get("weightpad.theme")
    if theme and (theme.name() != "dark" or app.styleSheet()):
        theme._current = "dark"
        app.setStyleSheet("")
        theme.bus.changed.emit("dark")


def build_model(seed=0):
    from transformers import AutoModelForCausalLM, Qwen2Config

    cfg = Qwen2Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
                      tie_word_embeddings=True)
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(cfg)


CHAT_TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
                 "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def build_tokenizer():
    """A real byte-level BPE tokenizer (any text round-trips), built in memory."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {c: i for i, c in enumerate(alphabet)}
    merges = [("h", "e"), ("l", "l"), ("Ġ", "t")]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>",
                                   additional_special_tokens=["<|im_start|>"])
    fast.chat_template = CHAT_TEMPLATE
    return fast


def build_chat_model(seed=0):
    """Tiny random Qwen2 whose vocabulary matches build_tokenizer(): it can chat, save and reopen."""
    from transformers import AutoModelForCausalLM, Qwen2Config

    cfg = Qwen2Config(vocab_size=264, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512,
                      tie_word_embeddings=True)
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(cfg)


@pytest.fixture
def chat_store():
    """A store that can really generate text and be exported (still tiny and random)."""
    from weightpad.model_store import ModelStore

    s = ModelStore()
    s.attach(build_chat_model(), build_tokenizer(), "tiny-chat")
    return s


@pytest.fixture
def make_store():
    from weightpad.model_store import ModelStore

    def _make():
        s = ModelStore()
        s.attach(build_model(0), None, "tiny")
        return s

    return _make


@pytest.fixture
def store(make_store):
    return make_store()


@pytest.fixture
def pristine(store):
    return {n: p.data.clone() for n, p in store.params.items()}


@pytest.fixture
def names(store):
    """Handy tensor names: a 2-D MLP weight, a 1-D norm, the (tied) embedding."""
    n = list(store.params)
    return {
        "mlp": next(x for x in n if "layers.0.mlp.up_proj.weight" in x),
        "mlp1": next(x for x in n if "layers.1.mlp.up_proj.weight" in x),
        "norm": next(x for x in n if "layers.0.input_layernorm" in x),
        "embed": next(x for x in n if "embed_tokens" in x),
    }


def assert_params_equal(store, ref):
    for n, v in ref.items():
        assert torch.equal(store.params[n].data, v), n


def snapshot(store):
    return {n: p.data.clone() for n, p in store.params.items()}
