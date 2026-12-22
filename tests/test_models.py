# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Model sources, memory advice, local folders, the Models and Save windows (no network)."""
import json
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QSettings

from weightpad import models, system
from weightpad.models import GB, Source, SourceError


# ------------------------------------------------------------------ parsing
@pytest.mark.parametrize("text,kind,ref,file", [
    ("Qwen/Qwen2.5-0.5B-Instruct", "hub", "Qwen/Qwen2.5-0.5B-Instruct", None),
    ("  'Qwen/Qwen2.5-0.5B-Instruct'  ", "hub", "Qwen/Qwen2.5-0.5B-Instruct", None),
    ("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct", "hub", "Qwen/Qwen2.5-0.5B-Instruct", None),
    ("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/tree/main", "hub", "Qwen/Qwen2.5-0.5B-Instruct", None),
    ("huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct", "hub", "HuggingFaceTB/SmolLM2-135M-Instruct", None),
    ("https://hf.co/a/b", "hub", "a/b", None),
    ("https://huggingface.co/bartowski/X-GGUF/blob/main/X-Q8_0.gguf", "hub_gguf", "bartowski/X-GGUF", "X-Q8_0.gguf"),
    ("https://huggingface.co/bartowski/X-GGUF/resolve/main/sub/X.gguf?download=true", "hub_gguf",
     "bartowski/X-GGUF", "sub/X.gguf"),
    ("bartowski/X-GGUF/X-Q8_0.gguf", "hub_gguf", "bartowski/X-GGUF", "X-Q8_0.gguf"),
])
def test_parse_hub(text, kind, ref, file):
    s = models.parse(text)
    assert (s.kind, s.ref, s.file) == (kind, ref, file)
    assert models.parse(s.model_id) == s  # model ids round-trip


@pytest.mark.parametrize("text", ["", "   ", "hello", "https://example.com/a/b", "https://huggingface.co/datasets/a/b",
                                  "https://huggingface.co/Qwen", "/definitely/not/here"])
def test_parse_rejects_with_friendly_text(text):
    with pytest.raises(SourceError) as e:
        models.parse(text)
    assert len(str(e.value)) > 20 and "Traceback" not in str(e.value)


def make_folder(tmp_path, name="m", archs=("Qwen2ForCausalLM",), weights=True, tok=True):
    d = tmp_path / name
    d.mkdir()
    (d / "config.json").write_text(json.dumps({"architectures": list(archs)}))
    if weights:
        (d / "model.safetensors").write_bytes(b"x")
    if tok:
        (d / "tokenizer.json").write_text("{}")
    return d


def test_local_folder_and_files(tmp_path):
    d = make_folder(tmp_path)
    for p in (d, d / "config.json", d / "model.safetensors"):
        s = models.parse(str(p))
        assert s.kind == "folder" and s.ref == str(d.resolve())
    g = tmp_path / "x.gguf"
    g.write_bytes(b"GGUF")
    assert models.parse(str(g)).kind == "gguf_file"
    assert models.parse(g.as_uri()).kind == "gguf_file"
    where, kw = models.load_args(str(g))
    assert where == str(tmp_path.resolve()) and kw == {"gguf_file": "x.gguf"}
    assert models.load_args(str(d)) == (str(d.resolve()), {})


@pytest.mark.parametrize("kw,needle", [
    (dict(weights=False), "no model weights"),
    (dict(tok=False), "tokenizer"),
    (dict(archs=("BertForMaskedLM",)), "doesn't write text"),
])
def test_bad_folders_explain_why(tmp_path, kw, needle):
    d = make_folder(tmp_path, **kw)
    with pytest.raises(SourceError, match=needle):
        models.parse(str(d))


def test_folder_with_gguf_points_to_the_file(tmp_path):
    (tmp_path / "only.gguf").write_bytes(b"GGUF")
    with pytest.raises(SourceError, match="only.gguf"):
        models.parse(str(tmp_path))
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(SourceError, match="can't open"):
        models.parse(str(tmp_path / "notes.txt"))


# ------------------------------------------------------------------- memory
def test_fit_levels():
    total = 16 * GB
    assert models.fit(135_000_000, total).level == "ok"
    assert models.fit(1_700_000_000, total).level == "tight"
    assert models.fit(7_000_000_000, total).level == "too_big"
    assert models.fit(None, total).level == "unknown"
    assert "GB" in models.fit(7_000_000_000, total).text


def test_ram_estimate_matches_measurement():
    # measured: Qwen2.5-0.5B ~2.5 GB loaded, ~4.5 GB peak with whole-model edits
    assert 2.3 * GB < models.ram_needed(494_032_768) < 2.8 * GB
    assert 4.2 * GB < models.ram_comfortable(494_032_768) < 4.8 * GB


def test_meminfo_reports_sane_numbers():
    m = models.meminfo()
    assert m is None or (m[0] > 0 and 0 <= m[1] <= m[0])


def test_gb_formatting():
    assert models.gb(270e6) == "270 MB"
    assert models.gb(3.42e9) == "3.4 GB"


def test_catalog_is_consistent():
    ids = [e.model_id for e in models.CATALOG]
    assert len(set(ids)) == len(ids) and models.DEFAULT_MODEL in ids
    for e in models.CATALOG:
        assert models.parse(e.model_id).kind == "hub"
        assert 1e8 < e.params < 2e9 and e.download > 0 and e.licence


def test_gguf_estimates():
    assert models.pick_gguf(["a-Q4_K_M.gguf", "a-Q8_0.gguf", "a-f16.gguf"]) == "a-Q8_0.gguf"
    assert models.pick_gguf(["mmproj-Q8_0.gguf", "a-Q4_K_M.gguf"]) == "a-Q4_K_M.gguf"
    assert abs(models.estimate_gguf_params("x-Q8_0.gguf", 145e6) - 135e6) < 10e6
    assert abs(models.estimate_gguf_params("x-f16.gguf", 271e6) - 135e6) < 5e6


def test_params_from_config_matches_qwen():
    cfg = {"hidden_size": 896, "num_hidden_layers": 24, "intermediate_size": 4864, "vocab_size": 151936,
           "num_attention_heads": 14, "num_key_value_heads": 2, "tie_word_embeddings": True}
    n = models._params_from_config(cfg)
    assert abs(n - 494_032_768) / 494_032_768 < 0.01


def test_friendly_errors():
    assert "internet" in models.friendly_error("ConnectionError: Max retries exceeded", "a/b")
    assert "memory" in models.friendly_error("RuntimeError: DefaultCPUAllocator: can't allocate", "a/b")
    assert "damaged" in models.friendly_error("SafetensorError: Error while deserializing header", "a/b")
    assert "couldn't open" in models.friendly_error("weird", "a/b")
    msg = ("ImportError: Loading a GGUF checkpoint in PyTorch, requires both PyTorch and GGUF>=0.10.0 to be "
           "installed. Please see https://pytorch.org/ for installation instructions.")
    assert "pip install gguf" in models.friendly_error(msg, "a/b.gguf")


def test_gguf_missing_is_explained(monkeypatch, store):
    import importlib.util

    from weightpad import gguf_export
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda n, *a: None if n == "gguf" else real(n, *a))
    store.tokenizer = object()
    assert "pip install gguf" in gguf_export.unsupported_reason(store)


# ------------------------------------------------------------- hub (mocked)
class FakeSibling:
    def __init__(self, name, size):
        self.rfilename, self.size = name, size


class FakeInfo:
    def __init__(self, files, gated=False, config=None, total=None):
        self.siblings = [FakeSibling(n, s) for n, s in files.items()]
        self.gated = gated
        self.config = config or {"architectures": ["LlamaForCausalLM"]}
        self.card_data = None
        self.safetensors = type("S", (), {"total": total})() if total else None


class FakeApi:
    def __init__(self, info=None, exc=None):
        self.info, self.exc = info, exc

    def model_info(self, repo, files_metadata=True):
        if self.exc:
            raise self.exc
        return self.info


def test_hub_check_safetensors():
    api = FakeApi(FakeInfo({"config.json": 1000, "model.safetensors": 2_000_000, "tokenizer.json": 500,
                            "onnx/model.onnx": 9_999_999, "pytorch_model.bin": 2_000_000}, total=1_000_000))
    info = models.hub_check(Source("hub", "a/b"), api)
    assert info.params == 1_000_000
    assert info.download == 1000 + 2_000_000 + 500  # skips .onnx and the duplicate .bin
    assert "*.safetensors" in info.allow_patterns


def test_hub_check_gguf_repo_picks_a_file():
    api = FakeApi(FakeInfo({"a-Q4_K_M.gguf": 100e6, "a-Q8_0.gguf": 145e6, "README.md": 10}))
    info = models.hub_check(Source("hub", "a/b-GGUF"), api)
    assert info.source == Source("hub_gguf", "a/b-GGUF", "a-Q8_0.gguf")
    assert info.allow_patterns == ["a-Q8_0.gguf"] and info.download == 145e6


def test_hub_check_problems():
    from huggingface_hub.utils import RepositoryNotFoundError

    with pytest.raises(SourceError, match="locked"):
        models.hub_check(Source("hub", "a/b"), FakeApi(FakeInfo({"config.json": 1}, gated="manual")))
    with pytest.raises(SourceError, match="no model files"):
        models.hub_check(Source("hub", "a/b"), FakeApi(FakeInfo({"README.md": 1})))
    with pytest.raises(SourceError, match="doesn't write text"):
        models.hub_check(Source("hub", "a/b"), FakeApi(FakeInfo(
            {"config.json": 1, "model.safetensors": 2}, config={"architectures": ["BertModel"]})))
    exc = RepositoryNotFoundError("nope", response=type("R", (), {"headers": {}, "status_code": 404,
                                                                   "request": None, "url": ""})())
    with pytest.raises(SourceError, match="no public model"):
        models.hub_check(Source("hub", "a/b"), FakeApi(exc=exc))


# --------------------------------------------------------- cache & library
@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "home"))
    (tmp_path / "home").mkdir()
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "config"))
    system.settings().clear()
    return tmp_path


def fake_cached_repo(root, repo, files, commit=None):
    base = root / "hub" / ("models--" + repo.replace("/", "--"))
    commit = commit or ("%040x" % (abs(hash(repo)) % (1 << 160)))
    snap = base / "snapshots" / commit
    blobs = base / "blobs"
    snap.mkdir(parents=True)
    blobs.mkdir()
    (base / "refs").mkdir()
    (base / "refs" / "main").write_text(commit)
    for i, (name, data) in enumerate(files.items()):
        b = blobs / f"blob{i}"
        b.write_bytes(data)
        (snap / name).symlink_to(b)
    return base


def test_downloaded_models_and_remove(isolated):
    cfg = json.dumps({"architectures": ["Qwen2ForCausalLM"], "hidden_size": 8, "num_hidden_layers": 1,
                      "intermediate_size": 16, "vocab_size": 10, "num_attention_heads": 2}).encode()
    fake_cached_repo(isolated, "a/chat", {"config.json": cfg, "model.safetensors": b"x" * 100,
                                          "tokenizer.json": b"{}"})
    fake_cached_repo(isolated, "b/emb", {"config.json": json.dumps({"architectures": ["BertModel"]}).encode(),
                                         "model.safetensors": b"x"})
    fake_cached_repo(isolated, "c/g-GGUF", {"g-Q8_0.gguf": b"G" * 50})
    found = {m.model_id: m for m in models.downloaded_models()}
    assert set(found) == {"a/chat", "c/g-GGUF/g-Q8_0.gguf"}  # the embedding model is skipped
    assert all(m.removable and m.where == "Downloaded" for m in found.values())
    assert models.is_downloaded(models.parse("a/chat"))
    assert models.is_downloaded(models.parse("c/g-GGUF/g-Q8_0.gguf"))
    assert models.load_args("a/chat")[1] == {"local_files_only": True}
    models.remove_downloaded(found["a/chat"])
    assert not models.repo_cache_dir("a/chat").exists()
    assert {m.model_id for m in models.downloaded_models()} == {"c/g-GGUF/g-Q8_0.gguf"}


def test_remove_never_touches_another_model(isolated):
    """Two repos sharing a commit id (impossible on the real Hub) must still be removed one at a time."""
    cfg = json.dumps({"architectures": ["Qwen2ForCausalLM"]}).encode()
    fake_cached_repo(isolated, "a/one", {"config.json": cfg, "model.safetensors": b"x"}, commit="c" * 40)
    fake_cached_repo(isolated, "b/two", {"config.json": cfg, "model.safetensors": b"y"}, commit="c" * 40)
    one = next(m for m in models.downloaded_models() if m.model_id == "a/one")
    models.remove_downloaded(one)
    assert [m.model_id for m in models.downloaded_models()] == ["b/two"]


def test_progress_counts_shared_blobs_once(isolated):
    base = fake_cached_repo(isolated, "a/b", {"config.json": b"{}"})  # 2 bytes, linked from snapshot
    shared = isolated / "hub" / "blobs" / "ab"
    shared.mkdir(parents=True)
    (shared / "abcd").write_bytes(b"w" * 1000)
    (base / "blobs" / "abcd").symlink_to(shared / "abcd")  # finished big file, in the shared store
    (base / "blobs" / "efgh.1.incomplete").write_bytes(b"h" * 300)  # still downloading
    assert models.download_progress_bytes("a/b") == 2 + 1000 + 300


def test_partial_download_cleanup(isolated):
    base = fake_cached_repo(isolated, "a/b", {"config.json": b"{}"})
    (base / "blobs" / "zzz.incomplete").write_bytes(b"half")
    models.clean_partial_download("a/b")
    assert not (base / "blobs" / "zzz.incomplete").exists()


def test_saved_models_library(isolated):
    lib = models.library_dir(create=True)
    assert lib == isolated / "home" / "WeightPad Models"
    make_folder(lib, "mine")
    (lib / "x-f16.gguf").write_bytes(b"G" * 10)
    (lib / ".hidden.partial").mkdir()
    (lib / "junk").mkdir()
    names = {m.name for m in models.saved_models()}
    assert names == {"mine", "x-f16.gguf"}


# ---------------------------------------------------- downloads that aren't complete
CHAT_CFG = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "hidden_size": 8, "num_hidden_layers": 1,
            "intermediate_size": 16, "vocab_size": 10, "num_attention_heads": 2}
CFG = json.dumps(CHAT_CFG).encode()


def index_of(*shards):
    return json.dumps({"weight_map": {f"t{i}": s for i, s in enumerate(shards)}}).encode()


def shard(i, n):
    return f"model-{i:05d}-of-{n:05d}.safetensors"


@pytest.mark.parametrize("files", [
    {"model.safetensors.index.json": index_of(shard(1, 2), shard(2, 2)), shard(1, 2): b"x", "tokenizer.json": b"{}"},
    {shard(1, 2): b"x", "tokenizer.json": b"{}"},  # not even the list of pieces arrived
    {"model.safetensors.index.json": b"[1, 2]", shard(1, 2): b"x", "tokenizer.json": b"{}"},
    {"model.safetensors": b"x"},  # no tokenizer
    {"model.safetensors": b"x", "vocab.json": b"{}"},  # half a tokenizer
])
def test_interrupted_download_is_not_complete(isolated, files):
    fake_cached_repo(isolated, "a/big", {"config.json": CFG, **files})
    assert not models.is_downloaded(models.parse("a/big"))


def test_complete_sharded_download_counts(isolated):
    fake_cached_repo(isolated, "a/big", {
        "config.json": CFG, "model.safetensors.index.json": index_of(shard(1, 2), shard(2, 2)),
        shard(1, 2): b"x", shard(2, 2): b"y", "tokenizer.json": b"{}"})
    assert models.is_downloaded(models.parse("a/big"))
    assert [m.state for m in models.downloaded_models()] == ["ready"]


def test_unfinished_download_is_listed_as_such(isolated):
    fake_cached_repo(isolated, "a/big", {
        "config.json": CFG, "model.safetensors.index.json": index_of(shard(1, 2), shard(2, 2)), shard(1, 2): b"x"})
    (m,) = models.downloaded_models()
    assert (m.model_id, m.state, m.removable) == ("a/big", "unfinished", True) and "missing" in m.problem
    assert models.is_unfinished(models.parse("a/big"))


def test_missing_small_files_are_noticed_when_the_hub_library_noted_the_list(isolated):
    """tokenizer_config.json holds the chat format: without it a model opens, but chats badly."""
    base = fake_cached_repo(isolated, "a/b", {"config.json": CFG, "model.safetensors": b"x", "tokenizer.json": b"{}"})
    commit = (base / "refs" / "main").read_text()
    names = ["config.json", "model.safetensors", "tokenizer.json", "README.md"]
    write_file_list(base, commit, names)
    assert models.is_downloaded(models.parse("a/b"))  # a missing README doesn't matter
    write_file_list(base, commit, names + ["tokenizer_config.json"])
    assert models.is_unfinished(models.parse("a/b"))


def write_file_list(base, commit, names):
    """What huggingface_hub 2 leaves behind: trees/<commit>.json."""
    from huggingface_hub import _tree_cache

    _tree_cache._IN_MEMORY_TREE_CACHE.clear()
    (base / "trees").mkdir(exist_ok=True)
    (base / "trees" / f"{commit}.json").write_text(json.dumps(
        {"format_version": 1, "files": {n: {"size": 1, "blob_id": "0" * 40} for n in names}}))


def test_stray_files_of_other_programs_are_not_unfinished_downloads(isolated):
    fake_cached_repo(isolated, "a/only-config", {"config.json": CFG})
    fake_cached_repo(isolated, "a/only-tokenizer", {"tokenizer.json": b"{}"})
    assert models.downloaded_models() == []


def test_incomplete_local_folder_says_what_is_missing(tmp_path):
    d = make_folder(tmp_path, weights=False)
    (d / "model.safetensors.index.json").write_bytes(index_of(shard(1, 3), shard(2, 3), shard(3, 3)))
    (d / shard(2, 3)).write_bytes(b"x")
    with pytest.raises(SourceError, match="2 of its files are missing") as e:
        models.parse(str(d))
    assert shard(1, 3) in str(e.value) and shard(2, 3) not in str(e.value)


# ------------------------------------------------------------------ odd files
BAD_CONFIGS = [b"[1, 2]", b"3", b"not json", b'{"architectures": "Qwen2ForCausalLM"}', b'{"architectures": [1]}',
               b'{"architectures": 5}', b"\xff\xfe\x00"]
ODD_VALUES = [{"hidden_size": "8"}, {"num_attention_heads": 0}, {"vocab_size": None}, {"text_config": [1]},
              {"head_dim": "x"}, {"num_key_value_heads": [2]}, {"num_hidden_layers": -1}, {"torch_dtype": 5}]


@pytest.mark.parametrize("raw", BAD_CONFIGS)
def test_one_bad_config_does_not_hide_the_other_models(isolated, raw):
    good = {"config.json": CFG, "model.safetensors": b"x", "tokenizer.json": b"{}"}
    fake_cached_repo(isolated, "a/bad", {**good, "config.json": raw})
    fake_cached_repo(isolated, "a/good", good)
    lib = models.library_dir(create=True)
    make_folder(lib, "fine")
    (make_folder(lib, "broken") / "config.json").write_bytes(raw)
    down = {m.model_id: m.state for m in models.downloaded_models()}
    assert down == {"a/bad": "bad", "a/good": "ready"}
    assert {m.name: m.state for m in models.saved_models()} == {"broken": "bad", "fine": "ready"}
    assert not models.is_downloaded(models.parse("a/bad"))
    with pytest.raises(SourceError, match="damaged"):
        models.parse(str(lib / "broken"))


@pytest.mark.parametrize("odd", ODD_VALUES)
def test_wrong_value_types_in_config_are_survived(isolated, odd):
    fake_cached_repo(isolated, "a/odd", {"config.json": json.dumps({**CHAT_CFG, **odd}).encode(),
                                         "model.safetensors": b"x" * 50, "tokenizer.json": b"{}"})
    assert [m.model_id for m in models.downloaded_models()] == ["a/odd"]
    models.estimate_params("a/odd")


def test_custom_code_and_pickle_folders_are_refused_with_the_reason(tmp_path):
    d = make_folder(tmp_path, "own-code")
    (d / "config.json").write_text(json.dumps({"architectures": ["FooForCausalLM"], "model_type": "foo",
                                               "auto_map": {"AutoModelForCausalLM": "modeling_foo.Foo"}}))
    with pytest.raises(SourceError, match="never runs code"):
        models.parse(str(d))
    (d / "config.json").write_text(json.dumps({"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2",
                                               "auto_map": {"AutoModelForCausalLM": "modeling_foo.Foo"}}))
    assert models.parse(str(d)).kind == "folder"  # built in, so its own code isn't needed
    d = make_folder(tmp_path, "pickle", weights=False)  # loading insists on .safetensors
    (d / "pytorch_model.bin").write_bytes(b"x")
    with pytest.raises(SourceError, match="harmful code"):
        models.parse(str(d))


def test_old_weights_are_listed_with_the_reason(isolated):
    old = {"config.json": CFG, "pytorch_model.bin": b"x" * 50, "tokenizer.json": b"{}"}
    fake_cached_repo(isolated, "a/old", old)
    (make_folder(models.library_dir(create=True), "mine", weights=False) / "pytorch_model.bin").write_bytes(b"x")
    for m in models.downloaded_models() + models.saved_models():
        assert m.state == "bad" and "harmful code" in m.problem and ".safetensors" in m.problem
    assert len(models.downloaded_models()) == len(models.saved_models()) == 1
    assert not models.is_downloaded(models.parse("a/old"))


def test_plain_sentences_pass_through_unchanged():
    from weightpad.model_store import LoadError

    text = "This model is incomplete: some of its numbers are missing (“up_proj”). Remove it and download it again."
    for err in (LoadError(text), f"LoadError: {text}", SourceError(text), f"SourceError: {text}",
                f"Unfinished: {text}"):
        assert models.friendly_error(err, "a/b") == text
    assert "couldn't open" in models.friendly_error("LoadError", "a/b")


def test_old_tokenizer_needs_sentencepiece(tmp_path, monkeypatch):
    d = make_folder(tmp_path, tok=False)
    (d / "tokenizer.model").write_bytes(b"x")
    monkeypatch.setattr("importlib.util.find_spec", lambda n, *a: object())
    monkeypatch.setattr(models, "find_spec", lambda n, *a: object(), raising=False)
    assert models.parse(str(d)).kind == "folder"
    monkeypatch.setattr("importlib.util.find_spec", lambda n, *a: None)
    monkeypatch.setattr(models, "find_spec", lambda n, *a: None, raising=False)
    with pytest.raises(SourceError, match="pip install sentencepiece"):
        models.parse(str(d))
    api = FakeApi(FakeInfo({"config.json": 1, "model.safetensors": 9, "tokenizer.model": 1}))
    with pytest.raises(SourceError, match="pip install sentencepiece"):
        models.hub_check(Source("hub", "a/b"), api)


# ----------------------------------------------------------- names and choices
def test_folder_named_like_a_model_does_not_replace_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "a").mkdir()
    d = make_folder(tmp_path / "a", "b")
    assert models.parse("a/b") == Source("hub", "a/b")
    assert models.local_twin("a/b") == d
    assert models.parse("./a/b") == Source("folder", str(d))  # said explicitly
    assert models.local_twin("a/other") is None and models.local_twin(str(d)) is None


def test_linked_gguf_keeps_its_name(tmp_path):
    (tmp_path / "blob0").write_bytes(b"GGUF")
    (tmp_path / "x-Q8_0.gguf").symlink_to(tmp_path / "blob0")
    assert models.parse(str(tmp_path / "x-Q8_0.gguf")).ref == str(tmp_path / "x-Q8_0.gguf")


SPLIT = ["a-Q8_0-00001-of-00002.gguf", "a-Q8_0-00002-of-00002.gguf"]


def test_gguf_pieces_and_helpers_are_never_suggested():
    assert models.pick_gguf(SPLIT) is None
    assert models.pick_gguf(["mmproj-a-F16.gguf"]) is None
    assert models.pick_gguf(["mmproj-a-F16.gguf", "a-IQ2_M.gguf", "a-Q5_K_S.gguf", *SPLIT]) == "a-Q5_K_S.gguf"
    assert models.pick_gguf(["a-Q8_0-00001-of-00001.gguf"]) == "a-Q8_0-00001-of-00001.gguf"


def test_gguf_repo_offers_every_whole_version_with_its_size():
    files = {"a-Q4_K_M.gguf": 100e6, "a-Q8_0.gguf": 145e6, "mmproj-a.gguf": 5e6, **dict.fromkeys(SPLIT, 70e6)}
    info = models.hub_check(Source("hub", "a/b"), FakeApi(FakeInfo(files)))
    assert info.source.file == "a-Q8_0.gguf"
    assert info.choices == [("a-Q8_0.gguf", 145e6), ("a-Q4_K_M.gguf", 100e6)]
    other = info.with_file("a-Q4_K_M.gguf")
    assert (other.source.file, other.download, other.allow_patterns) == ("a-Q4_K_M.gguf", 100e6, ["a-Q4_K_M.gguf"])


def test_split_gguf_is_explained(tmp_path):
    with pytest.raises(SourceError, match="split into several files"):
        models.hub_check(Source("hub", "a/b"), FakeApi(FakeInfo(dict.fromkeys(SPLIT, 1))))
    with pytest.raises(SourceError, match="split into several files"):
        models.hub_check(Source("hub_gguf", "a/b", SPLIT[0]), FakeApi(FakeInfo(dict.fromkeys(SPLIT, 1))))
    (tmp_path / SPLIT[0]).write_bytes(b"GGUF")
    with pytest.raises(SourceError, match="split into several files"):
        models.parse(str(tmp_path / SPLIT[0]))


def test_hub_check_refuses_what_could_not_be_opened():
    with pytest.raises(SourceError, match="harmful code"):
        models.hub_check(Source("hub", "a/b"), FakeApi(FakeInfo({"config.json": 1, "pytorch_model.bin": 5})))
    with pytest.raises(SourceError, match="without tokenizer"):
        models.hub_check(Source("hub", "a/b"), FakeApi(FakeInfo({"config.json": 1, "model.safetensors": 5})))


# ---------------------------------------------------------------- memory advice
def test_fit_looks_at_free_memory_too():
    f = models.fit(494_032_768, 16 * GB, free=2 * GB)
    assert f.level == "tight" and "Close other programs" in f.text and "2.0 GB" in f.text
    assert models.fit(494_032_768, 16 * GB, free=8 * GB).level == "ok"


def test_conversation_needs_memory():
    small = {"hidden_size": 896, "num_hidden_layers": 24, "num_attention_heads": 14, "num_key_value_heads": 2}
    assert models.cache_per_token(small) == 24 * 2 * 2 * 64 * 4
    assert models.ram_needed(10**9, 400_000) - models.ram_needed(10**9, 1) > 0.7 * GB
    assert models.ram_needed(10**9) > 4 * GB + models.OVERHEAD


# From each model's config.json: width, layers, heads, key/value heads, MLP width, vocabulary, one shared table?
SHAPES = {"HuggingFaceTB/SmolLM2-135M-Instruct": (576, 30, 9, 3, 1536, 49152, True),
          "HuggingFaceTB/SmolLM2-360M-Instruct": (960, 32, 15, 5, 2560, 49152, True),
          "Qwen/Qwen2.5-0.5B-Instruct": (896, 24, 14, 2, 4864, 151936, True),
          "TinyLlama/TinyLlama-1.1B-Chat-v1.0": (2048, 22, 32, 4, 5632, 32000, False),
          "Qwen/Qwen2.5-1.5B-Instruct": (1536, 28, 12, 2, 8960, 151936, True),
          "HuggingFaceTB/SmolLM2-1.7B-Instruct": (2048, 24, 32, 32, 8192, 49152, True)}


@pytest.mark.parametrize("entry", models.CATALOG, ids=lambda e: e.name)
def test_catalogue_numbers_agree_with_the_formulas(entry):
    keys = ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "intermediate_size",
            "vocab_size", "tie_word_embeddings")
    cfg = dict(zip(keys, SHAPES[entry.model_id]))
    assert models._params_from_config(cfg) == pytest.approx(entry.params, rel=0.001)
    assert models.cache_per_token(cfg) == entry.cache_per_token


def test_params_without_the_tie_flag_and_in_nested_configs():
    cfg = {"hidden_size": 896, "num_hidden_layers": 24, "intermediate_size": 4864, "vocab_size": 151936,
           "num_attention_heads": 14, "num_key_value_heads": 2}
    assert models._params_from_config(cfg) == pytest.approx(494_032_768, rel=0.01)
    assert models._params_from_config({**cfg, "tie_word_embeddings": False}) > 620e6
    nested = {"architectures": ["Gemma3ForConditionalGeneration"], "text_config": cfg, "vision_config": {}}
    assert models._params_from_config(nested) == pytest.approx(494_032_768, rel=0.01)
    gpt2 = {"model_type": "gpt2", "n_embd": 768, "n_layer": 12, "n_head": 12, "vocab_size": 50257}
    assert models._params_from_config(gpt2) == pytest.approx(124.4e6, rel=0.01)


def write_safetensors(path, tensors):
    head = json.dumps({n: {"dtype": "BF16", "shape": s, "data_offsets": [0, 0]} for n, s in tensors.items()}).encode()
    path.write_bytes(struct.pack("<Q", len(head)) + head)


def test_params_are_counted_from_the_weights_files(tmp_path):
    d = make_folder(tmp_path)
    write_safetensors(d / "model.safetensors", {"embed": [10, 8], "norm": [8]})
    assert models.estimate_params(str(d)) == 88


def write_gguf(path, tensors, arch="llama", vocab=1000):
    def text(s):
        return struct.pack("<Q", len(s)) + s.encode()

    kv = [text("general.architecture") + struct.pack("<I", 8) + text(arch),
          text("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, vocab) + b"".join(text(f"t{i}")
                                                                                      for i in range(vocab)),
          text("tokenizer.ggml.scores") + struct.pack("<IIQ", 9, 6, 3) + struct.pack("<3f", 1, 2, 3)]
    for key, v in (("embedding_length", 64), ("block_count", 2), ("attention.head_count", 4),
                   ("attention.head_count_kv", 2)):
        kv.append(text(f"{arch}.{key}") + struct.pack("<II", 4, v))
    body = b"".join(text(n) + struct.pack("<I", len(s)) + struct.pack(f"<{len(s)}Q", *s) + struct.pack("<IQ", 1, 0)
                    for n, s in tensors.items())
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + body)


def test_gguf_header_gives_the_exact_count(tmp_path):
    p = tmp_path / "strange-name.gguf"
    write_gguf(p, {"token_embd.weight": [64, 1000], "blk.0.attn_q.weight": [64, 64], "output_norm.weight": [64]})
    assert models.estimate_params(str(p)) == 64_000 + 4096 + 64
    assert models.gguf_info(p).cache_per_token == 2 * 2 * 2 * 16 * 4


def test_real_gguf_writer_is_understood(tmp_path):
    import gguf
    import numpy as np

    w = gguf.GGUFWriter(str(tmp_path / "w.gguf"), "llama")
    w.add_block_count(2)
    w.add_token_list(["a", "b", "ç"])
    w.add_tensor("x", np.zeros((3, 5), dtype=np.float16))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    assert models.gguf_info(tmp_path / "w.gguf").params == 15


@pytest.mark.parametrize("raw", [b"", b"GGUF", b"GGUF" + b"\xff" * 100, b"nope" * 10,
                                 b"GGUF" + struct.pack("<IQQ", 3, 1, 1) + b"\xff" * 40])
def test_damaged_gguf_header_falls_back_to_the_size(tmp_path, raw):
    p = tmp_path / "x-Q8_0.gguf"
    p.write_bytes(raw)
    assert models.gguf_info(p) is None
    assert models.estimate_params(str(p)) == int(len(raw) / 1.07)


# -------------------------------------------------------------- errors, by type and code
def http_error(cls, status, text="nope"):
    from huggingface_hub import errors

    return getattr(errors, cls)(text, response=SimpleNamespace(headers={}, status_code=status, request=None, url=""))


def new_web_library_error(name):
    """An error like httpx2.ConnectError: not an OSError, unlike the errors of older versions."""
    base = type("TransportError", (Exception,), {})
    return type(name, (base,), {})("[Errno -3] Temporary failure in name resolution")


def test_no_connection_is_explained_with_every_hub_version():
    import requests
    from huggingface_hub import errors

    excs = [new_web_library_error("ConnectError"), new_web_library_error("ConnectTimeout"),
            requests.exceptions.ConnectionError("x"), requests.exceptions.ReadTimeout("x"),
            errors.OfflineModeIsEnabled("x"), errors.LocalEntryNotFoundError("x"), TimeoutError("x")]
    for exc in excs:
        with pytest.raises(SourceError, match="Check your internet connection"):
            models.hub_check(Source("hub", "a/b"), FakeApi(exc=exc))


def test_real_web_library_error_is_explained():
    httpx2 = pytest.importorskip("httpx2")
    with pytest.raises(SourceError, match="Check your internet connection"):
        models.hub_check(Source("hub", "a/b"), FakeApi(exc=httpx2.ConnectError("no route")))


@pytest.mark.parametrize("err,needle", [
    ("SafetensorError: Error while deserializing header: expected 40100 bytes, got 401", "damaged"),
    ("OSError: read 403 of 5000 bytes: unexpected end of file", "damaged"),
    ("OSError: [Errno 28] No space left on device: '/x/resolve/header'", "disk is full"),
    ("PermissionError: [Errno 13] Permission denied: '/x'", "isn't allowed"),
    ("HfHubHTTPError: 429 Client Error: Too Many Requests for url: https://huggingface.co/a/b/resolve/main/x",
     "Wait a few minutes"),
    ("HfHubHTTPError: 503 Server Error for url: https://huggingface.co/a/b/resolve/main/x", "problem on its side"),
    ("OSError: You are trying to access a gated repo.\nMake sure to have access to it", "locked"),
    ("RepositoryNotFoundError: 401 Client Error. Repository Not Found", "no public model"),
    ("ValueError: The repository contains custom code which must be executed. Pass trust_remote_code=True",
     "never runs code"),
    ("OSError: We couldn't connect to 'https://huggingface.co' to load the files, and couldn't find them in the "
     "cached files.", "Check your internet connection"),
    ("ImportError: Using `bitsandbytes` 4-bit quantization requires bitsandbytes: `pip install -U bitsandbytes`",
     "extra package"),
    ("ValueError: GGUF model with architecture foo is not supported yet.", "isn't supported yet"),
    ("ValueError: Due to a serious vulnerability issue in `torch.load`, use safetensors", "harmful code"),
    ("MemoryError", "ran out of memory"),
])
def test_errors_from_text(err, needle):
    assert needle in models.friendly_error(err, "a/b")


def test_errors_from_exceptions():
    cases = [(MemoryError(), "ran out of memory"), (OSError(28, "No space left on device"), "disk is full"),
             (PermissionError(13, "x"), "isn't allowed"), (http_error("GatedRepoError", 403), "locked"),
             (http_error("HfHubHTTPError", 429), "Wait a few minutes"),
             (http_error("HfHubHTTPError", 403), "locked"),
             (http_error("RepositoryNotFoundError", 401), "no public model"),
             (http_error("HfHubHTTPError", 502), "problem on its side"),
             (new_web_library_error("ConnectError"), "internet connection")]
    for exc, needle in cases:
        assert needle in models.friendly_error(exc, "a/b"), exc
    try:
        try:
            raise http_error("HfHubHTTPError", 429)
        except OSError as cause:
            raise FileNotFoundError("Cannot find the files in the cache") from cause
    except OSError as ex:  # the reason underneath counts
        assert "Wait a few minutes" in models.friendly_error(ex, "a/b")


def test_words_in_a_models_name_do_not_decide_the_reason():
    text = "RuntimeError: weird thing in org/gated-repo-offline-memory at https://huggingface.co/x/resolve/main/401"
    assert "couldn't open" in models.friendly_error(text, "org/gated-repo-offline-memory")


def test_every_message_says_what_to_do_next():
    verbs = ("Try", "try", "Check", "Choose", "choose", "Pick", "Restart", "Look", "Free", "Wait", "Remove", "remove",
             "Get")
    for kind, text in models._MESSAGES.items():
        assert any(v in text for v in verbs), kind


# ------------------------------------------------------------------- removing
def plan_for(model_id):
    return models.removal_plan(next(m for m in models.downloaded_models() if m.model_id == model_id))


def test_removal_plan_lists_every_version(isolated):
    fake_cached_repo(isolated, "c/g-GGUF", {"g-Q8_0.gguf": b"G" * 5000, "g-Q4_K_M.gguf": b"g" * 3000})
    (m,) = models.downloaded_models()
    assert m.choices == [("g-Q8_0.gguf", 5000), ("g-Q4_K_M.gguf", 3000)]
    plan = models.removal_plan(m)
    assert plan.files == [("g-Q8_0.gguf", 5000), ("g-Q4_K_M.gguf", 3000)] and not plan.note
    assert plan.frees == pytest.approx(8000, abs=100)  # plus the few bytes that say which version is current


def test_removing_a_linked_folder_keeps_the_files_it_points_to(isolated):
    base = fake_cached_repo(isolated, "a/b", {"config.json": CFG, "model.safetensors": b"x" * 900,
                                              "tokenizer.json": b"{}"})
    real = isolated / "other drive" / "a--b"
    real.parent.mkdir()
    base.rename(real)
    for f in (real / "snapshots").glob("*/*"):  # the links inside are absolute in this test
        name = f.readlink().name
        f.unlink()
        f.symlink_to(real / "blobs" / name)
    base.symlink_to(real)
    (m,) = models.downloaded_models()
    plan = models.removal_plan(m)
    assert plan.frees == 0 and str(real) in plan.note and "no disk space" in plan.note
    models.remove_downloaded(m)
    assert not base.is_symlink() and not base.exists()
    assert len(list((real / "blobs").iterdir())) == 3 and (real / "refs" / "main").exists()


def test_removing_never_follows_links_out_of_the_model(isolated):
    keep = isolated / "personal"
    keep.mkdir()
    (keep / "diary.txt").write_text("mine")
    (keep / "weights.bin").write_bytes(b"w" * 4000)
    base = fake_cached_repo(isolated, "a/b", {"config.json": CFG, "tokenizer.json": b"{}"})
    snap = next((base / "snapshots").iterdir())
    (base / "blobs" / "outside").symlink_to(keep / "weights.bin")
    (snap / "model.safetensors").symlink_to(base / "blobs" / "outside")
    (snap / "folder").symlink_to(keep)
    fake_cached_repo(isolated, "a/bc", {"config.json": CFG, "model.safetensors": b"x", "tokenizer.json": b"{}"})
    plan = plan_for("a/b")
    assert plan.frees < 1000 and "shared" in plan.note
    assert not any("diary" in f for f, _ in plan.files)
    models.remove_downloaded(next(m for m in models.downloaded_models() if m.model_id == "a/b"))
    assert not base.exists()
    assert {p.name for p in keep.iterdir()} == {"diary.txt", "weights.bin"}
    assert [m.model_id for m in models.downloaded_models()] == ["a/bc"]  # a name that starts the same


@pytest.mark.skipif(sys.platform == "win32", reason="the library only shares files where it can link them")
def test_shared_store_is_counted_and_tidied_by_the_library(isolated):
    """huggingface_hub 2 keeps one copy of files that several models have in common."""
    from huggingface_hub.utils import _shared_blobs

    store = isolated / "hub" / "blobs"
    blob = store / "ab" / ("ab" * 32)
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"w" * 7000)
    (store / _shared_blobs.SHARED_BLOBS_MARKER_NAME).write_text("1\n")
    links = []
    for repo in ("a/one", "a/two"):
        base = fake_cached_repo(isolated, repo, {"config.json": CFG, "tokenizer.json": b"{}"})
        link = base / "blobs" / "big"
        link.symlink_to(os.path.relpath(blob, link.parent))
        (next((base / "snapshots").iterdir()) / "model.safetensors").symlink_to(link)
        links.append(os.path.relpath(link, isolated / "hub"))
    blob.with_name(blob.name + ".refs").write_text("".join(f"{x}\n" for x in links))
    assert plan_for("a/one").frees < 1000 and plan_for("a/one").note  # a/two still needs the big file
    models.remove_downloaded(next(m for m in models.downloaded_models() if m.model_id == "a/one"))
    assert blob.read_bytes() == b"w" * 7000 and models.is_downloaded(models.parse("a/two"))
    assert plan_for("a/two").frees >= 7000 and not plan_for("a/two").note
    models.remove_downloaded(next(m for m in models.downloaded_models() if m.model_id == "a/two"))
    assert not blob.exists()


def test_failed_removal_is_reported(isolated, monkeypatch):
    fake_cached_repo(isolated, "a/b", {"config.json": CFG, "model.safetensors": b"x", "tokenizer.json": b"{}"})
    (m,) = models.downloaded_models()
    monkeypatch.setattr(models, "_cache_deletion", lambda repo: None, raising=False)
    monkeypatch.setattr("shutil.rmtree", lambda p, **k: (_ for _ in ()).throw(PermissionError(13, "denied", str(p))))
    with pytest.raises(OSError):
        models.remove_downloaded(m)


def test_holds_compares_by_repository(isolated):
    base = fake_cached_repo(isolated, "c/g", {"g-Q8_0.gguf": b"G" * 50, "g-Q4_0.gguf": b"g" * 30})
    (m,) = models.downloaded_models()
    assert m.holds("c/g/g-Q4_0.gguf") and m.holds("c/g/g-Q8_0.gguf")
    assert m.holds(str(next((base / "snapshots").iterdir()) / "g-Q4_0.gguf"))  # opened as a file
    assert not m.holds("c/other/g-Q8_0.gguf") and not m.holds(None) and not m.holds("/somewhere/else")


# ------------------------------------------------------------------ dialogs
@pytest.mark.qt_smoke
def test_models_dialog_lists_and_opens(qtbot, isolated):
    from weightpad.models_dialog import ModelsDialog, remember_recent

    g = isolated / "own.gguf"
    g.write_bytes(b"G" * 100)
    remember_recent(str(g))
    d = ModelsDialog(None, current=None)
    qtbot.addWidget(d)
    rec = [d.rec_list.itemAt(i).widget() for i in range(d.rec_list.count() - 1)]
    assert len(rec) == len(models.CATALOG)
    assert all("Download and open" in [b.text().strip() for b in r.findChildren(type(d.check_btn))] for r in rec)
    assert "On this computer (1)" == d.tabs.tabText(1)
    got = []
    d.open_requested.connect(lambda m, p: got.append(m))
    d.open_path(str(g))
    assert got == [str(g.resolve())]


@pytest.mark.qt_smoke
def test_models_dialog_explains_bad_input(qtbot, isolated):
    from weightpad.models_dialog import ModelsDialog

    d = ModelsDialog(None)
    qtbot.addWidget(d)
    d.link.setText("not a model")
    d.check_link()
    assert not d.add_error.isHidden() and "Hugging Face" in d.add_error.text()
    d.open_path(str(isolated))  # a folder with no model in it
    assert "config.json" in d.add_error.text()


@pytest.mark.qt_smoke
def test_save_dialog(qtbot, isolated, make_store):
    from weightpad.models_dialog import SaveModelDialog

    s = make_store()
    d = SaveModelDialog(s, None, folder=str(isolated / "out"))
    qtbot.addWidget(d)
    # tiny test model has no tokenizer, so .gguf is unavailable and explained
    assert not d.r_gguf.isEnabled() and d.fmt == "folder" and d.gguf_note.text()
    assert d.target == isolated / "out" / "tiny"
    d.name.setText("my model/../x")
    assert d.target.parent == isolated / "out" and "/" not in d.target.name
    (isolated / "out").mkdir()
    d.target.mkdir()
    d._update()
    assert d.ok.text() == "Replace"
    d.name.setText("   ")
    assert not d.ok.isEnabled()
