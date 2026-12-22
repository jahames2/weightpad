# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""End-to-end check of the model manager with real downloads (~420 MB, removed at the end).

    QT_QPA_PLATFORM=offscreen python tools/check_models.py

Downloads SmolLM2-135M-Instruct (safetensors) through the Models window, cancels once, downloads
again, opens and edits it, saves it as .gguf (checked against the in-memory model) and as a
folder, reopens both, opens a .gguf straight from a Hugging Face link, then removes everything.
"""
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
CACHE = Path.home() / ".cache"  # not /tmp: often RAM-backed
TMP = Path(tempfile.mkdtemp(prefix="weightpad-models-check-", dir=CACHE))
os.environ["XDG_CONFIG_HOME"] = str(TMP / "config")
os.environ["XDG_DATA_HOME"] = str(TMP / "data")

import torch  # noqa: E402
from PySide6.QtCore import QSettings  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from _common import answer_questions, on_error  # noqa: E402
from weightpad import main as WM, models, models_dialog  # noqa: E402

SMOL = "HuggingFaceTB/SmolLM2-135M-Instruct"
GGUF_LINK = "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF"
results = []


def check(name, ok, info=""):
    results.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (f"  ({info})" if info else ""), flush=True)


def wait(cond, secs=600):
    t = time.time()
    while not cond() and time.time() - t < secs:
        app.processEvents()
        time.sleep(0.05)
    return cond()


def chat_once(w, text="What is 2+2? Answer briefly."):
    w.chat.max_tokens.setValue(24)
    w.chat.input.setText(text)
    w.chat.send()
    wait(lambda: not w.chat.busy(), 120)
    return w.chat.panes["edited"].toPlainText()


app = QApplication(sys.argv)
QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(TMP / "config"))
QSettings("weightpad", "weightpad").setValue("ui/welcome_done", True)
answer_questions()
errors = []
on_error(lambda title, text, details: errors.append((title, text, details[-800:])))
for m in models.downloaded_models():
    if m.model_id in (SMOL,) or m.model_id.startswith("bartowski/SmolLM2-135M"):
        print("note: removing an earlier copy of", m.model_id)
        models.remove_downloaded(m)

try:
    w = WM.MainWindow(autoload=False)
    w.quiet_save = True
    w.show()

    # 1. download with one cancel, through the real dialog and child process
    dlg = models_dialog.ModelsDialog(w, None)
    opened = []
    dlg.open_requested.connect(lambda mid, p: opened.append((mid, p)))
    entry = next(e for e in models.CATALOG if e.model_id == SMOL)
    info = models.HubInfo(models.parse(SMOL), entry.download, entry.params, entry.licence, list(models.HUB_PATTERNS))
    dlg.download(info)
    seen = []
    dlg.job.progress.connect(lambda pct, t: seen.append(pct))
    wait(lambda: models.dir_size(models.repo_cache_dir(SMOL)) > 0, 60)  # cancel mid-download
    was_running = dlg.job.running()
    dlg.cancel_download()
    time.sleep(1)
    app.processEvents()
    left = list((models.repo_cache_dir(SMOL) / "blobs").glob("*.incomplete"))
    check("cancel stops download and cleans up", was_running and dlg.job is None and not left and not opened,
          f"progress seen {max(seen) if seen else None}%, partial files {len(left)}, opened {opened}")
    dlg.download(info)
    wait(lambda: bool(opened), 900)
    check("download finishes and asks to open", opened and opened[0][0] == SMOL, str(opened[:1]))
    check("downloaded copy is found", models.is_downloaded(models.parse(SMOL)))
    dlg.close()

    # 2. open it (Llama-style model) and chat
    w.open_model(SMOL, params=entry.params)
    wait(lambda: w.loader is None, 300)
    check("SmolLM2 opens", w.store.loaded and w.store.model_id == SMOL, str(errors[-1:]))
    reply = chat_once(w)
    check("SmolLM2 chats", len(reply) > 10, reply[-80:].replace("\n", " "))

    # 3. edit, then save as .gguf (both precisions) and compare with the in-memory model
    n = next(x for x in w.store.names() if "layers.3.mlp.down_proj" in x)
    w.apply_edit({"op": "noise", "targets": [n], "strength": 2.0, "seed": 3})
    out = TMP / "saved"
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ids = w.store.tokenizer("The capital of France is", return_tensors="pt").input_ids
    with torch.no_grad():
        ref = w.store.model(ids).logits
    for full in (True, False):
        p = out / f"smol-edited-{'f32' if full else 'f16'}.gguf"
        w.save_model(str(p), "gguf", full)
        wait(lambda: w.exporter is None, 300)
        m2 = AutoModelForCausalLM.from_pretrained(str(out), gguf_file=p.name, dtype=torch.float32)
        t2 = AutoTokenizer.from_pretrained(str(out), gguf_file=p.name)
        with torch.no_grad():
            diff = float((m2(ids).logits - ref).abs().max())
        same_tok = t2("The capital of France is").input_ids == ids[0].tolist()
        check(f".gguf {'F32' if full else 'F16'} matches the edited model", p.exists() and same_tok and
              diff < (1e-4 if full else 0.05), f"{models.gb(p.stat().st_size)}, max logit diff {diff:.2e}")
        del m2

    # 4. save as a folder, replace it, and reopen both saved copies
    f = out / "smol-edited"
    w.save_model(str(f), "folder")
    wait(lambda: w.exporter is None, 300)
    w.save_model(str(f), "folder")  # replacing an existing copy
    wait(lambda: w.exporter is None, 300)
    check("folder save + replace", (f / "config.json").exists() and not list(out.glob(".*partial*")),
          str(errors[-1:]))
    for target in (str(out / "smol-edited-f32.gguf"), str(f)):
        w.open_model(target, confirm=False)
        wait(lambda: w.loader is None, 300)
        with torch.no_grad():
            d = float((w.store.model(ids).logits - ref).abs().max())
        check(f"reopens saved {Path(target).name}", w.store.model_id == str(Path(target).resolve()) and d < 1e-3,
              f"max logit diff {d:.2e}")
    r2 = chat_once(w)
    check("saved copy chats", len(r2) > 10, r2[-60:].replace("\n", " "))

    # 5. a .gguf straight from a Hugging Face link
    dlg = models_dialog.ModelsDialog(w, w.store.model_id, "add")
    opened = []
    dlg.open_requested.connect(lambda mid, p: opened.append((mid, p)))
    dlg.link.setText(GGUF_LINK)
    dlg._auto_download = True
    dlg.check_link()
    wait(lambda: bool(opened) or not dlg.add_error.isHidden(), 900)
    check("GGUF link checks, downloads Q8_0", opened and opened[0][0].endswith("Q8_0.gguf"),
          str(opened[:1]) or dlg.add_error.text())
    dlg.close()
    if opened:
        w.open_model(opened[0][0], confirm=False, params=opened[0][1])
        wait(lambda: w.loader is None, 300)
        check("downloaded .gguf opens", w.store.loaded and w.store.model_id == opened[0][0], str(errors[-1:]))
        r3 = chat_once(w)
        check("downloaded .gguf chats", len(r3) > 10, r3[-60:].replace("\n", " "))

    # 6. list, close and remove
    dlg = models_dialog.ModelsDialog(w, w.store.model_id, "local")
    listed = {m.model_id: m for m in dlg.local_models()}
    check("On this computer lists downloads + opened files",
          SMOL in listed and str(f.resolve()) in listed, ", ".join(sorted(listed))[:300])
    w.close_model()
    check("close model frees it", not w.store.loaded and w.model_name.text() == "No model open")
    for m in list(listed.values()):
        if m.where == "Downloaded" and (m.model_id == SMOL or m.model_id.startswith("bartowski/SmolLM2-135M")):
            dlg.remove(m)
    gone = not models.repo_cache_dir(SMOL).exists() and not models.repo_cache_dir(
        "bartowski/SmolLM2-135M-Instruct-GGUF").exists()
    check("remove deletes the downloads", gone)
    check("Qwen default still downloaded", models.is_downloaded(models.parse(models.DEFAULT_MODEL)))
    dlg.close()
    w.close()
finally:
    shutil.rmtree(TMP, ignore_errors=True)

print("ALL PASSED" if all(results) else f"{results.count(False)} FAILED", f"errors={errors[:2]}")
sys.exit(0 if all(results) else 1)
