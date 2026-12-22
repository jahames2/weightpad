# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""run.sh gets from any broken state to a running app. Nothing is downloaded: `python3` is a wrapper
that makes real virtual environments with a pretend pip, which "installs" empty packages."""
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="Windows has WeightPad.bat instead")
PACKAGES = ["torch", "transformers", "accelerate", "huggingface_hub", "gguf", "numpy", "PySide6"]
TOOLS = ["bash", "cat", "chmod", "cksum", "cp", "dirname", "find", "flock", "grep", "mkdir", "mv", "perl", "readlink", "rm",
         "sed", "sleep", "touch"]

FAKE_PIP = f'''
import json, os, sys, time
from pathlib import Path
args, site = sys.argv[1:], Path(__file__).resolve().parents[1]
if args[0] == "--version":
    sys.exit(print("pip 99"))
with open(os.environ["PIP_LOG"], "a") as f:
    f.write(json.dumps(args) + "\\n")
fail = os.environ.get("PIP_FAILS", "")
if fail == "always" or (fail == "constrained" and "constraints.txt" in args):
    sys.exit("ERROR: No matching distribution found")
hiccup = Path(os.environ["PIP_LOG"] + ".hiccup")
if fail == "once" and not hiccup.exists():
    hiccup.touch()
    sys.exit("ERROR: Connection reset by peer")
if os.environ.get("PIP_HANGS"):
    (site / "half-installed").touch()
    time.sleep(60)
for name in ["torch"] if "--no-deps" in args else {PACKAGES}:
    (site / name).mkdir(exist_ok=True)
    (site / name / "__init__.py").touch()
info = site / "torch-9.9.0.dist-info"
info.mkdir(exist_ok=True)
(info / "METADATA").write_text("Metadata-Version: 2.1\\nName: torch\\nVersion: 9.9.0+cpu\\n")
'''

# $OLD_PYTHON: too old. $NO_VENV: Debian without python3-venv. "-m venv" skips the slow real pip.
FAKE_PYTHON = f'''#!/bin/bash
real={shlex.quote(sys.executable)}
[ "$1 $2" != "-m pip" ] || exit 1   # this Python has none; and never let it reach the one running the tests
case "$*" in
  *version_info\\ *) [ -z "$OLD_PYTHON" ] || exit 1 ;;
  *platform.machine*) echo "${{PYTHON_CHIP:-arm64}}"; exit ;;
  *platform*) [ -z "$OLD_PYTHON" ] || {{ echo 3.9.2; exit; }} ;;
  *ensurepip*) [ -z "$NO_VENV" ] || exit 1 ;;
esac
if [ "$1 $2" = "-m venv" ]; then
  echo venv >>"$PIP_LOG"
  [ -z "$VENV_HANGS" ] || {{ mkdir -p "$3/bin"; sleep 60; }}
  "$real" -m venv --without-pip "$3" || exit
  site=$(echo "$3"/lib/python3*/site-packages)
  mkdir "$site/pip" && cp "$FAKE_PIP_FILE" "$site/pip/__main__.py"
  # like the real one, this script holds the folder's full path
  printf '#!/bin/bash\\nexec "%s" -m pip "$@"\\n' "$PWD/$3/bin/python" >"$3/bin/pip" && chmod +x "$3/bin/pip"
  exit
fi
exec "$real" "$@"
'''
KILL = getattr(signal, "SIGKILL", None)  # Windows has none, and skips this file


class Project:
    """A copy of run.sh and what it reads, in a folder of its own, with stub commands on PATH."""

    def __init__(self, tmp_path: Path, folder: str = "weightpad"):
        self.tmp, self.dir = tmp_path, tmp_path / folder
        self.bin, self.home, self.log = tmp_path / "bin", tmp_path / "my home", tmp_path / "pip.log"
        for d in (self.dir / "weightpad", self.bin, self.home):
            d.mkdir(parents=True)
        for name in ("run.sh", "requirements.txt", "constraints.txt"):
            shutil.copy(ROOT / name, self.dir)
        shutil.copytree(ROOT / "packaging", self.dir / "packaging")
        (self.dir / "weightpad" / "__main__.py").write_text(
            "import os, sys; print('APP', os.path.basename(os.getcwd()), sys.argv[1:])")
        (tmp_path / "fake_pip.py").write_text(FAKE_PIP)
        for tool in filter(shutil.which, TOOLS):  # a Mac has no flock
            (self.bin / tool).symlink_to(shutil.which(tool))
        self.stub("python3", FAKE_PYTHON)
        self.stub("apt-get", "#!/bin/bash\n")

    def stub(self, name, text):
        (self.bin / name).write_text(text)
        (self.bin / name).chmod(0o755)

    def env(self, **extra):
        return {"PATH": str(self.bin), "HOME": str(self.home), "PIP_LOG": str(self.log), "LC_ALL": "C.UTF-8", "OSTYPE": "linux-gnu",
                "FAKE_PIP_FILE": str(self.tmp / "fake_pip.py"), **extra}

    def run(self, *args, script=None, **env):
        self.log.write_text("")
        return subprocess.run([str(script or self.dir / "run.sh"), *args], env=self.env(**env), cwd=self.tmp,
                              capture_output=True, text=True, timeout=60)

    def starts(self, *args, **env):
        """Run it, check that the app started, and return what pip and venv were asked to do."""
        r = self.run(*args, **env)
        assert r.returncode == 0, r.stderr
        assert r.stdout.strip() == f"APP {self.dir.name} {list(args)}"
        return self.log.read_text().splitlines()

    def interrupt(self, how, **env):
        """Start a setup that hangs, kill it part-way with signal `how`, as Ctrl+C or a power cut would."""
        self.log.write_text("")
        p = subprocess.Popen([str(self.dir / "run.sh")], env=self.env(**env), start_new_session=True,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        waiting_for = "venv" if "VENV_HANGS" in env else "install"
        deadline = time.time() + 20
        while waiting_for not in self.log.read_text():
            assert time.time() < deadline and p.poll() is None
            time.sleep(0.02)
        time.sleep(0.2)
        os.killpg(p.pid, how)
        return p.communicate(timeout=20)[1], p.returncode


@pytest.fixture
def project(tmp_path):
    return Project(tmp_path)


# ------------------------------------------------------------------ setting up
def test_first_run_installs_then_starts(project):
    r = project.run("--flag", "two words")
    assert r.returncode == 0, r.stderr
    assert r.stdout == "APP weightpad ['--flag', 'two words']\n"
    assert "about 350 MB" in r.stderr and "1.4 GB" in r.stderr
    venv, torch, rest = project.log.read_text().splitlines()
    assert venv == "venv"
    # torch comes from the CPU-only index, and the second step names that exact build so pip can't replace it
    assert "https://download.pytorch.org/whl/cpu" in torch and "torch>=2.6,<3" in torch
    assert '"torch==9.9.0+cpu"' in rest and "requirements.txt" in rest and "--index-url" not in rest
    assert "constraints.txt" in torch and "constraints.txt" in rest


def test_later_runs_install_nothing_and_say_nothing(project):
    project.starts()
    r = project.run()
    assert (r.returncode, r.stderr, project.log.read_text()) == (0, "", "")


def test_an_agent_app_never_starts_a_download(project):
    r = project.run("mcp")
    assert r.returncode == 1 and f"Run {project.dir}/run.sh once" in r.stderr
    assert not r.stdout and not project.log.read_text() and not (project.dir / ".venv").exists()
    project.starts()
    assert project.starts("mcp") == []


def test_checking_does_not_import_the_big_packages(project):
    project.starts()
    for name in PACKAGES:
        init, = project.dir.glob(f".venv/lib/python3*/site-packages/{name}/__init__.py")
        init.write_text("raise SystemExit('imported')")
    assert project.starts() == []


def test_folder_with_spaces_and_odd_characters(tmp_path):
    p = Project(tmp_path, "my $tuff (é) & 'co'")
    p.starts()
    assert p.starts() == []


def test_started_through_a_link(project):
    project.starts()
    link = project.tmp / "wp"
    link.symlink_to(project.dir / "run.sh")
    assert project.run(script=link).stdout == "APP weightpad []\n"


# ------------------------------------------------------------------- repairing
def test_environment_without_pip_is_rebuilt(project):
    """What a missing python3-venv used to leave behind for good."""
    (project.dir / ".venv" / "bin").mkdir(parents=True)
    (project.dir / ".venv" / "bin" / "python").symlink_to(project.bin / "python3")
    assert project.starts()[0] == "venv"
    assert project.starts() == []


def test_environment_from_a_removed_python_is_rebuilt(project):
    project.starts()
    python = project.dir / ".venv" / "bin" / "python"
    python.unlink()
    python.symlink_to("/usr/bin/python3.0")
    old = project.dir / ".venv" / "old-file"
    old.touch()
    assert project.starts()[0] == "venv"
    assert not old.exists()


def test_missing_package_is_installed_again(project):
    project.starts()
    package, = project.dir.glob(".venv/lib/python3*/site-packages/transformers")
    shutil.rmtree(package)
    calls = project.starts()
    assert len(calls) == 2 and "venv" not in calls
    assert project.starts() == []


def test_new_requirements_are_installed_after_an_update(project):
    project.starts()
    req = project.dir / "requirements.txt"
    before = req.stat()
    req.write_text(req.read_text() + "newthing\n")
    os.utime(req, (before.st_atime, before.st_mtime))  # the file's date says nothing after a git checkout
    calls = project.starts()
    assert len(calls) == 2 and "venv" not in calls
    assert project.starts() == []


@pytest.mark.parametrize("how", [signal.SIGINT, KILL])
@pytest.mark.parametrize("where", ["VENV_HANGS", "PIP_HANGS"])
def test_interrupted_setup_starts_over(project, how, where):
    text, code = project.interrupt(how, **{where: "1"})
    if how == signal.SIGINT:
        assert code == 130 and "Run ./run.sh again" in text
    assert project.starts()[0] == "venv"
    assert list(project.dir.glob(".venv/lib/python3*/site-packages/half-installed")) == []
    assert project.starts() == []


def test_failed_download_keeps_what_is_there(project):
    r = project.run(PIP_FAILS="always")
    assert r.returncode == 1 and r.stdout == ""
    assert "no internet connection" in r.stderr and "run ./run.sh again" in r.stderr
    assert "venv" not in project.starts()  # the environment itself was fine


def test_falls_back_when_a_tested_version_does_not_exist_here(project):
    calls = project.starts(PIP_FAILS="constrained")
    assert all("constraints.txt" in c for c in calls[1:3]) and not any("constraints.txt" in c for c in calls[3:])
    assert len(calls) == 5


def test_a_short_network_failure_does_not_lead_to_untested_versions(project):
    calls = project.starts(PIP_FAILS="once")
    assert len(calls) == 4 and all("constraints.txt" in c for c in calls[1:])


@pytest.mark.parametrize("tool", ["flock", "perl"])  # Linux has the first, a Mac only the second
def test_two_setups_at_once(project, tool):
    if not shutil.which(tool):
        pytest.skip(f"needs {tool}")
    for other in {"flock", "perl"} - {tool}:
        (project.bin / other).unlink(missing_ok=True)
    other = subprocess.Popen([str(project.dir / "run.sh")], env=project.env(PIP_HANGS="1"), start_new_session=True,
                             stderr=subprocess.DEVNULL)
    try:
        deadline = time.time() + 20
        while not project.log.exists() or "install" not in project.log.read_text():
            assert time.time() < deadline
            time.sleep(0.02)
        r = project.run()
        assert r.returncode == 1 and "already being set up in another window" in r.stderr
    finally:
        os.killpg(other.pid, KILL)
        other.wait()


def test_moved_folder_keeps_working(project):
    project.starts()
    project.dir = project.dir.rename(project.tmp / "new place")
    assert project.starts() == []


# ------------------------------------------------------- a computer that isn't ready
@pytest.mark.parametrize("tool, command", [
    ("apt-get", "sudo apt install python3.11 python3.11-venv"), ("dnf", "sudo dnf install python3.12"),
    ("pacman", "sudo pacman -S python"), (None, "your system's package manager")])
def test_old_python(project, tool, command):
    (project.bin / "apt-get").unlink()
    if tool:
        project.stub(tool, "#!/bin/bash\n")
    r = project.run(OLD_PYTHON="1")
    assert r.returncode == 1 and r.stdout == ""
    assert "needs Python 3.11 or newer" in r.stderr and "Python 3.9.2" in r.stderr and command in r.stderr
    assert not (project.dir / ".venv").exists()


def test_no_python_at_all(project):
    (project.bin / "python3").unlink()
    r = project.run()
    assert r.returncode == 1 and "needs Python 3.11 or newer." in r.stderr and "sudo apt install" in r.stderr


def test_newer_python_beside_an_old_one_is_used(project):
    project.stub("python3.12", FAKE_PYTHON)
    project.stub("python3", "#!/bin/bash\nexit 1\n")
    assert project.starts()[0] == "venv"


def test_missing_venv_package_then_installed(project):
    r = project.run(NO_VENV="1")
    assert r.returncode == 1
    assert f"sudo apt install python3.{sys.version_info[1]}-venv" in r.stderr
    assert not (project.dir / ".venv").exists()
    project.starts()


# -------------------------------------------------------------------- app menu
def exec_path(desktop: Path) -> str:
    """Undo the Exec quoting the way a desktop does: string escapes, then quotes, then %%."""
    line, = [x for x in desktop.read_text().splitlines() if x.startswith("Exec=")]
    value = line[5:].replace("\\\\", "\\")
    assert value[0] == value[-1] == '"'
    out, chars = "", iter(value[1:-1])
    for c in chars:
        assert c not in '"`$'
        out += next(chars) if c == "\\" else c
    return out.replace("%%", "%")


@pytest.mark.parametrize("folder", ["weightpad", "a b/we\"ird $HOME `x` 100% \\ & 'q' é"])
def test_install_and_remove_desktop(tmp_path, folder):
    p = Project(tmp_path, folder)
    apps, icons = p.home / ".local/share/applications", p.home / ".local/share/icons/hicolor"
    r = p.run("--install-desktop")
    assert r.returncode == 0 and r.stdout == "", r.stderr  # sets up first, and doesn't start the app
    entry = apps / "weightpad.desktop"
    assert exec_path(entry) == str(p.dir / "run.sh")
    assert {"Name=WeightPad", "Icon=weightpad", "StartupWMClass=weightpad"} <= set(entry.read_text().splitlines())
    if shutil.which("desktop-file-validate"):
        subprocess.run(["desktop-file-validate", str(entry)], check=True)
    assert (icons / "scalable/apps/weightpad.svg").is_file() and (icons / "48x48/apps/weightpad.png").is_file()

    theirs = icons / "48x48/apps/other.png"
    theirs.touch()
    r = p.run("--remove-desktop")
    assert r.returncode == 0 and "was removed" in r.stderr
    assert [f for f in p.home.rglob("*") if f.is_file()] == [theirs]
    assert "wasn't in your app menu" in p.run("--remove-desktop").stderr


def test_desktop_entry_respects_xdg_data_home(project):
    data = project.tmp / "data"
    project.run("--install-desktop", XDG_DATA_HOME=str(data))
    assert (data / "applications/weightpad.desktop").is_file()
    assert not list(project.home.rglob("*.desktop"))


def test_menu_entry_follows_a_moved_folder(project):
    project.run("--install-desktop")
    entry = project.home / ".local/share/applications/weightpad.desktop"
    project.dir = project.dir.rename(project.tmp / "new place")
    r = project.run()
    assert "app menu entry was updated" in r.stderr
    assert exec_path(entry) == str(project.dir / "run.sh")
    assert project.run().stderr == ""


def test_menu_entry_of_another_copy_is_left_alone(project):
    project.run("--install-desktop")
    entry = project.home / ".local/share/applications/weightpad.desktop"
    before = entry.read_text()
    shutil.copytree(project.dir, project.tmp / "second copy", symlinks=True)
    project.run(script=project.tmp / "second copy" / "run.sh")
    assert entry.read_text() == before


def test_help_changes_nothing(project):
    r = project.run("--help")
    assert r.returncode == 0 and "--install-desktop" in r.stdout and "--remove-desktop" in r.stdout
    assert not (project.dir / ".venv").exists() and project.log.read_text() == ""


# ------------------------------------------------------------------------ on a Mac
def test_mac_gets_torch_from_pypi(project):
    project.stub("uname", "#!/bin/bash\necho arm64\n")
    asked = [json.loads(x) for x in project.starts(OSTYPE="darwin24") if x.startswith("[")]
    assert len(asked) == 1 and "requirements.txt" in asked[0] and "--index-url" not in asked[0]


def test_intel_mac_is_told_why(project):
    project.stub("uname", "#!/bin/bash\necho x86_64\n")
    r = project.run(OSTYPE="darwin24")
    assert r.returncode == 1 and "Apple chip" in r.stderr and not project.log.read_text()


def test_mac_without_a_new_python(project):
    project.stub("uname", "#!/bin/bash\necho arm64\n")
    (project.bin / "apt-get").unlink()
    r = project.run(OSTYPE="darwin24", OLD_PYTHON="1")
    assert r.returncode == 1 and "python.org/downloads" in r.stderr and "this Mac has Python 3.9.2" in r.stderr
    assert "app menu" not in r.stderr
    assert "WeightPad.command" in project.run("--install-desktop", OSTYPE="darwin24", OLD_PYTHON="").stderr


def test_mac_with_a_python_for_intel_chips(project):
    project.stub("uname", "#!/bin/bash\necho arm64\n")
    r = project.run(OSTYPE="darwin24", PYTHON_CHIP="x86_64")
    assert r.returncode == 1 and "made for Macs with an Intel chip" in r.stderr and not project.log.read_text()


def test_mac_with_homebrew_is_not_told_about_linux(project):
    project.stub("uname", "#!/bin/bash\necho arm64\n")
    (project.bin / "apt-get").unlink()
    project.stub("brew", "#!/bin/bash\n")
    r = project.run(OSTYPE="darwin24", OLD_PYTHON="1")
    assert r.returncode == 1 and "brew install" in r.stderr and "Linux" not in r.stderr


def test_double_click_file_for_macs(project):
    shutil.copy(ROOT / "WeightPad.command", project.dir)
    project.starts()
    r = project.run(script=project.dir / "WeightPad.command")
    assert r.returncode == 0 and r.stdout.startswith("APP")
