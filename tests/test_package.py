# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""What gets installed: the dependency lists agree, the wheel is complete, and a computer that can't
open a window is told why."""
import ast
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from weightpad import __main__ as start
from weightpad import icons, preset_io

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text())


def requirement_lines(name):
    lines = [x.split("#")[0].strip() for x in (ROOT / name).read_text().splitlines()]
    return {canonicalize_name(r.name): r for r in map(Requirement, filter(None, lines))}


def imports(folder):
    """(module, line) for every absolute import in a folder's Python files."""
    for f in sorted((ROOT / folder).glob("*.py")):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node, ast.Import):
                yield from ((a.name, f"{f.name}:{node.lineno}") for a in node.names)
            elif isinstance(node, ast.ImportFrom) and not node.level:
                yield node.module, f"{f.name}:{node.lineno}"
                if node.module == "PySide6":
                    yield from ((f"PySide6.{a.name}", f"{f.name}:{node.lineno}") for a in node.names)


# ---------------------------------------------------------------- dependencies
def test_requirements_txt_is_the_only_list():
    assert "dependencies" not in PYPROJECT["project"] and "dependencies" in PYPROJECT["project"]["dynamic"]
    assert PYPROJECT["tool"]["setuptools"]["dynamic"]["dependencies"] == {"file": ["requirements.txt"]}
    for r in requirement_lines("requirements.txt").values():
        ops = {s.operator for s in r.specifier}
        assert ops == {">=", "<"}, f"{r} needs a lower and an upper limit"


def test_constraints_pin_one_allowed_version_of_everything_we_ask_for():
    pins = requirement_lines("constraints.txt")
    assert all([s.operator for s in r.specifier] == ["=="] for r in pins.values())
    wanted = requirement_lines("requirements.txt") | {
        canonicalize_name(r.name): r for r in map(Requirement, PYPROJECT["project"]["optional-dependencies"]["test"])}
    for name, r in wanted.items():
        version = next(iter(pins[name].specifier)).version
        assert r.specifier.contains(version), f"{name} {version} is outside {r}"


def test_every_import_is_declared():
    declared = set(requirement_lines("requirements.txt")) | {"mcp", "weightpad"}
    declared |= {"psutil"}  # only a fallback for computers without /proc
    known = set(sys.stdlib_module_names) | {"pyside6", "shiboken6"}  # both come with PySide6-Essentials
    missing = {(m, where) for m, where in imports("weightpad")
               if (top := m.split(".")[0].lower()) not in known and canonicalize_name(top) not in declared}
    assert missing == set()


def test_qt_modules_come_with_essentials():
    files = {str(f) for f in importlib.metadata.files("PySide6-Essentials")}
    used = {m.split(".")[1] for folder in ("weightpad", "tests", "tools") for m, _ in imports(folder)
            if m.startswith("PySide6.")}
    assert {"QtCore", "QtGui", "QtWidgets", "QtSvg", "QtTest"} <= used
    for module in used | {"QtNetwork"}:
        assert any(f.startswith(f"PySide6/{module}.") and f.endswith((".so", ".pyd")) for f in files), module


# ----------------------------------------------------------------------- wheel
def test_wheel_works_outside_the_project(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for name in ("pyproject.toml", "requirements.txt", "README.md", "LICENSE", "NOTICE"):
        shutil.copy(ROOT / name, src)
    shutil.copytree(ROOT / "weightpad", src / "weightpad", ignore=shutil.ignore_patterns("__pycache__"))
    build = "import sys; from setuptools import build_meta as b; b.build_wheel(sys.argv[1])"
    subprocess.run([sys.executable, "-c", build, str(tmp_path)], cwd=src, check=True, capture_output=True)
    wheel, = tmp_path.glob("weightpad-*.whl")
    site = tmp_path / "site"
    with zipfile.ZipFile(wheel) as z:
        z.extractall(site)
        meta = next(n for n in z.namelist() if n.endswith("METADATA"))
        requires = [Requirement(x[15:]) for x in z.read(meta).decode().splitlines() if x.startswith("Requires-Dist: ")]
    plain = {canonicalize_name(r.name): r.specifier for r in requires if not r.marker}
    assert plain == {n: r.specifier for n, r in requirement_lines("requirements.txt").items()}

    code = ("import weightpad; from weightpad import icons, preset_io; print(weightpad.__file__);"
            "print(sum((icons.ICON_DIR / f'{n}.svg').is_file() for n in (*icons.ICON_NAMES, 'app')));"
            "print(len(preset_io.example_presets()))")
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env={**os.environ, "PYTHONPATH": str(site)},
                         check=True, capture_output=True, text=True).stdout.splitlines()
    assert Path(out[0]).is_relative_to(site)
    assert out[1:] == [str(len(icons.ICON_NAMES) + 1), str(len(preset_io.example_presets()))]
    assert out[2] != "0"

    points, = site.glob("*.dist-info/entry_points.txt")
    assert "weightpad = weightpad.__main__:main" in points.read_text()


# ------------------------------------------------- a computer that isn't ready
linux_only = pytest.mark.skipif(sys.platform != "linux", reason="only Linux leaves these libraries to the user")


@linux_only
def test_no_problem_when_everything_is_there(monkeypatch):
    monkeypatch.setattr(start, "_loads", lambda lib: True)
    assert start.startup_problem({"DISPLAY": ":0"}) is None
    assert start.startup_problem({"QT_QPA_PLATFORM": "offscreen"}) is None


@linux_only
def test_no_desktop_session():
    assert "no desktop" in start.startup_problem({})


@linux_only
@pytest.mark.parametrize("tool, command", [
    ("apt-get", "sudo apt install libegl1 libgl1 libxcb-cursor0"),
    ("dnf", "sudo dnf install libglvnd-egl libglvnd-glx xcb-util-cursor"),
    ("pacman", "sudo pacman -S libglvnd xcb-util-cursor")])
def test_missing_qt_libraries_name_the_packages(monkeypatch, tool, command):
    gone = {"libEGL.so.1", "libGL.so.1", "libxcb-cursor.so.0"}
    monkeypatch.setattr(start, "_loads", lambda lib: lib not in gone)
    monkeypatch.setattr(start.shutil, "which", lambda name: name if name == tool else None)
    text = start.startup_problem({"DISPLAY": ":0"})
    assert f"    {command}\n" in text and "libxcb-cursor.so.0" in text


@linux_only
@pytest.mark.skipif(not shutil.which("readelf"), reason="readelf isn't installed")
def test_every_library_qt_asks_for_is_checked():
    """A new version of Qt may need another one, and without it people only see a crash."""
    import PySide6

    qt = Path(PySide6.__file__).parent / "Qt"
    ours = {f.name for f in (qt / "lib").iterdir()}
    base = re.compile(r"(ld-linux.*|lib(c|m|dl|rt|pthread|stdc\+\+|gcc_s|z|zstd|resolv|GLX|OpenGL)\.so.*)")
    # these come with the packages that are named already
    along = {"libX11.so.6": "libGL.so.1", "libX11-xcb.so.1": "libEGL.so.1", "libxcb.so.1": "libxcb-cursor.so.0",
             "libxcb-randr.so.0": "libEGL.so.1", "libxcb-render.so.0": "libxcb-cursor.so.0",
             "libxcb-shm.so.0": "libxcb-image.so.0", "libxcb-sync.so.1": "libEGL.so.1",
             "libxcb-xfixes.so.0": "libEGL.so.1", "libxcb-xkb.so.1": "libxkbcommon-x11.so.0",
             "libxcb-util.so.1": "libxcb-image.so.0",
             "libfreetype.so.6": "libfontconfig.so.1", "libbrotlidec.so.1": "libfontconfig.so.1",
             "libbrotlicommon.so.1": "libfontconfig.so.1"}
    for file in [*(qt / "lib" / f"libQt6{n}.so.6" for n in ("Core", "Gui", "Widgets", "Network", "XcbQpa")),
                 qt / "plugins/platforms/libqxcb.so"]:
        out = subprocess.run(["readelf", "-d", str(file)], check=True, capture_output=True, text=True).stdout
        for lib in set(re.findall(r"NEEDED.*\[(.+)\]", out)) - ours:
            assert base.fullmatch(lib) or along.get(lib, lib) in {**start.ALWAYS, **start.X11}, (file.name, lib)


@linux_only
def test_unknown_distribution_still_gets_the_library_names(monkeypatch):
    monkeypatch.setattr(start, "_loads", lambda lib: lib != "libxcb-cursor.so.0")
    monkeypatch.setattr(start.shutil, "which", lambda name: None)
    text = start.startup_problem({"DISPLAY": ":0"})
    assert "libxcb-cursor.so.0" in text and "package manager" in text


@linux_only
def test_x11_libraries_are_not_demanded_on_wayland(monkeypatch):
    monkeypatch.setattr(start, "_loads", lambda lib: "xcb" not in lib)
    assert start.startup_problem({"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0"}) is None
    forced = {"WAYLAND_DISPLAY": "wayland-0", "DISPLAY": ":0", "QT_QPA_PLATFORM": "xcb"}
    assert "libxcb-cursor.so.0" in start.startup_problem(forced)


def test_problem_is_printed_and_the_app_does_not_start(monkeypatch, capsys):
    monkeypatch.setattr(start, "startup_problem", lambda: "Something to install.")
    monkeypatch.setattr(start, "tell_windows", lambda _text: None)  # a box that waits for a click
    monkeypatch.setattr(start.shutil, "which", lambda name: None)
    with pytest.raises(SystemExit) as ex:
        start.main()
    assert ex.value.code == 1
    assert capsys.readouterr().err == "Something to install.\n"
