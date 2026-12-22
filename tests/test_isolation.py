# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""conftest.py keeps every test away from the real home folder, settings and network."""
import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QWidget

from weightpad import system

pytest_plugins = ["pytester"]
CONFTEST = Path(__file__).with_name("conftest.py")


def scratch() -> Path:
    return Path(os.environ["HOME"])


def test_folders_and_settings_are_temporary():
    from huggingface_hub import constants

    assert scratch().name.startswith("home") and "pytest-" in str(scratch())
    for var in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_CACHE_HOME", "HF_HOME"):
        assert Path(os.environ[var]).is_relative_to(scratch()), var
    assert Path(constants.HF_HUB_CACHE).is_relative_to(scratch())
    assert Path(system.settings().fileName()).is_relative_to(scratch())
    out = subprocess.run([sys.executable, "-c", "from huggingface_hub import constants; print(constants.HF_HUB_CACHE)"],
                         capture_output=True, text=True, check=True).stdout.strip()
    assert Path(out).is_relative_to(scratch())


@pytest.mark.parametrize("_round", [1, 2])
def test_settings_do_not_leak_between_tests(_round):
    s = system.settings()
    assert s.value("leak") is None
    s.setValue("leak", True)


@pytest.mark.parametrize("_round", [1, 2])
def test_theme_and_windows_do_not_leak_between_tests(qapp, _round):
    from weightpad import theme

    assert theme.name() == "dark" and not qapp.styleSheet()
    assert not QApplication.topLevelWidgets()
    theme.apply(qapp, "light")
    parent = QWidget()
    parent.show()
    QWidget(parent)
    qapp.kept_by_a_careless_test = parent


def test_local_connections_are_allowed():
    with socket.create_server(("127.0.0.1", 0)) as server:
        with socket.create_connection(server.getsockname(), timeout=2):
            pass


def test_network_use_fails_the_test_even_when_swallowed(pytester):
    pytester.makeconftest(CONFTEST.read_text())
    pytester.makepyfile("""
        import socket, urllib.request

        def test_swallowed():
            try:
                urllib.request.urlopen("https://example.com", timeout=1)
            except Exception:
                pass

        def test_lookup():
            try:
                socket.getaddrinfo("example.com", 80)
            except OSError:
                pass

        def test_by_address():
            try:
                socket.create_connection(("192.0.2.1", 80), timeout=0.2)
            except OSError:
                pass

        def test_innocent():
            pass
    """)
    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    result.assert_outcomes(passed=4, errors=3)
    result.stdout.fnmatch_lines_random(["*tried to use the network: a web address*",
                                        "*tried to use the network: example.com*",
                                        "*tried to use the network: 192.0.2.1*"])


def test_child_processes_have_no_network():
    code = "import urllib.request as r; r.urlopen('https://example.com', timeout=2)"
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode and ("Connection refused" in p.stderr or "WinError 10061" in p.stderr
                             or "timed out" in p.stderr)  # Windows tries a closed port for two seconds
