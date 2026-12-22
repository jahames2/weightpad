# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""Shared by the scripts in this folder."""
from __future__ import annotations

from PySide6.QtWidgets import QMessageBox

import weightpad.main


def on_error(handler) -> None:
    """Call handler(title, text, details) instead of opening an error window, wherever the app would."""
    def replacement(_parent, title, text, details="", action=""):
        handler(title, text, details)
        return False

    weightpad.main.show_error = replacement


def answer_questions() -> None:
    """Nobody is there to click: agree to every question, and discard unsaved edits when asked."""
    yes = staticmethod(lambda *_a, **_k: QMessageBox.Yes)
    QMessageBox.question = QMessageBox.warning = yes

    def click(box):
        discard = [b for b in box.buttons() if box.buttonRole(b) == QMessageBox.DestructiveRole]
        button = discard[0] if discard else box.defaultButton() or box.buttons()[0]
        button.click()
        return box.result()

    QMessageBox.exec = click
