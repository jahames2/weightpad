# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""MainWindow smoke tests in both themes, with a tiny random model (no download)."""
import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from weightpad import system, theme
from weightpad.checks import Check, CheckList

from conftest import build_model
from window_helpers import fresh_theme_bus

pytestmark = pytest.mark.qt_smoke


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    # On Linux NativeFormat == IniFormat, so this keeps the real ~/.config untouched
    QSettings.setPath(QSettings.IniFormat, QSettings.UserScope, str(tmp_path / "config"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    system.settings().clear()
    fresh_theme_bus(monkeypatch)
    yield


@pytest.fixture(params=["dark", "light"])
def window(request, qtbot, qapp):
    from weightpad.main import MainWindow

    theme.apply(qapp, request.param)
    w = MainWindow(autoload=False)
    qtbot.addWidget(w)
    w.resize(1280, 800)
    w.show()
    qtbot.waitExposed(w)
    return w


def load_tiny(w):
    from weightpad.model_store import ModelStore

    s = ModelStore()
    s.attach(build_model(0), None, "tiny")
    w.store.attach(s.model, None, "tiny")
    w._show_model_info()
    w._fill_tree()
    w._refresh_after_edit()


def test_first_run_shows_welcome_and_remembers(window, qtbot):
    assert window.welcome.isVisible()
    window.welcome.close_overlay()
    assert not window.welcome.isVisible()
    assert system.settings().value("ui/welcome_done", False, type=bool)
    window.a_welcome.trigger()
    assert window.welcome.isVisible()


def test_no_model_states(window):
    assert window.grid_panel.stack.currentWidget() is window.grid_panel.empty
    assert not window.a_tools.isEnabled()
    assert "Load a model first" in window.a_tools.toolTip()
    assert not window.a_save.isEnabled()
    assert window.a_open_hf.isEnabled()
    assert window.model_name.text() == "No model open"


def test_toolbar_has_expected_actions(window):
    acts = {a.text() for a in window.toolbar.actions()}
    for needed in ("Save preset…", "Undo", "Redo", "Bulk tools…", "Compare with original", "Save model as…"):
        assert needed in acts
    assert window.open_btn.defaultAction() is window.a_models
    assert window.open_btn.menu() is not None


def test_edit_flow_with_tiny_model(window, qtbot):
    load_tiny(window)
    assert window.a_tools.isEnabled() and not window.a_undo.isEnabled()
    name = next(n for n in window.store.names() if "layers.0.mlp.up_proj" in n)
    window.grid_panel.show_tensor(name)
    window.current_tensor = name
    assert window.grid_panel.stack.currentWidget() is window.grid
    m = window.grid.tmodel
    sel = window.grid.selectionModel()
    sel.select(m.index(0, 0), sel.SelectionFlag.ClearAndSelect)
    window.grid._cells_edit("set", 0.0)
    assert m.is_edited(0, 0)
    assert window.a_undo.isEnabled()
    assert window.edit_count.text() == "1 edit"
    group = window.group_items["Layer 0"]
    from weightpad.widgets import CHIP_ROLE
    assert group.data(CHIP_ROLE) == "1 edited"
    assert "1 number" in window.statusBar().currentMessage()
    # selection summary
    window.grid._emit_summary()
    assert "1 number selected" in window.grid_panel.summary.text()
    window.undo()
    assert not m.is_edited(0, 0)


def test_busy_locks_with_reason(window):
    load_tiny(window)
    lease = window.store.acquire("chat", "A reply is being written")
    assert window.grid.locked
    assert "A reply is being written" in window.a_tools.toolTip()
    lease.release()
    assert not window.grid.locked


def test_theme_toggle_and_persist(window, qapp):
    before = theme.name()
    window._toggle_theme()
    assert theme.name() != before
    assert system.settings().value("ui/theme") == theme.name()
    window.set_theme(before)


def test_search_counts_matches(window):
    load_tiny(window)
    window.search.setText("q_proj")
    assert window.match_count.text() == "4 matching tensors"  # weight + bias in 2 layers
    window.search.clear()
    assert not window.match_count.isVisible()


def test_compare_action_syncs_with_chat(window):
    window.a_compare.setChecked(True)
    assert window.chat.compare.isChecked()
    window.chat.compare.setChecked(False)
    assert not window.a_compare.isChecked()


def test_geometry_saved_on_close(window):
    window._save_ui()
    s = system.settings()
    assert s.value("ui/geometry") is not None and s.value("ui/split") is not None


@pytest.mark.parametrize("name", ["dark", "light"])
def test_palette_text_contrast(name):
    p = theme.PALETTES[name]
    for fg in ("text", "muted", "edited", "zero", "you", "ai", "original", "accent", "danger", "success", "warning"):
        for bg in ("bg", "surface", "surface_alt", "raised"):
            assert theme.contrast(p[fg], p[bg]) >= 4.5, (name, fg, bg)
    assert theme.contrast(p["accent_text"], p["accent"]) >= 4.5
    assert theme.contrast(p["text"], p["selection"]) >= 4.5


def test_heatmap_is_blue_orange():
    for name in ("dark", "light"):
        pos, neg = theme.PALETTES[name]["positive"], theme.PALETTES[name]["negative"]
        from PySide6.QtGui import QColor
        assert QColor(pos).red() > QColor(pos).blue()   # orange-ish
        assert QColor(neg).blue() > QColor(neg).red()   # blue-ish


def test_qapp_exists(qapp):
    assert QApplication.instance() is qapp


# ------------------------------------------------------- one job at a time
def test_everything_waits_for_the_running_job_and_says_why(window):
    load_tiny(window)
    looking = {"go_to_cell", "next_edit", "previous_edit",  # moving around never needs the model
               "experiment_checks", "experiment_blend", "experiment_sweep", "experiment_layers", "experiment_lens",
               "experiment_influence", "experiment_received", "experiment_blind", "experiment_share"}
    ruled = [c for c in window.commands if c.rule and c.id not in looking]
    assert len(ruled) >= 14
    for kind, reason in (("chat", "A reply is being written"), ("load", "A model is being opened"),
                         ("save", "The model is being saved"), ("analysis", "The model is being measured")):
        with window.store.acquire(kind, reason):
            for c in ruled:
                assert not c.action.isEnabled() and reason in c.action.toolTip(), c.id
                assert c.disabled_reason() == reason
            assert not window.open_btn.isEnabled()
            window._fill_examples_menu()
            assert all(not a.isEnabled() and reason in a.toolTip()
                       for a in window.examples_menu.actions() if not a.isSeparator())
        assert window.a_tools.isEnabled() and reason not in window.a_tools.toolTip()


@pytest.mark.parametrize("name", ["model.gguf", "preset.json"])
def test_dropping_a_file_while_saving_does_nothing_but_say_why(window, qtbot, tmp_path, monkeypatch, name):
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    from weightpad import models

    load_tiny(window)
    (tmp_path / name).write_text("{}")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(tmp_path / name))])
    looked = []
    monkeypatch.setattr(models, "local_source", lambda p: looked.append(p))
    monkeypatch.setattr("weightpad.edit_controller.read_preset", lambda p: looked.append(p))
    with window.store.acquire("save", "The model is being saved"):
        window.dropEvent(QDropEvent(QPointF(5, 5), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier))
        qtbot.wait(20)
        assert looked == []
        assert window.statusBar().currentMessage().startswith("The model is being saved")


def test_grid_reads_the_numbers_again_when_the_job_ends(window):
    load_tiny(window)
    name = next(n for n in window.store.names() if "layers.0.mlp.up_proj.weight" in n)
    lease = window.store.acquire("chat", "A reply is being written")
    p = window.store.params[name]
    real, p.data = p.data, p.data * 0 + 9  # Compare has other numbers in place while it answers
    window.center.set_tensor(name)
    p.data = real
    lease.release()
    assert window.grid.tmodel.value(0, 0) == pytest.approx(float(real[0, 0]))


def test_send_is_off_after_closing_the_model(window):
    load_tiny(window)
    window.chat.refresh_state()
    window.chat.input.setText("hello")
    assert window.chat.send_btn.isEnabled()
    window.close_model()
    assert not window.store.loaded and not window.chat.send_btn.isEnabled()


# ------------------------------------------------------------ the window itself
def test_undo_and_redo_actions_work(window):
    load_tiny(window)
    name = next(n for n in window.store.names() if "layers.0.mlp.up_proj.weight" in n)
    before = window.store.params[name].data.clone()
    window.apply_edit({"op": "fill", "targets": [name], "value": 0.0})
    window.a_undo.trigger()
    assert window.store.params[name].data.equal(before) and window.a_redo.isEnabled()
    window.a_redo.trigger()
    assert not window.store.params[name].data.any()


def test_welcome_card_keeps_the_keyboard_and_gives_it_back(window, qtbot):
    from PySide6.QtCore import Qt

    window.welcome.close_overlay()
    window.activateWindow()
    window.search.setFocus()
    qtbot.waitUntil(lambda: window.focusWidget() is window.search)
    window.a_welcome.trigger()
    first, second = window.welcome.break_btn, window.welcome.ok_btn
    assert window.focusWidget() is first
    for key, mod, there in ((Qt.Key_Tab, Qt.NoModifier, second), (Qt.Key_Tab, Qt.NoModifier, first),
                            (Qt.Key_Backtab, Qt.ShiftModifier, second)):
        qtbot.keyClick(window.focusWidget(), key, mod)
        assert window.focusWidget() is there
    window.focus_chat()
    assert window.focusWidget() is first
    qtbot.keyClick(window.focusWidget(), Qt.Key_Escape)
    assert not window.welcome.isVisible() and window.focusWidget() is window.search
    window.focus_chat()
    assert window.focusWidget() is window.chat.input


def test_shortcuts_list_has_every_key_in_the_window(window):
    from PySide6.QtGui import QAction, QKeySequence, QShortcut
    from PySide6.QtWidgets import QLabel

    from weightpad.help_dialogs import HelpWindow

    window.a_shortcuts.trigger()
    shown = [lb.text() for lb in window.findChild(HelpWindow).findChildren(QLabel) if "<table" in lb.text()]
    keys = [a.shortcut() for a in window.findChildren(QAction)] + [s.key() for s in window.findChildren(QShortcut)]
    keys = {k.toString(QKeySequence.NativeText) for k in keys if not k.isEmpty()}
    expected = {"Ctrl+M", "Ctrl+F", "Ctrl+L", "Ctrl+Shift+S", "Ctrl+Shift+W"}
    assert {QKeySequence(k).toString(QKeySequence.NativeText) for k in expected} <= keys  # ⌘M and so on, on a Mac
    for k in keys | {"Delete", "Enter", system.keys("Shift+Enter")}:
        assert f"<b>{k}</b>" in shown[0], k


def test_find_shortcut_goes_to_the_search_box(window, qtbot):
    window.welcome.close_overlay()
    window.a_find.trigger()
    assert window.focusWidget() is window.search


def test_every_tab_has_a_command_and_a_key(window):
    titles = [window.center.tabText(i) for i in range(window.center.count())]
    assert titles == ["Numbers", "What changed", "Stats", "Map", "Experiments"]
    assert window.center.tabBar().isVisible()
    for i, a in enumerate(window.tab_actions):
        a.trigger()
        assert window.center.currentIndex() == i and a.shortcut().toString() == f"Ctrl+{i + 1}"


def test_views_open_tensors_and_cells_in_the_numbers_tab(window):
    load_tiny(window)
    names = window.store.names()
    window.center.setCurrentWidget(window.map)
    window.map.open_tensor.emit(names[3])
    assert window.current_tensor == names[3] and window.center.currentWidget() is window.numbers
    window.center.setCurrentWidget(window.changes)
    name = next(n for n in names if "layers.1.mlp.up_proj.weight" in n)
    window.changes.go_to_cell.emit(name, 7, 4)
    cell = window.grid.currentIndex()
    assert window.current_tensor == name and (cell.row(), cell.column()) == (7, 4)
    assert window.center.currentWidget() is window.numbers


def test_experiments_choose_a_tensor_without_leaving_their_tab(window):
    load_tiny(window)
    window.search.setText("norm")
    name = next(n for n in window.store.names() if "layers.1.mlp.up_proj.weight" in n)
    window.open_experiment("sweep")
    window.experiments.open_tensor.emit(name)
    assert window.center.currentWidget() is window.experiments and window.current_tensor == name
    assert window.search.text() == "" and window.tree.currentIndex().data() == window.tree_items[name].text()
    window.experiments.edit_requested.emit({"op": "fill", "targets": [name], "value": 0.0})
    assert len(window.store.edits) == 1 and window.a_undo.isEnabled()


def test_layer_scores_reach_the_map_and_can_be_cleared(window):
    load_tiny(window)
    window.experiments.scores_changed.emit({0: 0.5, 1: None})
    assert window.map._scores == {0: 0.5, 1: None}
    window.experiments.scores_changed.emit({})
    assert window.map._scores is None


def test_experiments_and_the_report_have_commands(window, monkeypatch):
    load_tiny(window)
    asked = []
    monkeypatch.setattr(window.experiments, "save_report", lambda: asked.append(1))
    for key in ("health", "checks", "blend", "sweep", "layers", "lens", "influence", "received", "blind", "share"):
        window.commands[f"experiment_{key}"].action.trigger()
        assert window.experiments.stack.currentWidget() is window.experiments.pages[key]
    asked_second = []
    monkeypatch.setattr(window.a_compare_with, "trigger", lambda: asked_second.append(1))
    window.experiments.pages["blend"].second_button.click()
    assert asked_second == [1]
    window.experiments.pages["blend"].questions_button.click()
    page = window.experiments.pages["checks"]
    assert window.experiments.stack.currentWidget() is page
    page.show_list(CheckList([Check("Mine?", "says", ["yes"])]))
    assert window.experiments.pages["blend"].questions() == page.wanted()
    window.a_report.trigger()
    assert asked == [1] and window.experiments.stack.currentIndex() == 0


# ------------------------------------------------------------------- room for everything
@pytest.fixture
def large_text(qapp):
    before = qapp.font()
    f = qapp.font()
    f.setPointSizeF(f.pointSizeF() * 1.5)
    qapp.setFont(f)
    yield
    qapp.setFont(before)


def assert_toolbar_is_all_there(w):
    for a in w.toolbar.actions():
        b = w.toolbar.widgetForAction(a)
        assert b.isVisible() and b.geometry().right() < w.toolbar.width(), a.text()


@pytest.mark.parametrize("width", [900, 1000, 1280, 1920])
def test_no_toolbar_button_is_ever_out_of_sight(window, qapp, width):
    window.resize(width, 700)
    qapp.processEvents()
    assert_toolbar_is_all_there(window)
    assert (window.toolbar.button(window.a_tools).toolButtonStyle().name == "ToolButtonTextBesideIcon") or width < 1000


def test_nothing_is_out_of_sight_with_large_text(large_text, qtbot, qapp):
    from weightpad.main import MainWindow

    theme.apply(qapp, "dark")
    w = MainWindow(autoload=False)
    qtbot.addWidget(w)
    w.show()
    for width in (900, 1280):
        w.resize(width, 700)
        qapp.processEvents()
        assert_toolbar_is_all_there(w)
        assert w.chat.mapTo(w, w.chat.rect().topRight()).x() <= w.width()
        for lb in w.welcome.findChildren(type(w.model_info)):  # every word of the tour
            assert lb.height() >= lb.heightForWidth(lb.width()), lb.text()


def test_lines_between_panels_stay_behind_an_open_card(window, qtbot):
    """Qt keeps them on top of everything, so they were drawn across the card."""
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QWidget

    window.welcome.close_overlay()
    window.a_welcome.trigger()
    window.resize(1200, 760)

    def behind():
        order = window.children()  # from the back to the front
        lines = window.findChildren(QWidget, "qt_qmainwindow_extended_splitter", Qt.FindDirectChildrenOnly)
        return lines and all(order.index(line) < order.index(window.welcome) for line in lines)

    qtbot.waitUntil(lambda: bool(behind()), timeout=3000)


def test_a_card_holds_back_the_windows_shortcuts(window, qtbot):
    from PySide6.QtCore import Qt

    window.a_welcome.trigger()
    window.activateWindow()
    qtbot.keyClick(window.focusWidget(), Qt.Key_5, Qt.ControlModifier)
    assert window.center.currentWidget() is window.numbers and window.welcome.isVisible()
    window.welcome.close_overlay()
    qtbot.keyClick(window.focusWidget() or window, Qt.Key_5, Qt.ControlModifier)
    assert window.center.currentWidget() is window.experiments


def test_added_tools_and_banners(window):
    from PySide6.QtWidgets import QLabel

    ran = []
    a = window.add_tool("agents", "Agents…", lambda: ran.append(1), "robot", tip="Let an AI agent help")
    assert a in window.tools_menu.actions() and window.commands["agents"].action is a
    a.trigger()
    assert ran == [1]
    strip = QLabel("An agent is connected")
    window.add_banner(strip)
    strip.show()
    assert strip.mapTo(window, strip.rect().bottomLeft()).y() < window.split.mapTo(window, window.split.pos()).y() + 1


# ----------------------------------------------------------------------------- recent
def test_recent_lists_drop_what_is_gone(window, tmp_path, monkeypatch):
    from weightpad import models

    preset = tmp_path / "mine & yours.json"
    preset.write_text("{}")
    window.edits._recent.add(str(preset))
    window.edits._recent.add(str(tmp_path / "gone.json"))
    window.edits.fill_recent_menu()
    assert [a.text() for a in window.recent_presets_menu.actions()] == ["mine && yours"]
    assert window.edits._recent.all() == [str(preset)]
    monkeypatch.setattr(models, "is_downloaded", lambda src: "gone" not in src.model_id)
    for m in ("a/gone", "a/one", "a/two"):
        window.models._recent.add(m)
    window.models.fill_recent_menu()
    assert [a.toolTip() for a in window.recent_models_menu.actions()] == ["a/two", "a/one"]
    preset.unlink()
    window.edits.fill_recent_menu()
    only = window.recent_presets_menu.actions()
    assert len(only) == 1 and not only[0].isEnabled()


def test_closed_window_is_really_gone(window, qapp):
    import gc
    import weakref

    from PySide6.QtCore import QCoreApplication, QEvent

    from weightpad.main import MainWindow

    w = MainWindow(autoload=False)
    ref, overlay = weakref.ref(w), weakref.ref(w.welcome)
    w.close()
    w.deleteLater()
    del w
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    gc.collect()
    assert ref() is None and overlay() is None


def test_unexpected_problems_reach_the_user(window, monkeypatch, capsys):
    from weightpad import main

    seen = []
    monkeypatch.setattr(main, "show_error", lambda _p, title, text, details="": seen.append((title, details)))
    try:
        raise RuntimeError("surprise")
    except RuntimeError as ex:
        main.report_problem(type(ex), ex, ex.__traceback__)
        main.report_problem(KeyboardInterrupt, KeyboardInterrupt(), None)
    assert len(seen) == 1 and "surprise" in seen[0][1]
