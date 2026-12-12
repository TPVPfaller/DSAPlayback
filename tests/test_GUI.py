import pytest
import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox
from PySide6.QtGui import QCloseEvent, QImage, QPainter
from main import DSAApplication, DSAView, PSDView, EEGView, SettingsDialog
from config import UserConfig
import config
import main as main_module

import os
import sys
import time

@pytest.fixture(scope="session")
def app():
    """Create the QApplication once for all tests."""
    test_app = QApplication.instance()
    if test_app is None:
        test_app = QApplication(sys.argv)
    return test_app


@pytest.fixture
def dsa_app(qtbot, app):
    """Create a DSAApplication instance for testing."""
    window = DSAApplication()
    qtbot.addWidget(window)
    window.show()
    return window


def test_initial_ui_state(dsa_app):
    """Verify that main views and widgets are initialized and visible as expected."""
    assert isinstance(dsa_app.dsa_view, DSAView)
    assert isinstance(dsa_app.psd_view, PSDView)
    assert isinstance(dsa_app.eeg_view, EEGView)
    # Initial visibility matches toggle defaults
    assert dsa_app.dsa_view.isVisible() is True
    assert dsa_app.psd_view.isVisible() is False
    assert dsa_app.eeg_view.isVisible() is True
    # TopBar widgets exist
    assert hasattr(dsa_app.topbar, "live_btn")
    assert hasattr(dsa_app.topbar, "zoom_slider")
    assert hasattr(dsa_app.topbar, "calibrate_btn")
    assert dsa_app.topbar.zoom_slider.maximum() == dsa_app.topbar.ZOOM_SLIDER_MAX


def test_zoom_slider_has_fine_control_when_zoomed_in(dsa_app):
    max_value = dsa_app.topbar.zoom_slider.maximum()

    dsa_app.topbar.zoom_slider.setValue(max_value - 1)
    almost_min_zoom = dsa_app.dsa_view.display_minutes

    dsa_app.topbar.zoom_slider.setValue(max_value)
    min_zoom = dsa_app.dsa_view.display_minutes

    assert min_zoom == pytest.approx(config.DISPLAY_MINUTES_BOUNDS[0])
    assert almost_min_zoom > min_zoom
    assert almost_min_zoom - min_zoom < 0.01


def test_menu_toggle_views(qtbot, dsa_app):
    """Toggle view visibility via menu actions."""
    dsa_app.action_show_psd.trigger()
    assert dsa_app.psd_view.isVisible() is True

    dsa_app.action_show_dsa.trigger()
    assert dsa_app.dsa_view.isVisible() is False

    dsa_app.action_show_eeg.trigger()
    assert dsa_app.eeg_view.isVisible() is False

    # Toggle back
    dsa_app.action_show_dsa.trigger()
    assert dsa_app.dsa_view.isVisible() is True




def test_settings_dialog_sliders_apply(qtbot, dsa_app):
    """Verify SettingsDialog can apply changes and trigger config callback."""
    dialog = SettingsDialog(dsa_app.user_config, dsa_app._on_config_change)
    qtbot.addWidget(dialog)
    dialog.show()

    # Modify a slider
    window_slider, scale = dialog.sliders["Window (s)"]
    old_value = window_slider.value()
    new_value = old_value + int(scale)
    window_slider.setValue(new_value)

    # Simulate Apply click
    dialog._apply()
    # Config updated
    assert dsa_app.user_config.window_sec == new_value


def test_eeg_view_append_sample(qtbot):
    """Appending a sample adds it to pending queue and eventually renders."""
    conf = UserConfig()
    view = EEGView(conf)
    qtbot.addWidget(view)
    val = 42.0
    view.append_sample(val)
    assert len(view._pending) > 0
    view._pending[0] = (time.perf_counter() - 1.0, val)
    view._render_frame_stable()
    assert view.history[-1] == val


def test_multitaper_menu_action_updates_user_config(dsa_app):
    dsa_app.action_multitaper.trigger()

    assert dsa_app.user_config.use_multitaper is False
    assert dsa_app.player.user_config.use_multitaper is False


def test_file_samples_are_ignored_when_eeg_view_is_hidden(dsa_app, monkeypatch):
    monkeypatch.setattr(dsa_app.player, "is_playing", True)
    dsa_app.eeg_view.hide()

    dsa_app._on_file_samples([1.0, 2.0, 3.0])

    assert len(dsa_app.eeg_view._pending) == 0


def test_menu_has_no_load_data_from_time_entry(dsa_app):
    texts = [
        action.text()
        for menu_action in dsa_app.menuBar().actions()
        if menu_action.menu() is not None
        for action in menu_action.menu().actions()
    ]

    assert "Load EEG File (CSV)" in texts
    assert "Load Data from Time" not in texts


def test_on_config_change_updates_psd_view_ranges(dsa_app):
    dsa_app.psd_view.update(np.ones(len(config.FREQ_BINS), dtype=np.float32))
    new_config = dsa_app.user_config.update(max_freq_hz=30, psd_db_min=-10, psd_db_max=25)

    dsa_app._on_config_change(new_config)

    x_range, y_range = dsa_app.psd_view.viewRange()
    assert dsa_app.psd_view.user_config == new_config
    assert x_range[0] == pytest.approx(config.LOWEST_FREQ_HZ)
    assert x_range[1] == pytest.approx(30)
    assert y_range[0] == pytest.approx(-15)
    assert y_range[1] == pytest.approx(30)


@pytest.mark.parametrize(
    ("reply", "expected_clear_calls"),
    [
        (QMessageBox.StandardButton.No, []),
        (QMessageBox.StandardButton.Yes, ["dsa", "eeg"]),
    ],
)
def test_confirm_clear_data_respects_confirmation_reply(dsa_app, monkeypatch, reply, expected_clear_calls):
    clear_calls = []

    monkeypatch.setattr(dsa_app, "_show_message", lambda *args, **kwargs: reply)
    monkeypatch.setattr(dsa_app.dsa_view, "clear_data", lambda: clear_calls.append("dsa"))
    monkeypatch.setattr(dsa_app.eeg_view, "clear_data", lambda: clear_calls.append("eeg"))

    dsa_app._confirm_clear_data()

    assert clear_calls == expected_clear_calls


def test_eeg_view_stops_render_timer_when_closed(qtbot):
    view = EEGView(UserConfig())
    qtbot.addWidget(view)
    view.show()

    assert view._timer.isActive() is True

    view.close()

    assert view._timer.isActive() is False


def test_close_event_stops_playback_and_timer(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=3)
    assert dsa_app._play_eeg_file(str(path)) is True

    event = QCloseEvent()
    dsa_app.closeEvent(event)

    assert event.isAccepted() is True
    assert dsa_app.player.is_playing is False
    assert dsa_app.status_timer.isActive() is False


def _write_test_eeg_csv(path, seconds=10):
    rate = config.SAMPLE_RATE_HZ
    t = np.arange(int(seconds * rate)) / rate
    values = 50 * np.sin(2 * np.pi * 10 * t)
    lines = []
    for ti, vi in zip(t, values):
        sec = 3600.0 + ti
        lines.append(f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{sec % 60:07.4f},{vi:.3f}")
    path.write_text("\n".join(lines) + "\n")


def test_load_eeg_csv_file_fills_dsa_and_clear_empties_it(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path)

    assert dsa_app._load_eeg_file(str(path)) is True
    assert dsa_app.dsa_view.dsa_buffer.t0 is not None

    dsa_app._clear_data()
    assert dsa_app.dsa_view.dsa_buffer.t0 is None
    assert dsa_app.windowTitle() == main_module.WINDOW_TITLE


def test_loaded_single_channel_dsa_fills_the_view_width(dsa_app, tmp_path, qtbot):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path)
    dsa_app.resize(1400, 900)
    colorbar_width = dsa_app.dsa_view.colorbar.maximumWidth()

    assert dsa_app._load_eeg_file(str(path)) is True
    qtbot.wait(50)

    view = dsa_app.dsa_view
    # The colorbar keeps its own width instead of taking half of the view.
    assert view.colorbar.maximumWidth() == colorbar_width
    assert view.plot.width() > 0.8 * view.width()


def test_play_eeg_csv_file_emits_dsa_columns(dsa_app, tmp_path, qtbot):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=3)

    assert dsa_app._play_eeg_file(str(path)) is True
    assert "Playing eeg.csv" in dsa_app.windowTitle()

    qtbot.waitUntil(lambda: dsa_app.dsa_view.dsa_buffer.t0 is not None, timeout=6000)
    qtbot.waitUntil(lambda: not dsa_app.player.is_playing, timeout=6000)
    assert "Playback finished" in dsa_app.windowTitle()


@pytest.mark.parametrize(("choice", "expected"), [("load", ["load"]), ("play", ["play"]), (None, [])])
def test_open_eeg_file_asks_whether_to_load_or_play(dsa_app, monkeypatch, choice, expected):
    calls = []
    monkeypatch.setattr(dsa_app, "_ask_load_or_play", lambda path: choice)
    monkeypatch.setattr(dsa_app, "_load_eeg_file", lambda path: calls.append("load"))
    monkeypatch.setattr(dsa_app, "_play_eeg_file", lambda path: calls.append("play"))
    monkeypatch.setattr(dsa_app, "_remember_eeg_dir", lambda path: None)

    dsa_app._open_eeg_file("eeg.csv")

    assert calls == expected


def test_dropping_csv_on_dsa_view_emits_file_path(dsa_app, tmp_path, qtbot, monkeypatch):
    from PySide6.QtCore import QMimeData, QPointF, QUrl, Qt
    from PySide6.QtGui import QDropEvent

    # The drop opens the modal Load/Play dialog, which would block the test.
    monkeypatch.setattr(dsa_app, "_ask_load_or_play", lambda p: None)
    path = tmp_path / "eeg.csv"
    path.write_text("20:12:06.2613,-82\n")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path))])
    event = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime,
                       Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)

    with qtbot.waitSignal(dsa_app.dsa_view.eeg_file_dropped, timeout=1000) as blocker:
        dsa_app.dsa_view.dropEvent(event)

    assert len(blocker.args) == 1
    assert os.path.samefile(blocker.args[0], path)


def test_load_eeg_file_reports_errors(dsa_app, tmp_path, monkeypatch):
    path = tmp_path / "eeg.csv"
    path.write_text("garbage\n")
    shown = []
    monkeypatch.setattr(dsa_app, "_show_message", lambda title, text: shown.append(title))

    assert dsa_app._load_eeg_file(str(path)) is False
    assert dsa_app._file_name is None
    assert shown == ["Load Error"]


def test_open_eeg_file_remembers_folder_for_next_file_dialog(dsa_app, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    dsa_app._settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    path = tmp_path / "eeg.csv"
    path.write_text("20:12:06.2613,-82\n")
    monkeypatch.setattr(dsa_app, "_ask_load_or_play", lambda p: "load")
    monkeypatch.setattr(dsa_app, "_load_eeg_file", lambda p: True)

    dsa_app._open_eeg_file(str(path))

    assert os.path.samefile(dsa_app._eeg_start_dir(), tmp_path)


def test_load_single_column_file_asks_for_sample_rate(dsa_app, tmp_path, monkeypatch):
    path = tmp_path / "eeg.csv"
    rate = config.SAMPLE_RATE_HZ
    values = 50 * np.sin(2 * np.pi * 10 * np.arange(10 * rate) / rate)
    path.write_text("\n".join(f"{v:.3f}" for v in values) + "\n")
    asked = []

    def fake_get_double(parent, title, label, value, *args):
        asked.append(value)
        return value, True

    monkeypatch.setattr(main_module.QInputDialog, "getDouble", fake_get_double)

    assert dsa_app._load_eeg_file(str(path)) is True
    assert asked == [400.0]


def test_cancelling_sample_rate_prompt_aborts_play(dsa_app, tmp_path, monkeypatch):
    path = tmp_path / "eeg.csv"
    path.write_text("1\n2\n3\n")
    monkeypatch.setattr(main_module.QInputDialog, "getDouble", lambda *a: (400.0, False))

    assert dsa_app._play_eeg_file(str(path)) is False
    assert dsa_app._file_name is None


def test_load_eeg_file_shorter_than_window_shows_message(dsa_app, tmp_path, monkeypatch):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=1)
    shown = []
    monkeypatch.setattr(dsa_app, "_show_message", lambda title, text: shown.append(title))

    assert dsa_app._load_eeg_file(str(path)) is False
    assert dsa_app._file_name is None
    assert shown == ["Load EEG File"]


def test_load_eeg_file_zooms_to_recording_length(dsa_app, tmp_path, monkeypatch):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=90)
    zooms = []
    monkeypatch.setattr(dsa_app, "_on_zoom_change", zooms.append)

    assert dsa_app._load_eeg_file(str(path)) is True

    assert zooms == [pytest.approx(1.5, abs=0.01)]
    assert "File: eeg.csv" in dsa_app.windowTitle()


def test_play_eeg_file_reports_errors(dsa_app, tmp_path, monkeypatch):
    path = tmp_path / "eeg.csv"
    path.write_text("garbage\n")
    shown = []
    monkeypatch.setattr(dsa_app, "_show_message", lambda title, text: shown.append(title))

    assert dsa_app._play_eeg_file(str(path)) is False
    assert dsa_app._file_name is None
    assert dsa_app.player.is_playing is False
    assert shown == ["Load Error"]


def test_file_samples_are_shown_only_while_playing(dsa_app, tmp_path, monkeypatch):
    appended = []
    monkeypatch.setattr(dsa_app.eeg_view, "append_samples", appended.extend)
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=3)

    assert dsa_app._play_eeg_file(str(path)) is True
    dsa_app._on_file_samples([3.0])
    assert appended == [3.0]

    dsa_app._clear_data()
    dsa_app._on_file_samples([4.0])
    assert appended == [3.0]


def test_clear_data_stops_playback_and_ignores_late_file_columns(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=3)
    assert dsa_app._play_eeg_file(str(path)) is True

    dsa_app._clear_data()

    assert dsa_app.player.is_playing is False
    assert dsa_app.windowTitle() == main_module.WINDOW_TITLE
    dsa_app._on_file_dsa_column(time.time(), np.ones(len(config.FREQ_BINS)), 1)
    assert dsa_app.dsa_view.dsa_buffer.t0 is None


@pytest.mark.parametrize("suffix", [".pdf", ".svg", ".png"])
def test_screenshot_saves_file_of_views_only(dsa_app, tmp_path, monkeypatch, suffix):
    import plotdsa.ui.topbar as topbar_module

    monkeypatch.setattr(topbar_module.TopBar, "_show_screenshot_feedback", lambda *a: None)
    path = str(tmp_path / f"shot{suffix}")

    assert dsa_app.topbar._take_screenshot(path) == path
    assert os.path.getsize(path) > 0

    views = [v for v in (dsa_app.dsa_view, dsa_app.psd_view, dsa_app.eeg_view) if v.isVisible()]
    top = min(v.mapTo(dsa_app, v.rect().topLeft()).y() for v in views)
    assert top >= dsa_app.topbar.mapTo(dsa_app, dsa_app.topbar.rect().bottomLeft()).y()
    if suffix == ".svg":
        width = max(v.width() for v in views)
        height = sum(v.height() for v in views)
        assert f'viewBox="0 0 {width} {height}"' in open(path, encoding="utf-8").read(2000)
    if suffix == ".png":
        from PySide6.QtGui import QImage

        image = QImage(path)
        scale = topbar_module.SCREENSHOT_PNG_SCALE
        assert image.width() == max(v.width() for v in views) * scale
        assert image.height() == sum(v.height() for v in views) * scale
        # No white rows: the background is painted edge to edge.
        assert image.pixelColor(image.width() // 2, image.height() - 1).lightness() < 128


def test_screenshot_cancelled_dialog_saves_nothing(dsa_app, monkeypatch):
    import plotdsa.ui.topbar as topbar_module

    monkeypatch.setattr(topbar_module.QFileDialog, "getSaveFileName", lambda *a, **k: ("", ""))

    assert dsa_app.topbar._take_screenshot() is None


@pytest.mark.parametrize("selected_filter, suffix", [("SVG (*.svg)", ".svg"), ("PNG (*.png)", ".png")])
def test_screenshot_dialog_adds_extension_from_selected_type(dsa_app, tmp_path, monkeypatch, selected_filter, suffix):
    import plotdsa.ui.topbar as topbar_module

    target = str(tmp_path / "shot")
    monkeypatch.setattr(topbar_module.QFileDialog, "getSaveFileName", lambda *a, **k: (target, selected_filter))

    assert dsa_app.topbar._ask_screenshot_path() == target + suffix


def test_pdf_screenshot_stores_dsa_image_lossless(dsa_app, tmp_path, monkeypatch):
    import plotdsa.ui.topbar as topbar_module

    monkeypatch.setattr(topbar_module.TopBar, "_show_screenshot_feedback", lambda *a: None)
    eeg = tmp_path / "eeg.csv"
    _write_test_eeg_csv(eeg)
    assert dsa_app._load_eeg_file(str(eeg)) is True
    path = str(tmp_path / "shot.pdf")

    assert dsa_app.topbar._take_screenshot(path) == path
    raw = open(path, "rb").read()
    assert b"/Subtype /Image" in raw
    assert b"/DCTDecode" not in raw  # JPEG would blur the DSA cells


def test_playback_bar_only_visible_while_playing_a_file(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=10)
    assert dsa_app.playback_bar.isVisible() is False

    assert dsa_app._play_eeg_file(str(path)) is True
    assert dsa_app.playback_bar.isVisible() is True
    assert dsa_app.playback_bar.time_label.text() == "00:00 / 00:10"

    assert dsa_app._load_eeg_file(str(path)) is True
    assert dsa_app.playback_bar.isVisible() is False


def test_playback_bar_pauses_and_resumes_player(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=10)
    dsa_app._play_eeg_file(str(path))

    dsa_app.playback_bar.play_btn.click()
    assert dsa_app.player.is_playing is False
    assert "Paused" in dsa_app.windowTitle()

    dsa_app.playback_bar.play_btn.click()
    assert dsa_app.player.is_playing is True
    assert "Playing" in dsa_app.windowTitle()


def test_dragging_overview_rectangle_seeks_and_rebuilds_dsa(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=30)
    dsa_app._play_eeg_file(str(path))
    dsa_app.playback_bar.play_btn.click()  # pause so the position stays put
    overview = dsa_app.playback_bar.overview

    overview.region.setRegion((10.0, 20.0))  # same signal as finishing a drag
    assert dsa_app.player.position == pytest.approx(20.0)
    assert dsa_app.playback_bar.time_label.text() == "00:20 / 00:30"
    assert dsa_app.dsa_view.dsa_buffer.t0 is not None

    overview.region.setRegion((-5.0, 5.0))
    assert dsa_app.player.position == pytest.approx(5.0)


def test_overview_shows_whole_dsa_and_rectangle_spans_visible_dsa(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=30)
    dsa_app._play_eeg_file(str(path))
    dsa_app.playback_bar.play_btn.click()
    overview = dsa_app.playback_bar.overview

    image = overview.image.image
    assert image.shape[1] == len(dsa_app.dsa_view.freq_bins)
    assert np.isfinite(image[-1]).all()  # precomputed up to the end of the recording

    dsa_app._on_zoom_change(2.0)
    left, right = overview.region.getRegion()
    assert right == pytest.approx(dsa_app.player.position)
    assert right - left == pytest.approx(120.0)


def test_overview_rectangle_follows_panned_dsa(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=30)
    dsa_app._play_eeg_file(str(path))
    dsa_app.playback_bar.play_btn.click()
    dsa_app._seek_playback(30.0)
    dsa_app._on_zoom_change(0.25)
    overview = dsa_app.playback_bar.overview

    dsa_app.dsa_view.pan(-0.5)
    left, right = overview.region.getRegion()
    view_end = dsa_app.dsa_view.t0 + 15.0 - dsa_app._file_t0
    assert right == pytest.approx(view_end)
    assert right < dsa_app.player.position - 5.0
    assert right - left == pytest.approx(15.0)
    assert overview.future_mask.rect().left() == pytest.approx(dsa_app.player.position)

    dsa_app.dsa_view.jump_to_live()
    assert overview.region.getRegion()[1] == pytest.approx(dsa_app.player.position)


def test_overview_rectangle_keeps_size_when_dragging_short_dsa(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=30)
    dsa_app._play_eeg_file(str(path))
    dsa_app.playback_bar.play_btn.click()
    dsa_app._seek_playback(20.0)
    dsa_app._on_zoom_change(1.0)  # 60 s window, only 20 s of DSA: black space on the right
    overview = dsa_app.playback_bar.overview
    before = overview.region.getRegion()

    dsa_app.dsa_view._dragging = True  # mid-drag the view stays out of live mode
    dsa_app.dsa_view.live_mode = False
    dsa_app.dsa_view.update()

    assert overview.region.getRegion() == pytest.approx(before)
    assert before[1] == pytest.approx(dsa_app.player.position)


def test_playback_bar_speed_buttons_change_player_and_eeg_speed(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=10)
    dsa_app._play_eeg_file(str(path))
    bar = dsa_app.playback_bar
    assert bar.speed_label.text() == "1×"

    bar.faster_btn.click()
    bar.faster_btn.click()
    assert dsa_app.player.speed == 4.0
    assert dsa_app.eeg_view._sample_period == pytest.approx(1.0 / (4 * config.SAMPLE_RATE_HZ))
    assert bar.speed_label.text() == "4×"

    for _ in range(10):
        bar.slower_btn.click()
    assert dsa_app.player.speed == 0.25
    assert bar.slower_btn.isEnabled() is False
    assert bar.speed_label.text() == "0.25×"

    dsa_app._play_eeg_file(str(path))  # a new file starts at normal speed
    assert dsa_app.player.speed == 1.0


def test_overview_hides_future_while_playing_and_shows_whole_dsa_when_paused(dsa_app, tmp_path):
    path = tmp_path / "eeg.csv"
    _write_test_eeg_csv(path, seconds=30)
    dsa_app._play_eeg_file(str(path))
    overview = dsa_app.playback_bar.overview
    mask = overview.future_mask

    # Playing: everything from the playhead to the end is covered.
    assert overview.isVisible() is True
    assert mask.isVisible() is True
    assert mask.rect().left() == pytest.approx(dsa_app.player.position)
    assert mask.rect().right() == pytest.approx(dsa_app.player.duration)

    # Paused: the whole DSA, including future data, is shown.
    dsa_app.playback_bar.play_btn.click()
    assert dsa_app.player.is_playing is False
    assert mask.isVisible() is False
    dsa_app._seek_playback(12.0)
    assert mask.isVisible() is False

    # Playing again: the future is covered from the new playhead on.
    dsa_app.playback_bar.play_btn.click()
    assert mask.isVisible() is True
    assert mask.rect().left() == pytest.approx(dsa_app.player.position, abs=0.5)
    assert mask.rect().right() == pytest.approx(30.0)

    # Finished: nothing left to hide, whole DSA shown.
    dsa_app._on_playback_finished()
    assert mask.isVisible() is False


def _wheel(widget, delta_y):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    pos = QPointF(widget.width() / 2, widget.height() / 2)
    event = QWheelEvent(pos, QPointF(widget.mapToGlobal(pos.toPoint())), QPoint(0, 0), QPoint(0, delta_y),
                        Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    widget.wheelEvent(event)
    return event


def test_mouse_wheel_zooms_dsa_and_syncs_zoom_slider(dsa_app):
    start = dsa_app.dsa_view.display_minutes
    slider_start = dsa_app.topbar.zoom_slider.value()

    event = _wheel(dsa_app.dsa_view, 120)
    assert event.isAccepted()
    assert dsa_app.dsa_view.display_minutes == pytest.approx(start / dsa_app.dsa_view.WHEEL_ZOOM_STEP)
    assert dsa_app.topbar.zoom_slider.value() != slider_start

    _wheel(dsa_app.dsa_view, -120)
    assert dsa_app.dsa_view.display_minutes == pytest.approx(start)

    for _ in range(50):
        _wheel(dsa_app.dsa_view, 120)
    assert dsa_app.dsa_view.display_minutes == pytest.approx(config.DISPLAY_MINUTES_BOUNDS[0])


def test_mouse_wheel_steps_eeg_y_range_presets(dsa_app):
    options = config.EEG_Y_RANGE_OPTIONS
    view = dsa_app.eeg_view
    assert view.user_config.eeg_uv_range_max == options[0]

    _wheel(view, 120)  # already at the smallest range
    assert dsa_app.user_config.eeg_uv_range_max == options[0]

    _wheel(view, -60)  # half a notch (trackpad) does nothing yet
    assert dsa_app.user_config.eeg_uv_range_max == options[0]
    event = _wheel(view, -60)
    assert event.isAccepted()
    assert dsa_app.user_config.eeg_uv_range_max == options[1]
    assert view.getViewBox().viewRange()[1] == pytest.approx([-options[1], options[1]])

    for _ in range(5):
        _wheel(view, -120)
    assert dsa_app.user_config.eeg_uv_range_max == options[-1]

    _wheel(view, 120)
    assert dsa_app.user_config.eeg_uv_range_max == options[-2]


def test_mouse_wheel_on_playback_timeline_zooms_dsa(dsa_app):
    start = dsa_app.dsa_view.display_minutes
    event = _wheel(dsa_app.playback_bar.overview, 120)
    assert event.isAccepted()
    assert dsa_app.dsa_view.display_minutes == pytest.approx(start / dsa_app.dsa_view.WHEEL_ZOOM_STEP)
    assert dsa_app.playback_bar._window_width == pytest.approx(dsa_app.dsa_view.display_minutes * 60.0)


def _write_multi_channel_csv(path, n_channels, seconds=10):
    rate = config.SAMPLE_RATE_HZ
    t = np.arange(int(seconds * rate)) / rate
    lines = ["time," + ",".join(f"EEG{ch + 1}" for ch in range(n_channels))]
    for ti in t:
        values = [50 * np.sin(2 * np.pi * (8 + ch) * ti) for ch in range(n_channels)]
        lines.append(f"{ti:.4f}," + ",".join(f"{v:.3f}" for v in values))
    path.write_text("\n".join(lines) + "\n")


def _grid_position(grid, view):
    layout = grid.layout()
    row, col, _, _ = layout.getItemPosition(layout.indexOf(view))
    return row, col


def test_load_multi_channel_file_shows_dsas_above_eegs_in_a_grid(dsa_app, tmp_path, qtbot):
    path = tmp_path / "eeg.csv"
    _write_multi_channel_csv(path, 3)
    dsa_app.resize(1400, 900)
    qtbot.wait(10)

    assert dsa_app._load_eeg_file(str(path)) is True

    dsa_views = [dsa_app.dsa_view] + dsa_app.extra_dsa_views
    eeg_views = [dsa_app.eeg_view] + dsa_app.extra_eeg_views
    assert len(dsa_views) == len(eeg_views) == 3
    # 3 wide cells fit best as 2 columns, 2 rows in each grid.
    # The short row is on top, so every column reaches the bottom row and its time axis.
    assert [_grid_position(dsa_app.dsa_grid, v) for v in dsa_views] == [(0, 0), (1, 0), (1, 1)]
    assert [_grid_position(dsa_app.eeg_grid, v) for v in eeg_views] == [(0, 0), (1, 0), (1, 1)]
    qtbot.waitUntil(lambda: all(v.isVisible() for v in dsa_views + eeg_views), timeout=2000)
    assert dsa_app.dsa_area.geometry().bottom() < dsa_app.eeg_area.geometry().top()
    # The EEG columns line up with the DSA columns (the colorbar's width is kept free).
    for dsa, eeg in zip(dsa_views, eeg_views):
        assert dsa.mapTo(dsa_app, dsa.rect().topLeft()).x() == eeg.mapTo(dsa_app, eeg.rect().topLeft()).x()
        assert dsa.width() == eeg.width()
    assert all(v.width() > v.height() for v in dsa_views)
    assert [v.channel_label.text() for v in dsa_views] == ["EEG1", "EEG2", "EEG3"]
    assert all(v.dsa_buffer.t0 is not None for v in dsa_views)
    # One shared Power colorbar with the DSA settings button on its top right,
    # one EEG settings button in the top right cell.
    assert dsa_app.dsa_colorbar_view.isVisible()
    assert not any(v.colorbar.isVisible() for v in dsa_views)
    gear = dsa_app.dsa_view.settings_button
    assert gear.isVisible() and gear.parentWidget() is dsa_app.dsa_colorbar_view.viewport()
    assert gear.x() + gear.width() > dsa_app.dsa_colorbar_view.width() - 10 and gear.y() < 10
    assert not any(v.settings_button.isVisible() for v in dsa_app.extra_dsa_views)
    # The one EEG settings button sits beside the EEG grid, right below the DSA one.
    eeg_gear = dsa_app.eeg_view.settings_button
    assert eeg_gear.isVisible() and eeg_gear.parentWidget() is dsa_app.eeg_colorbar_spacer
    assert not any(v.settings_button.isVisible() for v in dsa_app.extra_eeg_views)
    assert eeg_gear.mapTo(dsa_app, eeg_gear.rect().topLeft()).x() == gear.mapTo(dsa_app, gear.rect().topLeft()).x()
    # Small gaps between the views over the line colour, no axis titles.
    assert dsa_app.dsa_grid.layout().spacing() == dsa_app.eeg_grid.layout().spacing() == main_module.GRID_SPACING
    assert not dsa_app.dsa_view.freq_axis.label.isVisible()
    # Shared axes so the views touch: y ticks in the left column, time axis in the bottom row,
    # and no extra margins below the top row.
    assert [v.plot.getAxis("left").isVisible() for v in dsa_views] == [True, True, False]
    assert [v.plot.getAxis("bottom").isVisible() for v in dsa_views] == [False, True, True]
    assert [v.ci.layout.getContentsMargins()[1] for v in dsa_views] == [main_module.GRID_TOP_MARGIN, 0, 0]
    # Every row shows its maximum y label, moved just inside its view rather than cut off.
    for view in dsa_views:
        axis = view.plot.getAxis("left")
        if axis.isVisible():
            image = QImage(10, 10, QImage.Format.Format_ARGB32)
            painter = QPainter(image)
            texts = axis.generateDrawSpecs(painter)[2]
            painter.end()
            assert any(text == "47" for _, _, text in texts)
            assert all(rect.top() >= 0 for rect, _, _ in texts)
    assert dsa_app.dsa_colorbar_view.width() == main_module.COLORBAR_WIDTH < 86
    assert dsa_app.dsa_view.freq_axis.width() == dsa_app._grid_axis_width() >= main_module.GRID_LEFT_AXIS_WIDTH

    # Zoom and pan apply to every DSA.
    dsa_app._on_zoom_change(0.05)
    dsa_app.dsa_view.pan(-0.5)
    for view in dsa_app.extra_dsa_views:
        assert view.display_minutes == pytest.approx(0.05)
        assert view.live_mode is False
        assert view.t0 == pytest.approx(dsa_app.dsa_view.t0)

    dsa_app.action_show_eeg.trigger()
    assert not any(v.isVisible() for v in eeg_views)
    dsa_app.action_show_eeg.trigger()

    dsa_app._clear_data()
    assert dsa_app.extra_dsa_views == [] and dsa_app.extra_eeg_views == []
    assert dsa_app.dsa_view.minimumHeight() == config.MIN_DSA_HEIGHT
    assert dsa_app.dsa_view.settings_button.isVisible() and dsa_app.dsa_view.colorbar.isVisible()
    assert dsa_app.dsa_view.settings_button.parentWidget() is dsa_app.dsa_view.viewport()
    assert dsa_app.dsa_view.freq_axis.label.isVisible()
    assert not dsa_app.dsa_colorbar_view.isVisible()
    assert not dsa_app.dsa_view.channel_label.isVisible()


@pytest.mark.parametrize(("n", "width", "height", "columns"), [
    (1, 1300, 400, 1),
    (2, 1300, 400, 2),   # 650 x 400 is closer to the preferred shape than 1300 x 200
    (3, 1300, 400, 2),
    (4, 1300, 400, 2),
    (6, 1300, 400, 3),
    (8, 900, 280, 2),    # 3 columns would be narrower than the minimum width
])
def test_grid_columns_prefer_wide_cells_above_the_minimum_width(n, width, height, columns):
    assert main_module._grid_columns(n, width, height) == columns
    if columns > 1:
        assert width / columns >= main_module.CHANNEL_MIN_WIDTH


def test_many_channels_use_smaller_text_and_fewer_y_ticks(dsa_app, tmp_path, qtbot):
    few, many = tmp_path / "few.csv", tmp_path / "many.csv"
    _write_multi_channel_csv(few, 2, seconds=4)
    _write_multi_channel_csv(many, 5, seconds=4)

    assert dsa_app._load_eeg_file(str(few)) is True
    normal_size = dsa_app.dsa_view.freq_axis.style["tickFont"].pointSize()
    assert dsa_app.dsa_view.freq_axis.tick_spacing == 5.0

    assert dsa_app._load_eeg_file(str(many)) is True
    for view in [dsa_app.dsa_view] + dsa_app.extra_dsa_views:
        assert view.freq_axis.style["tickFont"].pointSize() < normal_size
        assert view.freq_axis.tick_spacing > 5.0
    eeg_axis = dsa_app.eeg_view.getPlotItem().getAxis("left")
    max_uv = dsa_app.user_config.eeg_uv_range_max
    assert [spacing for spacing, _ in eeg_axis._tickSpacing] == [max_uv, max_uv]

    # Scrolling the amplitude re-styles the EEGs but keeps the time axis on the bottom row only.
    eeg_views = [dsa_app.eeg_view] + dsa_app.extra_eeg_views
    bottoms = [v.getPlotItem().getAxis("bottom").isVisible() for v in eeg_views]
    assert bottoms.count(True) < len(eeg_views)
    options = main_module.config.EEG_Y_RANGE_OPTIONS
    new_max = options[(options.index(max_uv) + 1) % len(options)] if max_uv in options else options[0]
    dsa_app.eeg_view._set_eeg_y_max(new_max)
    assert dsa_app.user_config.eeg_uv_range_max == new_max
    assert [v.getPlotItem().getAxis("bottom").isVisible() for v in eeg_views] == bottoms

    # Even at the largest amplitude the top row's EEG shows its bottom (negative) label.
    largest = max(options)
    dsa_app.eeg_view._set_eeg_y_max(largest)
    image = QImage(10, 10, QImage.Format.Format_ARGB32)
    painter = QPainter(image)
    texts = [text for _, _, text in dsa_app.eeg_view.getPlotItem().getAxis("left").generateDrawSpecs(painter)[2]]
    painter.end()
    assert f"-{largest}" in [t.replace("\N{MINUS SIGN}", "-") for t in texts]


def test_play_multi_channel_file_feeds_every_channel(dsa_app, tmp_path, qtbot):
    path = tmp_path / "eeg.csv"
    _write_multi_channel_csv(path, 2, seconds=4)

    assert dsa_app._play_eeg_file(str(path)) is True
    dsa_app._toggle_playback()  # pause
    dsa_app._seek_playback(3.5)

    assert len(dsa_app.extra_dsa_views) == 1
    assert dsa_app.extra_dsa_views[0].dsa_buffer.t0 is not None
    dsa_app._toggle_playback()  # resume
    qtbot.waitUntil(lambda: len(dsa_app.extra_eeg_views[0]._pending) > 0
                    or dsa_app.extra_eeg_views[0].display_head >= 0, timeout=3000)

    # Every channel's sweep line moves in lockstep with the first one.
    eeg_views = [dsa_app.eeg_view] + dsa_app.extra_eeg_views
    qtbot.waitUntil(lambda: dsa_app.eeg_view.display_head > 10, timeout=3000)
    assert len({v.N for v in eeg_views}) == 1
    assert len({v.display_head for v in eeg_views}) == 1
    assert len({v.update_line.pos().x() for v in eeg_views}) == 1


def test_play_resumes_where_a_lower_dsa_was_panned_to(dsa_app, tmp_path, qtbot):
    path = tmp_path / "eeg.csv"
    _write_multi_channel_csv(path, 3, seconds=100)
    assert dsa_app._play_eeg_file(str(path)) is True
    dsa_app._toggle_playback()  # pause
    dsa_app._on_zoom_change(0.5)  # 30 s window
    dsa_app._seek_playback(90)

    # Pan the lower right DSA 20 s into the past, as a mouse drag does.
    lower = dsa_app.extra_dsa_views[-1]
    width = lower._visible_width_sec()
    lower._pan_sec = lower._current_pan_start(width) - 20
    lower.live_mode = False
    lower.update()
    assert not dsa_app.dsa_view.live_mode  # the other DSAs follow

    dsa_app._toggle_playback()  # play
    assert dsa_app.player.is_playing
    assert dsa_app.player.position == pytest.approx(70, abs=2)
    assert all(v.live_mode for v in [dsa_app.dsa_view] + dsa_app.extra_dsa_views)
    dsa_app._toggle_playback()  # pause


def test_channel_grid_cells_are_equal_and_only_lined_after_reloading(dsa_app, tmp_path, qtbot):
    five, two = tmp_path / "five.csv", tmp_path / "two.csv"
    _write_multi_channel_csv(five, 5, seconds=4)
    _write_multi_channel_csv(two, 2, seconds=4)

    assert dsa_app._load_eeg_file(str(five)) is True
    assert dsa_app._load_eeg_file(str(two)) is True  # fewer columns than before
    qtbot.waitUntil(lambda: all(v.isVisible() for v in dsa_app.extra_dsa_views), timeout=2000)

    for grid, views in ((dsa_app.dsa_grid, [dsa_app.dsa_view] + dsa_app.extra_dsa_views),
                        (dsa_app.eeg_grid, [dsa_app.eeg_view] + dsa_app.extra_eeg_views)):
        assert grid.layout().spacing() == main_module.GRID_SPACING
        left, right = (v.geometry() for v in views)
        assert left.right() + 1 + main_module.GRID_SPACING == right.left()  # a small gap between views
        assert left.width() + right.width() + main_module.GRID_SPACING == grid.width()
        # Only the left view has y-axis ticks, yet both plot areas are equally large.
        plot_items = [v.plot if v in dsa_app.extra_dsa_views + [dsa_app.dsa_view] else v.getPlotItem()
                      for v in views]
        assert [p.getAxis("left").isVisible() for p in plot_items] == [True, False]
        boxes = [p.getViewBox().sceneBoundingRect() for p in plot_items]
        assert abs(boxes[0].width() - boxes[1].width()) <= 2
        assert abs(boxes[0].height() - boxes[1].height()) <= 1


@pytest.mark.parametrize("n_channels", [1, 4])
def test_short_window_never_cuts_off_the_bottom_of_the_dsas(dsa_app, tmp_path, qtbot, n_channels):
    # The app always runs in the dark theme, whose frames make the content taller.
    app = QApplication.instance()
    app.setStyleSheet("QAbstractScrollArea { margin: 1px; border: 2px solid #3f4042; }")
    try:
        path = tmp_path / "eeg.csv"
        _write_multi_channel_csv(path, n_channels, seconds=4)
        assert dsa_app._play_eeg_file(str(path)) is True  # the playback bar takes extra height
        dsa_app.player.stop()
        views = [dsa_app.dsa_view] + dsa_app.extra_dsa_views
        qtbot.waitUntil(lambda: all(v.isVisible() for v in views), timeout=2000)

        dsa_app.resize(dsa_app.width(), config.MIN_WINDOW_HEIGHT)
        qtbot.wait(50)
        assert dsa_app.height() >= dsa_app.minimumSizeHint().height()
        for view in views:
            bottom = view.mapTo(dsa_app.dsa_grid, view.rect().bottomLeft()).y()
            assert bottom < dsa_app.dsa_grid.height()  # the time axis and lowest frequencies show
        assert dsa_app.dsa_area.height() >= dsa_app.dsa_area.minimumSizeHint().height()
    finally:
        app.setStyleSheet("")


@pytest.mark.parametrize("n_channels", [4, 10])
def test_short_window_shows_every_dsa_of_a_grid_whole(dsa_app, tmp_path, qtbot, n_channels):
    app = QApplication.instance()
    app.setStyleSheet("QAbstractScrollArea { margin: 1px; border: 2px solid #3f4042; }")
    try:
        path = tmp_path / "eeg.csv"
        _write_multi_channel_csv(path, n_channels, seconds=4)
        assert dsa_app._load_eeg_file(str(path)) is True
        views = [dsa_app.dsa_view] + dsa_app.extra_dsa_views
        qtbot.waitUntil(lambda: all(v.isVisible() for v in views), timeout=2000)

        dsa_app.resize(dsa_app.width(), config.MIN_WINDOW_HEIGHT)
        qtbot.wait(50)
        n_rows = len({v.y() for v in views})
        for view in views:
            # The plot, time axis included, fits inside its view instead of running off its bottom.
            assert view.ci.geometry().bottom() <= view.height()
            # The bottom row's time axis does not squeeze its plot below the others' minimum.
            plot_height = view.plot.vb.sceneBoundingRect().height()
            assert plot_height >= config.MIN_DSA_HEIGHT // n_rows - 2
    finally:
        app.setStyleSheet("")


def test_eeg_settings_popup_in_grid_is_not_clipped_by_its_cell(dsa_app, tmp_path, qtbot):
    path = tmp_path / "four.csv"
    _write_multi_channel_csv(path, 4, seconds=4)
    assert dsa_app._load_eeg_file(str(path)) is True
    views = [dsa_app.eeg_view] + dsa_app.extra_eeg_views
    qtbot.waitUntil(lambda: all(v.isVisible() for v in views), timeout=2000)

    gear_view = dsa_app.eeg_view
    assert gear_view.settings_button.isVisible()
    gear_view._toggle_settings_popup()

    popup = gear_view.settings_popup
    assert popup.isVisible()
    assert popup.parentWidget() is dsa_app  # floats over the neighbouring views
    assert dsa_app.rect().contains(popup.geometry())


def test_dark_theme_frames_do_not_add_gaps_between_grid_views(dsa_app, tmp_path, qtbot):
    # The dark theme gives every scroll area (e.g. QGraphicsView) a margin and a border.
    app = QApplication.instance()
    app.setStyleSheet("QAbstractScrollArea { margin: 1px; border: 2px solid #3f4042; }")
    try:
        path = tmp_path / "two.csv"
        _write_multi_channel_csv(path, 2, seconds=4)
        assert dsa_app._load_eeg_file(str(path)) is True
        views = [dsa_app.dsa_view] + dsa_app.extra_dsa_views + [dsa_app.eeg_view] + dsa_app.extra_eeg_views
        qtbot.waitUntil(lambda: all(v.isVisible() for v in views), timeout=2000)
        for view in views + [dsa_app.dsa_colorbar_view]:
            assert view.frameWidth() == 0
            assert view.viewport().geometry() == view.rect()
    finally:
        app.setStyleSheet("")


def test_overview_rectangle_is_not_clipped_by_a_dark_theme_frame(qtbot):
    from plotdsa.ui.dsa_overview import DSAOverview

    app = QApplication.instance()
    app.setStyleSheet("QAbstractScrollArea { margin: 1px; border: 2px solid #3f4042; }")
    try:
        overview = DSAOverview()
        qtbot.addWidget(overview)
        overview.resize(400, 40)
        overview.show()
        qtbot.waitExposed(overview)
        # pyqtgraph lays the plot out over the whole widget, so the viewport must be as big.
        assert overview.frameWidth() == 0
        assert overview.viewport().geometry() == overview.rect()
        # All four edges come from the rectangle's own paint (the separate edge items, which
        # could be repainted a frame later, are invisible), so they always move together.
        from PySide6.QtCore import Qt
        assert all(line.pen.style() == Qt.PenStyle.NoPen for line in overview.region.lines)
    finally:
        app.setStyleSheet("")


def test_eeg_view_append_samples_matches_sample_by_sample_filtering(qtbot):
    """One filter call per chunk gives the same trace as filtering each sample (incl. settling and gaps)."""
    from scipy.signal import lfilter

    view = EEGView(UserConfig())
    qtbot.addWidget(view)
    rng = np.random.default_rng(0)
    values = (rng.standard_normal(400) * 20).tolist()
    values[120] = float("nan")  # a gap resets the filter and restarts settling
    values[300] = None  # skipped

    expected = []
    zi = np.zeros(len(view._view_filter_b) - 1, dtype=np.float32)
    settle = view._view_filter_settle_samples
    for value in values:
        if value is None:
            continue
        if not np.isfinite(value):
            expected.append(np.nan)
            zi = np.zeros_like(zi)
            settle = view._view_filter_settle_samples
            continue
        out, zi = lfilter(view._view_filter_b, [1.0], np.asarray([value], dtype=np.float32), zi=zi)
        if settle > 0:
            settle -= 1
            expected.append(np.nan)
        else:
            expected.append(float(out[0]))

    view.append_samples(values[:250])
    view.append_samples(values[250:])
    shown = [sample for _, sample in view._pending]
    np.testing.assert_allclose(shown, expected, rtol=1e-5, atol=1e-4, equal_nan=True)
    times = [t for t, _ in view._pending]
    assert all(b > a for a, b in zip(times, times[1:]))
