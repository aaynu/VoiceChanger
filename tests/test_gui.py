"""The Fluent window and its pages, offscreen, wired to a real EngineBridge on the fake audio backend."""

from __future__ import annotations

import os
import random
import sys
import threading
import time
import types

import numpy as np
import pytest
from PyQt6.QtCore import QCoreApplication, QEvent, QMetaObject, QObject, QPoint, QRect, Q_ARG, Qt, pyqtSignal, qInstallMessageHandler
from PyQt6.QtGui import QKeyEvent
from PyQt6.QtWidgets import QGraphicsOpacityEffect

import appdata
import engine as eng
import hotkeys as hk
from conftest import ITERATIONS, SEEDS

# On Windows the frameless window makes Win32 calls that need a real window handle, so there these tests open real
# windows (and tray notifications) and take a few minutes: they run only with VCOMMS_GUI_TESTS=1. Close V-COMMS first.
pytestmark = pytest.mark.skipif(
    sys.platform == "win32" and os.environ.get("VCOMMS_GUI_TESTS") != "1",
    reason="opens real windows on Windows; set VCOMMS_GUI_TESTS=1 to run",
)


def pump(until=None, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        QCoreApplication.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.002)
    return until is None


def build_window(first_run_done=True):
    import winapp_ui
    from main_window import MainWindow

    settings = appdata.qsettings()
    settings.setValue(winapp_ui.SETUP_DONE_KEY, first_run_done)
    settings.sync()
    window = MainWindow()
    winapp_ui.attach(None, window)
    window.show()
    assert pump(lambda: window.bridge.engine is not None and window.liveView._tiles and window.devicesView.inputCombo.count())
    pump(timeout=0.05)
    return window


def flush_deletes():
    """deleteLater() only runs inside a running event loop, which tests never start: without this every window of
    every test stays alive and qfluentwidgets restyles all of them each time a new window sets the theme colour."""
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete.value)


def close_window(window):
    window.quit_app()
    assert not window.bridge._thread.isRunning()
    window.deleteLater()
    flush_deletes()
    pump(timeout=0.02)


@pytest.fixture(autouse=True)
def slot_exceptions(monkeypatch):
    """Like the app (applog.install_excepthooks): an exception inside a Qt slot is recorded, not a process abort, and
    it fails the test it happened in."""
    import sys

    errors = []
    monkeypatch.setattr(sys, "excepthook", lambda t, v, tb: errors.append(f"{t.__name__}: {v}"))
    yield errors
    pump(timeout=0.02)
    assert errors == [], errors


@pytest.fixture
def window(isolated_home, fake_sd, qapp):
    w = build_window()
    yield w
    close_window(w)


@pytest.fixture
def in_front(window, monkeypatch):
    """The player is in the window (offscreen, and on a test PC with another window in front, Qt says otherwise)."""
    import main_window

    monkeypatch.setattr(main_window.QApplication, "activeWindow", staticmethod(lambda: window))
    monkeypatch.setattr(window, "isActiveWindow", lambda: True)
    return window


def key(widget, qt_key, mods=Qt.KeyboardModifier.NoModifier, vk=0, release=False):
    event = QKeyEvent(QEvent.Type.KeyRelease if release else QEvent.Type.KeyPress, qt_key, mods, 0, vk, 0)
    QCoreApplication.sendEvent(widget, event)


# ------------------------------------------------------------------------------------------------ lifecycle
def test_a_windows_whose_theme_cannot_be_read_is_no_error(qapp, monkeypatch, slot_exceptions):
    """On Windows Server darkdetect has no listener: every start logged an error and showed a message about it."""
    import darkdetect

    import main_window

    def missing(*_):
        raise NotImplementedError()

    monkeypatch.setattr(darkdetect, "listener", missing)
    monkeypatch.setattr(darkdetect, "theme", missing)
    listener = main_window.ThemeListener()
    listener.start()
    assert listener.wait(5000)
    assert slot_exceptions == []


def test_window_builds_and_quits_repeatedly(isolated_home, fake_sd, qapp):
    from qfluentwidgets.common.style_sheet import styleSheetManager

    for _ in range(ITERATIONS):
        w = build_window()
        assert w.windowTitle() == "V-COMMS" and len(w.liveView._tiles) == len(eng.TACTICAL_PRESETS)
        assert w.stackedWidget.currentWidget() is w.liveView
        close_window(w)
        del w
        assert len(styleSheetManager.widgets) == 0, "a closed window was not freed"


def test_close_hides_to_tray_and_restores(window):
    window.close()
    assert not window.isVisible() and window.bridge._thread.isRunning()  # still running in the tray
    window.restore_from_tray()
    pump(lambda: window.isVisible())
    assert window.isVisible()


def test_a_maximized_window_comes_back_maximized(window):
    """showNormal() shrank it each time it came back from the tray, and at a click on the tray icon while it was open."""
    window.showMaximized()
    pump(lambda: window.isMaximized())
    window.restore_from_tray()  # a click on the tray icon, or a second start of V-COMMS
    assert window.isMaximized()
    window.close()
    window.restore_from_tray()
    assert window.isVisible() and window.isMaximized()
    window.showMinimized()
    pump(lambda: window.isMinimized())
    window.restore_from_tray()
    pump(timeout=0.05)
    assert window.isVisible() and not window.isMinimized() and window.isMaximized()
    window.showNormal()
    window.close()
    window.restore_from_tray()
    assert window.isVisible() and not window.isMaximized()


def test_the_place_of_the_window_is_kept_when_windows_shuts_down(window):
    """It was only written down when the window was closed or V-COMMS was left, not at a shutdown with it open."""
    window.resize(1003, 707)
    window.on_session_end()
    window.close()
    other = appdata.qsettings()
    other.sync()
    assert bytes(window.settings.value("window/geometry")) == bytes(window.saveGeometry())


# ------------------------------------------------------------------------------------------------ live page
@pytest.mark.parametrize("seed", SEEDS)
def test_preset_tiles_drive_the_engine(window, seed):
    names = list(eng.TACTICAL_PRESETS)
    name = names[seed % len(names)]
    window.liveView._tiles[name].chosen.emit(name)
    assert pump(lambda: window.bridge.config.active_preset == name)
    assert pump(lambda: window.liveView._tiles[name]._selected)
    assert sum(t._selected for t in window.liveView._tiles.values()) == 1
    assert pump(lambda: window.voiceView.rows["pitch_semitones"].slider.value()
                == int(round(eng.TACTICAL_PRESETS[name].pitch_semitones * 10)))
    in_female = name.startswith("Female")
    assert (window.liveView._tiles[name].parent() is window.liveView.femaleGrid) == in_female


def test_round_trip_readout_names_the_ai_voice_delay(window):
    """The round-trip estimate left out the AI voice's buffering, so it read ~17 ms while teammates heard the AI voice
    about 0.4 s late. The bridge now adds it, and the Live page says where it comes from."""
    live = window.liveView
    base = {"tag": "Deep Shadow (Omen)", "running": True, "in_db": -30.0, "out_db": -30.0, "dsp_ms": 0.3,
            "peak_dsp_ms": 0.4, "load": 0.1, "xruns": 0, "driver_ms": 6.0, "block_ms": 5.33, "block_size": 256}
    live._stats_at = 0.0
    live.update_status({**base, "roundtrip_ms": 17.0, "ai_delay_ms": 0.0})
    assert live.roundtripStat._value == "~17.0 ms" and "AI" not in live.roundtripStat._detail
    live._stats_at = 0.0
    live.update_status({**base, "roundtrip_ms": 417.0, "ai_delay_ms": 400.0})
    assert live.roundtripStat._value == "~417 ms" and live.roundtripStat._detail.endswith("+ 400 ms AI voice")
    # a pitched preset's own delay is named too (it doubled the real round trip, unshown)
    live._stats_at = 0.0
    live.update_status({**base, "roundtrip_ms": 35.0, "ai_delay_ms": 0.0, "fx_delay_ms": 18.0})
    assert live.roundtripStat._value == "~35.0 ms" and live.roundtripStat._detail.endswith("+ 18 ms pitch shift")
    live._stats_at = 0.0
    live.update_status({**base, "roundtrip_ms": 17.0, "ai_delay_ms": 0.0, "fx_delay_ms": 0.0})
    assert "pitch shift" not in live.roundtripStat._detail


def test_ai_switch_dims_presets_without_a_permanent_effect(window):
    live = window.liveView
    assert live.tileGrid.graphicsEffect() is None  # nothing dims the tiles while the AI voice is off
    live.apply_flags({**window.bridge._flags_payload(), "enable_onnx": True})
    effect = live.tileGrid.graphicsEffect()
    assert isinstance(effect, QGraphicsOpacityEffect) and abs(effect.opacity() - 0.38) < 1e-6
    assert not any(t._selected for t in live._tiles.values()) and "Bypassed" in live.presetsTitle.text()
    for _ in range(ITERATIONS):  # repeated updates reuse the effect instead of piling up new ones
        live.apply_flags({**window.bridge._flags_payload(), "enable_onnx": True})
        assert live.tileGrid.graphicsEffect() is effect
    live.apply_flags({**window.bridge._flags_payload(), "enable_onnx": False})
    assert live.tileGrid.graphicsEffect() is None and live.femaleGrid.graphicsEffect() is None


def test_model_row_text(window):
    live = window.liveView
    live.apply_onnx({"path": "C:/m/voice.onnx", "enabled": False, "message": "NEED_HUBERT:RVC model detected!"})
    assert live.modelRow.contentLabel.fullText() == "voice.onnx (needs the HuBERT base model)"
    live.apply_onnx({"path": "C:/m/voice.onnx", "enabled": True, "message": "RVC Loaded on CPU (CPU Accelerated)"})
    assert live.modelRow.contentLabel.fullText() == "voice.onnx (RVC Loaded on CPU (CPU Accelerated))"
    live.apply_onnx({"path": "C:/m/voice.onnx", "enabled": False, "message": "The voice model has an input V-COMMS does not know"})
    assert live.modelRow.contentLabel.fullText() == "voice.onnx"
    live.apply_onnx({"path": "", "enabled": False, "message": ""})
    assert live.modelRow.contentLabel.fullText() == "No model selected."


def test_the_model_picker_opens_where_the_last_model_is(window, tmp_path, monkeypatch):
    """Both voice-model pickers open in the folder of the model picked last. With no model (or once its folder is
    gone) they pass no folder, so Windows opens the one last used there, not the working directory (System32 for an
    app started with Windows)."""
    from PyQt6.QtWidgets import QFileDialog

    from views.widgets import model_folder

    asked = []
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(lambda parent, title, folder, filt: (asked.append(folder), ("", ""))[1]))
    live, settings = window.liveView, window.settingsView

    def pick():
        asked.clear()
        live.modelButton.click()
        settings.modelButton.click()
        return asked

    assert pick() == ["", ""]
    models = tmp_path / "My Models"
    models.mkdir()
    model = models / "voice.onnx"
    model.write_bytes(b"")
    live.apply_onnx({"path": str(model), "enabled": False, "message": ""})
    settings.apply_onnx({"path": str(model), "enabled": False})
    assert pick() == [str(models), str(models)]
    model.unlink()
    models.rmdir()
    assert pick() == ["", ""]
    assert model_folder("") == "" and model_folder("voice.onnx") == ""
    assert model_folder(str(tmp_path / "gone" / "voice.onnx")) == ""


def test_engine_button_and_meters(window, fake_sd):
    live = window.liveView
    live.engineButton.click()
    assert pump(lambda: live._state == "running")
    assert live.engineButton.text() == "Stop audio engine" and window.engineNavItem.text() == "Stop engine"
    stream = [s for s in fake_sd.streams if s.kind == "duplex"][-1]
    for _ in range(ITERATIONS):
        stream.run_block(np.stack([np.full(256, 0.2, np.float32)] * 2, axis=1))
        pump(timeout=0.04)
    assert live.micMeter._level > -40 and live.dspStat._value.endswith("ms")
    live.muteSwitch.setChecked(True)
    assert pump(lambda: window.bridge.config.mic_muted)
    assert pump(lambda: "Muted" in live.statusPill._text)
    live.engineButton.click()
    assert pump(lambda: live._state == "stopped")
    assert live.dspStat._value == "-"


# ------------------------------------------------------------------------------------------------ voice page
@pytest.mark.parametrize("seed", SEEDS)
def test_sliders(window, seed):
    rng = np.random.default_rng(seed)
    voice = window.voiceView
    name = list(voice.rows)[seed % len(voice.rows)]
    row = voice.rows[name]
    # the page applies the start-up values a few rows per 4 ms tick: wait until it shows what the engine has
    assert pump(lambda: not voice._row_queue and not row.differs(getattr(window.bridge.config.current_params, name)))
    target = int(rng.integers(row.slider.minimum(), row.slider.maximum() + 1))
    if target == row.slider.value():  # setValue to the same value emits nothing
        target = row.slider.minimum() if target != row.slider.minimum() else row.slider.maximum()
    row.slider.setValue(target)
    assert pump(lambda: abs(getattr(window.bridge.engine.dsp._snapshot.params, name) - target / row.scale) < 1e-6)
    assert row.valueLabel.text() == row._format(target / row.scale)
    voice.resetButton.click()  # back to the preset: the sliders follow without echoing back to the engine
    preset_value = getattr(eng.TACTICAL_PRESETS[window.bridge.config.active_preset], name)
    assert pump(lambda: row.slider.value() == int(round(preset_value * row.scale)))


@pytest.mark.parametrize("seed", SEEDS)
def test_a_slider_moved_right_after_a_preset_change_stays_where_it_was_put(window, seed):
    """The preset's values had not reached the window yet when the slider was moved: they put it back, and the voice went
    on with the value the player gave it, until the slider was touched again."""
    rnd = random.Random(seed)
    voice, bridge = window.voiceView, window.bridge

    def differ():
        return [name for name, row in voice.rows.items() if row.differs(getattr(bridge.config.current_params, name))]

    assert pump(lambda: not voice._row_queue and not differ())
    for _ in range(6):
        QMetaObject.invokeMethod(bridge, "apply_preset", Qt.ConnectionType.BlockingQueuedConnection,
                                 Q_ARG(str, rnd.choice(list(eng.TACTICAL_PRESETS))))  # its values now wait for the window
        moved = rnd.sample(list(voice.rows), rnd.randint(1, 3))
        for name in moved:
            slider = voice.rows[name].slider
            slider.setValue(rnd.choice([v for v in (slider.minimum(), slider.maximum()) if v != slider.value()]))
        put = {name: voice.rows[name].slider.value() for name in moved}
        if rnd.random() < 0.5:
            pump(timeout=0.03)
            assert {name: voice.rows[name].slider.value() for name in moved} == put
    QMetaObject.invokeMethod(bridge, "_look_at_gate", Qt.ConnectionType.BlockingQueuedConnection)  # (it has every move)
    assert pump(lambda: not bridge._pending and not voice._row_queue)
    pump(timeout=0.05)
    assert differ() == [] and {name: voice.rows[name].slider.value() for name in moved} == put
    voice.resetButton.click()  # an update that was written after the last move puts every slider where it says
    preset = eng.TACTICAL_PRESETS[bridge.config.active_preset]
    assert pump(lambda: not any(row.differs(getattr(preset, name)) for name, row in voice.rows.items()))
    assert differ() == []


# ------------------------------------------------------------------------------------------------ devices page
@pytest.mark.parametrize("seed", SEEDS)
def test_device_boxes(window, seed):
    dv = window.devicesView
    combo = [dv.inputCombo, dv.outputCombo, dv.monitorCombo][seed % 3]
    role = ["input", "output", "monitor"][seed % 3]
    index = seed % combo.count()
    combo.setCurrentIndex(index)
    assert pump(lambda: window.bridge._selected[role] == combo.itemData(index))
    dv.blockCombo.setCurrentIndex(seed % 3)
    assert pump(lambda: window.bridge.config.block_size == (128, 256, 512)[seed % 3])
    dv.gainSlider.setValue((seed % 21) * 5)
    assert pump(lambda: abs(window.bridge.config.monitor_volume - (seed % 21) * 5 / 100) < 1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_pick_while_the_devices_are_read_again_is_the_one_shown_and_used(window, fake_sd, monkeypatch, seed):
    """Picked during Rescan (or while V-COMMS looks for a headset that went away), a microphone was in use from then on,
    and its box showed the old one. With a device plugged in meanwhile, Windows' numbers had moved too, and the click
    picked another device than the one in the list."""
    rng = np.random.default_rng(seed)
    dv, bridge = window.devicesView, window.bridge
    role, combo = [("input", dv.inputCombo), ("output", dv.outputCombo), ("monitor", dv.monitorCombo)][seed % 3]
    scan, reading, go_on = bridge._scan_devices, threading.Event(), threading.Event()

    def slow_scan(refresh=False):
        reading.set()
        assert go_on.wait(10)
        scan(refresh)

    monkeypatch.setattr(bridge, "_scan_devices", slow_scan)
    if seed % 2:  # two devices change places in Windows' list
        a, b = [(0, 5), (1, 4), (2, 4)][seed % 3]
        fake_sd.devices[a], fake_sd.devices[b] = fake_sd.devices[b], fake_sd.devices[a]
    dv.rescanButton.click()
    assert reading.wait(5)
    others = [i for i in range(combo.count()) if i != combo.currentIndex()]
    picks = [int(rng.choice(others)) for _ in range(rng.integers(1, 4))]
    for index in picks:
        combo._onItemClicked(index)
    names = combo.itemText(picks[-1])
    size = int(rng.choice([128, 512]))
    dv.blockCombo.setCurrentIndex(dv.blockCombo.findData(size))
    go_on.set()
    assert pump(lambda: bridge.config.block_size == size)
    QMetaObject.invokeMethod(bridge, "_look_at_gate", Qt.ConnectionType.BlockingQueuedConnection)  # (it is done with all)
    pump(timeout=0.05)
    assert bridge._label_for(role) == names == combo.full_text() == combo.currentText()
    assert combo.currentData() == bridge._selected[role]
    assert dv.blockCombo.currentData() == size


def test_the_volume_moved_right_after_a_switch_stays_where_it_was_put(window):
    """Hear Myself switched on, and its volume moved while the headphones were still being opened: the slider went back,
    and the headphones played at the new volume."""
    dv, bridge = window.devicesView, window.bridge
    assert pump(lambda: dv.gainSlider.value() == round(bridge.config.monitor_volume * 100))
    for flag, volume in (("hear_myself", 30), ("mic_muted", 91), ("hear_myself", 5)):
        QMetaObject.invokeMethod(bridge, "set_flag", Qt.ConnectionType.BlockingQueuedConnection,
                                 Q_ARG(str, flag), Q_ARG(bool, not getattr(bridge.config, flag)))  # its answer now waits
        dv.gainSlider.setValue(volume)
        assert pump(lambda: round(bridge.config.monitor_volume * 100) == volume)
        pump(timeout=0.05)
        assert dv.gainSlider.value() == volume and dv.gainLabel.text() == f"{volume}%"
    assert dv.hearSwitch.isChecked() is bridge.config.hear_myself is False
    QMetaObject.invokeMethod(bridge, "reset_all", Qt.ConnectionType.BlockingQueuedConnection, Q_ARG(bool, False))
    assert pump(lambda: dv.gainSlider.value() == round(eng.AppConfig().monitor_volume * 100))  # written after the last move


def test_an_open_list_of_devices_closes_when_the_devices_change(window):
    """A headset came back while the player was choosing: a click in the list still open picked by the place in it."""
    dv = window.devicesView
    data = dict(window.bridge._devices_payload())
    for combo, key in ((dv.inputCombo, "inputs"), (dv.outputCombo, "outputs")):
        combo._showComboMenu()
        dv.apply_devices(data)
        assert combo.dropMenu is not None  # nothing new: it stays open
        dv.apply_devices({**data, key: [(99, "Headset (USB) [Windows WASAPI]")] + list(data[key])})
        assert combo.dropMenu is None and combo.itemData(0) == 99
        assert combo.currentText() == dict(data[key])[data["selected"]["input" if key == "inputs" else "output"]]
        dv.apply_devices(data)


LONG_MESSAGES = [
    ("Your team hears the noise of your room", "Microphone (Realtek Audio) picks up a steady noise (a fan, the PC, hum) that is "
     "louder than the noise gate, so it goes out all the time. Press Fit to my voice on the Voice page and talk for a few "
     "seconds: it sets the gate over the noise."),
    ("Audio path test: the cable was not checked", "The output device is not VB-CABLE. VALORANT only hears you through a "
     "virtual cable."),
    ("Your output device isn't connected", "V-COMMS is using Lautsprecher (High Definition Audio Device) instead of CABLE Input "
     "(VB-Audio Virtual Cable). Once it is connected, stop and start the audio engine to go back to it."),
    ("Profile saved", "a.json"),
    ("Couldn't load the profile", "C:\\Users\\player\\Documents\\" + "a_name_without_any_space_in_it_" * 6 + ".json"),
]


@pytest.mark.parametrize("seed", SEEDS)
def test_a_message_fits_into_the_window(window, seed):
    """Its lines broke after a number of letters: next to a longer title their ends and the close button lay outside a small
    window. The message could not be read, and stayed in the way."""
    rng = np.random.default_rng(seed)

    def check():
        pump(timeout=0.03)
        for bar in window.toasts._bars:
            box, label = bar.geometry(), bar.contentLabel
            assert box.left() > window.navigationInterface.geometry().right(), (window.width(), bar.title, box)
            assert box.right() < window.width(), (window.width(), bar.title, box)
            assert bar.rect().contains(bar.closeButton.geometry()) and bar.rect().contains(label.geometry())
            text = label.fontMetrics().boundingRect(0, 0, label.width(), 5000, Qt.TextFlag.TextWordWrap.value, label.text())
            assert 0 <= label.height() - text.height() < 5 and label.text().replace("\u200b", "") == bar.content
            words = label.text().replace("\u200b", " ").split()  # (no line of it goes on past the edge)
            assert max(label.fontMetrics().horizontalAdvance(word) for word in words) <= label.width()
            assert label.geometry().left() > bar.titleLabel.geometry().right()

    widths = [window.minimumWidth(), 1100, int(rng.integers(window.minimumWidth(), 1700))]
    window.resize(int(rng.choice(widths)), 800)
    pump(timeout=0.03)
    for i in rng.permutation(len(LONG_MESSAGES))[:4]:
        window.toasts.show(str(rng.choice(["info", "warning", "error", "success"])), *LONG_MESSAGES[i], 20_000)
    assert len(window.toasts._bars) == 4
    check()
    for width in rng.permutation(widths):  # the window is made smaller or larger while they are up
        window.resize(int(width), 800)
        check()


def test_a_message_covers_neither_the_navigation_nor_the_page_s_buttons(window):
    """"Press Fit to my voice on the Voice page" lay over both the way to that page and the button."""
    seen = set()
    for size in ((window.minimumWidth(), window.minimumHeight()), (1100, 780)):
        window.resize(*size)
        for page in (window.liveView, window.voiceView, window.devicesView, window.settingsView):
            window.switchTo(page)
            window.toasts.show("warning", *LONG_MESSAGES[0], 20_000)
            pump(timeout=0.4)  # (the navigation folds up or opens)
            places = [QRect(w.mapTo(window, QPoint()), w.size()) for w in (window.navigationInterface, page.titleLabel, *(
                page.actions.itemAt(i).widget() for i in range(page.actions.count()))) if w is not None and w.isVisible()]
            seen.add(len(places))
            bar = window.toasts._bars[-1].geometry()
            assert not any(bar.intersects(place) for place in places), (page.objectName(), size, bar, places)
            assert window.rect().contains(bar)
    assert max(seen) >= 5  # the navigation, the title and the Voice page's three buttons


def test_a_message_without_a_text_is_as_large_as_its_title(window):
    """"Audio path test passed": the empty text was to be -1 px high, which Qt refused with a warning."""
    said = []
    before = qInstallMessageHandler(lambda kind, context, text: said.append(text))
    try:
        window.toasts.show("success", "Audio path test passed", "")
        pump(timeout=0.05)
        window.resize(window.minimumWidth(), 700)
        pump(timeout=0.05)
    finally:
        qInstallMessageHandler(before)
    assert not [text for text in said if "Negative sizes" in text]
    bar = window.toasts._bars[-1]
    title, cross = bar.titleLabel.geometry(), bar.closeButton.geometry()
    assert title.right() < cross.left() and bar.rect().contains(cross) and bar.width() < 400 and bar.height() < 70


def test_a_long_message_stays_long_enough_to_be_read(in_front):
    """All went after 8 seconds, or 4: also one of 270 letters with what to do in it."""
    window = in_front

    def stays(level, title, text):
        window.show_notification({"level": level, "title": title, "text": text})
        return next(b for b in window.toasts._bars if b.title == title).expiry.interval()

    letters = sum(map(len, LONG_MESSAGES[0]))
    assert 50 * letters < stays("warning", *LONG_MESSAGES[0]) < 100 * letters
    assert 50 * letters < stays("info", "I" + LONG_MESSAGES[0][0][1:], LONG_MESSAGES[0][1]) < 100 * letters
    assert stays("warning", "Short", "x") == 8000 and stays("info", "Shorter", "x") == 4000
    for bar in list(window.toasts._bars):
        bar.close()
    window.showMinimized()  # behind the game: from when the player is back
    window.show_notification({"level": "warning", "title": LONG_MESSAGES[0][0], "text": LONG_MESSAGES[0][1]})
    window.show_notification({"level": "warning", "title": "Short", "text": "x"})
    window.showNormal()
    window._sync_telemetry()
    times = {b.title: b.expiry.interval() for b in window.toasts._bars}
    assert 50 * letters < times[LONG_MESSAGES[0][0]] < 100 * letters and times["Short"] == 8000


def test_every_page_fits_into_a_small_window(window):
    """With the results of an audio path test on it the Devices page was 1060 px wide in any window: the device boxes
    were out of sight in a small one."""
    dv = window.devicesView
    results = {"passed": True, "cable_checked": False, "steps": [
        {"stage": "Mic", "status": "pass", "text": "peak -12.3 dBFS."},
        {"stage": "DSP", "status": "warn", "text": LONG_MESSAGES[0][1]},
        {"stage": "Cable", "status": "skip", "text": LONG_MESSAGES[2][1]}]}
    window.switchTo(dv)
    window.resize(1200, 800)
    dv.show_path_test_result(results)
    pump(timeout=0.1)
    for width in (window.minimumWidth(), 1000, window.minimumWidth()):
        window.resize(width, 800)
        for page in (window.liveView, window.voiceView, window.settingsView, dv):
            window.switchTo(page)
            pump(timeout=0.15)
            assert page.widget().width() <= page.viewport().width(), (page.objectName(), width)
        for combo in (dv.inputCombo, dv.outputCombo, dv.monitorCombo, dv.blockCombo):
            assert combo.mapTo(dv, combo.rect().topRight()).x() < dv.viewport().width()
        assert dv.resultsLayout.count() == 4
        for i in range(4):
            label = dv.resultsLayout.itemAt(i).widget().contentLabel
            assert label.height() >= label.heightForWidth(label.width()) and label.width() > 150
        dv.show_path_test_result(results)


def test_buffer_box_shows_a_profiles_own_size(window):
    """For a profile's 1024-sample buffer the box fell back to showing 256 while the engine used 1024."""
    dv = window.devicesView
    data = window.bridge._devices_payload()
    dv.apply_devices({**data, "block_size": 1024, "block_sizes": [128, 256, 512, 1024]})
    assert dv.blockCombo.currentData() == 1024 and dv.blockCombo.currentText().startswith("1024 samples")
    dv.apply_devices({**data, "block_size": 512, "block_sizes": [128, 256, 512]})
    assert dv.blockCombo.currentData() == 512 and dv.blockCombo.count() == 3


def test_path_test_results_render(window, fake_sd):
    fake_sd.rec_result = (0.2 * np.sin(2 * np.pi * 300 * np.arange(96000) / 48000)).astype(np.float32)
    fake_sd.playrec_fn = lambda sent: sent * 0.9
    window.devicesView.testButton.click()
    assert pump(lambda: window.devicesView.resultsLayout.count() == 4, timeout=20)  # summary + 3 stages
    assert window.devicesView.testButton.isEnabled()


def test_first_run_setup_steps(window, fake_sd, monkeypatch):
    """The first-run setup had no test at all. Each step's text, icon and button follow what Windows reports, the mic
    picked there is the Devices page's mic, and the test step follows the real test."""
    import firstrun
    import winintegration as wi

    opened = []
    monkeypatch.setattr(wi, "open_uri", lambda uri: opened.append(uri) or True)
    monkeypatch.setattr(wi, "mic_privacy", lambda: "desktop_apps_off")
    monkeypatch.setattr(wi, "cable_status", lambda: {"input": "ok", "output": "disabled"})
    dialog = firstrun.FirstRunDialog(window)
    dv = window.devicesView
    try:
        mics = [dialog.micCombo.itemText(i) for i in range(dialog.micCombo.count())]
        assert mics and not [m for m in mics if "CABLE" in m.upper()]  # CABLE Output is never offered as the mic
        dialog.micCombo.setCurrentIndex(len(mics) - 1)
        assert dv.inputCombo.currentText() == mics[-1]  # chosen here = chosen on the Devices page
        assert pump(lambda: window.bridge._selected["input"] is not None)

        assert "desktop apps" in dialog.privacyText.text() and not dialog.privacyButton.isHidden()
        dialog.privacyButton.click()
        assert "turned off" in dialog.cableText.text()
        dialog.cableButton.click()
        monkeypatch.setattr(wi, "cable_status", lambda: {"input": "missing", "output": "missing"})
        dialog.refresh()
        assert "isn't installed" in dialog.cableText.text() and dialog.cableButton.text() == "Get VB-CABLE"
        dialog.cableButton.click()
        assert opened == [wi.PRIVACY_MIC_URI, wi.SOUND_SETTINGS_URI, wi.VB_CABLE_URL]
        monkeypatch.setattr(wi, "mic_privacy", lambda: "ok")
        monkeypatch.setattr(wi, "cable_status", lambda: {"input": "ok", "output": "ok"})
        dialog.refresh()
        assert dialog.privacyButton.isHidden() and dialog.cableText.text().startswith("CABLE Input found")
        assert '"CABLE Output (VB-Audio Virtual Cable)"' in dialog.valorantText.text()
        here = {"input": "ok", "output": "ok", "input_name": "CABLE-A Input", "output_name": "CABLE-A Output",
                "output_label": "CABLE-A Output (VB-Audio Cable A)", "voicemeeter": "ok"}
        monkeypatch.setattr(wi, "cable_status", lambda: here)
        dialog.refresh()
        assert dialog.cableText.text().startswith("CABLE-A Input found") and "on CABLE-A Output." in dialog.cableText.text()
        assert '"CABLE-A Output (VB-Audio Cable A)"' in dialog.valorantText.text()
        here.update(input="missing", output="missing", input_name="", output_name="", output_label="")
        dialog.refresh()
        assert dialog.cableText.text().startswith("VoiceMeeter found") and "VoiceMeeter output" in dialog.valorantText.text()
        assert dialog.cableButton.text() == "Get VB-CABLE"
        monkeypatch.setattr(wi, "cable_status", lambda: {"input": "ok", "output": "ok"})
        dialog.refresh()
        assert dialog.cableButton.text() == "Check again"

        window.liveView.engineButton.click()  # the test needs the devices to itself
        assert pump(lambda: not dialog.testButton.isEnabled())
        assert dialog.testText.text().startswith("Stop the audio engine")
        assert pump(lambda: window.liveView.engineButton.isEnabled())  # not while it says "Starting…"
        window.liveView.engineButton.click()
        assert pump(lambda: dialog.testButton.isEnabled())
        assert dialog.testText.text().startswith("Records 2 seconds")  # no longer "Stop the audio engine"

        fake_sd.rec_result = (0.2 * np.sin(2 * np.pi * 300 * np.arange(96000) / 48000)).astype(np.float32)
        fake_sd.playrec_fn = lambda sent: sent * 0.9
        before = dialog.testText.text()
        dialog.testButton.click()
        assert pump(lambda: dialog.testText.text().startswith("Passed"), timeout=20)
        assert before != dialog.testText.text() and dialog.testButton.isEnabled()

        # a test the bridge turns down (the engine was started from a hotkey meanwhile) never says "Testing"
        window.liveView.engineButton.click()
        assert pump(lambda: not dialog.testButton.isEnabled())
        dialog._run_test()
        pump(timeout=0.3)
        assert dialog.testText.text().startswith("Passed")  # what the last test found is still there
        window.liveView.engineButton.click()
        assert pump(lambda: window.liveView._state == "stopped")
    finally:
        dialog.done(0)
        dialog.deleteLater()


# ------------------------------------------------------------------------------------------------ settings page
@pytest.mark.parametrize("seed", SEEDS)
def test_hotkey_editor(window, seed):
    sv = window.settingsView
    action = hk.ACTIONS[seed % len(hk.ACTIONS)].id
    row, editor, _ = sv._hotkey_rows[action]
    captured = []
    sv.hotkeyCaptureRequested.connect(captured.append)
    editor.button.click()
    assert captured == [action] and editor._waiting
    sv.begin_hotkey_listening(action)  # what the bridge sends once the listener has switched everything off
    assert editor._listening and editor.chip._text == "Press the new keys"
    key(editor, Qt.Key.Key_Control, Qt.KeyboardModifier.ControlModifier)
    assert editor.chip._text == "Ctrl + …"
    outcome = seed % 3
    chosen, cleared, cancelled = [], [], []
    editor.combinationChosen.connect(lambda *a: chosen.append(a))
    editor.cleared.connect(cleared.append)
    editor.cancelled.connect(cancelled.append)
    if outcome == 0:
        key(editor, Qt.Key.Key_F5, Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.ShiftModifier, vk=0x74)
        assert chosen == [(action, hk.MOD_CONTROL | hk.MOD_SHIFT, 0x74)]
        assert pump(lambda: window.bridge.config.hotkeys[action] == "Ctrl+Shift+F5")
    elif outcome == 1:
        key(editor, Qt.Key.Key_Backspace)
        assert cleared == [action]
        assert pump(lambda: window.bridge.config.hotkeys[action] == "")
    else:
        key(editor, Qt.Key.Key_Escape)
        assert cancelled == [action]
    assert not editor.active and editor.button.text() == "Change"


def test_the_ai_voice_hotkey_has_a_row_and_shows_on_the_live_page(window):
    sv, lv = window.settingsView, window.liveView
    row, editor, detail = sv._hotkey_rows["ai_voice"]
    assert row.titleLabel.text() == "AI voice toggle" and "Not set until you pick one" in detail
    assert editor.chip._text == "Not set"
    assert pump(lambda: "No hotkey is set" in lv.onnxSwitch.toolTip())
    window.bridge.hotkeys_changed.emit({**window.bridge._hotkeys_payload(), "items": [
        {"id": "ai_voice", "text": "Ctrl + Alt + F11", "bound": True, "registered": True, "conflict": ""}]})
    assert pump(lambda: lv.onnxSwitch.toolTip() == "Hotkey: Ctrl + Alt + F11")


def test_appearance_controls(window):
    sv = window.settingsView
    for i, key_name in enumerate(("light", "dark", "auto")):
        sv.themeCombo.setCurrentIndex((1, 2, 0)[i])
        assert window._theme_key == key_name and window.settings.value("appearance/theme") == key_name
    sv.micaSwitch.setChecked(False)
    window.reset_appearance()
    assert window._theme_key == "auto" and window._mica_pref is True
    sv.liteSwitch.setChecked(True)
    assert pump(lambda: window._lite)
    assert all(t.backgroundColorAni.duration() == 0 for t in window.liveView._tiles.values())
    assert not sv.quickAiSwitch.isChecked()
    sv.quickAiSwitch.setChecked(True)
    assert pump(lambda: window.bridge.config.quick_ai and window.bridge.engine.dsp.onnx_streamer.quick)
    window.switchTo(sv)
    sv.flagToggled.emit("quick_ai", False)  # (as from a profile that is loaded)
    assert pump(lambda: not sv.quickAiSwitch.isChecked() and not window.bridge.engine.dsp.onnx_streamer.quick)


def test_lite_mode_is_still_on_at_the_next_launch(isolated_home, fake_sd, qapp):
    """The theme and Mica were kept between runs and Lite mode, on the same page, was not: an older PC got the full
    fades and Mica back at every launch until the player switched it on again."""
    w = build_window()
    try:
        w.settingsView.liteSwitch.setChecked(True)
        assert pump(lambda: w._lite and w.bridge.config.lite_mode)
    finally:
        close_window(w)
    w = build_window()
    try:
        assert pump(lambda: w._lite) and w.settingsView.liteSwitch.isChecked()
        assert all(t.backgroundColorAni.duration() == 0 for t in w.liveView._tiles.values())
    finally:
        close_window(w)


def test_the_engine_starts_and_stops_from_the_tray(window):
    """With the window hidden in the tray (Start with Windows, or closed) the engine could only be started by opening
    the window first: the tray menu had Restore and Exit only."""
    from qfluentwidgets import FluentIcon

    window.hide()
    action = window.trayEngineAction
    assert action in window.tray.contextMenu().actions()
    assert action.text() == "Start engine" and action.isEnabled()
    action.trigger()
    assert pump(lambda: action.text() == "Stop engine" and window.bridge.engine.is_running)
    assert action.fluentIcon is FluentIcon.PAUSE and not window.isVisible()
    action.trigger()
    assert pump(lambda: action.text() == "Start engine" and not window.bridge.engine.is_running)
    assert action.fluentIcon is FluentIcon.POWER_BUTTON
    window.apply_path_test_state({"running": True})  # the test owns the devices meanwhile
    assert not action.isEnabled()
    window.apply_path_test_state({"running": False})
    assert action.isEnabled()


def test_waiting_for_a_lost_device_is_shown(window):
    """While the engine waits for its device to come back (it starts again by itself), the Live page and the tray say
    so instead of a plain Stopped, and Start stays available for another device."""
    payload = dict(window.bridge._engine_payload(), state="waiting", running=False)
    window.bridge.engine_state_changed.emit(payload)
    assert pump(lambda: window.liveView.statusPill._text == "Waiting for your device…")
    assert window.liveView.engineButton.isEnabled() and window.liveView.engineButton.text() == "Start audio engine"
    assert "waiting" in window.tray.toolTip()
    assert window.engineNavItem.text() == "Start engine" and window.engineNavItem.isEnabled()


def test_the_fit_button_shows_that_it_listens(window):
    button = window.voiceView.fitButton
    assert button.text() == "Fit to my voice"
    window.bridge.apply_preset("Female Natural (Clear)")
    window.bridge.toggle_engine()
    assert pump(lambda: window.bridge.engine.is_running)
    button.click()
    assert pump(lambda: button.text() == "Listening… 0%") and "Click to stop" in button.toolTip()
    window.bridge.fit_state.emit({"running": True, "heard": 0.35})
    assert pump(lambda: button.text() == "Listening… 35%")
    button.click()
    assert pump(lambda: button.text() == "Fit to my voice") and "Talk for a few seconds" in button.toolTip()
    window.bridge.toggle_engine()


def test_the_tray_icon_tells_that_the_voice_is_off(window):
    """A hotkey mutes the microphone or sends the player's own voice (the bypass), on purpose or by a slip of the hand: the
    tray went on saying "live", and the pill on the Live page stayed green."""
    from views.widgets import success_color, warning_color

    def corner():  # of the tray icon, where the dot is
        image = window.tray.icon().pixmap(32, 32).toImage()
        return image.pixelColor(int(image.width() * 0.73), int(image.height() * 0.73)).name()

    pill, plain = window.liveView.statusPill, corner()
    window.bridge.toggle_engine()
    assert pump(lambda: window.tray.toolTip().endswith("live") and pill._dot() == success_color())
    for flag, said, tag in (("mic_muted", "microphone muted", "Muted"), ("bypass_effects", "your own voice", "Bypass")):
        window.bridge.set_flag(flag, True)
        assert pump(lambda: said in window.tray.toolTip() and pill._text.endswith(tag)), (window.tray.toolTip(), pill._text)
        assert pill._dot() == warning_color() and corner() == "#ffaa00" != plain
        window.bridge.set_flag(flag, False)
        assert pump(lambda: window.tray.toolTip().endswith("live") and pill._dot() == success_color()) and corner() == plain
    window.bridge.set_flag("mic_muted", True)
    window.bridge.toggle_engine()
    assert pump(lambda: window.tray.toolTip().endswith("stopped")) and corner() == plain  # nothing goes out anyway


def test_start_waits_for_the_path_test_whatever_the_engine_says(window):
    """The test stops the engine first; that message switched Start on again in the navigation, in the middle of the test."""
    payload = dict(window.bridge._engine_payload(), state="stopped", running=False)
    window.apply_path_test_state({"running": True})
    window.apply_engine_state(payload)
    assert not window.engineNavItem.isEnabled() and not window.trayEngineAction.isEnabled()
    window.apply_engine_state(dict(payload, state="starting"))
    window.apply_path_test_state({"running": False})  # (the engine that ran before starts again)
    assert not window.engineNavItem.isEnabled() and not window.trayEngineAction.isEnabled()
    window.apply_engine_state(dict(payload, state="running", running=True))
    assert window.engineNavItem.isEnabled() and window.trayEngineAction.isEnabled()


def test_a_failed_start_says_why_as_long_as_it_shows(window, fake_sd):
    """The reason was in a message that goes after seconds; the pill said "Couldn't start" for good, the tray "stopped"."""
    fake_sd.fail_open = "Invalid sample rate [PaErrorCode -9997]"
    window.bridge.toggle_engine()
    pill = window.liveView.statusPill
    assert pump(lambda: pill._text == "Couldn't start")
    assert window.bridge.engine.last_error and "sample rate" in pill.toolTip().lower(), pill.toolTip()
    assert window.tray.toolTip().endswith("couldn't start")
    fake_sd.fail_open = ""
    window.bridge.toggle_engine()
    assert pump(lambda: pill._text.startswith("Live")) and "sample rate" not in pill.toolTip().lower()


def test_ai_note_is_current(window):
    text = window.settingsView.aiNote.text()
    assert "RVC v2" in text and "will not work" not in text


# ------------------------------------------------------------------------------------------------ dialogs and widgets
def test_name_dialog_validation(window):
    from views.dialogs import NameDialog

    dialog = NameDialog(window, "Save", "Save", ["Mine"], ["omen"], initial="")
    for text, ok in (("", False), ("Omen", False), ("mine", False), ("x" * 32, True), ("Fresh", True), ("  Fresh  ", True)):
        dialog.edit.setText(text)
        assert dialog.yesButton.isEnabled() is ok, text
        assert dialog.validate() is ok
    assert dialog.name() == "Fresh"
    dialog.deleteLater()
    flush_deletes()


def test_report_dialog(window):
    from views.dialogs import ReportDialog

    dialog = ReportDialog(window, "Diagnostics here")
    assert not dialog.validate() and dialog.errorLabel.text()
    dialog.summaryEdit.setText("Voice cuts out")
    dialog.descriptionEdit.setPlainText("When I switch presets")
    dialog.replyEdit.setText("bad")
    assert not dialog.validate()
    dialog.replyEdit.setText("me@example.com")
    assert dialog.validate()
    payload = dialog.payload()
    assert payload["title"].endswith("Bug: Voice cuts out") and "Diagnostics here" in payload["body"]
    dialog.diagBox.setChecked(False)
    assert "Diagnostics here" not in dialog.payload()["body"]
    assert "Diagnostics" not in dialog.preview.toPlainText()
    dialog.deleteLater()
    flush_deletes()


def test_toast_timers_die_with_their_window(isolated_home, fake_sd, qapp):
    from PyQt6.QtCore import QTimer

    w = build_window()
    w.toasts.show("info", "short-lived", "", duration_ms=300)
    timers = [t for bar in w.toasts._bars for t in bar.findChildren(QTimer) if t.isSingleShot() and t.isActive()]
    assert timers, "the expiry timer should be owned by the toast"
    close_window(w)
    pump(timeout=0.6)  # past the expiry: nothing may fire on the deleted toast (slot_exceptions checks)


def test_toasts_stay_bounded(window):
    for i in range(ITERATIONS):
        window.show_notification({"level": ["success", "info", "warning", "error"][i % 4], "title": f"T{i}", "text": "x"})
        pump(timeout=0.005)
    assert len(window.toasts._bars) <= window.toasts.MAX_VISIBLE
    window.hide()
    window.show_notification({"level": "error", "title": "hidden", "text": "goes to the tray"})


@pytest.mark.parametrize("seed", SEEDS)
def test_meter_and_widgets(qapp, seed):
    from views.widgets import Chip, LevelMeter, ReflowGrid, SliderRow, StatusPill

    rng = np.random.default_rng(seed)
    meter = LevelMeter("Mic")
    for db in rng.uniform(-90, 5, 30):
        meter.set_level(float(db))
        assert 0.0 <= meter.bar._fraction <= 1.0
    meter.reset()
    assert meter._level == -80.0 and meter.valueLabel.text() == "-80.0 dBFS"
    grid = ReflowGrid(min_item_width=100, max_columns=4)
    for _ in range(int(rng.integers(1, 9))):
        grid.add(Chip("x"))
    grid.resize(int(rng.integers(50, 900)), 100)
    grid._place(force=True)
    assert 1 <= grid._cols <= 4
    row = SliderRow("p", "Pitch", -12.0, 12.0, 10.0, "st")
    emitted = []
    row.valueChanged.connect(lambda n, v: emitted.append(v))
    row.set_value(3.5)
    assert emitted == [] and row.valueLabel.text() == "+3.5 st"
    row.slider.setValue(-20)
    assert emitted == [-2.0]
    pill = StatusPill()
    pill.set_status("Live", "ok")
    assert pill._kind == "ok" and pill.width() > 46


def test_first_run_setup(isolated_home, fake_sd, qapp):
    import winapp_ui

    w = build_window(first_run_done=False)
    try:
        assert pump(lambda: w._first_run_dialog is not None, timeout=5)
        dialog = w._first_run_dialog
        labels = [dialog.micCombo.itemText(i) for i in range(dialog.micCombo.count())]
        assert labels and not any("CABLE" in label for label in labels)  # the cable is never offered as the mic
        dialog.yesButton.click()  # Done
        assert pump(lambda: w._first_run_dialog is None)
        assert w.settings.value(winapp_ui.SETUP_DONE_KEY, False, type=bool)
    finally:
        close_window(w)


def test_hubert_download_hands_the_model_to_the_bridge_thread(window, in_front, onnx_models, monkeypatch):
    """After the download the model used to be loaded by calling the bridge directly on the GUI thread."""
    import main_window

    class InstantWorker(QObject):
        progress = pyqtSignal(int, float, float)
        interrupted = pyqtSignal(float)
        finished = pyqtSignal(bool, str)

        def __init__(self, parent=None):
            super().__init__(parent)

        def cancel(self):
            pass

        def isRunning(self):
            return False  # done as soon as it starts

        def start(self):
            self.progress.emit(100, 1.0, 1.0)
            self.finished.emit(True, "ok")

    monkeypatch.setattr(main_window, "HuBERTDownloadWorker", InstantWorker)
    load_threads = []
    real = window.bridge.engine.dsp.onnx_streamer.load_model

    def spy(path):
        load_threads.append(threading.current_thread() is threading.main_thread())
        return real(path)

    monkeypatch.setattr(window.bridge.engine.dsp.onnx_streamer, "load_model", spy)
    window.prompt_hubert_download(str(onnx_models["rvc_okada"]))
    dialogs = [d for d in window.findChildren(main_window.HuBERTDownloadDialog)]
    dialogs[-1].yesButton.click()
    assert pump(lambda: window.bridge.config.enable_onnx, timeout=10)
    assert load_threads == [False]  # loaded on the bridge thread, not the GUI thread


@pytest.mark.parametrize("hold", [0.0, 1.5])
def test_quitting_mid_download_stops_the_download_first(window, in_front, monkeypatch, hold):
    """Quitting during the HuBERT download destroyed the dialog with the download thread still running inside it, and
    Qt aborts the whole process then (a crash on exit). Quitting now cancels the download; one that cannot stop in
    time is detached from the dialog, so destroying the window cannot take it along."""
    import main_window
    from PyQt6.QtCore import QThread

    class SlowWorker(QThread):
        progress = pyqtSignal(int, float, float)
        interrupted = pyqtSignal(float)
        finished = pyqtSignal(bool, str)

        def __init__(self, parent=None):
            super().__init__(parent)
            self.cancelled = threading.Event()

        def cancel(self):
            self.cancelled.set()

        def run(self):
            self.cancelled.wait()
            time.sleep(hold)  # how long a cancel goes unnoticed (a network read that has not returned yet)

    monkeypatch.setattr(main_window, "HuBERTDownloadWorker", SlowWorker)
    monkeypatch.setattr(main_window, "HUBERT_CANCEL_WAIT_MS", 300)
    window.prompt_hubert_download("voice.onnx")
    window.findChildren(main_window.HuBERTDownloadDialog)[-1].yesButton.click()
    worker = window._hubert_workers[-1]
    assert worker.isRunning() and worker.parent() is not None
    window.shutdown_engine()
    assert worker.cancelled.is_set()
    if hold:
        assert worker.isRunning() and worker.parent() is None  # let go, not destroyed
        assert worker.wait(5000)  # it ends on its own (and before this test hands the window to the fixture)
    else:
        assert worker.isFinished()


def test_escape_on_the_download_dialog_cancels_the_download(window, in_front, monkeypatch):
    """Esc closed the HuBERT dialog without cancelling the download (only the Cancel button did): ~360 MB went on
    downloading unseen, and when it finished the model loaded and switched the AI voice on by itself."""
    import main_window
    from PyQt6.QtCore import QThread

    class SlowWorker(QThread):
        progress = pyqtSignal(int, float, float)
        interrupted = pyqtSignal(float)
        finished = pyqtSignal(bool, str)

        def __init__(self, parent=None):
            super().__init__(parent)
            self.cancelled = threading.Event()

        def cancel(self):
            self.cancelled.set()

        def run(self):
            self.cancelled.wait(10)

    monkeypatch.setattr(main_window, "HuBERTDownloadWorker", SlowWorker)
    for dismiss in ("escape", "cancel button"):
        window.prompt_hubert_download("voice.onnx")
        dialog = window.findChildren(main_window.HuBERTDownloadDialog)[-1]
        assert pump(lambda: dialog.isVisible())
        dialog.yesButton.click()
        worker = window._hubert_workers[-1]
        assert worker.isRunning() and not worker.cancelled.is_set()
        if dismiss == "escape":
            key(dialog, Qt.Key.Key_Escape)
        else:
            dialog.cancelButton.click()
        assert pump(lambda: not dialog.isVisible()), dismiss
        assert worker.cancelled.is_set(), dismiss
        assert worker.wait(5000)
    assert not window.bridge.config.enable_onnx


def test_one_hubert_question_however_often_it_is_asked(window, in_front, monkeypatch):
    """The AI voice's hotkey pressed again (or Start, or another model picked) put a second dialog over the first, and
    "Download Now" in both had two downloads write the same file. One dialog now, for the model asked for last."""
    import main_window

    class Worker(QObject):
        progress = pyqtSignal(int, float, float)
        interrupted = pyqtSignal(float)
        finished = pyqtSignal(bool, str)
        started = []

        def cancel(self):
            pass

        def isRunning(self):
            return False

        def start(self):
            Worker.started.append(self)

    monkeypatch.setattr(main_window, "HuBERTDownloadWorker", lambda parent=None: Worker(parent))
    loads = []
    window.onnxModelLoadRequested.disconnect()
    window.onnxModelLoadRequested.connect(loads.append)

    def questions():
        return [d for d in window.findChildren(main_window.HuBERTDownloadDialog) if d.isVisible()]

    for i in range(ITERATIONS):
        Worker.started.clear(), loads.clear()
        for name in ("a.onnx", "a.onnx", "b <i>.onnx"):
            window.prompt_hubert_download(name)
        (dialog,) = questions()
        assert "('b <i>.onnx')" in dialog.bodyLabel.text()
        if i % 3 == 0:  # not now: the next time it is asked again
            dialog.cancelButton.click()
            assert not questions()
            continue
        dialog.yesButton.click()
        window.prompt_hubert_download("c.onnx")
        assert questions() == [dialog] and len(Worker.started) == 1 and "Downloading" in dialog.bodyLabel.text()
        Worker.started[0].finished.emit(i % 3 == 1, "")
        assert not questions() and loads == (["c.onnx"] if i % 3 == 1 else [])


def test_the_hubert_question_does_not_open_over_a_match(window, in_front, monkeypatch):
    """The AI voice's hotkey, pressed in a match without its base model, opened the download dialog on top of the game
    (Windows lets the program whose hotkey was pressed come to the front). It waits for the player now."""
    import main_window

    told = []
    monkeypatch.setattr(window.tray, "showMessage", lambda title, *a: told.append(title))

    def questions():
        return [d for d in window.findChildren(main_window.HuBERTDownloadDialog) if d.isVisible()]

    for away in ("tray", "minimized", "behind the game") * 3:
        told.clear()
        with monkeypatch.context() as m:
            if away == "tray":
                window.hide()
            elif away == "minimized":
                window.showMinimized()
            else:
                m.setattr(main_window.QApplication, "activeWindow", staticmethod(lambda: None))
            window.prompt_hubert_download("a.onnx")
            window.prompt_hubert_download("b.onnx")
            assert not questions() and told == 2 * ["The AI voice needs a download"]
        window.restore_from_tray()
        window._sync_telemetry()  # (what the window's activation does)
        assert pump(lambda: len(questions()) == 1), away
        assert "b.onnx" in questions()[0].bodyLabel.text()
        questions()[0].cancelButton.click()
        window._sync_telemetry()
        assert not questions()


def test_second_launch_shows_the_window(window):
    import vcomms_main

    window.hide()
    answers = []
    t = threading.Thread(target=lambda: answers.append(vcomms_main._send("show", 3000)))
    t.start()
    assert pump(lambda: answers, timeout=10)
    t.join()
    assert answers == [True] and pump(lambda: window.isVisible())


# ------------------------------------------------------------------------------------------------ iterations 141-160
@pytest.mark.parametrize("scale, area", [(100, (0, 0, 1920, 1032)), (125, (0, 0, 1536, 816)), (150, (0, 0, 1280, 672)),
                                         (175, (0, 48, 1097, 501)), (200, (0, 0, 960, 492))])
def test_the_first_window_is_whole_on_the_screen(isolated_home, qapp, monkeypatch, scale, area):
    """A 1080p laptop at 150 percent and more: the window was centred with a height the screen does not have, and the
    title bar, with its close and minimize buttons, was above the top edge."""
    from PyQt6.QtCore import QRect
    from PyQt6.QtWidgets import QWidget

    import main_window

    class Screen:
        def availableGeometry(self):
            return QRect(*area)

    class App:
        primaryScreen = staticmethod(Screen)
        screens = staticmethod(lambda: [Screen()])

    class Window(QWidget):
        settings = appdata.qsettings()

    monkeypatch.setattr(main_window, "QApplication", App)
    w = Window()
    main_window.MainWindow._place_window(w)
    assert QRect(*area).contains(QRect(w.pos(), w.size())), (w.pos(), w.size())
    assert w.width() == min(1100, area[2]) and w.minimumHeight() <= area[3]
    w.deleteLater()


def test_a_warning_nobody_could_see_is_there_when_the_player_is_back(window, monkeypatch):
    """The headset drops out in the middle of a match: the message came and went inside the minimized window."""
    balloons = []
    monkeypatch.setattr(window.tray, "showMessage", lambda title, *rest: balloons.append(title))
    titles = lambda: [b.title for b in window.toasts._bars]  # noqa: E731
    notify = lambda level, title: window.show_notification({"level": level, "title": title, "text": "x"})  # noqa: E731
    for away in (window.showMinimized, window.hide):
        for bar in list(window.toasts._bars):
            bar.close()
        balloons.clear()
        away()
        pump(timeout=0.05)
        notify("success", "3 inputs found")  # nothing to come back for
        notify("error", "Your audio device stopped")
        notify("success", "Your voice is back")
        assert balloons == ["Your audio device stopped"] and titles() == []
        window.showNormal()
        monkeypatch.setattr(window, "isActiveWindow", lambda: True)  # (the test PC may keep another window in front)
        window._sync_telemetry()
        assert titles() == ["Your audio device stopped", "Your voice is back"]
        window._sync_telemetry()
        assert len(titles()) == 2  # once
    for bar in list(window.toasts._bars):
        bar.close()
    window.hide()
    window.bridge._quick_said = False
    slow = types.SimpleNamespace(too_slow=lambda: "", quick=True, is_rvc=True, quick_fits=False, loaded_path="x")
    window.bridge._check_ai_speed(slow)  # not worth a balloon in a match, and said only once: it was lost
    pump(timeout=0.05)
    window.showNormal()
    window._sync_telemetry()
    assert titles() == ["The AI voice keeps its usual delay"] and balloons == ["Your audio device stopped"]


def test_the_same_message_again_does_not_push_the_others_out(window, monkeypatch):
    """A headset with a loose plug: "stopped" and "is back" every few minutes of a match filled the four places, and the
    warning from its start was gone when the player looked. A button pressed again stacked copies of its message."""
    monkeypatch.setattr(window.tray, "showMessage", lambda *a: None)
    shown = lambda: [(b.title, b.content) for b in window.toasts._bars]  # noqa: E731
    notify = lambda level, title: window.show_notification({"level": level, "title": title, "text": "x"})  # noqa: E731
    want = ["Some hotkeys are taken", "Your audio device stopped", "Your voice is back"]

    def a_match():
        for bar in list(window.toasts._bars):
            bar.close()
        notify("warning", want[0])
        for _ in range(5):
            notify("error", want[1])
            notify("success", want[2])

    a_match()  # with the window open
    assert shown() == [(title, "x") for title in want]
    ys = [b.y() for b in window.toasts._bars]
    assert ys == sorted(set(ys)) and ys[0] == window.toasts.TOP  # (no gap where the copies were)
    window.toasts.show("error", want[1], "another reason", 4000)
    assert len(shown()) == 4  # not the same message

    clock = iter(["20:01", *["20:%02d" % m for m in range(2, 40)]])
    import main_window

    monkeypatch.setattr(main_window.time, "strftime", lambda *a: next(clock))
    window.showMinimized()
    pump(timeout=0.05)
    a_match()
    assert shown() == []
    window.showNormal()
    monkeypatch.setattr(window, "isActiveWindow", lambda: True)
    window._sync_telemetry()
    assert [t for t, _ in shown()] == want
    assert [text for _, text in shown()] == ["x (20:01)", "x (20:10)", "x (20:11)"]  # when it came last


def test_a_warning_behind_the_game_waits_for_the_player(window, monkeypatch):
    import main_window

    balloons, active = [], [None]
    monkeypatch.setattr(window.tray, "showMessage", lambda title, *rest: balloons.append(title))
    monkeypatch.setattr(main_window.QApplication, "activeWindow", staticmethod(lambda: active[0]))
    monkeypatch.setattr(window, "isActiveWindow", lambda: active[0] is not None)
    window.show_notification({"level": "warning", "title": "Your audio device stopped", "text": ""})
    window.show_notification({"level": "info", "title": "Applies at the next start", "text": ""})
    assert balloons == ["Your audio device stopped"]
    # (interval: such a timer may run 5 % late, and remainingTime says so)
    shown = lambda: [b.expiry.interval() if b.expiry.isActive() else None for b in window.toasts._bars]
    left = shown()
    assert left[0] > 60_000 and left[1] <= 4000
    active[0] = window
    window._sync_telemetry()  # the player clicks the window
    assert len(shown()) == 2 and all(ms <= 8000 for ms in shown())
    window.show_notification({"level": "warning", "title": "Seen at once", "text": ""})
    assert len(balloons) == 1 and shown()[-1] <= 8000


def test_the_mouse_wheel_scrolls_the_page_and_leaves_the_sliders_alone(window):
    """Scrolling the Voice page with the pointer over a slider changed the voice the team hears."""
    from PyQt6.QtCore import QPoint, QPointF
    from PyQt6.QtGui import QWheelEvent

    sliders = [row.slider for row in window.voiceView.rows.values()] + [window.devicesView.gainSlider]
    before = [s.value() for s in sliders]
    for slider in sliders:
        slider.setFocus()  # also right after it was dragged
        wheel = QWheelEvent(QPointF(20, 10), QPointF(20, 10), QPoint(0, 0), QPoint(0, -120), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        wheel.accept()
        slider.event(wheel)
        assert not wheel.isAccepted()  # the page behind it gets it
    assert [s.value() for s in sliders] == before
    pitch = window.voiceView.rows["pitch_semitones"].slider
    key(pitch, Qt.Key.Key_Right)
    assert pitch.value() == before[list(window.voiceView.rows).index("pitch_semitones")] + 1


def test_a_name_from_a_shared_file_is_shown_as_it_is_written(window, tmp_path):
    """Qt draws a label's text as HTML when it looks like it: a preset file from someone else, named '<img src=...>', put
    that picture into the toast, the tile and the Voice page (and could name one on another computer)."""
    from PyQt6.QtGui import QTextDocument
    from PyQt6.QtWidgets import QLabel, QWidget

    import presets as pr

    name = '<img src="a.png"><b>x</b>'
    path = tmp_path / "shared.json"
    pr.write_export(path, name, eng.TACTICAL_PRESETS["Female Natural (Clear)"])
    window.liveView.presetImportRequested.emit(str(path))
    assert pump(lambda: window.bridge.config.active_preset == name and name in window.liveView._tiles)
    window.stackedWidget.setCurrentWidget(window.voiceView)
    pump(timeout=0.05)
    window.liveView._delete_preset(name)
    window.show_notification({"level": "info", "title": name, "text": name})
    shown = [label for label in window.findChildren(QLabel) if "<img" in label.text() or "<b>" in label.text()]
    assert len(shown) >= 5  # the import's toast, this one's title and text, the page's caption, the dialog (and the tile)
    for label in shown:
        assert label.textFormat() == Qt.TextFormat.PlainText, label.text()
    tips = [w.toolTip() for w in window.findChildren(QWidget) if "img" in w.toolTip()]
    for tip in tips:
        doc = QTextDocument()
        doc.setHtml(tip) if tip.startswith("<qt>") else doc.setPlainText(tip)
        assert "<img" in doc.toPlainText(), tip


def test_tooltips_show_names_as_they_are_written(qapp, monkeypatch):
    from PyQt6.QtGui import QTextDocument

    from views.widgets import ElidedCaption, ElidedComboBox

    # PyQt adds this to Qt with QtGui, unless something used Qt before: then every elided text raised
    monkeypatch.delattr(Qt, "mightBeRichText", raising=False)
    name = '<img src="a.png"> a very long device name & <b>more</b>'
    for widget in (ElidedCaption(name), ElidedComboBox(120)):
        widget.setText(name)
        widget.resize(60, 30)
        widget._elide()
        doc = QTextDocument()
        doc.setHtml(widget.toolTip())
        assert widget.toolTip().startswith("<qt>") and doc.toPlainText() == name
        widget.setText("Microphone (R & D)" * 3)
        widget._elide()
        assert widget.toolTip() == "Microphone (R & D)" * 3  # nothing to escape
        widget.deleteLater()


@pytest.mark.parametrize("width", [686, 880])
def test_stop_and_exit_stay_on_the_live_page_whatever_the_model_is_called(window, width):
    """The status pill was as wide as its text: with a long AI model name, or half of a 1080p screen, Exit (and part of
    the Stop button) was past the right edge of the page, where nothing scrolls to it."""
    from PyQt6.QtCore import QPoint

    from views.live_view import LiveView

    live = LiveView()
    live.resize(width, 572)
    live.set_presets(window.bridge._presets_payload())
    live.show()
    live.apply_engine_state({"state": "running", "block_size": 256, "block_ms": 5.333, "sample_rate": 48000})
    for tag in ("Deep Shadow (Omen)", "Pitch Clean (Up / Helium-Lite)", "AI: valorant_jett_v2_48k_e500_s42500_best",
                "AI: " + "W" * 32, "Deep Shadow (Omen)"):
        live._tag = tag
        live._render_engine()
        pump(timeout=0.05)
        assert live.canvas.width() <= live.viewport().width(), tag
        right = live.quitButton.mapTo(live.canvas, QPoint(live.quitButton.width(), 0)).x()
        assert right <= live.viewport().width() and live.engineButton.width() >= 188, (tag, right)
        pill = live.statusPill
        assert pill.accessibleName() == f"Live  ·  {tag}" and pill._shown.startswith("Live")
        assert (pill._shown == pill._text) == (pill.width() >= pill.sizeHint().width()) == (pill.toolTip() == "")
    assert width < 880 or pill._shown == pill._text  # a short name has its full room again
    live.deleteLater()


def test_headphones_that_are_missing_are_shown_as_such_and_any_other_can_be_picked(window, fake_sd):
    """The box showed the first output, as if Hear Myself played there; picking that very one did nothing."""
    dv = window.devicesView
    data = dict(window.bridge._devices_payload())
    gone = "Headphones (USB Headset) [Windows WASAPI]"
    data["selected"], data["missing"] = {**data["selected"], "monitor": None}, {"monitor": gone}
    dv.apply_devices(data)
    combo, picked = dv.monitorCombo, []
    assert combo.currentIndex() == -1 and combo._full == f"{gone} (not connected)"
    assert dv.inputCombo.currentIndex() >= 0 and dv.outputCombo.currentIndex() >= 0
    dv.deviceSelected.connect(lambda role, i: picked.append((role, i)))
    combo._onItemClicked(0)
    assert picked == [("monitor", combo.itemData(0))] and combo._full == combo.itemText(0)
    assert pump(lambda: window.bridge._selected["monitor"] == combo.itemData(0))


def test_the_setup_leaves_a_microphone_that_is_waited_for_alone(window):
    """Opened while V-COMMS waits for the headset, the setup picked the webcam by itself, and the engine started on it."""
    import firstrun

    dv = window.devicesView
    data = dict(window.bridge._devices_payload())
    gone, before = "Headset Microphone (USB Headset) [Windows WASAPI]", window.bridge.config.input_device_name
    data["selected"], data["missing"] = {**data["selected"], "input": None}, {"input": gone}
    dv.apply_devices(data)
    picked = []
    dv.deviceSelected.connect(lambda role, i: picked.append((role, i)))
    dialog = firstrun.FirstRunDialog(window)
    try:
        pump(timeout=0.1)
        assert picked == [] and window.bridge.config.input_device_name == before
        assert dialog.micCombo.full_text() == f"{gone} (not connected)" and "Connect this microphone" in dialog.micText.text()
        dialog.micCombo._onItemClicked(0)
        assert [role for role, _i in picked] == ["input"] and dialog.micText.text().startswith("Pick the microphone")
        assert dialog.micCombo.currentText() == dv.inputCombo.currentText()
    finally:
        dialog.done(0)
        dialog.deleteLater()


@pytest.mark.parametrize("name, end", [("CABLE-A Input (VB-Audio Cable A)", "CABLE-A Output (VB-Audio Cable A)"),
                                       ("VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)", "VoiceMeeter Output (VB-Audio VoiceMeeter VAIO)")])
def test_the_setup_names_the_cable_that_was_tested(isolated_home, fake_sd, qapp, monkeypatch, name, end):
    """"Your voice reaches CABLE Output" with CABLE-A in use, and with VoiceMeeter that VALORANT would not hear a thing."""
    import firstrun

    fake_sd.devices[2]["name"], fake_sd.devices[3]["name"] = name, end
    fake_sd.rec_result = (0.2 * np.sin(2 * np.pi * 300 * np.arange(96000) / 48000)).astype(np.float32)
    fake_sd.playrec_fn = lambda sent: sent * 0.9
    window = build_window()
    toasts = []
    monkeypatch.setattr(window.toasts, "show", lambda level, title, text, ms: toasts.append((level, title)))
    dialog = firstrun.FirstRunDialog(window)
    try:
        assert pump(lambda: name in window.devicesView.outputCombo.full_text())
        dialog.testButton.click()
        assert pump(lambda: toasts, timeout=20)
        top = window.devicesView.resultsLayout.itemAt(0).widget()
        if "CABLE-A" in name:
            assert "your voice reaches CABLE-A Output," in dialog.testText.text() and toasts == [("success", "Audio path test passed")]
        else:
            assert "VoiceMeeter decides" in dialog.testText.text() and "VoiceMeeter decides" in top.content
            assert toasts == [("info", "Audio path test passed up to VoiceMeeter")]
    finally:
        dialog.close()
        close_window(window)


def test_a_path_test_without_the_cable_never_says_valorant_hears_you(window, fake_sd, monkeypatch):
    """The output was the speakers: the setup said "Passed: your voice reaches CABLE Output, which is what VALORANT
    listens to", the Devices page and a green toast agreed, and in the match nobody heard a word."""
    import firstrun
    import winintegration as wi

    monkeypatch.setattr(wi, "mic_privacy", lambda: "ok")
    monkeypatch.setattr(wi, "cable_status", lambda: {"input": "ok", "output": "ok"})
    toasts = []
    monkeypatch.setattr(window.toasts, "show", lambda level, title, text, ms: toasts.append((level, title, text)))
    dialog, dv = firstrun.FirstRunDialog(window), window.devicesView
    try:
        fake_sd.rec_result = (0.2 * np.sin(2 * np.pi * 300 * np.arange(96000) / 48000)).astype(np.float32)
        fake_sd.playrec_fn = lambda sent: sent * 0.9
        texts = []
        for output in ("Speakers", "CABLE Input"):
            combo = dv.outputCombo
            combo.setCurrentIndex(next(i for i in range(combo.count()) if output in combo.itemText(i)))
            assert pump(lambda: window.bridge._selected["output"] == combo.currentData())
            texts.append(dialog.testText.text())
            dialog.testButton.click()
            assert pump(lambda: dialog.testText.text() not in texts + ["Testing: say something into your microphone..."], timeout=20)
            shown = [dv.resultsLayout.itemAt(0).widget().title, dv.resultsLayout.itemAt(0).widget().content]
            if output == "Speakers":
                assert "is not VB-CABLE, so VALORANT would not hear you" in dialog.testText.text()
                assert shown[0] == "Audio path test: the cable was not checked" and "reaches" not in shown[1]
                assert [t[:2] for t in toasts] == [("warning", shown[0])] and "not VB-CABLE" in toasts[0][2]
            else:
                assert dialog.testText.text().startswith("Passed") and shown[0] == "Audio path test passed"
                assert toasts[-1][:2] == ("success", "Audio path test passed")
    finally:
        dialog.done(0)
        dialog.deleteLater()


def test_the_setup_looks_again_when_the_player_comes_back_to_it(window, fake_sd, monkeypatch):
    """The setup sends the player to Windows' settings and tells them to plug in a mic, and then went on saying what it had
    said before: there was nothing to press for the microphone access, and "Rescan" was on a page behind the dialog."""
    import firstrun
    import winintegration as wi

    state = {"privacy": "desktop_apps_off", "cable": {"input": "disabled", "output": "ok"}}
    monkeypatch.setattr(wi, "mic_privacy", lambda: state["privacy"])
    monkeypatch.setattr(wi, "cable_status", lambda: state["cable"])
    mics = [i for i, d in enumerate(fake_sd.devices) if d["max_input_channels"] and "CABLE" not in d["name"].upper()]
    channels = {i: fake_sd.devices[i]["max_input_channels"] for i in mics}
    for i in mics:
        fake_sd.devices[i]["max_input_channels"] = 0
    window.devicesView.rescanButton.click()
    assert pump(lambda: window.devicesView.inputCombo.count() == 1)  # only CABLE Output is left
    messages = []
    window.bridge.notify.connect(messages.append)
    pump(timeout=0.1)
    messages.clear()
    dialog = firstrun.FirstRunDialog(window)
    came_back = lambda: QCoreApplication.instance().applicationStateChanged.emit(Qt.ApplicationState.ApplicationActive)  # noqa: E731
    try:
        assert dialog.micCombo.count() == 0 and "No microphone found" in dialog.micText.text()
        assert not dialog.privacyButton.isHidden() and "turned off" in dialog.cableText.text()
        QCoreApplication.instance().applicationStateChanged.emit(Qt.ApplicationState.ApplicationInactive)
        state.update(privacy="ok", cable={"input": "ok", "output": "ok"})
        for i in mics:
            fake_sd.devices[i]["max_input_channels"] = channels[i]
        pump(timeout=0.1)
        assert dialog.micCombo.count() == 0 and not dialog.privacyButton.isHidden()  # not while they are in the settings
        came_back()
        assert dialog.privacyButton.isHidden() and dialog.cableText.text().startswith("CABLE Input found")
        assert pump(lambda: dialog.micCombo.count() > 0) and "No microphone" not in dialog.micText.text()
        dialog.micCombo.setCurrentIndex(dialog.micCombo.count() - 1)
        picked = dialog.micCombo.currentText()
        assert pump(lambda: window.bridge.config.input_device_name == picked)
        came_back()  # nothing new: the choice stays, and nothing is said
        pump(timeout=0.2)
        assert dialog.micCombo.currentText() == picked == window.devicesView.inputCombo.currentText() and messages == []
    finally:
        dialog.done(0)
        came_back()  # closed: it no longer listens
        dialog.deleteLater()
