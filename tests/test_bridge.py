"""EngineBridge on its own QThread, driven exactly like the UI drives it: queued slot calls in, signals out."""

from __future__ import annotations

import dataclasses
import gc
import json
import random
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from PyQt6.QtCore import Q_ARG, QCoreApplication, QMetaObject, QObject, Qt, pyqtSlot

import appdata
import diagnostics
import engine as eng
import hotkeys as hk
import presets as pr
from conftest import ITERATIONS, SEEDS

SIGNALS = ["ready", "catalog_ready", "presets_changed", "preset_changed", "params_changed", "flags_changed",
           "devices_changed", "engine_state_changed", "status_updated", "path_test_state", "path_test_finished",
           "onnx_changed", "hubert_download_requested", "profile_changed", "hotkeys_changed", "hotkey_capture_ready",
           "notify", "report_ready", "report_finished", "fit_state"]


def pump(until=None, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        QCoreApplication.processEvents()
        if until is not None and until():
            return True
        time.sleep(0.002)
    return until is None


class Steps(QObject):
    """Lives in the bridge's thread and counts how often that got around to it."""

    done = 0

    @pyqtSlot()
    def count(self):
        self.done += 1


class Bridge:
    """An EngineBridge with every signal recorded, and queued calls into its slots."""

    def __init__(self):
        from engine_bridge import EngineBridge

        self.obj = EngineBridge()
        self.got = defaultdict(list)
        for name in SIGNALS:
            # a closure, not `lambda *args, n=name`: PyQt6 6.12 on Windows sometimes calls such a slot without its
            # keyword-only default (TypeError: missing 'n'), and an exception in a slot makes PyQt abort the process
            getattr(self.obj, name).connect(self._recorder(name))
        self.obj.start()
        self._steps = Steps()
        self._steps.moveToThread(self.obj._thread)
        assert pump(lambda: self.got["ready"]), "the bridge never became ready"

    def _recorder(self, name):
        got = self.got[name]
        return lambda *args: got.append(args[0] if len(args) == 1 else args)

    def call(self, slot, *args):
        def q(value):
            if isinstance(value, bool):
                return Q_ARG(bool, value)
            if isinstance(value, int):
                return Q_ARG(int, value)
            if isinstance(value, float):
                return Q_ARG(float, value)
            if isinstance(value, str):
                return Q_ARG(str, value)
            return Q_ARG("PyQt_PyObject", value)

        QMetaObject.invokeMethod(self.obj, slot, Qt.ConnectionType.QueuedConnection, *[q(a) for a in args])

    def wait(self, signal, count=1, timeout=5.0, where=None):
        ok = pump(lambda: len([v for v in self.got[signal] if where is None or where(v)]) >= count, timeout)
        assert ok, f"{signal} x{count} never arrived (got {self.got[signal][-3:]})"
        arrived = self.got[signal][-1]
        # What the bridge says next in the same step may still be on its way: on a busy PC a test that waited for one
        # message and then looked at another found the one from before
        done = self._steps.done
        QMetaObject.invokeMethod(self._steps, "count", Qt.ConnectionType.QueuedConnection)
        pump(lambda: self._steps.done > done, 1.0)
        QCoreApplication.processEvents()
        return arrived

    def last(self, signal):
        return self.got[signal][-1]

    def notes(self, level=None):
        return [n for n in self.got["notify"] if level is None or n["level"] == level]

    def close(self):
        self.obj.request_shutdown()
        assert not self.obj._thread.isRunning()
        # Deliver what the bridge sent on its way out, then cut the links. A signal still queued for these lambdas
        # was otherwise delivered during a later test, after the garbage collector had already cleared the lambda's
        # defaults: TypeError inside a Qt slot, which PyQt turns into qFatal, and the whole test run aborted.
        QCoreApplication.processEvents()
        for name in SIGNALS:
            getattr(self.obj, name).disconnect()
        if self.obj._ai_load is not None:
            # Closed while a model was loading, which ends with the app's process. This process goes on: the model's
            # worker thread, started once it had loaded, failed every later test that counts them
            self.obj._ai_load.thread.join(20)
            self.obj.engine.dsp.onnx_streamer.unload()


@pytest.fixture
def bridge(isolated_home, fake_sd, qapp):
    b = Bridge()
    yield b
    b.close()


def test_a_closed_bridge_leaves_no_signal_hooks_behind(isolated_home, fake_sd, qapp):
    """A hook left connected could receive a signal the bridge queued on its way out during a later test, after the
    garbage collector had cleared the hook: an exception in a Qt slot aborts the whole test process."""
    b = Bridge()
    b.call("toggle_engine")
    b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    b.close()
    assert [n for n in SIGNALS if b.obj.receivers(getattr(b.obj, n))] == []
    del b
    gc.collect()
    QCoreApplication.processEvents()  # nothing left to deliver into a collected hook


def test_startup_publishes_everything(bridge):
    got = bridge.got
    for name in ("catalog_ready", "presets_changed", "preset_changed", "params_changed", "flags_changed",
                 "devices_changed", "engine_state_changed", "onnx_changed", "hotkeys_changed", "profile_changed"):
        assert got[name], name
    catalog = got["catalog_ready"][-1]
    assert [r["id"] for r in catalog["hotkeys"]] == [a.id for a in hk.ACTIONS]
    assert catalog["onnx_available"] is True and catalog["preset_rules"]["max_custom"] == pr.MAX_CUSTOM_PRESETS
    presets = got["presets_changed"][-1]["presets"]
    assert [p["key"] for p in presets] == list(eng.TACTICAL_PRESETS)
    assert [p["hotkey"] for p in presets[:4]] == ["Ctrl + Alt + F1", "Ctrl + Alt + F2", "Ctrl + Alt + F3", "Ctrl + Alt + F4"]
    devices = got["devices_changed"][-1]
    assert devices["selected"] == {"input": 0, "output": 2, "monitor": 1}  # mic, CABLE Input, a real output
    assert got["engine_state_changed"][-1]["state"] == "stopped"
    assert got["profile_changed"][-1] == {"path": "", "autoloaded": False}
    assert bridge.notes("error") == []


@pytest.mark.parametrize("seed", SEEDS)
def test_presets_and_sliders(bridge, seed):
    rnd = random.Random(seed)
    name = rnd.choice(list(eng.TACTICAL_PRESETS))
    bridge.call("apply_preset", name)
    bridge.wait("preset_changed", where=lambda v: v == name)
    expected = {k: v for k, v in vars(eng.TACTICAL_PRESETS[name]).items() if k != "name"}
    # wait for this preset's params_changed itself: the start-up one is already recorded, and the two queued signals
    # can arrive in separate event-loop passes
    assert bridge.wait("params_changed", where=lambda v: v == expected) == expected
    # a slider drag: many moves, coalesced into one snapshot rebuild
    key = rnd.choice(list(eng.PARAM_RANGES))
    lo, hi = eng.PARAM_RANGES[key]
    values = [rnd.uniform(lo, hi) for _ in range(30)]
    for v in values:
        bridge.call("set_param", key, float(v))
    bridge.call("set_param", "not_a_param", 1.0)
    bridge.call("set_param", key, float("nan"))  # ignored
    assert pump(lambda: abs(getattr(bridge.obj.engine.dsp._snapshot.params, key) - values[-1]) < 1e-9)
    assert abs(getattr(bridge.obj.config.current_params, key) - values[-1]) < 1e-9
    bridge.call("set_param", key, hi + 1000.0)  # out of range: clamped to the slider's end
    assert pump(lambda: getattr(bridge.obj.engine.dsp._snapshot.params, key) == hi)
    bridge.call("reset_to_preset")
    assert pump(lambda: bridge.obj.engine.dsp._snapshot.params == eng.TACTICAL_PRESETS[name])
    bridge.call("apply_preset", "No Such Preset")
    pump(timeout=0.05)
    assert bridge.obj.config.active_preset == name


@pytest.mark.parametrize("seed", SEEDS)
def test_engine_start_stop_and_device_switch(bridge, fake_sd, seed):
    bridge.call("set_flag", "hear_myself", bool(seed % 2))
    bridge.call("toggle_engine")
    state = bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    assert state["block_size"] == 256 and state["driver_latency_ms"] == [10.0, 20.0]
    duplex = [s for s in fake_sd.streams if s.kind == "duplex"][-1]
    assert duplex.started and duplex.kwargs["device"] == (0, 2)
    for _ in range(5):
        duplex.run_block(np.stack([np.full(256, 0.1, np.float32)] * 2, axis=1))
    bridge.call("select_device", "input", 5)  # switching the mic restarts the streams
    bridge.wait("engine_state_changed", count=2, where=lambda v: v["state"] == "running")
    assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (5, 2)
    bridge.call("select_device", "input", 999)  # not a device: ignored
    bridge.call("rescan_devices")
    bridge.wait("notify", where=lambda n: n["title"] == "Stop first")
    bridge.call("set_block_size", 512)
    bridge.call("set_block_size", 333)  # not offered: ignored
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", count=2, where=lambda v: v["state"] == "stopped")  # 1st: the startup state
    assert bridge.obj.config.block_size == 512
    assert all(s.closed for s in fake_sd.streams)
    if seed % 2:
        assert any(s.kind == "output" for s in fake_sd.streams)  # Hear Myself opened the headphone stream


def test_a_profiles_own_buffer_size_is_offered_on_the_devices_page(bridge, isolated_home):
    """A profile may set any buffer size from 32 to 2048, but the Devices page only listed 128, 256 and 512: for a
    profile's 1024 it showed 256, and the engine then started at 1024. The profile's size is listed too, and picking it
    again after another one works; a size that was never offered is still ignored."""
    path = isolated_home / "cwd" / "big.json"
    eng.save_profile(eng.AppConfig(block_size=1024), path)
    bridge.call("load_profile", str(path))
    bridge.wait("notify", where=lambda n: n["title"] == "Profile loaded")
    devices = bridge.last("devices_changed")
    assert devices["block_size"] == 1024 and devices["block_sizes"] == [128, 256, 512, 1024]
    bridge.call("set_block_size", 256)
    assert pump(lambda: bridge.last("devices_changed")["block_size"] == 256) and bridge.obj.config.block_size == 256
    assert bridge.last("devices_changed")["block_sizes"] == [128, 256, 512, 1024]
    bridge.call("set_block_size", 1024)  # still in the box: back to the profile's size
    assert pump(lambda: bridge.obj.config.block_size == 1024)
    bridge.call("set_block_size", 333)  # never offered: ignored
    pump(timeout=0.05)
    assert bridge.obj.config.block_size == 1024
    eng.save_profile(eng.AppConfig(block_size=512), path)  # a profile with a standard size lists the standard ones
    bridge.call("load_profile", str(path))
    assert pump(lambda: bridge.last("devices_changed")["block_size"] == 512)
    assert bridge.last("devices_changed")["block_sizes"] == [128, 256, 512]


def test_a_device_switch_shows_the_buffer_size_it_restarted_with(bridge, fake_sd):
    """Switching the mic restarts the streams with the buffer size picked meanwhile; the Live page kept the old one."""
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running" and v["block_size"] == 256)
    bridge.call("set_block_size", 512)
    assert bridge.obj._engine_payload()["block_size"] == 256  # applies at the next start
    bridge.call("select_device", "input", 5)
    state = bridge.wait("engine_state_changed", count=2, where=lambda v: v["state"] == "running")
    assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["blocksize"] == 512
    assert state["block_size"] == 512 and abs(state["block_ms"] - 512 / 48.0) < 1e-6
    bridge.call("toggle_engine")


def test_moving_the_cable_onto_the_hear_myself_headphones_is_explained(bridge, fake_sd):
    bridge.call("select_device", "monitor", 4)
    bridge.call("set_flag", "hear_myself", True)
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    assert pump(lambda: bridge.obj.engine.monitor_stream is not None)
    bridge.call("select_device", "output", 4)  # the headphones become the output: no second stream for them
    bridge.wait("notify", where=lambda n: n["title"] == "Hear Myself needs another device")
    assert bridge.obj.engine.monitor_stream is None
    bridge.call("toggle_engine")


def test_engine_open_failure_is_reported(bridge, fake_sd):
    fake_sd.fail_open = "Device unavailable"
    bridge.call("toggle_engine")
    note = bridge.wait("notify", where=lambda n: n["level"] == "error")
    assert note["title"] == "Couldn't start the audio engine" and "Device unavailable" in note["text"]
    assert bridge.last("engine_state_changed")["state"] == "error"


def test_hear_myself_on_the_cable_is_refused(bridge):
    bridge.call("select_device", "monitor", 2)  # the cable itself
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    bridge.call("set_flag", "hear_myself", True)
    bridge.wait("notify", where=lambda n: n["title"] == "Hear Myself needs another device")
    assert bridge.obj.engine.monitor_stream is None
    bridge.call("toggle_engine")


def test_the_loop_through_any_virtual_cable_is_told(bridge, fake_sd):
    """Only VB-CABLE's own two ends were known; the end of another cable may be fed by another app."""
    title = "That is not your microphone"
    first = len(fake_sd.devices)
    for name, inputs in (("CABLE-A Input (VB-Audio Cable A)", 0), ("CABLE-A Output (VB-Audio Cable A)", 2),
                         ("My voice (VB-Audio Virtual Cable)", 2), ("VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)", 0),
                         ("VoiceMeeter Output (VB-Audio VoiceMeeter VAIO)", 2)):
        fake_sd.devices.append({"name": name, "hostapi": 0, "max_input_channels": inputs, "max_output_channels": 2 - inputs})
    bridge.call("rescan_devices")
    assert pump(lambda: any(i == first + 4 for i, _ in bridge.obj._inputs))

    def told(output, mic):
        before = len(bridge.notes("warning"))
        bridge.call("select_device", "input", 0)
        bridge.call("select_device", "output", output)
        bridge.call("select_device", "input", mic)
        pump(timeout=0.1)
        return [n["text"].split(" is where")[0] for n in bridge.notes("warning")[before:] if n["title"] == title]

    assert told(first, first + 1) == ["CABLE-A Output"]
    assert told(2, first + 2) == ["My voice"]  # VB-CABLE's, renamed
    assert told(2, 3) == ["CABLE Output"]
    assert told(first, 3) == [] and told(2, first + 1) == [] and told(first, 5) == []
    assert told(first + 3, first + 4) == []  # (VoiceMeeter decides what goes there)


def test_a_start_without_a_virtual_cable_says_that_no_game_hears_it(isolated_home, fake_sd, qapp):
    """The window said Live while the changed voice came out of the speakers and the team heard nothing."""
    cables = [d for d in fake_sd.devices if "CABLE" in d["name"]]
    for device in cables:
        device["name"] = "Line (Mixer)"
        device["max_input_channels"] = device["max_output_channels"] = 0
    b = Bridge()
    try:
        b.wait("ready")
        b.call("toggle_engine")
        note = b.wait("notify", where=lambda n: n["title"] == "No virtual cable found")
        assert "Speakers" in note["text"] and "vb-audio.com" in note["text"]
        assert b.last("engine_state_changed")["state"] == "running"  # it runs all the same: the player can listen to it
        for _ in range(2):  # said once: from now on it is what the player has
            b.call("toggle_engine")
        pump(timeout=0.2)
        assert len([n for n in b.notes("warning") if n["title"] == "No virtual cable found"]) == 1
    finally:
        b.close()


def test_the_games_end_of_the_cable_picked_as_the_microphone_is_told(bridge):
    """CABLE Output is in the microphone list and its name invites it: V-COMMS heard its own output, not the player."""
    title = "That is not your microphone"
    bridge.call("select_device", "input", 0)
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    pump(timeout=0.1)
    assert not [n for n in bridge.notes("warning") if n["title"] in (title, "No virtual cable found")]
    bridge.call("select_device", "input", 3)
    assert "pick the microphone you talk into" in bridge.wait("notify", where=lambda n: n["title"] == title)["text"]
    bridge.call("toggle_engine")
    bridge.call("select_device", "output", 1)  # the speakers: no loop
    pump(timeout=0.1)
    assert len([n for n in bridge.notes("warning") if n["title"] == title]) == 1
    # a buffer size picked while the engine runs: the box changes, the sound does not
    bridge.call("set_block_size", 128)
    assert not bridge.notes("info")
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", count=2, where=lambda v: v["state"] == "running")
    bridge.call("set_block_size", 512)
    bridge.wait("notify", where=lambda n: n["title"] == "Applies at the next start" and "buffer size" in n["text"])
    bridge.call("set_block_size", 512)
    bridge.call("set_block_size", 128)  # what is running
    pump(timeout=0.1)
    assert len(bridge.notes("info")) == 1
    bridge.call("toggle_engine")


def test_a_microphone_that_sends_only_silence_is_told(isolated_home, fake_sd, qapp, watched_by_hand, monkeypatch):
    """Muted in Windows, with its own button, or kept from V-COMMS by Windows' privacy settings, a microphone opens like
    any other and sends silence: the window said Live, and nobody heard the player."""
    import engine_bridge
    import winintegration as wi

    monkeypatch.setattr(engine_bridge, "MIC_SILENT_AFTER_S", 0.05, raising=False)
    privacy, title = ["ok"], "Nothing comes from your microphone"
    monkeypatch.setattr(wi, "mic_privacy", lambda: privacy[0])
    rng = np.random.default_rng(1)

    def listen(b, level):
        stream = [s for s in fake_sd.streams if s.kind == "duplex"][-1]
        for _ in range(3):
            stream.run_block((level * rng.standard_normal((256, stream.kwargs["channels"][0]))).astype(np.float32))
            time.sleep(0.03)
        stream.run_block(np.zeros((256, stream.kwargs["channels"][0]), np.float32))
        b.call("_check_audio_alive")
        pump(timeout=0.1)
        return [n["text"] for n in b.notes("warning") if n["title"] == title]

    def restart(b):
        starts = len(b.got["engine_state_changed"])
        b.call("toggle_engine")
        b.call("toggle_engine")
        assert pump(lambda: len(b.got["engine_state_changed"]) >= starts + 3 and b.obj.engine.is_running)

    b = Bridge()
    try:
        b.wait("ready")
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        assert listen(b, 3e-5) == []  # the noise of a quiet, open microphone (-90 dBFS)
        restart(b)
        told = listen(b, 0.0)
        assert len(told) == 1 and "Microphone (Realtek Audio) has sent only silence" in told[0] and "mute button" in told[0]
        assert len(listen(b, 0.0)) == 1  # once per start
        assert len(listen(b, 0.1)) == 1  # it sounds after all: one that is silent until somebody talks
        restart(b)
        assert len(listen(b, 0.0)) == 1  # ... and is not told about again
        privacy[0] = "desktop_apps_off"
        restart(b)
        told = listen(b, 0.0)
        assert len(told) == 2 and "Let desktop apps access your microphone" in told[1]
        b.call("toggle_engine")
        fake_sd.fail_open = "Error starting stream: Unanticipated host error [PaErrorCode -9999]: 'UNKNOWN ERROR'"
        b.call("toggle_engine")
        note = b.wait("notify", where=lambda n: n["title"] == "Couldn't start the audio engine")
        assert "Let desktop apps access your microphone" in note["text"]
    finally:
        fake_sd.fail_open = ""
        b.close()


@pytest.mark.parametrize("seed", range(20))
def test_a_voice_that_breaks_up_is_told_once_with_what_helps(isolated_home, fake_sd, qapp, watched_by_hand, monkeypatch, seed):
    """A game that takes all of the processor: blocks of the voice come too late, the team hears crackling, and the only
    sign of it was a number on the Live page. Not told for a few of them, or for one burst (a map being loaded)."""
    import engine_bridge

    rng = np.random.default_rng(seed)
    now = [time.monotonic()]

    class Clock:
        monotonic = staticmethod(lambda: now[0])

        def __getattr__(self, name):
            return getattr(time, name)

    b = Bridge()
    try:
        b.wait("ready")
        stable, block = bool(seed % 2), int(rng.choice([128, 256, 512]))
        b.call("set_flag", "stability_buffer", stable)
        b.call("set_block_size", block)
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        monkeypatch.setattr(engine_bridge, "time", Clock())
        engine = b.obj.engine

        def seconds(dropouts):
            for n in dropouts:
                engine.stalls += int(n)
                now[0] += 1.0
                QMetaObject.invokeMethod(b.obj, "_check_audio_alive", Qt.ConnectionType.BlockingQueuedConnection)
            pump(timeout=0.05)
            return [n["text"] for n in b.notes("warning") if n["title"] == "Your voice is breaking up"]

        rare = np.zeros(180)
        rare[rng.integers(0, 10) :: int(rng.integers(9, 20))] = 1  # up to 7 in a minute
        burst = np.zeros(90)
        burst[rng.integers(0, 60) :][: rng.integers(1, 6)] = rng.integers(3, 12)
        assert seconds(rare) == [] and seconds(np.zeros(61)) == [] and seconds(burst) == [] and seconds(np.zeros(61)) == []
        busy = rng.permutation(np.r_[np.ones(20), np.zeros(25)])
        told = seconds(busy)
        assert len(told) == 1 and "crackling" in told[0]
        wanted = "Stability buffer in Settings" if not stable else "larger buffer size" if block < 512 else "Close programs"
        assert wanted in told[0], told
        assert len(seconds(np.ones(100))) == 1  # once per start
        monkeypatch.setattr(engine_bridge, "time", time)
        b.call("toggle_engine")
        b.call("toggle_engine")
        assert pump(lambda: len([v for v in b.got["engine_state_changed"] if v["state"] == "running"]) == 2)
        monkeypatch.setattr(engine_bridge, "time", Clock())
        assert len(seconds(np.zeros(5))) == 1  # (what was counted before the new start is not counted again)
        assert len(seconds(busy)) == 2
    finally:
        monkeypatch.setattr(engine_bridge, "time", time)
        b.close()


def talking(seconds, db, rng, sr=48000, hz=None):
    """A voice (gliding pitch, harmonics, syllables with pauses between them) at this level, on a microphone's noise."""
    t = np.arange(int(seconds * sr)) / sr
    f0 = (hz or rng.uniform(90.0, 230.0)) * 2 ** (0.12 * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * t + rng.uniform(0, 6)))
    phase = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * phase + rng.uniform(0, 6)) / k for k in range(1, 16))
    x *= np.clip(1.5 * np.sin(np.pi * rng.uniform(2.0, 3.0) * t) ** 2 - 0.3, 0.0, 1.0)
    x *= 10 ** (db / 20) / np.sqrt(np.mean(x[np.abs(x) > 0.05 * np.abs(x).max()] ** 2))
    return (x + 10 ** (-78 / 20) * rng.standard_normal(len(t))).astype(np.float32)


@pytest.fixture
def gate_by_hand(watched_by_hand, monkeypatch):
    import engine_bridge

    monkeypatch.setattr(engine_bridge, "GATE_LOOK_MS", 10_000_000, raising=False)

    def listen(b, sound):
        """Plays this into the microphone and looks at the gate 10 times a second; returns what the player was told."""
        stream = [s for s in b.sd.streams if s.kind == "duplex"][-1]
        at_once = Qt.ConnectionType.BlockingQueuedConnection  # (each look at what was just played, not at what follows)
        QMetaObject.invokeMethod(b.obj, "_check_audio_alive", at_once)
        for n, i in enumerate(range(0, len(sound) - 255, 256)):
            stream.run_block(np.repeat(sound[i : i + 256, None], stream.kwargs["channels"][0], axis=1))
            if n % 19 == 18:
                QMetaObject.invokeMethod(b.obj, "_look_at_gate", at_once)
        pump(timeout=0.05)
        return [n["text"] for n in b.notes("warning") if n["title"] == "Your microphone is very quiet"]

    return listen


def test_a_voice_that_stays_under_the_noise_gate_is_told(isolated_home, fake_sd, qapp, gate_by_hand):
    """A microphone turned far down in Windows: the input meter moved, the window said Live, and the noise gate took
    every word for background noise. Only the audio path test ever said so."""
    rng = np.random.default_rng(3)
    b = Bridge()
    b.sd = fake_sd

    def start():
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)

    try:
        b.wait("ready")
        start()
        told = gate_by_hand(b, talking(16.0, -62.0, rng))
        assert len(told) == 1 and "Raise the volume of Microphone (Realtek Audio)" in told[0]
        assert b.obj._gate_through + b.obj._gate_kept >= 40  # it was judged, and is not again at this start
        b.call("toggle_engine")
        start()
        assert len(gate_by_hand(b, talking(16.0, -62.0, rng))) == 1  # they know (same microphone, same gate)
        b.call("set_param", "gate_threshold_db", -50.0)
        b.call("toggle_engine")
        start()
        assert len(gate_by_hand(b, talking(16.0, -62.0, rng))) == 2
    finally:
        b.close()


FEMALE = [name for name in eng.TACTICAL_PRESETS if name.startswith("Female")]


@pytest.fixture
def fit_by_hand(watched_by_hand, monkeypatch):
    import engine_bridge

    monkeypatch.setattr(engine_bridge, "FIT_LOOK_MS", 10_000_000, raising=False)

    def talk(b, sound):
        """Plays this into the microphone while Fit to my voice listens, 20 looks a second."""
        stream = [s for s in b.sd.streams if s.kind == "duplex"][-1]
        for n, i in enumerate(range(0, len(sound) - 255, 256)):
            stream.run_block(np.repeat(sound[i : i + 256, None], stream.kwargs["channels"][0], axis=1))
            if n % 9 == 8:
                QMetaObject.invokeMethod(b.obj, "_listen_for_pitch", Qt.ConnectionType.BlockingQueuedConnection)
                if not b.obj._fit_timer.isActive():
                    break
        pump(timeout=0.05)

    return talk


@pytest.mark.parametrize("seed", range(20))
def test_the_voices_are_fitted_to_the_players_own_pitch(isolated_home, fake_sd, qapp, fit_by_hand, seed):
    """The female voices went up by the same step for everybody: a man who talks at 80 Hz came out at 109 Hz on Female
    Natural, a man's voice with a woman's formants."""
    rng = np.random.default_rng(seed)
    hz = float(rng.uniform(80.0, 220.0))
    t = np.arange(48000 * 8) / 48000
    glide = 2 ** (0.05 * np.sin(2 * np.pi * rng.uniform(0.4, 0.9) * t))
    phase = 2 * np.pi * np.cumsum(hz * glide) / 48000
    x = sum(np.sin(k * phase + rng.uniform(0, 6)) / k for k in range(1, 16))
    x *= np.clip(1.5 * np.sin(np.pi * 2.5 * t) ** 2 - 0.3, 0.0, 1.0) * 0.05
    x = (x + 1e-4 * rng.standard_normal(len(t))).astype(np.float32)
    first = str(rng.choice(FEMALE))
    b = Bridge()
    b.sd = fake_sd
    try:
        b.wait("ready")
        b.call("apply_preset", first)
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        b.call("fit_voice")
        assert b.wait("fit_state") == {"running": True, "heard": 0.0}
        fit_by_hand(b, x)
        assert "You talk at about" in b.wait("notify", where=lambda n: n["title"] == "Fitted to your voice")["text"]
        assert b.last("fit_state")["running"] is False
        assert abs(12 * np.log2(b.obj._own_pitch / hz)) < 0.6

        def lands_at():
            return hz * 2 ** (b.obj.engine.dsp._snapshot.params.pitch_semitones / 12)

        aims = {"Female Natural (Clear)": 200, "Female Bright (Young)": 220, "Female Husky (Low)": 175, "Female Cute (Airy)": 240}
        for name in [first, *FEMALE]:  # the one it was fitted on, and the others once picked
            if name != b.obj.config.active_preset:
                b.call("apply_preset", name)
                assert pump(lambda: b.last("preset_changed") == name)
                pump(timeout=0.02)
            reach = float(np.clip(aims[name], hz * 2 ** (2 / 12), hz * 2))  # (2 to 12 semitones up)
            assert abs(12 * np.log2(lands_at() / reach)) < 0.7, (name, hz, lands_at())
            assert b.last("params_changed")["pitch_semitones"] == b.obj.config.current_params.pitch_semitones
        b.call("apply_preset", "Tactical Comms (Radio)")  # aims at no pitch
        b.wait("preset_changed", where=lambda v: v.startswith("Tactical"))
        assert b.obj.config.current_params.pitch_semitones == 0.0
        b.call("apply_preset", "Female Cute (Airy)")
        fitted = b.obj._own_pitch
    finally:
        b.close()
    b = Bridge()  # the next launch
    b.sd = fake_sd
    try:
        b.wait("ready")
        assert b.obj._own_pitch == pytest.approx(fitted)
        b.call("reset_to_preset")
        b.wait("preset_changed", count=2)
        assert b.obj.config.current_params.pitch_semitones == 8.0 and b.obj._own_pitch is None
        b.call("apply_preset", "Female Natural (Clear)")
        b.wait("preset_changed", where=lambda v: v == "Female Natural (Clear)")
        assert b.obj.config.current_params.pitch_semitones == 5.5
    finally:
        b.close()


def room_noise(kind, seconds, db, rng, sr=48000):
    """The noise of a room at this level: hiss, a PC's fan, or mains hum."""
    n = int(seconds * sr)
    if kind == "hum":
        x = sum(np.sin(2 * np.pi * 50 * k * np.arange(n) / sr + k) / k ** 0.7 for k in range(1, 9))
    else:
        x = rng.standard_normal(n + 4096)
        if kind == "fan":
            spectrum = np.fft.rfft(x)
            x = np.fft.irfft(spectrum / np.maximum(np.arange(len(spectrum)) * sr / len(x), 60.0), len(x))
        x = x[2048 : 2048 + n]
    return (x * 10 ** (db / 20) / np.sqrt(np.mean(x**2))).astype(np.float32)


@pytest.mark.parametrize("seed", range(20))
def test_the_noise_gate_is_fitted_to_the_players_voice_and_room(isolated_home, fake_sd, qapp, fit_by_hand, seed):
    """Every voice's gate opens at -52 or -54 dB. The noise of a room over that went out between the words, through the
    pitch shifter; and of a quiet microphone's words a part did not get through."""
    rng = np.random.default_rng(seed)
    voice_db, preset = float(rng.uniform(-50.0, -22.0)), list(eng.TACTICAL_PRESETS)[seed % 8]
    kind, room_db = ("hiss", "fan", "hum")[seed % 3], voice_db - float(rng.uniform(26.0, 45.0))
    said, room = talking(9.0, voice_db, rng), room_noise(kind, 9.0, room_db, rng)
    b = Bridge()
    b.sd = fake_sd
    try:
        b.wait("ready")
        b.call("apply_preset", preset)
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        b.call("fit_voice")
        assert pump(lambda: b.obj._fit_timer.isActive())
        fit_by_hand(b, said + room)
        told = b.wait("notify", where=lambda n: n["title"] == "Fitted to your voice")
        params, before = b.obj.config.current_params, eng.TACTICAL_PRESETS[preset].gate_threshold_db

        def gets_through(sound):
            dsp = eng.RealTimeDSPChain(48000)
            dsp.update_parameters(params)
            blocks = sound[: len(sound) // 256 * 256].reshape(-1, 256)
            opened = [dsp.process_block(block) is not None and dsp._gate_open for block in blocks]
            return np.array(opened), np.sqrt(np.mean(blocks**2, axis=1))

        opened, level = gets_through(said + room)
        words = np.sqrt(np.mean(said[: len(opened) * 256].reshape(-1, 256) ** 2, axis=1))
        words = words > 10 ** ((voice_db - 14.0) / 20)
        assert words.sum() > 300 and opened[words].mean() > 0.97, (preset, voice_db, kind, room_db, params.gate_threshold_db)
        assert gets_through(room)[0][8:].mean() < 0.05, (preset, voice_db, kind, room_db, params.gate_threshold_db)
        gate = params.gate_threshold_db
        if gate == before:
            assert "fits your voice and your room as it is" in told["text"] and b.obj._own_gate is None
        else:
            assert f"The noise gate went from {before:.0f} to {gate:.0f} dB, {'over' if gate > before else 'so that'}" in told["text"]
            assert b.last("params_changed")["gate_threshold_db"] == gate == b.obj._own_gate
            other = list(eng.TACTICAL_PRESETS)[(seed + 3) % 8]
            b.call("apply_preset", other)  # the player's room, whichever voice they pick
            assert pump(lambda: b.obj.config.active_preset == other) and b.obj.config.current_params.gate_threshold_db == gate
            b.call("reset_to_preset")
            assert pump(lambda: b.obj._own_gate is None)
    finally:
        b.close()


@pytest.mark.parametrize("seed", range(20))
def test_a_quiet_microphone_is_turned_up(isolated_home, fake_sd, qapp, fit_by_hand, seed):
    """At -45 dBFS a player went out a quarter as loud as the others, however they set the voice, and Radio lost its
    overdrive. Turned up by Fit to my voice, for that microphone only."""
    rng = np.random.default_rng(seed)
    quiet = seed % 4 != 3
    level = float(rng.uniform(-50.0, -36.0) if quiet else rng.uniform(-27.0, -20.0))
    preset = list(eng.TACTICAL_PRESETS)[seed % 8]
    sound = talking(10.0, level, rng)
    b = Bridge()
    b.sd = fake_sd

    def goes_out():
        stream = [s for s in fake_sd.streams if s.kind == "duplex"][-1]
        channels = stream.kwargs["channels"][0]
        out = [stream.run_block(np.repeat(sound[i : i + 256, None], channels, axis=1))[:, 0] for i in range(0, 48000 * 3, 256)]
        out = np.concatenate(out)
        return 20 * np.log10(np.sqrt(np.mean(out[np.abs(out) > 0.05 * np.abs(out).max()] ** 2)))

    try:
        b.wait("ready")
        b.call("apply_preset", preset)
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        before = goes_out()
        b.call("fit_voice")
        assert pump(lambda: b.obj._fit_timer.isActive())
        fit_by_hand(b, sound)
        told = b.wait("notify", where=lambda n: n["title"] == "Fitted to your voice")["text"]
        engine, boost = b.obj.engine, 20 * np.log10(b.obj.engine.dsp.boost)
        assert ("Your microphone is quiet, so your voice is turned up by" in told) == quiet
        if not quiet:
            assert boost == 0.0 and abs(goes_out() - before) < 3.0
            return
        assert 3.0 < boost < 18.01 and level + boost > -36.0 and level + boost < -20.0
        assert -36.0 < goes_out() < -14.0, (preset, level, boost)
        engine.renew_effects()  # (as after a failure)
        assert 20 * np.log10(engine.dsp.boost) == pytest.approx(boost)
        b.call("select_device", "input", 5)  # the headset's microphone is not known to be quiet
        assert pump(lambda: b.obj._selected["input"] == 5 and engine.dsp.boost == 1.0)
        b.call("select_device", "input", 0)
        assert pump(lambda: engine.dsp.boost > 1.4)
    finally:
        b.close()
    b = Bridge()  # the next launch, which starts the engine by itself
    try:
        b.wait("ready")
        assert pump(lambda: b.obj.engine.is_running)
        assert 20 * np.log10(b.obj.engine.dsp.boost) == pytest.approx(boost)
        b.call("reset_to_preset")
        assert pump(lambda: b.obj.engine.dsp.boost == 1.0)
        b.call("toggle_engine")
        b.call("toggle_engine")
        assert pump(lambda: len([v for v in b.got["engine_state_changed"] if v["state"] == "running"]) >= 2)
        assert b.obj.engine.dsp.boost == 1.0
    finally:
        b.close()


@pytest.mark.parametrize("seed", range(20))
def test_a_microphone_turned_up_later_is_not_turned_up_twice(isolated_home, fake_sd, qapp, gate_by_hand, monkeypatch, seed):
    """The player raised the quiet microphone's volume in Windows after Fit to my voice had turned their voice up (the
    message about it names both): the team heard them up to 15 dB louder than the others from then on."""
    import engine_bridge

    monkeypatch.setattr(engine_bridge, "LOUD_LOOKS", 60)  # (10 s of talking instead of a minute)
    rng = np.random.default_rng(seed)
    level = float(rng.uniform(-48.0, -40.0))
    raised = float(rng.uniform(14.0, 20.0))
    b = Bridge()
    b.sd = fake_sd
    calm, shout = talking(5.0, level, rng, hz=130.0), talking(2.0, level + 10.0, rng, hz=190.0)
    loud = talking(11.0, level + raised, rng, hz=130.0)
    try:
        b.wait("ready")
        boost = eng.fitted_boost(level)
        b.obj._own_boost = (b.obj._label_for("input"), boost)  # Fit to my voice, some time ago
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        engine = b.obj.engine
        for sound in (calm, shout, calm):
            gate_by_hand(b, sound)
        assert len(b.obj._loud_looks) == 60
        assert 20 * np.log10(engine.dsp.boost) == pytest.approx(boost)  # some shouting is no louder microphone
        gate_by_hand(b, loud)
        gate_by_hand(b, loud)
        now = 20 * np.log10(engine.dsp.boost)
        assert level + raised + now < -20.0 and now <= boost - 8.0, (level, raised, now)
        kept = json.loads(b.obj._settings.value("voice/own_boost") or "[\"\", 0.0]")
        assert kept[1] == pytest.approx(now, abs=0.06)
    finally:
        b.close()


def test_a_fit_in_too_much_noise_says_so(isolated_home, fake_sd, qapp, fit_by_hand):
    rng = np.random.default_rng(5)
    b = Bridge()
    b.sd = fake_sd
    try:
        b.wait("ready")
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        b.call("fit_voice")
        assert pump(lambda: b.obj._fit_timer.isActive())
        sound = talking(12.0, -25.0, rng) + room_noise("fan", 12.0, -36.0, rng)
        fit_by_hand(b, sound[: 48000 * 2])
        b.call("set_flag", "mic_muted", True)  # muted for a moment meanwhile: that silence is not the room's
        assert pump(lambda: b.obj.config.mic_muted)
        fit_by_hand(b, sound[48000 * 2 : 48000 * 3])
        b.call("set_flag", "mic_muted", False)
        assert pump(lambda: not b.obj.config.mic_muted)
        fit_by_hand(b, sound[48000 * 3 :])
        told = b.wait("notify", where=lambda n: n["title"] == "Fitted to your voice")
        assert told["level"] == "warning" and "a lot of noise in your room" in told["text"]
        assert -45.0 <= b.obj.config.current_params.gate_threshold_db <= -32.0
    finally:
        b.close()


def test_with_the_ai_voice_on_only_the_gate_is_fitted(isolated_home, fake_sd, qapp, fit_by_hand, onnx_models):
    rng = np.random.default_rng(6)
    b = Bridge()
    b.sd = fake_sd
    try:
        b.wait("ready")
        b.call("apply_preset", "Female Natural (Clear)")
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        b.call("load_onnx_model", str(onnx_models["direct"]))
        b.wait("onnx_changed", where=lambda v: v["enabled"], timeout=20)
        b.call("fit_voice")
        assert pump(lambda: b.obj._fit_timer.isActive())
        fit_by_hand(b, talking(9.0, -25.0, rng) + room_noise("fan", 9.0, -52.0, rng))
        told = b.wait("notify", where=lambda n: n["title"] == "Fitted to your voice")["text"]
        assert told.startswith("The noise gate went from -54 to -4") and "Hz" not in told
        assert b.obj.config.current_params.pitch_semitones == 5.5 and b.obj._own_pitch is None
    finally:
        b.close()


def test_fit_to_my_voice_says_what_it_needs(isolated_home, fake_sd, qapp, fit_by_hand, monkeypatch):
    import engine_bridge

    b = Bridge()
    b.sd = fake_sd
    silence = np.zeros(48000, np.float32)
    try:
        b.wait("ready")
        b.call("apply_preset", "Deep Shadow (Omen)")
        b.call("fit_voice")
        b.wait("notify", where=lambda n: n["title"] == "Start the audio engine first")
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        b.call("set_flag", "mic_muted", True)
        b.call("fit_voice")
        b.wait("notify", where=lambda n: n["title"] == "Your microphone is muted")
        b.call("set_flag", "mic_muted", False)
        assert b.got["fit_state"] == []
        b.call("fit_voice")
        assert pump(lambda: b.obj._fit_timer.isActive())
        b.call("fit_voice")  # pressed again: stops listening
        b.wait("fit_state", where=lambda v: v["running"] is False)
        assert not b.obj._fit_timer.isActive()
        monkeypatch.setattr(engine_bridge, "FIT_WAIT_S", 0.05)
        b.call("fit_voice")
        assert pump(lambda: b.obj._fit_timer.isActive())
        time.sleep(0.06)
        fit_by_hand(b, silence)
        b.wait("notify", where=lambda n: n["title"] == "Didn't hear enough of you")
        monkeypatch.setattr(engine_bridge, "FIT_WAIT_S", 20.0)
        b.call("fit_voice")
        assert pump(lambda: b.obj._fit_timer.isActive())
        b.call("toggle_engine")  # stopped meanwhile
        assert pump(lambda: not b.obj.engine.is_running)
        QMetaObject.invokeMethod(b.obj, "_listen_for_pitch", Qt.ConnectionType.BlockingQueuedConnection)
        assert not b.obj._fit_timer.isActive() and b.obj._own_pitch is None
        assert b.obj.config.current_params.pitch_semitones == -4.2
    finally:
        b.close()


@pytest.mark.parametrize("seed", range(20))
def test_only_a_voice_that_stays_under_the_noise_gate_is_told(isolated_home, fake_sd, qapp, gate_by_hand, seed):
    """Not for a voice that gets through, and not for breath, keys, hum or hiss under the gate while nobody talks."""
    rng = np.random.default_rng(seed)
    n = 48000 * 12
    t, quiet = np.arange(n) / 48000, 10 ** (rng.uniform(-70.0, -60.0) / 20)
    noise = rng.standard_normal(n)
    kind = ("voice", "breath", "keys", "hum", "muted")[seed % 5]
    if kind == "voice":
        sound = talking(12.0, float(rng.uniform(-46.0, -15.0)), rng)
    elif kind == "breath":
        sound = quiet * 3 * np.convolve(noise, np.hanning(40) / 20, "same") * np.maximum(0.0, np.sin(2 * np.pi * 0.25 * t)) ** 2
    elif kind == "keys":
        sound = quiet * 3 * noise * np.exp(-np.modf(t * rng.uniform(4, 9))[0] * 60)
    elif kind == "hum":
        sound = quiet * (np.sin(2 * np.pi * rng.choice([100, 120, 150]) * t) + 0.5 * np.sin(2 * np.pi * 50 * t)) + quiet / 30 * noise
    else:
        sound = talking(12.0, -62.0, rng)
    b = Bridge()
    b.sd = fake_sd
    try:
        b.wait("ready")
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        if kind == "muted":
            b.call("set_flag", str(rng.choice(["mic_muted", "bypass_effects"])), True)
        assert gate_by_hand(b, (sound + 1e-5 * noise).astype(np.float32)) == []
        assert (b.obj._gate_through + b.obj._gate_kept >= 40) == (kind == "voice")  # (else still waiting to hear one)
        assert b.obj._gate_timer.isActive()  # (nobody was quiet for long, or nobody talked)
    finally:
        b.close()


@pytest.mark.parametrize("seed", range(20))
def test_a_player_is_told_once_that_a_voice_can_suit_them_better(isolated_home, fake_sd, qapp, gate_by_hand, seed):
    """A man who talks at 100 Hz came out at 137 Hz on Female Natural, a man's pitch on a woman's voice, and Fit to my voice
    was a button on another page that nothing led to."""
    rng = np.random.default_rng(seed)
    hz, preset = float(rng.uniform(80.0, 220.0)), str(rng.choice(list(eng.TACTICAL_PRESETS)))
    params = eng.TACTICAL_PRESETS[preset]
    fitted = eng.fitted_pitch(params, hz)
    off = 0.0 if fitted is None else abs(fitted - params.pitch_semitones)
    if 1.0 < off < 3.0:  # (too close to the 2 semitones for the glides in this voice)
        hz *= 0.8
        off = abs(eng.fitted_pitch(params, hz) - params.pitch_semitones)
    first = ("start on it", "pick it later", "pitch by hand", "already fitted")[seed % 4]
    b = Bridge()
    b.sd = fake_sd

    def told():
        return [n["text"] for n in b.notes("info") if n["title"].endswith("can suit you better")]

    try:
        b.wait("ready")
        b.call("apply_preset", "Tactical Comms (Radio)" if first == "pick it later" else preset)
        if first == "pitch by hand":
            b.call("set_param", "pitch_semitones", params.pitch_semitones + 0.4)
            assert pump(lambda: not b.obj._pending and b.obj.config.current_params.pitch_semitones != params.pitch_semitones)
        elif first == "already fitted":
            b.obj._own_pitch = hz
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        gate_by_hand(b, talking(10.0, -24.0, rng, hz=hz))
        assert abs(12 * np.log2(b.obj._talks_at / hz)) < 0.8
        if first == "pick it later":
            assert told() == []
            b.call("apply_preset", preset)
            b.wait("preset_changed", where=lambda v: v == preset)
        wanted = first in ("start on it", "pick it later") and off > 2.0
        assert len(told()) == wanted, (preset, hz, off)
        if wanted:
            assert f"You talk at about {b.obj._talks_at:.0f} Hz" in told()[0] and "press Fit to my voice" in told()[0]
            b.call("apply_preset", "Tactical Comms (Radio)")
            b.call("apply_preset", preset)
            b.wait("preset_changed", where=lambda v: v == preset, count=2)
            assert len(told()) == 1
    finally:
        b.close()
    if wanted:
        b = Bridge()  # the next launch
        b.sd = fake_sd
        try:
            b.wait("ready")
            assert pump(lambda: b.obj.engine.is_running)
            gate_by_hand(b, talking(10.0, -24.0, rng, hz=hz))
            assert b.obj._talks_at and told() == []
        finally:
            b.close()


@pytest.mark.parametrize("seed", range(20))
def test_a_microphone_that_cuts_the_voice_off_is_told(isolated_home, fake_sd, qapp, gate_by_hand, seed):
    """Turned up too far in Windows, a microphone cuts the top off every loud word, and all voices sounded rough for it,
    with nothing to say why. A loud voice that stays just under full scale is fine."""
    rng = np.random.default_rng(seed)
    over = float(rng.uniform(7.0, 16.0) if seed % 2 else rng.uniform(-9.0, -0.3))  # its loudest peak over full scale (dB)
    sound = talking(11.0, -20.0, rng, hz=145.0)
    sound = np.clip(sound / np.abs(sound).max() * 10 ** (over / 20), -1.0, 1.0).astype(np.float32)
    b = Bridge()
    b.sd = fake_sd

    def told():
        return [n["text"] for n in b.notes("warning") if n["title"] == "Your microphone is too loud"]

    try:
        b.wait("ready")
        b.call("apply_preset", str(rng.choice(list(eng.TACTICAL_PRESETS))))
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        gate_by_hand(b, sound)
        assert b.obj._talks_at  # it was judged
        assert len(told()) == seed % 2, (over, b.obj._gate_cut_off)
        if seed % 2:
            assert told()[0].startswith("Microphone (Realtek Audio) is turned up so far")
            b.call("toggle_engine")
            b.call("toggle_engine")
            assert pump(lambda: len([s for s in fake_sd.streams if s.kind == "duplex"]) == 2 and b.obj.engine.is_running)
            gate_by_hand(b, sound)
            assert len(told()) == 1  # they know
    finally:
        b.close()


@pytest.mark.parametrize("seed", range(20))
def test_a_room_that_is_louder_than_the_noise_gate_is_told(isolated_home, fake_sd, qapp, gate_by_hand, seed):
    """A fan at -48 dBFS went out all the time, through the pitch shifter, and only the team knew. Not told for a room
    under the gate, nor for what is no steady noise."""
    rng = np.random.default_rng(seed)
    kind, loud = ("hiss", "fan", "hum")[seed % 3], seed % 4 != 3
    room = room_noise(kind, 10.8, float(rng.uniform(-46.0, -36.0) if loud else rng.uniform(-75.0, -64.0)), rng)
    title = "Your team hears the noise of your room"
    b = Bridge()
    b.sd = fake_sd

    def start():
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)

    def told():
        return [n["text"] for n in b.notes("warning") if n["title"] == title]

    try:
        b.wait("ready")
        start()
        gate_by_hand(b, talking(10.0, -24.0, rng) + room[: 48000 * 10])  # the pauses between the words are not enough
        assert told() == [] and b.obj._gate_timer.isActive()
        gate_by_hand(b, room)
        assert len(told()) == loud
        assert not b.obj._gate_timer.isActive()  # both judged
        if loud:
            assert "Microphone (Realtek Audio) picks up a steady noise" in told()[0] and "Fit to my voice" in told()[0]
        if seed >= 8:
            return
        b.call("toggle_engine")
        start()
        gate_by_hand(b, room)
        assert len(told()) == loud  # they know
    finally:
        b.close()
    b = Bridge()  # the next launch starts the engine by itself
    b.sd = fake_sd
    try:
        b.wait("ready")
        assert pump(lambda: b.obj.engine.is_running)
        gate_by_hand(b, room)
        assert told() == []
        b.call("set_param", "gate_threshold_db", -60.0)  # moved, and still under the noise
        b.call("toggle_engine")
        start()
        gate_by_hand(b, room)
        assert len(told()) == loud
    finally:
        b.close()


def test_moving_hear_myself_to_another_device_says_when_it_cannot(bridge, fake_sd):
    """Picking the cable or headphones that will not open, while Hear Myself plays, used to go silent with no word."""
    bridge.call("set_flag", "hear_myself", True)
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    assert pump(lambda: bridge.obj.engine.monitor_stream is not None)
    bridge.call("select_device", "monitor", 2)  # the cable itself
    bridge.wait("notify", where=lambda n: n["title"] == "Hear Myself needs another device")
    assert bridge.obj.engine.monitor_stream is None
    fake_sd.fail_open = "Device in use"
    bridge.call("select_device", "monitor", 4)  # headphones that refuse to open
    note = bridge.wait("notify", where=lambda n: n["title"] == "Hear Myself couldn't open your headphones")
    assert "Headphones" in note["text"] and "still hears you" in note["text"]
    fake_sd.fail_open = ""
    fake_sd.busy = {4}  # a music program holds them on its own: say that, not to plug them in
    bridge.call("set_flag", "hear_myself", False)
    bridge.call("set_flag", "hear_myself", True)
    note = bridge.wait("notify", count=2, where=lambda n: n["title"] == "Hear Myself couldn't open your headphones")
    assert "Another program is using this device" in note["text"]
    fake_sd.busy = set()
    bridge.call("select_device", "monitor", 4)
    assert pump(lambda: bridge.obj.engine.monitor_stream is not None)
    assert bridge.obj.engine.monitor_stream.kwargs["device"] == 4
    bridge.call("toggle_engine")


def test_hear_myself_on_the_device_the_running_engine_still_plays_to_says_what_helps(bridge, tmp_path):
    """A profile's devices apply at the next start. Its headphones, until then the output, "couldn't be opened": check that
    they are plugged in."""
    profile = str(tmp_path / "cable.json")
    bridge.call("select_device", "monitor", 1)
    bridge.call("set_flag", "hear_myself", True)
    bridge.call("save_profile", profile)  # the cable is the output, the speakers are for Hear Myself
    bridge.wait("notify", where=lambda n: n["title"] == "Profile saved")
    bridge.call("select_device", "output", 1)
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    assert bridge.obj.engine.primary_stream.kwargs["device"][1] == 1
    bridge.call("load_profile", profile)
    note = bridge.wait("notify", where=lambda n: "needs a restart" in n["title"])
    assert "Speakers" in note["text"] and "Stop and start the engine" in note["text"]
    assert not any("couldn't open" in n["title"] for n in bridge.got["notify"])
    bridge.call("toggle_engine")
    bridge.call("toggle_engine")
    assert pump(lambda: bridge.obj.engine.monitor_stream is not None)
    streams = bridge.obj.engine.primary_stream, bridge.obj.engine.monitor_stream
    assert streams[0].kwargs["device"][1] == 2 and streams[1].kwargs["device"] == 1


def test_switching_hear_myself_off_lets_the_fade_out_play(bridge):
    """The headphone stream used to close the moment Hear Myself went off, before its callback could fade the voice
    out: the player heard it cut off mid-word. It now closes once the fade has played."""
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    bridge.call("set_flag", "hear_myself", True)
    assert pump(lambda: bridge.obj.engine.monitor_stream is not None)
    monitor = bridge.obj.engine.monitor_stream
    bridge.call("set_flag", "hear_myself", False)
    assert pump(lambda: not bridge.obj.config.hear_myself)
    assert monitor.started and not monitor.closed  # still open: its next callback fades the voice out
    assert pump(lambda: monitor.closed) and bridge.obj.engine.monitor_stream is None  # then it closes
    for value in (True, False, True):  # back on before the old stream's close: the new stream is kept
        bridge.call("set_flag", "hear_myself", value)
    assert pump(lambda: bridge.obj.config.hear_myself and bridge.obj.engine.monitor_stream is not None)
    pump(timeout=0.3)
    assert bridge.obj.engine.monitor_stream is not None and bridge.obj.engine.monitor_stream.started
    bridge.call("toggle_engine")


def test_a_device_that_stops_calling_back_stops_the_engine_with_a_message(isolated_home, fake_sd, qapp, monkeypatch):
    """Unplugging the mic or the cable mid-session just stops the stream's callback, with no error: the window kept
    saying Live and nothing reached the game. Two checks in a row that find the callback silent stop the engine and
    tell the player (one alone could be the first check after the PC wakes up, before the stream has resumed)."""
    import engine_bridge

    monkeypatch.setattr(engine_bridge, "AUDIO_WATCHDOG_INTERVAL_MS", 10_000_000)  # checks by hand below
    monkeypatch.setattr(engine_bridge, "AUDIO_LOST_AFTER_S", 0.3)
    b = Bridge()
    try:
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        duplex = [s for s in fake_sd.streams if s.kind == "duplex"][-1]
        block = np.stack([np.full(256, 0.1, np.float32)] * 2, axis=1)

        def check():
            b.call("_check_audio_alive")
            pump(timeout=0.05)

        check()
        assert b.obj.engine.is_running  # no callback yet (a device can take a moment to start): not judged
        duplex.run_block(block)
        time.sleep(0.35)
        check()
        assert b.obj.engine.is_running  # one silent check
        duplex.run_block(block)  # the stream came back
        check()
        time.sleep(0.35)
        check()
        assert b.obj.engine.is_running  # the count started again
        check()
        note = b.wait("notify", where=lambda n: n["title"] == "Your audio device stopped")
        assert note["level"] == "error" and "unplugged" in note["text"]
        assert not b.obj.engine.is_running and duplex.closed
        assert b.last("engine_state_changed")["state"] == "waiting"  # for the device, to start again by itself
    finally:
        b.close()


def _lose_the_device(b, fake_sd):
    """Runs the engine until its stream stops calling back, and the watchdog (checked by hand) gives up on it."""
    duplex = [s for s in fake_sd.streams if s.kind == "duplex"][-1]
    duplex.run_block(np.zeros((256, duplex.kwargs["channels"][0]), np.float32))
    time.sleep(0.25)
    for _ in range(2):  # two silent checks in a row
        b.call("_check_audio_alive")
        pump(timeout=0.05)
    note = b.wait("notify", where=lambda n: n["title"] == "Your audio device stopped")
    assert duplex.closed and b.last("engine_state_changed")["state"] == "waiting"
    return note


@pytest.fixture
def watched_by_hand(monkeypatch):
    import engine_bridge

    monkeypatch.setattr(engine_bridge, "AUDIO_WATCHDOG_INTERVAL_MS", 10_000_000)  # checks by hand
    monkeypatch.setattr(engine_bridge, "AUDIO_LOST_AFTER_S", 0.2)
    monkeypatch.setattr(engine_bridge, "AUDIO_RETRY_S", (0.0,))  # every check tries


def test_the_engine_starts_again_by_itself_once_its_device_is_back(isolated_home, fake_sd, qapp, watched_by_hand):
    """After a device stopped (a USB mic unplugged, the PC asleep, another app holding it) the player had to leave the
    match for the tray window and press Start. The engine starts again by itself as soon as its devices are back, and
    only on those: never quietly on another microphone."""
    b = Bridge()
    try:
        b.call("select_device", "input", 5)  # the USB headset's mic
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        note = _lose_the_device(b, fake_sd)
        assert "by itself" in note["text"]
        fake_sd.devices[5]["max_input_channels"] = 0  # unplugged
        streams = len(fake_sd.streams)
        for _ in range(3):
            b.call("_check_audio_alive")
            pump(timeout=0.05)
        assert not b.obj.engine.is_running and len(fake_sd.streams) == streams
        assert b.last("devices_changed")["selected"]["input"] is None  # the page: "... (not connected)"
        assert b.obj._selected["input"] == 0  # what is there now, for a Start by hand
        assert b.last("engine_state_changed")["state"] == "waiting"
        fake_sd.devices[5]["max_input_channels"] = 1  # plugged back in
        b.call("_check_audio_alive")
        note = b.wait("notify", where=lambda n: n["title"] == "Your voice is back")
        assert note["text"] == "The audio engine started on Headset Microphone (USB Headset)."
        assert b.obj.engine.is_running
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (5, 2)
        assert b.last("devices_changed")["selected"]["input"] == 5
        assert b.last("engine_state_changed")["state"] == "running"
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
    finally:
        b.close()


def test_a_launch_without_the_windows_audio_service_says_so_and_recovers(isolated_home, qapp, monkeypatch):
    """The service stopped or still starting at launch: the window opens, says why there are no devices, and Rescan or
    Start look again."""
    from fakes import FakeSoundDevice

    why = "Windows' sound system does not answer. The Windows Audio service is not running. Restart the PC."
    sd, up = FakeSoundDevice(), []

    def load():
        if up and not eng.SOUNDDEVICE_AVAILABLE:
            eng.sd, eng.SOUNDDEVICE_AVAILABLE, eng.sound_system_error = sd, True, ""
        return eng.SOUNDDEVICE_AVAILABLE

    for name, value in (("sd", None), ("SOUNDDEVICE_AVAILABLE", False), ("sound_system_error", why),
                        ("load_sound_system", load)):
        monkeypatch.setattr(eng, name, value)
    b = Bridge()
    try:
        assert b.wait("notify", where=lambda n: n["title"] == "No sound devices")["text"] == why
        assert b.last("devices_changed")["inputs"] == []
        b.call("toggle_engine")
        assert b.wait("notify", where=lambda n: n["title"] == "Couldn't start the audio engine")["text"] == why
        b.call("rescan_devices")
        b.wait("notify", count=2, where=lambda n: n["title"] == "No sound devices")
        assert not b.notes("info")
        up.append(True)  # the service is back
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        assert sd.streams[-1].kwargs["device"] == (0, 2)
        b.call("toggle_engine")
        assert pump(lambda: b.last("engine_state_changed")["state"] == "stopped")
    finally:
        b.close()


def test_a_sound_system_that_does_not_come_back_is_no_error_at_every_look(bridge, fake_sd, watched_by_hand, monkeypatch):
    """PortAudio is restarted to find a device again. With the Windows Audio service down it stayed shut down, and asking
    it for the devices raised: "Something went wrong" at every try, and Start and Rescan did nothing."""
    down = [True]

    def initialize():
        if down:
            raise RuntimeError("Error initializing PortAudio: 'AUDCLNT_E_SERVICE_NOT_RUNNING' [WASAPI error]")
        fake_sd.initialized = True

    def query_devices(device=None, _real=fake_sd.query_devices):
        assert fake_sd.initialized, "PortAudio not initialized [PaErrorCode -10000]"
        return _real(device)

    monkeypatch.setattr(fake_sd, "_initialize", initialize)
    monkeypatch.setattr(fake_sd, "query_devices", query_devices)
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    _lose_the_device(bridge, fake_sd)
    for _ in range(3):
        bridge.call("_check_audio_alive")
    assert pump(lambda: bridge.last("devices_changed")["inputs"] == [])
    assert bridge.last("engine_state_changed")["state"] == "waiting"
    assert [n["title"] for n in bridge.notes("error")] == ["Your audio device stopped"]
    bridge.call("rescan_devices")
    note = bridge.wait("notify", where=lambda n: n["title"] == "No sound devices")
    assert "Windows Audio service is not running" in note["text"]
    down.clear()  # the service is back
    bridge.call("_check_audio_alive")
    bridge.wait("notify", where=lambda n: n["title"] == "Your voice is back")
    assert bridge.last("engine_state_changed")["state"] == "running" and len(bridge.last("devices_changed")["inputs"]) > 1


def test_the_other_of_two_same_microphones_is_not_taken_for_the_unplugged_one(isolated_home, fake_sd, qapp, watched_by_hand):
    """Two USB sound chips with the same name, a webcam and the headset: with the headset unplugged, its name without the
    number is the webcam's, and the voice went out on that one, for good."""
    fake_sd.devices[0]["name"] = "Microphone (USB Audio Device)"
    fake_sd.devices[5]["name"] = "Microphone (2- USB Audio Device)"
    b = Bridge()
    try:
        b.call("select_device", "input", 5)
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        _lose_the_device(b, fake_sd)
        fake_sd.devices[5]["max_input_channels"] = 0  # unplugged
        b.call("_check_audio_alive")
        b.wait("devices_changed", where=lambda v: v["selected"]["input"] != 5)
        assert not b.obj.engine.is_running and b.last("engine_state_changed")["state"] == "waiting"
    finally:
        b.close()
    b = Bridge()  # and at the next launch, with only the webcam there
    try:
        b.wait("notify", where=lambda n: n["title"] == "Waiting for your audio device")
        assert not b.obj.engine.is_running
        fake_sd.devices[5]["max_input_channels"] = 1
        b.call("_check_audio_alive")
        b.wait("notify", where=lambda n: n["title"] == "Your voice is back")
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (5, 2)
    finally:
        b.close()


@pytest.mark.parametrize("role, picked, start", [("input", 5, 0), ("output", 4, 2)])
def test_a_device_that_does_not_open_leaves_the_old_one_running(bridge, fake_sd, role, picked, start):
    """Picking a device another program holds while the engine runs: the engine stayed stopped, and the game heard
    nothing until the player had picked the old one again and pressed Start."""
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    fake_sd.busy = {picked}
    bridge.call("select_device", role, picked)
    note = bridge.wait("notify", where=lambda n: n["title"] == "Couldn't switch audio device")
    now, tried = bridge.obj._label_for(role), fake_sd.devices[picked]["name"]
    assert note["text"].startswith(f"{tried}: Another program is using this device") and "-9996" in note["text"]
    assert note["text"].endswith(f"V-COMMS goes on with {fake_sd.devices[start]['name']}.")
    engine = bridge.obj.engine
    assert engine.is_running and engine.primary_stream.started
    assert engine.primary_stream.kwargs["device"][0 if role == "input" else 1] == start
    assert bridge.wait("devices_changed", count=3)["selected"][role] == start  # the box goes back too
    assert getattr(bridge.obj.config, f"{role}_device_name") == now  # and the next launch
    assert bridge.obj._settings.value(f"devices/{role}") == now
    assert bridge.last("engine_state_changed")["state"] == "running"

    fake_sd.busy = {picked, start}  # not even the old one opens any more
    bridge.call("select_device", role, picked)
    note = bridge.wait("notify", count=2, where=lambda n: n["title"] == "Couldn't switch audio device")
    assert "goes on" not in note["text"]
    pump(timeout=0.05)
    assert not engine.is_running and bridge.last("engine_state_changed")["state"] == "error"


def test_streams_that_open_and_never_deliver_sound_are_opened_again(isolated_home, fake_sd, qapp, watched_by_hand,
                                                                    monkeypatch):
    """A Bluetooth headset between two devices, a driver that was just updated: the streams open without an error and
    never call back. The window said Live and the game heard nothing, for good. The engine opens them again until sound
    comes, says so once, and says the voice is back only when it is."""
    monkeypatch.setattr(eng.AudioEngineManager, "FIRST_CALLBACK_GRACE_S", 0.1)
    b = Bridge()

    def check():  # returns once the bridge is through with it, however busy the PC is
        QMetaObject.invokeMethod(b.obj, "_check_audio_alive", Qt.ConnectionType.BlockingQueuedConnection)
        QCoreApplication.processEvents()

    try:
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        for start in range(1, 4):
            assert b.obj.engine.is_running and len([s for s in fake_sd.streams if s.kind == "duplex"]) == start
            check()
            assert b.obj.engine.is_running  # it may still be starting
            time.sleep(0.35)
            b.obj._audio_strikes = 0  # (on a busy PC the check above can already have counted)
            check()
            check()  # two silent checks in a row
            assert not b.obj.engine.is_running and b.last("engine_state_changed")["state"] == "waiting"
            assert len(b.notes("error")) == 1 and b.notes("success") == []  # said once
            check()  # and tried again
        assert b.notes("error")[0]["title"] == "No sound comes from your devices"
        [s for s in fake_sd.streams if s.kind == "duplex"][-1].run_block(np.zeros((256, 2), np.float32))
        check()
        assert [n["title"] for n in b.notes("success")] == ["Your voice is back"] and b.obj._dead_starts == 0
        assert b.obj.engine.is_running
    finally:
        b.close()


def test_a_problem_report_says_the_engine_waits_for_its_device_and_why_a_start_failed(isolated_home, fake_sd, qapp,
                                                                                       watched_by_hand):
    """A report sent while V-COMMS waited for an unplugged device said "Audio engine: stopped", and none said why the
    last start failed: the first thing to know about a "no audio" report."""
    b = Bridge()
    try:
        b.call("select_device", "input", 5)
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        _lose_the_device(b, fake_sd)
        fake_sd.devices[5]["max_input_channels"] = 0  # still unplugged
        for _ in range(2):
            b.call("_check_audio_alive")
            pump(timeout=0.05)
        b.call("prepare_report", "Qt")
        diag = b.wait("report_ready")["diagnostics"]
        assert "Audio engine: waiting for its devices to come back, 2 tries so far" in diag, diag
        assert "Last start error" not in diag
        fake_sd.fail_open = "Error opening InputStream: Device unavailable [PaErrorCode -9985]"
        b.call("toggle_engine")  # a start by hand ends the wait, and fails
        b.wait("notify", where=lambda n: n["title"] == "Couldn't start the audio engine")
        b.call("prepare_report", "Qt")
        diag = b.wait("report_ready", count=2)["diagnostics"]
        assert "Audio engine: stopped after a failed start" in diag, diag
        assert "Last start error: " in diag and "PaErrorCode -9985" in diag
        fake_sd.fail_open = ""
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        b.call("prepare_report", "Qt")
        diag = b.wait("report_ready", count=3)["diagnostics"]
        assert "Audio engine: running" in diag and "Last start error" not in diag
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
    finally:
        b.close()


def test_the_ai_voice_model_stays_loaded_while_waiting_for_the_device(isolated_home, fake_sd, qapp, watched_by_hand,
                                                                    onnx_models, monkeypatch):
    """Starting again must not load the AI voice's model again: seconds of silence (HuBERT alone is ~360 MB)."""
    b = Bridge()
    try:
        b.call("load_onnx_model", str(onnx_models["rvc_okada"]))
        b.wait("onnx_changed", where=lambda v: v["enabled"])
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        streamer = b.obj.engine.dsp.onnx_streamer
        loads = []
        monkeypatch.setattr(type(streamer), "load_model", lambda self, path: (loads.append(path), (False, "no"))[1])
        _lose_the_device(b, fake_sd)
        assert streamer.active
        b.call("_check_audio_alive")
        b.wait("notify", where=lambda n: n["title"] == "Your voice is back")
        assert b.obj.engine.dsp.onnx_streamer is streamer and streamer.active and loads == []
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
    finally:
        b.close()


def test_a_headset_that_connects_after_launch_is_waited_for(isolated_home, fake_sd, qapp, watched_by_hand):
    """A Bluetooth or USB headset often connects a few seconds after Windows signs in, after V-COMMS has started with
    Windows: the engine left running on its mic waits for it, instead of failing to start or starting on another mic.
    Quitting while it waits keeps it meant to run: the next launch waits again."""
    b = Bridge()
    try:
        b.call("select_device", "input", 5)  # the headset's mic
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    finally:
        b.close()  # signed out with the engine running
    fake_sd.devices[5]["max_input_channels"] = 0  # not connected yet at the next sign-in
    streams = len(fake_sd.streams)
    for _launch in range(2):
        b = Bridge()
        try:
            note = b.wait("notify", where=lambda n: n["title"] == "Waiting for your audio device")
            assert note["level"] == "warning"  # a tray balloon while the window is hidden
            assert note["text"].startswith("Headset Microphone (USB Headset) isn't connected yet")
            assert b.last("engine_state_changed")["state"] == "waiting"
            b.call("_check_audio_alive")
            pump(timeout=0.05)
            assert not b.obj.engine.is_running and len(fake_sd.streams) == streams
        finally:
            b.close()
    b = Bridge()
    try:
        b.wait("notify", where=lambda n: n["title"] == "Waiting for your audio device")
        fake_sd.devices[5]["max_input_channels"] = 1  # connected
        b.call("_check_audio_alive")
        b.wait("notify", where=lambda n: n["title"] == "Your voice is back")
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (5, 2)
        assert b.last("engine_state_changed")["state"] == "running"
    finally:
        b.close()  # quit while running
    b = Bridge()
    try:
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        assert b.notes("warning") == []
    finally:
        b.close()


def test_a_default_headset_that_connects_after_launch_is_waited_for_too(isolated_home, fake_sd, qapp, watched_by_hand):
    """The player never picked a microphone: Windows' default was right. At the next sign-in the headset was still
    connecting, Windows' default was the webcam for those seconds, and V-COMMS started on it for good."""
    fake_sd.hostapis[0]["default_input_device"] = 5  # the headset's mic
    b = Bridge()
    try:
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (5, 2)
    finally:
        b.close()  # signed out with the engine running
    fake_sd.devices[5]["max_input_channels"] = 0  # not connected yet at the next sign-in
    fake_sd.hostapis[0]["default_input_device"] = 0
    streams = len(fake_sd.streams)
    for launch in range(2):
        b = Bridge()
        try:
            note = b.wait("notify", where=lambda n: n["title"] == "Waiting for your audio device")
            assert note["text"].startswith("Headset Microphone (USB Headset) isn't connected yet")
            b.call("_check_audio_alive")
            pump(timeout=0.05)
            assert not b.obj.engine.is_running and len(fake_sd.streams) == streams
            if launch:
                fake_sd.devices[5]["max_input_channels"] = 1  # connected
                b.call("_check_audio_alive")
                b.wait("notify", where=lambda n: n["title"] == "Your voice is back")
                assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (5, 2)
        finally:
            b.close()
    # both are there and the player made the other one Windows' default: that one, as before
    b = Bridge()
    try:
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (0, 2)
        b.call("reset_all", False)
        b.wait("notify", where=lambda n: n["title"] == "Settings reset")
    finally:
        b.close()
    assert not appdata.qsettings().contains("engine/last_input")


def _add_device(fake_sd, like, name):
    """Another device in the fake's list, plugged in just now. Returns its id."""
    fake_sd.devices.append({**fake_sd.devices[like], "name": name})
    return len(fake_sd.devices) - 1


def _mic_in_use(fake_sd):
    return [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"][0]


def test_start_without_an_output_leaves_the_box_with_what_is_waited_for(isolated_home, fake_sd, qapp, watched_by_hand):
    """Start while V-COMMS waits for the headset, with no output device there: it goes on waiting, and the Devices page
    showed another microphone from then on, as if that one were in use."""
    b = Bridge()
    try:
        b.wait("ready")
        b.call("select_device", "input", 5)
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        _lose_the_device(b, fake_sd)
        fake_sd.devices[5]["max_input_channels"] = 0
        for device in fake_sd.devices:
            device["max_output_channels"] = 0
        b.call("_check_audio_alive")
        assert pump(lambda: b.last("engine_state_changed")["state"] == "waiting")
        b.call("toggle_engine")
        b.wait("notify", where=lambda n: n["title"] == "No output device found")
        shown = b.last("devices_changed")
        assert shown["selected"]["input"] is None and shown["missing"]["input"] == HEADSET_MIC_LABEL
    finally:
        b.close()


@pytest.mark.parametrize("when", ["before", "while waiting"])
def test_a_new_headset_is_not_kept_waiting_for_the_old_one(isolated_home, fake_sd, qapp, watched_by_hand, when, tmp_path):
    """The player never picked a microphone and has another headset now: V-COMMS waited for the old one as long as it ran,
    and the game heard nothing. The webcam, which was there all along, is still no reason to start."""
    fake_sd.hostapis[0]["default_input_device"] = 5
    b = Bridge()
    try:
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
    finally:
        b.close()
    fake_sd.devices[5]["max_input_channels"] = 0  # sold
    fake_sd.hostapis[0]["default_input_device"] = 0
    new = None
    if when == "before":
        new = _add_device(fake_sd, 0, "Microphone (New Headset)")
        fake_sd.hostapis[0]["default_input_device"] = new
    b = Bridge()
    try:
        if new is None:
            b.wait("notify", where=lambda n: n["title"] == "Waiting for your audio device")
            payload = b.last("devices_changed")
            assert payload["selected"]["input"] is None  # (it showed the webcam as selected: clicking it did nothing)
            assert payload["missing"] == {"input": HEADSET_MIC_LABEL} and not b.obj.config.input_device_name
            new = _add_device(fake_sd, 0, "Microphone (New Headset)")
            fake_sd.hostapis[0]["default_input_device"] = new
            b.call("_check_audio_alive")
        assert pump(lambda: b.obj.engine.is_running) and _mic_in_use(fake_sd) == new
        assert pump(lambda: b.last("devices_changed")["selected"]["input"] == new)
        assert b.last("devices_changed")["missing"] == {}
        b.call("save_profile", str(tmp_path / "p.json"))
        b.wait("notify", where=lambda n: n["title"] == "Profile saved")
        assert "New Headset" in json.loads((tmp_path / "p.json").read_text(encoding="utf-8"))["input_device_name"]
    finally:
        b.close()


def test_an_output_used_for_want_of_the_cable_is_not_waited_for(isolated_home, fake_sd, qapp, watched_by_hand):
    """Started once before VB-CABLE was installed, V-COMMS ran on the headphones. With the cable there and the headphones
    not yet, the next launch waited for the headphones and then played into them, and the game heard nothing."""
    cables = [i for i, d in enumerate(fake_sd.devices) if "CABLE" in d["name"].upper()]
    before = {i: dict(fake_sd.devices[i]) for i in cables}
    for i in cables:
        fake_sd.devices[i].update(max_input_channels=0, max_output_channels=0)
    b = Bridge()
    try:
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        used = [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"][1]
    finally:
        b.close()
    for i in cables:
        fake_sd.devices[i].update(before[i])
    fake_sd.devices[used]["max_output_channels"] = 0
    b = Bridge()
    try:
        assert pump(lambda: b.obj.engine.is_running)
        assert "CABLE Input" in b.obj._label_for("output") and b.notes("warning") == []
    finally:
        b.close()


def test_a_stand_in_is_forgotten_once_another_microphone_is_picked(isolated_home, fake_sd, qapp, watched_by_hand):
    """The headset was away and a start by hand used the built-in mic. The player then picked a desk mic: when that one
    dropped out for a moment, V-COMMS started on the built-in mic by itself, for good."""
    desk = _add_device(fake_sd, 5, "Desk Mic (Blue Yeti)")
    b = Bridge()
    try:
        b.call("select_device", "input", 5)
        assert pump(lambda: b.obj.config.input_device_name == HEADSET_MIC_LABEL)
        fake_sd.devices[5]["max_input_channels"] = 0
        b.call("rescan_devices")
        b.call("toggle_engine")
        b.wait("notify", where=lambda n: n["title"] == "Your microphone isn't connected")
        assert _mic_in_use(fake_sd) == 0
        b.call("select_device", "input", desk)
        assert pump(lambda: _mic_in_use(fake_sd) == desk)
        fake_sd.devices[desk]["max_input_channels"] = 0
        _lose_the_device(b, fake_sd)
        b.call("_check_audio_alive")
        pump(timeout=0.1)
        assert not b.obj.engine.is_running and b.last("engine_state_changed")["state"] == "waiting"
        fake_sd.devices[desk]["max_input_channels"] = 1
        b.call("_check_audio_alive")
        b.wait("notify", where=lambda n: n["title"] == "Your voice is back")
        assert _mic_in_use(fake_sd) == desk
    finally:
        b.close()


@pytest.mark.parametrize("new_ones", [True, False])
def test_hear_myself_follows_new_default_headphones(isolated_home, fake_sd, qapp, new_ones):
    """Headphones the player never picked, replaced by others: Hear Myself stayed silent and asked for the old ones. When
    Windows went back to the speakers instead, it stays silent: the voice would come back into the microphone."""
    fake_sd.hostapis[0]["default_output_device"] = 4  # the headphones, never picked in V-COMMS
    b = Bridge()
    try:
        b.call("set_flag", "hear_myself", True)
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running and b.obj.engine.monitor_stream is not None)
        b.call("toggle_engine")
        assert pump(lambda: not b.obj.engine.is_running)
        default = _add_device(fake_sd, 4, "Headphones (New Headset)") if new_ones else 1
        fake_sd.devices[4]["max_output_channels"] = 0
        fake_sd.hostapis[0]["default_output_device"] = default
        b.call("rescan_devices")
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        pump(timeout=0.1)
        assert (b.obj.engine.monitor_stream is not None) == new_ones
        assert b.obj._selected["monitor"] == (default if new_ones else None)
        assert len([n for n in b.notes("warning") if n["title"] == "Your headphones aren't connected"]) == (not new_ones)
    finally:
        b.close()


def test_a_reset_of_a_saved_preset_leaves_the_noise_gate_of_the_others(isolated_home, fake_sd, qapp):
    omen = "Deep Shadow (Omen)"
    b = Bridge()
    try:
        b.call("save_preset", "Mine")
        b.wait("preset_changed", where=lambda v: v == "Mine")
        b.call("apply_preset", omen)
        b.call("set_param", "gate_threshold_db", -38.0)
        assert pump(lambda: b.obj.config.current_params.gate_threshold_db == -38.0)
        b.call("apply_preset", "Mine")
        assert pump(lambda: b.obj.config.active_preset == "Mine")
        b.call("reset_to_preset")
        b.call("apply_preset", omen)
        assert pump(lambda: b.obj.config.active_preset == omen)
        assert b.obj.config.current_params.gate_threshold_db == -38.0
        b.call("reset_to_preset")
        assert pump(lambda: b.obj.config.current_params.gate_threshold_db != -38.0)
    finally:
        b.close()


def test_a_start_without_the_chosen_headset_says_what_is_used_instead(isolated_home, fake_sd, qapp, watched_by_hand):
    """Start with the chosen headset unplugged ran on the first microphone in the list without a word, and took that one
    over as the choice: with the headset back, it had to be picked again."""
    b = Bridge()
    try:
        b.call("select_device", "input", 5)
        assert pump(lambda: b.obj.config.input_device_name == HEADSET_MIC_LABEL)
        fake_sd.devices[5]["max_input_channels"] = 0  # unplugged, and the list on screen still has it
        b.call("rescan_devices")
        b.wait("notify", where=lambda n: n["title"] == "Devices rescanned")
        b.call("toggle_engine")
        note = b.wait("notify", where=lambda n: n["level"] == "warning")
        assert note["title"] == "Your microphone isn't connected"
        assert "is using Microphone (Realtek Audio) instead of Headset Microphone (USB Headset)" in note["text"]
        assert b.obj.engine.is_running and b.obj.config.input_device_name == HEADSET_MIC_LABEL  # still the choice
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (0, 2)
        _lose_the_device(b, fake_sd)  # the one in use drops out for a moment: back on that one, the headset is still away
        b.call("_check_audio_alive")
        b.wait("notify", where=lambda n: n["title"] == "Your voice is back")
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (0, 2)
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped", count=1)
        assert pump(lambda: not b.obj.engine.is_running)
        fake_sd.devices[5]["max_input_channels"] = 1  # plugged in again: Start finds it by itself
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (5, 2)
        assert len(b.notes("warning")) == 1 and b.last("devices_changed")["selected"]["input"] == 5
        b.call("toggle_engine")
        assert pump(lambda: not b.obj.engine.is_running)
    finally:
        b.close()


def test_hear_myself_never_moves_to_the_speakers(isolated_home, fake_sd, qapp):
    """The chosen headphones are away: Hear Myself opened Windows' default output instead, the speakers, and the player's
    own voice went from there back into the microphone."""
    outputs = {1: "speakers", 4: "headphones"}
    fake_sd.hostapis[0]["default_output_device"] = 1
    label = next(name for i, name in eng.AudioEngineManager.list_audio_devices()[1] if i == 4)
    b = Bridge()
    try:
        b.call("select_device", "monitor", 4)
        b.call("set_flag", "hear_myself", True)
        assert pump(lambda: b.obj.config.hear_myself and b.obj.config.monitor_device_name == label)
        channels, fake_sd.devices[4]["max_output_channels"] = fake_sd.devices[4]["max_output_channels"], 0
        b.call("rescan_devices")
        b.wait("notify", where=lambda n: n["title"] == "Devices rescanned")
        assert b.last("devices_changed")["selected"]["monitor"] is None
        assert b.last("devices_changed")["missing"] == {"monitor": label}
        b.call("toggle_engine")
        note = b.wait("notify", where=lambda n: n["level"] == "warning")
        assert note["title"] == "Your headphones aren't connected" and "Hear Myself is silent" in note["text"]
        assert b.obj.engine.is_running and b.obj.engine.monitor_stream is None
        b.call("set_flag", "hear_myself", False)
        b.call("set_flag", "hear_myself", True)
        b.wait("notify", count=2, where=lambda n: n["title"] == "Your headphones aren't connected")
        assert b.obj.engine.monitor_stream is None and b.obj.config.monitor_device_name == label
        b.call("select_device", "monitor", 1)  # the player wants the speakers: that is their choice
        assert pump(lambda: b.obj.engine.monitor_stream is not None) and outputs[b.obj._selected["monitor"]] == "speakers"
        b.call("select_device", "monitor", 1)
        b.call("toggle_engine")
        assert pump(lambda: not b.obj.engine.is_running)
        fake_sd.devices[4]["max_output_channels"] = channels
    finally:
        b.close()


def test_a_device_picked_while_waiting_is_tried_at_once_and_a_reset_ends_the_wait(isolated_home, fake_sd, qapp,
                                                                                 watched_by_hand, monkeypatch):
    """While the engine waits for an unplugged headset, the player picking another mic is tried at the next check,
    not after the 30 s between tries; a reset goes back to the first-launch state: stopped, and not resumed at the
    next launch."""
    import engine_bridge

    monkeypatch.setattr(engine_bridge, "AUDIO_RETRY_S", (60.0,))
    for reset in (False, True):
        b = Bridge()
        try:
            b.call("select_device", "input", 5)  # the headset's mic
            b.call("toggle_engine")
            b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
            fake_sd.devices[5]["max_input_channels"] = 0  # unplugged
            _lose_the_device(b, fake_sd)
            if reset:
                b.call("reset_all", False)
                b.wait("notify", where=lambda n: n["title"] == "Settings reset")
                assert b.last("engine_state_changed")["state"] == "stopped"
                b.obj._recover_at = 0.0  # even when a try is due
                b.call("_check_audio_alive")
                pump(timeout=0.05)
                assert not b.obj.engine.is_running
            else:
                b.call("select_device", "input", 0)  # the built-in mic, while the headset is away
                b.call("_check_audio_alive")
                b.wait("notify", where=lambda n: n["title"] == "Your voice is back")
                assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (0, 2)
                b.call("toggle_engine")
                b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
        finally:
            b.close()
            fake_sd.devices[5]["max_input_channels"] = 1
    b = Bridge()  # the launch after the reset
    try:
        pump(timeout=0.3)
        assert not b.obj.engine.is_running and b.last("engine_state_changed")["state"] == "stopped"
    finally:
        b.close()


def test_a_profile_brings_its_devices_at_once(isolated_home, fake_sd, qapp, watched_by_hand, monkeypatch):
    """A profile loaded while V-COMMS waits for an unplugged headset was tried with the next try, up to 30 s later; and
    with a headset plugged in since the launch, the profile that names it showed and started another microphone."""
    import engine_bridge

    monkeypatch.setattr(engine_bridge, "AUDIO_RETRY_S", (60.0,))
    listed = [dict(d) for d in fake_sd.devices]  # PortAudio lists what was there when it started

    def initialize():
        fake_sd.initialized = True
        listed[:] = [dict(d) for d in fake_sd.devices]

    monkeypatch.setattr(fake_sd, "_initialize", initialize)
    monkeypatch.setattr(fake_sd, "query_devices", lambda device=None: listed if device is None else listed[device])
    path, headset = isolated_home / "desk.json", isolated_home / "headset.json"
    b = Bridge()
    try:
        names = {i: label for i, label in b.obj._inputs}
        eng.save_profile(eng.AppConfig(input_device_name=names[0]), path)
        eng.save_profile(eng.AppConfig(input_device_name=names[5]), headset)
        b.call("select_device", "input", 5)
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        fake_sd.devices[5]["max_input_channels"] = 0  # unplugged
        _lose_the_device(b, fake_sd)
        b.call("load_profile", str(path))
        b.wait("notify", where=lambda n: n["title"] == "Profile loaded")
        b.call("_check_audio_alive")
        b.wait("notify", where=lambda n: n["title"] == "Your voice is back")
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (0, 2)
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
        fake_sd.devices[5]["max_input_channels"] = 1  # plugged in again, after the last look at the devices
        b.call("load_profile", str(headset))
        b.wait("notify", count=2, where=lambda n: n["title"] == "Profile loaded")
        assert b.obj._selected["input"] == 5 and b.obj._label_for("input") == names[5]
    finally:
        fake_sd.devices[5]["max_input_channels"] = 1
        b.close()


def test_a_reset_fades_the_ai_voice_out(isolated_home, fake_sd, qapp, onnx_models):
    """The reset took the model away under the voice that was playing: cut off mid-word instead of faded over a block."""
    b = Bridge()
    try:
        b.wait("ready")
        b.call("load_onnx_model", str(onnx_models["direct"]))
        b.wait("onnx_changed", where=lambda v: v["enabled"])
        b.call("toggle_engine")
        assert pump(lambda: b.obj.engine.is_running)
        stream = [s for s in fake_sd.streams if s.kind == "duplex"][-1]
        streamer, had_a_model = b.obj.engine.dsp.onnx_streamer, []
        process = streamer.process_into

        def spy(x):  # each block of the AI voice: did it still have its model?
            had_a_model.append(streamer.active)
            return process(x)

        streamer.process_into = spy
        silence = np.zeros((256, stream.kwargs["channels"][0]), np.float32)
        for _ in range(4):
            stream.run_block(silence)
        b.call("reset_all", False)
        assert pump(lambda: not b.obj.config.enable_onnx)
        time.sleep(0.03)  # (the callback's next block comes a little later, as with any buffer of the driver)
        deadline = time.monotonic() + 5.0
        while not any(n["title"] == "Settings reset" for n in b.notes("success")) and time.monotonic() < deadline:
            stream.run_block(silence)
            pump(timeout=0.005)
        assert b.notes("success") and not streamer.active and not b.obj.config.enable_onnx
        assert len(had_a_model) >= 5 and all(had_a_model), had_a_model
    finally:
        b.close()


def test_start_with_no_microphone_at_all_goes_on_waiting_for_it(isolated_home, fake_sd, qapp, watched_by_hand):
    """The headset was the only microphone. Start while V-COMMS waited for it ended the wait with "Please select valid
    input and output devices.": the window still said waiting, and plugging the headset in started nothing."""
    b = Bridge()
    try:
        b.wait("ready")
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        name = b.obj._label_for("input").split(" [")[0]
        plugged_in = [dict(d) for d in fake_sd.devices]
        _lose_the_device(b, fake_sd)
        for device in fake_sd.devices:
            device["max_input_channels"] = 0
        b.call("_check_audio_alive")
        b.call("toggle_engine")
        note = b.wait("notify", where=lambda n: n["title"] == "No microphone found")
        assert name in note["text"] and "starts by itself" in note["text"]
        b.call("run_path_test")
        note = b.wait("notify", count=2, where=lambda n: n["title"] == "No microphone found")
        assert "Rescan devices" in note["text"]
        assert b.last("engine_state_changed")["state"] == "waiting"
        fake_sd.devices[:] = plugged_in
        b.call("_check_audio_alive")
        b.wait("notify", where=lambda n: n["title"] == "Your voice is back")
        assert b.last("engine_state_changed")["state"] == "running"
        # stopped by hand and unplugged again: nothing waits, and the message says to press Start
        b.call("toggle_engine")
        for device in fake_sd.devices:
            device["max_input_channels"] = 0
        b.call("rescan_devices")
        b.call("toggle_engine")
        note = b.wait("notify", count=3, where=lambda n: n["title"] == "No microphone found")
        assert "press Start again" in note["text"] and b.last("engine_state_changed")["state"] == "stopped"
        assert not b.obj._recovering
    finally:
        b.close()


def test_a_start_by_hand_while_waiting_for_the_device_ends_the_wait(isolated_home, fake_sd, qapp, watched_by_hand):
    b = Bridge()
    try:
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        _lose_the_device(b, fake_sd)
        b.call("toggle_engine")  # Start, by hand
        b.wait("engine_state_changed", count=2, where=lambda v: v["state"] == "running")
        streams = len(fake_sd.streams)
        b.call("_check_audio_alive")
        pump(timeout=0.05)
        assert len(fake_sd.streams) == streams  # no second start of its own
        b.call("toggle_engine")  # and Stop: it stays stopped
        # (not b.wait: that finds the "stopped" sent at startup, so on a busy PC the checks came before the stop)
        assert pump(lambda: b.last("engine_state_changed")["state"] == "stopped")
        for _ in range(3):
            b.call("_check_audio_alive")
            pump(timeout=0.05)
        assert not b.obj.engine.is_running and len(fake_sd.streams) == streams
        assert b.last("engine_state_changed")["state"] == "stopped" and b.notes("success") == []
    finally:
        b.close()


def test_headphones_that_stop_calling_back_switch_hear_myself_off_with_a_message(isolated_home, fake_sd, qapp, monkeypatch):
    """Unplugging the Hear Myself headphones stops only their stream's callback: the voice still reached the game, but
    the switch said on and the player heard nothing, with no reason. Two silent checks close that stream, switch Hear
    Myself off and say why; the main stream keeps running."""
    import engine_bridge

    monkeypatch.setattr(engine_bridge, "AUDIO_WATCHDOG_INTERVAL_MS", 10_000_000)  # checks by hand below
    monkeypatch.setattr(engine_bridge, "AUDIO_LOST_AFTER_S", 0.3)
    b = Bridge()
    try:
        b.call("select_device", "monitor", 4)  # the USB headset (fakes.HEADPHONES)
        b.call("set_flag", "hear_myself", True)
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        assert pump(lambda: b.obj.engine.monitor_stream is not None)
        duplex = [s for s in fake_sd.streams if s.kind == "duplex"][-1]
        monitor = b.obj.engine.monitor_stream
        block = np.stack([np.full(256, 0.1, np.float32)] * 2, axis=1)

        def check():
            duplex.run_block(block)  # the main stream keeps going all along
            b.call("_check_audio_alive")
            pump(timeout=0.05)

        check()
        assert b.obj.engine.monitor_stream is monitor  # no headphone callback yet: not judged
        monitor.run_block()
        time.sleep(0.35)
        check()
        assert b.obj.engine.monitor_stream is monitor and b.obj.config.hear_myself  # one silent check
        monitor.run_block()  # they came back
        check()
        time.sleep(0.35)
        check()
        assert b.obj.engine.monitor_stream is monitor  # the count started again
        check()
        note = b.wait("notify", where=lambda n: n["title"] == "Your headphones stopped")
        assert note["level"] == "warning" and "unplugged" in note["text"]
        assert b.obj.engine.monitor_stream is None and monitor.closed and not b.obj.config.hear_myself
        assert b.last("flags_changed")["hear_myself"] is False
        assert b.obj.engine.is_running and not duplex.closed  # the voice still reaches the game
        b.call("set_flag", "hear_myself", True)  # back on: the headphones open again
        assert pump(lambda: b.obj.engine.monitor_stream is not None and b.obj.engine.monitor_stream is not monitor)
    finally:
        b.close()


def test_the_audio_watchdog_runs_by_itself(isolated_home, fake_sd, qapp, monkeypatch):
    import engine_bridge

    monkeypatch.setattr(engine_bridge, "AUDIO_WATCHDOG_INTERVAL_MS", 50)
    monkeypatch.setattr(engine_bridge, "AUDIO_LOST_AFTER_S", 0.2)
    b = Bridge()
    try:
        b.call("set_telemetry_active", False)  # the window in the tray: the meters stop, this keeps watching
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        [s for s in fake_sd.streams if s.kind == "duplex"][-1].run_block(np.zeros((256, 2), np.float32))
        b.wait("notify", timeout=3.0, where=lambda n: n["title"] == "Your audio device stopped")
        assert not b.obj.engine.is_running
    finally:
        b.close()


@pytest.mark.parametrize("seed", SEEDS)
def test_custom_preset_lifecycle(bridge, isolated_home, seed):
    rnd = random.Random(seed)
    bridge.call("set_param", "pitch_semitones", 7.5)
    name = f"Mine {seed}"
    bridge.call("save_preset", name)
    bridge.wait("notify", where=lambda n: n["title"] == "Preset saved")
    assert bridge.last("presets_changed")["custom_names"] == [name]
    lib_file = appdata.presets_path()
    assert json.loads(lib_file.read_text())["presets"][0]["params"]["pitch_semitones"] == 7.5
    bridge.call("save_preset", "Omen")  # a built-in's name
    bridge.wait("notify", where=lambda n: n["title"] == "Couldn't save the preset")
    renamed = f"Renamed {seed}"
    bridge.call("rename_preset", name, renamed)
    bridge.wait("preset_changed", where=lambda v: v == renamed)
    export = isolated_home / "cwd" / "out.json"
    bridge.call("export_preset", renamed, str(export))
    bridge.wait("notify", where=lambda n: n["title"] == "Preset exported")
    bridge.call("import_preset", str(export))  # the same name is taken: imported as "Renamed N (2)"
    bridge.wait("notify", where=lambda n: n["title"] == "Preset imported")
    assert bridge.last("presets_changed")["custom_names"] == [renamed, f"{renamed} (2)"]
    bridge.call("export_current", str(isolated_home / "cwd" / "current.json"))
    bridge.wait("notify", count=2, where=lambda n: n["title"] == "Preset exported")
    bridge.call("delete_preset", f"{renamed} (2)")  # it was active: the voice falls back to the first built-in
    bridge.wait("preset_changed", where=lambda v: v == "Deep Shadow (Omen)")
    bridge.call("import_preset", str(isolated_home / "cwd" / "missing.json"))
    bridge.wait("notify", where=lambda n: n["title"] == "Couldn't import the preset")
    delete_all = bool(rnd.getrandbits(1))
    bridge.call("reset_all", delete_all)
    bridge.wait("notify", where=lambda n: n["title"] == "Settings reset")
    assert bridge.obj._library.names() == ([] if delete_all else [renamed])


def test_profile_save_and_load(bridge, isolated_home):
    bridge.call("apply_preset", "Tactical Comms (Radio)")
    bridge.call("set_block_size", 128)
    path = isolated_home / "cwd" / "profile.json"
    bridge.call("save_profile", str(path))
    bridge.wait("notify", where=lambda n: n["title"] == "Profile saved")
    data = json.loads(path.read_text())
    assert data["active_preset"] == "Tactical Comms (Radio)" and data["block_size"] == 128
    assert data["output_device_name"].startswith("CABLE Input")
    bridge.call("apply_preset", "Female Cute (Airy)")
    bridge.call("load_profile", str(path))
    note = bridge.wait("notify", where=lambda n: n["title"] == "Profile loaded")
    assert bridge.obj.config.active_preset == "Tactical Comms (Radio)" and note["text"] == "profile.json"  # stopped
    path.write_text("{ broken")
    bridge.call("load_profile", str(path))
    bridge.wait("notify", where=lambda n: n["title"] == "Couldn't load the profile")
    exported = isolated_home / "Mine.json"  # the other file V-COMMS writes: say what it is and where it goes
    exported.write_text(pr.export_text("Mine", eng.VoiceParameters()), encoding="utf-8")
    bridge.call("load_profile", str(exported))
    note = bridge.wait("notify", count=2, where=lambda n: n["title"] == "Couldn't load the profile")
    assert "is a single preset" in note["text"] and "Voice page" in note["text"]


def test_a_profile_that_turns_hear_myself_on_opens_the_headphones(bridge, isolated_home):
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    assert bridge.obj.engine.monitor_stream is None
    path = isolated_home / "cwd" / "listen.json"
    eng.save_profile(eng.AppConfig(hear_myself=True), path)
    bridge.call("load_profile", str(path))
    note = bridge.wait("notify", where=lambda n: n["title"] == "Profile loaded")
    assert "apply when you restart the audio engine" in note["text"]  # the streams keep their devices until then
    assert bridge.obj.config.hear_myself
    assert pump(lambda: bridge.obj.engine.monitor_stream is not None)
    eng.save_profile(eng.AppConfig(hear_myself=False), path)
    bridge.call("load_profile", str(path))  # and one that turns it off closes them after the fade
    assert pump(lambda: bridge.obj.engine.monitor_stream is None)
    bridge.call("toggle_engine")


def test_a_profile_loaded_while_running_does_not_change_the_rate_on_screen(bridge, isolated_home):
    """A profile's sample rate and buffer size apply at the next start. The Live page (and a problem report) showed
    the profile's rate at once, and timed each block by it: the block length, the load and the round trip were all off
    while the streams kept running at the old rate."""
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    path = isolated_home / "cwd" / "rate.json"
    eng.save_profile(eng.AppConfig(sample_rate=44100, block_size=1024), path)
    bridge.call("load_profile", str(path))
    bridge.wait("notify", where=lambda n: n["title"] == "Profile loaded")
    assert bridge.obj.config.sample_rate == 44100 and bridge.obj.config.block_size == 1024
    state = bridge.last("engine_state_changed")
    assert state["sample_rate"] == 48000 and state["block_size"] == 256
    assert state["block_ms"] == pytest.approx(256 / 48.0)
    bridge.got["status_updated"].clear()  # a meter update from after the load
    status = bridge.wait("status_updated", where=lambda s: s["running"])
    assert status["block_ms"] == pytest.approx(256 / 48.0) and status["block_size"] == 256
    assert bridge.obj._diagnostics_snapshot("")["sample_rate"] == 48000
    bridge.got["engine_state_changed"].clear()
    bridge.call("toggle_engine")
    state = bridge.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
    assert state["sample_rate"] == 44100 and state["block_size"] == 1024  # what the next start will use


def test_reset_closes_the_hear_myself_headphones(bridge):
    bridge.call("set_flag", "hear_myself", True)
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    assert pump(lambda: bridge.obj.engine.monitor_stream is not None)
    monitor = bridge.obj.engine.monitor_stream
    bridge.call("reset_all", False)
    bridge.wait("notify", where=lambda n: n["title"] == "Settings reset")
    assert not bridge.obj.config.hear_myself and not monitor.closed  # its next callback fades the voice out first
    assert pump(lambda: monitor.closed and bridge.obj.engine.monitor_stream is None)
    assert bridge.obj.engine.is_running  # the main streams keep going
    bridge.call("toggle_engine")


def test_presets_that_cannot_be_read_are_told_and_kept_in_a_copy(isolated_home, fake_sd, qapp):
    """Single damaged entries of the library were left out without a word, and erased at the next save."""
    path = appdata.profile_path().with_name(pr.LIBRARY_FILENAME)
    path.parent.mkdir(parents=True, exist_ok=True)
    entries = [{"name": "Good", "params": {"pitch_semitones": 2}}, {"name": "Broken", "params": {"pitch_semitones": "x"}}]
    text = json.dumps({"format": pr.LIBRARY_FORMAT, "version": 1, "presets": entries})
    path.write_text(text, encoding="utf-8")
    b = Bridge()
    try:
        note = b.wait("notify", where=lambda n: n["title"] == "Custom presets could not be loaded")
        assert note["text"].startswith("1 of the presets in custom_presets.json is damaged") and ".bad" in note["text"]
        assert b.obj._library.names() == ["Good"]
        b.call("save_preset", "New")
        assert pump(lambda: b.obj._library.names() == ["Good", "New"])
        assert "Broken" not in path.read_text(encoding="utf-8")
        assert path.with_name(path.name + ".bad").read_text(encoding="utf-8") == text
    finally:
        b.close()


@pytest.mark.parametrize("content", ["{ cut off", "{}", None])
def test_a_startup_profile_that_cannot_be_read_is_told(isolated_home, fake_sd, qapp, content):
    """V-COMMS started with other devices, hotkeys and another voice than the profile's, without a word."""
    path = appdata.profile_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if content is not None:
        path.write_text(content, encoding="utf-8")
    b = Bridge()
    try:
        b.wait("ready")
        pump(timeout=0.2)
        titles = [n["title"] for n in b.notes("warning")]
        assert titles == (["Your startup profile could not be read"] if content is not None else [])
        assert b.last("profile_changed")["autoloaded"] is False
        assert content is None or path.read_text(encoding="utf-8") == content  # left as it is, for the player to look at
    finally:
        b.close()


def test_startup_profile_is_autoloaded(isolated_home, fake_sd, qapp):
    cfg = eng.AppConfig(active_preset="Female Husky (Low)", current_params=eng.preset_parameters("Female Husky (Low)"))
    appdata.roaming_dir().mkdir(parents=True, exist_ok=True)
    eng.save_profile(cfg, appdata.profile_path())
    b = Bridge()
    try:
        assert b.last("preset_changed") == "Female Husky (Low)"
        assert b.last("profile_changed")["autoloaded"] is True
        assert b.obj.engine.dsp._snapshot.params == eng.TACTICAL_PRESETS["Female Husky (Low)"]
    finally:
        b.close()


HEADSET_MIC_LABEL = "Headset Microphone (USB Headset) [Windows WASAPI]"


def test_the_devices_picked_are_kept_for_the_next_run(isolated_home, fake_sd, qapp):
    """Nothing kept the Devices page's choices between runs unless a profile was saved over the startup one: every
    launch (Start with Windows too) went back to the first microphone Windows lists, the default buffer size and Hear
    Myself off, so a USB headset's mic had to be picked again each time, and the voice went out on the built-in mic
    until it was."""
    b = Bridge()
    try:
        assert b.last("devices_changed")["selected"] == {"input": 0, "output": 2, "monitor": 1}
        b.call("select_device", "input", 5)  # the headset's mic
        b.call("select_device", "monitor", 4)  # and its headphones for Hear Myself
        b.call("set_block_size", 512)
        b.call("set_flag", "hear_myself", True)
        b.call("set_monitor_volume", 0.4)
        assert pump(lambda: b.obj.config.monitor_volume == pytest.approx(0.4))
    finally:
        b.close()
    b = Bridge()  # the next launch
    try:
        devices = b.last("devices_changed")
        assert devices["selected"] == {"input": 5, "output": 2, "monitor": 4}
        assert devices["block_size"] == 512
        flags = b.last("flags_changed")
        assert flags["hear_myself"] is True and flags["monitor_volume"] == pytest.approx(0.4)
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        duplex = [s for s in fake_sd.streams if s.kind == "duplex"][-1]
        assert duplex.kwargs["device"] == (5, 2) and duplex.kwargs["blocksize"] == 512
        assert pump(lambda: b.obj.engine.monitor_stream is not None)  # Hear Myself on the headphones
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
    finally:
        b.close()


def test_the_first_launch_starts_on_windows_default_mic_and_headphones(isolated_home, fake_sd, qapp):
    """The Devices page and the first-run setup showed the first devices Windows lists, not the ones it uses: a
    webcam's mic could be picked over the headset the player set as the default in Sound settings."""
    fake_sd.hostapis[0]["default_input_device"] = 5  # the headset's mic
    fake_sd.hostapis[0]["default_output_device"] = 4  # and its headphones
    assert eng.AudioEngineManager.default_devices() == (5, 4)
    b = Bridge()
    try:
        assert b.last("devices_changed")["selected"] == {"input": 5, "output": 2, "monitor": 4}
    finally:
        b.close()
    fake_sd.hostapis[0]["default_input_device"] = -1  # none set
    fake_sd.hostapis[0]["default_output_device"] = 2  # the cable: never the headphones
    assert eng.AudioEngineManager.default_devices() == (None, 2)
    b = Bridge()
    try:
        assert b.last("devices_changed")["selected"] == {"input": 0, "output": 2, "monitor": 1}
    finally:
        b.close()


def test_a_kept_device_that_is_unplugged_comes_back_by_itself(isolated_home, fake_sd, qapp):
    """While the headset is unplugged the app falls back to the first microphone; running on that one must not make it
    the kept choice, or the headset would have to be picked again once it is back."""
    b = Bridge()
    try:
        b.call("select_device", "input", 5)
        assert pump(lambda: b.obj.config.input_device_name == HEADSET_MIC_LABEL)
    finally:
        b.close()
    fake_sd.devices[5]["max_input_channels"] = 0  # unplugged
    b = Bridge()
    try:
        assert b.last("devices_changed")["selected"]["input"] == 0
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["device"] == (0, 2)
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
    finally:
        b.close()
    fake_sd.devices[5]["max_input_channels"] = 1  # plugged back in
    b = Bridge()
    try:
        assert b.last("devices_changed")["selected"]["input"] == 5
    finally:
        b.close()


def test_the_performance_switches_are_kept_for_the_next_run(isolated_home, fake_sd, qapp):
    """Lite mode and the Stability buffer sit on the Settings page next to the theme and Mica, which were kept between
    runs; both went back to off at every launch, so an older PC ran without them until the player noticed."""
    from engine_bridge import LITE_TELEMETRY_INTERVAL_MS, TELEMETRY_INTERVAL_MS

    b = Bridge()
    try:
        b.call("set_flag", "lite_mode", True)
        b.call("set_flag", "stability_buffer", True)
        b.call("set_flag", "mic_muted", True)  # not kept: a launch that starts muted would look broken
        assert pump(lambda: b.obj.config.stability_buffer and b.obj.config.mic_muted)
    finally:
        b.close()
    b = Bridge()
    try:
        flags = b.last("flags_changed")
        assert flags["lite_mode"] is True and flags["stability_buffer"] is True and flags["mic_muted"] is False
        assert b.obj._telemetry_timer.interval() == LITE_TELEMETRY_INTERVAL_MS
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].kwargs["latency"] == eng.STABILITY_LATENCY_S
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
        b.call("set_flag", "lite_mode", False)
        b.call("set_flag", "stability_buffer", False)
        assert pump(lambda: not b.obj.config.stability_buffer)
    finally:
        b.close()
    b = Bridge()
    try:
        assert b.last("flags_changed")["lite_mode"] is False and b.last("flags_changed")["stability_buffer"] is False
        assert b.obj._telemetry_timer.interval() == TELEMETRY_INTERVAL_MS
    finally:
        b.close()


def test_the_engine_left_running_starts_again_at_the_next_launch(isolated_home, fake_sd, qapp):
    """Start with Windows only had the hotkeys ready: the engine waited for Start in a window the player never opened
    (the tray has no Start), so the game heard silence from the cable. An engine left running starts again at the next
    launch; one the player stopped does not."""
    b = Bridge()
    try:
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    finally:
        b.close()  # quitting, or Windows signing out, with the engine running
    b = Bridge()
    try:
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        assert [s for s in fake_sd.streams if s.kind == "duplex"][-1].started and b.notes("error") == []
        b.call("toggle_engine")  # the player stops it
        b.wait("engine_state_changed", count=2, where=lambda v: v["state"] == "stopped")
    finally:
        b.close()
    b = Bridge()
    try:
        pump(timeout=0.3)
        assert not b.obj.engine.is_running
        assert [v["state"] for v in b.got["engine_state_changed"]] == ["stopped"]
    finally:
        b.close()


def test_an_engine_that_cannot_start_again_at_launch_says_why_once(isolated_home, fake_sd, qapp, monkeypatch):
    """The flag is off on disk while the start runs: a start that takes the whole process down (a driver crash) is not
    tried again at every launch. A start that fails says why, and the next launch does not try again either."""
    settings = appdata.qsettings()
    settings.setValue("engine/running", True)
    settings.sync()
    on_disk = []
    real_start = eng.AudioEngineManager.start_engine

    def start_engine(self, *args):
        on_disk.append(appdata.settings_path().read_text(encoding="utf-8"))  # what a crash right now would leave
        return real_start(self, *args)

    monkeypatch.setattr(eng.AudioEngineManager, "start_engine", start_engine)
    fake_sd.fail_open = "Device unavailable"
    b = Bridge()
    try:
        note = b.wait("notify", where=lambda n: n["level"] == "error")
        assert note["title"] == "Couldn't start the audio engine" and "Device unavailable" in note["text"]
        assert len(on_disk) == 1 and "running=false" in on_disk[0]
    finally:
        b.close()
    fake_sd.fail_open = ""
    b = Bridge()
    try:
        pump(timeout=0.3)
        assert not b.obj.engine.is_running and len(on_disk) == 1
    finally:
        b.close()


def test_the_voice_picked_and_tuned_is_kept_for_the_next_run(isolated_home, fake_sd, qapp):
    """Every launch went back to the first built-in preset: a player who uses another voice, or tuned its sliders,
    sounded like Omen until they noticed, and with the engine starting by itself that is the first thing heard."""
    other = "Female Cute (Airy)"
    b = Bridge()
    try:
        assert b.last("preset_changed") == eng.AppConfig().active_preset != other
        b.call("apply_preset", other)
        b.call("set_param", "pitch_semitones", 5.5)
        b.call("set_param", "reverb_mix", 0.2)
        assert pump(lambda: b.obj.config.current_params.reverb_mix == 0.2)
    finally:
        b.close()  # within the save delay: the moves still waiting are kept on the way out
    b = Bridge()
    try:
        assert b.last("preset_changed") == other
        params = b.last("params_changed")
        assert params["pitch_semitones"] == 5.5 and params["reverb_mix"] == 0.2
        untouched = {k: v for k, v in vars(eng.TACTICAL_PRESETS[other]).items() if k not in ("name", "pitch_semitones", "reverb_mix")}
        assert {k: params[k] for k in untouched} == untouched
        assert b.obj.engine.dsp._snapshot.params == b.obj.config.current_params  # what the engine plays
        b.call("reset_to_preset")  # back to the preset's own sliders
        assert pump(lambda: b.obj.config.current_params == eng.TACTICAL_PRESETS[other])
    finally:
        b.close()
    b = Bridge()
    try:
        assert b.last("preset_changed") == other
        assert b.obj.config.current_params == eng.TACTICAL_PRESETS[other]
    finally:
        b.close()


def test_the_players_noise_gate_stays_with_every_built_in_preset(isolated_home, fake_sd, qapp):
    """The gate is tuned to the mic and the room (a loud keyboard, a fan): a preset hotkey put it back to the preset's
    own in the middle of a match, and the noise went through again. A saved preset keeps the gate saved with it."""
    radio, omen, cute = "Tactical Comms (Radio)", "Deep Shadow (Omen)", "Female Cute (Airy)"
    own = lambda name: eng.TACTICAL_PRESETS[name].gate_threshold_db  # noqa: E731
    b = Bridge()
    gate = lambda: b.obj.config.current_params.gate_threshold_db  # noqa: E731
    try:
        b.call("apply_preset", radio)
        b.call("save_preset", "Quiet room")  # saved with Radio's own gate
        b.wait("preset_changed", where=lambda v: v == "Quiet room")
        b.call("set_param", "gate_threshold_db", -38.0)
        b.obj._hotkey_pressed.emit(eng.Win32HotkeyListener.HK_PRESET_1)  # before the slider's move is even applied
        assert pump(lambda: b.obj.config.active_preset == omen and b.last("preset_changed") == omen)
        assert gate() == -38.0 == b.last("params_changed")["gate_threshold_db"]
        assert b.obj.engine.dsp._snapshot.params.gate_threshold_db == -38.0
        rest = {k: v for k, v in vars(eng.TACTICAL_PRESETS[omen]).items() if k not in ("name", "gate_threshold_db")}
        assert {k: v for k, v in vars(b.obj.config.current_params).items() if k in rest} == rest
        b.call("apply_preset", "Quiet room")
        assert pump(lambda: gate() == own(radio))
        b.call("apply_preset", cute)
        assert pump(lambda: gate() == -38.0)
        assert eng.TACTICAL_PRESETS[cute].gate_threshold_db == own(cute) != -38.0  # the preset itself is as it was
        b.call("apply_preset", "Quiet room")
    finally:
        b.close()
    b = Bridge()
    try:
        assert b.last("preset_changed") == "Quiet room" and gate() == own(radio)
        b.call("apply_preset", omen)  # and in the next run
        assert pump(lambda: gate() == -38.0)
        b.call("reset_to_preset")  # the way back
        assert pump(lambda: gate() == own(omen))
        b.call("apply_preset", cute)
        assert pump(lambda: gate() == own(cute))
    finally:
        b.close()
    b = Bridge()
    try:
        b.call("apply_preset", radio)
        assert pump(lambda: gate() == own(radio))
        path = isolated_home / "cwd" / "loud room.json"
        eng.save_profile(eng.AppConfig(active_preset=omen, current_params=dataclasses.replace(
            eng.preset_parameters(omen), gate_threshold_db=-30.0)), path)
        b.call("load_profile", str(path))  # a profile's gate was set by hand too
        b.wait("notify", where=lambda n: n["title"] == "Profile loaded")
        b.call("apply_preset", cute)
        assert pump(lambda: gate() == -30.0)
        b.call("reset_all", False)
        b.wait("notify", where=lambda n: n["title"] == "Settings reset")
        b.call("apply_preset", radio)
        assert pump(lambda: gate() == own(radio))
    finally:
        b.close()


def test_a_saved_preset_is_the_voice_at_the_next_launch_until_it_is_deleted(isolated_home, fake_sd, qapp, monkeypatch):
    """The player's own preset comes back too, and a slider moved is on disk once it settles, without waiting for a
    clean quit (a crash or a forced shutdown keeps it)."""
    import engine_bridge

    monkeypatch.setattr(engine_bridge, "VOICE_SAVE_DELAY_MS", 50)
    b = Bridge()
    try:
        b.call("apply_preset", "Tactical Comms (Radio)")
        b.call("set_param", "drive_db", 3.0)
        b.call("save_preset", "My radio")
        b.wait("notify", where=lambda n: n["title"] == "Preset saved")
        b.call("set_param", "output_gain_db", -2.5)
        ini = appdata.settings_path()
        for _ in range(10):  # (not looked at all the time: Windows cannot replace a file while it is open here)
            pump(timeout=0.3)
            if ini.is_file() and 'output_gain_db\\": -2.5' in ini.read_text(encoding="utf-8"):
                break
        else:
            pytest.fail("the slider's value was not saved")
    finally:
        b.close()
    b = Bridge()
    try:
        assert b.last("preset_changed") == "My radio"
        assert b.last("params_changed")["drive_db"] == 3.0 and b.last("params_changed")["output_gain_db"] == -2.5
        b.call("delete_preset", "My radio")  # the voice falls back to the first built-in one
        b.wait("notify", where=lambda n: n["title"] == "Preset deleted")
    finally:
        b.close()
    b = Bridge()
    try:
        first = next(iter(eng.TACTICAL_PRESETS))
        assert b.last("preset_changed") == first and b.obj.config.current_params == eng.TACTICAL_PRESETS[first]
    finally:
        b.close()


def test_a_damaged_kept_voice_is_ignored(isolated_home, fake_sd, qapp):
    settings = appdata.qsettings()
    default = eng.AppConfig().active_preset
    for preset, params in (("Female Cute (Airy)", "{ broken"), ("Female Cute (Airy)", "[1, 2]"), ("", '{"pitch_semitones": 3}'),
                           ("Female Cute (Airy)", "[" * 100000 + "]" * 100000)):
        settings.setValue("voice/preset", preset)
        settings.setValue("voice/params", params)
        settings.sync()
        b = Bridge()
        try:
            assert b.last("preset_changed") == default and b.notes("error") == []
            assert b.obj.config.current_params == eng.TACTICAL_PRESETS[default]
        finally:
            b.close()
    settings.setValue("voice/preset", "Female Cute (Airy)")  # numbers out of range are clamped like a profile's
    settings.setValue("voice/params", '{"pitch_semitones": 99, "reverb_mix": "loud", "drive_db": 1e400}')
    settings.sync()
    b = Bridge()
    try:
        params = b.last("params_changed")
        assert params["pitch_semitones"] == 12.0 and params["reverb_mix"] == eng.VoiceParameters().reverb_mix
        assert params["drive_db"] == eng.VoiceParameters().drive_db
    finally:
        b.close()


def test_damaged_kept_settings_are_ignored(isolated_home, fake_sd, qapp):
    """settings.ini is plain text anyone can edit: a value that is not one keeps the default, as in a profile."""
    settings = appdata.qsettings()
    for key, value in (("devices/input", ["Headset", "Microphone"]), ("devices/block_size", "abc"),
                       ("monitor/volume", "nan"), ("monitor/hear_myself", "maybe")):
        settings.setValue(key, value)
    settings.sync()
    b = Bridge()
    try:
        assert b.last("devices_changed")["selected"]["input"] == 0 and b.last("devices_changed")["block_size"] == 256
        flags = b.last("flags_changed")
        assert flags["hear_myself"] is False and flags["monitor_volume"] == eng.AppConfig().monitor_volume
        assert b.notes("error") == []
    finally:
        b.close()
    settings.setValue("devices/block_size", "999999")  # out of range
    settings.setValue("monitor/volume", "2.5")  # clamped like a profile's
    settings.setValue("monitor/hear_myself", "true")
    settings.sync()
    b = Bridge()
    try:
        assert b.last("devices_changed")["block_size"] == 256
        assert b.last("flags_changed")["monitor_volume"] == 1.0 and b.last("flags_changed")["hear_myself"] is True
    finally:
        b.close()


def test_reset_and_profiles_set_what_the_next_run_starts_with(isolated_home, fake_sd, qapp):
    """The last choice wins over the startup profile (a snapshot from whenever it was saved); loading a profile makes
    its settings the last choice, and a reset brings the next run back to the defaults too."""
    appdata.roaming_dir().mkdir(parents=True, exist_ok=True)
    eng.save_profile(eng.AppConfig(block_size=128, input_device_name=HEADSET_MIC_LABEL), appdata.profile_path())
    b = Bridge()
    try:
        assert b.last("devices_changed")["selected"]["input"] == 5 and b.last("devices_changed")["block_size"] == 128
        b.call("select_device", "input", 0)
        b.call("set_block_size", 512)
        assert pump(lambda: b.obj.config.block_size == 512)
    finally:
        b.close()
    b = Bridge()
    try:
        assert b.last("profile_changed")["autoloaded"] is True
        assert b.last("devices_changed")["selected"]["input"] == 0 and b.last("devices_changed")["block_size"] == 512
        path = isolated_home / "cwd" / "streaming.json"
        eng.save_profile(eng.AppConfig(block_size=1024, input_device_name=HEADSET_MIC_LABEL, hear_myself=True), path)
        b.call("load_profile", str(path))
        b.wait("notify", where=lambda n: n["title"] == "Profile loaded")
    finally:
        b.close()
    b = Bridge()
    try:
        assert b.last("devices_changed")["selected"]["input"] == 5 and b.last("devices_changed")["block_size"] == 1024
        assert b.last("flags_changed")["hear_myself"] is True
        b.call("reset_all", False)
        b.wait("notify", where=lambda n: n["title"] == "Settings reset")
    finally:
        b.close()
    b = Bridge()
    try:
        assert b.last("devices_changed")["selected"] == {"input": 0, "output": 2, "monitor": 1}
        assert b.last("devices_changed")["block_size"] == 256 and b.last("flags_changed")["hear_myself"] is False
    finally:
        b.close()


def test_a_model_that_fails_while_the_ai_voice_plays_keeps_the_current_one(bridge, onnx_models):
    """Picking a model that cannot load while the AI voice played left the player with no AI voice (switched off and
    the old model gone). The current model now keeps playing and the message says so; with nothing playing, the
    AI voice is switched off as before."""
    okada = str(onnx_models["rvc_okada"])
    bridge.call("load_onnx_model", okada)
    bridge.wait("onnx_changed", where=lambda v: v["message"].startswith("RVC Loaded"))
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    playing = bridge.obj.engine.dsp.onnx_streamer
    assert playing.active and bridge.obj.config.enable_onnx

    broken = str(onnx_models["rvc_unknown_input"])
    bridge.call("load_onnx_model", broken)
    note = bridge.wait("notify", where=lambda n: n["title"] == "ONNX Voice Model" and n["level"] == "error")
    assert "keeps playing" in note["text"]
    cfg = bridge.obj.config
    assert cfg.enable_onnx and cfg.onnx_model_path == okada
    assert bridge.obj.engine.dsp.onnx_streamer is playing and playing.active
    assert bridge.last("onnx_changed")["path"] == okada and bridge.last("flags_changed")["enable_onnx"] is True

    webui = str(onnx_models["rvc_webui"])  # a good one takes over
    bridge.call("load_onnx_model", webui)
    bridge.wait("onnx_changed", where=lambda v: v["path"] == webui and v["message"].startswith("RVC Loaded"))
    assert bridge.obj.engine.dsp.onnx_streamer is not playing and not playing.active
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", count=2, where=lambda v: v["state"] == "stopped")

    bridge.got["notify"].clear()
    bridge.call("load_onnx_model", broken)  # stopped: nothing plays, so the AI voice goes off as before
    note = bridge.wait("notify", where=lambda n: n["title"] == "ONNX Voice Model" and n["level"] == "error")
    assert "keeps playing" not in note["text"]
    assert not cfg.enable_onnx and cfg.onnx_model_path == broken


def test_ai_model_paths(bridge, onnx_models):
    bridge.call("load_onnx_model", str(onnx_models["rvc_no_hubert"]))
    assert bridge.wait("hubert_download_requested") == str(onnx_models["rvc_no_hubert"])
    assert bridge.obj.config.enable_onnx is False
    bridge.call("load_onnx_model", str(onnx_models["rvc_okada"]))
    msg = bridge.wait("onnx_changed", where=lambda v: v["message"].startswith("RVC Loaded"))
    assert msg["enabled"] and bridge.obj.config.enable_onnx
    bridge.wait("notify", where=lambda n: n["title"] == "ONNX Voice Model" and n["level"] == "success")
    bridge.call("set_flag", "enable_onnx", False)
    bridge.call("set_flag", "enable_onnx", True)  # already loaded: just on again
    pump(lambda: bridge.obj.config.enable_onnx)
    status = bridge.wait("status_updated", where=lambda s: s["tag"].startswith("AI:"))
    assert status["tag"] == "AI: rvc_okada"
    # a profile that names another model loads it at once (not only at the next engine start)
    profile = Path(onnx_models["rvc_webui"]).parent / "ai_profile.json"
    eng.save_profile(eng.AppConfig(enable_onnx=True, onnx_model_path=str(onnx_models["rvc_webui"])), profile)
    bridge.call("load_profile", str(profile))
    assert pump(lambda: bridge.obj.engine.dsp.onnx_streamer.loaded_path == str(onnx_models["rvc_webui"]))
    assert bridge.obj.engine.dsp.onnx_streamer.active and bridge.obj.config.enable_onnx
    bridge.call("prepare_report", "Qt test")
    diag = bridge.wait("report_ready")["diagnostics"]
    assert "AI model: loaded (RVC) on " in diag and "own process" not in diag and "ms of speech" not in diag  # not used yet
    assert "skipped" not in diag and "loaded again" not in diag and f"V-COMMS uses {eng.allowed_cpu_count()}" in diag
    streamer = bridge.obj.engine.dsp.onnx_streamer
    streamer.fell_behind, streamer.convert_ms, bridge.obj._ai_restarts = 7, 312.4, 2
    bridge.call("prepare_report", "Qt test")
    diag = bridge.wait("report_ready", count=2)["diagnostics"]
    assert "312 ms per 160 ms of speech" in diag and "ms behind the microphone" in diag and "too slow 7 times (speech skipped)" in diag
    assert "loaded again 2 times after it broke" in diag


def test_the_ai_voice_model_picked_is_offered_again_at_the_next_launch(isolated_home, fake_sd, qapp, onnx_models):
    """The model had to be browsed for again at every launch: the AI page said "No model selected." The last one is
    kept now, so the AI voice switch alone turns it back on (the switch itself starts as the player left it)."""
    model = str(onnx_models["rvc_okada"])
    b = Bridge()
    try:
        b.call("load_onnx_model", model)
        b.wait("onnx_changed", where=lambda v: v["enabled"])
        b.call("set_flag", "enable_onnx", False)
        b.wait("onnx_changed", where=lambda v: not v["enabled"])
    finally:
        b.close()
    b = Bridge()
    try:
        onnx = b.last("onnx_changed")
        assert onnx["path"] == model and onnx["enabled"] is False and not b.obj.engine.dsp.onnx_streamer.active
        b.call("set_flag", "enable_onnx", True)
        b.wait("onnx_changed", where=lambda v: v["enabled"])
        assert b.obj.engine.dsp.onnx_streamer.loaded_path == model and b.notes("warning") == []
        b.call("reset_all", False)  # and a reset forgets it
        b.wait("notify", where=lambda n: n["title"] == "Settings reset")
    finally:
        b.close()
    b = Bridge()
    try:
        assert b.last("onnx_changed")["path"] == ""
    finally:
        b.close()


def test_the_ai_voice_left_on_is_on_again_at_the_next_launch(isolated_home, fake_sd, qapp, onnx_models, monkeypatch):
    """Every launch went back to a preset voice, even with the engine starting by itself: the game heard a preset
    until the player noticed. The AI voice left on is switched on again (its model loads first, while the engine
    already plays the preset voice); left off, it stays off. The flag is off on disk while the model loads, so a model
    that takes the process down is not loaded again at every launch."""
    from engine_bridge import AI_VOICE_KEY, _remembered_value

    model = str(onnx_models["rvc_okada"])
    b = Bridge()
    try:
        b.call("load_onnx_model", model)
        b.wait("onnx_changed", where=lambda v: v["enabled"])
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    finally:
        b.close()
    seen = []
    load = eng.ONNXVoiceStreamer.load_model

    def watched_load(streamer, path):
        seen.append(_remembered_value(appdata.qsettings().value(AI_VOICE_KEY), bool))
        return load(streamer, path)

    monkeypatch.setattr(eng.ONNXVoiceStreamer, "load_model", watched_load)
    b = Bridge()
    try:
        b.wait("onnx_changed", where=lambda v: v["enabled"])
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")  # the engine started again too
        streamer = b.obj.engine.dsp.onnx_streamer
        assert streamer.active and streamer.loaded_path == model and b.obj.config.enable_onnx
        assert seen == [False] and b.notes("error") == []
        assert b.last("flags_changed")["enable_onnx"] is True
        b.call("set_flag", "enable_onnx", False)
        b.wait("onnx_changed", where=lambda v: not v["enabled"])
    finally:
        b.close()
    b = Bridge()
    try:
        pump(timeout=0.3)
        assert not b.obj.config.enable_onnx and not b.obj.engine.dsp.onnx_streamer.active and len(seen) == 1
        assert b.last("onnx_changed")["path"] == model
    finally:
        b.close()


def test_an_ai_voice_whose_model_is_gone_says_so_once(isolated_home, fake_sd, qapp, onnx_models, tmp_path):
    """The AI voice was on, and its model was moved or deleted since: the launch says so (the preset voice plays), and
    the next launch does not try again."""
    model = tmp_path / "moved.onnx"
    model.write_bytes(Path(onnx_models["direct"]).read_bytes())
    b = Bridge()
    try:
        b.call("load_onnx_model", str(model))
        b.wait("onnx_changed", where=lambda v: v["enabled"])
    finally:
        b.close()
    model.unlink()
    b = Bridge()
    try:
        b.wait("notify", where=lambda n: n["title"] == "Model Load Failed")
        assert not b.obj.config.enable_onnx and b.last("onnx_changed")["enabled"] is False
    finally:
        b.close()
    b = Bridge()
    try:
        pump(timeout=0.3)
        assert b.notes("error") == [] and not b.obj.config.enable_onnx
    finally:
        b.close()


def test_a_kept_ai_voice_choice_wins_over_the_startup_profile(isolated_home, fake_sd, qapp, onnx_models):
    """Like the devices and hotkeys: the startup profile switches the AI voice on, the player switched it off last
    time, and it stays off."""
    model = str(onnx_models["direct"])
    appdata.profile_path().parent.mkdir(parents=True, exist_ok=True)
    eng.save_profile(eng.AppConfig(enable_onnx=True, onnx_model_path=model), appdata.profile_path())
    b = Bridge()
    try:
        assert b.obj._profile_autoloaded and b.obj.config.enable_onnx  # no choice kept yet: the profile's
        b.call("set_flag", "enable_onnx", False)
        b.wait("flags_changed", where=lambda v: v["enable_onnx"] is False)
    finally:
        b.close()
    b = Bridge()
    try:
        assert b.obj._profile_autoloaded and not b.obj.config.enable_onnx
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        assert not b.obj.engine.dsp.onnx_streamer.active
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
    finally:
        b.close()


def test_ai_voice_that_cannot_load_at_start_is_explained(bridge, onnx_models):
    """New: the AI voice is on in the profile but its model fails at engine start. The output is silent on purpose,
    and now the player is told why (or offered the HuBERT download) instead of talking into nothing."""
    bridge.obj.config.onnx_model_path = str(onnx_models["rvc_wrong_dim"])
    bridge.obj.config.enable_onnx = True
    bridge.call("toggle_engine")
    note = bridge.wait("notify", where=lambda n: n["title"] == "AI voice model not loaded")
    assert "test chunk" in note["text"] and "silent" in note["text"]
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", count=2, where=lambda v: v["state"] == "stopped")
    bridge.obj.config.onnx_model_path = str(onnx_models["rvc_no_hubert"])
    bridge.call("toggle_engine")
    assert bridge.wait("hubert_download_requested") == str(onnx_models["rvc_no_hubert"])
    bridge.call("toggle_engine")


def test_switching_the_ai_voice_on_keeps_the_preset_voice_while_the_model_loads(bridge, onnx_models):
    """The flag used to go on before the model loaded, and the AI voice without a model is silence: the player was
    muted for the whole load (seconds). It now goes on once the model is ready."""
    streamer = bridge.obj.engine.dsp.onnx_streamer
    real_load, seen = streamer.load_model, []

    def load(path):
        seen.append(bridge.obj.config.enable_onnx)  # what the audio callback sees during the load
        return real_load(path)

    streamer.load_model = load
    bridge.obj.config.onnx_model_path = str(onnx_models["rvc_okada"])
    bridge.call("set_flag", "enable_onnx", True)
    bridge.wait("flags_changed", where=lambda f: f["enable_onnx"] is True)
    assert seen == [False] and bridge.obj.config.enable_onnx and streamer.active


class SlowModels:
    """AI voice models that load only once ``go`` is set, as from a slow disk; ``paths``: the ones asked for."""

    def __init__(self, monkeypatch):
        self.go = threading.Event()
        self.paths = []
        load = eng.ONNXVoiceStreamer.load_model

        def slow(streamer, path):
            self.paths.append(path)
            assert self.go.wait(20.0)
            return load(streamer, path)

        monkeypatch.setattr(eng.ONNXVoiceStreamer, "load_model", slow)


@pytest.fixture
def slow_models(monkeypatch):
    models = SlowModels(monkeypatch)
    yield models
    models.go.set()


def test_a_hotkey_in_use_by_another_program_is_tried_again(bridge, monkeypatch):
    table = hk.to_table(bridge.obj.config.hotkeys)
    mute, tries = eng.Win32HotkeyListener.HK_MUTE, []
    monkeypatch.setattr(bridge.obj._hotkeys, "retry", lambda: tries.append(1), raising=False)

    def answer(kind, free):
        bridge.obj._hotkey_result.emit({"token": None, "kind": kind, "suspended": False, "table": table, "errors": {mute: 1409},
                                        "registered": {i: i != mute or free for i, c in table.items() if c},
                                        "reverted": [], "error": ""})

    bridge.call("_retry_hotkeys")
    answer("startup", free=False)
    bridge.wait("notify", where=lambda n: n["title"] == "Some hotkeys are unavailable")
    assert not tries
    bridge.call("_retry_hotkeys")
    assert pump(lambda: len(tries) == 1)
    answer("retry", free=True)
    note = bridge.wait("notify", where=lambda n: n["title"] == "Ctrl + Alt + F10 works now")
    assert note["level"] == "info" and len(bridge.notes("info")) == 1
    bridge.call("_retry_hotkeys")  # all of them work: nothing to try
    pump(timeout=0.1)
    assert len(tries) == 1


def test_the_mute_hotkey_works_while_an_ai_voice_model_loads(bridge, onnx_models, slow_models):
    """The model loaded on the bridge's own thread: for those seconds every hotkey waited, so a player who pressed the
    mute key while the AI voice was coming on went on being heard until it had loaded."""
    listener = eng.Win32HotkeyListener
    model = str(onnx_models["direct"])
    bridge.call("load_onnx_model", model)
    bridge.wait("onnx_changed", where=lambda v: v["loading"] == model)
    flags = bridge.wait("flags_changed", where=lambda f: f["ai_loading"])
    assert flags["enable_onnx"] is False  # the preset voice goes on; the page shows the switch on already
    for n in range(ITERATIONS):
        muted = n % 2 == 0
        bridge.obj._hotkey_pressed.emit(listener.HK_MUTE)
        assert pump(lambda: bridge.obj.config.mic_muted is muted, timeout=1.0), "the mute hotkey waited for the model"
    assert not bridge.obj.config.enable_onnx and slow_models.paths == [model]
    slow_models.go.set()
    state = bridge.wait("onnx_changed", where=lambda v: v["enabled"])
    assert state["loading"] == "" and state["path"] == model
    assert bridge.last("flags_changed")["enable_onnx"] and not bridge.last("flags_changed")["ai_loading"]


@pytest.mark.parametrize("how", ["switch", "ai hotkey", "preset hotkey"])
def test_the_ai_voice_switched_off_while_its_model_loads_stays_off(bridge, onnx_models, slow_models, how):
    listener = eng.Win32HotkeyListener
    bridge.obj.config.onnx_model_path = str(onnx_models["direct"])
    bridge.call("set_flag", "enable_onnx", True)
    bridge.wait("flags_changed", where=lambda f: f["ai_loading"])
    if how == "switch":
        bridge.call("set_flag", "enable_onnx", False)
    else:
        bridge.obj._hotkey_pressed.emit(listener.HK_AI_VOICE if how == "ai hotkey" else listener.HK_PRESET_3)
    assert pump(lambda: not bridge.last("flags_changed")["ai_loading"], timeout=1.0)
    slow_models.go.set()
    assert pump(lambda: bridge.obj._ai_load is None)
    pump(timeout=0.05)
    assert not bridge.obj.config.enable_onnx and bridge.last("flags_changed")["enable_onnx"] is False
    if how == "preset hotkey":
        assert bridge.obj.config.active_preset == list(eng.TACTICAL_PRESETS)[2]
    bridge.call("set_flag", "enable_onnx", True)  # the model is ready: on at once
    assert pump(lambda: bridge.obj.config.enable_onnx, timeout=1.0) and len(slow_models.paths) == 1


def test_of_several_models_picked_during_a_load_only_the_last_one_loads(bridge, onnx_models, slow_models):
    first, second, third = (str(onnx_models[k]) for k in ("direct", "rvc_webui", "rvc_okada"))
    for path in (first, first, second, third):
        bridge.call("load_onnx_model", path)
    assert pump(lambda: bridge.obj._ai_load_next is not None and bridge.obj._ai_load_next.path == third)
    slow_models.go.set()
    bridge.wait("onnx_changed", where=lambda v: v["enabled"] and v["path"] == third)
    assert slow_models.paths == [first, third] and bridge.obj._ai_load is None
    assert bridge.obj.engine.dsp.onnx_streamer.loaded_path == third and bridge.notes("error") == []


def test_a_model_picked_after_switching_off_can_be_switched_off_too(bridge, onnx_models, slow_models):
    """The switch, and a preset hotkey, looked at the model being loaded and not at the one picked after it: the switch
    said Off, and the AI voice came on over the preset the player had chosen."""
    first, second = str(onnx_models["direct"]), str(onnx_models["rvc_okada"])
    bridge.call("load_onnx_model", first)
    bridge.wait("flags_changed", where=lambda f: f["ai_loading"])
    bridge.call("set_flag", "enable_onnx", False)
    assert pump(lambda: not bridge.last("flags_changed")["ai_loading"], timeout=1.0)
    bridge.call("load_onnx_model", second)
    assert pump(lambda: bridge.last("flags_changed")["ai_loading"], timeout=1.0)  # on its way again
    bridge.obj._hotkey_pressed.emit(eng.Win32HotkeyListener.HK_PRESET_3)
    assert pump(lambda: not bridge.last("flags_changed")["ai_loading"], timeout=1.0)
    seen = len(bridge.got["flags_changed"]), len(bridge.got["onnx_changed"])
    slow_models.go.set()
    assert pump(lambda: slow_models.paths == [first, second] and bridge.obj._ai_load is None, timeout=20)
    pump(timeout=0.05)
    assert not bridge.obj.config.enable_onnx and bridge.obj.config.active_preset == list(eng.TACTICAL_PRESETS)[2]
    # and the switch never showed On again while the second one loaded
    assert not [f for f in bridge.got["flags_changed"][seen[0]:] if f["ai_loading"] or f["enable_onnx"]]
    assert not [v for v in bridge.got["onnx_changed"][seen[1]:] if v["switching_on"] or v["enabled"]]


@pytest.mark.parametrize("on", [True, False])
def test_a_profile_loaded_during_a_load_wins(bridge, onnx_models, slow_models, isolated_home, on):
    """The model that was still loading replaced the profile's when it was ready, and was kept for the next launch."""
    named, picked = str(onnx_models["direct"]), str(onnx_models["rvc_okada"])
    slow_models.go.set()
    bridge.call("load_onnx_model", named)
    bridge.wait("onnx_changed", where=lambda v: v["enabled"])
    path = isolated_home / "voice.json"
    eng.save_profile(eng.AppConfig(onnx_model_path=named, enable_onnx=on), path)
    slow_models.go.clear()
    bridge.call("load_onnx_model", picked)
    bridge.wait("onnx_changed", where=lambda v: v["loading"] == picked)
    bridge.call("load_profile", str(path))
    bridge.wait("profile_changed", count=2)
    slow_models.go.set()
    assert pump(lambda: bridge.obj._ai_load is None and not bridge.last("onnx_changed")["loading"], timeout=20)
    pump(timeout=0.05)
    cfg = bridge.obj.config
    assert (cfg.onnx_model_path, cfg.enable_onnx) == (named, on)
    assert bridge.obj._settings.value("ai/model_path") == named
    last = bridge.last("onnx_changed")
    assert (last["path"], last["enabled"], last["loading"], last["switching_on"]) == (named, on, "", False)
    bridge.call("set_flag", "enable_onnx", True)  # with the profile's model, not the one that happens to be loaded
    assert pump(lambda: cfg.enable_onnx and bridge.obj.engine.dsp.onnx_streamer.loaded_path == named, timeout=20)


def test_a_model_still_loading_is_in_a_saved_profile_and_kept_at_quit(isolated_home, fake_sd, qapp, onnx_models, slow_models):
    """The config has it only once it has loaded: the profile was saved with the AI voice off and no model, and the next
    launch knew nothing of the one just picked."""
    model = str(onnx_models["rvc_okada"])
    b = Bridge()
    try:
        b.call("load_onnx_model", model)
        b.wait("flags_changed", where=lambda f: f["ai_loading"])
        path = isolated_home / "voice.json"
        b.call("save_profile", str(path))
        b.wait("notify", where=lambda n: n["title"] == "Profile saved")
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["onnx_model_path"] == model and saved["enable_onnx"] is True
        assert not b.obj.config.enable_onnx  # (only in the file: here the preset voice goes on until it has loaded)
        loader, streamer = b.obj._ai_load.thread, b.obj.engine.dsp.onnx_streamer
    finally:
        b.close()
        slow_models.go.set()
    loader.join(20)  # (the app's process ends here, and the loading with it)
    streamer.unload()
    b = Bridge()
    try:
        b.wait("onnx_changed", where=lambda v: v["enabled"] and v["path"] == model, timeout=20)
    finally:
        b.close()


def test_effects_that_fail_for_good_are_started_afresh(bridge, fake_sd):
    """The team heard nothing until the next start, and only a number on the Live page changed."""
    b, block = bridge, np.repeat(0.3 * np.sin(np.arange(256) * 0.03)[:, None], 2, axis=1).astype(np.float32)
    b.call("toggle_engine")
    b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    QMetaObject.invokeMethod(b.obj._audio_watchdog, "stop", Qt.ConnectionType.BlockingQueuedConnection)  # by hand below
    engine, stream = b.obj.engine, fake_sd.streams[-1]
    titles = lambda: [n["title"] for n in b.got["notify"]]
    for i in range(ITERATIONS):
        for _ in range(20):
            stream.run_block(block)
        b.call("_check_audio_alive")
        pump(timeout=0.01)
        assert titles().count("Your voice was gone for a moment") == i, "nothing is wrong"
        broken = engine.dsp
        broken.band_zi[...] = np.nan
        b.obj._effects_renewed_at = -1e9  # (long ago)
        sent = [stream.run_block(block).any() for _ in range(150)]
        assert not any(sent[30:])  # (what the pitch shifter still had plays first)
        b.call("_check_audio_alive")
        assert pump(lambda: titles().count("Your voice was gone for a moment") == i + 1)
        assert engine.dsp is not broken and np.abs(np.concatenate([stream.run_block(block) for _ in range(20)])).max() > 0.01
    # it does not help: said once, and what to do
    for _ in range(3):
        engine.dsp.process_block = lambda *a, **k: 1 / 0
        for _ in range(100):
            stream.run_block(block)
        before = engine.dsp
        b.call("_check_audio_alive")
        assert pump(lambda: engine.dsp is not before)
    assert titles().count("Your voice does not go out") == 1
    # ... and with the AI voice on, that is what gives way
    b.obj.config.enable_onnx = True
    engine.dsp.process_block = lambda *a, **k: 1 / 0
    for _ in range(100):
        stream.run_block(block)
    b.call("_check_audio_alive")
    b.wait("notify", where=lambda n: n["title"] == "The AI voice stopped working")
    assert not b.obj.config.enable_onnx


def test_an_ai_voice_whose_process_dies_comes_back_by_itself(bridge, onnx_models):
    """A crash or reset of the GPU driver mid-match: every conversion failed from then on, and the AI voice was silence
    until the player restarted something. The model loads again by itself, with the preset voice meanwhile; if it breaks
    again right away the preset voice stays, and the player is told."""
    model = str(onnx_models["rvc_okada"])
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    bridge.call("load_onnx_model", model)
    bridge.wait("onnx_changed", where=lambda v: v["enabled"])
    first = bridge.obj.engine.dsp.onnx_streamer._host
    bridge.call("_check_audio_alive")
    pump(timeout=0.05)
    assert bridge.obj.engine.dsp.onnx_streamer._host is first and bridge.notes("warning") == []  # nothing wrong

    first._proc.kill()
    first._proc.wait(5)
    bridge.call("_check_audio_alive")
    bridge.wait("notify", where=lambda n: n["title"] == "The AI voice stopped working")
    state = [v for v in bridge.got["onnx_changed"] if v["loading"] == model][-1]
    assert state["enabled"] is False and state["switching_on"]  # the preset voice, with the switch still on
    bridge.wait("notify", where=lambda n: n["title"] == "Your AI voice is back")
    streamer = bridge.obj.engine.dsp.onnx_streamer
    assert bridge.obj.config.enable_onnx and streamer.active and streamer._host is not first and streamer._host.alive
    assert bridge.last("flags_changed")["enable_onnx"] is True and bridge.notes("error") == []

    streamer._host._proc.kill()
    streamer._host._proc.wait(5)
    bridge.call("_check_audio_alive")
    note = bridge.wait("notify", where=lambda n: n["title"] == "The AI voice stopped working again")
    assert "preset voice" in note["text"] and not bridge.obj.config.enable_onnx and not streamer.active
    assert bridge.last("flags_changed")["enable_onnx"] is False and not bridge.last("flags_changed")["ai_loading"]
    bridge.call("set_flag", "enable_onnx", True)  # by hand: from scratch
    bridge.wait("flags_changed", count=3, where=lambda f: f["enable_onnx"] is True)
    assert bridge.obj.engine.dsp.onnx_streamer._host.alive


def test_an_ai_voice_too_slow_for_the_pc_is_explained(bridge, onnx_models):
    """Speech that cannot be converted as fast as it is spoken is dropped: half words, and nothing said why."""
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    bridge.call("load_onnx_model", str(onnx_models["rvc_okada"]))
    bridge.wait("onnx_changed", where=lambda v: v["enabled"])
    streamer = bridge.obj.engine.dsp.onnx_streamer
    now = time.monotonic()
    streamer._skipped_at, streamer.convert_ms = (now, now, now), 40.0  # it fell behind (a game loading), but is quick
    bridge.call("_check_audio_alive")
    pump(timeout=0.05)
    streamer._skipped_at, streamer.convert_ms = (now,), 310.0  # one slow moment
    bridge.call("_check_audio_alive")
    pump(timeout=0.05)
    assert bridge.notes("warning") == []
    for _ in range(3):
        streamer._skipped_at, streamer.convert_ms = (now, now, now), 310.0
        bridge.call("_check_audio_alive")
    note = bridge.wait("notify", where=lambda n: n["title"] == "The AI voice has gaps")
    pump(timeout=0.05)
    assert len(bridge.notes("warning")) == 1  # once
    assert "160 ms" in note["text"] and "310 ms" in note["text"] and "preset voice" in note["text"]
    assert bridge.obj.config.enable_onnx and streamer.active  # the player's choice


def test_an_ai_voice_that_died_while_switched_off_loads_again_when_switched_on(bridge, onnx_models):
    model = str(onnx_models["rvc_okada"])
    bridge.call("load_onnx_model", model)
    bridge.wait("onnx_changed", where=lambda v: v["enabled"])
    bridge.call("set_flag", "enable_onnx", False)
    pump(lambda: not bridge.obj.config.enable_onnx)
    host = bridge.obj.engine.dsp.onnx_streamer._host
    host._proc.kill()
    host._proc.wait(5)
    bridge.call("set_flag", "enable_onnx", True)
    assert pump(lambda: bridge.obj.config.enable_onnx, timeout=10.0)
    assert bridge.obj.engine.dsp.onnx_streamer._host.alive and bridge.notes("error") == []


def test_start_waits_for_a_model_that_is_still_loading(bridge, onnx_models, slow_models):
    """Start makes a new DSP chain: without waiting, the model went on loading into the old one and was lost."""
    model = str(onnx_models["direct"])
    bridge.call("load_onnx_model", model)
    bridge.wait("onnx_changed", where=lambda v: v["loading"] == model)
    bridge.call("toggle_engine")
    pump(timeout=0.1)
    slow_models.go.set()
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "running")
    streamer = bridge.obj.engine.dsp.onnx_streamer
    assert streamer.active and streamer.loaded_path == model and bridge.obj.config.enable_onnx
    assert slow_models.paths == [model]
    bridge.call("toggle_engine")
    bridge.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")


def test_switching_the_ai_voice_on_offers_the_hubert_download(bridge, onnx_models):
    bridge.obj.config.onnx_model_path = str(onnx_models["rvc_no_hubert"])
    bridge.call("set_flag", "enable_onnx", True)
    assert bridge.wait("hubert_download_requested") == str(onnx_models["rvc_no_hubert"])
    assert not [n for n in bridge.notes("error") if n["title"] == "Model Load Failed"]
    assert bridge.last("flags_changed")["enable_onnx"] is False


@pytest.mark.parametrize("seed", SEEDS)
def test_hotkey_change_flow(bridge, isolated_home, seed):
    """The listener thread does not run off Windows, so its answers are played back by hand."""
    rnd = random.Random(seed)
    action = rnd.choice(hk.ACTIONS).id
    pending = bridge.obj._hk_pending  # what each queued command is waiting for (on Windows the thread exists, mute)

    def queued(key):
        found = []
        assert pump(lambda: found.extend(t for t, c in dict(pending).items() if key in c) or found)
        return max(found)

    bridge.call("begin_hotkey_capture", action)
    token = queued("capture")
    bridge.obj._hotkey_result.emit({"token": token, "kind": "suspend", "suspended": True, "table": {}, "registered": {},
                                    "errors": {}, "reverted": [], "error": ""})
    assert bridge.wait("hotkey_capture_ready") == action
    combo = hk.Combo(hk.MOD_CONTROL | hk.MOD_SHIFT, 0x70 + rnd.randint(0, 10))
    bridge.call("change_hotkey", action, combo.mods, combo.vk)
    token = queued("requested")
    assert bridge.obj.config.hotkeys[action] == combo.serial()
    table = hk.to_table(bridge.obj.config.hotkeys)
    bridge.obj._hotkey_result.emit({"token": token, "kind": "apply", "suspended": False, "table": table,
                                    "registered": {i: True for i, c in table.items() if c}, "errors": {}, "reverted": [],
                                    "error": ""})
    assert pump(lambda: hk.load_store() is not None and hk.load_store()[action] == combo.serial())
    other = next(a.id for a in hk.ACTIONS if a.id != action)
    bridge.call("change_hotkey", other, combo.mods, combo.vk)  # a duplicate is refused before Windows sees it
    bridge.wait("notify", where=lambda n: n["title"].startswith("Couldn't change"))
    bridge.call("change_hotkey", action, hk.MOD_WIN, 0x41)
    bridge.wait("notify", count=2, where=lambda n: n["title"].startswith("Couldn't change"))
    bridge.call("restore_default_hotkeys")
    assert pump(lambda: bridge.obj.config.hotkeys == hk.default_bindings())


def test_hotkey_presses_switch_presets_and_toggles(bridge):
    listener = eng.Win32HotkeyListener
    for hk_id, preset in zip((listener.HK_PRESET_1, listener.HK_PRESET_2, listener.HK_PRESET_3, listener.HK_PRESET_4),
                             list(eng.TACTICAL_PRESETS)[:4]):
        bridge.obj._hotkey_pressed.emit(hk_id)
        bridge.wait("preset_changed", where=lambda v, p=preset: v == p)
    bridge.obj._hotkey_pressed.emit(listener.HK_BYPASS)
    assert pump(lambda: bridge.obj.config.bypass_effects)
    bridge.obj._hotkey_pressed.emit(listener.HK_MUTE)
    assert pump(lambda: bridge.obj.config.mic_muted)
    bridge.obj._hotkey_pressed.emit(listener.HK_MUTE)
    assert pump(lambda: not bridge.obj.config.mic_muted)


def test_a_preset_hotkey_while_the_ai_voice_plays_switches_to_that_preset(bridge, onnx_models):
    """With the AI voice on, the presets are bypassed: a preset hotkey changed a preset nobody could hear, in a
    fullscreen match where the player cannot see why. It switches to that voice; the AI model stays loaded."""
    bridge.call("load_onnx_model", str(onnx_models["rvc_okada"]))
    bridge.wait("onnx_changed", where=lambda v: v["enabled"])
    streamer = bridge.obj.engine.dsp.onnx_streamer
    second = list(eng.TACTICAL_PRESETS)[1]
    bridge.obj._hotkey_pressed.emit(eng.Win32HotkeyListener.HK_PRESET_2)
    bridge.wait("preset_changed", where=lambda v: v == second)
    assert not bridge.obj.config.enable_onnx and bridge.last("flags_changed")["enable_onnx"] is False
    assert streamer.active and bridge.obj.engine.dsp.onnx_streamer is streamer
    bridge.call("set_flag", "enable_onnx", True)  # back at once: nothing to load
    assert pump(lambda: bridge.obj.config.enable_onnx) and bridge.notes("warning") == []


def test_the_ai_voice_has_a_hotkey_of_its_own(bridge, onnx_models):
    """The AI voice could only be switched in the window: trying it, or going back to a preset, meant leaving a
    fullscreen match. Its hotkey is not set until the player picks one (any default could belong to the game)."""
    assert bridge.obj.config.hotkeys["ai_voice"] == "" and hk.default_bindings()["ai_voice"] == ""
    rows = {r["id"]: r for r in bridge.last("catalog_ready")["hotkeys"]}
    assert rows["ai_voice"]["action"] == "AI voice toggle" and rows["ai_voice"]["icon"] == "ROBOT"
    assert rows["ai_voice"]["default_text"] == "Not set"
    listener = eng.Win32HotkeyListener
    bridge.obj._hotkey_pressed.emit(listener.HK_AI_VOICE)  # no model picked yet: says so
    bridge.wait("notify", where=lambda n: n["title"] == "No Model Selected")
    bridge.call("load_onnx_model", str(onnx_models["rvc_okada"]))
    bridge.wait("onnx_changed", where=lambda v: v["enabled"])
    bridge.obj._hotkey_pressed.emit(listener.HK_AI_VOICE)
    assert pump(lambda: not bridge.obj.config.enable_onnx)
    assert bridge.wait("flags_changed", where=lambda f: not f["enable_onnx"])
    bridge.obj._hotkey_pressed.emit(listener.HK_AI_VOICE)
    assert pump(lambda: bridge.obj.config.enable_onnx and bridge.obj.engine.dsp.onnx_streamer.active)
    bridge.call("change_hotkey", "ai_voice", hk.MOD_CONTROL | hk.MOD_ALT, 0x7A)  # Ctrl + Alt + F11
    assert pump(lambda: bridge.obj.config.hotkeys["ai_voice"] == "Ctrl+Alt+F11")
    assert hk.to_table(bridge.obj.config.hotkeys)[listener.HK_AI_VOICE] == (hk.MOD_CONTROL | hk.MOD_ALT, 0x7A)


def test_problem_report(bridge):
    bridge.call("prepare_report", "Qt 6 | PyQt 6")
    ready = bridge.wait("report_ready")
    assert ready["wait_s"] == 0 and not ready["sending"] and "V-COMMS" in ready["diagnostics"]
    bridge.call("submit_report", {"title": "T", "body": "日本語 " * 2000, "reply_to": "not an email"})
    result = bridge.wait("report_finished", timeout=10)  # used to hang forever on this body
    assert result["status"] == "fallback" and result["reason"] == "no_key"
    bridge.call("prepare_report", "Qt")
    assert bridge.wait("report_ready", count=2)["wait_s"] > 0  # one per minute


@pytest.mark.parametrize("seed", SEEDS)
def test_path_test(bridge, fake_sd, seed):
    fake_sd.rec_result = (0.2 * np.sin(2 * np.pi * 300 * np.arange(96000) / 48000)).astype(np.float32)
    fake_sd.playrec_fn = (lambda sent: sent * 0.9) if seed % 2 else (lambda sent: np.zeros_like(sent))
    bridge.call("run_path_test")
    result = bridge.wait("path_test_finished", timeout=20)
    assert result["passed"] is bool(seed % 2) is result["cable_checked"], result["steps"]
    assert [s["stage"] for s in result["steps"]] == ["Mic", "DSP", "Cable"]
    assert bridge.last("path_test_state") == {"running": False}


def test_the_path_test_looks_for_a_microphone_plugged_in_since(isolated_home, fake_sd, qapp):
    """It tested another microphone in place of the chosen one, without a word, and said that everything works; one plugged
    in after the start was not seen until Rescan."""
    settings = appdata.qsettings()
    settings.setValue("devices/input", "Headset Microphone (USB Headset) [Windows WASAPI]")
    settings.sync()
    used = []
    real_rec = fake_sd.rec
    fake_sd.rec = lambda *a, device=None, **k: used.append(device) or real_rec(*a, device=device, **k)
    fake_sd.rec_result = (0.2 * np.sin(2 * np.pi * 300 * np.arange(96000) / 48000)).astype(np.float32)
    fake_sd.playrec_fn = lambda sent: sent * 0.9
    fake_sd.devices[5]["max_input_channels"] = 0
    b = Bridge()
    title = "Your microphone isn't connected"
    try:
        for i in range(3):
            b.call("run_path_test")
            b.wait("path_test_finished", count=2 * i + 1, timeout=20)
            told = [n for n in b.notes("warning") if n["title"] == title]
            assert len(told) == i + 1 and "uses Microphone (Realtek Audio) instead of Headset" in told[-1]["text"]
            fake_sd.devices[5]["max_input_channels"] = 1  # plugged in
            b.call("run_path_test")
            result = b.wait("path_test_finished", count=2 * i + 2, timeout=20)
            assert result["passed"] and used[-2:] == [0, 5] and result["heard_on"] == "CABLE Output"
            assert len([n for n in b.notes("warning") if n["title"] == title]) == i + 1
            fake_sd.devices[5]["max_input_channels"] = 0
            b.call("rescan_devices")
    finally:
        b.close()


def test_the_path_test_says_when_the_cable_was_not_checked(bridge, fake_sd):
    """With the speakers as the output, everything that was tested passed, and nothing on the game's side was tested."""
    fake_sd.rec_result = (0.2 * np.sin(2 * np.pi * 300 * np.arange(96000) / 48000)).astype(np.float32)
    bridge.call("select_device", "output", 1)
    bridge.call("run_path_test")
    result = bridge.wait("path_test_finished", timeout=20)
    assert result["passed"] is True and result["cable_checked"] is False
    assert [s["status"] for s in result["steps"]] == ["pass", "pass", "skip"]


def test_flags_and_telemetry(bridge):
    for flag in ("bypass_effects", "mic_muted", "lite_mode", "stability_buffer"):
        bridge.call("set_flag", flag, True)
        bridge.wait("flags_changed", where=lambda f, k=flag: f[k] is True)
    bridge.call("set_flag", "nonsense", True)
    bridge.call("set_monitor_volume", 7.0)
    assert pump(lambda: bridge.obj.config.monitor_volume == 1.0)
    bridge.call("set_monitor_volume", float("nan"))
    pump(timeout=0.05)
    assert bridge.obj.config.monitor_volume == 1.0
    assert bridge.obj._telemetry_timer.interval() == 100  # Lite mode: 10 Hz meters
    status = bridge.wait("status_updated", where=lambda s: s["tag"] == "MUTED")
    assert set(status) >= {"running", "in_db", "out_db", "dsp_ms", "load", "roundtrip_ms", "xruns", "ai_delay_ms",
                           "fx_delay_ms"}
    assert status["ai_delay_ms"] == 0.0  # no AI voice: the estimate is buffers, DSP and driver only
    assert status["fx_delay_ms"] == 0.0  # and the engine is stopped: no pitch shift goes out either
    # blocks the callback muted because the DSP raised are dropouts too, and are logged once per burst
    engine = bridge.obj.engine
    engine.last_callback_error, engine.callback_errors = "ValueError: boom", 3
    status = bridge.wait("status_updated", where=lambda s: s["xruns"] >= 3)
    assert bridge.obj._callback_errors_logged == 3
    engine.callback_errors = 0  # a restart begins the count again
    assert pump(lambda: bridge.obj._callback_errors_logged == 0)
    bridge.call("set_telemetry_active", False)
    pump(timeout=0.05)
    count = len(bridge.got["status_updated"])
    pump(timeout=0.3)
    assert len(bridge.got["status_updated"]) == count


# ------------------------------------------------------------------------------------------------ iterations 141-160
def test_a_profile_never_touches_the_mute_or_bypass_switch(isolated_home, fake_sd, qapp):
    """A profile saved earlier and loaded in the middle of a match opened the microphone of a player who had muted it, and
    one saved while muted started every launch muted, though the player had unmuted before quitting."""
    old = appdata.profile_path().parent / "old.json"
    old.parent.mkdir(parents=True, exist_ok=True)
    # what V-COMMS wrote until now: both switches are in the file
    old.write_text(json.dumps({"mic_muted": False, "bypass_effects": False, "monitor_volume": 0.4}), encoding="utf-8")
    appdata.profile_path().write_text(json.dumps({"mic_muted": True, "bypass_effects": True}), encoding="utf-8")
    b = Bridge()
    try:
        assert b.obj._profile_autoloaded and not b.obj.config.mic_muted and not b.obj.config.bypass_effects
        for flag in ("mic_muted", "bypass_effects"):
            b.call("set_flag", flag, True)
        assert pump(lambda: b.obj.config.mic_muted and b.obj.config.bypass_effects)
        b.call("load_profile", str(old))
        assert pump(lambda: b.obj.config.monitor_volume == 0.4)
        assert b.obj.config.mic_muted and b.obj.config.bypass_effects and b.last("flags_changed")["mic_muted"] is True
        b.call("save_profile", str(old))
        b.wait("notify", where=lambda n: n["title"] == "Profile saved")
        assert not {"mic_muted", "bypass_effects"} & set(json.loads(old.read_text(encoding="utf-8")))
    finally:
        b.close()


def test_the_quicker_ai_voice_is_a_switch_that_is_kept(isolated_home, fake_sd, qapp, onnx_models):
    b = Bridge()
    try:
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "running")
        b.call("load_onnx_model", str(onnx_models["rvc_okada"]))
        b.wait("onnx_changed", where=lambda v: v["enabled"])
        assert b.last("flags_changed")["quick_ai"] is False and not b.obj.engine.dsp.onnx_streamer.quick
        b.call("set_flag", "quick_ai", True)
        b.wait("flags_changed", where=lambda f: f["quick_ai"] is True)
        first = b.obj.engine.dsp.onnx_streamer
        assert first.quick and first.quick_fits
        b.call("load_onnx_model", str(onnx_models["rvc_okada"]))  # the next model takes over with it
        assert pump(lambda: b.obj.engine.dsp.onnx_streamer is not first and not first.active, timeout=20)
        assert pump(lambda: b.obj._ai_load is None) and b.obj.engine.dsp.onnx_streamer.quick
        b.call("_check_audio_alive")
        pump(timeout=0.05)
        assert not [n for n in b.notes("info") if "usual delay" in n["title"]]
        b.obj.engine.dsp.onnx_streamer.quick_fits = False  # the game left too little of the graphics card
        for _ in range(3):
            b.call("_check_audio_alive")
        b.wait("notify", where=lambda n: n["title"] == "The AI voice keeps its usual delay")
        pump(timeout=0.05)
        assert len([n for n in b.notes("info") if "usual delay" in n["title"]]) == 1  # once
        assert "quicker voice on" in diagnostics.build_diagnostics(b.obj._diagnostics_snapshot("Qt"))
        b.call("toggle_engine")
        b.wait("engine_state_changed", where=lambda v: v["state"] == "stopped")
    finally:
        b.close()
    b = Bridge()
    try:
        assert b.last("flags_changed")["quick_ai"] is True and b.obj.engine.dsp.onnx_streamer.quick
        profile = appdata.profile_path().parent / "usual.json"
        profile.parent.mkdir(parents=True, exist_ok=True)
        profile.write_text(json.dumps({"quick_ai": False}), encoding="utf-8")
        b.call("load_profile", str(profile))
        assert pump(lambda: not b.obj.engine.dsp.onnx_streamer.quick and b.last("flags_changed")["quick_ai"] is False)
        b.call("set_flag", "quick_ai", True)
        assert pump(lambda: b.obj.engine.dsp.onnx_streamer.quick)
        b.call("reset_all", False)
        assert pump(lambda: not b.obj.engine.dsp.onnx_streamer.quick and not b.obj.config.quick_ai)
    finally:
        b.close()
