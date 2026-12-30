"""AudioEngineManager (streams, callbacks, telemetry), the audio path test, the hotkey listener's registration logic,
profiles and device selection. Audio hardware is the scripted fakes.FakeSoundDevice."""

from __future__ import annotations

import ctypes
import json
import os
import random
import subprocess
import sys
import threading
import time
from dataclasses import asdict, fields
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import engine as eng
import hotkeys as hk
from conftest import ITERATIONS, SEEDS
from fakes import CABLE_IN, CABLE_OUT, HEADPHONES, HEADSET_MIC, MIC, SPEAKERS


def tone(n, f=440.0, amp=0.3, sr=48000):
    return (amp * np.sin(2 * np.pi * f * np.arange(n) / sr)).astype(np.float32)


# ------------------------------------------------------------------------------------------------ devices
def test_device_list_prefers_wasapi_and_drops_duplicates(fake_sd):
    inputs, outputs = eng.AudioEngineManager.list_audio_devices()
    assert all(label.endswith("[Windows WASAPI]") for _, label in inputs + outputs)
    assert [i for i, _ in inputs] == [0, 3, 5]
    assert [i for i, _ in outputs] == [1, 2, 4]
    fake_sd.hostapis = [{"name": "MME"}, {"name": "DirectSound"}]  # no WASAPI: everything, deduplicated by name
    for d in fake_sd.devices:
        d["hostapi"] = 0 if d["hostapi"] == 0 else 1
    inputs, outputs = eng.AudioEngineManager.list_audio_devices()
    names = [label.rsplit(" [", 1)[0] for _, label in inputs]
    assert len(names) == len(set(names))


def test_no_sounddevice_means_no_devices(monkeypatch):
    monkeypatch.setattr(eng, "SOUNDDEVICE_AVAILABLE", False)
    assert eng.AudioEngineManager.list_audio_devices() == ([], [])
    manager = eng.AudioEngineManager(eng.AppConfig())
    assert manager.start_engine(0, 1, None) is False and "not installed" in manager.last_error


LABELS_IN = [(0, "Microphone (Realtek Audio) [Windows WASAPI]"), (5, "Headset Microphone (USB Headset) [Windows WASAPI]"),
             (7, "Headset [Windows WASAPI]"), (8, "USB Headset [Windows WASAPI]")]
LABELS_OUT = [(1, "Speakers (Realtek Audio) [Windows WASAPI]"), (2, "CABLE Input (VB-Audio Virtual Cable) [Windows WASAPI]"),
              (9, "CABLE In 16ch (VB-Audio Virtual Cable) [Windows WASAPI]"), (4, "Headphones (USB Headset) [Windows WASAPI]")]


@pytest.mark.parametrize("seed", SEEDS)
def test_pick_device_targets(seed):
    rng = np.random.default_rng(seed)
    ins = list(LABELS_IN)
    outs = list(LABELS_OUT)
    order_in, order_out = rng.permutation(len(ins)), rng.permutation(len(outs))
    ins, outs = [ins[i] for i in order_in], [outs[i] for i in order_out]
    pos_in = {label: i for i, (_, label) in enumerate(ins)}
    pos_out = {label: i for i, (_, label) in enumerate(outs)}
    cable = pos_out["CABLE Input (VB-Audio Virtual Cable) [Windows WASAPI]"]

    # nothing saved: first mic, the cable, and a real (non-cable) output for the monitor
    i, o, m = eng.pick_device_targets(eng.AppConfig(), ins, outs)
    assert (i, o) == (0, cable) and m != o and "CABLE" not in outs[m][1]
    # exact labels win over containment ("Headset" is inside "USB Headset")
    cfg = eng.AppConfig(input_device_name="Headset [Windows WASAPI]", output_device_name=outs[cable][1],
                        monitor_device_name="Headphones (USB Headset) [Windows WASAPI]")
    i, o, m = eng.pick_device_targets(cfg, ins, outs)
    assert i == pos_in["Headset [Windows WASAPI]"] and o == cable
    assert m == pos_out["Headphones (USB Headset) [Windows WASAPI]"]
    # an older profile saved the name without the API suffix: containment still finds it
    cfg = eng.AppConfig(input_device_name="Microphone (Realtek Audio)")
    assert eng.pick_device_targets(cfg, ins, outs)[0] == pos_in["Microphone (Realtek Audio) [Windows WASAPI]"]
    # a saved output that is unplugged falls back to the cable, not to the speakers
    cfg = eng.AppConfig(output_device_name="Old USB DAC [Windows WASAPI]", monitor_device_name="Gone [Windows WASAPI]")
    i, o, m = eng.pick_device_targets(cfg, ins, outs)
    assert o == cable and m != o
    # results are always valid positions, even for empty or one-entry lists
    assert eng.pick_device_targets(eng.AppConfig(), [], []) == (0, 0, 0)
    assert eng.pick_device_targets(eng.AppConfig(), ins[:1], outs[:1]) == (0, 0, 0)


def _sounddevice_that_does_not_start(tmp_path, monkeypatch, error):
    """A sounddevice module whose import raises, like the real one's when Pa_Initialize fails."""
    import sys

    folder = tmp_path / "broken"
    folder.mkdir()
    (folder / "sounddevice.py").write_text(
        f"class PortAudioError(Exception):\n    pass\nraise {error}\n", encoding="utf-8")
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    monkeypatch.syspath_prepend(str(folder))
    return folder


SERVICE_DOWN = ('PortAudioError("Error initializing PortAudio: Unanticipated host error [PaErrorCode -9999]: '
                "'AUDCLNT_E_SERVICE_NOT_RUNNING' [WASAPI error -2004287472]\")")


def test_v_comms_loads_while_the_windows_audio_service_is_down(tmp_path, monkeypatch):
    """Importing sounddevice starts PortAudio, and raises PortAudio's own error when that fails: V-COMMS ended at launch
    without a window. It loads, says why there are no devices, and finds them once the service is back."""
    import subprocess
    import sys
    from pathlib import Path

    folder = _sounddevice_that_does_not_start(tmp_path, monkeypatch, SERVICE_DOWN)
    code = ("import engine as e; assert not e.SOUNDDEVICE_AVAILABLE; "
            "assert e.AudioEngineManager.list_audio_devices() == ([], []); print(e.sound_system_error)")
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         cwd=Path(eng.__file__).parent, env={**os.environ, "PYTHONPATH": str(folder)})
    assert run.returncode == 0, run.stderr[-600:]
    assert "The Windows Audio service is not running" in run.stdout and "AUDCLNT_E_SERVICE_NOT_RUNNING" in run.stdout

    monkeypatch.setattr(eng, "sd", None)
    monkeypatch.setattr(eng, "SOUNDDEVICE_AVAILABLE", False)
    monkeypatch.setattr(eng, "sound_system_error", "")
    assert eng.load_sound_system() is False
    engine = eng.AudioEngineManager(eng.AppConfig())
    assert engine.start_engine(0, 1, None) is False and "Windows Audio service" in engine.last_error
    passed, lines = eng.run_audio_path_test(0, 1, eng.VoiceParameters())
    assert not passed and "Windows Audio service" in lines[0]
    (folder / "sounddevice.py").write_text("WORKS = True\n", encoding="utf-8")  # the service is back
    __import__("importlib").invalidate_caches()
    assert eng.load_sound_system() is True and eng.sd.WORKS and eng.sound_system_error == ""


def test_audio_errors_are_explained_in_plain_words(fake_sd):
    """"Couldn't start the audio engine" showed PortAudio's own text, which says neither why nor what to do."""
    busy = "Error opening Stream: Device unavailable [PaErrorCode -9985]"
    in_use = ("Error opening Stream: Unanticipated host error [PaErrorCode -9999]: 'AUDCLNT_E_DEVICE_IN_USE' "
              "[Windows WASAPI error -2004287478]")
    for raw, start in ((busy, "The device is busy"), (in_use, "Another program is using this device"),
                       ("Error querying device 7 [PaErrorCode -9996]", "That device is no longer there"),
                       ("Error opening Stream: Invalid sample rate [PaErrorCode -9997]", "The device does not support")):
        text = eng.describe_audio_error(RuntimeError(raw))
        assert text.startswith(start) and text.endswith(f"({raw})")  # PortAudio's text stays, for a problem report
    assert eng.describe_audio_error(RuntimeError("Something new")) == "Something new"
    assert eng.describe_audio_error(RuntimeError()) == "RuntimeError"
    fake_sd.fail_open = busy
    manager = eng.AudioEngineManager(eng.AppConfig())
    assert manager.start_engine(MIC, CABLE_IN, None) is False
    assert manager.last_error.startswith("The device is busy") and busy in manager.last_error
    assert manager.failed_device == ""  # neither opened: it cannot be told which one it is


@pytest.mark.parametrize("held", [MIC, CABLE_IN])
def test_a_device_another_program_holds_is_named(fake_sd, held):
    """Measured on Windows 11: PortAudio calls a device held in exclusive mode an "Invalid device", and V-COMMS said it
    was no longer there and to press Rescan. The reason is known, and which of the two devices it is."""
    manager = eng.AudioEngineManager(eng.AppConfig())
    fake_sd.busy = {held}
    assert manager.start_engine(MIC, CABLE_IN, None) is False
    name = fake_sd.devices[held]["name"]
    assert manager.failed_device == name
    assert manager.last_error.startswith(f"{name}: Another program is using this device on its own (exclusive mode)")
    assert "[PaErrorCode -9996], AUDCLNT_E_DEVICE_IN_USE" in manager.last_error  # both, for a problem report
    assert all(s.closed for s in fake_sd.streams)  # the ones opened to find out
    fake_sd.busy = {MIC, CABLE_IN}
    assert manager.start_engine(MIC, CABLE_IN, None) is False
    assert manager.failed_device == "" and manager.last_error.startswith("Another program")
    fake_sd.busy = set()
    assert manager.start_engine(MIC, CABLE_IN, None) and manager.last_error == manager.failed_device == ""
    manager.stop_engine()
    # the reason of an earlier failure is not used for an error that is not about opening a stream
    assert eng.describe_audio_error(RuntimeError("Error querying device 7 [PaErrorCode -9996]")).startswith("That device")


@pytest.mark.parametrize("seed", SEEDS)
def test_windows_default_devices_are_picked_when_nothing_is_saved(seed):
    """With nothing saved, the first mic listed was taken: the order Windows lists devices in says nothing about which
    one is in use, so a webcam's mic could be picked over the headset the player set as the default in Sound settings.
    Windows' default recording and playback devices come first now, unless they are a virtual cable."""
    rng = np.random.default_rng(seed)
    ins = [LABELS_IN[i] for i in rng.permutation(len(LABELS_IN))]
    outs = [LABELS_OUT[i] for i in rng.permutation(len(LABELS_OUT))]
    pos_in = {idx: i for i, (idx, _) in enumerate(ins)}
    pos_out = {idx: i for i, (idx, _) in enumerate(outs)}
    cable = pos_out[2]
    default_in = int(rng.choice([idx for idx, _ in LABELS_IN]))
    i, o, m = eng.pick_device_targets(eng.AppConfig(), ins, outs, default_in, 4)
    assert (i, o, m) == (pos_in[default_in], cable, pos_out[4])
    # a saved choice still wins over the default
    cfg = eng.AppConfig(input_device_name="Microphone (Realtek Audio) [Windows WASAPI]",
                        monitor_device_name="Speakers (Realtek Audio) [Windows WASAPI]")
    assert eng.pick_device_targets(cfg, ins, outs, 8, 4)[::2] == (pos_in[0], pos_out[1])
    # a default that is a virtual cable, or not in the list, or not set, falls back to the first real device
    cable_out = (28, "CABLE Output (VB-Audio Virtual Cable) [Windows WASAPI]")
    with_cable = [cable_out] + ins
    for d_in, d_out in ((28, 2), (28, 9), (99, 99), (None, None)):
        i, o, m = eng.pick_device_targets(eng.AppConfig(), with_cable, outs, d_in, d_out)
        assert i == 1 and "CABLE" not in with_cable[i][1]
        assert o == cable and "CABLE" not in outs[m][1]
    # the default playback device that is already the output stays the output only
    cfg = eng.AppConfig(output_device_name="Headphones (USB Headset) [Windows WASAPI]")
    i, o, m = eng.pick_device_targets(cfg, ins, outs, None, 4)
    assert o == pos_out[4] and m != o


@pytest.mark.parametrize("seed", SEEDS)
def test_default_mic_is_never_the_cable(seed):
    # Windows lists VB-CABLE's "CABLE Output" first on many PCs (measured on a real one). With nothing saved, or the
    # saved mic unplugged, it must not become the mic: the engine would read back what it writes to CABLE Input.
    rng = np.random.default_rng(seed)
    cable_out = (28, "CABLE Output (VB-Audio Virtual Cable) [Windows WASAPI]")
    ins = [cable_out] + [LABELS_IN[i] for i in rng.permutation(len(LABELS_IN))]
    for cfg in (eng.AppConfig(), eng.AppConfig(input_device_name="Unplugged Mic [Windows WASAPI]")):
        i, _o, _m = eng.pick_device_targets(cfg, ins, LABELS_OUT)
        assert "CABLE" not in ins[i][1]
    # a player who really picked the cable as the input keeps that choice
    assert eng.pick_device_targets(eng.AppConfig(input_device_name=cable_out[1]), ins, LABELS_OUT)[0] == 0
    # only the cable present: still a valid position
    assert eng.pick_device_targets(eng.AppConfig(), [cable_out], LABELS_OUT)[0] == 0


# ------------------------------------------------------------------------------------------------ the engine
def started_engine(fake_sd, **cfg):
    config = eng.AppConfig(**cfg)
    statuses = []
    manager = eng.AudioEngineManager(config, on_status=statuses.append)
    assert manager.start_engine(MIC, CABLE_IN, HEADPHONES), manager.last_error
    return manager, fake_sd.streams[-1] if not config.hear_myself else fake_sd.streams[-2], statuses


@pytest.mark.parametrize("seed", SEEDS)
def test_a_headset_in_another_usb_port_is_the_same_headset(seed):
    """Windows lists it under a numbered name there: "Microphone (2- HyperX Cloud III)"."""
    rnd = random.Random(seed)
    model = rnd.choice(["HyperX Cloud III", "Razer Kraken V3", "Blue Yeti", "3D Audio (V2)"])
    ports = rnd.sample(["", "2- ", "3- ", "12- "], 2)
    saved, now = (f"Microphone ({p}{model}) [Windows WASAPI]" for p in ports)
    others = ["Microphone (Webcam C920) [Windows WASAPI]", "Line In (Realtek(R) Audio) [Windows WASAPI]",
              f"Chat Mic ({ports[1]}{model}) [Windows WASAPI]"]
    entries = list(enumerate(rnd.sample([*others, now], 4)))
    assert entries[eng._find_device(saved, entries)][1] == now
    both = [*entries, (9, saved)]  # its own name wins while it is there
    assert both[eng._find_device(saved, both)][1] == saved
    assert eng._find_device(saved, list(enumerate(others))) is None  # another device is never taken for it
    config = eng.AppConfig(input_device_name=saved)
    assert entries[eng.pick_device_targets(config, entries, LABELS_OUT)[0]][1] == now
    # two of the same model were connected at the same time: the one left is the other one, not this one moved
    assert eng.twin_devices(entries) == set()
    twins = eng.twin_devices(both)
    assert twins == {f"Microphone ({model}) [Windows WASAPI]"}
    assert eng._find_device(saved, entries, twins) is None and both[eng._find_device(saved, both, twins)][1] == saved


def test_start_opens_the_right_stream(fake_sd):
    manager, stream, statuses = started_engine(fake_sd)
    kw = stream.kwargs
    assert kw["device"] == (MIC, CABLE_IN) and kw["channels"] == (2, 2) and kw["blocksize"] == 256
    assert kw["latency"] == "low" and kw["samplerate"] == 48000 and kw["dtype"] == "float32"
    assert all(isinstance(s, eng.sd.WasapiSettings) and s.auto_convert and not s.exclusive for s in kw["extra_settings"])
    assert stream.started and manager.is_running and statuses[-1].startswith("ACTIVE")
    assert manager.stream_latency_ms == (10.0, 20.0) and abs(manager.stall_threshold_s - 0.025) < 1e-9
    manager.stop_engine()
    assert stream.closed and not manager.is_running and statuses[-1] == "STOPPED"


def test_start_freezes_what_lives_so_a_collection_cannot_stall_the_audio(fake_sd):
    """A full garbage collection holds the GIL while it walks every tracked object (35 ms with the app loaded), and the
    callback needs the GIL for every block. Starting the engine collects once and freezes the survivors, so later
    collections walk only what is new; what became garbage since an earlier start is still freed, not kept."""
    import gc
    import weakref

    gc.unfreeze()
    manager, stream, _ = started_engine(fake_sd)
    assert gc.get_freeze_count() > 1000
    old_dsp = weakref.ref(manager.dsp)
    manager.stop_engine()
    assert manager.start_engine(MIC, CABLE_IN, HEADPHONES)  # a restart builds a new DSP chain ...
    assert old_dsp() is None  # ... and the old one (frozen at the first start) is gone, not kept by the freeze
    assert gc.get_freeze_count() > 1000
    gc.collect()  # nothing frozen is walked: a collection right after the start only sees new objects
    assert len(gc.get_objects()) < gc.get_freeze_count() / 4
    manager.stop_engine()
    gc.unfreeze()  # leave the rest of the test run as it found it


def test_start_shortens_the_gil_switch_interval(fake_sd):
    """CPython lets a thread run Python code for 5 ms before handing the GIL to one that wants it, so the audio
    callback could wait a whole 256-sample block behind the window or the AI voice worker. Starting the engine brings
    that down to 0.5 ms, and never raises a shorter interval set by someone else."""
    import sys

    before = sys.getswitchinterval()
    try:
        sys.setswitchinterval(0.005)  # CPython's default
        manager, _stream, _ = started_engine(fake_sd)
        assert sys.getswitchinterval() <= eng.AUDIO_SWITCH_INTERVAL_S + 1e-9
        manager.stop_engine()
        sys.setswitchinterval(0.0002)
        started_engine(fake_sd)[0].stop_engine()
        assert abs(sys.getswitchinterval() - 0.0002) < 1e-9
    finally:
        sys.setswitchinterval(before)


def test_stability_buffer_asks_for_more_latency(fake_sd):
    manager, stream, _ = started_engine(fake_sd, stability_buffer=True)
    assert stream.kwargs["latency"] == eng.STABILITY_LATENCY_S
    manager.stop_engine()


@pytest.mark.parametrize("seed", SEEDS)
def test_callback_processes_and_meters(fake_sd, seed):
    rng = np.random.default_rng(seed)
    manager, stream, _ = started_engine(fake_sd)
    manager.dsp.update_parameters(eng.preset_parameters(list(eng.TACTICAL_PRESETS)[seed % 8]))
    layout = seed % 3
    for _ in range(30):
        mono = tone(256, float(rng.uniform(100, 400)), amp=float(rng.uniform(0.05, 0.5)))
        if layout == 0:
            indata = np.stack([mono, mono], axis=1)          # both channels
        elif layout == 1:
            indata = np.stack([mono, np.zeros(256, np.float32)], axis=1)  # mic on the left only
        else:
            indata = np.stack([np.zeros(256, np.float32), mono], axis=1)  # mic on the right only
        out = stream.run_block(indata)
        assert np.all(np.isfinite(out)) and np.max(np.abs(out)) <= 0.891 + 1e-6
        assert np.array_equal(out[:, 0], out[:, 1])
    t = manager.read_telemetry()
    assert -40 < t["in_db"] < 0 and t["out_db"] > -80 and t["dsp_ms"] > 0 and t["peak_dsp_ms"] >= t["dsp_ms"]
    assert manager.read_telemetry()["peak_dsp_ms"] == 0.0  # the peak resets on every read
    stats = manager.read_session_stats()
    assert stats["blocks"] == 30 and stats["running"] and 0 < stats["mean_dsp_ms"] <= stats["worst_dsp_ms"]
    manager.stop_engine()


@pytest.mark.parametrize("seed", SEEDS)
def test_mute_bypass_and_monitor(fake_sd, seed):
    rng = np.random.default_rng(seed)
    manager, stream, _ = started_engine(fake_sd, hear_myself=True, monitor_volume=float(rng.uniform(0.1, 1)))
    monitor = fake_sd.streams[-1]
    assert monitor.kind == "output" and monitor.kwargs["device"] == HEADPHONES
    mono = tone(256)
    indata = np.stack([mono, mono], axis=1)
    cfg = manager.config
    cfg.mic_muted = True
    stream.run_block(indata)  # the fade-out block (see test_mute_fades_instead_of_cutting)
    assert not stream.run_block(indata).any() and manager.latest_out_db == -80.0
    cfg.mic_muted, cfg.bypass_effects = False, True
    stream.run_block(indata)  # the fade-in block
    assert np.allclose(stream.run_block(indata)[:, 0], mono)  # raw voice, unprocessed
    cfg.bypass_effects = False
    heard = []
    for _ in range(12):
        sent = stream.run_block(indata)[:, 0].copy()
        heard.append((sent, monitor.run_block()))
    sent, got = heard[-1]
    assert got.shape == (256, 2) and np.array_equal(got[:, 0], got[:, 1])
    assert np.abs(got).max() > 0  # the processed voice reaches the headphones ...
    assert np.abs(got).max() <= np.abs(np.concatenate([h[0] for h in heard])).max() * cfg.monitor_volume + 1e-6  # ... at the monitor volume
    cfg.hear_myself = False
    monitor.run_block()  # the fade-out block (see test_hear_myself_fades_in_and_out)
    assert not monitor.run_block().any()
    manager.stop_engine()
    assert monitor.closed


def test_hear_myself_fades_in_and_out(fake_sd):
    """The headphones used to get the voice switched in and out mid-waveform: a click in the player's ears every time
    Hear Myself was toggled, the monitor opened, or the voice came back after the monitor ran dry."""
    manager, stream, _ = started_engine(fake_sd, hear_myself=True, monitor_volume=1.0, bypass_effects=True)
    dc = np.full(256, 0.5, np.float32)  # a constant: what the headphones get is the fade's envelope
    indata = np.stack([dc, dc], axis=1)
    up = np.arange(1, 257, dtype=np.float32) / 256
    after_gap = up.copy()  # the ring also fades in the first 16 samples after it ran dry
    after_gap[:16] *= eng.WaitFreeSpscRingBuffer._FADE_IN_RAMPS[16]
    for _ in range(3):
        stream.run_block(indata)  # past the bypass crossfade: the raw constant goes out
    assert manager.start_monitor(HEADPHONES)  # a fresh monitor (empty ring)
    monitor = fake_sd.streams[-1]
    assert not monitor.run_block().any()  # nothing to play yet
    for _ in range(3):
        stream.run_block(indata)
    got = monitor.run_block()
    assert np.allclose(got[:, 0], 0.5 * up, atol=1e-6) and np.array_equal(got[:, 0], got[:, 1])  # fades in
    stream.run_block(indata)
    assert np.allclose(monitor.run_block()[:, 0], 0.5, atol=1e-6)
    manager.config.hear_myself = False
    assert np.allclose(monitor.run_block()[:, 0], 0.5 * (1.0 - up), atol=1e-6)  # fades out
    for _ in range(12):
        assert not monitor.run_block().any()  # and stays silent
    manager.config.hear_myself = True  # on again: the ring is long empty, so it primes and fades in again
    for _ in range(3):
        stream.run_block(indata)
    assert np.allclose(monitor.run_block()[:, 0], 0.5 * after_gap, atol=1e-6)
    for _ in range(12):
        monitor.run_block()  # the main stream stalls: the monitor runs dry and is faded out under its silence
    for _ in range(3):
        stream.run_block(indata)
    assert np.allclose(monitor.run_block()[:, 0], 0.5 * after_gap, atol=1e-6)  # the voice comes back faded in
    manager.stop_engine()


@pytest.mark.parametrize("block", [128, 256, 512, 1024, 2048])
def test_hear_myself_keeps_every_block_at_large_buffers(fake_sd, block):
    """The headphone ring dropped to the newest audio once more than 1536 samples were queued. A profile may set a
    1024 or 2048-sample buffer, and two unsynced streams are often a block apart: every such moment threw a whole block
    of the voice away. With a block of jitter (two main blocks, then two headphone blocks) nothing may be lost."""
    manager, stream, _ = started_engine(
        fake_sd, hear_myself=True, monitor_volume=1.0, bypass_effects=True, block_size=block
    )
    monitor = fake_sd.streams[-1]
    step = 1e-5
    pos = [0]

    def main_block():
        values = (np.arange(pos[0] + 1, pos[0] + block + 1) * step).astype(np.float32)
        pos[0] += block
        stream.run_block(np.stack([values, values], axis=1))

    heard = []
    for i in range(40):
        main_block()
        if i % 4 == 1:
            main_block()  # the main stream runs one block ahead of the headphones for a moment ...
        heard.append(monitor.run_block()[:, 0])
        if i % 4 == 2:
            heard.append(monitor.run_block()[:, 0])  # ... and the headphones catch up: as many blocks out as in
    got = np.round(np.concatenate(heard).astype(np.float64) / step)
    live = np.flatnonzero(got > 0)
    tail = got[live[0] + block :]  # past the monitor's first block, which fades in
    assert tail.size > 20 * block and np.all(tail > 0), "the headphones ran dry"
    assert np.all(np.diff(tail) == 1), "a piece of the voice was skipped"
    manager.stop_engine()


@pytest.mark.parametrize("new_block", [128, 512, 1024, 2048])
def test_hear_myself_switched_on_after_a_buffer_change_keeps_the_running_streams_size(fake_sd, new_block):
    """A buffer size picked while the engine runs applies at the next start, but Hear Myself switched on meanwhile
    opened the headphones with it: reading 2048 samples from a ring fed 256 at a time (and kept to 1536 queued), every
    read ran dry and the player heard their voice chopped to pieces. A profile's sample rate did the same to the
    pitch. The headphones now open like the running main stream."""
    manager, stream, _ = started_engine(fake_sd, monitor_volume=1.0, bypass_effects=True, block_size=256)
    manager.config.block_size = new_block       # picked on the Devices page while running
    manager.config.sample_rate = 44100          # or a profile loaded while running
    manager.config.hear_myself = True
    assert manager.start_monitor(HEADPHONES)
    monitor = fake_sd.streams[-1]
    assert monitor.kind == "output"
    assert monitor.kwargs["blocksize"] == 256 and monitor.kwargs["samplerate"] == 48000

    step = 1e-5
    pos = [0]
    heard = []
    for _ in range(60):
        values = (np.arange(pos[0] + 1, pos[0] + 257) * step).astype(np.float32)
        pos[0] += 256
        stream.run_block(np.stack([values, values], axis=1))
        heard.append(monitor.run_block()[:, 0])
    got = np.round(np.concatenate(heard).astype(np.float64) / step)
    live = np.flatnonzero(got > 0)
    tail = got[live[0] + 256 :]  # past the first block, which fades in
    assert tail.size > 50 * 256 and np.all(tail > 0), "the headphones ran dry"
    assert np.all(np.diff(tail) == 1), "a piece of the voice was skipped"
    manager.stop_engine()
    # the next start takes the new settings, for both streams
    manager.config.sample_rate = 48000
    assert manager.start_engine(MIC, CABLE_IN, HEADPHONES)
    assert fake_sd.streams[-2].kwargs["blocksize"] == new_block and fake_sd.streams[-1].kwargs["blocksize"] == new_block
    manager.stop_engine()


@pytest.mark.parametrize("seed", SEEDS)
def test_hear_myself_drift_jump_is_crossfaded(fake_sd, seed):
    """When the headphones' clock runs slower than the mic's, the ring jumps ~20 ms ahead each time too much is queued.
    The jump landed mid-waveform: a click in the player's ears every few minutes of drift (every few seconds here).
    It is now crossfaded from what would have come next, so the waveform never steps."""
    rng = np.random.default_rng(seed)
    block = int(rng.choice([128, 256, 512]))
    manager, stream, _ = started_engine(
        fake_sd, hear_myself=True, monitor_volume=1.0, bypass_effects=True, block_size=block
    )
    monitor = fake_sd.streams[-1]
    f = float(rng.uniform(150, 400))
    pos = [0]

    def main_block():
        t = (np.arange(pos[0], pos[0] + block) / 48000.0).astype(np.float64)
        values = (0.5 * np.sin(2 * np.pi * f * t)).astype(np.float32)
        pos[0] += block
        stream.run_block(np.stack([values, values], axis=1))

    heard, jumps = [], 0
    extra_every = int(rng.integers(3, 6))
    for i in range(240):
        main_block()
        if i % extra_every == 0:
            main_block()  # the mic's clock is faster: an extra block now and then
        jumps += manager.monitor_ring.available_read() > manager.monitor_ring._max_lag
        heard.append(monitor.run_block()[:, 0].copy())
    got = np.concatenate(heard).astype(np.float64)
    live = np.flatnonzero(np.abs(got) > 0)
    got = got[live[0] + block :]  # past the monitor's fade-in
    natural = 2 * np.pi * f / 48000.0 * 0.5  # the largest step of the sine itself
    assert jumps >= 3
    assert np.abs(np.diff(got)).max() < natural + 0.03, np.abs(np.diff(got)).max()
    manager.stop_engine()


def test_hear_myself_volume_changes_are_ramped(fake_sd):
    """The headphones got the new volume from one block to the next: dragging the slider was a zipper of small steps,
    and a big jump a click. A change now ramps across one block."""
    manager, stream, _ = started_engine(fake_sd, hear_myself=True, monitor_volume=0.8, bypass_effects=True)
    dc = np.full(256, 0.5, np.float32)
    indata = np.stack([dc, dc], axis=1)
    ring = manager.monitor_ring

    def last_written():
        end = ring._write_pos
        return np.array([ring._buf[i & ring.mask] for i in range(end - 256, end)], np.float32)

    for _ in range(3):
        stream.run_block(indata)
    assert np.allclose(last_written(), 0.4)
    manager.config.monitor_volume = 0.2
    stream.run_block(indata)
    steps = np.arange(1, 257, dtype=np.float32) / 256
    assert np.allclose(last_written(), 0.5 * (0.8 - 0.6 * steps), atol=1e-6)  # from 0.8 to 0.2 across the block
    stream.run_block(indata)
    assert np.allclose(last_written(), 0.1)
    manager.config.hear_myself = False
    manager.config.monitor_volume = 1.0  # changed while off: switched on, it starts there (the monitor fades in anyway)
    stream.run_block(indata)
    manager.config.hear_myself = True
    stream.run_block(indata)
    assert np.allclose(last_written(), 0.5)
    manager.stop_engine()


def test_monitor_never_on_the_cable(fake_sd):
    manager, _, _ = started_engine(fake_sd)
    assert manager.start_monitor(CABLE_IN) is False and manager.monitor_stream is None
    assert manager.start_monitor(None) is False
    manager.stop_engine()
    assert manager.start_monitor(HEADPHONES) is False  # not running


def test_stalls_and_xruns_are_counted(fake_sd, monkeypatch):
    manager, stream, _ = started_engine(fake_sd)
    clock = iter(np.cumsum([0.0053] * 5 + [0.2] + [0.0053] * 5))
    monkeypatch.setattr(eng.time, "perf_counter", lambda: float(next(clock, 999.0)))
    for _ in range(10):
        stream.run_block(np.zeros((256, 2), np.float32))
    stream.run_block(np.zeros((256, 2), np.float32), status=1)
    t = manager.read_telemetry()
    assert t["stalls"] >= 1 and t["xruns"] == 1
    monkeypatch.undo()
    manager.stop_engine()


def test_stream_open_failure_is_reported(fake_sd):
    fake_sd.fail_open = "Invalid device"
    statuses = []
    manager = eng.AudioEngineManager(eng.AppConfig(), on_status=statuses.append)
    assert manager.start_engine(MIC, CABLE_IN, None) is False
    assert manager.last_error == "Invalid device" and "Invalid device" in statuses[-1] and not manager.is_running


@pytest.mark.parametrize("seed", SEEDS)
def test_restart_cycles_leave_nothing_open(fake_sd, seed):
    manager = eng.AudioEngineManager(eng.AppConfig(hear_myself=bool(seed % 2)))
    for _ in range(5):
        assert manager.start_engine(MIC, CABLE_IN, HEADPHONES)
    manager.stop_engine()
    assert all(s.closed for s in fake_sd.streams)


def test_ai_model_only_loads_when_the_ai_voice_is_on(fake_sd, onnx_models):
    manager = eng.AudioEngineManager(eng.AppConfig(onnx_model_path=str(onnx_models["rvc_okada"]), enable_onnx=False))
    assert manager.start_engine(MIC, CABLE_IN, None)
    assert not manager.dsp.onnx_streamer.active and manager.onnx_message == ""
    assert manager.read_telemetry()["ai_delay_ms"] == 0.0
    manager.config.enable_onnx = True
    assert manager.start_engine(MIC, CABLE_IN, None)
    assert manager.dsp.onnx_streamer.active and manager.onnx_message.startswith("RVC Loaded")
    # the round trip on the Live page includes the AI voice's buffering (one chunk + the pre-roll) and conversion
    manager.dsp.onnx_streamer.convert_ms = 42.0
    preroll_ms = manager.dsp.onnx_streamer._out_ring.preroll / 48.0
    assert 60.0 <= preroll_ms <= 160.0
    assert manager.read_telemetry()["ai_delay_ms"] == pytest.approx(180.0 + preroll_ms + 42.0)
    manager.config.enable_onnx = False  # switched back to the presets: no AI delay in the estimate
    assert manager.read_telemetry()["ai_delay_ms"] == 0.0
    manager.config.enable_onnx = True
    manager.config.onnx_model_path = str(onnx_models["rvc_no_hubert"])
    assert manager.start_engine(MIC, CABLE_IN, None)
    assert not manager.dsp.onnx_streamer.active and manager.onnx_message.startswith("NEED_HUBERT")
    out = fake_sd.streams[-1].run_block(np.stack([tone(256)] * 2, axis=1))
    assert not out.any()  # AI voice on without a model: silence, never the raw microphone
    manager.stop_engine()



def test_a_start_that_fails_keeps_the_ai_model_for_the_next_try(fake_sd, onnx_models, monkeypatch):
    """The streams did not open (the headset is still reconnecting, another program holds the device): the AI model was
    thrown away with them, and every try loaded it again, seconds with a real one."""
    loads = []
    real_load = eng.ONNXVoiceStreamer.load_model

    def counting_load(self, path):
        loads.append(path)
        return real_load(self, path)

    monkeypatch.setattr(eng.ONNXVoiceStreamer, "load_model", counting_load)
    okada = str(onnx_models["rvc_okada"])
    manager = eng.AudioEngineManager(eng.AppConfig(onnx_model_path=okada, enable_onnx=True))
    fake_sd.fail_open = "Device unavailable"
    for _ in range(3):  # the first start loads it, the ones after it do not
        assert not manager.start_engine(MIC, CABLE_IN, None) and "Device unavailable" in manager.last_error
        assert loads == [okada] and not manager.is_running
    fake_sd.fail_open = ""
    streamer = manager.dsp.onnx_streamer
    assert manager.start_engine(MIC, CABLE_IN, None)
    assert loads == [okada] and manager.dsp.onnx_streamer is streamer and streamer.active
    assert streamer._worker_thread is not None and streamer._worker_thread.is_alive()
    fake_sd.fail_open = "Device unavailable"  # a device switch while it runs
    assert not manager.start_engine(MIC, SPEAKERS, None)
    assert loads == [okada] and streamer.active
    manager.config.enable_onnx = False  # switched off meanwhile: nothing left to keep it for
    assert not manager.start_engine(MIC, CABLE_IN, None)
    assert not streamer.active and streamer.session is None
    manager.stop_engine()


def test_restart_with_the_ai_voice_on_keeps_its_model_loaded(fake_sd, onnx_models, monkeypatch):
    """A device switch restarts the streams. With the AI voice on, the restart loaded the model all over again: seconds
    of silence (HuBERT alone is ~360 MB) on every switch, and twice the load when the AI voice was switched on while
    stopped and then started. The loaded model now carries over; a different model, the AI voice off, or Stop still
    load (or free) it as before."""
    loads = []
    real_load = eng.ONNXVoiceStreamer.load_model

    def counting_load(self, path):
        loads.append(path)
        return real_load(self, path)

    monkeypatch.setattr(eng.ONNXVoiceStreamer, "load_model", counting_load)
    okada = str(onnx_models["rvc_okada"])
    manager = eng.AudioEngineManager(eng.AppConfig(onnx_model_path=okada, enable_onnx=False))
    # switched on while stopped (the bridge loads it then), then Start: one load, not two
    ok, _msg = manager.dsp.onnx_streamer.load_model(okada)
    assert ok
    manager.config.enable_onnx = True
    streamer = manager.dsp.onnx_streamer
    assert manager.start_engine(MIC, CABLE_IN, None)
    assert loads == [okada] and manager.dsp.onnx_streamer is streamer and streamer.active
    assert manager.onnx_message.startswith("RVC Loaded")
    worker = streamer._worker_thread
    assert worker is not None and worker.is_alive()

    # a device switch while it runs: no load, a fresh worker and fresh rings for the new stream, and the voice converts
    stream = fake_sd.streams[-1]
    for _ in range(40):
        stream.run_block(np.stack([tone(256)] * 2, axis=1))
    assert manager.start_engine(MIC, SPEAKERS, None)
    assert loads == [okada] and manager.dsp.onnx_streamer is streamer and streamer.active
    assert manager.onnx_message.startswith("RVC Loaded")
    assert not worker.is_alive() and streamer._worker_thread is not None and streamer._worker_thread.is_alive()
    assert streamer._in_ring.available_read() == 0 and streamer._out_ring.available_read() == 0
    stream = fake_sd.streams[-1]
    heard = []
    t = np.arange(256) / 48000.0
    deadline = time.perf_counter() + 10.0
    while time.perf_counter() < deadline:
        block = (0.4 * (((150.0 * (t + len(heard) * 256 / 48000.0)) % 1.0) - 0.5)).astype(np.float32)  # a 150 Hz voice
        heard.append(stream.run_block(np.stack([block] * 2, axis=1)).copy())
        if len(heard) > 60 and np.abs(np.concatenate(heard[-20:])).max() > 1e-4:
            break
        time.sleep(256 / 48000.0)
    assert np.abs(np.concatenate(heard[-20:])).max() > 1e-4, "the AI voice never came back after the device switch"

    # another model is loaded, not the old one kept
    manager.config.onnx_model_path = str(onnx_models["rvc_no_hubert"])
    assert manager.start_engine(MIC, CABLE_IN, None)
    assert loads[-1] == str(onnx_models["rvc_no_hubert"]) and not manager.dsp.onnx_streamer.active
    assert not streamer.active and streamer.session is None  # the old one was freed

    # the AI voice off: a restart frees the model instead of keeping it
    manager.config.onnx_model_path = okada
    assert manager.start_engine(MIC, CABLE_IN, None)
    assert manager.dsp.onnx_streamer.active
    loaded = manager.dsp.onnx_streamer
    manager.config.enable_onnx = False
    n = len(loads)
    assert manager.start_engine(MIC, CABLE_IN, None)
    assert len(loads) == n and not loaded.active and not manager.dsp.onnx_streamer.active

    # Stop frees it, so the next start loads it again
    manager.config.enable_onnx = True
    assert manager.start_engine(MIC, CABLE_IN, None)
    loaded = manager.dsp.onnx_streamer
    manager.stop_engine()
    assert not loaded.active and loaded.session is None and loaded._worker_thread is None
    n = len(loads)
    assert manager.start_engine(MIC, CABLE_IN, None)
    assert len(loads) == n + 1 and manager.dsp.onnx_streamer.active
    manager.stop_engine()



def test_telemetry_counts_the_pitch_shifters_own_delay(fake_sd):
    """The round trip on the Live page counted the buffers, the DSP time and the driver: ~17 ms for every preset. A
    pitched preset's voice runs another 15-20 ms behind (the shifter's read head sweeps 5-30 ms back), so the readout
    was half the real delay. The telemetry now reports that delay, averaged; 0 when no shift goes out."""
    manager, stream, _ = started_engine(fake_sd)
    n = 256
    t = np.arange(48000 * 3) / 48000.0
    voice = (0.2 * np.sign(np.sin(2 * np.pi * 140.0 * t)) + 0.05 * np.sin(2 * np.pi * 420.0 * t)).astype(np.float32)

    def run(seconds):
        delays, reported = [], []
        for i in range(int(seconds * 48000) // n):
            block = voice[(i * n) % (len(voice) - n):][:n]
            stream.run_block(np.stack([block] * 2, axis=1))
            delays.append(manager.dsp.human_shifter.delay_a / 48.0)
            if i % 6 == 0:  # the bridge reads ~30 times a second
                reported.append(manager.read_telemetry()["fx_delay_ms"])
        return np.array(delays), np.array(reported)

    for name, pitch in (("Deep Shadow (Omen)", -4.2), ("Female Natural (Clear)", 5.5)):
        manager.config.current_params = eng.preset_parameters(name)
        manager.dsp.update_parameters(manager.config.current_params)
        assert manager.config.current_params.pitch_semitones == pitch
        delays, reported = run(3.0)
        true_mean = float(delays[len(delays) // 3 :].mean())
        assert 8.0 < true_mean < 30.0
        settled = reported[len(reported) // 3 :]
        assert abs(float(settled.mean()) - true_mean) < 3.0, (name, settled.mean(), true_mean)
        assert settled.min() > 4.0 and settled.max() < 32.0

    manager.config.current_params = eng.preset_parameters("Tactical Comms (Radio)")  # pitch 0: no shift goes out
    manager.dsp.update_parameters(manager.config.current_params)
    _, reported = run(0.5)
    assert reported[-1] == 0.0

    manager.config.current_params = eng.preset_parameters("Deep Shadow (Omen)")
    manager.dsp.update_parameters(manager.config.current_params)
    _, reported = run(1.0)
    assert reported[-1] > 4.0
    manager.config.bypass_effects = True  # the dry voice goes out
    _, reported = run(0.2)
    assert reported[-1] == 0.0
    manager.config.bypass_effects = False
    manager.config.enable_onnx = True  # the AI voice goes out (its delay is reported apart)
    assert manager.read_telemetry()["fx_delay_ms"] == 0.0
    manager.config.enable_onnx = False
    manager.stop_engine()
    assert manager.read_telemetry()["fx_delay_ms"] == 0.0


def test_switching_ai_models_while_it_plays_keeps_the_voice_until_the_new_one_is_ready(fake_sd, onnx_models, monkeypatch):
    """Picking another AI model while the AI voice played unloaded the current one first: silence for the whole load
    (seconds), and a model that then failed left no AI voice at all. The new one now loads beside the playing one and
    takes over once ready; one that fails changes nothing."""
    okada, webui = str(onnx_models["rvc_okada"]), str(onnx_models["rvc_webui"])
    manager = eng.AudioEngineManager(eng.AppConfig(onnx_model_path=okada, enable_onnx=True))
    assert manager.start_engine(MIC, CABLE_IN, None)
    stream = fake_sd.streams[-1]
    old = manager.dsp.onnx_streamer
    t = np.arange(256) / 48000.0
    blocks = [0]

    def run_block():
        block = (0.4 * (((150.0 * (t + blocks[0] * 256 / 48000.0)) % 1.0) - 0.5)).astype(np.float32)
        blocks[0] += 1
        return stream.run_block(np.stack([block] * 2, axis=1))[:, 0].copy()

    during = []
    real_load = eng.ONNXVoiceStreamer.load_model

    def load_while_playing(self, path):
        for _ in range(5):  # the callback keeps running on the current model while the new one loads
            during.append(manager.dsp.onnx_streamer is old and old.active)
            run_block()
        return real_load(self, path)

    monkeypatch.setattr(eng.ONNXVoiceStreamer, "load_model", load_while_playing)
    ok, msg = manager.load_ai_model(webui)
    assert ok and msg.startswith("RVC Loaded")
    assert during and all(during)
    new = manager.dsp.onnx_streamer
    assert new is not old and new.active and new.loaded_path == webui
    assert not old.active and old.session is None and old._worker_thread is None  # the old one's memory is freed
    params = manager.config.current_params  # the callback sets the pitch every block: the new one starts with it
    assert new.current_pitch_semitones == params.pitch_semitones
    assert new.current_formant_semitones == params.formant_semitones
    heard = []
    deadline = time.perf_counter() + 10.0
    while time.perf_counter() < deadline:
        heard.append(run_block())
        if len(heard) > 60 and np.abs(np.concatenate(heard[-20:])).max() > 1e-4:
            break
        time.sleep(256 / 48000.0)
    assert np.abs(np.concatenate(heard[-20:])).max() > 1e-4, "the new model never took over"

    # a model that fails to load changes nothing: the playing one goes on
    ok, msg = manager.load_ai_model(str(onnx_models["rvc_no_hubert"]))
    assert not ok and msg.startswith("NEED_HUBERT")
    assert manager.dsp.onnx_streamer is new and new.active and new.loaded_path == webui

    # nothing playing it (the AI voice off): loaded in place, as before
    manager.config.enable_onnx = False
    ok, _msg = manager.load_ai_model(okada)
    assert ok and manager.dsp.onnx_streamer is new and new.loaded_path == okada
    manager.stop_engine()


def test_switching_ai_models_fades_the_old_voice_out_instead_of_cutting_it(fake_sd, onnx_models):
    """The new model was swapped in from the loading thread between two blocks: the AI voice stopped mid-waveform
    (the new model starts from silence), a click. The callback now takes it over at the end of a block of the old
    model, which fades out to silence over that block."""
    okada, webui = str(onnx_models["rvc_okada"]), str(onnx_models["rvc_webui"])
    manager = eng.AudioEngineManager(eng.AppConfig(onnx_model_path=okada, enable_onnx=True))
    assert manager.start_engine(MIC, CABLE_IN, None)
    stream = fake_sd.streams[-1]
    old = manager.dsp.onnx_streamer
    t = np.arange(256) / 48000.0
    blocks = [0]

    def run_block():
        block = (0.4 * (((150.0 * (t + blocks[0] * 256 / 48000.0)) % 1.0) - 0.5)).astype(np.float32)
        blocks[0] += 1
        return stream.run_block(np.stack([block] * 2, axis=1))[:, 0].copy()

    new = eng.ONNXVoiceStreamer(48000)
    assert new.load_model(webui)[0]  # before the blocks run: no block for 0.25 s counts as a pause and drops the voice
    heard = []
    deadline = time.perf_counter() + 10.0
    while time.perf_counter() < deadline:  # until the AI voice plays at full level
        heard.append(run_block())
        if len(heard) > 80 and np.abs(heard[-1]).max() > 0.05:
            break
        time.sleep(256 / 48000.0)
    last = heard[-1]
    assert np.abs(last).max() > 0.05, "the AI voice never played"

    manager.dsp.switch_ai_streamer(new)
    assert manager.dsp.onnx_streamer is old  # nothing changes until the callback takes it
    swap = run_block()
    assert manager.dsp.onnx_streamer is new and manager.dsp._next_streamer is None
    assert abs(float(swap[0]) - float(last[-1])) < 0.1  # the old voice carries on into the block ...
    assert abs(float(swap[-1])) < 0.03  # ... and fades out over it: no step into the new model's silent start
    after = run_block()
    assert abs(float(after[0]) - float(swap[-1])) < 0.01 and np.abs(after).max() < 0.03
    old.unload()

    # through load_ai_model, with the callback running on another thread: it takes the model over at a block edge
    stop = threading.Event()
    out = []

    def callback_thread():
        while not stop.is_set():
            out.append(run_block())
            time.sleep(256 / 48000.0)

    runner = threading.Thread(target=callback_thread)
    runner.start()
    try:
        ok, _msg = manager.load_ai_model(okada)
    finally:
        stop.set()
        runner.join()
    assert ok and manager.dsp.onnx_streamer is not new and manager.dsp.onnx_streamer.loaded_path == okada
    assert not new.active and manager.dsp._next_streamer is None
    manager.stop_engine()


# ------------------------------------------------------------------------------------------------ audio path test
def mic_take(level):
    return tone(96000, 300, amp=level)


@pytest.mark.parametrize("seed", SEEDS)
def test_audio_path_test(fake_sd, seed):
    rng = np.random.default_rng(seed)
    delay = int(rng.integers(100, 4000))
    fake_sd.rec_result = mic_take(float(rng.uniform(0.05, 0.5)))
    fake_sd.playrec_fn = lambda sent: np.concatenate([np.zeros(delay, np.float32), sent])[: len(sent)] * 0.9
    params = eng.preset_parameters(list(eng.TACTICAL_PRESETS)[seed % 8])
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, params)
    assert passed, lines
    assert [l.split("]")[0] + "]" for l in lines] == ["[PASS]", "[PASS]", "[PASS]"]
    ms = float(lines[2].split("about ")[1].split(" ms")[0])
    assert abs(ms - delay / 48) < 2


CABLES = {
    "CABLE Input (VB-Audio Virtual Cable)": "CABLE Output (VB-Audio Virtual Cable)",
    "CABLE In 16ch (VB-Audio Virtual Cable)": "CABLE Output (VB-Audio Virtual Cable)",
    "CABLE-A Input (VB-Audio Cable A)": "CABLE-A Output (VB-Audio Cable A)",
    "CABLE-B Input (VB-Audio Cable B)": "CABLE-B Output (VB-Audio Cable B)",
    "Hi-Fi Cable Input (VB-Audio Hi-Fi Cable)": "Hi-Fi Cable Output (VB-Audio Hi-Fi Cable)",
    "To the game (VB-Audio Virtual Cable)": "CABLE Output (VB-Audio Virtual Cable)",  # renamed in Windows
}


@pytest.mark.parametrize("seed", SEEDS)
def test_the_path_test_listens_to_the_other_end_of_the_same_cable(fake_sd, seed):
    """Every cable of VB-Audio's was listened to on "CABLE Output": with VB-CABLE A+B the test failed on a setup that
    worked, and with both installed it recorded the wrong one."""
    rng = np.random.default_rng(seed)
    name = list(CABLES)[seed % len(CABLES)]
    ends = sorted(set(CABLES.values()))
    rng.shuffle(ends)
    fake_sd.devices[CABLE_IN]["name"] = name
    fake_sd.devices[CABLE_OUT]["name"] = "Stereo Mix (Realtek Audio)"
    first = len(fake_sd.devices)
    fake_sd.devices += [{"name": end, "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0} for end in ends]
    heard = []

    def playrec(data, device=None, **kwargs):
        heard.append(fake_sd.devices[device[0]]["name"])
        return np.asarray(data)[:, :1] * 0.9

    fake_sd.playrec = playrec
    fake_sd.rec_result = mic_take(0.3)
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, eng.VoiceParameters())
    assert passed and heard == [CABLES[name]], lines
    assert f"reached '{CABLES[name].split(' (')[0]}'" in lines[-1]
    fake_sd.devices[first + ends.index(CABLES[name])]["max_input_channels"] = 0  # that end switched off in Windows
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, eng.VoiceParameters())
    assert not passed and "could not find" in lines[-1] and name in lines[-1] and len(heard) == 1  # and no other in its place


def test_the_path_test_does_not_call_voicemeeter_a_mistake(fake_sd):
    fake_sd.devices[CABLE_IN]["name"] = "VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)"
    fake_sd.rec_result = mic_take(0.3)
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, eng.VoiceParameters())
    assert passed and lines[-1].startswith("[SKIP]") and "VoiceMeeter output" in lines[-1] and "not VB-CABLE" not in lines[-1]


@pytest.mark.parametrize("seed", SEEDS)
def test_any_virtual_cable_is_found_as_the_output(seed):
    """With only CABLE-A or VoiceMeeter installed the output was the speakers."""
    rng = np.random.default_rng(seed)
    order = ["CABLE Input (VB-Audio Virtual Cable)", "Hi-Fi Cable Input (VB-Audio Hi-Fi Cable)",
             "VoiceMeeter Input (VB-Audio VoiceMeeter VAIO)"]
    outputs = ["Speakers (Realtek Audio)", "Headphones (USB)", "Speakers (Virtual Desktop Audio)"] + order[seed % 4:]
    rng.shuffle(outputs)
    entries = [(i, f"{name} [Windows WASAPI]") for i, name in enumerate(outputs)]
    speakers = outputs.index("Speakers (Realtek Audio)")
    _, out, mon = eng.pick_device_targets(eng.AppConfig(), [(9, "Mic")], entries, 9, speakers)
    assert out == (outputs.index(order[seed % 4]) if seed % 4 < 3 else 0) and (mon == speakers or out == speakers)
    entries.append((9, "To the game (VB-Audio Virtual Cable) [Windows WASAPI]"))  # renamed in Windows
    _, out, mon = eng.pick_device_targets(eng.AppConfig(), [(9, "Mic")], entries, 9, speakers)
    assert out == (outputs.index(order[seed % 4]) if seed % 4 < 2 else len(outputs)) and mon == speakers


def test_the_path_test_times_the_dsp_as_the_engine_runs_it(fake_sd, monkeypatch):
    """Before the first Start other threads could keep the GIL for 5 ms at a time, and an ordinary thread also waits for
    a game on its CPU: the path test measured those, not the DSP, and announced crackling on a PC with none."""
    import contextlib
    import sys

    intervals, boosted = [], []
    process, priority = eng.RealTimeDSPChain.process_block, eng.audio_thread_priority

    @contextlib.contextmanager
    def watched_priority():
        with priority() as ok:
            assert ok is (sys.platform == "win32")
            boosted.append(True)
            yield ok
            boosted.pop()

    def watched(dsp, block):
        intervals.append(sys.getswitchinterval())
        assert boosted, "timed on an ordinary thread, which a game on the same CPU holds up"
        return process(dsp, block)

    monkeypatch.setattr(eng, "audio_thread_priority", watched_priority)

    monkeypatch.setattr(eng.RealTimeDSPChain, "process_block", watched)
    fake_sd.rec_result = (0.2 * np.sin(2 * np.pi * 300 * np.arange(96000) / 48000)).astype(np.float32)
    before = sys.getswitchinterval()
    try:
        sys.setswitchinterval(0.005)  # CPython's default
        eng.run_audio_path_test(MIC, SPEAKERS, eng.VoiceParameters())
    finally:
        sys.setswitchinterval(before)
    assert len(intervals) in (375, 750, 1125) and not boosted and max(intervals) <= eng.AUDIO_SWITCH_INTERVAL_S + 1e-9


def test_one_busy_moment_does_not_fail_the_path_test(fake_sd, monkeypatch):
    """The timing takes a tenth of a second. A virus scan or a game loading just then, and the test announced crackling
    and advised a larger buffer. A PC that is too slow every time still fails."""
    process, blocks, slow = eng.RealTimeDSPChain.process_block, [], []

    def timed(dsp, block):
        blocks.append(1)
        if any(at <= len(blocks) < at + 8 for at in slow):  # 8 blocks of 375: more than the 1% that may be late
            time.sleep(0.02)  # (four times the 5.3 ms of a block)
        return process(dsp, block)

    monkeypatch.setattr(eng.RealTimeDSPChain, "process_block", timed)
    monkeypatch.setattr(eng.time, "sleep", lambda s, real=time.sleep: real(min(s, 0.02)))  # (no half a second in between)
    fake_sd.rec_result = mic_take(0.3)
    fake_sd.playrec_fn = lambda sent: sent * 0.9
    for i in range(ITERATIONS):
        blocks.clear()
        slow[:] = [1 + 17 * i % 360] if i % 2 else [1 + 17 * i % 360, 376 + 19 * i % 360]  # busy once, or twice
        passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, eng.VoiceParameters())
        assert passed and lines[1].startswith("[PASS] DSP"), lines
    blocks.clear()
    slow[:] = [10, 385, 760]
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, eng.VoiceParameters())
    assert not passed and "over the 5.33 ms budget" in lines[1] and len(blocks) == 1125, lines


def test_audio_path_test_failures(fake_sd):
    fake_sd.rec_result = np.zeros(96000, np.float32)  # dead mic
    fake_sd.playrec_fn = lambda sent: np.zeros_like(sent)  # cable delivers nothing
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, eng.VoiceParameters())
    assert not passed and lines[0].startswith("[FAIL] Mic") and lines[-1].startswith("[FAIL] Cable: nothing arrived")
    fake_sd.rec_result = mic_take(0.3)
    passed, lines = eng.run_audio_path_test(MIC, SPEAKERS, eng.VoiceParameters())
    assert passed and lines[-1].startswith("[SKIP]")  # not VB-CABLE: the game-side check cannot run
    fake_sd.playrec_fn = lambda sent: (0.5 * np.sign(np.sin(2 * np.pi * 333 * np.arange(len(sent)) / 48000))).astype(np.float32)
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, eng.VoiceParameters())
    assert not passed and "distorted" in lines[-1]
    right_only = np.stack([np.zeros(96000, np.float32), mic_take(0.3)], axis=1)  # headset talking on the right
    fake_sd.rec_result = right_only
    passed, lines = eng.run_audio_path_test(MIC, SPEAKERS, eng.VoiceParameters())
    assert passed and lines[0].startswith("[PASS] Mic"), lines
    fake_sd.devices[CABLE_OUT]["max_input_channels"] = 0
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, eng.VoiceParameters())
    assert not passed and "could not find" in lines[-1]


@pytest.mark.parametrize("stuck, stage", [(1, "Mic"), (2, "Cable")])
@pytest.mark.parametrize("lets_go", [True, False])
def test_a_device_that_delivers_no_sound_does_not_hold_the_path_test_forever(fake_sd, monkeypatch, stuck, stage, lets_go):
    """The streams open and are never called back (a headset between two devices, a driver just updated). sounddevice
    waits for the last sample without a time limit: the test never ended, and Start only said to wait for it."""
    takes, waited, stopped = [], [], []

    def start(real):
        def run(*args, **kwargs):
            takes.append(threading.Event())
            fake_sd._last_callback = SimpleNamespace(event=takes[-1])
            if len(takes) != stuck:
                takes[-1].set()
            return real(*args, **kwargs)
        return run

    def stop():
        stopped.append(len(takes))
        if not lets_go:
            threading.Event().wait(30)

    monkeypatch.setattr(eng, "PATH_TEST_GRACE_S", -1.4, raising=False)
    monkeypatch.setattr(fake_sd, "rec", start(fake_sd.rec))
    monkeypatch.setattr(fake_sd, "playrec", start(fake_sd.playrec))
    monkeypatch.setattr(fake_sd, "wait", lambda: waited.append(takes[-1].wait()))
    monkeypatch.setattr(fake_sd, "stop", stop, raising=False)
    fake_sd.rec_result = mic_take(0.3)
    result = []
    test = threading.Thread(target=lambda: result.append(
        eng.run_audio_path_test(MIC, CABLE_IN, eng.VoiceParameters())), daemon=True)
    test.start()
    test.join(20)
    assert result, "the test still waits for the device"
    passed, lines = result[0]
    assert not passed and lines[-1].startswith(f"[FAIL] {stage}: it opened, but") and len(lines) == (1 if stuck == 1 else 3)
    assert stopped == [stuck] and len(waited) == stuck - 1  # the stream is given back; the good take was waited for


@pytest.mark.parametrize("bypass", [True, False])
def test_the_voice_fades_in_at_the_start_and_out_at_the_stop(fake_sd, bypass):
    """Start, Stop and every change of the microphone or the cable cut the voice in and off mid-wave: a click for the
    whole team."""
    engine = eng.AudioEngineManager(eng.AppConfig(bypass_effects=bypass))
    engine.config.current_params.gate_threshold_db = -90.0
    voice = tone(256 * 4000, f=187.5, amp=0.4)  # 256 samples a wave: every block edge is at the same point of it
    voice = np.roll(voice, 64)  # ... its peak
    heard, stop = [], threading.Event()

    def run(stream):
        for k in range(4000):
            block = np.repeat(voice[k * 256 : (k + 1) * 256, None], 2, axis=1)
            with stream.calling_back:  # (no stop between the look and the block)
                if stop.is_set() or stream.closed or not stream.started:
                    break
                heard.append(stream.run_block(block)[:, 0].copy())
            time.sleep(0.002)

    try:
        assert engine.start_engine(MIC, CABLE_IN, None)
        first = threading.Thread(target=run, args=(fake_sd.streams[-1],), daemon=True)
        first.start()
        time.sleep(0.3)
        t0 = time.perf_counter()
        assert engine.start_engine(HEADSET_MIC, CABLE_IN, None)  # another microphone picked
        assert time.perf_counter() - t0 < 1.0
        first.join(5)
        out = np.concatenate(heard)
        assert np.abs(out).max() > 0.1  # it was talking
        steady = np.abs(np.diff(out[len(out) // 2 : len(out) // 2 + 4096])).max()
        edges = np.concatenate([[0.0], out, [0.0]])  # silence before the start and after the stop
        assert np.abs(np.diff(edges)).max() < 1.5 * steady + 1e-3
        assert not np.any(heard[-1])  # the last blocks are silent, though the player goes on talking
        # muted, or with a device that no longer calls back, a stop waits for nothing
        engine._last_cb_t0 = time.perf_counter() - 5.0
        t0 = time.perf_counter()
        engine.stop_engine()
        assert time.perf_counter() - t0 < 0.1 and not engine._closing
    finally:
        stop.set()
        engine.stop_engine()


def spoken_take(peak, n=96000, sr=48000):
    """Syllables of a voice-like pulse train (120 pulses a second, a decaying burst each, 250 ms on and 100 ms off),
    scaled to ``peak``: its blocks sit 12-16 dB under its peaks, as speech does (a steady tone sits 3 dB under)."""
    pulse = np.exp(-np.arange(400) / 40.0) * np.sin(2 * np.pi * 900 * np.arange(400) / sr)
    voice = np.tile(pulse, n // 400 + 1)[:n] * ((np.arange(n) % int(0.35 * sr)) < int(0.25 * sr))
    return (voice / np.abs(voice).max() * peak).astype(np.float32)


@pytest.mark.parametrize("seed", SEEDS)
def test_audio_path_test_fails_when_the_noise_gate_cuts_the_voice(fake_sd, seed):
    """A quiet microphone passed the mic check (its peaks above -50 dBFS) while every preset's noise gate stayed shut on
    every word: the game heard digital silence and the test said PASS at all three steps."""
    rng = np.random.default_rng(seed)
    params = eng.preset_parameters(list(eng.TACTICAL_PRESETS)[seed % 8])
    fake_sd.playrec_fn = lambda sent: sent * 0.9
    fake_sd.rec_result = spoken_take(10 ** (float(rng.uniform(-48.0, -45.0)) / 20))
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, params)
    assert not passed and lines[0].startswith("[PASS] Mic"), lines  # loud enough for the mic check ...
    assert lines[1].startswith("[FAIL] DSP: Nothing you said got through the noise gate"), lines  # ... not the gate
    assert f"the gate opens at {params.gate_threshold_db:.0f} dB" in lines[1] and "Voice page" in lines[1]
    assert lines[2].startswith("[PASS] Cable")  # the cable itself is fine
    # the same take louder (a normal microphone) passes, and a lower threshold lets the quiet one through too
    fake_sd.rec_result = spoken_take(10 ** (float(rng.uniform(-30.0, -6.0)) / 20))
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, params)
    assert passed and lines[1].startswith("[PASS] DSP"), lines
    fake_sd.rec_result = spoken_take(10 ** (-46.0 / 20))
    params.gate_threshold_db = -70.0
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, params)
    assert passed and lines[1].startswith("[PASS] DSP"), lines


def test_audio_path_test_says_how_much_of_the_voice_the_gate_let_through(fake_sd):
    """Syllables said at different levels: the gate shuts on most of them, and the test says how much got through."""
    take = spoken_take(10 ** (-46.0 / 20))
    take[: 48000 // 4] *= 10 ** (6.0 / 20)  # the first of six syllables is said louder, loud enough for the gate
    fake_sd.rec_result = take
    fake_sd.playrec_fn = lambda sent: sent * 0.9
    passed, lines = eng.run_audio_path_test(MIC, CABLE_IN, eng.preset_parameters("Deep Shadow (Omen)"))
    assert not passed and lines[1].startswith("[FAIL] DSP: Only "), lines
    assert "% of what you said got through the noise gate" in lines[1]


# ------------------------------------------------------------------------------------------------ hotkey listener
class FakeUser32:
    """RegisterHotKey / UnregisterHotKey as Windows does them: one owner per combination."""

    def __init__(self, taken=()):
        self.taken = set(taken)        # combinations another program holds
        self.mine = {}                 # hk_id -> (mods, vk) registered by the listener
        self.calls = 0

    def RegisterHotKey(self, hwnd, hk_id, mods, vk):  # noqa: N802
        self.calls += 1
        combo = (mods & ~eng.Win32HotkeyListener.MOD_NOREPEAT, vk)
        assert mods & eng.Win32HotkeyListener.MOD_NOREPEAT
        if combo in self.taken or combo in self.mine.values() or hk_id in self.mine:
            return False
        self.mine[hk_id] = combo
        return True

    def UnregisterHotKey(self, hwnd, hk_id):  # noqa: N802
        return self.mine.pop(hk_id, None) is not None


@pytest.fixture
def listener(monkeypatch):
    monkeypatch.setattr(ctypes, "get_last_error", lambda: eng.Win32HotkeyListener.ERROR_HOTKEY_ALREADY_REGISTERED, raising=False)
    results = []
    lst = eng.Win32HotkeyListener(lambda _id: None, on_result=results.append)
    lst._owner = threading.get_ident()
    lst._user32 = FakeUser32()
    return lst, results


def test_a_hotkey_that_another_program_lets_go_of_works_again(listener):
    """Taken when V-COMMS started, it stayed dead until a restart, also long after the other program was gone."""
    lst, results = listener
    user32, wanted = lst._user32, eng.Win32HotkeyListener.default_table()
    first, second = eng.Win32HotkeyListener.HK_PRESET_1, eng.Win32HotkeyListener.HK_MUTE
    user32.taken |= {wanted[first], wanted[second]}
    assert set(lst._sync()) == {first, second}
    lst._add_held()
    held, mine = list(lst._held), dict(user32.mine)
    unregistered = []
    user32.UnregisterHotKey = lambda hwnd, hk_id: unregistered.append(hk_id) or type(user32).UnregisterHotKey(user32, hwnd, hk_id)
    lst.retry()
    lst._run_commands()
    assert not results and user32.mine == mine and not unregistered  # still taken: nothing said, nothing touched
    user32.taken.remove(wanted[first])
    lst.retry()
    lst._run_commands()
    assert user32.mine[first] == wanted[first] and len(results) == 1 and not set(unregistered) - set(held)
    assert results[0]["kind"] == "retry" and results[0]["registered"][first] and not results[0]["registered"][second]
    assert any(i % lst.HELD_ID == first and i != first for i in user32.mine)  # also while walking
    lst.suspend()  # while the player picks a new combination nothing is registered
    user32.taken.clear()
    lst.retry()
    lst._run_commands()
    assert not user32.mine and len(results) == 2


def combos_of(table):
    return {k: v for k, v in table.items() if v is not None}


@pytest.mark.parametrize("seed", SEEDS)
def test_hotkey_sync_apply_suspend_resume(listener, seed):
    lst, results = listener
    rng = np.random.default_rng(seed)
    user32 = lst._user32
    assert lst._sync() == {}
    assert user32.mine == combos_of(lst._wanted)
    # a random new set of bindings, with one combination held by another program
    keys = [k for k in hk.KEYS if k in hk.STANDALONE_OK]
    table = {a.hk_id: (int(rng.choice([1, 2, 3, 6])), int(rng.choice(keys))) for a in hk.ACTIONS}
    seen = set()
    for hk_id, combo in list(table.items()):  # keep them distinct, like the bridge guarantees
        if combo in seen:
            table[hk_id] = None
        else:
            seen.add(combo)
    victim = next(i for i, c in table.items() if c is not None and c != lst._wanted.get(i))
    user32.taken.add(table[victim])
    before = dict(lst._wanted)
    refused, reverted = lst._apply(table, resume=False)
    assert victim in refused and victim in reverted
    taken_over = before[victim] in [c for i, c in lst._wanted.items() if i != victim]
    # put back on what worked before, unless another action took that over in the same change: then Not set
    assert lst._wanted[victim] == (None if taken_over else before[victim])
    wanted = [c for c in lst._wanted.values() if c is not None]
    assert len(wanted) == len(set(wanted)), "two actions on one combination"
    assert user32.mine == {i: c for i, c in combos_of(lst._wanted).items() if c not in user32.taken}
    lst._publish("tok", "apply", refused, reverted)
    assert results[-1]["token"] == "tok" and results[-1]["reverted"] == reverted
    if lst._wanted[victim] is None:  # Not set: nothing to report as registered or refused
        assert victim not in results[-1]["registered"]
    else:
        assert results[-1]["registered"][victim] is (lst._wanted[victim] in user32.mine.values())
    # suspend drops everything (so the Settings page can read a key press), resume brings it all back
    lst._suspended = True
    lst._sync()
    assert user32.mine == {}
    lst._suspended = False
    lst._sync()
    assert set(user32.mine.values()) == {c for c in combos_of(lst._wanted).values() if c not in user32.taken}


def test_refused_change_never_reverts_onto_a_taken_combination(listener):
    """Swap two actions while another program holds one action's new combination: the refused action must not be
    put back on the combination its partner just took (that made two actions want Ctrl+Alt+F1)."""
    lst, _ = listener
    lst._sync()
    f1, f2 = lst._wanted[101], lst._wanted[102]
    lst._user32.taken.add(f2)                       # another program grabs Ctrl+Alt+F2 ...
    lst._user32.UnregisterHotKey(None, 102)         # ... after we released it
    lst._active.pop(102)
    refused, reverted = lst._apply({101: f2, 102: f1}, resume=False)
    assert reverted == [101] and lst._wanted[101] is None and lst._wanted[102] == f1
    assert lst._user32.mine[102] == f1 and 101 not in lst._user32.mine


def test_hotkeys_can_swap_combinations(listener):
    lst, _ = listener
    lst._sync()
    a, b = lst._wanted[101], lst._wanted[102]
    refused, reverted = lst._apply({101: b, 102: a}, resume=False)
    assert refused == {} and reverted == []
    assert lst._user32.mine[101] == b and lst._user32.mine[102] == a


def test_hotkeys_also_work_walking_and_crouched(listener):
    """Windows reports only the exact combination: with Shift held to walk, Ctrl+Alt+F10 did nothing and the mic stayed
    open. Every combination is registered with the held key too, under an id that never leaves the listener."""
    lst, results = listener
    pressed = []
    lst.callback_fn = pressed.append
    CTRL, ALT, SHIFT = lst.MOD_CONTROL, lst.MOD_ALT, lst.MOD_SHIFT
    f5, f10, m, num0 = 0x75, 0x79, ord("M"), 0x61  # (F6 and numpad 1: Ctrl+F5 and Ctrl+0 are for browsers)
    user32 = lst._user32
    press = lambda combo: [lst._pressed(i) for i, c in user32.mine.items() if c == combo]  # noqa: E731
    lst.apply({101: (0, f5), 102: (SHIFT, f5), 103: (CTRL, m), 104: (0, num0), 105: None, 106: (CTRL | ALT, f10),
               107: (CTRL | ALT, m)})
    user32.taken.add((CTRL | SHIFT, f5))  # another program's: it keeps it, and nothing is reported
    lst._run_commands()
    assert results[-1]["registered"] == {i: True for i in (101, 102, 103, 104, 106, 107)} and results[-1]["errors"] == {}
    for combo, action in (((0, f5), 101), ((CTRL, f5), 101), ((SHIFT, f5), 102), ((CTRL | ALT | SHIFT, f10), 106),
                          ((CTRL | ALT | SHIFT, m), 107), ((CTRL, num0), 104)):
        pressed.clear()
        press(combo)
        assert pressed == [action], combo
    assert (CTRL | SHIFT, m) not in user32.mine.values()  # Ctrl+Shift+M is Discord's mute
    assert (SHIFT, num0) not in user32.mine.values() and all(mods & ~7 == 0 for mods, _vk in user32.mine.values())
    lst.suspend()  # while a new combination is picked, every key reaches the window
    lst._run_commands()
    assert user32.mine == {}
    lst.resume()
    lst.apply({102: (CTRL | ALT | SHIFT, f10), 101: None})  # an action's own combination comes before a held one
    lst._run_commands()
    assert user32.mine[102] == (CTRL | ALT | SHIFT, f10) and results[-1]["reverted"] == []
    pressed.clear()
    press((CTRL | ALT | SHIFT, f10))
    press((SHIFT, f5))
    assert pressed == [102]


def test_the_nearest_action_gets_a_combination_while_walking(listener):
    """With preset 1 on F1 and mute on Ctrl+F1, Ctrl+F1 pressed while walking (Shift) switched the preset."""
    lst, _results = listener
    pressed = []
    lst.callback_fn = pressed.append
    CTRL, ALT, SHIFT = lst.MOD_CONTROL, lst.MOD_ALT, lst.MOD_SHIFT
    f1, f10 = 0x70, 0x79
    for first in (True, False):  # in whatever order they were set
        table = [(101, (0, f1)), (106, (CTRL, f1)), (102, (ALT, f10)), (105, (CTRL | ALT, f10)), (103, (SHIFT, 0x72)),
                 (104, (CTRL, 0x72))]
        lst.apply({i: None for i, _c in table})
        lst.apply(dict(table if first else reversed(table)))
        lst._run_commands()
        for combo, action in (((CTRL | SHIFT, f1), 106), ((SHIFT, f1), 101), ((CTRL | ALT | SHIFT, f10), 105),
                              ((ALT | SHIFT, f10), 102), ((CTRL | SHIFT, 0x72), 104)):
            pressed.clear()
            for i, c in lst._user32.mine.items():
                if c == combo:
                    lst._pressed(i)
            assert pressed == [action], combo


def test_hotkey_commands_run_on_the_listener_thread(listener):
    lst, results = listener
    lst._sync()
    lst.suspend(token=1)
    lst.resume(token=2)
    lst.apply({105: None}, token=3)
    lst._run_commands()
    assert [r["token"] for r in results] == [1, 2, 3]
    assert results[0]["suspended"] and not results[1]["suspended"]
    assert results[2]["table"][105] is None and 105 not in lst._user32.mine
    lst._owner = -1  # a call from another thread is refused loudly, never half done
    with pytest.raises(RuntimeError):
        lst._register(101, (2, 0x70))


def test_a_bug_in_a_command_does_not_end_the_pump(listener):
    lst, results = listener
    lst._post(("apply", 9, {101: "garbage"}, False))
    lst._run_commands()
    assert results[-1]["error"] and results[-1]["token"] == 9


@pytest.mark.skipif(sys.platform == "win32", reason="the real message pump would run")
def test_listener_off_windows_just_reports_ready():
    lst = eng.Win32HotkeyListener(lambda _id: None)
    lst.start()
    assert lst.ready.wait(2)
    lst.join(2)
    assert not lst.is_alive()
    lst.stop()


# ------------------------------------------------------------------------------------------------ profiles
@pytest.mark.parametrize("seed", SEEDS)
def test_profile_round_trip(tmp_path, seed):
    rng = np.random.default_rng(seed)
    cfg = eng.AppConfig(
        block_size=int(rng.choice([128, 256, 512])),
        input_device_name=f"Mic {seed} [Windows WASAPI]",
        hear_myself=bool(rng.integers(2)),
        monitor_volume=float(rng.uniform(0, 1)),
        active_preset=list(eng.TACTICAL_PRESETS)[seed % 8],
        lite_mode=bool(rng.integers(2)),
        current_params=eng.VoiceParameters(**{k: float(rng.uniform(lo, hi)) for k, (lo, hi) in eng.PARAM_RANGES.items()}),
    )
    cfg.hotkeys["bypass"] = "Ctrl+Shift+B"
    path = tmp_path / "p.json"
    eng.save_profile(cfg, path)
    loaded = eng.AppConfig()
    assert eng.load_profile_into(loaded, path)
    assert asdict(loaded) == asdict(cfg)
    assert [p.name for p in tmp_path.iterdir()] == ["p.json"]  # no temp file left behind


JUNK = [None, True, False, 0, -1, 1.5, 1e300, float("nan"), "x", "", [], {}, [1, 2], {"a": 1}, 999999, -999999]


@pytest.mark.parametrize("seed", SEEDS)
def test_profile_garbage_never_reaches_the_engine(tmp_path, seed):
    """Hand-edited or damaged profiles: wrong types are skipped, numbers clamped, nothing applied half-way."""
    rng = np.random.default_rng(seed)
    raw = {}
    for f in fields(eng.AppConfig):
        if rng.random() < 0.8:
            raw[f.name] = JUNK[int(rng.integers(len(JUNK)))]
    raw["current_params"] = {k: JUNK[int(rng.integers(len(JUNK)))] for k in eng.PARAM_RANGES}
    raw["current_params"]["bogus"] = 1
    raw["unknown_setting"] = 5
    path = tmp_path / "junk.json"
    path.write_text(json.dumps(raw, allow_nan=True))
    cfg = eng.AppConfig()
    defaults = asdict(eng.AppConfig())
    assert eng.load_profile_into(cfg, path) is True
    for f in fields(eng.AppConfig):
        value, default = getattr(cfg, f.name), defaults[f.name]
        if f.name == "current_params":
            for k, (lo, hi) in eng.PARAM_RANGES.items():
                v = getattr(value, k)
                assert isinstance(v, float) and lo <= v <= hi and np.isfinite(v)
        elif f.name == "hotkeys":
            assert set(value) == {a.id for a in hk.ACTIONS}
        else:
            assert type(value) is type(default), (f.name, value)
    assert 32 <= cfg.block_size <= eng.MAX_BLOCK_SIZE and 16000 <= cfg.sample_rate <= 96000
    assert 0.0 <= cfg.monitor_volume <= 1.0


def test_profile_numbers_too_large_for_a_float_are_skipped(tmp_path):
    """A 400-digit integer is valid JSON. Every numeric setting used to raise OverflowError on it (float() of a huge
    int), out of load_profile_into: the profile is read at every start, so the app never finished starting."""
    huge = int("9" * 400)
    raw = {f.name: huge for f in fields(eng.AppConfig) if f.name not in ("current_params", "hotkeys")}
    raw["current_params"] = {k: -huge for k in eng.PARAM_RANGES}
    raw["current_params"]["pitch_semitones"] = 4
    path = tmp_path / "huge.json"
    path.write_text(json.dumps(raw))
    cfg = eng.AppConfig()
    defaults = asdict(eng.AppConfig())
    assert eng.load_profile_into(cfg, path) is True
    for f in fields(eng.AppConfig):
        if f.name not in ("current_params", "hotkeys"):
            assert getattr(cfg, f.name) == defaults[f.name], f.name
    assert cfg.current_params.pitch_semitones == 4.0
    assert cfg.current_params.drive_db == eng.VoiceParameters().drive_db


@pytest.mark.parametrize("content", [b"", b"{", b"[]", b"null", b"\xff\xfe", b'"text"', b"[" * 5000])
def test_unreadable_profiles_change_nothing(tmp_path, content):
    path = tmp_path / "bad.json"
    path.write_bytes(content)
    cfg = eng.AppConfig()
    before = asdict(cfg)
    assert eng.load_profile_into(cfg, path) is False
    assert asdict(cfg) == before
    assert eng.load_profile_into(cfg, tmp_path / "missing.json") is False


def test_a_file_that_is_no_profile_is_not_loaded_as_one(tmp_path, monkeypatch):
    """Any JSON object passed for a profile: "Profile loaded", and nothing had changed."""
    import presets as pr

    path = tmp_path / "file.json"
    for data in (json.loads(pr.export_text("Mine", eng.VoiceParameters())), {}, {"name": "package", "version": "1.0.0"}):
        path.write_text(json.dumps(data), encoding="utf-8")
        cfg = eng.AppConfig()
        assert eng.load_profile_into(cfg, path) is False, data
        assert asdict(cfg) == asdict(eng.AppConfig())
    path.write_text(json.dumps({"lite_mode": True}), encoding="utf-8")  # one setting of ours is enough
    assert eng.load_profile_into(cfg, path) and cfg.lite_mode
    # a damaged file of any size is refused without being read whole
    read = []
    real = open

    class Watched:
        def __init__(self, f):
            self.f = f

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.f.close()

        def read(self, size=-1):
            read.append(size)
            return self.f.read(size)

    path.write_bytes(b'{"lite_mode": true, "x": "' + b"a" * eng.PROFILE_MAX_BYTES + b'"}')
    monkeypatch.setattr("builtins.open", lambda f, *a, **k: Watched(real(f, *a, **k)) if f == path else real(f, *a, **k))
    assert eng.load_profile_into(eng.AppConfig(), path) is False and read == [eng.PROFILE_MAX_BYTES + 1]


def test_profile_with_bom_and_old_hotkeyless_format(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"active_preset": "Tactical Comms (Radio)", "block_size": 512}), encoding="utf-8-sig")
    cfg = eng.AppConfig()
    cfg.hotkeys["mute"] = "Ctrl+Alt+M"
    assert eng.load_profile_into(cfg, path)
    assert cfg.active_preset == "Tactical Comms (Radio)" and cfg.block_size == 512
    assert cfg.hotkeys["mute"] == "Ctrl+Alt+M"  # no hotkeys in the file: the current ones stay


def test_save_profile_is_atomic(tmp_path, monkeypatch):
    path = tmp_path / "p.json"
    eng.save_profile(eng.AppConfig(block_size=128), path)
    good = path.read_text()

    def disk_full(*_a, **_k):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(eng.os, "replace", disk_full)
    with pytest.raises(OSError):
        eng.save_profile(eng.AppConfig(block_size=512), path)
    assert path.read_text() == good
    assert [p.name for p in tmp_path.iterdir()] == ["p.json"]


# ------------------------------------------------------------------------------------------------ misc
def test_prewarm_pins_every_preset():
    eng._PINNED_DESIGNS.clear()
    extra = [eng.VoiceParameters(hpf_cutoff_hz=333.0, lpf_cutoff_hz=4321.0)]
    eng.prewarm_filter_designs(48000, extra=extra)
    chain = eng.RealTimeDSPChain(48000)
    pinned = dict(eng._PINNED_DESIGNS)
    for p in list(eng.TACTICAL_PRESETS.values()) + extra:
        snap = chain._compile_snapshot(p)
        assert any(snap.band_sos is v for v in pinned.values())


@pytest.mark.skipif(sys.platform == "win32", reason="it would really pin the test process to a few cores")
def test_process_isolation_is_a_no_op_off_windows():
    eng.configure_windows_process_isolation()  # must not raise
    assert eng.allowed_cpu_count() == len(os.sched_getaffinity(0))


def _cpus(*kinds):
    """(threads, cache, efficiency class) per kind of core -> what _cpu_sets gives."""
    out = []
    for threads, cache, efficiency in kinds:
        out += [(len(out) + k, cache, efficiency) for k in range(threads)]
    return out


@pytest.mark.parametrize("name, kinds, expected", [
    ("i5-14400F: 6 P + 4 E", [(12, 0, 1), (4, 0, 0)], [12, 13, 14, 15]),
    ("i9-14900HX: 8 P + 16 E", [(16, 0, 1), (16, 0, 0)], [28, 29, 30, 31]),
    ("Core Ultra 7 155H: 6 P + 8 E + 2 low-power E, same class", [(12, 0, 1), (8, 0, 0), (2, 1, 0)], [16, 17, 18, 19]),
    ("the same, low-power cores in a class of their own", [(12, 0, 2), (8, 0, 1), (2, 1, 0)], [16, 17, 18, 19]),
    ("efficiency cores listed first", [(4, 0, 0), (8, 0, 1)], [0, 1, 2, 3]),
    ("low-power cores are all there is besides the P-cores", [(8, 0, 1), (4, 1, 0)], [8, 9, 10, 11]),
    ("two E-cores", [(8, 0, 1), (2, 0, 0)], [8, 9]),
    ("one E-core is too few", [(8, 0, 1), (1, 0, 0)], []),
    ("Ryzen 7 5800X3D: equal cores", [(16, 0, 0)], []),
    ("Ryzen 9: two caches, equal cores", [(16, 0, 0), (16, 1, 0)], []),
    ("four cores, eight threads", [(8, 0, 0)], []),
    ("nothing known", [], []),
])
def test_only_real_efficiency_cores_are_used(name, kinds, expected):
    """The last four threads were taken for E-cores on every CPU with twelve or more, the last two with eight or more:
    on a Ryzen the whole app was confined to one or two of the cores the game runs on."""
    assert eng.background_cpus(_cpus(*kinds)) == expected, name


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows")
def test_windows_describes_every_cpu():
    cpus = eng._cpu_sets()
    assert sorted(c[0] for c in cpus) == list(range(os.cpu_count())) or not cpus  # (more than 64 threads)
    chosen = eng.background_cpus(cpus)
    assert len(chosen) in (0, 2, 3, 4) and set(chosen) < {c[0] for c in cpus}


def test_wasapi_settings_only_for_wasapi(fake_sd):
    assert isinstance(eng.wasapi_shared_settings(MIC), eng.sd.WasapiSettings)
    assert eng.wasapi_shared_settings(6) is None  # MME device
    assert eng.wasapi_shared_settings(99) is None  # unknown device


@pytest.mark.skipif(sys.platform != "win32", reason="Windows COM")
def test_the_engine_can_start_from_a_thread_of_its_own():
    """PortAudio starts a WASAPI stream through COM, which it sets up only in the thread that loaded it. The engine runs
    on another one, and only started because Qt's window system happens to make COM usable everywhere."""
    code = """
import ctypes, threading
import engine as eng
def com():
    kind, qualifier = ctypes.c_int(-1), ctypes.c_int(-1)
    got.append(ctypes.WinDLL("ole32").CoGetApartmentType(ctypes.byref(kind), ctypes.byref(qualifier)) & 0xFFFFFFFF)
got = []
for make in (lambda: None, lambda: eng.AudioEngineManager(eng.AppConfig()), lambda: eng.AudioEngineManager(eng.AppConfig())):
    make()
    t = threading.Thread(target=com); t.start(); t.join()
print(*(hex(r) for r in got))
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=Path(eng.__file__).parent, capture_output=True, text=True, timeout=120)
    assert done.stdout.split()[1:] == ["0x0", "0x0"], done.stdout + done.stderr


def test_the_callback_runs_as_pro_audio(fake_sd):
    """PortAudio's default for shared mode is the multimedia scheduler's Audio task (priority 21; Pro Audio is 24)."""
    _manager, stream, _ = started_engine(fake_sd, hear_myself=True)
    for settings in (*stream.kwargs["extra_settings"], fake_sd.streams[-1].kwargs["extra_settings"]):
        assert settings._streaminfo.flags & fake_sd._lib.paWinWasapiThreadPriority
        assert settings._streaminfo.threadPriority == fake_sd._lib.eThreadPriorityProAudio
        assert settings._streaminfo.flags & 64  # auto_convert is still asked for
    fake_sd._lib = None  # a sounddevice without it: PortAudio's own default
    assert eng.wasapi_shared_settings(MIC).auto_convert


@pytest.mark.skipif(sys.platform != "win32", reason="Windows' multimedia scheduler")
def test_the_real_sounddevice_takes_the_priority():
    sd = pytest.importorskip("sounddevice")
    settings = sd.WasapiSettings(auto_convert=True)
    before = settings._streaminfo.flags
    settings._streaminfo.flags |= sd._lib.paWinWasapiThreadPriority
    settings._streaminfo.threadPriority = sd._lib.eThreadPriorityProAudio
    assert settings._streaminfo.flags == before | 16 and settings._streaminfo.threadPriority == 6


def test_a_dsp_exception_mutes_the_block_instead_of_ending_the_stream(fake_sd, monkeypatch):
    """sounddevice aborts a stream whose callback raises; the engine must keep streaming (silence, never raw mic)."""
    manager, stream, _ = started_engine(fake_sd)
    real = manager.dsp.process_block
    calls = {"n": 0}

    def flaky(block, use_onnx=False):
        calls["n"] += 1
        if calls["n"] % 3 == 0:
            raise ValueError("boom")
        return real(block, use_onnx=use_onnx)

    monkeypatch.setattr(manager.dsp, "process_block", flaky)
    for _ in range(9):
        mono = tone(256, 200.0, amp=0.3)
        out = stream.run_block(np.stack([mono, mono], axis=1))
        assert np.all(np.isfinite(out))
        if calls["n"] % 3 == 0:
            assert not out.any()
    stats = manager.read_session_stats()
    assert stats["callback_errors"] == 3 and "ValueError: boom" in stats["last_callback_error"]
    manager.stop_engine()


def test_headphones_that_do_not_start_are_closed_again(fake_sd, monkeypatch):
    """Opened but not started, the stream stayed open for good: the headphones were held until V-COMMS was closed."""
    from fakes import FakeStream

    manager, _stream, _ = started_engine(fake_sd)
    monkeypatch.setattr(FakeStream, "start", lambda self: (_ for _ in ()).throw(RuntimeError("no")))
    assert not manager.start_monitor(HEADPHONES)
    assert manager.monitor_stream is None and fake_sd.streams[-1].closed and manager.is_running
    manager.stop_engine()


def test_callback_silence_is_measured_from_the_last_callback(fake_sd):
    manager, stream, _ = started_engine(fake_sd)
    assert manager.callback_silence_s() == 0.0 and not manager.has_called_back  # a device may take a moment to start
    manager._stream_opened_at -= manager.FIRST_CALLBACK_GRACE_S + 4.0
    assert 4.0 <= manager.callback_silence_s() < 5.0  # but not for ever
    stream.run_block(np.zeros((256, 2), np.float32))
    first = manager.callback_silence_s()
    assert 0.0 < first < 1.0 and manager.callback_silence_s() >= first and manager.has_called_back
    manager.stop_engine()
    assert manager.callback_silence_s() == 0.0 and not manager.has_called_back


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf, 1e15, -1e4])
def test_invalid_mic_samples_are_taken_as_silence(fake_sd, bad):
    """One NaN or inf sample from the driver used to poison every filter, delay line and the reverb for good: the voice
    stayed silent (or noise) until a restart. The bad block now counts as silence, and the voice carries on as if the
    mic had sent silence for that block."""
    glitched, _, _ = started_engine(fake_sd)
    clean, _, _ = started_engine(fake_sd)
    a, b = [s for s in fake_sd.streams if s.kind == "duplex"][-2:]
    for p in (glitched, clean):  # a preset with reverb and a pitch shift: long memories to poison
        p.dsp.update_parameters(eng.preset_parameters(list(eng.TACTICAL_PRESETS)[0]))
    for i in range(12):
        mono = tone(256, 180.0 + 20 * i, amp=0.3)
        good = np.stack([mono, mono], axis=1)
        sent = good.copy()
        if i == 4:
            sent[100, 0] = sent[37, 1] = bad
            good = np.zeros_like(good)
        out_a, out_b = a.run_block(sent), b.run_block(good)
        assert np.all(np.isfinite(out_a)) and np.isfinite(glitched.latest_in_db) and np.isfinite(glitched.latest_out_db)
        assert np.allclose(out_a, out_b, atol=1e-6), f"block {i}"
    assert np.abs(out_a).max() > 0.01  # the voice is back
    stats = glitched.read_session_stats()
    assert stats["callback_errors"] == 1 and "invalid samples" in stats["last_callback_error"]
    glitched.config.bypass_effects = True  # the raw voice path never forwards them either
    for _ in range(3):
        mono = tone(256)
        mono[5] = bad
        assert np.all(np.isfinite(a.run_block(np.stack([mono, mono], axis=1))))
    glitched.stop_engine()
    clean.stop_engine()


def test_invalid_effect_output_never_reaches_the_game(fake_sd, monkeypatch):
    manager, stream, _ = started_engine(fake_sd, hear_myself=True)
    broken = np.full(256, np.nan, np.float32)
    monkeypatch.setattr(manager.dsp, "process_block", lambda block, use_onnx=False: broken)
    out = stream.run_block(np.stack([tone(256)] * 2, axis=1))
    assert not out.any() and manager.latest_out_db == -80.0
    assert manager.callback_errors == 1 and "effects produced invalid samples" in manager.last_callback_error
    assert np.all(np.isfinite(manager.monitor_ring._buf))
    manager.stop_engine()


def test_the_voice_fades_in_again_after_a_failed_block(fake_sd, monkeypatch):
    """A block the effects failed on is silence. The next one started at full level in the middle of a wave: a click."""
    manager, stream, _ = started_engine(fake_sd)
    real, wave = manager.dsp.process_block, tone(256 * 40, 200.0, amp=0.5)
    for how in ("raises", "nan") * 10:
        for i in range(4):
            stream.run_block(np.repeat(wave[256 * i: 256 * (i + 1), None], 2, axis=1))
        with monkeypatch.context() as m:
            if how == "raises":
                m.setattr(manager.dsp, "process_block", lambda *a, **k: (_ for _ in ()).throw(ValueError("boom")))
            else:
                m.setattr(manager.dsp, "process_block", lambda *a, **k: np.full(256, np.nan, np.float32))
            assert not stream.run_block(np.full((256, 2), 0.3, np.float32)).any()
        m = 0.5 * np.ones(256, np.float32)  # whatever the effects give next, it comes in from silence
        monkeypatch.setattr(manager.dsp, "process_block", lambda *a, **k: m)
        back = stream.run_block(np.full((256, 2), 0.3, np.float32))[:, 0]
        assert abs(back[0]) < 0.01 and back[-1] == pytest.approx(0.5) and np.diff(back).max() < 0.01, how
        assert np.allclose(stream.run_block(np.full((256, 2), 0.3, np.float32)), 0.5)
        monkeypatch.setattr(manager.dsp, "process_block", real)
    manager.stop_engine()


@pytest.mark.parametrize("seed", SEEDS)
def test_effects_that_fail_for_good_are_renewed(fake_sd, seed):
    """An invalid number caught in a filter's memory feeds itself: every block was silence until the next start."""
    rng = np.random.default_rng(seed)
    manager, stream, _ = started_engine(fake_sd)
    manager.config.current_params = eng.preset_parameters(list(eng.TACTICAL_PRESETS)[seed % len(eng.TACTICAL_PRESETS)])
    manager.dsp.update_parameters(manager.config.current_params)
    voice = [np.repeat(tone(256, float(rng.uniform(100, 250)), amp=0.3)[:, None], 2, axis=1) for _ in range(30)]
    for block in voice:
        stream.run_block(block)
    assert manager.effects_silent_for_s() == 0.0
    streamer, broken = manager.dsp.onnx_streamer, manager.dsp
    broken.band_zi[...] = np.nan
    for block in voice:
        stream.run_block(block)  # (what the pitch shifter still had plays first)
    for block in voice:
        assert not stream.run_block(block).any()
    assert 30 * 256 / 48000 < manager.effects_silent_for_s() <= 60 * 256 / 48000
    manager.renew_effects()
    assert manager.effects_silent_for_s() == 0.0 and manager.dsp is not broken and manager.dsp.onnx_streamer is streamer
    out = np.concatenate([stream.run_block(block)[:, 0] for block in voice])
    assert np.abs(out[-2048:]).max() > 0.01 and np.isfinite(out).all() and manager.effects_silent_for_s() == 0.0
    manager.stop_engine()
    assert manager.effects_silent_for_s() == 0.0


def test_stereo_mic_channel_choice_does_not_flap(fake_sd):
    """A mic on the left channel whose right channel carries a noise floor near the 'dead channel' threshold used to
    flip between left-only and the average block by block: a 6 dB level step every 5 ms."""
    manager, stream, _ = started_engine(fake_sd, bypass_effects=True)  # bypass: the output is the chosen mono input
    rng = np.random.default_rng(3)
    peaks = []
    for k in range(40):
        mono = tone(256, 220.0, amp=0.3)
        level = 3e-6 if k % 2 else 1e-5  # right-channel energy alternates just under / over 1e-8 per block
        right = (level * rng.standard_normal(256)).astype(np.float32)
        out = stream.run_block(np.stack([mono, right], axis=1))
        peaks.append(float(np.abs(out[:, 0]).max()))
    assert max(peaks[1:]) - min(peaks[1:]) < 0.01, peaks
    # the mic moves to the right channel: heard at its full level from the first sample
    assert manager._mic_layout == 1
    right = np.stack([np.zeros(256, np.float32), tone(256, 220.0, amp=0.3)], axis=1)
    assert np.allclose(stream.run_block(right)[:, 0], right[:, 1], atol=1e-6)
    # a real change (now both channels have the voice) is followed after a short hold, and comes in over one block
    blocks, layouts = [], []
    both = np.stack([tone(256, 220.0, amp=0.3)] * 2, axis=1)
    for _ in range(12):
        blocks.append(stream.run_block(both)[:, 0])
        layouts.append(manager._mic_layout)
    assert np.allclose(blocks[-1], both[:, 0], atol=1e-6)
    switch = layouts.index(0)
    assert 3 < switch < 9
    assert np.allclose(blocks[switch], both[:, 0] * (2.0 - np.arange(1, 257) / 256), atol=1e-6)
    manager.stop_engine()


@pytest.mark.parametrize("mic", [0, 1])
@pytest.mark.parametrize("hum_db, voice_db", [(-45, -20), (-45, -26), (-30, -15), (-58, -30)])
def test_a_hum_on_the_other_input_never_replaces_the_voice(fake_sd, mic, hum_db, voice_db):
    """Between the words the hum of an unplugged cable is the louder input. For a while V-COMMS took the louder one alone:
    then the hum went out, and nobody heard a word."""
    manager, stream, _ = started_engine(fake_sd, bypass_effects=True)
    rng = np.random.default_rng(2)
    amp = np.sqrt(2) * 10 ** (voice_db / 20)
    levels = []
    for k in range(560):  # words of half a second, half a second apart
        t = (np.arange(256) + 256 * k) / 48000.0
        block = 10 ** (-72 / 20) * rng.standard_normal((256, 2))
        speaking = k % 188 >= 94
        block[:, 1 - mic] += np.sqrt(2) * 10 ** (hum_db / 20) * np.sin(2 * np.pi * 50 * t)
        block[:, mic] += amp * speaking * np.sin(2 * np.pi * 750 * t)
        out = stream.run_block(block.astype(np.float32))[:, 0]
        if speaking and k > 188:  # (from the second word on: the first may start 6 dB down, for 43 ms)
            levels.append(2 * abs(np.mean(out * np.exp(-2j * np.pi * 750 * t))) / amp)  # (four whole periods a block)
    assert 0.9 < min(levels) and max(levels) < 1.1, (min(levels), max(levels))
    manager.stop_engine()


@pytest.mark.parametrize("mic", [0, 1])
@pytest.mark.parametrize("floor_db", [-90, -75, -60])
def test_a_mic_on_one_input_of_an_audio_interface_goes_out_at_its_full_level(fake_sd, mic, floor_db):
    """The other input is an empty preamp: it has noise, not digital silence. Both were averaged, so the voice went out
    6 dB down and the noise with it."""
    manager, stream, _ = started_engine(fake_sd, bypass_effects=True)  # bypass: the output is the chosen mono input
    rng = np.random.default_rng(1)
    layouts, levels = [], []
    for k in range(400):  # words of 0.4 s with pauses of 0.3 s, 2 s in all, over the room's noise at -65 dBFS
        t = (np.arange(256) + 256 * k) / 48000.0
        speaking = k % 131 < 75
        voice = (0.1 if speaking else 0.0) * np.sin(2 * np.pi * 220 * t) + 10 ** (-65 / 20) * rng.standard_normal(256)
        block = 10 ** (floor_db / 20) * rng.standard_normal((256, 2))
        block[:, mic] += voice
        out = stream.run_block(block.astype(np.float32))[:, 0]
        layouts.append(manager._mic_layout)
        if speaking and k > 10:
            levels.append(np.abs(out).max() / 0.1)
    assert set(layouts[10:]) == {1}  # from the first word on, through every pause
    assert 0.95 < min(levels) and max(levels) < 1.1
    # someone speaks into the other input too: both are heard, each at their own level
    for k in range(20):
        block = np.stack([tone(256, 220.0, amp=0.2), tone(256, 750.0, amp=0.15)], axis=1)
        out = stream.run_block(block)[:, 0]
    assert np.allclose(out, block.sum(axis=1), atol=1e-6)
    manager.stop_engine()


def test_one_sided_mic_keeps_its_channel_through_digital_silence(fake_sd):
    """Headsets with built-in noise suppression send exact zeros on both channels between words. The channel choice
    read that as 'average both', so a right-only mic dropped to half level during every pause and the next word
    started 6 dB down for ~43 ms before stepping up. Silence on both channels now keeps the choice."""
    manager, stream, _ = started_engine(fake_sd, bypass_effects=True)
    right = lambda: np.stack([np.zeros(256, np.float32), tone(256, 220.0, amp=0.3)], axis=1)  # noqa: E731
    for _ in range(5):
        stream.run_block(right())
    for _ in range(30):  # a pause: digital silence on both channels
        stream.run_block(np.zeros((256, 2), np.float32))
    assert manager._mic_layout == 1
    out = stream.run_block(right())[:, 0]
    assert np.allclose(out, tone(256, 220.0, amp=0.3), atol=1e-6)  # the next word at full level from its first sample
    manager.stop_engine()


def test_meters_are_plain_floats_in_dbfs(fake_sd):
    manager, stream, _ = started_engine(fake_sd, bypass_effects=True)
    mono = tone(256, 1000.0, amp=0.5)
    for _ in range(2):  # (the first block after a start fades in)
        stream.run_block(np.stack([mono, mono], axis=1))
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    assert type(manager.latest_in_db) is float and type(manager.latest_out_db) is float
    assert abs(manager.latest_in_db - 20 * np.log10(rms)) < 1e-3 and abs(manager.latest_out_db - manager.latest_in_db) < 1e-3
    stream.run_block(np.zeros((256, 2), np.float32))
    assert manager.latest_in_db == -80.0 and manager.latest_out_db == -80.0
    manager.stop_engine()


def test_mute_fades_instead_of_cutting(fake_sd):
    """Muting used to zero the output mid-waveform (a click everyone in the channel hears); it now fades over one
    block, then is exact silence, and unmuting fades back in, as does a start. An engine started muted begins silent."""
    manager, stream, _ = started_engine(fake_sd, bypass_effects=True)  # bypass: output = input, easy to compare
    mono = tone(256, 300.0, amp=0.5)
    indata = np.stack([mono, mono], axis=1)
    assert np.allclose(stream.run_block(indata)[:, 0], mono * (np.arange(1, 257, dtype=np.float32) / 256), atol=1e-6)
    assert np.allclose(stream.run_block(indata)[:, 0], mono)
    manager.config.mic_muted = True
    fade = stream.run_block(indata)[:, 0]
    gain = np.arange(256, 0, -1, dtype=np.float32) / 256 - 1 / 256  # 1 - k/256 for k = 1..256
    assert np.allclose(fade, mono * gain, atol=1e-6) and fade[-1] == 0.0
    assert not stream.run_block(indata).any()
    manager.config.mic_muted = False
    fade_in = stream.run_block(indata)[:, 0]
    assert np.allclose(fade_in, mono * (np.arange(1, 257, dtype=np.float32) / 256), atol=1e-6)
    assert np.allclose(stream.run_block(indata)[:, 0], mono)
    assert np.array_equal(indata[:, 0], mono)  # the driver's input buffer is never written to
    manager.stop_engine()
    manager, stream, _ = started_engine(fake_sd, mic_muted=True)
    assert not stream.run_block(indata).any()
    manager.stop_engine()


def test_nothing_said_before_a_mute_replays_after_it(fake_sd):
    """While muted the effects stopped running, so the pitch shifter's delay line and the reverb kept the last syllable
    before the mute and played it again (pitched, 0.15 peak here) the moment the mic came back."""
    manager, stream, _ = started_engine(fake_sd, current_params=eng.preset_parameters("Deep Shadow (Omen)"))
    k = np.arange(256)
    talk = lambda i: np.stack([(0.2 * np.sin(2 * np.pi * 140 * (k + 256 * i) / 48000)).astype(np.float32)] * 2, axis=1)
    for i in range(40):  # talking
        stream.run_block(talk(i))
    manager.config.mic_muted = True
    for i in range(40, 100):  # muted (the first block fades out), still talking: the mic must not reach anything
        out = stream.run_block(talk(i))
        assert i == 40 or not out.any()
    manager.config.mic_muted = False  # the mic comes back, quiet: nothing from before (or during) the mute comes out
    silence = np.zeros((256, 2), np.float32)
    for _ in range(6):
        assert np.abs(stream.run_block(silence)).max() < 1e-3
    assert not manager._silence.any()
    manager.stop_engine()


def test_bypass_toggle_crossfades(fake_sd):
    """The bypass hotkey switched between the processed and the raw voice mid-waveform; it now crossfades over one
    block (the raw voice can be much louder: it skips the limiter). A second engine that never bypasses gives the
    processed signal for the same blocks (the chain is deterministic)."""
    steady, steady_stream, _ = started_engine(fake_sd)
    manager, stream, _ = started_engine(fake_sd)
    mono = tone(256, 300.0, amp=0.5)
    indata = np.stack([mono, mono], axis=1)
    for _ in range(20):
        assert np.array_equal(stream.run_block(indata), steady_stream.run_block(indata))
    ramp = np.arange(1, 257, dtype=np.float32) / 256
    manager.config.bypass_effects = True
    effect = steady_stream.run_block(indata)[:, 0]
    mixed = stream.run_block(indata)[:, 0]
    assert np.allclose(mixed, effect * (1 - ramp) + mono * ramp, atol=1e-6)
    assert np.allclose(stream.run_block(indata)[:, 0], mono)  # then plain raw voice
    manager.config.bypass_effects = False
    back = stream.run_block(indata)[:, 0]
    assert abs(back[0] - mono[0]) <= abs(mono).max() / 256 * 2 + 1e-6  # starts on the raw voice, fades to the effect
    assert np.all(np.isfinite(back))
    manager.stop_engine()
    steady.stop_engine()


def test_effects_stay_current_while_bypassed(fake_sd, monkeypatch):
    """While bypassed the effects stopped running, so turning the bypass off faded into whatever they held when it
    went on: the reverb tail of the words said just before the bypass came back as a ghost echo after it."""
    params = eng.VoiceParameters(reverb_mix=0.4, gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0)
    steady, steady_stream, _ = started_engine(fake_sd, current_params=params)  # never bypassed
    manager, stream, _ = started_engine(fake_sd, current_params=params)
    rng = np.random.default_rng(0)
    for _ in range(20):  # talking with reverb
        mono = (0.2 * rng.standard_normal(256)).astype(np.float32)
        indata = np.stack([mono, mono], axis=1)
        stream.run_block(indata)
        steady_stream.run_block(indata)
    manager.config.bypass_effects = True
    silence = np.zeros((256, 2), np.float32)
    for _ in range(60):  # bypassed and quiet for a while: the reverb tail dies away meanwhile
        assert not stream.run_block(silence).any() or _ == 0  # (the first block crossfades to the raw voice)
        steady_stream.run_block(silence)
    manager.config.bypass_effects = False  # back to the effect, still quiet: it is where the steady engine is
    ramp = np.arange(1, 257, dtype=np.float32) / 256
    assert np.allclose(stream.run_block(silence)[:, 0], steady_stream.run_block(silence)[:, 0] * ramp, atol=1e-7)
    for _ in range(4):
        out = stream.run_block(silence)
        assert np.abs(out).max() < 1e-3 and np.allclose(out, steady_stream.run_block(silence), atol=1e-7)
    steady.stop_engine()
    manager.config.bypass_effects = True
    stream.run_block(silence)  # (the crossfade block)
    monkeypatch.setattr(manager.dsp, "process_block", lambda block, use_onnx=False: 1 / 0)
    mono = tone(256, 200.0, amp=0.3)
    out = stream.run_block(np.stack([mono, mono], axis=1))  # a failing effect while bypassed: the raw voice still goes
    assert np.allclose(out[:, 0], mono) and manager.callback_errors == 1
    manager.stop_engine()


@pytest.mark.parametrize("seed", SEEDS)
def test_a_voice_is_told_from_the_other_sounds_of_a_room(fake_sd, seed):
    """What the check of the noise gate goes by: a voice at any pitch and level, not breath, keys or hiss."""
    rng = np.random.default_rng(seed)
    engine, stream, _ = started_engine(fake_sd)
    rate = engine._stream_rate
    t = np.arange(int(rate * 0.2)) / rate
    level = 10 ** (rng.uniform(-70.0, -10.0) / 20)
    f0 = rng.uniform(75.0, 390.0)
    voice = sum(np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 6)) / k ** rng.uniform(0.5, 1.5) for k in range(1, 12))
    hiss = rng.standard_normal(len(t))

    def heard(x):
        x = (x * level / np.sqrt(np.mean(x * x))).astype(np.float32)
        for i in range(0, len(x) - 255, 256):
            stream.run_block(np.repeat(x[i : i + 256, None], stream.kwargs["channels"][0], axis=1))
        return engine.voice_at_the_gate(0.5 * level), engine.voice_at_the_gate(4.0 * level)

    (loud, is_voice, is_open), (_, over, _) = heard(voice + 0.2 * hiss)
    assert is_voice and not over and abs(20 * np.log10(loud / level)) < 3.0
    threshold = 20 * np.log10(engine.dsp._snapshot.thresh_lin)
    if abs(20 * np.log10(level) - threshold) > 4.0:
        assert is_open == (20 * np.log10(level) > threshold)
    assert not heard(hiss)[0][1]
    keys = 1e-3 * hiss
    for start in rng.integers(0, len(t) - 400, 3):
        keys[start : start + 400] += rng.standard_normal(400) * np.exp(-np.arange(400) / 90)
    assert not heard(keys)[0][1]
    engine.stop_engine()
