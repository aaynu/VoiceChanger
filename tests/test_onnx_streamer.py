"""ONNXVoiceStreamer: f0 extraction, model loading, the asynchronous RVC worker and its rings, with real ONNX Runtime
sessions on the synthetic models from onnx_models.py."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

import engine as eng
from conftest import ITERATIONS, SEEDS

SR16 = 16000


def voice16(f, rng, kind="harm", n=2880, level=0.3):
    t = np.arange(n) / SR16
    if kind == "sine":
        x = np.sin(2 * np.pi * f * t)
    elif kind == "harm":
        x = sum((1 / k) * np.sin(2 * np.pi * f * k * t + rng.uniform(0, 6.28)) for k in range(1, int(7000 / f)))
    elif kind == "vowel":  # glottal pulses through three formant resonators
        x = (np.diff(np.floor(t * f), prepend=0) > 0).astype(float)
        for fc, bw in ((700, 110), (1220, 120), (2600, 160)):
            r = np.exp(-np.pi * bw / SR16)
            x = signal.lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * fc / SR16), r * r], x)
    else:  # vibrato
        ph = 2 * np.pi * np.cumsum(f * (1 + 0.03 * np.sin(2 * np.pi * 5 * t))) / SR16
        x = sum((0.6**k) * np.sin(k * ph) for k in range(1, 6))
    x = x / (np.max(np.abs(x)) + 1e-9) * level
    return (x + 0.003 * rng.standard_normal(n)).astype(np.float32)


def tone_freq(y, sr=48000):
    seg = y * np.hanning(len(y))
    return float(np.argmax(np.abs(np.fft.rfft(seg, 1 << 18)))) * sr / (1 << 18)


def streamed_freq(out, first, sr=48000):
    """The stand-in generator restarts its sine at every 160 ms chunk, so a whole-signal FFT shows lines every 6.25 Hz
    and its peak can snap to one of them. Measure each chunk's steady middle (after the 20 ms crossfade) instead."""
    hop, overlap = eng.ONNXVoiceStreamer.HOP_SAMPLES, eng.ONNXVoiceStreamer.OVERLAP_SAMPLES
    found = []
    start = first + overlap + 400
    while start + hop - overlap - 800 <= len(out):
        seg = out[start : start + hop - overlap - 800]
        if np.abs(seg).max() > 0.05:
            found.append(tone_freq(seg, sr))
        start += hop
    return float(np.median(found)) if found else 0.0


# ------------------------------------------------------------------------------------------------ f0
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("kind", ["sine", "harm", "vowel", "vibrato"])
def test_f0_tracks_voices_from_65_to_800_hz(seed, kind):
    """The old autocorrelation picked the shortest lag for voices strong in their fundamental: 80 Hz read as 1143 Hz."""
    rng = np.random.default_rng(seed)
    streamer = eng.ONNXVoiceStreamer(48000)
    f = float(rng.uniform(65, 800))
    nsff0, pitch = streamer._extract_f0(voice16(f, rng, kind, level=float(rng.uniform(0.05, 0.6))), target_len=18)
    est = nsff0.ravel()
    assert nsff0.shape == (1, 18) and nsff0.dtype == np.float32
    assert pitch.shape == (1, 18) and pitch.dtype == np.int64
    good = np.abs(est - f) < 0.03 * f
    # The first three frames share one analysis window (it cannot start before the chunk), so a single wrong window
    # costs three frames: allowed once (it happens at the onset of ~0.25 % of high, sample-quantised synthetic vowels).
    assert good.sum() >= 15, (kind, f, est)
    assert np.all(est < 1.5 * f), "an octave-up error"


def test_f0_accuracy_over_many_voices():
    """In aggregate (4 kinds x 4 * ITERATIONS voices): the old autocorrelation got 84 % of frames right."""
    streamer = eng.ONNXVoiceStreamer(48000)
    rng = np.random.default_rng(12345)
    ok = total = 0
    for _ in range(4 * ITERATIONS):
        for kind in ("sine", "harm", "vowel", "vibrato"):
            f = float(rng.uniform(65, 800))
            est = streamer._extract_f0(voice16(f, rng, kind, level=float(rng.uniform(0.05, 0.6))), 18)[0].ravel()
            ok += int(np.sum(np.abs(est - f) < 0.03 * f))
            total += len(est)
    assert ok / total >= 0.995, ok / total


@pytest.mark.parametrize("seed", SEEDS)
def test_f0_is_zero_for_silence_and_noise(seed):
    rng = np.random.default_rng(seed)
    streamer = eng.ONNXVoiceStreamer(48000)
    assert not streamer._extract_f0(np.zeros(2880, np.float32), 18)[0].any()
    noise = (rng.standard_normal(2880) * rng.uniform(0.01, 0.3)).astype(np.float32)
    assert np.mean(streamer._extract_f0(noise, 18)[0] > 0) <= 0.2


@pytest.mark.parametrize("seed", SEEDS)
def test_f0_semitone_shift_and_coarse_bins(seed):
    rng = np.random.default_rng(seed)
    streamer = eng.ONNXVoiceStreamer(48000)
    f = float(rng.uniform(100, 300))
    semis = float(rng.choice([-1, 1]) * rng.uniform(0.1, 12))
    x = voice16(f, rng)
    base = streamer._extract_f0(x, 18)[0]
    assert np.array_equal(streamer._extract_f0(x, 18, semitones=0.04)[0], base)  # +-0.05 st dead zone
    nsff0, pitch = streamer._extract_f0(x, 18, semitones=semis)
    assert np.allclose(nsff0, base * 2 ** (semis / 12), rtol=1e-5)
    # RVC's coarse pitch: mel scale from 50 Hz (bin 1) to 1100 Hz (bin 255); unvoiced is bin 1
    mel = 1127 * np.log(1 + nsff0 / 700)
    lo, hi = 1127 * np.log(1 + 50 / 700), 1127 * np.log(1 + 1100 / 700)
    ref = np.clip(np.round((mel - lo) * 254 / (hi - lo) + 1), 1, 255)
    ref[nsff0 <= 0] = 1
    assert np.array_equal(pitch, ref.astype(np.int64))


@pytest.mark.parametrize("seed", SEEDS)
def test_f0_any_length(seed):
    rng = np.random.default_rng(seed)
    streamer = eng.ONNXVoiceStreamer(48000)
    n = int(rng.integers(400, 8000))
    frames = int(rng.integers(1, 60))
    nsff0, pitch = streamer._extract_f0(voice16(150, rng, n=n), target_len=frames)
    assert nsff0.shape == pitch.shape == (1, frames)
    assert np.all(np.isfinite(nsff0))
    nsff0, _ = streamer._extract_f0(voice16(150, rng, n=n))  # default frame count
    assert nsff0.shape == (1, max(1, n // 320))


# ------------------------------------------------------------------------------------------------ loading
def test_hubert_is_found_wherever_v_comms_put_it(isolated_home, monkeypatch, tmp_path):
    """The installer puts it in _internal\\models, which was not looked in: a copy run from source next to an installed
    one downloaded all 360 MB again."""
    voice = tmp_path / "voices" / "voice.onnx"
    voice.parent.mkdir()
    monkeypatch.setattr(eng, "__file__", str(tmp_path / "source" / "engine.py"))
    monkeypatch.setattr(eng.sys, "executable", str(tmp_path / "python" / "python.exe"))
    local, roaming = Path(os.environ["LOCALAPPDATA"]), Path(os.environ["APPDATA"])
    assert eng.find_hubert(str(voice)) is None
    folders = [  # the last ones win over the ones before
        local / "Programs" / "V-COMMS" / "models",
        local / "Programs" / "V-COMMS" / "_internal" / "models",
        tmp_path / "python" / "_internal" / "models",
        tmp_path / "source" / "models",
        roaming / "V-COMMS" / "models",
        voice.parent,
    ]
    for name in ("hubert_base.onnx", "vec-768-layer-12.onnx"):
        for folder in folders:
            folder.mkdir(parents=True, exist_ok=True)
            before = eng.find_hubert(str(voice))
            (folder / name).write_bytes(b"an error page")  # too small to be the model
            assert eng.find_hubert(str(voice)) == before
            with open(folder / name, "wb") as f:
                f.truncate(10_000_001)
            assert eng.find_hubert(str(voice)) == str(folder / name)


def test_load_failures_are_reported(onnx_models, tmp_path):
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(tmp_path / "missing.onnx")) == (False, "Model file not found.")
    ok, msg = streamer.load_model(str(onnx_models["rvc_no_hubert"]))
    assert not ok and msg.startswith("NEED_HUBERT")
    assert streamer.session is None and not streamer.is_rvc  # the generator is not kept resident meanwhile
    ok, msg = streamer.load_model(str(onnx_models["rvc_unknown_input"]))
    assert not ok and "'mystery'" in msg, msg
    ok, msg = streamer.load_model(str(onnx_models["rvc_wrong_dim"]))  # reported at load, not as endless silence
    assert not ok and "test chunk" in msg, msg
    assert not streamer.active and streamer._worker_thread is None
    garbage = tmp_path / "garbage.onnx"
    garbage.write_bytes(b"not a model at all")
    ok, msg = streamer.load_model(str(garbage))
    assert not ok and msg
    assert streamer.session is None and streamer.hubert_session is None and not streamer.is_rvc


@pytest.mark.parametrize("rate", [16000, 22050, 32000, 44100, 96000])
def test_rvc_model_is_refused_at_another_engine_rate(onnx_models, rate):
    """The RVC pipeline's sizes are 48 kHz sample counts and it decimates 3:1 to 16 kHz: at 44.1 kHz (a hand-edited
    profile) HuBERT heard the voice 8% slow and the AI voice came out at the wrong pitch, unexplained. It is refused,
    with the reason, and nothing stays loaded."""
    streamer = eng.ONNXVoiceStreamer(rate)
    ok, msg = streamer.load_model(str(onnx_models["rvc_okada"]))
    assert not ok and "48 kHz" in msg and str(rate) in msg
    assert not streamer.active and streamer.session is None and streamer.hubert_session is None
    assert not streamer.is_rvc and streamer._worker_thread is None
    x = np.full(256, 0.3, np.float32)
    streamer.process_into(x)
    assert np.all(x == np.float32(0.3))  # not running (the DSP chain mutes the AI path while no model is loaded)


@pytest.mark.parametrize("model", ["rvc_okada", "rvc_webui", "rvc_fp16"])
def test_rvc_exports_convert_at_the_right_pitch(onnx_models, model):
    """Three export conventions (nsff0/sid, pitchf/ds/rnd, fp16 features): each converts, at the input pitch."""
    streamer = eng.ONNXVoiceStreamer(48000)
    ok, msg = streamer.load_model(str(onnx_models[model]))
    assert ok, msg
    assert streamer.is_rvc and streamer.active and msg.startswith("RVC Loaded")
    # This test runs the worker's _convert itself, so the worker goes first: it starts before the model is marked
    # active, and its first pass can reset the stream state 20 ms later, in the middle of a chunk converted here
    # (the noise cache went to None between two lines: TypeError, once in a full run)
    streamer._stop_worker()
    try:
        rng = np.random.default_rng(0)
        for _ in range(ITERATIONS):
            f = float(rng.uniform(80, 400))
            semis = float(rng.uniform(-7, 7))
            streamer.set_pitch(semis)
            x = (0.2 * signal.sawtooth(2 * np.pi * f * np.arange(eng.ONNXVoiceStreamer.CHUNK_SAMPLES) / 48000)).astype(np.float32)
            y = streamer._convert(x)
            assert len(y) == eng.ONNXVoiceStreamer.CHUNK_SAMPLES and y.dtype == np.float32
            want = f * 2 ** (semis / 12)
            assert abs(tone_freq(y[960:-960]) - want) / want < 0.02
    finally:
        streamer.unload()


def _paced(streamer, raw, block):
    """``raw`` through the streamer at the pace of a sound card (no drift: each block has its own due time)."""
    out = np.zeros_like(raw)
    start = time.perf_counter()
    for i in range(0, len(raw) - block + 1, block):
        time.sleep(max(0.0, start + i / 48000 - time.perf_counter()))
        x = raw[i : i + block].copy()
        streamer.process_into(x)
        out[i : i + block] = x
    return out


@pytest.mark.parametrize("block", [64, 256, 480, 1000, 2048])
def test_a_model_that_is_not_rvc_gives_every_sample_back_in_order(onnx_models, block):
    """It runs on the worker thread like an RVC voice, 21 ms at a time, and not in the audio callback any more."""
    streamer = eng.ONNXVoiceStreamer(48000)
    ok, msg = streamer.load_model(str(onnx_models["direct"]))
    assert ok and not streamer.is_rvc and msg.startswith("Direct")
    try:
        raw = np.random.default_rng(block).permutation(np.linspace(0.1, 0.9, 48000, dtype=np.float32))
        out = _paced(streamer, raw, block)
        assert streamer.error_count == 0, streamer.last_error
        # The model halves its input, which is exact, and no two samples are the same: each one played names the one it
        # came from. (The first hop fades in over 960 samples. A busy PC may add a gap: another delay after it.)
        played = np.flatnonzero(out)
        assert 1024 <= played[0] <= 1024 + 960 + 3 * block + 4800, played[0]  # one hop, 20 ms, and what the PC adds
        played = played[960:]
        order = np.argsort(raw)
        found = order[np.minimum(np.searchsorted(raw[order], out[played] * 2.0), len(raw) - 1)]
        delays, samples = np.unique((played - found)[raw[found] == out[played] * 2.0], return_counts=True)
        assert len(played) > 0.7 * len(raw)
        assert samples[samples > 200].sum() > 0.95 * len(played) and delays[samples > 200].min() >= 1024
        assert 40.0 < streamer.delay_ms() < 200.0
    finally:
        streamer.unload()
    assert streamer.delay_ms() == 0.0


class Halves:
    """A model that is not RVC, in this process, whose conversions can be made to stall."""

    def __init__(self):
        self.stall = 0.0

    def run(self, _names, feed):
        stall, self.stall = self.stall, 0.0
        time.sleep(stall)
        return [next(iter(feed.values())) * 0.5]

    def get_providers(self):
        return ["CPUExecutionProvider"]


@pytest.fixture
def halves(onnx_models):
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["direct"]))[0]
    streamer.session = Halves()
    yield streamer
    streamer.unload()


def test_a_model_that_is_not_rvc_starts_without_a_click(halves):
    """The voice comes back 40 ms after an unmute, when the callback's own fade-in is long over: it fades in itself."""
    steady = 0.5 * 0.3 * 2 * np.pi * 150.0 / 48000
    for n in range(6):  # (another point of the wave each time)
        tone = 0.3 * np.sin(2 * np.pi * 150.0 * np.arange(12288) / 48000 + n)
        out = _paced(halves, tone.astype(np.float32), 256)
        first = np.flatnonzero(np.abs(out) > 1e-4)[0]
        assert np.abs(out).max() > 0.1
        assert np.abs(np.diff(out[: first + 1024])).max() < 1.5 * steady, "a click at the start"
        time.sleep(eng.ONNXVoiceStreamer.STALE_OUTPUT_S + 0.05)  # muted


def test_a_stall_the_margin_covers_loses_no_speech(halves):
    """After a first stall the output runs late enough to hide the next one: what waits meanwhile is converted then, and
    only skipped once the output has run dry anyway."""
    halves._convert_peak_ms = 1000.0  # (the margin after a long stall: its maximum, 160 ms)
    halves._update_preroll(0.0)
    raw = np.random.default_rng(1).permutation(np.linspace(0.1, 0.9, 72000, dtype=np.float32))
    threading.Timer(0.8, lambda: setattr(halves.session, "stall", 0.11)).start()
    out = _paced(halves, raw, 256)
    played = np.flatnonzero(out)
    assert played[0] >= 1024 + 7680 - 256
    assert halves.fell_behind == 0 and np.all(np.diff(played) == 1)  # not one sample missing
    delay = played[0] - np.flatnonzero(raw[:2048] * 0.5 == out[played[0] + 2000])[0] + 2000
    assert np.array_equal(out[delay + 1024 : 71000], raw[1024 : 71000 - delay] * 0.5)


def test_after_a_stall_that_left_a_gap_the_voice_is_not_late_for_good(halves):
    threading.Timer(0.5, lambda: setattr(halves.session, "stall", 0.6)).start()
    raw = np.random.default_rng(2).permutation(np.linspace(0.1, 0.9, 96000, dtype=np.float32))
    out = _paced(halves, raw, 256)
    assert halves.fell_behind >= 1 and halves.error_count == 0
    index = {float(v): i for i, v in enumerate(raw * 0.5)}
    late = [i - index[float(v)] for i, v in enumerate(out) if i > 90000 and float(v) in index]
    assert late and max(late) < 1024 * 3 + 7680 + 2048  # two hops kept, the one being filled, the longest margin


@pytest.mark.parametrize("model", ["direct", "rvc_okada"])
def test_a_model_that_hangs_never_holds_up_the_audio(onnx_models, model):
    """A model that is not RVC ran in the audio callback, which waited for the AI voice's process with every block, and
    without end while that process was stuck: mute, presets and Hear Myself all stood still with it."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models[model]))[0]
    go, busy = threading.Event(), threading.Event()

    class Hangs:
        def run(self, *_args, **_kwargs):
            busy.set()
            go.wait(20.0)
            raise RuntimeError("device hung")

    streamer.session = Hangs()
    try:
        with eng.audio_thread_priority():
            for i in range(300):
                x = (0.3 * np.sin(2 * np.pi * 150.0 * np.arange(i * 256, i * 256 + 256) / 48000)).astype(np.float32)
                t0 = time.perf_counter()
                streamer.process_into(x)
                assert time.perf_counter() - t0 < 0.1
                assert not x.any()  # silence, never the microphone
                time.sleep(0.001)
        assert busy.is_set()
    finally:
        go.set()
        streamer.unload()


def test_a_model_that_cannot_convert_a_block_is_refused_at_load(onnx_models, tmp_path):
    """Any ONNX file with one or two inputs loaded as a "Direct Model" and only failed later, on every block: HuBERT
    picked by mistake as the voice said "Direct Model Loaded" and the AI voice stayed silent. A test block now goes
    through it first, and a model that fails or returns something other than one waveform is refused with the reason."""
    from onnx import TensorProto, helper

    import onnx_models as om

    streamer = eng.ONNXVoiceStreamer(48000)
    ok, msg = streamer.load_model(str(onnx_models["hubert"]))  # wants [1, 1, N]: the callback's window cannot run
    assert not ok and "not a voice model" in msg and "test block" in msg
    assert not streamer.active and streamer.session is None and streamer.loaded_path == ""

    features = helper.make_graph(  # runs, but returns frames of features, not a waveform
        [helper.make_node("Reshape", ["audio", "shape"], ["out"])],
        "features_stub",
        [helper.make_tensor_value_info("audio", TensorProto.FLOAT, [1, 4096])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 16, 256])],
        [helper.make_tensor("shape", TensorProto.INT64, [3], [1, 16, 256])],
    )
    path = om._save(features, tmp_path / "features.onnx")
    ok, msg = streamer.load_model(str(path))
    assert not ok and "not one waveform" in msg and "(1, 16, 256)" in msg
    assert not streamer.active and streamer.session is None

    ok, msg = streamer.load_model(str(onnx_models["direct"]))  # a real waveform model still loads
    assert ok and msg.startswith("Direct") and streamer.active
    streamer.unload()


def test_direct_model_failures_are_counted_and_silent(onnx_models):
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["direct"]))[0]

    class Broken:
        def run(self, *_args, **_kwargs):
            raise RuntimeError("device removed")

    streamer.session = Broken()
    out = _paced(streamer, np.full(5 * 1024, 0.3, np.float32), 256)
    assert not out.any()  # silence, never the microphone
    deadline = time.monotonic() + 5.0
    while streamer.error_count < 5 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert streamer.error_count == 5 and streamer.last_error == "RuntimeError: device removed"
    assert streamer.broken() == streamer.last_error  # V-COMMS loads it again (see _check_ai_alive)
    assert streamer.load_model(str(onnx_models["direct"]))[0]  # a fresh load starts a clean error record
    assert streamer.error_count == 0 and streamer.last_error == ""
    streamer.unload()


@pytest.mark.skipif(sys.platform != "win32", reason="Windows affinity masks")
def test_a_pinned_process_counts_its_own_cores():
    """The count always failed on Windows ("int too long to convert") and gave every CPU of the PC: the AI voice ran
    eight threads on the four cores V-COMMS keeps to."""
    code = (
        "import ctypes, engine as e; from ctypes import wintypes as w; k = ctypes.WinDLL('kernel32');"
        "k.GetCurrentProcess.restype = w.HANDLE; k.SetProcessAffinityMask.argtypes = [w.HANDLE, ctypes.c_size_t];"
        "assert k.SetProcessAffinityMask(k.GetCurrentProcess(), 1); print(e.allowed_cpu_count())"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(eng.__file__).parent, capture_output=True, text=True, timeout=120)
    assert out.stdout.strip() == "1", out.stderr


def test_speech_skipped_because_the_pc_is_too_slow_is_counted(onnx_models):
    """The oldest speech is dropped when conversions cannot keep up; nothing showed that it happened."""
    s = eng.ONNXVoiceStreamer(48000)
    assert s.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        real, slow = s._convert, [0.2]

        def convert(*args, **kwargs):
            time.sleep(slow[0])
            return real(*args, **kwargs)

        s._convert = convert
        t = np.arange(s.HOP_SAMPLES * 6) / 48000.0
        voice = (0.2 * signal.sawtooth(2 * np.pi * 150 * t)).astype(np.float32)
        assert s.too_slow() == ""
        for times in (1, 2, 3):
            s._in_ring.write(voice)  # one second of speech at once
            deadline = time.monotonic() + 10
            while s.fell_behind < times and time.monotonic() < deadline:
                time.sleep(0.005)
            assert s.fell_behind == times
            if times < 3:
                assert s.too_slow() == ""  # once or twice is nothing: a game loaded a map
        deadline = time.monotonic() + 10
        while not s.too_slow() and time.monotonic() < deadline:
            time.sleep(0.005)
        assert "160 ms of speech" in s.too_slow() and s.convert_ms > 200
        recent = s._skipped_at
        s._skipped_at = (recent[0] - 600, *recent[1:])  # three map loads in an evening are not a PC that is too slow
        assert s.too_slow() == ""
        s._skipped_at = recent
        assert s.too_slow()
        slow[0] = 0.0
        deadline = time.monotonic() + 10
        while s.too_slow() and time.monotonic() < deadline:  # the moment it keeps up again, it is not too slow
            s._in_ring.write(voice[: s.HOP_SAMPLES])
            time.sleep(0.05)
        assert s.too_slow() == ""
    finally:
        s.unload()
    assert s.fell_behind == 0 and s.too_slow() == ""


def test_session_threads_follow_the_allowed_cores():
    import ai_host

    threads = eng.ONNXVoiceStreamer._session_threads()
    assert threads == min(6, max(2, eng.allowed_cpu_count()))
    assert ai_host.session_options(eng._load_onnxruntime(), threads).intra_op_num_threads == threads
    assert eng.allowed_cpu_count() >= 1


# ------------------------------------------------------------------------------------------------ the worker
def _stream(streamer, signal_48k, block=256, realtime=True):
    out = np.zeros_like(signal_48k)
    for i in range(0, len(signal_48k) - block + 1, block):
        x = signal_48k[i : i + block].copy()
        streamer.process_into(x)
        out[i : i + block] = x
        if realtime:
            time.sleep(block / 48000 * 0.8)
    return out


@pytest.mark.parametrize("seed", SEEDS)
def test_worker_streams_converted_voice_and_never_leaks_the_raw_one(onnx_models, seed):
    rng = np.random.default_rng(seed)
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        f = float(rng.uniform(90, 300))
        semis = float(rng.choice([0.0, rng.uniform(-6, 6)]))
        streamer.set_pitch(semis)
        n = 48000
        raw = (0.2 * signal.sawtooth(2 * np.pi * f * np.arange(n) / 48000)).astype(np.float32)
        out = _stream(streamer, raw)
        first = np.flatnonzero(np.abs(out) > 1e-6)
        assert first.size, "nothing was converted"
        # The first converted chunk fades in from exact zero (raised-cosine head), so its leading samples can sit just
        # under 1e-6: everything before the first non-zero sample must be exact silence, never the microphone.
        onset = int(np.flatnonzero(out)[0])
        assert onset <= first[0] and not out[:onset].any()
        assert onset >= eng.ONNXVoiceStreamer.CHUNK_SAMPLES - 256  # it cannot be ready before one chunk was heard
        assert len(out) - first[0] > 2 * eng.ONNXVoiceStreamer.HOP_SAMPLES
        want = f * 2 ** (semis / 12)
        assert abs(streamed_freq(out, first[0]) - want) / want < 0.02
        assert streamer.error_count == 0, streamer.last_error
        preroll_ms = streamer._out_ring.preroll * 1000.0 / 48000
        assert eng.ONNXVoiceStreamer.PREROLL_MIN_MS <= preroll_ms <= eng.ONNXVoiceStreamer.PREROLL_MAX_MS
        assert streamer.convert_ms > 0.0 and streamer.delay_ms() == pytest.approx(180.0 + preroll_ms + streamer.convert_ms)
    finally:
        streamer.unload()
    assert streamer.delay_ms() == 0.0 and streamer.convert_ms == 0.0


def test_ai_voice_starts_a_pre_roll_after_the_first_hop_not_a_whole_hop_later(onnx_models):
    """The output used to wait until two hops were queued: 340 ms behind the mic plus the conversion, with any model.
    It now starts a pre-roll (60-160 ms, sized from the conversion times) after the first hop: about 100 ms sooner
    with a fast model."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        assert streamer._out_ring.preroll == int(eng.ONNXVoiceStreamer.PREROLL_MIN_MS * 48)  # the stand-in is fast
        n = 48000
        raw = (0.2 * signal.sawtooth(2 * np.pi * 150 * np.arange(n) / 48000)).astype(np.float32)
        out = _stream(streamer, raw)
        onset = int(np.flatnonzero(out)[0])
        chunk, hop = eng.ONNXVoiceStreamer.CHUNK_SAMPLES, eng.ONNXVoiceStreamer.HOP_SAMPLES
        assert onset >= chunk + streamer._out_ring.preroll - 256
        assert onset < chunk + hop - 2400, onset  # at least 50 ms sooner than the old 340 ms
        assert np.abs(out[-4800:]).max() > 0.05  # and it keeps flowing
    finally:
        streamer.unload()


def test_a_chunk_is_picked_up_as_soon_as_it_is_complete(onnx_models):
    """The worker looked for new speech with Event.wait(0.005), which takes 16 ms on Windows: chunks were converted up to
    that much later, out of the margin that covers slow conversions."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        waited, real = [], streamer._in_ring.peek_chunk

        def peek(n):
            waited.append(time.perf_counter() - written[0])
            return real(n)

        streamer._in_ring.peek_chunk = peek
        written = [0.0]
        for k in range(30):
            time.sleep(0.02 + 0.0007 * k)  # at any moment of the worker's rounds
            written[0] = time.perf_counter()
            streamer._in_ring.write(np.zeros(streamer.CHUNK_SAMPLES if k == 0 else streamer.HOP_SAMPLES, np.float32))
            deadline = time.monotonic() + 5
            while len(waited) <= k and time.monotonic() < deadline:
                time.sleep(0.001)
        assert len(waited) == 30
        assert np.median(waited) < 0.0065 and sorted(waited)[-4] < 0.011, waited
    finally:
        streamer.unload()


def test_slow_conversions_widen_the_pre_roll():
    streamer = eng.ONNXVoiceStreamer(48000)
    streamer.is_rvc = True  # (another kind of model has a smaller margin)
    lo, hi = eng.ONNXVoiceStreamer.PREROLL_MIN_MS, eng.ONNXVoiceStreamer.PREROLL_MAX_MS
    streamer._update_preroll(5.0)
    assert streamer._out_ring.preroll == int(lo * 48)
    streamer._update_preroll(80.0)
    assert streamer._out_ring.preroll == int((1.3 * 80.0 + 15.0) * 48)
    streamer._update_preroll(400.0)
    assert streamer._out_ring.preroll == int(hi * 48)  # never more than the old fixed margin
    for _ in range(400):
        streamer._update_preroll(5.0)  # a spike long ago is forgotten
    assert streamer._out_ring.preroll == int(lo * 48)


def test_worker_goes_quiet_after_speech_and_fades(onnx_models):
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        for _ in range(ITERATIONS // 4 or 1):
            speech = (0.2 * signal.sawtooth(2 * np.pi * 150 * np.arange(24000) / 48000)).astype(np.float32)
            silence = np.zeros(48000, np.float32)
            out = _stream(streamer, np.concatenate([speech, silence]))
            assert np.abs(out[24000:36000]).max() > 0.05  # the hangover keeps the end of the word
            assert np.abs(out[-4800:]).max() < 1e-6       # then silence
    finally:
        streamer.unload()


@pytest.mark.parametrize("seed", SEEDS)
def test_first_word_after_a_pause_starts_at_its_level(seed):
    """A silent chunk leaves the envelope gain at 0. The next chunk's gain used to ramp up from 0 across all of its
    180 ms, on top of the 20 ms fade-in of its head: the first syllable after every pause came out at a fraction of
    its level. It now starts at its own gain, like any chunk after speech."""
    rng = np.random.default_rng(seed)
    n = eng.ONNXVoiceStreamer.CHUNK_SAMPLES
    f = float(rng.uniform(90, 300))
    level = float(rng.uniform(0.05, 0.3))
    t = np.arange(n) / 48000
    chunk = (level * signal.sawtooth(2 * np.pi * f * t)).astype(np.float32)
    synth = (level * np.sin(2 * np.pi * f * t)).astype(np.float32)
    rms = float(np.sqrt(np.mean(chunk * chunk)))
    pitch = np.full((1, 18), 60, np.int64)
    window = slice(eng.ONNXVoiceStreamer.OVERLAP_SAMPLES, 4 * eng.ONNXVoiceStreamer.OVERLAP_SAMPLES)  # 20-80 ms in

    def level_of(streamer):
        y = streamer._apply_bio_acoustics(synth.copy(), chunk, pitch, rms)
        return float(np.sqrt(np.mean(y[window] ** 2)))

    after_pause = eng.ONNXVoiceStreamer(48000)
    after_pause._prev_env_gain = 0.0  # what a silent chunk leaves
    talking = eng.ONNXVoiceStreamer(48000)
    level_of(talking)  # one chunk of speech before: its gain is settled
    steady = level_of(talking)
    first = level_of(after_pause)
    assert first > 0.85 * steady, (first, steady)


@pytest.mark.parametrize("seed", SEEDS)
def test_reloading_never_leaves_two_workers(onnx_models, seed):
    """The old shared stop event let a worker still inside a slow inference run on after a reload, next to the new
    one, both consuming the same SPSC ring."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    real_convert = streamer._convert
    gate = threading.Event()

    def slow_convert(chunk):
        gate.wait(1.0)  # hold the first worker inside "inference"
        return real_convert(chunk)

    streamer._convert = slow_convert
    try:
        streamer.process_into(np.full(eng.ONNXVoiceStreamer.CHUNK_SAMPLES + 256, 0.1, np.float32))
        time.sleep(0.05 + 0.002 * (seed % 5))
        old_worker = streamer._worker_thread
        streamer._start_worker()  # what a reload does
        gate.set()
        old_worker.join(2.0)
        assert not old_worker.is_alive()
        workers = [t for t in threading.enumerate() if t.name == "vcomms-rvc-worker" and t.is_alive()]
        assert workers == [streamer._worker_thread]
    finally:
        streamer.unload()
    time.sleep(0.05)
    assert streamer._worker_thread is None


def test_load_resets_the_rings_before_the_callback_is_let_in(onnx_models, monkeypatch):
    """The callback writes the input ring and reads the output ring whenever the streamer is active. Loading a model
    used to switch it active first and reset both rings after, under a callback that could be halfway through a read:
    its stale cursor then left the output ring "emptier than empty" and the AI voice silent for minutes."""
    streamer = eng.ONNXVoiceStreamer(48000)
    seen = []
    real_reset = eng.WaitFreeSpscRingBuffer.reset

    def recording_reset(ring):
        if ring is streamer._in_ring or ring is streamer._out_ring:
            seen.append(streamer.active)
        real_reset(ring)

    monkeypatch.setattr(eng.WaitFreeSpscRingBuffer, "reset", recording_reset)
    try:
        for model in ("rvc_okada", "rvc_webui", "rvc_okada"):  # a first load, then switching models while "running"
            assert streamer.load_model(str(onnx_models[model]))[0]
            assert streamer.active
        assert seen and not any(seen), seen
    finally:
        streamer.unload()


def test_worker_recovers_when_its_input_cursor_raced_a_reset(onnx_models):
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        streamer._in_ring._read_pos = streamer._in_ring._write_pos + 3_000_000  # ~1 minute ahead of the writer
        speech = (0.2 * signal.sawtooth(2 * np.pi * 150 * np.arange(48000) / 48000)).astype(np.float32)
        out = _stream(streamer, speech)
        assert np.abs(out[-4800:]).max() > 0.05, "the worker is still waiting for the writer to catch up"
        assert streamer.error_count == 0, streamer.last_error
    finally:
        streamer.unload()


def test_worker_records_errors_instead_of_hiding_them(onnx_models):
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]

    def broken(_chunk, **_kwargs):
        raise RuntimeError("GPU lost")

    streamer._convert = broken
    try:
        # a voiced tone, so the silence gate hands the chunk to the (broken) model instead of muting it
        n = eng.ONNXVoiceStreamer.CHUNK_SAMPLES + 256
        voiced = (0.2 * signal.sawtooth(2 * np.pi * 150 * np.arange(n) / 48000)).astype(np.float32)
        streamer.process_into(voiced)
        deadline = time.time() + 2
        while streamer.error_count == 0 and time.time() < deadline:
            time.sleep(0.01)
        assert streamer.error_count >= 1 and "GPU lost" in streamer.last_error
        assert streamer._worker_thread.is_alive()  # it keeps going
    finally:
        streamer.unload()


@pytest.mark.parametrize("seed", SEEDS)
def test_unload_is_quick_and_complete(onnx_models, seed):
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_webui" if seed % 2 else "rvc_okada"]))[0]
    t0 = time.perf_counter()
    streamer.unload()
    assert time.perf_counter() - t0 < 0.5
    assert not streamer.active and streamer.session is None and streamer.hubert_session is None
    assert streamer._rvc_inputs == [] and not streamer.is_rvc
    x = np.ones(256, np.float32)
    streamer.process_into(x)  # unloaded: leaves the block alone (the DSP chain decides to mute)
    assert np.all(x == 1)


def test_worker_mutes_non_finite_model_output(onnx_models):
    """NaN from the generator is dropped in the worker, so the callback's filter states never see it."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    real_convert = streamer._convert

    def nan_convert(chunk, **kwargs):
        y = real_convert(chunk, **kwargs)
        y[100:200] = np.nan
        return y

    streamer._convert = nan_convert
    try:
        n = 48000
        raw = (0.2 * signal.sawtooth(2 * np.pi * 150 * np.arange(n) / 48000)).astype(np.float32)
        out = _stream(streamer, raw)
        assert np.all(np.isfinite(out))
        assert streamer.error_count >= 1 and "Non-finite" in streamer.last_error
        assert streamer._worker_thread.is_alive()
    finally:
        streamer.unload()


def test_a_stopped_worker_never_writes_into_the_new_workers_ring(onnx_models):
    """A reload gives up joining the old worker after 0.2 s. If that worker was past inference (in the post-processing)
    it must not write its chunk into the output ring the new worker now owns."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    real_bio = streamer._apply_bio_acoustics
    entered, gate = threading.Event(), threading.Event()

    def slow_bio(*args):
        entered.set()
        gate.wait(2.0)
        return real_bio(*args)

    streamer._apply_bio_acoustics = slow_bio
    try:
        n = eng.ONNXVoiceStreamer.CHUNK_SAMPLES + 256
        streamer.process_into((0.2 * signal.sawtooth(2 * np.pi * 150 * np.arange(n) / 48000)).astype(np.float32))
        assert entered.wait(2.0)
        old_worker = streamer._worker_thread
        streamer._start_worker()  # what a reload does: the old worker is still held inside post-processing
        written = streamer._out_ring._write_pos
        gate.set()
        old_worker.join(2.0)
        assert not old_worker.is_alive()
        assert streamer._out_ring._write_pos == written
    finally:
        gate.set()
        streamer.unload()


def test_worker_drops_a_backlog_instead_of_building_latency(onnx_models):
    """When inference stalls (GPU hiccup) the microphone keeps arriving. Once more than four hops are queued the worker
    must jump to the newest audio, not convert the whole backlog and stay seconds behind for the rest of the match."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    real_convert = streamer._convert
    gate, entered = threading.Event(), threading.Event()
    calls = {"n": 0}

    def stalling_convert(chunk, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            entered.set()
            gate.wait(2.0)
        return real_convert(chunk, **kwargs)

    streamer._convert = stalling_convert
    hop, chunk = eng.ONNXVoiceStreamer.HOP_SAMPLES, eng.ONNXVoiceStreamer.CHUNK_SAMPLES
    voice = (0.2 * signal.sawtooth(2 * np.pi * 150 * np.arange(48000 * 2) / 48000)).astype(np.float32)
    try:
        streamer.process_into(voice[:chunk].copy())
        assert entered.wait(2.0)
        for i in range(chunk, len(voice) - 256, 256):  # ~1.8 s more arrives while the worker is stuck
            streamer.process_into(voice[i : i + 256].copy())
        assert streamer._in_ring.available_read() > hop * 4
        gate.set()
        deadline = time.time() + 3.0
        while streamer._in_ring.available_read() >= chunk and time.time() < deadline:
            time.sleep(0.01)
        # the backlog went in one jump: one or two chunks were converted after the stall, not the ~11 queued
        assert streamer._in_ring.available_read() < chunk
        assert calls["n"] <= 4
        assert streamer.error_count == 0, streamer.last_error
    finally:
        gate.set()
        streamer.unload()


def test_queued_voice_is_dropped_after_a_pause_in_feeding(onnx_models):
    """Mute, bypass or switching the AI voice off stops the callback feeding the pipeline while converted speech is
    still queued for output. Resuming must not play that old speech (it could be from minutes ago)."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        speech = (0.2 * signal.sawtooth(2 * np.pi * 150 * np.arange(48000) / 48000)).astype(np.float32)
        out = _stream(streamer, speech)
        assert np.abs(out[-4800:]).max() > 0.05  # converted speech is flowing
        time.sleep(0.05)
        assert streamer._out_ring.available_read() > 0  # and some of it is still queued
        time.sleep(eng.ONNXVoiceStreamer.STALE_OUTPUT_S + 0.1)  # the pause (muted)
        resumed = _stream(streamer, np.zeros(24000, np.float32))
        # neither queued output nor the unconverted speech still waiting in the input ring may come out after a pause
        assert np.abs(resumed).max() < 1e-6, np.abs(resumed).max()
        # a normal, continuous stream is unaffected (blocks every ~4 ms never count as a pause)
        assert streamer.error_count == 0
    finally:
        streamer.unload()


def test_ai_pitch_track_has_no_fixed_rate_vibrato():
    """The AI voice's pitch track got a steady 4.8 Hz + 1.9 Hz sine "tremor" added on top of the speaker's own pitch
    movement: a periodic wobble no speaking voice has. Only the irregular micro-jitter may remain, so a perfectly
    steady input pitch must come out without a spectral line at either rate."""
    streamer = eng.ONNXVoiceStreamer(48000)
    streamer.current_pitch_semitones = 0.0
    track = []
    for _ in range(200):  # 36 s of 10 ms frames
        f0, _ = streamer._humanize_f0_and_coarse(np.full((1, 18), 200.0, np.float32), 0.03)
        track.append(f0.ravel())
    dev = np.log2(np.concatenate(track) / 200.0) * 12.0  # semitones
    assert np.std(dev) < 0.1  # the jitter stays small (~0.05 st)
    power = np.abs(np.fft.rfft(dev - dev.mean())) ** 2
    freqs = np.fft.rfftfreq(len(dev), 0.010)
    for rate in (4.8, 1.9):
        k = int(np.argmin(np.abs(freqs - rate)))
        assert power[k - 1 : k + 2].max() < 12.0 * np.median(power[(freqs > 0.5) & (freqs < 10.0)])


def tone_spectrum(y):
    """dB of each 1/len bin of ``y``, relative to a full-scale sine."""
    w = np.hanning(len(y))
    return 20.0 * np.log10(np.abs(np.fft.rfft(y * w)) / (w.sum() / 2.0) + 1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_voices_trained_at_32_or_40_khz_keep_their_treble(seed):
    """Linear interpolation to 48 kHz took 3.5 dB off a 40 kHz voice at 15 kHz and mirrored its treble: an "s" at
    10 kHz came with a second one at 18 kHz, 18 dB under it."""
    rnd = np.random.default_rng(seed)
    rate = (32000, 40000, 44100)[seed % 3]
    freq = float(rnd.uniform(3000.0, 0.40 * rate))
    n, length = int(round(rate * 0.26)), 12480  # the generator's 26 frames
    x = np.sin(2.0 * np.pi * freq * np.arange(n) / rate + rnd.uniform(0, 6)).astype(np.float32)
    y = eng.ONNXVoiceStreamer._to_engine_rate(x, length)
    assert len(y) == length and y.dtype == np.float32
    levels = tone_spectrum(y[960:-960])
    k = int(round(freq * (length - 1920) / 48000.0))
    assert levels[k - 2 : k + 3].max() > -2.0  # (the window's bins cost up to 1.4 dB)
    levels[k - 8 : k + 9] = -200.0
    assert levels.max() < -45.0, "the voice's treble came back mirrored"
    at = np.arange(2000, 4000)  # and in time with the input: sample k of the output is sample k * rate / 48000 of it
    phase = np.angle(np.sum(y[at] * np.exp(-2j * np.pi * freq * at / 48000.0)))
    at = np.arange(int(2000 * rate / 48000), int(4000 * rate / 48000))
    was = np.angle(np.sum(x[at] * np.exp(-2j * np.pi * freq * at / rate)))
    assert abs(np.angle(np.exp(1j * (phase - was)))) < 0.1


def test_the_engines_own_rate_and_odd_lengths_are_left_alone():
    x = np.random.default_rng(1).standard_normal(12480).astype(np.float32)
    assert eng.ONNXVoiceStreamer._to_engine_rate(x, 12480) is x
    for n in (10399, 10401, 8300, 5000, 1):  # a few samples short or long, or a rate no voice has
        y = eng.ONNXVoiceStreamer._to_engine_rate(x[:n], 12480)
        assert len(y) == 12480 and np.isfinite(y).all() and y.dtype == np.float32
    assert len(eng.ONNXVoiceStreamer._to_engine_rate(x[:0], 12480)) == 0


def _word_starts(streamer, seconds, before=None):
    """Half a second of voice every second, in real time: how many ms after the start of each second it comes out, and
    how many ms of it there are."""
    t = np.arange(48000 * seconds) / 48000.0
    x = (0.2 * signal.sawtooth(2 * np.pi * 150 * t) * ((t % 1.0) < 0.5)).astype(np.float32)
    out, start = np.zeros(len(x) + 48000, np.float32), time.perf_counter()
    for i in range(0, len(out) - 255, 256):
        if before is not None:
            before(i / 48000.0)
        time.sleep(max(0.0, start + i / 48000.0 - time.perf_counter()))
        block = np.zeros(256, np.float32)
        block[: len(x[i : i + 256])] = x[i : i + 256]
        streamer.process_into(block)
        out[i : i + 256] = block
    loud = np.abs(out[: len(out) // 48 * 48]).reshape(-1, 48).max(axis=1) > 0.02
    edges = np.flatnonzero(np.diff(np.concatenate([[0], loud, [0]])))
    words = [[a, b] for a, b in zip(edges[::2], edges[1::2])]
    for k in range(len(words) - 1, 0, -1):  # (a crossfade between two chunks may dip)
        if words[k][0] - words[k - 1][1] < 60:
            words[k - 1][1] = words.pop(k)[1]
    return [int(a) for a, _b in words], [int(b - a) for a, b in words]


def test_the_voice_catches_up_after_the_gpu_stalled(onnx_models):
    """A game loading a map held the GPU for 0.4 s: the AI voice ran half a second later from then on, for the rest of the
    match."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    real, stalls = streamer._convert, [0.4]
    try:
        def convert(*args, **kwargs):
            if clock[0] > 1.25 and stalls:
                time.sleep(stalls.pop())
            return real(*args, **kwargs)

        clock = [0.0]
        streamer._convert = convert
        starts, lengths = _word_starts(streamer, 6, lambda t: clock.__setitem__(0, t))
        assert not stalls and streamer.error_count == 0
        first, last = starts[0], starts[-1] - 5000
        assert first < 300 and last < first + 150, (starts, lengths)  # (the margin itself is up to 100 ms wider now)
        assert all(420 < n < 700 for n in (lengths[0], *lengths[-3:])), lengths  # a pause got shorter, no word did
    finally:
        streamer.unload()


def test_the_quicker_voice_is_switched_while_you_talk(onnx_models):
    """The AI voice ran a quarter of a second behind the mic, whatever the graphics card. With the switch in Settings on
    it converts 80 ms at a time instead of 160, and comes out that much sooner. The model stays loaded."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        assert streamer.hop_samples == 7680 and streamer.quick_fits
        host, usual = streamer._host, streamer.delay_ms()
        plan = [(2.7, True), (5.7, False)]

        def switch(t):
            if plan and t >= plan[0][0]:
                streamer.set_quick(plan.pop(0)[1])

        starts, lengths = _word_starts(streamer, 9, switch)
        assert streamer.error_count == 0, streamer.last_error
        assert len(starts) == 9, starts
        behind = [start - 1000 * k for k, start in enumerate(starts)]
        slow, quick = behind[:3] + behind[6:], behind[3:6]
        assert max(quick) < min(slow) - 40 and np.mean(slow) - np.mean(quick) > 60, behind
        assert all(420 < n < 700 for n in lengths), lengths  # no word lost its start, its end or anything between
        assert streamer._host is host and streamer.hop_samples == 7680 and streamer.delay_ms() < usual + 30
    finally:
        streamer.unload()


@pytest.mark.parametrize("seed", SEEDS[:2])
def test_the_quicker_voice_has_the_right_pitch_and_no_gaps(onnx_models, seed):
    rng = np.random.default_rng(seed)
    streamer = eng.ONNXVoiceStreamer(48000)
    streamer.set_quick(True)  # (kept through a load)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        f, semis = float(rng.uniform(100, 280)), float(rng.uniform(-5, 5))
        streamer.set_pitch(semis)
        raw = (0.2 * signal.sawtooth(2 * np.pi * f * np.arange(48000) / 48000)).astype(np.float32)
        out = _stream(streamer, raw)
        first = int(np.flatnonzero(np.abs(out) > 1e-6)[0])
        assert streamer.error_count == 0 and streamer.fell_behind == 0, streamer.last_error
        assert 4800 - 256 <= first < 7680 + 2880, first
        assert streamer.delay_ms() == pytest.approx(
            100.0 + streamer._out_ring.preroll / 48.0 + streamer.convert_ms
        )
        steady = out[first + 960 :]
        steady = steady[: len(steady) // 480 * 480].reshape(-1, 480)
        level = np.sqrt(np.mean(steady * steady, axis=1))
        assert level.min() > 0.3 * np.median(level)
        want = f * 2 ** (semis / 12)
        middles = [out[a + 1400 : a + 3440] for a in range(first, len(out) - 3840, 3840)]
        assert abs(np.median([tone_freq(m) for m in middles]) - want) / want < 0.03
    finally:
        streamer.unload()


def test_a_pc_too_slow_for_the_quicker_voice_keeps_the_usual_one(onnx_models, monkeypatch):
    """Found out at loading, or later, when a game leaves too little of the graphics card: then after three gaps in a
    minute. Switched off and on again, it is tried once more."""
    model = str(onnx_models["rvc_okada"])
    s = eng.ONNXVoiceStreamer(48000)
    s.set_quick(True)
    monkeypatch.setattr(eng.ONNXVoiceStreamer, "QUICK_CONVERT_MS", 0.001)
    assert s.load_model(model)[0] and s.quick and not s.quick_fits and s.hop_samples == 7680
    monkeypatch.undo()
    assert s.load_model(model)[0] and s.quick_fits and s.hop_samples == 3840
    try:
        real, slow = s._convert, [0.12]

        def convert(*args, **kwargs):
            time.sleep(slow[0])
            return real(*args, **kwargs)

        s._convert = convert
        voice = (0.2 * signal.sawtooth(2 * np.pi * 150 * np.arange(36000) / 48000.0)).astype(np.float32)
        for times in (1, 2, 3):
            assert s.hop_samples == 3840 and s.quick_fits
            s._in_ring.write(voice)  # three quarters of a second of speech at once
            deadline = time.monotonic() + 10
            while s.fell_behind < times and time.monotonic() < deadline:
                time.sleep(0.005)
        deadline = time.monotonic() + 10
        while s._in_ring.available_read() >= 8640 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert s.fell_behind == 3 and not s.quick_fits and s.hop_samples == 7680 and s.too_slow() == ""
        assert s._out_ring._target_cushion == 7680 and len(s._ctx_16k) in (1280, 10240, 29120)
        s.set_quick(False)
        s.set_quick(True)
        assert not s.quick_fits  # the last conversion took 120 ms: not now
        slow[0] = 0.0
        s._in_ring.write(voice)
        deadline = time.monotonic() + 10
        while s.convert_ms > 40.0 and time.monotonic() < deadline:
            time.sleep(0.005)
        s.set_quick(False)
        s.set_quick(True)
        assert s.quick_fits
        s.process_into(np.zeros(256, np.float32))
        deadline = time.monotonic() + 10
        while s.hop_samples != 3840 and time.monotonic() < deadline:
            time.sleep(0.005)
        assert s.hop_samples == 3840 and s.error_count == 0, s.last_error
    finally:
        s.unload()


def test_the_quicker_voice_is_only_for_rvc_voices(onnx_models):
    """Any other model converts 21 ms at a time already."""
    s = eng.ONNXVoiceStreamer(48000)
    s.set_quick(True)
    assert s.load_model(str(onnx_models["direct"]))[0]
    try:
        assert s.hop_samples == s.DIRECT_HOP and s._out_ring._target_cushion == s.DIRECT_HOP
    finally:
        s.unload()


def _hitching(streamer, at, ms):
    """Conversions of the stand-in take ``ms`` at the times ``at`` (seconds of _word_starts), 20 otherwise."""
    clock, left, real = [0.0], list(at), streamer._convert

    def convert(*args, **kwargs):
        slow = bool(left) and clock[0] >= left[0]
        if slow:
            left.pop(0)
        time.sleep((ms if slow else 20.0) / 1000.0)
        return real(*args, **kwargs)

    streamer._convert = convert
    return lambda t: clock.__setitem__(0, t)


@pytest.mark.parametrize("quick", [False, True])
def test_a_graphics_card_that_hitches_again_and_again_breaks_two_words_not_every_one(onnx_models, monkeypatch, quick):
    """Each pause cut the margin down again, so every hitch left a hole of 0.2 s in a word."""
    monkeypatch.setattr(eng.ONNXVoiceStreamer, "HITCH_APART_S", 0.5, raising=False)
    monkeypatch.setattr(eng.ONNXVoiceStreamer, "PEAK_DECAY", 0.4)  # (5 s of speech are a few chunks here)
    monkeypatch.setitem(eng.ONNXVoiceStreamer.QUICK_SIZES, "PEAK_DECAY", 0.6)
    streamer = eng.ONNXVoiceStreamer(48000)
    streamer.set_quick(quick)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        tell = _hitching(streamer, [k + 0.35 for k in range(1, 11, 2)], 140.0)
        starts, _lengths = _word_starts(streamer, 11, tell)
        assert streamer.error_count == 0 and streamer.fell_behind == 0
        assert len(starts) <= 11 + 2, starts  # (a hole makes two pieces of a word)
        assert starts[-1] - 10000 < (450 if quick else 530), starts  # and it is not later than that takes
    finally:
        streamer.unload()


def test_the_wider_margin_is_kept_for_a_while_only():
    s = eng.ONNXVoiceStreamer(48000)
    s.is_rvc = True
    s._update_preroll(20.0)
    usual = s._out_ring.preroll
    s._note_hitch(40.0)
    s._note_hitch(130.0)
    s._note_hitch(200.0)  # the same hitch: it slowed two chunks
    assert s._margin_to_keep() == usual == int(60 * 48)  # once in a while: not worth being late for
    at, slowest, again = s._hitch
    s._hitch = (at - 60.0, slowest, again)
    s._note_hitch(90.0)
    assert s._margin_to_keep() == int(215 * 48)  # twice in a minute: covers the slowest of them
    s._note_hitch(5000.0)
    assert s._margin_to_keep() == int(250 * 48)  # never more than that
    at, slowest, again = s._hitch
    s._hitch = (at - s.HITCH_HOLD_S - 1.0, slowest, again)
    assert s._margin_to_keep() == usual
    s._note_hitch(70.0)
    assert s._margin_to_keep() == usual


def test_the_quicker_voice_loses_no_speech_when_the_gpu_stalls(onnx_models):
    """It kept only half as much waiting speech as the usual voice: 0.4 s without the graphics card cost a quarter of a
    second of what was said, and three of them in a minute switched it off."""
    streamer = eng.ONNXVoiceStreamer(48000)
    streamer.set_quick(True)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        _starts, lengths = _word_starts(streamer, 5, _hitching(streamer, [2.2], 420.0))
        assert streamer.fell_behind == 0 and streamer.error_count == 0
        assert sum(lengths) > 5 * 500 - 60, lengths
    finally:
        streamer.unload()
