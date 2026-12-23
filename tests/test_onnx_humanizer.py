from __future__ import annotations

import time
import numpy as np
import pytest

import engine as eng


def test_onnx_context_and_phase_locked_splice(onnx_models):
    streamer = eng.ONNXVoiceStreamer(sample_rate=48000)
    ok, msg = streamer.load_model(str(onnx_models["rvc_webui"]))
    assert ok, msg

    t = np.arange(streamer.CHUNK_SAMPLES * 3, dtype=np.float32) / 48000.0
    carrier = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    prev_tail = None
    outputs = []
    for k in range(2):
        start = k * streamer.HOP_SAMPLES
        chunk = carrier[start : start + streamer.CHUNK_SAMPLES]
        synth = streamer._convert(chunk, prev_tail=prev_tail)
        assert len(synth) == streamer.CHUNK_SAMPLES
        assert np.all(np.isfinite(synth))
        if prev_tail is not None:
            # Verify positive phase coherence between prev_tail and phase-locked synth head
            corr = float(np.dot(prev_tail, synth[: streamer.OVERLAP_SAMPLES]))
            assert corr > 0.0, "Phase-locked WSOLA splice failed to align glottal phase!"
        prev_tail = synth[streamer.HOP_SAMPLES : streamer.CHUNK_SAMPLES].copy()
        outputs.append(synth)

    streamer.unload()


def _rising_zero_crossings(y):
    z = np.flatnonzero((y[:-1] < 0) & (y[1:] >= 0))
    return z + (-y[z]) / (y[z + 1] - y[z])


def test_each_chunks_features_are_its_own_at_its_own_time(onnx_models):
    """A chunk's features start 80 ms before it (the causal context), so the previous chunk's last HuBERT frame lies
    80 ms after this chunk's first one. Blending the two "for continuity" put a quarter of the sound from 80 ms later
    into every chunk's first frame. The generator now gets exactly HuBERT's frames, upsampled, whatever came before."""
    s = eng.ONNXVoiceStreamer(48000)
    # where the frames sit, from HuBERT's front end (400-sample receptive field, 320 hop) and the 160-sample padding:
    # the previous chunk's last frame against this chunk's first, in 16 kHz samples from the previous chunk's start
    frames = (s.CTX_SAMPLES_16K + s.CHUNK_SAMPLES_16K + 320 - 400) // 320 + 1
    assert 2 * frames == s.TOTAL_FRAMES_100HZ
    prev_last = -s.CTX_SAMPLES_16K + 320 * (frames - 1) + 200 - 160
    this_first = s.HOP_SAMPLES_16K - s.CTX_SAMPLES_16K + 200 - 160
    assert prev_last - this_first == 1280  # 80 ms apart: not neighbours

    rng = np.random.default_rng(3)
    first = rng.standard_normal((1, 13, 768)).astype(np.float32)
    second = rng.standard_normal((1, 13, 768)).astype(np.float32)
    s._interpolate_feats_100hz(first)
    out = s._interpolate_feats_100hz(second)
    assert out.shape == (1, 26, 768)
    assert np.array_equal(out[:, 0::2], second)  # the 50 Hz frames themselves, the first one included
    assert np.allclose(out[:, 1:-1:2], 0.5 * (second[:, :-1] + second[:, 1:]))
    assert np.array_equal(out[:, -1], second[:, -1])
    fresh = eng.ONNXVoiceStreamer(48000)._interpolate_feats_100hz(second)
    assert np.array_equal(out, fresh)  # nothing carries over from the chunk before

    # and through the real streaming path: the generator receives the same features however the stream got here
    assert s.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        s._stop_worker()
        seen = []
        real_feed = s._rvc_feed

        def spy(feats, pitch, nsff0):
            seen.append(np.array(feats, copy=True))
            return real_feed(feats, pitch, nsff0)

        s._rvc_feed = spy
        t = np.arange(s.CHUNK_SAMPLES) / 48000.0
        voice = (0.2 * np.sign(np.sin(2 * np.pi * 150 * t))).astype(np.float32)
        noise = (0.05 * rng.standard_normal(s.CHUNK_SAMPLES)).astype(np.float32)
        s._reset_stream_state()
        s._convert(voice)
        s._ctx_16k[:] = 0.0
        s._convert(noise)                # a different chunk before ...
        s._ctx_16k[:] = 0.0
        s._convert(voice)                # ... does not change what this one is fed
        assert np.array_equal(seen[0], seen[2])
    finally:
        s.unload()


def test_phase_locked_splice_keeps_the_pitch_steady():
    """The splice used to shift the chunk's head into phase with the previous tail and then relax that offset back to
    zero across the chunk: a time warp, which played the middle of every chunk up to a few percent fast or slow. On a
    steady tone the pitch bent by 22 cents on average and up to 61 within each 160 ms chunk (a 6.25 Hz warble). The
    chunk is now read at one constant offset: every period comes out at the model's own length, and the head still
    lines up with the tail."""
    s = eng.ONNXVoiceStreamer(48000)
    rng = np.random.default_rng(3)
    n_full = s.CTX_SAMPLES_48K + s.CHUNK_SAMPLES
    t = np.arange(n_full) / 48000.0
    for _ in range(60):
        f = float(rng.uniform(75, 400))
        harmonics = [(k, float(rng.uniform(0.2, 1.0)) / k, float(rng.uniform(0, 6.28))) for k in range(1, 4)]
        voice = lambda tt, ph: sum(a * np.sin(2 * np.pi * f * k * tt + k * ph + p) for k, a, p in harmonics)
        synth_full = (0.2 * voice(t, float(rng.uniform(0, 6.28)))).astype(np.float32)
        prev_tail = (0.2 * voice(t[: s.OVERLAP_SAMPLES], float(rng.uniform(0, 6.28)))).astype(np.float32)
        y = s._phase_locked_splice(synth_full, prev_tail)
        assert len(y) == s.CHUNK_SAMPLES and y.dtype == np.float32
        # a contiguous piece of the model's output, starting at most MAX_WSOLA_LAG early
        starts = [i for i in range(s.CTX_SAMPLES_48K - s.MAX_WSOLA_LAG, s.CTX_SAMPLES_48K + 1)
                  if np.array_equal(synth_full[i : i + 64], y[:64])]
        assert starts and np.array_equal(synth_full[starts[0] : starts[0] + s.CHUNK_SAMPLES], y)
        fund = (0.2 * np.sin(2 * np.pi * f * t[: s.CHUNK_SAMPLES] + 0.3)).astype(np.float64)  # reference periods
        period = np.diff(_rising_zero_crossings(fund)).mean()
        head = y[: s.OVERLAP_SAMPLES]
        corr = float(np.dot(prev_tail, head)) / float(np.sqrt(np.dot(prev_tail, prev_tail) * np.dot(head, head)))
        assert corr > 0.97, (f, corr)
        lag = s.CTX_SAMPLES_48K - starts[0]
        assert lag <= period + 1, (f, lag, period)  # the nearest in-phase start, not one periods further back


def test_chunk_join_keeps_the_level_of_unrelated_sounds():
    """Consecutive AI chunks were joined with raised-cosine gains that sum to 1: right for two in-phase copies of a
    vowel, but two unrelated pieces (breath, an "s", the generator's noise) dipped 3 dB in the middle of every join, a
    flutter six times a second on every fricative. The join now keeps the expected level for any correlation."""
    s = eng.ONNXVoiceStreamer(48000)
    ov = s.OVERLAP_SAMPLES
    rng = np.random.default_rng(5)
    mid = slice(ov // 2 - 120, ov // 2 + 120)
    ratios = []
    for _ in range(200):
        level = float(rng.uniform(0.01, 0.3))
        tail = (level * rng.standard_normal(ov)).astype(np.float32)
        head = (level * rng.standard_normal(ov)).astype(np.float32)
        joined = s._join_head(tail, head)
        assert joined.shape == (ov,) and joined.dtype == np.float32
        ratios.append(float(np.mean(joined[mid] ** 2)) / level**2)
    assert 0.85 < np.mean(ratios) < 1.25, np.mean(ratios)  # the old join: 0.5 (-3 dB)
    # in phase (a vowel after the splice): exactly the plain crossfade, which keeps the waveform
    t = np.arange(ov) / 48000.0
    tone = (0.2 * np.sin(2 * np.pi * 180.0 * t)).astype(np.float32)
    assert np.allclose(s._join_head(tone, tone.copy()), tone, atol=1e-6)
    # no previous chunk, or a silent one: a fade-in from zero, never a boost
    assert np.allclose(s._join_head(None, tone), tone * s._fade_in)
    quiet = s._join_head(np.zeros(ov, np.float32), tone)
    assert np.allclose(quiet, tone * s._fade_in) and joined[0] == pytest.approx(tail[0], rel=1e-5)


def test_unvoiced_sibilant_preserved_and_callback_realtime(onnx_models):
    dsp = eng.RealTimeDSPChain(sample_rate=48000)
    ok, _ = dsp.onnx_streamer.load_model(str(onnx_models["rvc_okada"]))
    assert ok

    # < 5.33 ms on the audio callback's thread with use_onnx=True. (Measured with tracemalloc on, a block took up to 35 ms
    # late in a long test run: that is the tracing, over 0.5 million objects by then. Without it, 0.5 ms.)
    block = np.zeros(256, dtype=np.float32)
    for _ in range(10):
        dsp.process_block(block, use_onnx=True)

    timings = []
    with eng.audio_thread_priority():  # as in the callback: not the time spent waiting for a game
        for _ in range(500):  # (the 99th percentile of 50 was the slowest one: a single hiccup of the PC)
            t0 = time.perf_counter()
            dsp.process_block(block, use_onnx=True)
            timings.append((time.perf_counter() - t0) * 1000.0)
    dsp.onnx_streamer.unload()  # before the check: a worker left behind fails the tests that count them

    assert np.percentile(timings, 99) < 5.33


def test_upward_shift_sibilant_bypass_stays_finite_and_tracks_the_input():
    """The upward-shift pre-emphasis once ran on a fresh np.empty_like buffer, so uninitialised memory (NaN, 1e38)
    was mixed into every chunk shifted up by more than 1.5 semitones."""
    rng = np.random.default_rng(7)
    streamer = eng.ONNXVoiceStreamer(sample_rate=48000)
    n = streamer.CHUNK_SAMPLES
    for semis in (0.0, 4.0, 9.0):
        streamer._reset_stream_state()
        streamer.set_pitch(semis)
        for _ in range(20):
            noise = (0.05 * rng.standard_normal(n)).astype(np.float32)  # sibilant-like burst, unvoiced
            synth = np.zeros(n, np.float32)
            out = streamer._apply_bio_acoustics(synth, noise, np.ones((1, 18), np.int64), 0.05)
            assert np.all(np.isfinite(out))
            assert np.abs(out).max() < 1.0
            # with a silent generator, all that comes out is the bypassed raw high band: it must be correlated with it
            assert np.abs(out).max() > 1e-3


class OnGPU:
    """A model session that says it runs on a graphics card, notes what it is fed and can take its time."""

    def __init__(self, real, log, delay=0.0):
        self.real, self.log, self.delay = real, log, delay

    def __getattr__(self, name):
        return getattr(self.real, name)

    def get_providers(self):
        return ["DmlExecutionProvider", "CPUExecutionProvider"]

    def run(self, names, feed):
        self.log.append({k: np.array(v, copy=True) for k, v in feed.items()})
        time.sleep(self.delay)
        return self.real.run(names, feed)


def gpu_streamer(monkeypatch, delay=0.0):
    """A streamer whose models claim to run on a GPU, and the logs of what HuBERT and the generator were fed."""
    monkeypatch.setattr(eng.ONNXVoiceStreamer, "_slow_gpu", False)
    s = eng.ONNXVoiceStreamer(48000)
    logs = {"hubert": [], "voice": [], "loads": 0}
    real_open = s._open_session

    def open_session(path, fixed=None):
        logs["loads"] += 1
        if not fixed or "T" in fixed:  # (what the stand-in voices call their length)
            return OnGPU(real_open(path, fixed), logs["voice"], delay)
        return OnGPU(real_open(path, fixed), logs["hubert"])

    s._open_session = open_session
    return s, logs


@pytest.mark.parametrize("gpu, quick", [(True, False), (False, False), (True, True), (False, True)])
def test_hubert_hears_the_sound_right_before_each_chunk(onnx_models, monkeypatch, gpu, quick):
    """80 ms of the past was all HuBERT got to tell sounds apart by. On a GPU it is 640 ms, for 1 ms more per chunk; the
    generator hears 2 s, and HuBERT with it, when it converts that quickly enough. What it hears is the stream itself, no gap or
    repeat, over quiet stretches (which are not converted) too. The quicker voice converts half as much at a time, the
    usual one on a GPU too but hears 40 ms after it, and both models get as much sound as ever: it can be switched while
    they stay loaded."""
    monkeypatch.setattr(eng.ONNXVoiceStreamer, "QUICK_CONVERT_MS", 1e9)
    monkeypatch.setattr(eng.ONNXVoiceStreamer, "SLOW_CONVERT_MS", 1e9)
    s, logs = gpu_streamer(monkeypatch)
    if quick:
        s.set_quick(True)
    if not gpu:
        monkeypatch.setattr(OnGPU, "get_providers", lambda self: ["CPUExecutionProvider"])
    assert s.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        s._stop_worker()
        s._reset_stream_state()
        reads = s._hop_chunk_heard()[2]
        assert (s.hop_samples, reads) == ((3840, 4800) if quick else (3840, 6720) if gpu else (7680, 8640))
        past = (32000 if gpu else 4160) - reads // 3
        assert len(s._ctx_16k) == past
        rng = np.random.default_rng(7)
        hops = 14
        audio = (0.1 * rng.standard_normal(s.HOP_SAMPLES * hops + reads)).astype(np.float32)
        heard = np.concatenate([np.zeros(past, np.float32), audio[::3]])
        for log in (logs["hubert"], logs["voice"]):
            log.clear()
        for k in range(hops):
            chunk = audio[k * s.HOP_SAMPLES : k * s.HOP_SAMPLES + reads]
            if k in (4, 5, 9):  # the gate is shut: remembered, not converted
                s._remember_past(chunk[::3])
                continue
            s._convert(chunk, audio_16k=chunk[::3])  # (the stream's own samples, so they can be followed)
            fed = logs["hubert"][-1]["source"].ravel()
            at = k * s.HOP_SAMPLES_16K
            assert np.array_equal(fed[:-80], heard[at : at + past + reads // 3]), k
            assert len(fed) == (32000 if gpu else 4160) + 80
            assert next(v for v in logs["voice"][-1].values() if v.ndim == 3).shape == (1, 200 if gpu else 26, 768)
    finally:
        s.unload()


def test_a_slow_gpu_gets_the_short_past(onnx_models, monkeypatch):
    """A GPU that needs half a hop for every chunk has no time for the longer past: V-COMMS finds out while it loads
    the model, and does not try again with the next one."""
    monkeypatch.setattr(eng.ONNXVoiceStreamer, "SLOW_CONVERT_MS", 60.0)
    s, logs = gpu_streamer(monkeypatch, delay=0.07)
    try:
        ok, message = s.load_model(str(onnx_models["rvc_okada"]))
        assert ok and "RVC" in message and s.active
        assert len(s._ctx_16k) == s.CTX_SAMPLES_16K
        assert logs["hubert"][-1]["source"].shape[-1] == s.CTX_SAMPLES_16K + s.CHUNK_SAMPLES_16K + 80
        loads = logs["loads"]
        assert s.load_model(str(onnx_models["rvc_okada"]))[0] and logs["loads"] == loads + 3
    finally:
        s.unload()


def test_one_slow_moment_is_not_a_slow_gpu(onnx_models, monkeypatch):
    monkeypatch.setattr(eng.ONNXVoiceStreamer, "SLOW_CONVERT_MS", 60.0)
    s, logs = gpu_streamer(monkeypatch)
    real, runs = s._convert, []

    def convert(chunk):
        runs.append(1)
        time.sleep(0.07 if len(runs) == 2 else 0.0)
        return real(chunk)

    s._convert = convert
    try:
        assert s.load_model(str(onnx_models["rvc_okada"]))[0]
        assert len(s._ctx_16k) == s.HUBERT_PAST_16K and logs["loads"] == 3
    finally:
        s.unload()
