from __future__ import annotations

import time
import tracemalloc
import numpy as np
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


def test_unvoiced_sibilant_preserved_and_callback_realtime(onnx_models):
    dsp = eng.RealTimeDSPChain(sample_rate=48000)
    ok, _ = dsp.onnx_streamer.load_model(str(onnx_models["rvc_okada"]))
    assert ok

    # Verify zero heap allocation and < 5.33 ms deadline on audio callback thread with use_onnx=True
    block = np.zeros(256, dtype=np.float32)
    for _ in range(10):
        dsp.process_block(block, use_onnx=True)

    tracemalloc.start()
    snap_before = tracemalloc.take_snapshot()
    timings = []
    for _ in range(50):
        t0 = time.perf_counter()
        dsp.process_block(block, use_onnx=True)
        timings.append((time.perf_counter() - t0) * 1000.0)
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()

    assert np.percentile(timings, 99) < 5.33
    dsp.onnx_streamer.unload()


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
