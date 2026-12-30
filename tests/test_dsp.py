"""The real-time DSP blocks of engine.py, each run for every seed in SEEDS (20 by default)."""

from __future__ import annotations

import gc
import tracemalloc
from contextlib import contextmanager
from dataclasses import asdict

import numpy as np
import pytest
from scipy import signal

import engine as eng
from conftest import SEEDS

SR = 48000


@contextmanager
def traced_peak():
    """Peak bytes allocated inside the block. The garbage collector is paused for the measurement: a collection that
    happened to start inside it (finalizing objects other tests left behind) used to be counted against the code under
    test and failed these tests at random. (No gc.collect() first: it empties the interpreter's free lists, and refilling
    them would be counted instead.)"""
    gc.disable()
    result = {}
    tracemalloc.start()
    try:
        yield result
    finally:
        result["peak"] = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        gc.enable()


def tone(freq, n, sr=SR, amp=0.3, phase=0.0):
    return (amp * np.sin(2 * np.pi * freq * np.arange(n) / sr + phase)).astype(np.float32)


def random_params(rng) -> eng.VoiceParameters:
    values = {k: float(rng.uniform(lo, hi)) for k, (lo, hi) in eng.PARAM_RANGES.items()}
    return eng.VoiceParameters(name="random", **values)


# ------------------------------------------------------------------------------------------------ Pade tanh
@pytest.mark.parametrize("seed", SEEDS)
def test_pade_tanh_matches_formula_and_stays_bounded(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, eng.MAX_BLOCK_SIZE))
    x = (rng.standard_normal(n) * rng.uniform(0.1, 10)).astype(np.float32)
    ref = np.clip(x.astype(np.float64), -3, 3)
    ref = ref * (27 + ref**2) / (27 + 9 * ref**2)
    y = x.copy()
    eng.fast_pade_tanh_inplace(y, np.empty(n, np.float32), np.empty(n, np.float32))
    assert y.dtype == np.float32
    assert np.allclose(y, ref, atol=1e-6)
    assert np.all(np.abs(y) <= 1.0 + 1e-6)
    assert np.max(np.abs(y - np.tanh(np.clip(x, -3, 3)))) < 0.025  # a close tanh approximation
    order = np.argsort(x)
    assert np.all(np.diff(y[order]) >= -1e-6)  # monotonic


# ------------------------------------------------------------------------------------------------ SPSC ring buffer
@pytest.mark.parametrize("seed", SEEDS)
def test_spsc_steady_state_is_a_delayed_copy(seed):
    rng = np.random.default_rng(seed)
    block = int(rng.choice([64, 128, 256, 512]))
    ring = eng.WaitFreeSpscRingBuffer(max_lag_samples=4 * block, target_cushion=block)
    gain = float(rng.uniform(0.1, 1.0))
    stream = (rng.standard_normal(block * 200) * 0.3).astype(np.float32)
    out = np.zeros_like(stream)
    for i in range(200):  # many wraps around the 16384-sample array
        ring.write(stream[i * block : (i + 1) * block], gain=gain)
        ring.read_into(out[i * block : (i + 1) * block])
    assert np.allclose(out, stream * gain, atol=1e-6)


@pytest.mark.parametrize("seed", SEEDS)
def test_spsc_never_invents_samples_under_random_jitter(seed):
    """Random write and read sizes (clock drift, jitter): everything read is silence or a sample that was written, in
    stream order, never one from a lap ago, and the cursors never cross. A second ring fed 1.0 on the same schedule
    reveals the underrun fade factors, so the positions can be recovered exactly."""
    rng = np.random.default_rng(seed)
    ring = eng.WaitFreeSpscRingBuffer(max_lag_samples=1536, target_cushion=512)
    ones = eng.WaitFreeSpscRingBuffer(max_lag_samples=1536, target_cushion=512)
    counter = 1
    last_seen = 0
    for _ in range(400):
        for _ in range(int(rng.integers(0, 3))):
            n = int(rng.integers(1, 2049))
            ring.write(np.arange(counter, counter + n, dtype=np.float64).astype(np.float32))  # value = stream position
            ones.write(np.ones(n, np.float32))
            counter += n
        size = int(rng.integers(1, 2049))  # reads larger than the 512 cushion are the case the drift guard got wrong
        out, factor = np.zeros(size, np.float32), np.zeros(size, np.float32)
        ring.read_into(out)
        ones.read_into(factor)
        live = factor > 0
        pos = np.round(out[live].astype(np.float64) / factor[live])
        assert np.all(pos >= 1), "a sample nobody wrote"
        if pos.size:
            assert np.all(np.diff(pos) == 1), "samples skipped or out of order inside one read"
            assert pos[0] > last_seen, "a sample from the past came back"
            last_seen = pos[-1]
        assert 0 <= ring.available_read() == ones.available_read()


@pytest.mark.parametrize("seed", SEEDS)
def test_spsc_peek_advance_skip(seed):
    rng = np.random.default_rng(seed)
    ring = eng.WaitFreeSpscRingBuffer(capacity=4096)
    data = rng.standard_normal(3000).astype(np.float32)
    start = int(rng.integers(0, 4096))
    ring._write_pos = ring._read_pos = start  # start anywhere, so peeks cross the wrap
    ring.write(data)
    k = int(rng.integers(1, 1000))
    assert np.array_equal(ring.peek_chunk(k), data[:k])
    assert ring.available_read() == 3000
    off = int(rng.integers(0, 1000))
    assert np.array_equal(ring.peek_chunk(k, offset=off), data[off : off + k])
    ring.advance_read(k)
    assert np.array_equal(ring.peek_chunk(10), data[k : k + 10])
    ring.advance_read(10)
    keep = int(rng.integers(1, 500))
    ring.skip_to_latest(keep)
    assert ring.available_read() == keep
    assert np.array_equal(ring.peek_chunk(keep), data[-keep:])


@pytest.mark.parametrize("seed", SEEDS)
def test_spsc_underrun_fades_and_reprimes(seed):
    rng = np.random.default_rng(seed)
    ring = eng.WaitFreeSpscRingBuffer(max_lag_samples=1536, target_cushion=512)
    out = np.zeros(256, np.float32)
    ring.write(np.ones(511, np.float32))
    ring.read_into(out)
    assert not out.any(), "played before the cushion was there"
    ring.write(np.ones(1, np.float32))
    ring.read_into(out)
    assert np.all(out == 1.0)
    partial = int(rng.integers(1, 255))
    ring.read_into(out)  # the last 256 of the cushion: empty now
    ring.write(np.ones(partial, np.float32))
    ring.read_into(out)  # only `partial` there: micro-underrun
    fade = min(16, partial)
    assert np.all(out[: partial - fade] == 1.0)
    assert np.allclose(out[partial - fade : partial], np.linspace(1, 0, fade))
    assert not out[partial:].any()
    assert ring.available_read() == 0
    ring.write(np.ones(256, np.float32))
    ring.read_into(out)  # the audio after the gap fades in instead of starting mid-waveform (a click)
    assert np.allclose(out[:16], np.linspace(0, 1, 16)) and np.all(out[16:] == 1.0)
    ring.write(np.ones(256, np.float32))
    ring.read_into(out)
    assert np.all(out == 1.0)  # once
    for _ in range(101):  # sustained starvation unprimes
        ring.read_into(out)
    assert not ring._primed
    ring.write(np.ones(512, np.float32))
    ring.read_into(out)  # primed again: the first block after the starvation fades in too
    assert np.allclose(out[:16], np.linspace(0, 1, 16)) and np.all(out[16:] == 1.0)
    ring.discard_unread()  # a deliberate restart (new stream) is not a gap
    ring.write(np.ones(512, np.float32))
    ring.read_into(out)
    assert np.all(out == 1.0)


@pytest.mark.parametrize("seed", SEEDS)
def test_spsc_read_cursor_ahead_of_the_writer_heals_at_once(seed):
    """A reset from another thread that races a read in progress leaves the read cursor where the old stream was,
    far ahead of the writer's fresh one. The reader used to wait for the writer to catch up: silence for as long as
    the stream had run before (an hour of play, an hour of silence). It must start again from the writer."""
    rng = np.random.default_rng(seed)
    ring = eng.WaitFreeSpscRingBuffer(max_lag_samples=1536, target_cushion=512)
    block = int(rng.choice([128, 256, 512]))
    ring._read_pos = int(rng.integers(block, 10_000_000))  # what the race leaves behind (writer at 0)
    out = np.zeros(block, np.float32)
    played = False
    for _ in range(8):
        ring.write(np.ones(block, np.float32))
        ring.read_into(out)
        assert 0 <= ring.available_read() <= 1536
        played = played or bool(out.any())
    assert played, "still waiting for the writer to catch up"
    with traced_peak() as m:
        ring._read_pos = ring._write_pos + 5000
        ring.read_into(out)
    assert m["peak"] < 512


@pytest.mark.parametrize("seed", SEEDS)
def test_spsc_preroll_waits_after_the_cushion_then_plays_from_the_start(seed):
    rng = np.random.default_rng(seed)
    block = int(rng.choice([128, 256, 512]))
    preroll = int(rng.integers(0, 6000))
    ring = eng.WaitFreeSpscRingBuffer(capacity=131072, max_lag_samples=48000, target_cushion=7680)
    ring.preroll = preroll
    out = np.zeros(block, np.float32)
    ring.write(np.arange(1, 7680, dtype=np.float32))  # one short of the cushion
    ring.read_into(out)
    assert not out.any()
    ring.write(np.full(1, 7680.0, np.float32))
    silent = 0
    with traced_peak() as m:
        ring.read_into(out)
    assert m["peak"] < 512
    while not out.any():
        silent += 1
        ring.read_into(out)
    assert silent == -(-preroll // block)  # the pre-roll, in whole reads
    assert np.array_equal(out, np.arange(1, block + 1, dtype=np.float32))  # nothing was skipped meanwhile


@pytest.mark.parametrize("seed", SEEDS)
def test_spsc_bursty_writer_with_preroll_gaps_once_then_holds(seed):
    """A writer that delivers 7680-sample bursts (the AI voice's hops) whose conversion suddenly takes longer than the
    pre-roll covers, with some jitter: one gap, then the reader waits a fresh pre-roll (sized by the writer from the
    slow conversions it has seen) and every later burst is on time. Resuming the moment the late burst landed (after up
    to 10 dry reads, as for the headphones) left no margin, and the next bit of jitter was another gap."""
    rng = np.random.default_rng(seed)
    hop, chunk, block = 7680, 8640, 256
    ring = eng.WaitFreeSpscRingBuffer(capacity=131072, max_lag_samples=48000, target_cushion=hop, unprime_after_blocks=0)
    ring.preroll = 2880  # 60 ms, sized from a fast conversion at load time
    jitter = rng.integers(0, 800, size=80)
    convert = lambda k: 0 if k == 0 else int((1200 if k < 6 else 3000) + jitter[k])  # 25 ms, then 63-79 ms
    writes = [(chunk + k * hop + convert(k), k) for k in range(80)]
    out = np.zeros(block, np.float32)
    starved, started, w, peak = [], False, 0, 0
    for j in range(1, (chunk + 80 * hop) // block):
        t = j * block
        while w < len(writes) and writes[w][0] <= t:
            ring.write(np.ones(hop, np.float32))
            peak = max(peak, convert(writes[w][1]))  # what the worker's _update_preroll does with its timings
            ring.preroll = min(max(int(1.3 * peak + 720), 2880), 7680)
            w += 1
        ring.read_into(out)
        started = started or bool(out.any())
        if started and t < writes[-1][0] - hop:
            starved.append(not np.all(out == 1.0))
    starved = np.array(starved)
    episodes = int(np.count_nonzero(np.diff(starved.astype(int)) == 1)) + int(starved[0])
    assert episodes == 1, episodes
    assert not starved[len(starved) // 4 :].any()


def test_spsc_rejects_non_power_of_two():
    with pytest.raises(ValueError):
        eng.WaitFreeSpscRingBuffer(capacity=1000)


@pytest.mark.parametrize("seed", SEEDS)
def test_spsc_underrun_path_allocates_nothing(seed):
    ring = eng.WaitFreeSpscRingBuffer(max_lag_samples=1536, target_cushion=64)
    out = np.zeros(256, np.float32)
    ring.write(np.ones(64 + seed % 150, np.float32))  # fewer than one 256 read: the partial-read path
    with traced_peak() as m:
        ring.read_into(out)  # partial read with fade
    peak = m["peak"]
    assert peak < 512, f"{peak} bytes allocated in an underrun"


# ------------------------------------------------------------------------------------------------ mirror buffer
@pytest.mark.parametrize("seed", SEEDS)
def test_mirror_buffer_view_is_the_last_window(seed):
    rng = np.random.default_rng(seed)
    w = int(rng.choice([256, 1000, 4096]))
    mirror = eng.ZeroRollMirrorBuffer(window_size=w)
    history = np.zeros(w, np.float32)
    for _ in range(60):
        n = int(rng.integers(1, 2 * w))
        block = rng.standard_normal(n).astype(np.float32)
        view = mirror.push_and_get_view(block)
        history = np.concatenate([history, block])[-w:]
        assert view.flags["C_CONTIGUOUS"]
        assert view.base is not None  # a view into the mirror, not a copy
        assert np.array_equal(view, history)


# ------------------------------------------------------------------------------------------------ pitch shifter
def test_pitch_shifter_interpolates_between_samples_cleanly():
    """The shifter reads its delay line between samples with a Catmull-Rom cubic. Its quadratic term had the second
    difference twice over, so the curve missed the next sample by half of it at every step: a sine read at a moving
    fractional position came out with an error of -30 dB at 3 kHz and -11 dB at 9 kHz (harsh, metallic highs on every
    pitched preset). Now -62 and -30 dB, what this interpolator can do."""
    sh = eng.CubicPeriodLockedPitchShifter(SR)
    n = 256
    k = np.arange(sh.CAPACITY)
    steps = np.arange(n)
    for freq, worst_db in ((1000, -85.0), (3000, -58.0), (9000, -27.0)):
        sh.buffer[:] = np.sin(2 * np.pi * freq * k / SR).astype(np.float32)
        out = np.zeros(n, np.float32)
        nxt = sh._interp_cubic_head(6000, n, 1000.37, -0.3, sh._da[:n], sh._ra[:n], out)
        exact = np.sin(2 * np.pi * freq * (steps - (steps * -0.3 + 1000.37) + 6000) / SR)
        err_db = 20 * np.log10(np.sqrt(np.mean((out - exact) ** 2)) / np.sqrt(0.5))
        assert err_db < worst_db, (freq, err_db)
        assert abs(nxt - (1000.37 - 0.3 * n)) < 1e-3


def test_pitch_shifter_runs_closer_behind_the_voice_without_clamped_splices():
    """The shifted voice is as late as the heads' delay: 28 ms at -4.2 semitones (the delay never came below ~670
    samples) and ~20 ms at +8. The delay window is now lower, and a splice only considers jumps that land inside the
    allowed range: the best match outside it used to be clamped onto the limit, a jump to a random phase."""
    k = np.arange(SR * 3)
    f0 = 120.0 * 2 ** (0.25 * np.sin(2 * np.pi * 0.7 * k / SR))  # a voice gliding +-3 semitones
    phase = 2 * np.pi * np.cumsum(f0) / SR
    voice = sum((0.12 / h) * np.sin(h * phase) for h in range(1, 25)).astype(np.float32)
    for semis, worst_ms in ((-4.2, 22.0), (8.0, 18.5)):
        sh = eng.CubicPeriodLockedPitchShifter(SR)
        landed = []
        search = sh._find_period_locked_delay
        sh._find_period_locked_delay = lambda w, search_dir: landed.append(search(w, search_dir)) or landed[-1]
        delays = []
        y = voice.copy()
        for i in range(0, len(y) - 255, 256):
            sh.process_into(y[i : i + 256], semis)
            delays.append(sh.delay_a)
        assert np.mean(delays[40:]) / SR * 1000 < worst_ms, (semis, np.mean(delays[40:]) / SR * 1000)
        assert len(landed) > 20
        assert all(sh.SPLICE_MIN + 1.0 < d < sh.SPLICE_MAX - 1.0 for d in landed), (semis, min(landed), max(landed))


def test_shifted_pitch_does_not_depend_on_loudness():
    """The shifter used to bend the pitch up by up to 0.14 semitone whenever a block was louder than the recent level,
    and down when quieter (a "stress inflection"): the start of nearly every word got the same scoop. The shift is the
    slider's now, whatever the level does: loud and quiet syllables of a steady tone come out at the same pitch."""
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.VoiceParameters(pitch_semitones=5.5, gate_threshold_db=-70.0, hpf_cutoff_hz=20.0,
                                                lpf_cutoff_hz=16000.0))
    seg = int(0.15 * SR)
    k = np.arange(seg * 16)
    x = (np.where((k // seg) % 2 == 1, 0.25, 0.03) * np.sin(2 * np.pi * 200.0 * k / SR)).astype(np.float32)
    y = np.concatenate([chain.process_block(x[i : i + 256].copy()).copy() for i in range(0, len(x) - 255, 256)])
    phase = np.unwrap(np.angle(signal.hilbert(y.astype(np.float64))))
    pitch = {0: [], 1: []}  # quiet, loud
    for j in range(2, 15):  # the middle of each syllable, clear of the level steps (the shifted voice is ~20 ms late)
        a, b = j * seg + int(0.05 * SR), j * seg + int(0.14 * SR)
        pitch[j % 2].append(12 * np.log2((phase[b] - phase[a]) / (2 * np.pi * (b - a) / SR)))
    assert abs(np.mean(pitch[1]) - np.mean(pitch[0])) < 0.04  # was +0.10 semitone

def test_pitch_shifter_bypass_below_threshold():
    ps = eng.CubicPeriodLockedPitchShifter(SR)
    x = tone(220, 256)
    y = x.copy()
    ps.process_into(y, 0.04)
    assert np.array_equal(x, y)
    assert ps.write_idx == 256


def band_centroid(x, centre, sr=SR):
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), 1 << 18)) ** 2
    freqs = np.fft.rfftfreq(1 << 18, 1 / sr)
    band = (freqs > centre / 1.25) & (freqs < centre * 1.25)
    return float(np.sum(freqs[band] * spec[band]) / np.sum(spec[band]))


@pytest.mark.parametrize("seed", SEEDS)
def test_pitch_shifter_moves_the_pitch(seed):
    """The shifter the presets use lands on the requested pitch (its splices are in phase, so the energy centroid
    around the target sits on it) and stays bounded."""
    rng = np.random.default_rng(seed)
    semis = float(rng.choice([-1, 1]) * rng.uniform(2.0, 12.0))
    f = float(rng.uniform(150, 600))
    ps = eng.CubicPeriodLockedPitchShifter(SR)
    x = tone(f, SR)  # one second
    y = x.copy()
    for i in range(0, SR - 255, 256):
        ps.process_into(y[i : i + 256], semis)
    want = f * 2 ** (semis / 12)
    got = band_centroid(y[SR // 4 :], want)
    assert abs(got - want) / want < 0.02, (f, semis, got, want)
    # (a splice right at the tone's onset can be measured as half-alike and crossfaded for it: +1.2 dB at most)
    assert np.all(np.isfinite(y)) and np.max(np.abs(y)) <= 0.3 * 1.15


@pytest.mark.parametrize("seed", SEEDS)
def test_pitch_shifter_allocates_no_sample_buffers(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.choice([128, 256, 512, 1024]))
    ps = eng.CubicPeriodLockedPitchShifter(SR)
    x = (0.2 * rng.standard_normal(n)).astype(np.float32)
    for _ in range(20):  # splices included
        ps.process_into(x.copy(), 7.0)
    with traced_peak() as m:
        for _ in range(40):
            ps.process_into(x.copy(), 7.0)
    # Allowed: pocketfft's own ~19 KB workspace while a splice is searched (the same for every block size). Not
    # allowed: per-block arrays (one index array alone would be 8 KB at 1024)
    assert m["peak"] < 24 * 1024, m["peak"]


# ------------------------------------------------------------------------------------------------ reverb
def test_reverb_off_is_passthrough():
    r = eng.VectorizedDarkReverb(SR)
    x = tone(300, 256)
    y = x.copy()
    r.process_into(y, 0.0)
    assert np.array_equal(x, y)


@pytest.mark.parametrize("seed", SEEDS)
def test_reverb_is_stable_and_decays(seed):
    rng = np.random.default_rng(seed)
    r = eng.VectorizedDarkReverb(SR)
    mix = float(rng.uniform(0.05, 0.6))
    x = np.zeros(SR * 2, np.float32)
    x[:256] = rng.standard_normal(256).astype(np.float32) * 0.5
    for i in range(0, len(x), 256):
        r.process_into(x[i : i + 256], mix)
    assert np.all(np.isfinite(x))
    early = np.sqrt(np.mean(x[: SR // 4] ** 2))
    late = np.sqrt(np.mean(x[-SR // 4 :] ** 2))
    assert late < early * 1e-3


@pytest.mark.parametrize("seed", SEEDS)
def test_reverb_any_block_size_up_to_max(seed):
    """Blocks longer than the shortest comb (1116) used to crash (2048) or read samples not written yet (1117+)."""
    rng = np.random.default_rng(seed)
    x = (rng.standard_normal(4096) * 0.3).astype(np.float32)
    big = int(rng.choice([1117, 1500, 2048]))
    a, b = eng.VectorizedDarkReverb(SR), eng.VectorizedDarkReverb(SR)
    for rv in (a, b):  # reverb already on (switching it on ramps the mix over the first block)
        rv.process_into(np.zeros(64, np.float32), 0.3)
    ya, yb = x.copy(), x.copy()
    for i in range(0, 4096, big):
        a.process_into(ya[i : i + big], 0.3)
    for i in range(0, 4096, 128):
        b.process_into(yb[i : i + 128], 0.3)
    assert np.array_equal(ya, yb)


@pytest.mark.parametrize("seed", SEEDS)
def test_reverb_other_sample_rates(seed):
    rate = [16000, 22050, 32000, 44100, 48000, 96000][seed % 6]
    r = eng.VectorizedDarkReverb(rate)
    x = (np.random.default_rng(seed).standard_normal(2048) * 0.3).astype(np.float32)
    r.process_into(x, 0.4)
    assert np.all(np.isfinite(x))


# ------------------------------------------------------------------------------------------------ filters
@pytest.mark.parametrize("seed", SEEDS)
def test_peaking_eq_hits_its_gain(seed):
    rng = np.random.default_rng(seed)
    f0, q, gain = float(rng.uniform(150, 4000)), float(rng.uniform(0.5, 3)), float(rng.uniform(-12, 12))
    sos = eng.biquad_peaking_eq(f0, q, gain, SR)
    assert sos.shape == (6,) and sos.dtype == np.float32
    w, h = signal.sosfreqz(sos.reshape(1, 6).astype(np.float64), worN=[0.0, f0, SR / 2 * 0.999], fs=SR)
    db = 20 * np.log10(np.abs(h))
    assert abs(db[1] - gain) < 0.05
    assert abs(db[0]) < 0.05


@pytest.mark.parametrize("seed", SEEDS)
def test_design_cache_never_evicts_what_it_just_stored(seed):
    """The sweep cache used to be cleared whole when full: with 63 entries, a snapshot's band design went in (64) and
    its formant design then cleared it, so the next snapshot with the same band redesigned it during the drag."""
    rng = np.random.default_rng(seed)
    chain = eng.RealTimeDSPChain(SR)
    eng._SWEEP_DESIGNS.clear()
    while len(eng._SWEEP_DESIGNS) < eng._SWEEP_DESIGN_LIMIT - 1 - seed % 2:
        chain._cached_design(("filler", len(eng._SWEEP_DESIGNS)), lambda: np.zeros((1, 6), np.float32))
    p = random_params(rng)
    p.hpf_cutoff_hz = 20.0 + 1e-3 * seed  # a band no earlier test has pinned
    a = chain._compile_snapshot(p)
    p.formant_semitones = 2.0 if p.formant_semitones < 1.0 else -2.0  # the formant slider moves, the band stays
    b = chain._compile_snapshot(p)
    assert a.band_sos is b.band_sos, "the band-pass was redesigned although its sliders did not move"
    assert len(eng._SWEEP_DESIGNS) <= eng._SWEEP_DESIGN_LIMIT


@pytest.mark.parametrize("seed", SEEDS)
def test_snapshot_designs_are_cached_and_bounded(seed):
    rng = np.random.default_rng(seed)
    chain = eng.RealTimeDSPChain(SR)
    p = random_params(rng)
    a = chain._compile_snapshot(p)
    b = chain._compile_snapshot(p)
    assert a.band_sos is b.band_sos and a.formant_sos is b.formant_sos  # reused, not redesigned
    for _ in range(100):
        chain._compile_snapshot(random_params(rng))
    assert len(eng._SWEEP_DESIGNS) <= eng._SWEEP_DESIGN_LIMIT
    chain.prepare_parameters(p)
    key = (SR, "band") + tuple(
        float(np.clip(v / (0.5 * SR), lo, hi)) for v, lo, hi in ((p.hpf_cutoff_hz, 0.001, 0.95), (p.lpf_cutoff_hz, 0.01, 0.98))
    )
    assert key in eng._PINNED_DESIGNS


# ------------------------------------------------------------------------------------------------ the whole chain
@pytest.mark.parametrize("seed", SEEDS)
def test_dsp_chain_random_settings_are_safe(seed):
    rng = np.random.default_rng(seed)
    chain = eng.RealTimeDSPChain(SR)
    params = random_params(rng)
    chain.update_parameters(params)
    n = int(rng.choice([128, 256, 512, 2048]))
    loud = rng.uniform(0.01, 4.0)  # includes input far over full scale
    for _ in range(40):
        x = (rng.standard_normal(n) * loud).astype(np.float32)
        before = x.copy()
        y = chain.process_block(x)
        assert np.array_equal(x, before), "process_block changed its input"
        assert y.dtype == np.float32 and len(y) == n
        assert np.all(np.isfinite(y))
        assert np.max(np.abs(y)) <= 0.891 + 1e-6



def test_output_stage_is_clean_below_the_knee_and_smooth_above():
    """The output limiter was a tanh over the whole range: every sample was bent, so even a normal voice went out with
    odd harmonics (THD -42 dB at a 0.3 peak) and peaks lost up to 2 dB. It is now exactly linear up to -6 dBFS and
    only bends what goes past it, smoothly (no corner) and never past the -1 dBFS ceiling."""
    neutral = eng.VoiceParameters(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0)
    k = np.arange(SR)
    for amp, worst_thd_db in ((0.3, -80.0), (0.45, -80.0), (0.8, -20.0)):
        chain = eng.RealTimeDSPChain(SR)
        chain.update_parameters(neutral)
        x = (amp * np.sin(2 * np.pi * 1000.0 * k / SR)).astype(np.float32)
        y = np.concatenate([chain.process_block(x[i : i + 256]).copy() for i in range(0, SR, 256)])[SR // 2 :]
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y))))
        bin_hz = SR / len(y)
        peak = lambda f: spec[int(round(f / bin_hz)) - 3 : int(round(f / bin_hz)) + 4].max()  # noqa: E731
        thd = 20 * np.log10(np.sqrt(sum(peak(1000.0 * h) ** 2 for h in range(2, 12))) / peak(1000.0))
        assert thd < worst_thd_db, (amp, thd)
        assert np.max(np.abs(y)) <= 0.891 + 1e-6
    chain = eng.RealTimeDSPChain(SR)
    ramp = np.linspace(-3.0, 3.0, 2048).astype(np.float32)
    out = ramp.copy()
    chain._soft_limit(out, np.zeros(2048, np.float32), np.zeros(2048, np.float32))
    assert np.all(np.diff(out) >= 0)  # monotonic, so never a fold-back
    slope = np.diff(out) / np.diff(ramp)
    assert np.max(np.abs(np.diff(slope))) < 0.02  # no corner at the knee
    huge = np.array([np.inf, -1e30, 3e38, 0.25], np.float32)
    chain._soft_limit(huge, np.zeros(4, np.float32), np.zeros(4, np.float32))
    assert np.allclose(huge, [0.891, -0.891, 0.891, 0.25], atol=1e-6)

@pytest.mark.parametrize("seed", SEEDS)
def test_every_preset_stays_under_the_ceiling(seed):
    rng = np.random.default_rng(seed)
    name = list(eng.TACTICAL_PRESETS)[seed % len(eng.TACTICAL_PRESETS)]
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.TACTICAL_PRESETS[name])
    f = float(rng.uniform(90, 300))
    voice = sum((0.3 / k) * np.sin(2 * np.pi * f * k * np.arange(SR) / SR) for k in range(1, 12)).astype(np.float32)
    out = np.concatenate([chain.process_block(voice[i : i + 256]).copy() for i in range(0, SR, 256)])
    assert np.all(np.isfinite(out)) and np.max(np.abs(out)) <= 0.891 + 1e-6
    assert np.sqrt(np.mean(out[SR // 2 :] ** 2)) > 0.01, "the preset silenced a normal voice"


@pytest.mark.parametrize("seed", SEEDS)
def test_noise_gate_closes_on_silence_and_opens_on_voice(seed):
    rng = np.random.default_rng(seed)
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.VoiceParameters(gate_threshold_db=-40.0))
    hiss = lambda: (rng.standard_normal(256) * 10 ** (-70 / 20)).astype(np.float32)  # well under the threshold
    for _ in range(80):
        y = chain.process_block(hiss())
    assert np.max(np.abs(y)) < 1e-5
    for _ in range(10):
        y = chain.process_block(tone(200, 256, amp=0.2))
    assert np.max(np.abs(y)) > 0.1



@pytest.mark.parametrize("seed", SEEDS)
def test_noise_gate_holds_steady_on_a_level_hovering_at_its_threshold(seed):
    """A level sitting at the threshold (a word's tail, fan noise) flipped the gate open and shut block by block, and
    the fast attack pumped its gain a little at every opening: a flutter at the block rate. With hysteresis it picks
    a state and keeps it."""
    rng = np.random.default_rng(seed)
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.VoiceParameters(gate_threshold_db=-54.0))
    env = []
    for _ in range(400):
        level_db = -54.0 + rng.uniform(-1.0, 1.0)  # +-1 dB around the threshold, block to block
        chain.process_block((rng.standard_normal(256) * 10 ** (level_db / 20)).astype(np.float32))
        env.append(chain.gate_env)
    assert np.mean(np.abs(np.diff(env[100:]))) < 0.005


def test_noise_gate_rides_through_the_closure_before_a_plosive():
    """The ~20 ms of silence before a "t" or a "k" started the gate's release, so the burst came in turned down."""
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.VoiceParameters(gate_threshold_db=-50.0))
    for _ in range(20):
        chain.process_block(tone(200, 256, amp=0.2))
    for _ in range(4):  # 21 ms closure
        chain.process_block(np.zeros(256, np.float32))
    assert chain.gate_env > 0.999
    for _ in range(40):  # a real pause still closes it
        chain.process_block(np.zeros(256, np.float32))
    assert chain.gate_env < 0.1

@pytest.mark.parametrize("seed", SEEDS)
def test_ai_voice_without_a_model_is_silent_never_raw(seed):
    chain = eng.RealTimeDSPChain(SR)
    x = (np.random.default_rng(seed).standard_normal(256) * 0.3).astype(np.float32)
    y = chain.process_block(x, use_onnx=True)
    assert not y.any()


@pytest.mark.parametrize("seed", SEEDS)
def test_parameter_swap_mid_stream(seed):
    """RCU swap between blocks: every block after the swap uses the new snapshot, and nothing glitches to NaN."""
    rng = np.random.default_rng(seed)
    chain = eng.RealTimeDSPChain(SR)
    names = list(eng.TACTICAL_PRESETS)
    for i in range(60):
        if i % 5 == 0:
            p = eng.preset_parameters(names[int(rng.integers(len(names)))])
            chain.update_parameters(p)
            assert chain._snapshot.params == p and chain._snapshot.params is not p  # an immutable copy
        y = chain.process_block(tone(150, 256))
        assert np.all(np.isfinite(y))


def test_dsp_chain_is_fast_enough():
    """At the priority the audio callback has: on an ordinary thread the slowest blocks (5 to 6 ms on a PC with a game
    open, where a block takes 0.4) were the time spent waiting for other programs."""
    chain = eng.RealTimeDSPChain(SR)
    x = tone(140, 256)
    import time

    worst = []
    for name, p in eng.TACTICAL_PRESETS.items():
        chain.update_parameters(p)
        for _ in range(20):
            chain.process_block(x)
        times = []
        with eng.audio_thread_priority():
            for _ in range(200):
                t0 = time.perf_counter()
                chain.process_block(x)
                times.append(time.perf_counter() - t0)
        worst.append(np.percentile(times, 99) * 1000)
    assert max(worst) < 256 / SR * 1000  # inside the 5.33 ms deadline even on a loaded CI box


def test_preset_table_is_consistent():
    for name, p in eng.TACTICAL_PRESETS.items():
        assert p.name == name
        for key, (lo, hi) in eng.PARAM_RANGES.items():
            assert lo <= getattr(p, key) <= hi, (name, key)
    assert set(eng.PARAM_RANGES) == {k for k in asdict(eng.VoiceParameters()) if k != "name"}
    copy = eng.preset_parameters("Deep Shadow (Omen)")
    copy.pitch_semitones = 99
    assert eng.TACTICAL_PRESETS["Deep Shadow (Omen)"].pitch_semitones != 99


def test_production_self_test_passes(capsys):
    assert eng.run_production_self_test() == 0
    out = capsys.readouterr().out
    assert "ALL PRODUCTION CHECKS PASSED" in out and "Memory audit" in out


@pytest.mark.parametrize("seed", SEEDS)
def test_formant_engine_warp_interpolation_matches_np_interp(seed):
    """The vocal-tract warp reads the envelope through indices and weights made when the sliders move (no np.interp
    allocation per block); they must give exactly what np.interp(grid, bins, env, right=env[-1]) gives."""
    rng = np.random.default_rng(seed)
    fe = eng.PsychoacousticFormantAndGlottalEngine(SR)
    pitch, formant = float(rng.uniform(-12, 12)), float(rng.uniform(-6, 6))
    for _ in range(4):
        x = (0.1 * rng.standard_normal(256)).astype(np.float32)
        fe.process_into(x, pitch, formant)
        assert np.all(np.isfinite(x))
    want = np.interp(fe._warp_grid, fe.bin_idx, fe._env_sh, right=float(fe._env_sh[-1]))
    assert np.allclose(fe._env_target, want, atol=1e-4)


def test_fft_helpers_match_numpy():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(512).astype(np.float32)
    spec = np.zeros(257, np.complex64)
    assert eng._rfft_into(x, spec) is spec and np.allclose(spec, np.fft.rfft(x), atol=1e-4)
    back = np.zeros(512, np.float32)
    assert eng._irfft_into(spec, back) is back and np.allclose(back, x, atol=1e-4)


@pytest.mark.parametrize("seed", SEEDS)
def test_reverb_damping_is_the_one_pole_and_allocates_no_sample_buffers(seed):
    """The comb damping runs in place through _sosfilt; it must be the same one-pole lfilter it replaced, the allpass
    diffusers must be true Schroeder allpasses (checked sample by sample), and a block must not allocate block-sized
    arrays (lfilter returned two per comb)."""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([128, 256, 512, 1024]))
    rv = eng.VectorizedDarkReverb(SR)
    rv.process_into(np.zeros(64, np.float32), 0.3)  # already on: the mix ramp at switch-on is tested separately
    # reference: lfilter-damped Schroeder combs, then the allpass chain one sample at a time
    combs = len(rv.comb_delays)
    bufs = [np.zeros(d, np.float32) for d in rv.comb_delays]
    idxs, zis = [0] * combs, [np.zeros(1, np.float32) for _ in range(combs)]
    ap_bufs = [np.zeros(d, np.float64) for d in rv.ap_delays]
    ap_idx = [0] * len(ap_bufs)
    g = rv.ALLPASS_GAIN
    b, a = np.array([0.55], np.float32), np.array([1.0, -0.45], np.float32)
    for _ in range(12):
        x = (0.2 * rng.standard_normal(n)).astype(np.float32)
        want = x.copy()
        for start in range(0, n, rv._max_piece):
            piece = want[start : start + rv._max_piece]
            m = len(piece)
            wet_p = np.zeros(m, np.float32)
            for c, buf in enumerate(bufs):
                d = len(buf)
                pos = (idxs[c] + np.arange(m)) % d
                delayed = buf[pos]
                filt, zis[c] = signal.lfilter(b, a, delayed, zi=zis[c])
                buf[pos] = piece + np.float32(0.62) * filt.astype(np.float32)
                idxs[c] = (idxs[c] + m) % d
                wet_p += delayed
            wet_p = wet_p.astype(np.float64) * rv.COMB_WET
            for k, apb in enumerate(ap_bufs):
                for i in range(m):
                    old = apb[ap_idx[k]]
                    v = wet_p[i] + g * old
                    wet_p[i] = old - g * v
                    apb[ap_idx[k]] = v
                    ap_idx[k] = (ap_idx[k] + 1) % len(apb)
            piece += (0.3 * (wet_p - piece)).astype(np.float32)
        got = x.copy()
        rv.process_into(got, 0.3)
        assert np.allclose(got, want, atol=1e-5)
    blk = (0.2 * rng.standard_normal(n)).astype(np.float32)
    with traced_peak() as m:
        for _ in range(20):
            rv.process_into(blk.copy(), 0.3)
    peak = m["peak"]
    assert peak < n * 4 + 4096, f"{peak} bytes allocated by a reverb block"



@pytest.mark.parametrize("seed", SEEDS)
def test_period_locked_shifter_splice_search_matches_direct_correlation(seed):
    """The splice search's FFT correlation must pick the same jump as a plain normalised cross-correlation of what
    head A is about to read against every candidate the other head could read instead, and the waveform there must
    really match: the two directions' mappings were once swapped, so every splice landed at a random phase."""
    rng = np.random.default_rng(seed)
    ps = eng.CubicPeriodLockedPitchShifter(SR)
    ps.buffer[:] = (0.2 * np.sin(2 * np.pi * rng.uniform(60, 180) * np.arange(ps.CAPACITY) / SR)
                    + 0.02 * rng.standard_normal(ps.CAPACITY)).astype(np.float32)
    w = int(rng.integers(0, ps.CAPACITY))

    def window(start):
        return ps.buffer[(start + np.arange(ps.REF_LEN)) & ps.MASK].astype(np.float64)

    for direction, delay in ((-1, float(rng.uniform(1400, 1840))), (1, float(rng.uniform(430, 600)))):
        ps.delay_a = delay
        got = ps._find_period_locked_delay(w, direction)
        ref_start = int(w - ps.delay_a)
        ref = window(ref_start)
        jumps = np.arange(ps.MIN_JUMP, ps.MAX_JUMP + 1)
        # -1: a shorter delay, so the other head reads later in the buffer; +1: a longer one, earlier
        cands = [window(ref_start - direction * j) for j in jumps]
        score = [ref @ c / np.sqrt(max(c @ c, 1e-8)) for c in cands]
        best = int(np.argmax(score))
        want = float(np.clip(delay + direction * jumps[best], 420.0, 1850.0))
        assert abs(got - want) <= 1.0 + 1e-6  # the parabolic refinement moves it by at most half a sample either way
        match = window(int(w - got))
        assert ref @ match / np.sqrt(ref @ ref * (match @ match)) > 0.9  # the heads are in phase at the splice
        assert ps._splice_corr > 0.9


def test_period_locked_shifter_splices_stay_in_phase_on_a_voice():
    """Through the whole shifter, up and down, every splice of a steady voiced sound joins the two heads in phase."""
    t = np.arange(SR * 2) / SR
    voice = sum(np.sin(2 * np.pi * 131.0 * k * t) / k for k in range(1, 30)).astype(np.float32) * 0.1
    for semitones in (-7.0, -4.2, 3.0, 8.0, 12.0):
        ps = eng.CubicPeriodLockedPitchShifter(SR)
        corrs = []
        orig = ps._find_period_locked_delay

        def spy(w, search_dir, orig=orig, ps=ps):
            d = orig(w, search_dir)
            corrs.append(ps._splice_corr)
            return d

        ps._find_period_locked_delay = spy
        y = voice.copy()
        for i in range(0, len(y), 256):
            ps.process_into(y[i : i + 256], semitones)
        assert len(corrs) > 5, semitones
        settled = corrs[2:]  # the first splices can come while the delay line still holds the silence before the voice
        assert min(settled) > 0.95, (semitones, min(settled))
        assert np.all(np.isfinite(y))


def test_period_locked_shifter_heads_never_hit_the_delay_limits():
    """Splices are scheduled on where head A will be when the crossfade ends, so the backstop clamp never bites (it
    used to clamp the head by up to ~20 samples, a phase break, on most splices above +5 semitones)."""
    rng = np.random.default_rng(3)
    x = (0.1 * rng.standard_normal(SR * 2)).astype(np.float32)
    for semitones in (-12.0, -5.0, 5.0, 8.0, 12.0):
        for n in (128, 256, 512):
            ps = eng.CubicPeriodLockedPitchShifter(SR)
            clamps = []
            orig = ps._safe_delay
            ps._safe_delay = lambda d, orig=orig: (clamps.append(d) if not ps.DELAY_FLOOR < d < ps.DELAY_CEIL else None, orig(d))[1]
            lo = hi = ps.delay_a
            y = x.copy()
            for i in range(0, len(y), n):
                ps.process_into(y[i : i + n], semitones)
                lo, hi = min(lo, ps.delay_a), max(hi, ps.delay_a)
            assert not clamps, (semitones, n, clamps[:3])
            # (the noise starting out of silence is an attack, which a splice waits for: up to ATTACK_WAIT_BOUND)
            assert lo > 100 and hi < 2700, (semitones, n, lo, hi)


def test_spsc_consumer_only_skips():
    ring = eng.WaitFreeSpscRingBuffer(capacity=1024, max_lag_samples=512, target_cushion=64)
    ring.write(np.arange(300, dtype=np.float32))
    ring.skip_to(100)
    assert ring.available_read() == 200 and ring.peek_chunk(1)[0] == 100
    ring.skip_to(50)  # never backwards
    assert ring.available_read() == 200
    ring.skip_to(10_000)  # never past the writer
    assert ring.available_read() == 0
    ring.write(np.ones(100, np.float32))
    out = np.zeros(64, np.float32)
    ring.read_into(out)
    assert out.all()
    ring.discard_unread()  # drops the rest and waits for a fresh cushion
    assert ring.available_read() == 0
    ring.write(np.ones(32, np.float32))
    ring.read_into(out)
    assert not out.any()  # 32 < the 64-sample cushion: still priming, silence


@pytest.mark.parametrize("seed", SEEDS)
def test_noise_gate_gain_ramps_instead_of_stepping(seed):
    """The gate's gain used to change in one step at the block edge (0 -> 0.65 when it opens): a click on every word.
    It now ramps across the block, so the applied gain never jumps between two samples. (Levels just either side of
    the threshold keep the plosive/sibilant guards out of it, so out / band-filtered input is the gate's gain.)"""
    rng = np.random.default_rng(seed)
    n = int(rng.choice([128, 256, 512]))
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.VoiceParameters(gate_threshold_db=-50.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0))
    f = float(rng.uniform(200, 400))
    blocks = 60
    k = np.arange(n * blocks)
    quiet, loud = 10 ** (-54 / 20) * np.sqrt(2), 10 ** (-47 / 20) * np.sqrt(2)  # sine peak for that RMS
    level = np.where((k >= n * 20) & (k < n * 40), loud, quiet)
    x = (level * np.sin(2 * np.pi * f * k / SR)).astype(np.float32)
    out = np.concatenate([chain.process_block(x[i * n : (i + 1) * n].copy()).copy() for i in range(blocks)])
    ref = signal.sosfilt(chain._snapshot.band_sos.astype(np.float64), x.astype(np.float64))
    idx = np.flatnonzero(np.abs(ref) > 0.5 * quiet)
    gain = out[idx] / ref[idx]
    close = np.diff(idx) == 1  # consecutive samples only
    jumps = np.abs(np.diff(gain))[close]
    assert gain.max() > 0.9  # it opens fully
    assert jumps.max() < 0.05, jumps.max()


def test_noise_gate_lets_the_start_of_a_word_through():
    """Opening, the gate's gain used to ramp across the whole first block, so the first 5 ms of every word after a
    pause (where a word-initial "p", "t" or "k" burst lives) went out at a third of its level on average. It now
    rises in 1 ms, still without a step."""
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.VoiceParameters(gate_threshold_db=-50.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0))
    for _ in range(40):
        chain.process_block(np.zeros(256, np.float32))
    word = tone(300, 256, amp=0.2)
    out = chain.process_block(word.copy())
    ref = signal.sosfilt(chain._snapshot.band_sos.astype(np.float64), word.astype(np.float64))
    assert np.sum(out.astype(np.float64) ** 2) / np.sum(ref**2) > 0.3  # was ~0.15 (mean gain 1/3)
    assert np.max(np.abs(np.diff(out))) < 2 * np.max(np.abs(np.diff(ref)))  # no click

@pytest.mark.parametrize("seed", SEEDS)
def test_consonant_restore_amounts_ramp_and_blend_only_the_band(seed):
    """The restore's amount goes from the last block's to this one's without a step (up within 1 ms: the edge of a burst;
    down across the block), and the blend is x - duck * b * x_band + src * b exactly."""
    rng = np.random.default_rng(seed)
    chain = eng.RealTimeDSPChain(SR)
    n = int(rng.choice([64, 256, 1024]))
    prev, new, duck = float(rng.uniform(0, 0.7)), float(rng.uniform(0, 0.7)), float(rng.choice([0.55, 1.0]))
    chain._hf_hist_pos = n
    chain._prev_restore = prev
    chain._note_restore(new, n)
    rise = np.minimum(np.arange(1, n + 1) / 48, 1.0) if new > prev else np.arange(1, n + 1) / n
    b = prev + (new - prev) * rise
    got_b = chain._restore_hist[:n].copy()
    assert np.allclose(got_b, b, atol=1e-5) and chain._prev_restore == new
    x, src, x_band = (rng.standard_normal(n).astype(np.float32) for _ in range(3))
    got = x.copy()
    chain._blend_band(got, src, got_b, duck, x_band, np.zeros(n, np.float32))
    assert np.allclose(got, x - duck * b * x_band + src * b, atol=1e-5)
    chain._prev_restore = 0.0
    chain._note_restore(0.005, n)  # negligible: nothing mixed in
    assert not chain._restore_hist[:n].any()


def test_consonant_restore_leaves_the_voice_body_alone_at_an_onset():
    """The restore crossfades the input's band above 4.2 kHz in at sibilants and syllable onsets, but it used to duck
    the whole shifted voice to make room: at every onset the vowel's body below 3.5 kHz dropped by up to 2-3 dB for a
    block or several. Only the same band of the shifted voice may make way now."""
    t = np.arange(int(0.5 * SR)) / SR
    # bright enough above 4.2 kHz (~12% of the level) for its onset to count as a burst and get restored
    vowel = sum(np.sin(2 * np.pi * 140 * k * t) / k ** 0.6 for k in range(1, 100)).astype(np.float32) * 0.03
    x = np.concatenate([np.zeros(int(0.2 * SR), np.float32), vowel])  # a loud onset after silence
    params = eng.preset_parameters("Female Natural (Clear)")
    outs, restores = [], []
    for restore_on in (True, False):
        chain = eng.RealTimeDSPChain(SR)
        chain.update_parameters(params)
        if not restore_on:
            chain._blend_band = lambda *a, **k: None
        ys = []
        for s in range(0, len(x) - 255, 256):
            ys.append(chain.process_block(x[s : s + 256].copy()).copy())
            restores.append(chain._prev_restore)
        outs.append(np.concatenate(ys))
    assert max(restores) > 0.1  # the restore did run
    lp = signal.butter(6, 3500, fs=SR, output="sos")
    on = int(0.2 * SR)
    a, b = (signal.sosfilt(lp, y)[on : on + int(0.12 * SR)] for y in outs)  # the vowel's first 120 ms
    ea = np.array([np.sum(a[i : i + 256] ** 2) for i in range(0, len(a) - 255, 256)])
    eb = np.array([np.sum(b[i : i + 256] ** 2) for i in range(0, len(b) - 255, 256)])
    voiced = eb > 0.01 * eb.max()  # (the shifted voice arrives ~20 ms after the onset)
    assert voiced.sum() > 10
    assert np.max(np.abs(10 * np.log10(ea[voiced] / eb[voiced]))) < 0.2

def test_onset_restore_needs_a_burst_not_just_a_level_jump():
    """Every syllable onset (14% of speech blocks) got 40% of the input's band above 4.2 kHz crossfaded in, though
    nearly all were vowel onsets with almost nothing there: the real voice's own harmonics at its real pitch, a faint
    mistuned edge. Only an onset that brings high band with it (a burst) is restored now."""
    def max_restore(x):
        chain = eng.RealTimeDSPChain(SR)
        chain.update_parameters(eng.preset_parameters("Female Natural (Clear)"))
        amounts = []
        for s in range(0, len(x) - 255, 256):
            chain.process_block(x[s : s + 256].copy())
            amounts.append(chain._prev_restore)
        return max(amounts[len(silence) // 256 :])  # from the onset on
    t = np.arange(int(0.3 * SR)) / SR
    silence = np.zeros(int(0.2 * SR), np.float32)
    dark_vowel = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 15)).astype(np.float32) * 0.08  # an /u/
    assert max_restore(np.concatenate([silence, dark_vowel])) < 0.1  # was 0.4
    rng = np.random.default_rng(3)
    burst = signal.sosfilt(signal.butter(2, [1500, 6000], btype="bandpass", fs=SR, output="sos"),
                           rng.standard_normal(int(0.015 * SR))).astype(np.float32) * 0.3  # a /k/-like burst
    assert max_restore(np.concatenate([silence, burst, dark_vowel])) > 0.1

def test_output_gain_change_ramps_over_one_block():
    """Switching preset (or moving the gain slider) can change the output gain by up to 24 dB: it is ramped over the
    next block, then held, instead of stepping at the block edge."""
    base = dict(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0)
    steady, switched = eng.RealTimeDSPChain(SR), eng.RealTimeDSPChain(SR)
    for c in (steady, switched):
        c.update_parameters(eng.VoiceParameters(output_gain_db=-12.0, **base))
    x = (0.003 * np.sin(2 * np.pi * 997 * np.arange(256 * 60) / SR)).astype(np.float32)  # limiter stays linear
    blocks = [x[i * 256 : (i + 1) * 256] for i in range(60)]
    for b in blocks[:50]:
        steady.process_block(b.copy())
        switched.process_block(b.copy())
    switched.update_parameters(eng.VoiceParameters(output_gain_db=12.0, **base))
    ratio = []
    for b in blocks[50:52]:
        a = steady.process_block(b.copy()).astype(np.float64)
        s2 = switched.process_block(b.copy()).astype(np.float64)
        ok = np.abs(a) > 1e-4
        ratio.append(np.where(ok, s2 / np.where(ok, a, 1.0), np.nan))
    ramp, held = ratio
    target = 10 ** (24 / 20)
    assert abs(np.nanmedian(held) - target) < 0.02 * target  # the new gain is reached and held
    pos = np.flatnonzero(~np.isnan(ramp))
    r = ramp[pos]
    assert r[0] < 1.2 and abs(r[-1] - target) < 0.1 * target  # from the old gain to the new one, in one block
    per_sample = np.diff(r) / np.diff(pos)
    assert np.all(per_sample > -1e-3) and per_sample.max() < 0.1  # smoothly: ~0.06 per sample, no step


def test_reverb_switched_back_on_does_not_replay_an_old_tail():
    """Reverb off used to freeze the comb lines with the tail of the last words; turning a reverb preset back on
    (minutes later) replayed it as a ghost echo before any new sound."""
    rv = eng.VectorizedDarkReverb(SR)
    rng = np.random.default_rng(0)
    for _ in range(20):
        rv.process_into((0.3 * rng.standard_normal(256)).astype(np.float32), 0.3)  # talking with reverb
    for _ in range(5):
        rv.process_into(np.zeros(256, np.float32), 0.0)  # preset without reverb
    out = np.zeros(256, np.float32)
    rv.process_into(out, 0.3)  # back on, silence in: silence out
    assert not out.any()
    x = (0.3 * rng.standard_normal(256)).astype(np.float32)
    y = x.copy()
    rv.process_into(y, 0.3)
    assert np.all(np.isfinite(y)) and np.abs(y).max() > 0  # and it works normally again


def test_pitched_preset_coming_back_does_not_replay_old_speech():
    """With a pitch-0 preset on, the pitch shifter's delay line was not fed; switching back to a pitched preset read
    ~170 ms of the speech from before the switch (here a 500 Hz tone, shifted to ~397 Hz) into the new audio."""
    base = dict(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0)
    chain = eng.RealTimeDSPChain(SR)
    pitched = eng.VoiceParameters(pitch_semitones=-4.0, **base)
    chain.update_parameters(pitched)
    k = np.arange(256)
    old = lambda i: (0.2 * np.sin(2 * np.pi * 500 * (k + 256 * i) / SR)).astype(np.float32)
    new = lambda i: (0.2 * np.sin(2 * np.pi * 150 * (k + 256 * i) / SR)).astype(np.float32)
    for i in range(100):
        chain.process_block(old(i))
    chain.update_parameters(eng.VoiceParameters(pitch_semitones=0.0, **base))  # e.g. the Radio preset
    for i in range(100):
        chain.process_block(new(i))
    chain.update_parameters(pitched)
    out = np.concatenate([chain.process_block(new(100 + i)).copy() for i in range(8)])
    spec = np.abs(np.fft.rfft(out * np.hanning(len(out))))
    freqs = np.fft.rfftfreq(len(out), 1 / SR)
    ghost = spec[(freqs > 370) & (freqs < 420)].max()
    voice = spec[(freqs > 100) & (freqs < 160)].max()
    assert ghost < 0.05 * voice, (ghost, voice)


def test_ring_mod_fades_in_and_out_with_the_preset():
    """Switching to or from a ring-mod preset (KAY/O) used to apply or drop the full mix at a block edge."""
    base = dict(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0)
    plain, ringed = eng.VoiceParameters(**base), eng.VoiceParameters(ring_mod_hz=52.0, ring_mod_mix=0.8, **base)
    steady, switched = eng.RealTimeDSPChain(SR), eng.RealTimeDSPChain(SR)
    for c in (steady, switched):
        c.update_parameters(plain)
    k = np.arange(256)
    x = lambda i: (0.003 * np.sin(2 * np.pi * 997 * (k + 256 * i) / SR)).astype(np.float32)
    for i in range(30):
        steady.process_block(x(i))
        switched.process_block(x(i))
    switched.update_parameters(ringed)
    a = steady.process_block(x(30)).astype(np.float64)
    b = switched.process_block(x(30)).astype(np.float64)
    ok = np.abs(a) > 3e-4
    gain = b[ok] / a[ok]
    # the ring modulator multiplies by 1 + mix * (sin - 1); with the mix ramping from 0, the first samples are ~unity
    assert abs(gain[0] - 1.0) < 0.05
    pos = np.flatnonzero(ok)
    assert np.all(np.abs(np.diff(gain) / np.diff(pos)) < 0.05)
    for i in range(31, 40):
        switched.process_block(x(i))
    switched.update_parameters(plain)  # and out again: the effect fades over a block, then is gone
    switched.process_block(x(40))
    steady_tail = [steady.process_block(x(i)).copy() for i in range(31, 42)][-1]
    assert np.allclose(switched.process_block(x(41)), steady_tail, atol=1e-6)


def test_reverb_mix_ramps_and_fades_out_before_going_idle():
    rng = np.random.default_rng(1)
    on, ramped = eng.VectorizedDarkReverb(SR), eng.VectorizedDarkReverb(SR)
    on.process_into(np.zeros(64, np.float32), 0.4)
    x = (0.2 * rng.standard_normal(256)).astype(np.float32)
    full, half = x.copy(), x.copy()
    on.process_into(full, 0.4)
    ramped.process_into(half, 0.4)  # switched on with this block: mix 0 -> 0.4 across it
    # the first block's wet is the same (empty lines), only the mix differs: x + m(t) * (0.33 * wet - x)
    m = 0.4 * np.arange(1, 257) / 256
    assert np.allclose(half, x + m * ((full - x) / 0.4), atol=1e-5)
    for _ in range(8):  # longer than the combs, so a tail exists
        ramped.process_into((0.2 * rng.standard_normal(256)).astype(np.float32), 0.4)
    tail = np.zeros(256, np.float32)
    ramped.process_into(tail, 0.0)  # switched off: one block fading the tail out ...
    assert np.abs(tail[:32]).max() > 0 and abs(tail[-1]) < np.abs(tail).max() * 0.05 + 1e-7
    nothing = np.zeros(256, np.float32)
    ramped.process_into(nothing, 0.0)  # ... then idle (and cleared)
    assert not nothing.any() and ramped._idle


def test_gate_and_onset_timing_do_not_depend_on_the_block_size():
    """The gate's attack/release (and the onset detector's slow level) were per-block constants, so with the 128 buffer
    the gate released twice as fast and with 512 twice as slow. Measured every 512 samples they must now agree."""
    params = eng.VoiceParameters(gate_threshold_db=-40.0)
    rng = np.random.default_rng(5)
    total = 512 * 40
    k = np.arange(total)
    level = np.where((k >= 512 * 8) & (k < 512 * 20), 0.2, 10 ** (-70 / 20))  # a word, then near-silence
    x = (level * np.sin(2 * np.pi * 220 * k / SR) + 1e-5 * rng.standard_normal(total)).astype(np.float32)
    traces = {}
    for n in (128, 256, 512):
        chain = eng.RealTimeDSPChain(SR)
        chain.update_parameters(params)
        env, slow = [], []
        for i in range(0, total, n):
            chain.process_block(x[i : i + n].copy())
            if (i + n) % 512 == 0:
                env.append(chain.gate_env)
                slow.append(chain.slow_rms)
        traces[n] = (np.array(env), np.array(slow))
    for n in (128, 256, 512):
        env, slow = traces[n]
        # during the release (well after the word, all three decaying): the same decay per 512 samples, which is the
        # 256-block tuning applied twice (0.92^2 for the gate, 0.88^2 for the slow level). A larger block may start
        # the release up to one block later (it detects the end of the word once per block); the rate is what changed.
        # (The gate holds for GATE_HOLD_S before it releases, so its release is compared from 2-3 x 512 later.)
        assert np.allclose(env[25:34] / env[24:33], 0.92 ** 2, atol=2e-3), (n, env[24:34])
        ref_slow = traces[256][1]
        # (the slow level decays toward the quiet floor, so its ratio drifts a little: compare with the 256 buffer)
        assert np.allclose(slow[23:32] / slow[22:31], ref_slow[23:32] / ref_slow[22:31], atol=2e-3), (n, slow[22:32])
        assert abs(slow[23] / slow[22] - 0.88 ** 2) < 3e-3
        # and the attack reaches the same level after the same time
        assert abs(env[8] - traces[256][0][8]) < 0.02 and abs(env[9] - traces[256][0][9]) < 0.02, n


def test_drive_change_crossfades_over_one_block():
    """Switching to a driven preset (Radio: 11 dB) applied the saturation at a block edge, a small-signal jump of
    11 dB. The old and new drive settings are now crossfaded over one block."""
    base = dict(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0)
    steady, switched = eng.RealTimeDSPChain(SR), eng.RealTimeDSPChain(SR)
    for c in (steady, switched):
        c.update_parameters(eng.VoiceParameters(**base))
    k = np.arange(256)
    x = lambda i: (0.003 * np.sin(2 * np.pi * 997 * (k + 256 * i) / SR)).astype(np.float32)
    for i in range(30):
        steady.process_block(x(i))
        switched.process_block(x(i))
    driven = eng.VoiceParameters(drive_db=11.0, **base)
    switched.update_parameters(driven)
    a = steady.process_block(x(30)).astype(np.float64)
    b = switched.process_block(x(30)).astype(np.float64)
    c = steady.process_block(x(31)).astype(np.float64)
    d = switched.process_block(x(31)).astype(np.float64)
    ok = np.abs(a) > 3e-4
    pos = np.flatnonzero(ok)
    gain = b[ok] / a[ok]
    target = 10 ** (11 / 20)  # small signals: the driven stage is ~linear with the drive gain (norm = 1 at 11 dB)
    assert gain[0] < 1.1 and abs(gain[-1] - target) < 0.1 * target
    assert np.all(np.abs(np.diff(gain) / np.diff(pos)) < 0.05)
    ok2 = np.abs(c) > 3e-4
    assert abs(np.median(d[ok2] / c[ok2]) - target) < 0.03 * target  # then the drive is simply on


def test_formant_smoothing_does_not_depend_on_the_block_size():
    """The formant engine's envelope smoothing advanced once per piece (at most 256 samples), so with the 128 buffer it
    ran twice as fast. A tone of exactly 375 Hz repeats every 128 samples, so every analysis frame is identical
    whatever the hop, and the smoothing states must match at shared instants."""
    k = np.arange(512 * 16)
    x = (0.1 * np.sin(2 * np.pi * 375.0 * k / SR)).astype(np.float32)
    states = {}
    for n in (128, 256):
        fe = eng.PsychoacousticFormantAndGlottalEngine(SR)
        smooth = []
        for i in range(0, len(x), n):
            fe.process_into(x[i : i + n].copy(), -4.0, -2.0)
            if (i + n) % 512 == 0:
                smooth.append(fe.smooth_delta.copy())
        states[n] = np.array(smooth)
    # the first analyses see a partly empty window (different at each hop); compare once that start-up has died away
    # (the 1024-sample window takes two of these blocks to fill, and the envelope goes through two smoothers)
    assert np.allclose(states[128][9:], states[256][9:], atol=2e-3)



def test_formant_correction_is_held_through_a_pause():
    """In a pause the engine followed the envelope of silence, which walked the correction back to flat within ~60 ms,
    so every word started with its formants uncorrected. The last word's correction is held until the voice returns,
    and a slider moved during the pause is still taken up at once."""
    k = np.arange(int(0.4 * SR))
    vowel = sum(np.sin(2 * np.pi * 150 * h * k / SR) * (1 + 3 * np.exp(-(((150 * h - 700) / 150) ** 2))) / h
                for h in range(1, 40)).astype(np.float32) * 0.03
    fe = eng.PsychoacousticFormantAndGlottalEngine(SR)
    for i in range(0, len(vowel) - 255, 256):
        fe.process_into(vowel[i : i + 256].copy(), 5.5, 2.4)
    held = fe.smooth_delta.copy()
    assert np.abs(held).max() > 0.3  # a real correction to hold
    for _ in range(4):  # the 1024-sample analysis window still holds the word's tail
        fe.process_into(np.zeros(256, np.float32), 5.5, 2.4)
    tail = fe.smooth_delta.copy()
    assert np.abs(tail - held).max() < 0.1
    for _ in range(60):  # 320 ms of silence
        fe.process_into(np.zeros(256, np.float32), 5.5, 2.4)
    assert np.array_equal(fe.smooth_delta, tail)
    fe.process_into(np.zeros(256, np.float32), -4.0, -2.0)  # new preset during the pause
    assert not np.allclose(fe.smooth_delta, held)

def test_formant_filter_holds_still_on_a_steady_vowel():
    """The vocal-tract filter is re-estimated every piece from a short window, so on a perfectly steady vowel it still
    moved with where the pitch pulses fell in that window: ~0.6 dB every 5.3 ms here, a random modulation at the piece
    rate heard as grit between the harmonics. Two smoothers in cascade hold it within a third of that."""
    k = np.arange(256 * 120)
    vowel = np.zeros(len(k))
    for h in range(1, 40):  # 150 Hz, formant bumps near 700 and 1200 Hz
        f = 150.0 * h
        amp = (1 + 3 * np.exp(-(((f - 700) / 150) ** 2)) + 2 * np.exp(-(((f - 1200) / 200) ** 2))) / h
        vowel += amp * np.sin(2 * np.pi * f * k / SR + 0.7 * h * h)
    x = (0.1 * vowel / np.sqrt(np.mean(vowel**2))).astype(np.float32)
    fe = eng.PsychoacousticFormantAndGlottalEngine(SR)
    shapes = []
    for i in range(120):
        fe.process_into(x[i * 256 : (i + 1) * 256].copy(), 5.5, 2.4)
        shapes.append(20 * np.log10(np.abs(np.fft.rfft(fe._h_min, 512)) + 1e-9)[2:200])
    moves = np.sqrt(np.mean(np.diff(np.array(shapes[40:]), axis=0) ** 2, axis=1))
    assert moves.mean() < 0.35, moves.mean()

def test_chain_lets_the_reverb_fade_out_and_clear_when_a_preset_turns_it_off():
    """The chain skipped the reverb whenever the mix was 0, so the reverb never saw the switch-off: no fade-out, and
    the lines kept the old tail, which replayed as a ghost echo (about -18 dBFS) when a reverb preset came back."""
    base = dict(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0)
    wet, dry = eng.VoiceParameters(reverb_mix=0.4, **base), eng.VoiceParameters(**base)
    rng = np.random.default_rng(0)
    silence = lambda: np.zeros(256, np.float32)
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(wet)
    for _ in range(20):  # talking with reverb
        chain.process_block((0.2 * rng.standard_normal(256)).astype(np.float32))
    chain.update_parameters(dry)  # a preset without reverb
    chain.process_block(silence())
    assert not chain.reverb._idle  # one block fading the tail out ...
    chain.process_block(silence())
    assert chain.reverb._idle  # ... then cleared
    for _ in range(60):
        chain.process_block(silence())
    chain.update_parameters(wet)  # back to the reverb preset, still quiet: nothing old comes out
    for _ in range(4):
        assert np.abs(chain.process_block(silence())).max() < 1e-6
    # the AI voice skips the preset effects: the reverb is cleared at once, so the switch back cannot replay it either
    for _ in range(20):
        chain.process_block((0.2 * rng.standard_normal(256)).astype(np.float32))
    assert any(buf.any() for buf in chain.reverb.comb_bufs)
    for _ in range(2):  # (the first block after the switch still fades the preset effects out)
        chain.process_block(silence(), use_onnx=True)
    assert chain.reverb._idle and not any(buf.any() for buf in chain.reverb.comb_bufs)


def test_switching_the_ai_voice_off_does_not_click():
    """While the AI voice ran, the consonant guard's sibilant filter kept the state it had mid-word, and switching the
    AI voice off replayed it as a click (0.08 peak here, with silence going in). Its slow level was frozen too."""
    base = dict(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0)
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.VoiceParameters(**base))
    rng = np.random.default_rng(0)
    for _ in range(20):  # talking with a preset
        chain.process_block((0.2 * rng.standard_normal(256)).astype(np.float32))
    for _ in range(60):  # the AI voice (no model loaded: silence), the player quiet
        chain.process_block(np.zeros(256, np.float32), use_onnx=True)
    assert chain.slow_rms < 1e-3  # the onset detector's level followed the quiet
    for _ in range(3):  # AI voice off, still quiet: nothing comes out
        assert np.abs(chain.process_block(np.zeros(256, np.float32))).max() < 1e-6


def test_switching_the_ai_voice_fades_instead_of_cutting():
    """Switching the AI voice on or off cut from one path to the other at a block edge: mid-word, and often from the
    voice to silence (no model yet, or the AI filling its buffer), a click. The path in use now fades out over one
    block and the requested one fades in over the next."""
    base = dict(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0)
    steady, switched = eng.RealTimeDSPChain(SR), eng.RealTimeDSPChain(SR)
    for c in (steady, switched):
        c.update_parameters(eng.VoiceParameters(**base))
    k = np.arange(256)
    x = lambda i: (0.05 * np.sin(2 * np.pi * 997 * (k + 256 * i) / SR)).astype(np.float32)
    for i in range(30):
        steady.process_block(x(i))
        switched.process_block(x(i))
    fade_out, fade_in = 1.0 - (k + 1) / 256, (k + 1) / 256
    ref = steady.process_block(x(30)).astype(np.float64)
    out = switched.process_block(x(30), use_onnx=True)  # AI voice on (no model loaded: its output is silence)
    assert np.allclose(out, ref * fade_out, atol=2e-4)  # the voice fades out over this block, ending silent ...
    steady.process_block(x(31))
    assert not switched.process_block(x(31), use_onnx=True).any()  # ... then the AI path (silent) comes in
    for i in range(32, 40):
        steady.process_block(x(i))
        assert not switched.process_block(x(i), use_onnx=True).any()
    steady.process_block(x(40))
    assert not switched.process_block(x(40)).any()  # AI voice off: its (silent) output fades out ...
    ref = steady.process_block(x(41)).astype(np.float64)
    assert np.allclose(switched.process_block(x(41)), ref * fade_in, atol=2e-4)  # ... and the voice fades back in
    for i in range(42, 45):
        assert np.allclose(switched.process_block(x(i)), steady.process_block(x(i)), atol=1e-6)


@pytest.mark.parametrize("bands", [((420.0, 2900.0), (70.0, 12000.0)), ((20.0, 16000.0), (600.0, 1500.0))])
def test_band_filter_change_crossfades_from_a_settled_state(bands):
    """A preset or slider that moved the high-pass / low-pass swapped the coefficients under the old filter state: a
    transient of up to 60% of the voice's peak at the switch (Radio's 420 Hz high-pass coming down to 70 Hz still rang
    blocks later). The switch block is now the crossfade of the two filters, and the new one is in step afterwards."""
    (h1, l1), (h2, l2) = bands
    base = dict(gate_threshold_db=-70.0)
    p1 = eng.VoiceParameters(hpf_cutoff_hz=h1, lpf_cutoff_hz=l1, **base)
    p2 = eng.VoiceParameters(hpf_cutoff_hz=h2, lpf_cutoff_hz=l2, **base)
    old, new, switched = eng.RealTimeDSPChain(SR), eng.RealTimeDSPChain(SR), eng.RealTimeDSPChain(SR)
    for c, p in ((old, p1), (new, p2), (switched, p1)):
        c.update_parameters(p)
    k = np.arange(256)
    x = lambda i: sum(  # noqa: E731
        a * np.sin(2 * np.pi * f * (k + 256 * i) / SR) for a, f in ((0.05, 120), (0.03, 997), (0.02, 3100))
    ).astype(np.float32)
    for i in range(40):
        for c in (old, new, switched):
            c.process_block(x(i))
    switched.update_parameters(p2)
    r = (k + 1) / 256
    a, b = old.process_block(x(40)).astype(np.float64), new.process_block(x(40)).astype(np.float64)
    assert np.allclose(switched.process_block(x(40)), a * (1 - r) + b * r, atol=5e-4)
    for i in range(41, 46):
        old.process_block(x(i))
        assert np.allclose(switched.process_block(x(i)), new.process_block(x(i)), atol=2e-4)


def _ai_chain(formant):
    """A chain on the AI voice path whose model hands the voice back unchanged, so only the formant EQ acts on it."""
    c = eng.RealTimeDSPChain(SR)
    c.update_parameters(eng.VoiceParameters(gate_threshold_db=-70, hpf_cutoff_hz=20, lpf_cutoff_hz=16000,
                                            formant_semitones=formant))
    c.onnx_streamer.active, c.onnx_streamer.session = True, object()
    c.onnx_streamer.process_into = lambda blk: None
    return c


@pytest.mark.parametrize("formants", [(-2.2, 2.4), (2.4, 0.0), (0.0, 3.0), (-1.2, -2.2)])
def test_ai_voice_formant_eq_crossfades_its_changes(formants):
    """With the AI voice on, the formant EQ swapped designs under the old state, and was added or removed outright when
    the slider crossed 0: a step of up to ~7% of the voice's peak at the block edge. A change is now the crossfade of
    the old and the new EQ over one block, the new one already settled on the recent voice."""
    before, after = formants
    k = np.arange(256)

    def voice(i):
        return sum((0.08 / h) * np.sin(2 * np.pi * 110 * h * (k + 256 * i) / SR + 0.3 * h) for h in range(1, 25)).astype(np.float32)

    old, new, switched = _ai_chain(before), _ai_chain(after), _ai_chain(before)
    for i in range(40):
        for c in (old, new, switched):
            c.process_block(voice(i), use_onnx=True)
    switched.update_parameters(eng.VoiceParameters(gate_threshold_db=-70, hpf_cutoff_hz=20, lpf_cutoff_hz=16000,
                                                   formant_semitones=after))
    r = (k + 1) / 256
    a, b = (c.process_block(voice(40), use_onnx=True).astype(np.float64) for c in (old, new))
    assert np.allclose(switched.process_block(voice(40), use_onnx=True), a * (1 - r) + b * r, atol=2e-4)
    for i in range(41, 45):
        old.process_block(voice(i), use_onnx=True)
        assert np.allclose(switched.process_block(voice(i), use_onnx=True), new.process_block(voice(i), use_onnx=True), atol=2e-4)


def test_ai_voice_formant_eq_starts_from_rest_after_the_preset_path():
    chain = _ai_chain(3.0)
    x = tone(200, 256)
    for _ in range(10):
        chain.process_block(x, use_onnx=True)
    assert chain._ai_eq_applied is not None and np.abs(chain.formant_zi).max() > 0
    for _ in range(3):  # the preset effects (one block of the AI path fading out first)
        chain.process_block(x, use_onnx=False)
    assert chain._ai_eq_applied is None and not chain.formant_zi.any() and not chain._ai_eq_hist.any()
    chain.process_block(x, use_onnx=True)  # the preset path fades out
    assert chain._ai_eq_applied is None
    back = chain.process_block(x, use_onnx=True)  # the AI voice fades in from silence, with a clean EQ
    assert np.all(np.isfinite(back)) and chain._ai_eq_applied is not None


def test_ai_voice_formant_eq_change_allocates_no_sample_buffers():
    chains = {f: _ai_chain(f) for f in (0.0, 2.4)}
    chain = _ai_chain(0.0)
    x = tone(200, 256)
    snaps = [chain._compile_snapshot(c._snapshot.params) for c in chains.values()]
    for i in range(4):
        chain._snapshot = snaps[i % 2]
        chain.process_block(x, use_onnx=True)
    with traced_peak() as m:
        for i in range(20):
            chain._snapshot = snaps[i % 2]  # EQ on, off, on... on every block
            chain.process_block(x, use_onnx=True)
    assert m["peak"] < 4096, f"{m['peak']} bytes allocated by AI EQ switches"


def test_band_filter_change_allocates_no_sample_buffers():
    chain = eng.RealTimeDSPChain(SR)
    x = tone(200, 256)
    designs = [eng.VoiceParameters(hpf_cutoff_hz=h, lpf_cutoff_hz=l) for h, l in ((80, 12000), (300, 3000))]
    for p in designs:  # designs made (and cached) before measuring
        chain.update_parameters(p)
        chain.process_block(x)
    snaps = [chain._compile_snapshot(p) for p in designs]
    with traced_peak() as m:
        for i in range(20):
            chain._snapshot = snaps[i % 2]  # a switch on every block
            chain.process_block(x)
    peak = m["peak"]
    assert peak < 4096, f"{peak} bytes allocated by band filter switches"


@pytest.mark.parametrize("pitches", [(-4.2, -0.9), (-4.2, -2.0), (-0.9, -4.2)])
def test_chest_resonance_ramps_instead_of_stepping(pitches):
    """The formant engine added its chest resonance below -1 semitone in one step at a block edge, so switching
    between a deep preset and a lighter one jumped by twice the voice's largest sample-to-sample move. Its amount now
    ramps from the last block's, and once faded out its filter is cleared (so the next deep preset starts clean)."""
    before, after = pitches
    fe = eng.PsychoacousticFormantAndGlottalEngine(SR)
    k = np.arange(256)
    voice = lambda i: sum(  # noqa: E731
        (0.08 / h) * np.sin(2 * np.pi * 110 * h * (k + 256 * i) / SR) for h in range(1, 12)
    ).astype(np.float32)
    out = []
    for i in range(80):
        blk = voice(i)
        fe.process_into(blk, before if i < 60 else after, -1.0)
        out.append(blk)
    d = np.abs(np.diff(np.concatenate(out)))
    edge = 60 * 256
    assert d[edge - 1] < 0.5 * d[edge - 2000 : edge - 2].max()  # no step at the switch
    if after > -1.0:
        assert fe._chest_gain_applied == 0.0 and not fe.chest_zi.any()


@pytest.mark.parametrize("pitches", [(-4.2, 0.0), (0.0, -4.2), (3.0, 0.0), (0.0, 5.5)])
def test_pitch_shift_engages_and_disengages_with_a_crossfade(pitches):
    """Radio has pitch 0, so a preset switch to or from it turned the period-locked shifter on or off at a block edge.
    The shifted voice runs ~20 ms behind the direct one, so the cut jumped to another point of the waveform: 13x the
    voice's largest sample-to-sample move. The two are now crossfaded across the switch block (tested through the
    chain, with only the pitch changing)."""
    before, after = pitches
    base = dict(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0, formant_semitones=0.3)
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.VoiceParameters(pitch_semitones=before, **base))
    k = np.arange(256)
    voice = lambda i: sum(  # noqa: E731
        (0.08 / h) * np.sin(2 * np.pi * 110 * h * (k + 256 * i) / SR) for h in range(1, 12)
    ).astype(np.float32)
    out = []
    for i in range(90):
        if i == 60:
            chain.update_parameters(eng.VoiceParameters(pitch_semitones=after, **base))
        out.append(chain.process_block(voice(i)).copy())
    d = np.abs(np.diff(np.concatenate(out).astype(np.float64)))
    edge = 60 * 256
    typical = max(d[edge - 3000 : edge - 2].max(), d[edge + 512 : edge + 3500].max())
    assert d[edge - 1] < 0.5 * typical  # no cut at the block edge
    assert chain.human_shifter._engaged == (after != 0.0)
    if before:  # switching to the AI voice: it must get the voice as it is, not a shift still fading out
        def ai_input(c, i):
            seen = []
            c.onnx_streamer.active, c.onnx_streamer.session = True, object()
            c.onnx_streamer.process_into = lambda blk: seen.append(blk.copy())
            c.process_block(voice(i), use_onnx=True)
            return seen[0]

        ref = eng.RealTimeDSPChain(SR)  # on the AI path all along (same band filter and gate in front of it)
        ref.update_parameters(eng.VoiceParameters(pitch_semitones=after, **base))
        for i in range(90):
            ref.process_block(voice(i), use_onnx=True)
        chain.update_parameters(eng.VoiceParameters(pitch_semitones=before, **base))
        for c in (ref, chain):
            for i in range(90, 100):
                c.process_block(voice(i), use_onnx=c is ref)
        chain.process_block(voice(100), use_onnx=True)  # the preset path fades out
        ref.process_block(voice(100), use_onnx=True)
        assert np.allclose(ai_input(chain, 101), ai_input(ref, 101), atol=1e-6)
        assert not chain.human_shifter._engaged
    # the shifter on its own: the whole switch block stays within the voice's normal movement
    ps = eng.CubicPeriodLockedPitchShifter(SR)
    out = []
    for i in range(90):
        blk = voice(i)
        ps.process_into(blk, before if i < 60 else after)
        out.append(blk)
    d = np.abs(np.diff(np.concatenate(out).astype(np.float64)))
    typical = max(d[edge - 3000 : edge - 2].max(), d[edge + 512 : edge + 3500].max())
    assert d[edge - 1 : edge + 256].max() < 1.1 * typical


def test_formant_filter_is_the_plain_convolution_once_it_settles():
    """The vocal-tract filter now runs as an FFT convolution over the analysis window: with a filter that has stopped
    changing (a 375 Hz tone repeats every 128 samples, so every analysis is identical), the output is exactly the
    filter's linear convolution of the input."""
    fe = eng.PsychoacousticFormantAndGlottalEngine(SR)
    k = np.arange(256 * 60)
    x = (0.1 * np.sin(2 * np.pi * 375.0 * k / SR)).astype(np.float32)
    out = []
    for i in range(60):
        blk = x[i * 256 : (i + 1) * 256].copy()
        fe.process_into(blk, 0.0, 1.5)
        out.append(blk)
    ref = signal.lfilter(fe._h_min.astype(np.float64), [1.0], x.astype(np.float64))
    assert np.allclose(out[-1], ref[-256:], atol=2e-5)


def test_formant_filter_changes_without_a_transient():
    """Each new filter (it follows the voice every piece, and jumps at a preset switch) ran on the state the previous
    one left, a transient in the first ~2 ms of the block: at a switch from pitch -4.2 to 0 it doubled the voice's
    largest sample-to-sample move inside the switch block. Successive filters are now crossfaded."""
    base = dict(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0, formant_semitones=0.3)
    k = np.arange(256)
    voice = lambda i: sum(  # noqa: E731
        (0.08 / h) * np.sin(2 * np.pi * 110 * h * (k + 256 * i) / SR) for h in range(1, 12)
    ).astype(np.float32)
    for before, after in ((-4.2, 0.0), (3.0, 0.0), (0.0, -4.2)):
        chain = eng.RealTimeDSPChain(SR)
        chain.update_parameters(eng.VoiceParameters(pitch_semitones=before, **base))
        out = []
        for i in range(90):
            if i == 60:
                chain.update_parameters(eng.VoiceParameters(pitch_semitones=after, **base))
            out.append(chain.process_block(voice(i)).copy())
        d = np.abs(np.diff(np.concatenate(out).astype(np.float64)))
        edge = 60 * 256
        typical = max(d[edge - 3000 : edge - 2].max(), d[edge + 768 : edge + 3500].max())
        assert d[edge - 1 : edge + 768].max() < 1.2 * typical, (before, after)


def test_formant_engine_fades_out_when_both_sliders_reach_zero():
    """With pitch and formant both at 0 the engine stops; it used to cut from the filtered voice (with its chest
    resonance) to the plain one mid-waveform. It now spends one piece fading out, then passes the voice untouched."""
    fe = eng.PsychoacousticFormantAndGlottalEngine(SR)
    k = np.arange(256)
    voice = lambda i: sum(  # noqa: E731
        (0.08 / h) * np.sin(2 * np.pi * 110 * h * (k + 256 * i) / SR) for h in range(1, 12)
    ).astype(np.float32)
    out = []
    for i in range(70):
        blk = voice(i)
        fe.process_into(blk, -4.2 if i < 60 else 0.0, -2.2 if i < 60 else 0.0)
        out.append(blk)
    d = np.abs(np.diff(np.concatenate(out).astype(np.float64)))
    edge = 60 * 256
    assert d[edge - 1 : edge + 256].max() < 1.2 * max(d[edge - 3000 : edge - 2].max(), d[edge + 256 :].max())
    assert np.array_equal(out[-1], voice(69)) and not fe._tract_on  # then the plain voice, untouched
    blk = voice(70)
    fe.record(blk)  # the AI voice path: the input is only recorded
    assert np.array_equal(blk, voice(70))


def test_formant_engine_keeps_the_level_of_a_nearly_flat_setting():
    """The engine's minimum-phase filter was tapered with a symmetric Tukey window, which zeroed its first tap (the
    one carrying most of the signal): with an almost flat setting it cut the voice by 40 dB."""
    fe = eng.PsychoacousticFormantAndGlottalEngine(SR)
    x = tone(200, 256 * 40, amp=0.1)
    out = []
    for i in range(40):
        blk = x[i * 256 : (i + 1) * 256].copy()
        fe.process_into(blk, 0.0, 0.06)
        out.append(blk)
    y = np.concatenate(out)[-256 * 10 :]
    gain_db = 20 * np.log10(np.sqrt(np.mean(y**2)) / np.sqrt(np.mean(x[-256 * 10 :] ** 2)))
    assert abs(gain_db) < 1.0
    assert fe._h_min[0] > 0.5  # the main tap survives the taper



def test_formant_correction_moves_f1_back_after_a_big_shift():
    """Resampling the voice up 8 semitones moves an /a/'s F1 from 700 to ~1110 Hz; with formants at 0 the correction
    should put it back. Measured over 10.7 ms with a 0.5 ms lifter, the envelope smeared F1 and F2 into one hump
    (the voice's harmonics are 1-2 analysis bins apart) and the correction won back only 5 dB of the 13 dB the shift
    moved between the two bands. Over 21 ms, with a 1.33 ms lifter, it wins back 8."""
    n = 256 * 100
    k = np.arange(n)
    voice = np.zeros(n)
    for h in range(1, 82):  # 110 Hz, formants 700 / 1220 / 2600 Hz
        f = 110.0 * h
        env = sum(
            a / np.sqrt((1 - (f / fc) ** 2) ** 2 + (f / (fc * q)) ** 2)
            for fc, q, a in ((700, 8, 1.0), (1220, 10, 0.5), (2600, 12, 0.25))
        )
        voice += env / h * np.sin(2 * np.pi * f * k / SR + h * h)
    x = (0.1 * voice / np.sqrt(np.mean(voice**2))).astype(np.float32)
    shifter = eng.CubicPeriodLockedPitchShifter(SR)
    fe = eng.PsychoacousticFormantAndGlottalEngine(SR)
    shifted, corrected = x.copy(), x.copy()
    for i in range(100):
        blk = shifted[i * 256 : (i + 1) * 256]
        shifter.process_into(blk, 8.0)
        out = blk.copy()
        fe.process_into(out, 8.0, 0.0)
        corrected[i * 256 : (i + 1) * 256] = out

    def f1_over_shifted_f1(y):
        y = y[256 * 40 :]
        spec = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        f = np.fft.rfftfreq(len(y), 1 / SR)
        return 10 * np.log10(spec[(f >= 550) & (f < 850)].sum() / spec[(f >= 950) & (f < 1350)].sum())

    assert f1_over_shifted_f1(shifted) < -5.0  # the shift did move F1 up
    assert f1_over_shifted_f1(corrected) - f1_over_shifted_f1(shifted) > 6.5


def test_formant_correction_keeps_every_voice_at_its_level():
    """The correction was held at 0 dB on average (in dB, over 190-4200 Hz), so its effect on loudness depended on the
    voice: a correction that lifts the formants and cuts the weak bins between them made one voice 3.5 dB louder and
    another 0.5 dB quieter at +8 semitones. It now keeps each voice's energy, to within a dB for a voice with sparse
    harmonics (the chest resonance of the deep presets is left out here: it adds to the voice on purpose)."""
    k = np.arange(256 * 60)

    def voice(f0, bumps):
        out = np.zeros(len(k))
        for h in range(1, int(7000 / f0)):
            f = f0 * h
            out += (1 + sum(a * np.exp(-(((f - fc) / bw) ** 2)) for fc, bw, a in bumps)) / h * np.sin(
                2 * np.pi * f * k / SR + h * h
            )
        return (0.1 * out / np.sqrt(np.mean(out**2))).astype(np.float32)

    voices = [
        voice(120.0, [(700, 150, 3), (1200, 200, 2)]),
        voice(210.0, [(300, 100, 4), (2300, 250, 3)]),
        voice(160.0, [(500, 120, 2), (1800, 200, 3), (2600, 250, 2)]),
    ]
    for pitch, formant in ((3.0, 1.2), (5.5, 2.4), (8.0, 3.3), (0.0, 0.3)):
        for x in voices:
            fe = eng.PsychoacousticFormantAndGlottalEngine(SR)
            y = x.copy()
            for i in range(60):
                fe.process_into(y[i * 256 : (i + 1) * 256], pitch, formant)
            gain_db = 20 * np.log10(np.sqrt(np.mean(y[-256 * 20 :] ** 2)) / np.sqrt(np.mean(x[-256 * 20 :] ** 2)))
            assert abs(gain_db) < 1.0, (pitch, formant, gain_db)

@pytest.mark.parametrize("name", list(eng.TACTICAL_PRESETS))
def test_presets_keep_the_voice_level(name):
    """With that window the presets came out 6 to 22 dB below the voice (Radio's 11 dB drive never saturated, and the
    bypass toggle jumped up by as much). Every preset now stays within a few dB of the voice going in."""
    k = np.arange(256 * 80)
    x = sum((0.06 / h) * np.sin(2 * np.pi * 120 * h * k / SR + h) for h in range(1, 30)).astype(np.float32)
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.preset_parameters(name))
    y = np.concatenate([chain.process_block(x[i * 256 : (i + 1) * 256]).copy() for i in range(80)])[-256 * 30 :]
    gain_db = 20 * np.log10(np.sqrt(np.mean(y**2)) / np.sqrt(np.mean(x[-256 * 30 :] ** 2)))
    assert -4.0 < gain_db < 4.0, f"{name}: {gain_db:.1f} dB"


# ------------------------------------------------------------------------------------------------ iterations 141-160
def spoken(freq=120.0, seconds=1.0, sr=SR, amp=0.3, seed=0):
    """A buzz with a voice's formants (glottal pulses through three resonances), peak ``amp``."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    phase = np.cumsum(freq * (1 + 0.01 * np.sin(2 * np.pi * 5 * np.arange(n) / sr)) / sr) + rng.random()
    x = np.diff(np.floor(phase), prepend=0.0)
    for f, bw in ((600.0, 90.0), (1200.0, 110.0), (2600.0, 160.0)):
        r = np.exp(-np.pi * bw / sr)
        x = signal.lfilter([1 - r], [1, -2 * r * np.cos(2 * np.pi * f / sr), r * r], x)
    return (x * (amp / np.abs(x).max())).astype(np.float32)


def float_state(obj, seen=None):
    """(name, array) for every float array an effect keeps, its parts' included."""
    seen = set() if seen is None else seen
    for name, value in vars(obj).items():
        parts = value if isinstance(value, (list, tuple)) else [value]
        for part in parts:
            if id(part) in seen:
                continue
            seen.add(id(part))
            if isinstance(part, np.ndarray) and part.dtype.kind == "f":
                yield f"{type(obj).__name__}.{name}", part
            elif type(part).__module__ == eng.__name__ and hasattr(part, "__dict__"):
                yield from float_state(part, seen)


@pytest.mark.parametrize("quiet", ["digital silence", "a hiss under the gate"])
@pytest.mark.parametrize("name", ["Deep Shadow (Omen)", "Cybernetic Agent (KAY/O)", "Female Cute (Airy)"])
def test_silence_leaves_no_denormal_numbers_in_the_effects(name, quiet):
    """Muted, or simply not talking, the reverb and the filters filled with denormal numbers (all 7,000 samples of the
    reverb after a few seconds) and stayed that way: a block then took five times as long as one of speech."""
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(eng.TACTICAL_PRESETS[name])
    voice = spoken(seconds=1.0)
    rest = np.zeros(20 * SR, np.float32)
    if quiet != "digital silence":
        rest += (3e-4 * np.random.default_rng(0).standard_normal(len(rest))).astype(np.float32)
    x = np.concatenate([voice, rest])
    for i in range(0, len(x) - 255, 256):
        out = chain.process_block(x[i : i + 256])
    tiny = np.finfo(np.float32).tiny
    bad = {n: int(((a != 0) & (np.abs(a) < tiny)).sum()) for n, a in float_state(chain) if a.dtype == np.float32}
    assert len(bad) > 40 and sum(bad.values()) <= 2, {k: v for k, v in bad.items() if v}
    assert np.abs(out).max() < 1e-12  # nobody can hear what keeps them away


def word_with_a_burst(seed):
    """"back": a vowel, 50-80 ms of closure, a 6 ms burst of 2.5-9 kHz noise, a vowel. -> (samples, start, length)"""
    rng = np.random.default_rng(seed)
    first, second = spoken(120.0, 0.35, seed=seed), spoken(125.0, 0.25, seed=seed + 1000)
    for v in (first, second):
        ramp = np.minimum(1.0, np.arange(len(v)) / 480)
        v *= (ramp * ramp[::-1]).astype(np.float32)
    n = int(0.006 * SR)
    burst = signal.sosfilt(signal.butter(4, [2500 / 24000, 9000 / 24000], "bandpass", output="sos"), rng.standard_normal(n))
    burst *= 0.06 / np.sqrt(np.mean(burst**2)) * np.exp(-np.arange(n) / 150)
    closure = np.zeros(int((0.05 + rng.random() * 0.03) * SR))
    x = np.concatenate([first, closure, burst, np.zeros(2400), second, np.zeros(4800)]).astype(np.float32)
    offset = int(rng.integers(0, 256))  # the burst falls anywhere in a block
    return x[offset:], len(first) + len(closure) - offset, n


HIGH = signal.butter(4, 3500 / 24000, "highpass", output="sos")


def shifted(x, semitones, block=256):
    shifter, y = eng.CubicPeriodLockedPitchShifter(SR), x.copy()
    for i in range(0, len(y), block):
        shifter.process_into(y[i : i + block], semitones)
    return y


@pytest.mark.parametrize("block", [100, 256, 512])
@pytest.mark.parametrize("semitones", [-4.2, -2.5, -7.0, -12.0])
def test_a_deep_voice_keeps_every_consonant_burst(semitones, block):
    """Pitched down, the shifter falls behind and jumps forward by 5-21 ms, without looking at what it jumped over: about
    one p, t or k burst in seven was never heard ("back" became "ba")."""
    lost = 0
    for seed in range(40):
        x, at, n = word_with_a_burst(seed)
        y = shifted(x, semitones, block)
        heard = np.sum(signal.sosfilt(HIGH, y)[at + 60 : at + n + 3000] ** 2)
        lost += heard < 0.1 * np.sum(signal.sosfilt(HIGH, x)[at : at + n] ** 2)
    assert lost == 0


@pytest.mark.parametrize("sizes", [(256,), (128,), (512, 2048), (100, 37, 256, 1)])
def test_attacks_are_noted_where_they_start_whatever_the_block_size(sizes):
    x, at, n = word_with_a_burst(3)
    shifter, i, k = eng.CubicPeriodLockedPitchShifter(SR), 0, 0
    while i < at + n + 400:
        size = sizes[k % len(sizes)]
        shifter.record(x[i : i + size])
        i, k = i + size, k + 1
    assert shifter._written == i and shifter._attack_between(at - 64, at + 64) is not None
    assert shifter._attack_between(at - 2400, at - 64) is None and shifter._attack_between(at + 192, i) is None
    steady = eng.CubicPeriodLockedPitchShifter(SR)
    voice = spoken(90.0, 1.0)
    for i in range(0, SR, 480):
        steady.record(voice[i : i + 480])
    assert steady._attack_between(4800, SR) is None  # a voice's own pulses are no attacks


@pytest.mark.parametrize("semitones", [1.0, 4.0, 5.5, 8.0, 12.0])
def test_a_high_voice_says_every_consonant_burst_once(semitones):
    """Pitched up, the shifter catches up with the voice and jumps back over what it has just played: a p, t or k among it
    was heard again 5 to 18 ms later, a stutter ("t-t")."""
    lead, rng, twice, lost = spoken(118.0, 1.2, seed=4), np.random.default_rng(9), 0, 0
    for seed in range(40):
        x, at, n = word_with_a_burst(seed)
        k = int(rng.integers(0, SR))  # the burst comes at any moment between two jumps
        x, at = np.concatenate([lead[:k], np.zeros(1200, np.float32), x]), at + k + 1200
        high = signal.sosfilt(HIGH, shifted(x, semitones))[at + 60 : at + n + 2400] ** 2
        level = np.convolve(high, np.ones(96), "same")
        peak = int(np.argmax(level))
        first = level[peak]
        level[max(0, peak - 260) : peak + 260] = 0
        twice += level.max() > 0.25 * first
        lost += high.sum() < 0.1 * np.sum(signal.sosfilt(HIGH, x)[at : at + n] ** 2)
    assert twice <= 1 and lost == 0


@pytest.mark.parametrize("semitones", [-12.0, -7.0, -4.2, 4.0, 8.0, 12.0])
def test_a_splice_moved_for_a_burst_still_lands_in_phase(semitones):
    """Put off or brought forward, a splice picks a jump that fits, like any other: in the voice, a jump clamped onto the
    limit lands at a random phase, a crackle."""
    landed = []
    for seed in range(12):
        x, _, _ = word_with_a_burst(seed)
        shifter = eng.CubicPeriodLockedPitchShifter(SR)
        find = shifter._find_period_locked_delay

        def spy(w, search_dir, shifter=shifter, find=find):
            delay = find(w, search_dir)
            quiet = shifter._splice_corr == 1.0  # nothing there to match
            landed.append((delay, quiet))
            return delay

        shifter._find_period_locked_delay = spy
        y = x.copy()
        for i in range(0, len(y), 256):
            shifter.process_into(y[i : i + 256], semitones)
    assert len(landed) > 12
    assert all(quiet or shifter.SPLICE_MIN + 1 < d < shifter.SPLICE_MAX - 1 for d, quiet in landed), max(landed)


@pytest.mark.parametrize("block", [64, 128, 256, 512])
@pytest.mark.parametrize("semitones, at_most_ms", [(1.0, 12.0), (3.0, 12.0), (5.5, 13.0), (8.0, 14.5)])
def test_a_high_voice_is_no_later_than_it_has_to_be(semitones, at_most_ms, block):
    """The head always turned back with 330 samples in hand, whatever the pitch and the buffer: the voice was 14 to 17 ms
    late, 2.5 to 5 ms more than needed. What the splice search compares with must still have been recorded."""
    shifter = eng.CubicPeriodLockedPitchShifter(SR)
    find, recorded, delays = shifter._find_period_locked_delay, [], []

    def spy(w, search_dir):
        recorded.append(shifter._written - (w - shifter.delay_a))  # how much there is from where head A reads on
        return find(w, search_dir)

    shifter._find_period_locked_delay = spy
    for freq in (90.0, 120.0, 160.0, 220.0):
        y = spoken(freq, 1.5, seed=int(freq))
        for i in range(0, len(y) - block + 1, block):
            shifter.process_into(y[i : i + block], semitones)
            if i > SR // 2:
                delays.append(shifter.delay_a / 48.0)
    assert np.mean(delays) < at_most_ms - (block < 256) and min(recorded) >= shifter.REF_LEN and len(recorded) > 8


@pytest.mark.parametrize("block", [64, 128, 256, 512])
@pytest.mark.parametrize("semitones", [-2.0, -4.2, -7.0])
def test_a_deep_voice_is_later_only_for_a_low_speaker(semitones, block):
    """The head always waited until the longest pitch period there is (46 Hz) fitted into its jump: every voice was 20 ms
    late, 4 to 5 ms more than one from ~80 Hz up needs. A lower one keeps the room, and all of them jump in phase."""
    late = {}
    for freq in (62.0, 100.0, 120.0, 160.0, 220.0):
        shifter = eng.CubicPeriodLockedPitchShifter(SR)
        find, match, delays = shifter._find_period_locked_delay, [], []

        def spy(w, search_dir, shifter=shifter, find=find, match=match):
            delay = find(w, search_dir)
            match.append(shifter._splice_corr)
            return delay

        shifter._find_period_locked_delay = spy
        y = spoken(freq, 2.5, seed=int(freq))
        for i in range(0, len(y) - block + 1, block):
            shifter.process_into(y[i : i + block], semitones)
            if i > SR:
                delays.append(shifter.delay_a / 48.0)
        late[freq] = np.mean(delays)
        assert min(match[2:]) > 0.9 and len(match) > 6, (freq, min(match[2:]))
    assert max(late[f] for f in (100.0, 120.0, 160.0, 220.0)) < 18.0 and late[62.0] < 21.0, late


def chain_output(x, name, block=256):
    """What a preset makes of ``x`` with everything but the shift, the formants and the consonants off."""
    p = eng.VoiceParameters(**{**asdict(eng.TACTICAL_PRESETS[name]), "reverb_mix": 0.0, "drive_db": 0.0, "ring_mod_mix": 0.0,
                               "output_gain_db": 0.0})
    chain = eng.RealTimeDSPChain(SR)
    chain.update_parameters(p)
    return np.concatenate([chain.process_block(x[i : i + block]).copy() for i in range(0, len(x) - block + 1, block)])


@pytest.mark.parametrize("block", [128, 256, 512])
@pytest.mark.parametrize("name", ["Deep Shadow (Omen)", "Female Natural (Clear)", "Female Cute (Airy)"])
def test_an_s_comes_out_as_it_went_in_without_a_crackle_under_it(name, block):
    """The band the restore mixes in was read at another delay in every block, a cut in it 94 to 375 times a second: an
    "s" of 5.5-9 kHz came out with energy at 0.2-3.5 kHz only 30-38 dB below it, a faint crackle, and was not alike."""
    band = lambda lo, hi, order=8: signal.butter(order, [lo / 24000, hi / 24000], "bandpass", output="sos")  # noqa: E731
    s = signal.sosfilt(band(5500, 9000), np.random.default_rng(0).standard_normal(2 * SR)).astype(np.float32)
    s *= 0.05 / np.sqrt(np.mean(s**2))
    y = chain_output(s, name, block)[SR // 2 :]
    power = np.abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
    freq = np.fft.rfftfreq(len(y), 1 / SR)
    assert 10 * np.log10(power[(freq > 200) & (freq < 3500)].sum() / power.sum()) < -50
    said, heard = s[SR // 2 : SR // 2 + 9600], signal.sosfiltfilt(band(5500, 9000, 4), y)[: 9600 + 2400]
    alike = np.correlate(heard, said, "valid")
    at = int(np.argmax(np.abs(alike)))
    likeness = abs(alike[at]) / np.linalg.norm(said) / np.linalg.norm(heard[at : at + len(said)])
    assert likeness > 0.4, likeness  # (0.1 before)


@pytest.mark.parametrize("name", ["Deep Shadow (Omen)", "Female Natural (Clear)", "Female Cute (Airy)", "Female Husky (Low)"])
def test_the_restored_consonant_and_the_shifted_one_are_heard_as_one(name):
    """The restore of a burst was over by the time the shifter played it, 20 ms later: it never got its crisp edge back.
    Now it does, in step with the shifted burst."""
    likeness, twice = [], 0
    for seed in range(24):
        x, at, n = word_with_a_burst(seed)
        y = signal.sosfilt(HIGH, chain_output(x, name))[at : at + n + 2400]
        said = signal.sosfilt(HIGH, x)[at : at + n]
        alike = np.correlate(y, said, "valid")
        k = int(np.argmax(np.abs(alike)))
        likeness.append(abs(alike[k]) / np.linalg.norm(said) / np.linalg.norm(y[k : k + n]))
        level = np.convolve(y**2, np.ones(96), "same")
        peak = int(np.argmax(level))
        first = level[peak]
        level[max(0, peak - 260) : peak + 260] = 0
        twice += level.max() > 0.25 * first
    assert np.mean(likeness) > (0.33 if "Omen" in name else 0.42) and twice <= 1, (np.mean(likeness), twice)  # (0.13 to 0.34 before)


def test_the_restore_follows_a_switch_to_a_voice_without_pitch():
    """In the middle of an "s", from a pitched preset (the voice 20 ms late) to Radio's pitch 0 (not late at all) and
    back: the restored band changes over in fades, never with a cut."""
    noise = np.random.default_rng(0).standard_normal(SR)
    s = (0.03 * signal.sosfilt(signal.butter(8, [5500 / 24000, 9000 / 24000], "bandpass", output="sos"), noise)).astype(np.float32)
    chain, out = eng.RealTimeDSPChain(SR), []
    params = {**asdict(eng.TACTICAL_PRESETS["Female Natural (Clear)"]), "formant_semitones": 0.0, "output_gain_db": 0.0}
    for i in range(0, SR - 255, 256):
        params["pitch_semitones"] = 0.0 if 60 <= i // 256 < 120 else 5.5
        chain.update_parameters(eng.VoiceParameters(**params))
        out.append(chain.process_block(s[i : i + 256]).copy())
        assert (chain._restore_delay == 0) == (61 <= i // 256 < 121) or i // 256 in (0, 60, 120)
    under = signal.sosfilt(signal.butter(8, [200 / 24000, 3500 / 24000], "bandpass", output="sos"), np.concatenate(out))
    blocks = np.sqrt(np.mean(under[: len(under) // 256 * 256].reshape(-1, 256) ** 2, axis=1))
    assert max(blocks[58:64].max(), blocks[118:124].max()) < 0.12 * np.sqrt(np.mean(s**2))


@pytest.mark.parametrize("name", ["Pitch Clean (Up / Helium-Lite)", "Female Natural (Clear)", "Female Cute (Airy)"])
def test_a_shout_is_turned_down_instead_of_bent(name):
    """The female presets add up to 4.6 dB: a shout went far into the soft limiter, which bent every peak (8 to 10%
    distortion). It is turned down first now, at once, and comes back up when it is over."""
    level = 0.75 + 0.25 * np.sin(2 * np.pi * 3 * np.arange(2 * SR) / SR)
    shout = (spoken(190.0, 2.0) * level).astype(np.float32)
    shout *= 0.95 / np.abs(shout).max()
    params = eng.VoiceParameters(**{**asdict(eng.TACTICAL_PRESETS[name]), "reverb_mix": 0.0})
    outs = []
    for limited in (True, False):
        chain = eng.RealTimeDSPChain(SR)
        chain.update_parameters(params)
        if not limited:
            chain._soft_limit = chain._ride_gain = lambda *a: None
        outs.append(np.concatenate([chain.process_block(shout[i : i + 256]).copy() for i in range(0, len(shout) - 255, 256)]))
        if limited:
            assert chain._ride < 0.9
            for i in range(0, SR, 256):  # a second later: as before
                chain.process_block((0.1 * shout[i : i + 256]).astype(np.float32))
            assert chain._ride > 0.99
    a, b = (y[SR // 2 :][: SR // 960 * 960].reshape(-1, 960) for y in outs)
    gain = np.sum(a * b, axis=1, keepdims=True) / np.sum(b * b, axis=1, keepdims=True)  # (a slow change is no distortion)
    assert np.sqrt(np.sum((a - gain * b) ** 2) / np.sum(a**2)) < 0.04
    assert np.abs(outs[0]).max() < 0.86


def test_the_gain_ride_leaves_normal_speech_alone_and_never_steps():
    chain = eng.RealTimeDSPChain(SR)
    x = (0.79 * np.sin(2 * np.pi * 200 * np.arange(4096) / SR)).astype(np.float32)
    for i in range(0, 4096, 256):
        y = x[i : i + 256].copy()
        chain._ride_gain(y, np.zeros(256, np.float32))
        assert np.array_equal(y, x[i : i + 256])
    gains = []
    rng = np.random.default_rng(1)
    for k in range(400):  # loud and quiet blocks in any order: the gain follows without a step
        n = int(rng.choice([32, 128, 256, 1024]))
        y = np.full(n, float(rng.uniform(0.2, 3.0) if k < 200 else 0.2), np.float32)
        level = y[0]
        chain._ride_gain(y, np.zeros(n, np.float32))
        gains.append(y / level)
        assert abs(y[-1] / level - chain._ride) < 1e-6 and y[-1] <= 0.8 + 1e-5
    gains = np.concatenate([np.ones(1), *gains])
    assert np.abs(np.diff(gains)).max() < 0.8 / 32 + 1e-6 and chain._ride == 1.0


@pytest.mark.parametrize("block", [64, 256, 1024])
@pytest.mark.parametrize("pitches", [(-12.0, 0.3), (-12.0, -5.0), (-12.0, 0.0), (0.0, -12.0), (12.0, -12.0), (-4.2, 4.5)])
def test_a_new_pitch_never_gives_a_burst(pitches, block):
    """The formant filter fitted to the pitch being left faded out over the first 5 ms of the new voice. Fitted to a voice
    an octave down, with next to nothing above 2-4 kHz, it lifted what the new one had there by up to 26 dB: a crack 15 dB
    louder than the voice when a preset or the slider went from -12 to any other pitch, 8 dB from -4 to +4.5. And the new
    filter was made from the old voice still in its window, up to 10 dB too loud for another 20 ms."""
    before, after = pitches
    voice = spoken(120.0, 0.9)
    worst = []
    for at in range(16384, 16384 + 6 * 1024, 1024):  # (six moments of the voice)
        chain = eng.RealTimeDSPChain(SR)
        chain._ride_gain = chain._soft_limit = lambda *a: None  # (they would hide how large it is)
        base = dict(gate_threshold_db=-70.0, hpf_cutoff_hz=20.0, lpf_cutoff_hz=16000.0)
        chain.update_parameters(eng.VoiceParameters(pitch_semitones=before, **base))
        out = []
        for i in range(0, at + 12288, block):
            if i == at:
                chain.update_parameters(eng.VoiceParameters(pitch_semitones=after, **base))
            out.append(chain.process_block(voice[i : i + block]).copy())
        y = np.abs(np.concatenate(out))
        worst.append(y[at : at + 2048].max() / max(y[at - 4096 : at].max(), y[at + 4096 :].max()))
    assert max(worst) < 1.2, np.round(worst, 2)


@pytest.mark.parametrize("n", [32, 256, 1024])
@pytest.mark.parametrize("pitches", [(-7.0, 5.0), (4.0, 7.0), (5.5, 0.0), (0.0, -4.2)])
def test_the_shifter_gives_both_voices_when_the_pitch_changes(pitches, n):
    """What the formant engine crossfades: the block at the pitch being left, exactly as if it had stayed, and the voice
    at the new pitch, going back in one piece without a jump."""
    before, after = pitches
    x = spoken(150.0, 0.6)
    ps, stayed = eng.CubicPeriodLockedPitchShifter(SR), eng.CubicPeriodLockedPitchShifter(SR)
    at = 40 * 256
    for i in range(0, at, n):
        for s in (ps, stayed):
            s.process_into(x[i : i + n].copy(), before)
        assert (ps.change() is None) == (i > 0 or not before)
    new, old = x[at : at + n].copy(), x[at : at + n].copy()
    stayed.upper_bound, stayed._lower_extra = 1e9, -1e9  # (the voice being left starts no splice)
    stayed._burst_needs_delay = lambda *a: False
    ps.process_into(new, after)
    stayed.process_into(old, before)
    left, arrived = ps.change()
    m = min(n, 256)
    assert len(left) == m and np.array_equal(left, old[:m])
    if before and after:
        assert np.array_equal(arrived[-m:], new[:m])
    d = np.abs(np.diff(arrived.astype(np.float64)))
    assert d[-m - 1] <= d.max() and d.max() < 1.6 * np.abs(np.diff(x[at - 4096 : at])).max()
    if not after:
        assert np.array_equal(arrived, x[at + m - 1024 : at + m])
    ps.process_into(x[at + n : at + 2 * n].copy(), after)
    assert ps.change() is None  # once per change
    ps.process_into(x[at : at + n].copy(), before)
    ps.record(x[at : at + n])  # the AI voice takes over: nothing left to fade
    assert ps.change() is None


def test_a_pitch_change_allocates_no_sample_buffers():
    chain = eng.RealTimeDSPChain(SR)
    x = spoken(150.0, 0.5)[:256]
    pitches = [eng.VoiceParameters(pitch_semitones=p) for p in (-5.0, 4.0, 0.0)]
    for p in pitches * 8:
        chain.update_parameters(p)
        chain.process_block(x)
    snaps = [chain._compile_snapshot(p) for p in pitches]
    with traced_peak() as m:
        for i in range(30):
            chain._snapshot = snaps[i % 3]  # another pitch on every block
            chain.process_block(x)
    assert m["peak"] < 24 * 1024, m["peak"]  # (pocketfft's workspace for a splice, as for a steady pitch)


def speech_noise(seconds, rng):
    """Noise with the spectrum that speech has over a long time (Byrne et al. 1994), at an RMS level of 1."""
    n = int(seconds * SR)
    hz = np.fft.rfftfreq(n, 1 / SR)
    third = [38.6, 43.5, 54.4, 57.7, 56.8, 60.2, 60.3, 59.0, 62.1, 62.1, 60.5, 56.8, 53.7, 53.0, 52.0, 48.7, 48.1, 46.8,
             45.6, 44.5, 44.3, 43.7, 43.4, 41.3, 40.7]
    centres = np.log10(63.1) + np.arange(25) / 10
    density = np.interp(np.log10(np.maximum(hz, 1.0)), centres, third - 10 * centres, left=-100.0, right=-100.0)
    x = np.fft.irfft(np.fft.rfft(rng.standard_normal(n)) * 10 ** (density / 20), n)
    return x / np.sqrt(np.mean(x * x))


@pytest.mark.parametrize("seed", SEEDS)
def test_the_noise_gate_opens_for_the_same_voice_whatever_the_band(seed):
    """The gate looks at the voice after the preset's band filter. On Radio (420 to 2900 Hz) the same voice is 4 dB
    quieter there and more, and a player with a quiet microphone lost a third of their words on that preset alone."""
    rng = np.random.default_rng(seed)
    voice = speech_noise(1.0, rng)
    threshold = float(rng.uniform(-60.0, -35.0))
    bands = [(20.0, 16000.0), (420.0, 2900.0), (float(rng.uniform(40, 600)), float(rng.uniform(1800, 16000)))]
    needs = []
    for hpf, lpf in bands:
        chain = eng.RealTimeDSPChain(SR)
        chain.update_parameters(eng.VoiceParameters(gate_threshold_db=threshold, hpf_cutoff_hz=hpf, lpf_cutoff_hz=lpf))
        x = (voice * 10 ** (np.linspace(threshold - 12.0, threshold + 12.0, len(voice)) / 20)).astype(np.float32)
        opened = None
        for i in range(0, len(x) - 255, 256):
            chain.process_block(x[i : i + 256].copy())
            if chain._gate_open:
                opened = -12.0 + 24.0 * i / len(x)  # how far the voice's level is from the threshold
                break
        needs.append(opened)
    assert None not in needs and max(needs) - min(needs) < 4.0, (bands, needs)  # (a block's level varies by 2 dB or so)


def test_a_narrow_band_never_opens_the_gate_to_everything():
    assert eng.speech_left_by(20.0, 20000.0) > 0.99
    cuts = [eng.speech_left_by(hpf, 2900.0) for hpf in range(20, 2000, 20)]
    assert all(a >= b for a, b in zip(cuts, cuts[1:])) and min(cuts) >= 0.25
    assert eng.speech_left_by(1500.0, 1600.0) == 0.25
    for params in eng.TACTICAL_PRESETS.values():
        kept = 20 * np.log10(eng.speech_left_by(params.hpf_cutoff_hz, params.lpf_cutoff_hz))
        assert (-5.0 < kept < -3.0) if params.hpf_cutoff_hz == 420.0 else (-0.7 < kept <= 0.0), params.name


@pytest.mark.parametrize("seed", SEEDS)
def test_a_quiet_voice_turned_up_sounds_like_a_loud_one(seed):
    """The boost comes after the gate, which hears the microphone as it is, and before everything that goes by the level
    (Radio's overdrive, the consonants): a voice 6 to 18 dB quieter and turned up by as much gives the same sound."""
    rng = np.random.default_rng(seed)
    preset, down = list(eng.TACTICAL_PRESETS)[seed % 8], float(rng.uniform(6.0, 18.0))
    n = 48000 * 2 // 256 * 256
    t = np.arange(n) / 48000
    phase = 2 * np.pi * np.cumsum(rng.uniform(90, 220) * 2 ** (0.1 * np.sin(2 * np.pi * 0.7 * t))) / 48000
    voice = sum(np.sin(k * phase) / k for k in range(1, 12)) + 0.3 * rng.standard_normal(n)
    voice = (0.12 * voice * np.clip(1.4 * np.sin(np.pi * 2.3 * t) ** 2 - 0.3, 0.0, 1.0)).astype(np.float32)

    def run(sound, params, boost):
        chain = eng.RealTimeDSPChain(48000)
        chain.update_parameters(params)
        chain.boost = boost
        return np.concatenate([chain.process_block(sound[i : i + 256].copy()).copy() for i in range(0, n, 256)])

    loud, quiet = eng.preset_parameters(preset), eng.preset_parameters(preset)
    quiet.gate_threshold_db -= down
    factor = 10 ** (down / 20)
    level = lambda out: 20 * np.log10(np.sqrt(np.mean(out**2)))
    normal, turned_up = run(voice, loud, 1.0), run(voice / np.float32(factor), quiet, factor)
    assert level(normal) > -40.0 and level(turned_up) == pytest.approx(level(normal), abs=0.3), (preset, down)
    # The pitch shifter may cut the same wave one period earlier or later for a difference in the 7th digit. Without it
    # the two are the same, sample by sample
    loud.pitch_semitones = quiet.pitch_semitones = 0.0
    normal, turned_up = run(voice, loud, 1.0), run(voice / np.float32(factor), quiet, factor)
    assert np.abs(turned_up - normal).max() < 2e-3, (preset, down)
    if preset == "Tactical Comms (Radio)":  # (without the boost its overdrive has nothing to bite on)
        assert np.abs(run(voice / np.float32(factor), quiet, 1.0) * factor - normal).max() > 0.02


def test_turning_the_voice_up_or_down_does_not_click():
    params = eng.preset_parameters("Female Natural (Clear)")
    params.pitch_semitones = params.formant_semitones = 0.0
    chain = eng.RealTimeDSPChain(48000)
    chain.update_parameters(params)
    tone = (0.05 * np.sin(2 * np.pi * 300 * np.arange(256 * 200) / 48000)).astype(np.float32)
    boosts = {60: 4.0, 100: 8.0, 101: 1.0, 130: 5.0}
    out = []
    for k in range(200):
        chain.boost = boosts.get(k, chain.boost)
        out.append(chain.process_block(tone[k * 256 : (k + 1) * 256].copy()).copy())
    out = np.concatenate(out)
    steepest = 2 * np.pi * 300 / 48000 * 0.891  # of this tone at the limiter's ceiling
    assert np.abs(np.diff(out[256 * 20 :])).max() < 1.6 * steepest
    level = [np.abs(out[256 * k : 256 * (k + 4)]).max() for k in (50, 90, 120, 190)]
    assert level[1] == pytest.approx(4 * level[0], rel=0.05) and level[2] == pytest.approx(level[0], rel=0.05)
