"""What the AI voice hears of the past: RMVPE's pitch (pitch_model.py), the generator's 2 s, and voices that play only the
end of them. The models are the stand-ins of onnx_models.py, on the CPU, saying they run on a graphics card."""

from __future__ import annotations

import shutil
import time

import numpy as np
import pytest

import engine as eng
import pitch_model
from conftest import SEEDS
from onnx_models import build_pitch, build_rvc
from test_onnx_humanizer import gpu_streamer
from test_onnx_streamer import streamed_freq, voice16


class Salience:
    """A pitch model's session: ``answer(log_mel [128, frames])`` -> [frames, 360]."""

    def __init__(self, answer, inputs=1):
        self.answer, self.inputs, self.runs = answer, inputs, 0

    def get_inputs(self):
        return [type("Node", (), {"name": f"in{i}"}) for i in range(self.inputs)]

    def run(self, _names, feed):
        self.runs += 1
        return [self.answer(feed["in0"][0])[None]]


def sure_of(hz, frames=pitch_model.MEL_FRAMES):
    cls = np.arange(360) * 20.0 + 1997.3794084376191
    row = np.exp(-0.5 * ((cls - 1200.0 * np.log2(hz / 10.0)) / 25.0) ** 2).astype(np.float32)
    return np.tile(row, (frames, 1))


@pytest.fixture
def voices(onnx_models, tmp_path, monkeypatch):
    """A folder with HuBERT, the pitch model and a voice. The stand-ins run on whatever CPU this is: quick enough."""
    monkeypatch.setattr(eng.ONNXVoiceStreamer, "QUICK_CONVERT_MS", 1e9)
    shutil.copy(onnx_models["hubert"], tmp_path / "vec-768-layer-12.onnx")
    build_pitch(tmp_path / "rmvpe.onnx", 300.0)
    build_rvc(tmp_path / "voice.onnx")
    return tmp_path


def say(streamer, seconds=2.4, f0=140.0, seed=0, pace=0.0):
    """A voice through the worker as the callback would send it; returns what came out."""
    n = int(seconds * 48000) // 480 * 480
    x = np.repeat(voice16(f0, np.random.default_rng(seed), n=n // 3), 3).astype(np.float32)
    out = np.empty(0, np.float32)
    for i in range(0, n, 480):
        block = x[i : i + 480].copy()
        streamer.process_into(block)
        out = np.concatenate([out, block])
        deadline = time.monotonic() + 5
        while streamer._in_ring.available_read() >= streamer._hop_chunk_heard()[2] and time.monotonic() < deadline:
            time.sleep(0.001)
        time.sleep(pace)
    return out


# ------------------------------------------------------------------------------------------------ the pitch model
def test_the_mel_picture_shows_a_tone_where_it_is():
    """HTK mels from 30 Hz to 8 kHz, one frame per 10 ms and one for the end, each centred on its sample."""
    for hz in (110.0, 440.0, 1500.0, 5000.0):
        tone = 0.3 * np.sin(2 * np.pi * hz * np.arange(pitch_model.SAMPLES) / 16000.0)
        mel = pitch_model.log_mel(tone)
        assert mel.shape == (128, pitch_model.MEL_FRAMES) and mel.dtype == np.float32
        mels = np.linspace(*(2595.0 * np.log10(1.0 + np.array([30.0, 8000.0]) / 700.0)), 130)[1:-1]
        nearest = int(np.argmin(np.abs(mels - 2595.0 * np.log10(1.0 + hz / 700.0))))
        assert abs(int(np.argmax(mel[:, 40])) - nearest) <= 1
    assert np.allclose(pitch_model.log_mel(np.zeros(1600)), np.log(1e-5))


@pytest.mark.parametrize("seed", SEEDS)
def test_the_answer_is_finer_than_the_models_classes(seed):
    hz = float(np.random.default_rng(seed).uniform(60.0, 1000.0))
    got = pitch_model.salience_to_hz(sure_of(hz))
    assert np.all(np.abs(1200.0 * np.log2(got / hz)) < 3.0)
    assert not pitch_model.salience_to_hz(sure_of(hz) * 0.02).any()  # not sure of anything: unvoiced


def test_each_frame_is_where_its_sound_is():
    """Voiced exactly where the sound is loud: a pitch track that is late or early by a frame would show."""
    def answer(mel):
        return sure_of(200.0, mel.shape[1]) * (mel.max(axis=0) > -3.0)[:, None]

    model = pitch_model.PitchModel(Salience(answer))
    sound = np.zeros(pitch_model.SAMPLES, np.float32)
    start = 60 * pitch_model.HOP
    sound[start:] = 0.3 * np.sin(2 * np.pi * 200 * np.arange(len(sound) - start) / 16000.0)
    track = model.track(sound)
    assert track.shape == (pitch_model.FRAMES,)
    assert 57 <= int(np.argmax(track > 0)) <= 61 and track[62:].all()
    short = model.track(sound[start:])  # what is missing before it is silence
    assert np.array_equal(short > 0, track > 0)


@pytest.mark.parametrize("hop, new", [(1280, 2240), (1280, 1600), (2560, 2880)])
def test_the_picture_of_a_stream_is_made_only_where_it_is_new(monkeypatch, hop, new):
    """The same picture as from scratch, from a fraction of the frames. The sound the last chunk already heard comes back
    slightly different (each chunk is resampled on its own), and pauses are not tracked."""
    seen, made, whole = [], [], pitch_model.log_mel
    model = pitch_model.PitchModel(Salience(lambda mel: seen.append(mel) or sure_of(200.0)))
    monkeypatch.setattr(pitch_model, "log_mel", lambda x: made.append(len(x)) or whole(x))
    rng = np.random.default_rng(1)
    x = 0.1 * rng.standard_normal(16000 * 5).astype(np.float32)
    for k in range(20):
        end = 16000 + k * hop
        if k in (7, 8):
            continue  # a pause
        sound = x[end - pitch_model.SAMPLES : end].copy()
        sound[-(new - hop) :] += 1e-4  # (what the next chunk hears again)
        model.track(sound)
        assert np.allclose(seen[-1][:, 4:], whole(sound)[:, 4:], atol=1e-4), k
        assert seen[-1].shape == (128, pitch_model.MEL_FRAMES)
    long = [n for n in made if n == pitch_model.SAMPLES]
    assert len(long) == 2 and max(n for n in made if n not in long) <= new + 10 * pitch_model.HOP


def test_what_is_not_a_pitch_model_is_refused():
    with pytest.raises(ValueError):
        pitch_model.PitchModel(Salience(None, inputs=2))
    for answer in (lambda mel: np.zeros((3, 360), np.float32), lambda mel: sure_of(200.0) * np.nan):
        with pytest.raises(ValueError):
            pitch_model.PitchModel(Salience(answer)).track(np.zeros(160, np.float32))


# ------------------------------------------------------------------------------------------------ the stream
@pytest.mark.parametrize("quick", [False, True])
def test_the_voice_follows_the_pitch_model(voices, monkeypatch, quick):
    """The stand-in says 300 Hz whatever it hears (YIN would say 140), the slider adds an octave: 600 Hz comes out."""
    s, logs = gpu_streamer(monkeypatch)
    s.set_quick(quick)
    assert s.load_model(str(voices / "voice.onnx"))[0]
    try:
        assert s._pitch_model is not None and logs["loads"] == 4 and s.TOTAL_FRAMES_100HZ == 200
        s.set_pitch(12.0)
        out = say(s)
        assert s.error_count == 0, s.last_error
        assert abs(streamed_freq(out, 60000) - 600.0) < 12.0
    finally:
        s.unload()
    assert s._pitch_model is None and s.pitch_session is None


def test_a_pause_costs_no_pitch_tracking(voices, monkeypatch):
    s, _logs = gpu_streamer(monkeypatch)
    assert s.load_model(str(voices / "voice.onnx"))[0]
    try:
        s._stop_worker()
        session = Salience(lambda mel: sure_of(220.0))
        s._pitch_model = pitch_model.PitchModel(session)
        f0, coarse = s._track_pitch(np.zeros(s.CHUNK_SAMPLES_16K, np.float32), loud=False)
        assert session.runs == 0 and not f0.any() and np.all(coarse == 1)
        f0, coarse = s._track_pitch(np.zeros(s.CHUNK_SAMPLES_16K, np.float32))
        assert session.runs == 1 and f0.shape == coarse.shape == (1, s.CHUNK_FRAMES_100HZ) and np.all(coarse > 1)
    finally:
        s.unload()


@pytest.mark.parametrize("quick", [False, True])
@pytest.mark.parametrize("rmvpe", [True, False])
def test_the_generator_gets_the_pitch_of_all_it_hears(voices, monkeypatch, quick, rmvpe):
    """2 s of features need 2 s of pitch that lies under them. Followed over a rising voice: every frame of the past the
    generator gets is the pitch that frame had, moved by the slider as it is now."""
    if not rmvpe:
        (voices / "rmvpe.onnx").unlink()
    s, logs = gpu_streamer(monkeypatch)
    s.set_quick(quick)
    assert s.load_model(str(voices / "voice.onnx"))[0]
    try:
        s._stop_worker()
        s._size_chunks()
        s._reset_stream_state()
        s.set_pitch(12.0)
        hop, chunk = s.HOP_SAMPLES_16K, s.CHUNK_SAMPLES_16K + s.AHEAD_SAMPLES // 3  # (what it hears of the new)
        assert len(s._heard_f0) == 200 and s.CTX_FRAMES_100HZ == (190 if quick else 186)
        rising = 120.0 * 2.0 ** (np.arange(16000 * 4) / 16000.0 / 4.0)  # an octave in 4 s
        x = (0.3 * np.sin(2 * np.pi * np.cumsum(rising) / 16000.0)).astype(np.float32)
        if rmvpe:  # a perfect tracker of this very sound
            at = [0]

            def answer(_mel):
                first = at[0] + chunk - pitch_model.SAMPLES
                where = np.clip(first + 160 * np.arange(pitch_model.MEL_FRAMES), 0, len(x) - 1)
                return np.concatenate([sure_of(rising[i], 1) for i in where])

            s._pitch_model = pitch_model.PitchModel(Salience(answer))
        last = 0
        for start in range(0, len(x) - chunk, hop):
            if rmvpe:
                at[0] = start
            a = x[start : start + chunk]
            f0, coarse = s._track_pitch(a)
            s._convert(np.repeat(a, 3), audio_16k=a, pitch=coarse, nsff0=f0)
            last = start
        fed = logs["voice"][-1]["nsff0"].ravel()
        frames = last + chunk - 160 * 200 + 160 * np.arange(200)
        cents = 1200.0 * np.log2(fed / (2.0 * rising[frames]))
        assert fed.all() and np.percentile(np.abs(cents), 90) < 40.0, cents
    finally:
        s.unload()


def test_a_voice_that_plays_only_its_end_sounds_the_same(voices, monkeypatch):
    """Reading 2 s and decoding 0.4: the same samples as from the voice that decodes all of it."""
    build_rvc(voices / "tail.onnx", tail=40)
    heard = []
    for name in ("voice.onnx", "tail.onnx"):
        s, _logs = gpu_streamer(monkeypatch)
        assert s.load_model(str(voices / name))[0]
        try:
            assert s._tail_frames == (40 if name == "tail.onnx" else 0) and s.TOTAL_FRAMES_100HZ == 200
            s._stop_worker()
            s._reset_stream_state()
            x, tail, out = voice16(150.0, np.random.default_rng(3), n=2560 * 9), None, []
            for k in range(8):
                a = x[k * s.HOP_SAMPLES_16K :][: s.CHUNK_SAMPLES_16K + s.AHEAD_SAMPLES // 3]
                y = s._convert(np.repeat(a, 3), audio_16k=a, prev_tail=tail)
                assert y.shape == (s.CHUNK_SAMPLES,)
                tail = y[s.HOP_SAMPLES :].copy()
                out.append(y)
            heard.append(np.concatenate(out))
        finally:
            s.unload()
    assert np.abs(heard[0]).max() > 0.2 and np.allclose(*heard, atol=1e-4)


def test_a_tail_too_short_for_a_chunk_is_not_trusted(voices, monkeypatch):
    build_rvc(voices / "short.onnx", tail=20)
    s, _logs = gpu_streamer(monkeypatch)
    ok, _message = s.load_model(str(voices / "short.onnx"))
    assert s._tail_frames == 0 and (not ok or s.active)
    s.unload()


def test_the_chunks_join_without_a_click():
    """What the models remember of the stream is the stream at 16 kHz, also where one chunk ends and the next begins."""
    from scipy import signal

    s = eng.ONNXVoiceStreamer(48000)
    x = np.repeat(voice16(140.0, np.random.default_rng(2), n=16000), 3).astype(np.float32)
    x += 0.05 * np.random.default_rng(3).standard_normal(len(x)).astype(np.float32)
    whole = signal.resample_poly(x, 1, 3)
    hop = s.HOP_SAMPLES
    for at in range(0, len(x) - s.CHUNK_SAMPLES, hop):
        got = s._to_16k(x[at : at + s.CHUNK_SAMPLES])
        assert got.shape == (s.CHUNK_SAMPLES_16K,) and got.dtype == np.float32
        if at:
            assert np.allclose(got[: hop // 3], whole[at // 3 : (at + hop) // 3], atol=1e-5)


@pytest.mark.parametrize("tail", [0, 40])
def test_the_usual_voice_hears_what_comes_next(voices, monkeypatch, tail):
    """The models get 40 ms after the chunk; what is played is the chunk, and it comes out 40 ms later than from the
    quicker voice, 40 ms sooner than with 160 ms at a time."""
    build_rvc(voices / "voice.onnx", tail=tail)
    s, _logs = gpu_streamer(monkeypatch)
    assert s.load_model(str(voices / "voice.onnx"))[0]
    try:
        s._stop_worker()
        x, played, delay = voice16(150.0, np.random.default_rng(5), n=16000 * 3), {}, {}
        s._pitch_model = pitch_model.PitchModel(Salience(lambda mel: sure_of(150.0)))
        for quick in (False, True):
            s.quick = quick
            s._size_chunks()
            s._reset_stream_state()
            s.convert_ms, s._out_ring.preroll = 20.0, 2880
            delay[quick] = s.delay_ms()
            hop, heard = s.HOP_SAMPLES_16K, s.CHUNK_SAMPLES_16K + s.AHEAD_SAMPLES // 3
            for start in range(0, 30 * hop, hop):
                a = x[start : start + heard]
                f0, coarse = s._track_pitch(a)
                assert f0.shape == (1, s.CHUNK_FRAMES_100HZ)
                y = s._convert(np.repeat(a, 3), audio_16k=a, pitch=coarse, nsff0=f0)
                assert y.shape == (s.CHUNK_SAMPLES,)
            played[quick] = y
        assert delay[False] - delay[True] == pytest.approx(40.0) and delay[True] == pytest.approx(180.0)
        size = lambda y: np.sqrt(np.mean(y * y))
        assert size(played[False]) == pytest.approx(size(played[True]), rel=0.2) and size(played[True]) > 0.05
    finally:
        s.unload()


def test_a_tail_longer_than_what_it_hears_is_all_of_it(voices, monkeypatch):
    """A slow graphics card (and the CPU) gives a voice 260 ms: one made to play the last 400 of what it hears plays all of
    it then, and was read as if it had left the past out."""
    build_rvc(voices / "tail.onnx", tail=40)
    s, _logs = gpu_streamer(monkeypatch)
    monkeypatch.setattr(eng.ONNXVoiceStreamer, "_slow_gpu", True)
    assert s.load_model(str(voices / "tail.onnx"))[0]
    try:
        assert s.TOTAL_FRAMES_100HZ == 26 and s._tail_frames == 0
        out = say(s, f0=150.0)
        assert s.error_count == 0 and abs(streamed_freq(out, 60000) - 150.0) < 8.0, s.last_error
    finally:
        s.unload()


def test_the_voice_is_opened_for_the_one_length_it_hears(voices, monkeypatch):
    """On an RTX 5060 a session that had heard one length took three to five times as long for every other: each length is
    tried in a session of its own, made for it, and the voice plays in one that has heard nothing else."""
    s, _logs = gpu_streamer(monkeypatch)
    opened, heard = s._open_session, []

    def open_session(path, fixed=None):
        session = opened(path, fixed)
        if path.endswith("voice.onnx"):
            run, lengths = session.run, []
            heard.append((fixed, lengths))

            def timed(names, feed):
                lengths.append(feed["phone"].shape[1])
                time.sleep(lengths[-1] * 0.00013)
                return run(names, feed)

            session.run = timed
        return session

    s._open_session = open_session
    assert s.load_model(str(voices / "voice.onnx"))[0]
    try:
        say(s, 0.8)
        assert [fixed for fixed, _lengths in heard] == [None, {"T": 200}, {"T": 100}]
        assert [sorted(set(lengths)) for _fixed, lengths in heard] == [[], [200], [100]]
    finally:
        s.unload()


def test_a_voice_that_cannot_take_a_fixed_length_still_plays(voices, monkeypatch):
    s, _logs = gpu_streamer(monkeypatch)
    opened = s._open_session

    def open_session(path, fixed=None):
        session = opened(path, fixed)
        if fixed and "T" in fixed:
            def broken(_names, _feed):
                raise RuntimeError("shapes")

            session.run = broken
        return session

    s._open_session = open_session
    assert s.load_model(str(voices / "voice.onnx"))[0]
    try:
        out = say(s)
        assert s.TOTAL_FRAMES_100HZ == 200 and s.error_count == 0 and abs(streamed_freq(out, 60000) - 300.0) < 8.0
    finally:
        s.unload()


def test_an_export_of_one_length_keeps_the_usual_past(voices, monkeypatch):
    build_rvc(voices / "fixed.onnx", frames=26)
    s, logs = gpu_streamer(monkeypatch)
    ok, message = s.load_model(str(voices / "fixed.onnx"))
    try:
        assert ok, message
        assert s.TOTAL_FRAMES_100HZ == 26 and s._pitch_model is not None
        out = say(s)
        assert s.error_count == 0 and abs(streamed_freq(out, 60000) - 300.0) < 8.0, s.last_error
        assert logs["hubert"][-1]["source"].shape[-1] == 13120 + 80
    finally:
        s.unload()


def test_the_past_is_as_long_as_the_graphics_card_has_time_for(voices, monkeypatch):
    """Some voices decode everything they hear: what 2 s of it takes decides between 2 s, 1 s, half a second and as before."""
    for ms_per_frame, frames in ((0.05, 200), (0.13, 100), (0.27, 50), (0.6, 26)):
        s, _logs = gpu_streamer(monkeypatch)
        opened = s._open_session

        def open_session(path, fixed=None):
            session = opened(path, fixed)
            if path.endswith("voice.onnx"):
                run = session.run

                def slow(names, feed):
                    time.sleep(feed["phone"].shape[1] * ms_per_frame / 1000.0)
                    return run(names, feed)

                session.run = slow
            return session

        s._open_session = open_session
        monkeypatch.setattr(eng.ONNXVoiceStreamer, "LONG_CONVERT_MS", 20.0)
        assert s.load_model(str(voices / "voice.onnx"))[0]
        try:
            assert s.TOTAL_FRAMES_100HZ == frames, ms_per_frame
            assert len(s._ctx_16k) + s.CHUNK_SAMPLES_16K + s.AHEAD_SAMPLES // 3 == max(13120, frames * 160)
        finally:
            s.unload()


def test_switching_the_quicker_voice_needs_no_new_shapes(voices, monkeypatch):
    s, logs = gpu_streamer(monkeypatch)
    assert s.load_model(str(voices / "voice.onnx"))[0]
    try:
        for quick in (True, False, True):
            s.set_quick(quick)
            logs["hubert"].clear()
            logs["voice"].clear()
            say(s, 1.2)
            assert s.hop_samples == 3840 and s.AHEAD_SAMPLES == (0 if quick else 1920) and s.error_count == 0, s.last_error
            assert {f["source"].shape[-1] for f in logs["hubert"] if "source" in f} == {32080}
            assert {f["phone"].shape for f in logs["voice"]} == {(1, 200, 768)}
        assert logs["loads"] == 4
    finally:
        s.unload()


def test_a_broken_pitch_model_does_not_cost_the_voice(voices, monkeypatch):
    """A cut-off download, or some other model under that name: the voice plays with YIN's pitch, as without one."""
    shutil.copy(voices / "vec-768-layer-12.onnx", voices / "rmvpe.onnx")
    for damage in (False, True):
        if damage:
            (voices / "rmvpe.onnx").write_bytes(b"\0" * 11_000_000)
        s, _logs = gpu_streamer(monkeypatch)
        assert s.load_model(str(voices / "voice.onnx"))[0]
        try:
            assert s._pitch_model is None
            out = say(s, f0=150.0)
            assert s.error_count == 0 and abs(streamed_freq(out, 60000) - 150.0) < 8.0, s.last_error
        finally:
            s.unload()


def test_without_a_graphics_card_nothing_changes(voices):
    s = eng.ONNXVoiceStreamer(48000)
    assert s.load_model(str(voices / "voice.onnx"))[0]
    try:
        if s.runs_on() == "CPU":
            assert s._pitch_model is None and s.TOTAL_FRAMES_100HZ == 26 and len(s._ctx_16k) == 1280
    finally:
        s.unload()
