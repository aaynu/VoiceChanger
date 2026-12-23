"""
Pitch tracking with RMVPE (Wei et al., 2023), the neural pitch tracker RVC voices are trained with.

Why, when the engine has YIN (see ONNXVoiceStreamer._extract_f0): YIN reads the period off 40 ms of waveform and slips an
octave or drops out where a voice is breathy, creaky or shouting. The generator sings exactly what it is told, so each
slip is a crack in the converted voice. Measured on real speech through the live path, 16 of 1000 frames jumped by more
than 3 semitones with YIN and 5 with RMVPE; the voice models themselves expect RMVPE's idea of what is voiced.

This module turns 16 kHz sound into the model's log-mel picture and its answer back into Hz, with NumPy only. It runs on
the AI voice's worker thread, never in the audio callback.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

SAMPLE_RATE = 16000
HOP = 160            # 10 ms: one RVC frame
N_FFT = 1024
N_MELS = 128
MEL_FMIN, MEL_FMAX = 30.0, 8000.0
N_CLASSES = 360      # 20 cents apart
MIN_SALIENCE = 0.03  # below this a frame is unvoiced (RVC's own threshold)
# How much it hears at a time: 96 mel frames (the network halves them five times, so a multiple of 32), 950 ms. A frame's
# picture is centred on it, so the sound's end is a frame of its own and one frame less than that comes back.
MEL_FRAMES = 96
FRAMES = MEL_FRAMES - 1
SAMPLES = FRAMES * HOP
EDGE = 4  # a frame reaches 32 ms to both sides

_CENTS = np.pad(20.0 * np.arange(N_CLASSES) + 1997.3794084376191, (4, 4))
_WINDOW = np.hanning(N_FFT + 1)[:-1].astype(np.float32)


def mel_filters() -> np.ndarray:
    """[128, 513]: triangles evenly spaced on the HTK mel scale from 30 Hz to 8 kHz, each with the same area."""
    def to_mel(hz):
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    mels = np.linspace(to_mel(MEL_FMIN), to_mel(MEL_FMAX), N_MELS + 2)
    edges = 700.0 * (10.0 ** (mels / 2595.0) - 1.0)
    bins = np.linspace(0.0, SAMPLE_RATE / 2.0, N_FFT // 2 + 1)
    rising = (bins[None, :] - edges[:-2, None]) / np.diff(edges)[:-1, None]
    falling = (edges[2:, None] - bins[None, :]) / np.diff(edges)[1:, None]
    triangles = np.maximum(0.0, np.minimum(rising, falling))
    return (triangles * (2.0 / (edges[2:] - edges[:-2]))[:, None]).astype(np.float32)


_MEL = mel_filters()


def log_mel(audio_16k: np.ndarray) -> np.ndarray:
    """[128, len / 160 + 1], each frame centred on its sample."""
    padded = np.pad(np.asarray(audio_16k, dtype=np.float32), N_FFT // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, N_FFT)[::HOP] * _WINDOW
    magnitude = np.abs(np.fft.rfft(frames, axis=1)).astype(np.float32)
    return np.log(np.maximum(_MEL @ magnitude.T, 1e-5)).astype(np.float32)


def salience_to_hz(salience: np.ndarray) -> np.ndarray:
    """[frames, 360] -> Hz per frame, 0 where unvoiced. The pitch is the average of the nine classes around the strongest
    one, weighted by how strong they are: far finer than the 20 cents between two."""
    rows = np.arange(len(salience))[:, None]
    around = np.argmax(salience, axis=1)[:, None] + np.arange(9)  # (+4 for the padding, -4 .. +4)
    weights = np.pad(salience, ((0, 0), (4, 4)))[rows, around]
    cents = np.sum(weights * _CENTS[around], axis=1) / np.maximum(np.sum(weights, axis=1), 1e-9)
    voiced = salience.max(axis=1) > MIN_SALIENCE
    return np.where(voiced, 10.0 * 2.0 ** (cents / 1200.0), 0.0).astype(np.float32)


class PitchModel:
    """RMVPE behind any session with InferenceSession's get_inputs and run."""

    def __init__(self, session) -> None:
        inputs = session.get_inputs()
        if len(inputs) != 1:
            raise ValueError(f"not a pitch model: it has {len(inputs)} inputs")
        self._run: Callable = session.run
        self._input = inputs[0].name
        self._sound = np.empty(0, dtype=np.float32)  # what it heard last, and the picture of that
        self._mel = np.empty((N_MELS, 0), dtype=np.float32)

    def track(self, audio_16k: np.ndarray) -> np.ndarray:
        """The pitch in Hz (0: unvoiced) of the newest FRAMES frames of 10 ms; what is missing before a shorter sound
        is taken as silence."""
        x = np.asarray(audio_16k, dtype=np.float32)[-SAMPLES:]
        if len(x) < SAMPLES:
            x = np.concatenate([np.zeros(SAMPLES - len(x), dtype=np.float32), x])
        out = np.asarray(self._run(None, {self._input: self._picture(x)[None]})[0], dtype=np.float32)
        if out.shape != (1, MEL_FRAMES, N_CLASSES):
            raise ValueError(f"not a pitch model: it returned {out.shape}")
        if not np.isfinite(out).all():
            raise ValueError("the pitch model returned NaN or Inf")
        return salience_to_hz(out[0, :FRAMES])

    def _picture(self, x: np.ndarray) -> np.ndarray:
        """log_mel(x). Of a stream only the frames that hold new sound are made, a fifth of them: this runs on the few
        small cores the app keeps to, and with those full of another program's work all 96 took 27 ms, longer than the
        three models together on the graphics card."""
        kept = 0
        for moved in (8, 16):  # the hops of the AI voice, in frames
            same = _alike(self._sound[moved * HOP :], x) // HOP
            if same > kept + EDGE:
                kept, by = same - EDGE, moved
        if kept:
            newest = log_mel(x[(kept - EDGE) * HOP :])[:, EDGE:] if kept > EDGE else log_mel(x)[:, kept:]
            mel = np.concatenate([self._mel[:, by : by + kept], newest], axis=1)
        else:
            mel = log_mel(x)
        self._sound, self._mel = x.copy(), mel
        return mel


def _alike(a: np.ndarray, b: np.ndarray) -> int:
    """How many samples the two begin with in common."""
    n = min(len(a), len(b))
    differ = a[:n] != b[:n]
    return int(np.argmax(differ)) if differ.any() else n
