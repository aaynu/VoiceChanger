"""
V-COMMS // Real-Time Low-Latency Tactical Voice Engine for Windows 11  (engine only, no UI)

Nothing in this module imports Qt. The audio engine, the Win32 hotkeys, the profile helpers and the
self-test run (and can be tested) without a window; the Fluent GUI reaches all of it through
``engine_bridge.EngineBridge``.

Architecture:
  - Lock-Free Read-Copy-Update (RCU) DSP Parameter Swapping
  - Period-Locked Cubic WSOLA Pitch Shifter (phase-aligned splices, zero heap allocations)
  - Wait-Free Single-Producer Single-Consumer (SPSC) Monitor Ring Buffer
  - Zero-Roll 2x Mirrored Sliding Window Buffer for ONNX DirectML/CUDA Inference
  - Vanguard-Safe Win32 RegisterHotKey API (Zero WH_KEYBOARD_LL Hooks)
  - Hybrid CPU Affinity Pinning (Targets E-Cores on Intel 12th-14th Gen HX CPUs)
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
from ctypes import wintypes
import importlib.util
import json
import math
import os
import queue
import re
import struct
import sys
from collections import OrderedDict
import tempfile
import threading
import time
import tracemalloc
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Callable, Collection, Dict, Iterable, List, NamedTuple, Optional, Sequence, Set, Tuple

import ai_host
import applog
import hotkeys as hk

# NumPy and SciPy start a BLAS thread pool per logical CPU and reserve about 60 MB of address space for each: over 700 MB
# of committed memory on a 12-core PC, for nothing, because the DSP only handles 256-sample vectors and small matrices.
# One thread also keeps the formant engine's matrix-vector products (up to 514 x 64) on the audio thread instead of
# handing them to a pool. This has to be set before NumPy is imported (a variable the player already set wins).
for _blas_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_blas_var, "1")

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d
from scipy.signal._signaltools import _sosfilt

sd = None  # the sounddevice module, once PortAudio has started (see load_sound_system)
SOUNDDEVICE_AVAILABLE = False
sound_system_error = ""  # why it has not, in words


def load_sound_system() -> bool:
    """Loads sounddevice, which starts PortAudio, unless that has worked before. Importing it raises PortAudio's own
    error when Windows' audio service does not answer (stopped, disabled by a "tweak", or restarting while a driver is
    installed). Only a missing library was expected here: V-COMMS ended at launch without a window or a word, and with
    Start with Windows nobody saw why the game heard nothing. Tried again on Rescan, on Start and while waiting for a
    device."""
    global sd, SOUNDDEVICE_AVAILABLE, sound_system_error
    if SOUNDDEVICE_AVAILABLE:
        return True
    try:
        import sounddevice
    except ImportError:
        sound_system_error = "sounddevice library not installed."
    except Exception as exc:  # OSError: the PortAudio library is missing; PortAudioError: it did not start
        sound_system_error = f"Windows' sound system does not answer. {describe_audio_error(exc)}"
    else:
        sd, SOUNDDEVICE_AVAILABLE, sound_system_error = sounddevice, True, ""
    return SOUNDDEVICE_AVAILABLE


def restart_sound_system() -> bool:
    """Shuts PortAudio down and starts it again: it only lists the devices it saw when it started. Not while a stream is
    open. When it does not start (the Windows Audio service restarting, a driver being installed), sound_system_error
    says why, there are no devices, and the next call tries again."""
    global sound_system_error
    if not SOUNDDEVICE_AVAILABLE:
        return load_sound_system()
    try:
        sd._terminate()
    except Exception:
        pass  # it was not running: the last restart failed
    for last in (False, True):
        try:
            sd._initialize()
        except Exception as exc:
            if last:
                sound_system_error = f"Windows' sound system does not answer. {describe_audio_error(exc)}"
        else:
            sound_system_error = ""
            break
    return not sound_system_error


def _probe_fft_out() -> bool:
    """NumPy 2.0+ FFTs write into a caller's array (``out=``); 1.26 (still allowed by requirements.txt) cannot."""
    try:
        buf = np.zeros(5, dtype=np.complex64)
        return np.fft.rfft(np.zeros(8, dtype=np.float32), out=buf) is buf
    except TypeError:
        return False


_FFT_OUT = _probe_fft_out()


def _rfft_into(x: np.ndarray, out: np.ndarray) -> np.ndarray:
    """rfft(x) written into ``out`` (complex64) without a temporary on NumPy 2."""
    if _FFT_OUT:
        return np.fft.rfft(x, out=out)
    out[:] = np.fft.rfft(x)
    return out


def _irfft_into(spec: np.ndarray, out: np.ndarray) -> np.ndarray:
    """irfft(spec) of length ``out.shape[-1]`` written into ``out`` (float32) without a temporary on NumPy 2."""
    if _FFT_OUT:
        return np.fft.irfft(spec, out.shape[-1], out=out)
    out[:] = np.fft.irfft(spec, out.shape[-1])
    return out


STABILITY_LATENCY_S = 0.06  # suggested stream latency, in seconds, while the Stability buffer is on

# How long another Python thread (the window painting, the bridge, the AI voice worker) may keep the GIL after the audio
# callback asks for it. CPython's default is 5 ms: a thread woken while another ran Python code waited 5.2 ms (median,
# measured), which is the whole of a 256-sample block (5.33 ms) and twice a 128 one. At 0.5 ms the wait is ~0.7 ms; the
# cost is a few more thread switches, and only while threads compete for the GIL.
AUDIO_SWITCH_INTERVAL_S = 0.0005


def hand_over_gil_quickly() -> None:
    """Shortens the interpreter's thread switch interval to AUDIO_SWITCH_INTERVAL_S (never lengthens it)."""
    if sys.getswitchinterval() > AUDIO_SWITCH_INTERVAL_S:
        sys.setswitchinterval(AUDIO_SWITCH_INTERVAL_S)


_com_cookie = ctypes.c_void_p()


def keep_com_ready() -> None:
    """Every thread of this process may use COM from now on (Windows keeps its multithreaded apartment alive).
    WASAPI is made of COM objects, and PortAudio sets COM up only in the thread that loads it. A stream started from
    another one, and the engine runs on its own thread, fails with "Unanticipated host error" unless something else
    has made that apartment. Qt's window system happens to, as a side effect; with a QCoreApplication the engine
    never started."""
    if sys.platform != "win32" or _com_cookie.value:
        return
    try:
        ctypes.WinDLL("ole32").CoIncrementMTAUsage(ctypes.byref(_com_cookie))
    except (OSError, AttributeError):
        pass


@contextlib.contextmanager
def audio_thread_priority():
    """Inside it this thread has the priority Windows gives audio threads ("Pro Audio" of the multimedia class
    scheduler, no administrator rights needed); an ordinary one waits whenever a game has work for its CPU."""
    task = None
    if sys.platform == "win32":
        try:
            avrt = ctypes.WinDLL("avrt", use_last_error=True)
            avrt.AvSetMmThreadCharacteristicsW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
            avrt.AvSetMmThreadCharacteristicsW.restype = wintypes.HANDLE
            avrt.AvRevertMmThreadCharacteristics.argtypes = [wintypes.HANDLE]
            task = avrt.AvSetMmThreadCharacteristicsW("Pro Audio", ctypes.byref(wintypes.DWORD(0)))
        except (OSError, AttributeError):  # a Windows N edition without the media features
            pass
    try:
        yield bool(task)
    finally:
        if task:
            avrt.AvRevertMmThreadCharacteristics(task)


def settle_garbage_collector() -> None:
    """Collects now and freezes what survives, for just before the audio streams open.

    A full garbage collection walks every object the interpreter tracks while holding the GIL. With the window, Qt's
    wrappers, NumPy and the DSP loaded that is about 105,000 objects and took 35 ms (measured on a fast desktop CPU,
    more on a laptop): the audio callback, which needs the GIL for every block, then waited a whole WASAPI buffer or
    more, and the voice dropped out. CPython 3.13 starts such a collection by itself every so often, from whichever
    thread happens to allocate. Frozen objects (gc.freeze) are left out of every later collection, so one then walks
    only what was made since (measured: under 0.1 ms). Unfrozen first, so whatever became garbage since the last start
    is freed instead of being kept for good."""
    gc.unfreeze()
    gc.collect()
    gc.freeze()

# onnxruntime is only looked for here. The AI voice's models run in a process of their own (see ai_host), and only when
# that process cannot be started is it imported into this one (see _load_onnxruntime): it costs tens of megabytes.
ONNX_AVAILABLE = importlib.util.find_spec("onnxruntime") is not None
ort = None


def _load_onnxruntime():
    global ort
    if ort is None:
        import onnxruntime  # noqa: PLC0415

        ort = onnxruntime
    return ort


# ============================================================================
# 1. DATA MODELS & TACTICAL PRESETS
# ============================================================================

MAX_BLOCK_SIZE = 2048  # Pre-allocation ceiling for all scratch buffers


@dataclass
class VoiceParameters:
    name: str = "Custom"
    pitch_semitones: float = 0.0        # -12.0 to +12.0 semitones
    formant_semitones: float = 0.0      # -6.0 to +6.0 semitones
    gate_threshold_db: float = -48.0    # -70.0 to -15.0 dBFS
    hpf_cutoff_hz: float = 85.0         # High-pass rumble cut (Hz)
    lpf_cutoff_hz: float = 16000.0      # Low-pass cut (Hz)
    ring_mod_hz: float = 0.0            # 0.0 = Off, 30-90Hz = Cybernetic
    ring_mod_mix: float = 0.0           # 0.0 to 1.0
    reverb_mix: float = 0.0             # 0.0 to 0.60
    drive_db: float = 0.0               # 0.0 to 18.0 dB
    output_gain_db: float = 0.0         # -12.0 to +12.0 dB


# The slider range of every voice parameter (the Voice page uses the same numbers). Anything that arrives from outside
# the app, such as an imported preset, is clamped to these before it can reach the DSP.
PARAM_RANGES: Dict[str, Tuple[float, float]] = {
    "pitch_semitones": (-12.0, 12.0),
    "formant_semitones": (-6.0, 6.0),
    "gate_threshold_db": (-70.0, -15.0),
    "hpf_cutoff_hz": (20.0, 600.0),
    "lpf_cutoff_hz": (1500.0, 16000.0),
    "ring_mod_hz": (0.0, 100.0),
    "ring_mod_mix": (0.0, 1.0),
    "reverb_mix": (0.0, 0.6),
    "drive_db": (0.0, 18.0),
    "output_gain_db": (-12.0, 12.0),
}


TACTICAL_PRESETS: Dict[str, VoiceParameters] = {
    "Deep Shadow (Omen)": VoiceParameters(
        name="Deep Shadow (Omen)",
        pitch_semitones=-4.2,
        formant_semitones=-2.2,
        gate_threshold_db=-54.0,
        hpf_cutoff_hz=70.0,
        lpf_cutoff_hz=12000.0,
        ring_mod_hz=0.0,
        ring_mod_mix=0.0,
        reverb_mix=0.07,
        drive_db=1.4,
        output_gain_db=-1.0,
    ),
    "Tactical Comms (Radio)": VoiceParameters(
        name="Tactical Comms (Radio)",
        pitch_semitones=0.0,
        formant_semitones=0.3,
        gate_threshold_db=-52.0,
        hpf_cutoff_hz=420.0,
        lpf_cutoff_hz=2900.0,
        ring_mod_hz=0.0,
        ring_mod_mix=0.0,
        reverb_mix=0.0,
        drive_db=11.0,
        output_gain_db=-2.0,
    ),
    "Cybernetic Agent (KAY/O)": VoiceParameters(
        name="Cybernetic Agent (KAY/O)",
        pitch_semitones=-2.0,
        formant_semitones=-1.2,
        gate_threshold_db=-54.0,
        hpf_cutoff_hz=85.0,
        lpf_cutoff_hz=10500.0,
        ring_mod_hz=52.0,
        ring_mod_mix=0.22,
        reverb_mix=0.06,
        drive_db=3.0,
        output_gain_db=-0.2,
    ),
    "Pitch Clean (Up / Helium-Lite)": VoiceParameters(
        name="Pitch Clean (Up / Helium-Lite)",
        pitch_semitones=3.0,
        formant_semitones=1.2,
        gate_threshold_db=-54.0,
        hpf_cutoff_hz=90.0,
        lpf_cutoff_hz=15500.0,
        ring_mod_hz=0.0,
        ring_mod_mix=0.0,
        reverb_mix=0.0,
        drive_db=0.0,
        output_gain_db=2.7,
    ),
    "Female Natural (Clear)": VoiceParameters(
        name="Female Natural (Clear)",
        pitch_semitones=5.5,
        formant_semitones=2.4,
        gate_threshold_db=-54.0,
        hpf_cutoff_hz=115.0,
        lpf_cutoff_hz=15000.0,
        ring_mod_hz=0.0,
        ring_mod_mix=0.0,
        reverb_mix=0.0,
        drive_db=0.0,
        output_gain_db=3.2,
    ),
    "Female Bright (Young)": VoiceParameters(
        name="Female Bright (Young)",
        pitch_semitones=7.0,
        formant_semitones=3.0,
        gate_threshold_db=-54.0,
        hpf_cutoff_hz=130.0,
        lpf_cutoff_hz=15500.0,
        ring_mod_hz=0.0,
        ring_mod_mix=0.0,
        reverb_mix=0.0,
        drive_db=0.0,
        output_gain_db=3.6,
    ),
    "Female Husky (Low)": VoiceParameters(
        name="Female Husky (Low)",
        pitch_semitones=4.2,
        formant_semitones=1.8,
        gate_threshold_db=-54.0,
        hpf_cutoff_hz=100.0,
        lpf_cutoff_hz=14000.0,
        ring_mod_hz=0.0,
        ring_mod_mix=0.0,
        reverb_mix=0.02,
        drive_db=0.8,
        output_gain_db=1.3,
    ),
    "Female Cute (Airy)": VoiceParameters(
        name="Female Cute (Airy)",
        pitch_semitones=8.0,
        formant_semitones=3.3,
        gate_threshold_db=-54.0,
        hpf_cutoff_hz=140.0,
        lpf_cutoff_hz=16000.0,
        ring_mod_hz=0.0,
        ring_mod_mix=0.0,
        reverb_mix=0.02,
        drive_db=0.0,
        output_gain_db=4.6,
    ),
}


@dataclass
class AppConfig:
    sample_rate: int = 48000
    block_size: int = 256
    input_device_name: str = ""
    output_device_name: str = ""
    monitor_device_name: str = ""
    hear_myself: bool = False
    monitor_volume: float = 0.75
    bypass_effects: bool = False
    mic_muted: bool = False
    active_preset: str = "Deep Shadow (Omen)"
    onnx_model_path: str = ""
    enable_onnx: bool = False
    lite_mode: bool = False          # for older PCs: slower meters, no fades or Mica, memory trimmed while hidden
    stability_buffer: bool = False   # asks Windows for a bigger audio buffer: fewer dropouts, a little more delay
    quick_ai: bool = False           # the AI voice converts 80 ms at a time instead of 160: less delay, more GPU work
    hotkeys: Dict[str, str] = field(default_factory=hk.default_bindings)  # action id -> "Ctrl+Alt+F1" ("" = Not set)
    current_params: VoiceParameters = field(
        default_factory=lambda: VoiceParameters(**asdict(TACTICAL_PRESETS["Deep Shadow (Omen)"]))
    )


class DSPImmutableSnapshot(NamedTuple):
    """
    Read-Copy-Update (RCU) immutable state container.
    Created off-thread by the UI and swapped via a single atomic pointer assignment
    so the real-time audio callback NEVER acquires a mutex lock.
    """
    params: VoiceParameters
    band_sos: np.ndarray
    formant_sos: np.ndarray
    thresh_lin: float
    drive_gain: float
    drive_norm: float
    out_gain: float
    has_formant: bool


# ============================================================================
# 2. TASK-SPECIFIC ZERO-ALLOCATION DATA STRUCTURES
# ============================================================================

def fast_pade_tanh_inplace(x: np.ndarray, scratch_x2: np.ndarray, scratch_denom: np.ndarray) -> None:
    """
    In-place Rational Pade Approximant for tanh(x):
        tanh(x) ~= x * (27 + x^2) / (27 + 9 * x^2)  for |x| <= 3
    Executes in O(N) vectorized algebraic ops with ZERO heap allocations (~4x faster than np.tanh).
    """
    np.minimum(x, 3.0, out=x)                       # clip to [-3, 3] (two ufuncs: np.clip's wrapper costs more)
    np.maximum(x, -3.0, out=x)
    np.multiply(x, x, out=scratch_x2)               # x^2
    np.multiply(scratch_x2, 9.0, out=scratch_denom)  # 9 * x^2
    np.add(scratch_denom, 27.0, out=scratch_denom)   # 27 + 9 * x^2
    np.add(scratch_x2, 27.0, out=scratch_x2)         # 27 + x^2
    np.multiply(x, scratch_x2, out=x)                # x * (27 + x^2)
    np.divide(x, scratch_denom, out=x)               # x * (27 + x^2) / (27 + 9 * x^2)


class WaitFreeSpscRingBuffer:
    """
    Wait-Free Single-Producer Single-Consumer (SPSC) Ring Buffer.
    - Backed by a power-of-two float32 array for bitwise '& mask' indexing.
    - Uses monotonic integer cursors (_write_pos, _read_pos) so zero locks are ever acquired.
    - Adaptive pre-buffering (jitter cushion) prevents alternating-silence stutter between unsynced streams.
    - Preserves safety cushion during clock-drift correction instead of dropping to zero margin.
    """

    CAPACITY = 16384
    MASK = 16383
    UNDERRUN_FADE = 16
    # the micro-underrun fade-outs, one per length, made once so an underrun allocates nothing in the audio callback
    _FADE_RAMPS = tuple(np.linspace(1.0, 0.0, k, dtype=np.float32) for k in range(UNDERRUN_FADE + 1))
    # and the fade-ins for the audio that follows the gap
    _FADE_IN_RAMPS = tuple(np.ascontiguousarray(r[::-1]) for r in _FADE_RAMPS)
    # A drift-guard jump: how much of what would have come next is kept for the consumer's crossfade (3 ms at 48 kHz)
    SKIP_FADE = 128

    def __init__(
        self, capacity: int = 16384, max_lag_samples: int = 1536, target_cushion: int = 512, unprime_after_blocks: int = 10
    ):
        if capacity <= 0 or capacity & (capacity - 1):
            raise ValueError("capacity must be a power of two (the cursors wrap with '& mask')")
        self.capacity = capacity
        self.mask = capacity - 1
        self._buf = np.zeros(self.capacity, dtype=np.float32)
        self._write_pos: int = 0
        self._read_pos: int = 0
        self._max_lag = max_lag_samples
        self._target_cushion = target_cushion
        # consecutive dry reads after which the reader waits for a fresh cushion (and pre-roll) before playing again
        self._unprime_after = unprime_after_blocks
        self._primed = False
        self._underrun_blocks: int = 0
        self._after_gap = False  # the last read ran dry: the next audio read starts mid-waveform and is faded in
        # Samples of silence the reader waits out after the cushion is there, before it starts (0: none). For a writer
        # that delivers in bursts (the AI voice: one 160 ms hop per chunk) a time margin after the first burst is what
        # absorbs a late one; a cushion of two bursts was a whole burst of margin whether it was needed or not.
        # Set by the writer's side (a plain int: read once per priming); _preroll_left counts it down (-1: not started)
        self.preroll: int = 0
        self._preroll_left: int = -1
        # The last read jumped forward (the drift guard): its first ``skipped`` samples follow on from _skip_tail[:skipped]
        # only after a jump of up to a few thousand samples. Consumer-owned: the consumer clears it once it has used it.
        self.skipped: int = 0
        self._skip_tail = np.zeros(self.SKIP_FADE, dtype=np.float32)

    def reset(self) -> None:
        """Clears cursors and unprimes so next stream begins with fresh cushion."""
        self._write_pos = 0
        self._read_pos = 0
        self._primed = False
        self._underrun_blocks = 0
        self._after_gap = False
        self._preroll_left = -1
        self.skipped = 0
        self._buf.fill(0.0)

    def available_read(self) -> int:
        return self._write_pos - self._read_pos

    def write(self, data: np.ndarray, gain: float = 1.0) -> None:
        n = len(data)
        if n == 0 or n > self.capacity:
            return

        w_idx = self._write_pos & self.mask
        end = w_idx + n
        if end <= self.capacity:
            np.multiply(data, gain, out=self._buf[w_idx:end])
        else:
            first = self.capacity - w_idx
            np.multiply(data[:first], gain, out=self._buf[w_idx:])
            np.multiply(data[first:], gain, out=self._buf[: end & self.mask])

        # Single monotonic integer update (Producer-only write)
        self._write_pos += n

    def read_into(self, out: np.ndarray) -> None:
        n = len(out)
        w_pos = self._write_pos
        r_pos = self._read_pos
        avail = w_pos - r_pos
        if avail < 0:
            # The read cursor is ahead of the writer, which an SPSC ring never does on its own: a reset from a third
            # thread raced a read in progress. Waiting for the writer to catch up meant silence for as long as the
            # stream had run; start again from the writer instead (a consumer-only move)
            r_pos = w_pos
            self._read_pos = r_pos
            avail = 0

        cushion = min(self._target_cushion, max(n, self._max_lag // 2))

        # Initial priming / underrun recovery: wait until we have a healthy cushion (and then the pre-roll, if any)
        if not self._primed:
            if avail < cushion:
                out.fill(0.0)
                return
            if self.preroll > 0:
                if self._preroll_left < 0:
                    self._preroll_left = self.preroll
                if self._preroll_left > 0:
                    left = self._preroll_left - n
                    self._preroll_left = left if left > 0 else 0  # 0: waited out (-1 would start it again)
                    out.fill(0.0)
                    return
            self._primed = True
            self._preroll_left = -1

        if avail < n:
            # Handle micro-underrun smoothly without violent unpriming:
            # If partial audio exists, output it and zero the tail; otherwise output silence
            if avail > 0:
                r_idx = r_pos & self.mask
                end = r_idx + avail
                if end <= self.capacity:
                    out[:avail] = self._buf[r_idx:end]
                else:
                    first = self.capacity - r_idx
                    out[:first] = self._buf[r_idx:]
                    out[first:avail] = self._buf[: end & self.mask]
                if self._after_gap:
                    fade_len = min(self.UNDERRUN_FADE, avail)
                    out[:fade_len] *= self._FADE_IN_RAMPS[fade_len]
                fade_len = min(self.UNDERRUN_FADE, avail)
                out[avail - fade_len : avail] *= self._FADE_RAMPS[fade_len]
                out[avail:].fill(0.0)
                self._read_pos = r_pos + avail
            else:
                out.fill(0.0)

            self._after_gap = True
            self._underrun_blocks += 1
            # Unprime after brief starvation (~10 blocks = ~53ms) so subsequent speech
            # starts with a healthy 2-chunk cushion without underrunning on GPU latency
            if self._underrun_blocks > self._unprime_after:
                self._primed = False
            return

        self._underrun_blocks = 0

        # Clock-drift guard: prevent buildup of side-tone latency, but retain cushion so
        # the very next callback does not immediately underflow
        if avail > self._max_lag:
            # Keep what would have come next, so the consumer can crossfade across the jump (see skipped): this read
            # itself stays exact stream samples
            k = n if n < self.SKIP_FADE else self.SKIP_FADE
            old_idx = r_pos & self.mask
            if old_idx + k <= self.capacity:
                self._skip_tail[:k] = self._buf[old_idx : old_idx + k]
            else:
                first = self.capacity - old_idx
                self._skip_tail[:first] = self._buf[old_idx:]
                self._skip_tail[first:k] = self._buf[: k - first]
            self.skipped = k
            # never closer to the writer than this read: a block larger than the cushion would otherwise run past the
            # write cursor into audio from a lap ago (avail >= n here, so the cursor still only moves forward)
            r_pos = w_pos - max(cushion, n)
            self._read_pos = r_pos

        r_idx = r_pos & self.mask
        end = r_idx + n
        if end <= self.capacity:
            out[:] = self._buf[r_idx:end]
        else:
            first = self.capacity - r_idx
            out[:first] = self._buf[r_idx:]
            out[first:] = self._buf[: end & self.mask]
        if self._after_gap:
            # The gap was faded out; without this the audio after it started at full level mid-waveform, a click
            # every time the AI voice's GPU or the headphone stream fell behind for a moment
            fade_len = min(self.UNDERRUN_FADE, n)
            out[:fade_len] *= self._FADE_IN_RAMPS[fade_len]
            self._after_gap = False

        # Single monotonic integer update (Consumer-only write)
        self._read_pos = r_pos + n

    def peek_chunk(self, n: int, offset: int = 0) -> np.ndarray:
        """Reads n samples starting from read cursor without advancing consumer read cursor."""
        out = np.empty(n, dtype=np.float32)
        r_pos = self._read_pos + offset
        r_idx = r_pos & self.mask
        end = r_idx + n
        if end <= self.capacity:
            out[:] = self._buf[r_idx:end]
        else:
            first = self.capacity - r_idx
            out[:first] = self._buf[r_idx:]
            out[first:] = self._buf[: end & self.mask]
        return out

    def advance_read(self, n: int) -> None:
        """Advances consumer read cursor by n samples."""
        self._read_pos += n

    def skip_to(self, position: int) -> None:
        """Consumer only: moves the read cursor forward to ``position`` (never backwards, never past the writer)."""
        if position > self._read_pos:
            self._read_pos = min(position, self._write_pos)

    def discard_unread(self) -> None:
        """Consumer only: drops everything written so far and waits for a fresh cushion (the producer's cursor is
        never touched, so this is as safe as a read)."""
        self._read_pos = self._write_pos
        self._primed = False
        self._underrun_blocks = 0
        self._after_gap = False
        self._preroll_left = -1

    def skip_to_latest(self, keep_samples: int) -> None:
        """Discards older unread samples so only the most recent keep_samples remain unread."""
        w_pos = self._write_pos
        avail = w_pos - self._read_pos
        if avail > keep_samples:
            self._read_pos = w_pos - keep_samples


class ZeroRollMirrorBuffer:
    """
    2x Mirrored Sliding Window Buffer for Real-Time ONNX Streaming Inference.
    Eliminates O(W) np.roll() full-buffer copies by maintaining a double-length buffer (2 * W)
    where every incoming block of size N is written at both `head` and `head + W`.
    Any slice `buf[head : head + W]` is guaranteed to be a contiguous O(1) NumPy view!
    """

    def __init__(self, window_size: int = 4096):
        self.W = window_size
        self._mirror_buf = np.zeros(window_size * 2, dtype=np.float32)
        self._head = 0

    def push_and_get_view(self, block: np.ndarray) -> np.ndarray:
        n = len(block)
        w = self.W
        if n >= w:
            self._mirror_buf[:w] = block[-w:]
            self._mirror_buf[w:] = block[-w:]
            self._head = 0
            return self._mirror_buf[:w]

        h = self._head
        end = h + n
        if end <= w:
            self._mirror_buf[h:end] = block
            self._mirror_buf[h + w : end + w] = block
        else:
            first = w - h
            rem = n - first
            self._mirror_buf[h:w] = block[:first]
            self._mirror_buf[h + w : 2 * w] = block[:first]
            self._mirror_buf[:rem] = block[first:]
            self._mirror_buf[w : w + rem] = block[first:]

        self._head = end if end < w else (end - w)
        return self._mirror_buf[self._head : self._head + w]


class CubicPeriodLockedPitchShifter:
    """
    4-Point Hermite Cubic Period-Locked WSOLA Pitch Shifter.
    - 4-point Catmull-Rom / Hermite cubic spline interpolation via in-place Horner scheme eliminates
      linear-lerp high-frequency droop (-0.36 dB vs -1.60 dB at 9 kHz) and ultrasonic image aliasing.
    - Sub-sample parabolic cross-correlation refinement locks phase to < 0.05 sample error during crossfades.
    - Stochastic LCG splice boundary hysteresis prevents periodic grain-rate modulation on sustained vowels.
    - Processes in pieces of at most 256 samples so large blocks (up to MAX_BLOCK_SIZE = 2048) never drift out of bounds.
    - Shifts by exactly the slider's amount: no LFO and no level-driven pitch bend of its own (see _shift_piece).
    """

    CAPACITY = 8192
    MASK = 8191
    MAX_PIECE = 256
    NEIGHBOURS = np.array([[-1], [0], [1], [2]], dtype=np.intp)
    # Catmull-Rom: maps the neighbours [y(-1), y(0), y(1), y(2)] to the Horner coefficients [y0, c1, c2, c3] of
    # y(t) = y0 + t (c1 + t (c2 + t c3)), so that y(0) = y0, y(1) = y1 and the slopes are (y1 - y-1) / 2, (y2 - y0) / 2
    CATMULL_ROM = np.array(
        [[0.0, 1.0, 0.0, 0.0], [-0.5, 0.0, 0.5, 0.0], [1.0, -2.5, 2.0, -0.5], [-0.5, 1.5, -1.5, 0.5]], dtype=np.float32
    )
    XFADE_LEN = 256
    REF_LEN = 256
    CHANGE_HISTORY = 1024  # how much of the voice change() gives at the new pitch (the formant engine's window)
    MIN_JUMP = 260    # ~185 Hz fundamental period @ 48 kHz
    MAX_JUMP = 1028   # ~46 Hz fundamental period @ 48 kHz
    SPAN = (MAX_JUMP - MIN_JUMP) + REF_LEN  # 1024 samples
    DELAY_FLOOR = 8.0     # head delay limits (a backstop: see _safe_delay)
    DELAY_CEIL = 4096.0
    # Where the heads run. Pitch down, the delay grows to about UPPER_BOUND, then a splice jumps it back by a few pitch
    # periods; pitch up, it shrinks to about LOWER_BOUND and jumps forward. The shifted voice is as late as the delay:
    # with 1700 / 500 it ran 28 ms behind at -4.2 semitones (the delay never came below ~670) and 19-20 ms at +5.5 / +8.
    # 1300 / 330 took ~8.5 and ~3.4 ms off that with the same splices (same jumps, same rate, the same in-phase match on
    # speech), now that a splice can only pick a jump that lands inside [SPLICE_MIN, SPLICE_MAX].
    UPPER_BOUND = 1300.0
    # That is for the lowest voices, whose period (up to 750 samples) has to fit into the jump. For the others the delay only
    # has to hold the shortest of their last jumps, one pitch period or a few, twice: 1000 is enough from ~100 Hz up, 5 ms
    # less.
    UPPER_LEAST = 1000.0
    # Pitch up, the bound is as low as the head allows. It moves on by |rate| * n between two looks at it and must still be
    # behind the voice when the crossfade ends, and the REF_LEN samples it is about to read, which the search compares
    # with, must have been recorded. A fixed 330 left 1.5 to 4 ms unused with every preset.
    LOWER_JITTER = 100.0  # and up to this much more, never the same: splices at a steady rate would be heard as a buzz
    SPLICE_MIN = 160.0
    SPLICE_MAX = 2200.0
    # An attack (the burst of a p, t or k): a stretch of ATTACK_CELL samples whose second difference has ATTACK_RATIO
    # times the energy of everything in the 15 ms before it. A splice jumps over 5-21 ms of the voice (pitch down) or
    # goes back over them (pitch up), and a burst lasts only ~6 ms: see _shift_piece.
    ATTACK_CELL = 64
    ATTACK_RATIO = 8.0
    ATTACK_MIN = 1e-5
    ATTACK_CLEAR = 1100.0  # how far past the start of one a head should be before a splice may jump back
    ATTACK_WAIT_BOUND = 2600.0  # how far behind the voice a splice may be put off for one (-4 semitones: 35 ms at most)

    def __init__(self, sample_rate: int = 48000):
        self.sr = sample_rate
        self.buffer = np.zeros(self.CAPACITY, dtype=np.float32)
        self.write_idx: int = 0
        self.delay_a: float = 1024.0
        self.delay_b: float = 1024.0
        self.xfade_pos: int = self.XFADE_LEN
        self.upper_bound: float = self.UPPER_BOUND + 20.0
        self._jump_least: float = 0.5 * self.UPPER_BOUND  # pitch down: the shortest of the last jumps in the voice
        self.lower_bound: float = 330.0            # set for every piece (see LOWER_JITTER)
        self._lower_extra: float = 0.5 * self.LOWER_JITTER
        self._jitter_state: int = 0x5DEECE66D
        self._written: int = 0             # samples recorded in all, the clock the attacks are noted by
        self._attacks: List[int] = [-self.CAPACITY] * 8  # where the last ones started (a ring)
        self._attack_i: int = 0
        self._cell_fill: int = 0           # samples in the cell being filled, and its energy so far
        self._cell_energy: float = 0.0
        self._cell_last: float = 0.0       # the cell before it (left out of the comparison: an attack may start in it)
        self._cells: List[float] = [0.0] * 11  # those before that one (a ring)
        self._cell_i: int = 0
        self._diff_in = np.zeros(self.MAX_PIECE + 2, dtype=np.float32)
        self._diff = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._steps = np.arange(self.MAX_PIECE, dtype=np.float32)
        self._da = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._db = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._ra = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._rb = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._floor = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._i0 = np.zeros(self.MAX_PIECE, dtype=np.intp)
        # the four neighbours of every read position and their cubic's coefficients, as (4, n) rows of flat buffers
        self._idx4 = np.zeros(4 * self.MAX_PIECE, dtype=np.intp)
        self._y4 = np.zeros(4 * self.MAX_PIECE, dtype=np.float32)
        self._coef4 = np.zeros(4 * self.MAX_PIECE, dtype=np.float32)
        self._va = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._vb = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._gain_b = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._gain_a = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._xf_norm = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._splice_corr: float = 1.0  # how well the current crossfade's two heads match (1: in phase, 0: unrelated)
        self._ref_pad = np.zeros(self.SPAN, dtype=np.float32)
        self._cand_buf = np.zeros(self.SPAN, dtype=np.float32)
        self._cand_sq = np.zeros(self.SPAN + 1, dtype=np.float32)
        # splice-search scratch: the cross-correlation runs without allocating in the audio callback
        self._spec_r = np.zeros(self.SPAN // 2 + 1, dtype=np.complex64)
        self._spec_c = np.zeros(self.SPAN // 2 + 1, dtype=np.complex64)
        self._corr_full = np.zeros(self.SPAN, dtype=np.float32)
        self._norm = np.zeros(self.MAX_JUMP - self.MIN_JUMP + 1, dtype=np.float32)
        # engaging / disengaging (a pitch-0 preset such as Radio): crossfade between the direct and the shifted voice
        self._engaged = False          # the last piece was shifted
        self._last_semitones = 0.0     # what it was shifted by (the fade-out keeps it)
        self._steps1 = np.arange(1, self.MAX_PIECE + 1, dtype=np.float32)
        self._engage_ramp = np.zeros(self.MAX_PIECE, dtype=np.float32)
        # the first piece at another pitch, for what follows the shifter (see change())
        self._left = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._left_n = 0               # its length: 0 while the pitch stays
        self._arrived = np.zeros(self.CHANGE_HISTORY, dtype=np.float32)

    def _next_bound_jitter(self) -> float:
        self._jitter_state = (self._jitter_state * 1664525 + 1013904223) & 0xFFFFFFFF
        return float(((self._jitter_state / 2147483648.0) - 1.0) * 140.0)

    def _write(self, x: np.ndarray) -> None:
        n = len(x)
        w = self.write_idx
        end = w + n
        if end <= self.CAPACITY:
            self.buffer[w:end] = x
        else:
            first = self.CAPACITY - w
            self.buffer[w:] = x[:first]
            self.buffer[: end - self.CAPACITY] = x[first:]
        self.write_idx = end & self.MASK
        for start in range(0, n, self.MAX_PIECE):
            self._note_attacks(x[start : start + self.MAX_PIECE])

    def _note_attacks(self, x: np.ndarray) -> None:
        """Keeps the energy of the second difference (mostly what is above ~4 kHz) per cell of the piece just recorded,
        and notes the cells where it jumps up. No sample buffer is allocated."""
        n = len(x)
        line, d = self._diff_in, self._diff[:n]
        line[2 : n + 2] = x
        np.add(line[: n], line[2 : n + 2], out=d)
        np.subtract(d, line[1 : n + 1], out=d)
        np.subtract(d, line[1 : n + 1], out=d)
        line[0], line[1] = line[n], line[n + 1]
        at = 0
        while at < n:
            part = d[at : at + self.ATTACK_CELL - self._cell_fill]
            self._cell_energy += float(np.dot(part, part))
            self._cell_fill += len(part)
            at += len(part)
            if self._cell_fill == self.ATTACK_CELL:
                e = self._cell_energy
                if e > self.ATTACK_MIN and e > self.ATTACK_RATIO * max(self._cells):
                    self._attacks[self._attack_i] = self._written + at - self.ATTACK_CELL
                    self._attack_i = (self._attack_i + 1) % len(self._attacks)
                self._cells[self._cell_i] = self._cell_last
                self._cell_i = (self._cell_i + 1) % len(self._cells)
                self._cell_last, self._cell_energy, self._cell_fill = e, 0.0, 0
        self._written += n

    def _attack_between(self, first: float, last: float, latest: bool = False) -> Optional[int]:
        """Where the first (or the last) attack between these two positions, in samples recorded, started; None when there
        is none."""
        found = None
        for at in self._attacks:
            if first <= at < last and (found is None or (at > found) == latest):
                found = at
        return found

    def delay_at_the_next_attack(self, semitones: float, n: int) -> float:
        """How late the voice will be when the next attack is played (the delay moves with every sample), or, with none
        waiting, how late it was in the middle of the last ``n`` samples."""
        ratio = 2.0 ** (semitones / 12.0)
        delay = self.delay_b if self.xfade_pos < self.XFADE_LEN else self.delay_a
        head = self._written - delay
        attack = self._attack_between(head - n * ratio, self._written)
        ahead = -0.5 * n if attack is None else (attack - head) / ratio
        return delay + (1.0 - ratio) * ahead

    def _burst_needs_delay(self, head: float, rate: float, ahead: float) -> bool:
        """Pitch up, a splice goes back over what was just played, and a burst among it was heard twice ("t-t", one word
        in five with Pitch Clean). Is one waiting ahead of the head for which the delay left is too short to get well past
        it before the next splice? Then the splice comes now, in the quiet before it."""
        attack = self._attack_between(head + 3.0 * self.ATTACK_CELL, float(self._written), latest=True)
        if attack is None:
            return False
        return ahead + rate * (attack - head + self.ATTACK_CLEAR) / (1.0 - rate) < self.lower_bound

    def _read_slice(self, start: int, length: int, out: np.ndarray) -> None:
        idx = start & self.MASK
        end = idx + length
        if end <= self.CAPACITY:
            out[:length] = self.buffer[idx:end]
        else:
            first = self.CAPACITY - idx
            out[:first] = self.buffer[idx:]
            out[first:length] = self.buffer[: end - self.CAPACITY]

    def _find_period_locked_delay(self, w: int, search_dir: int) -> float:
        """The delay for the other head, one pitch period (or a few) away from head A, at the jump whose waveform best
        matches what head A is about to read, so the crossfade sums two copies in phase. ``search_dir`` -1 jumps to a
        shorter delay (later in the buffer, pitch down), +1 to a longer one (earlier, pitch up)."""
        base_ref = int(w - self.delay_a)
        self._ref_pad.fill(0.0)
        self._read_slice(base_ref, self.REF_LEN, self._ref_pad)

        # Candidate k starts at base_ref + MIN_JUMP + k (forward jumps) or base_ref - MAX_JUMP + k (backward jumps).
        # (The two mappings used to be swapped, and the forward window started MAX_JUMP ahead: every splice landed at
        # a random phase, correlation ~0 measured, so each crossfade summed two misaligned copies of the voice.)
        cand_start = base_ref + self.MIN_JUMP if search_dir == -1 else base_ref - self.MAX_JUMP
        self._read_slice(cand_start, self.SPAN, self._cand_buf)

        spec_r = _rfft_into(self._ref_pad, self._spec_r)
        spec_c = _rfft_into(self._cand_buf, self._spec_c)
        np.conjugate(spec_r, out=spec_r)
        np.multiply(spec_r, spec_c, out=spec_r)
        corr = _irfft_into(spec_r, self._corr_full)[: self.MAX_JUMP - self.MIN_JUMP + 1]

        self._cand_sq[0] = 0.0
        np.multiply(self._cand_buf, self._cand_buf, out=self._cand_sq[1:])
        np.cumsum(self._cand_sq[1:], out=self._cand_sq[1:])
        norm_corr = self._norm
        np.subtract(self._cand_sq[self.REF_LEN :], self._cand_sq[: -self.REF_LEN], out=norm_corr)  # window energy
        np.maximum(norm_corr, 1e-8, out=norm_corr)
        np.sqrt(norm_corr, out=norm_corr)
        np.divide(corr, norm_corr, out=norm_corr)

        # Only jumps that land inside [SPLICE_MIN, SPLICE_MAX] compete: the best match outside was clamped onto the
        # limit, a jump to a random phase (a crackle) instead of the best match that fits.
        if search_dir == -1:
            lo = int(math.ceil(self.delay_a - self.MIN_JUMP - self.SPLICE_MAX))  # (> 0 after waiting for an attack)
            hi = int(self.delay_a - self.MIN_JUMP - self.SPLICE_MIN)
        else:
            lo, hi = int(math.ceil(self.delay_a + self.MAX_JUMP - self.SPLICE_MAX)), len(norm_corr) - 1
        lo, hi = max(lo, 0), min(hi, len(norm_corr) - 1)
        if lo > hi:  # (cannot happen with the bounds in use; then the nearest jump that fits)
            lo = hi = min(max(lo, 0), len(norm_corr) - 1)
        best_i = lo + int(np.argmax(norm_corr[lo : hi + 1]))
        sub_shift = 0.0
        if 0 < best_i < len(norm_corr) - 1:
            l_val, m_val, r_val = float(norm_corr[best_i - 1]), float(norm_corr[best_i]), float(norm_corr[best_i + 1])
            denom = l_val - 2.0 * m_val + r_val
            if abs(denom) > 1e-9:
                sub_shift = min(max(0.5 * (l_val - r_val) / denom, -0.5), 0.5)
        # How alike the two heads are here, for the crossfade's shape. Near silence the number means nothing (the voice
        # may start inside the crossfade), so it counts as alike: a plain crossfade never boosts the level.
        ref_energy = float(np.dot(self._ref_pad[: self.REF_LEN], self._ref_pad[: self.REF_LEN]))
        cand_energy = float(self._cand_sq[best_i + self.REF_LEN] - self._cand_sq[best_i])
        if min(ref_energy, cand_energy) < 1e-6 * self.REF_LEN:
            self._splice_corr = 1.0
        else:
            self._splice_corr = float(corr[best_i]) / math.sqrt(ref_energy * cand_energy)

        best_offset = float(best_i) + sub_shift
        if search_dir == -1:
            target = self.delay_a - (float(self.MIN_JUMP) + best_offset)
        else:
            target = self.delay_a + (float(self.MAX_JUMP) - best_offset)
        return float(min(max(target, self.SPLICE_MIN), self.SPLICE_MAX))

    def _interp_cubic_head(
        self, w: int, n: int, delay_start: float, rate: float,
        d_arr: np.ndarray, r_arr: np.ndarray, out_val: np.ndarray,
    ) -> float:
        """Reads a head (delay ``delay_start``, moving by ``rate`` per sample) for the n samples recorded at ``w`` into
        ``out_val``, by Catmull-Rom interpolation between the four neighbours of each position. Returns the delay the
        next piece starts at.
        The quadratic coefficient used to be computed as y-1 - 2 y0 + y1 - c3 instead of half that second difference
        minus c3, so the curve missed y1 at the end of every sample interval by half the second difference: a jump at
        every sample whose size grows with the square of the frequency. On a sine read at a moving fractional position
        the error was -30 dB at 3 kHz, -18 dB at 6 kHz and -11 dB at 9 kHz (a correct Catmull-Rom: -62, -42, -30 dB):
        harsh, buzzing, metallic high frequencies on every pitched preset, sibilants worst."""
        steps = self._steps[:n]
        fl = self._floor[:n]
        i0 = self._i0[:n]
        idx4 = self._idx4[: 4 * n].reshape(4, n)
        y4 = self._y4[: 4 * n].reshape(4, n)
        coef = self._coef4[: 4 * n].reshape(4, n)

        np.multiply(steps, rate, out=d_arr)
        np.add(d_arr, delay_start, out=d_arr)
        np.subtract(steps, d_arr, out=r_arr)
        np.add(r_arr, float(w), out=r_arr)
        np.floor(r_arr, out=fl)
        np.copyto(i0, fl, casting="unsafe")
        np.subtract(r_arr, fl, out=r_arr)                # t, the fraction past y0

        np.add(self.NEIGHBOURS, i0, out=idx4)
        np.bitwise_and(idx4, self.MASK, out=idx4)
        np.take(self.buffer, idx4, out=y4, mode="clip")
        np.dot(self.CATMULL_ROM, y4, out=coef)

        np.multiply(coef[3], r_arr, out=out_val)
        np.add(out_val, coef[2], out=out_val)
        np.multiply(out_val, r_arr, out=out_val)
        np.add(out_val, coef[1], out=out_val)
        np.multiply(out_val, r_arr, out=out_val)
        np.add(out_val, coef[0], out=out_val)

        return float(d_arr[-1] + rate)

    def process_into(self, x: np.ndarray, semitones: float) -> None:
        n = len(x)
        self._left_n = 0
        if n <= self.MAX_PIECE:
            self._process_piece(x, semitones)
            return
        for start in range(0, n, self.MAX_PIECE):
            self._process_piece(x[start : start + self.MAX_PIECE], semitones)

    def change(self) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """None while the pitch stays. When it changed with the block just processed: the block's first piece as it would
        have been at the pitch being left, and the last CHANGE_HISTORY samples up to that piece's end as if the new pitch
        had been on all along. The formant engine is fitted to the pitch, so it needs both to go from one to the other."""
        return (self._left[: self._left_n], self._arrived) if self._left_n else None

    def record(self, x: np.ndarray) -> None:
        """Keeps the delay line current without touching ``x`` (while the AI voice, not the shifter, uses the input).
        Disengaged, so the preset path coming back fades the shift in."""
        self._write(x)
        self._engaged = False
        self._left_n = 0

    def _process_piece(self, x: np.ndarray, semitones: float) -> None:
        n = len(x)
        w = self.write_idx
        self._write(x)

        active = abs(semitones) >= 0.05
        if not active and not self._engaged:
            return
        if active and self._engaged and semitones == self._last_semitones:
            self._shift_piece(x, w, semitones)
            return

        # another pitch than the last piece's: that one runs on for this piece, next to the new one (see change())
        left, arrived = self._left[:n], self._arrived
        self._left_n = n
        if self._engaged:
            delay_a, delay_b, xfade_pos = self.delay_a, self.delay_b, self.xfade_pos
            self._shift_piece(left, w, self._last_semitones, splice=False)
            self.delay_a, self.delay_b, self.xfade_pos = delay_a, delay_b, xfade_pos  # the new one starts there too
        else:
            np.copyto(left, x)
        before = self.CHANGE_HISTORY - n
        if active:
            self._read_back(w, semitones, arrived[:before])
            self._shift_piece(x, w, semitones)
        else:
            self._read_slice(w - before, before, arrived)
        np.copyto(arrived[before:], x)
        if active != self._engaged:
            # Engaging or disengaging (to or from a pitch-0 preset such as Radio): the shifted voice is delayed by
            # ~20 ms, so cutting between it and the direct voice at a block edge jumped to another point of the waveform,
            # 13x the voice's largest sample-to-sample move. Crossfade the two across this piece instead.
            ramp = self._engage_ramp[:n]  # the new voice's weight, 1/n .. 1
            np.multiply(self._steps1[:n], 1.0 / n, out=ramp)
            np.subtract(x, left, out=x)
            np.multiply(x, ramp, out=x)
            np.add(x, left, out=x)
        self._engaged = active
        if active:
            self._last_semitones = semitones

    def _read_back(self, w: int, semitones: float, out: np.ndarray) -> None:
        """The voice just before the piece recorded at ``w``, as a head running at this shift all along would have read it
        to be where the heads are now. No splice in it, and no allocation."""
        m = len(out)
        rate = 1.0 - 2.0 ** (semitones / 12.0)
        delay = self.delay_b if self.XFADE_LEN > self.xfade_pos > self.XFADE_LEN // 2 else self.delay_a
        for start in range(0, m, self.MAX_PIECE):
            part = out[start : min(start + self.MAX_PIECE, m)]
            n = len(part)
            self._interp_cubic_head(w + start - m, n, delay + rate * (start - m), rate, self._da[:n], self._ra[:n], part)

    def _shift_piece(self, x: np.ndarray, w: int, semitones: float, splice: bool = True) -> None:
        """Writes the shifted voice for the piece just recorded at ``w`` into ``x``. ``splice`` False: no new splice is
        started (one piece can always do without: the bounds leave room for more than that)."""
        n = len(x)
        # The shift is the slider's, exactly. The voice coming in is a human one: its intonation, stress and aperiodic
        # micro-variation are carried through by the shift, which only scales them. Two additions on top used to make
        # it less so: a "laryngeal micro-drift" (4.7 and 1.9 Hz sine LFOs, +-7 cents: a periodic wobble no speaking voice
        # has) and a "stress inflection" that bent the pitch up by up to 0.14 semitone whenever a block was louder than
        # the recent level, i.e. at the start of nearly every word and on loud consonants, then let it sag back over
        # ~100 ms: the same scoop on every word, which the speaker never made.
        pitch_ratio = 2.0 ** (semitones / 12.0)
        rate = 1.0 - pitch_ratio

        if splice and self.xfade_pos >= self.XFADE_LEN:
            # Splice on where head A will be once a crossfade started now has finished, not where it is now: it moves
            # by rate * n per piece (150 samples at +8 semitones), so testing the current delay let it run past the
            # bound and into the hard delay limits, which clamped it, a jump of up to ~20 samples (a phase break heard
            # as a crackle) on most splices of the higher presets.
            ahead = self.delay_a + rate * float(n + self.XFADE_LEN)
            head = float(self._written - n) - self.delay_a  # the position head A reads next
            self.lower_bound = self._lower_extra + max(
                self.DELAY_FLOOR + 8.0 - rate * n, self.REF_LEN - n + rate * self.XFADE_LEN)
            if rate > 0.0 and ahead > self.upper_bound and not (
                # The jump would go over the burst of a consonant, which then was not heard at all (one in seven at -4
                # semitones, one in five at -7: "back" became "ba"): put it off until head A has played the burst
                ahead < self.ATTACK_WAIT_BOUND
                and self._attack_between(head - 4.0 * self.ATTACK_CELL, head + self.MAX_JUMP) is not None
            ):
                self.delay_b = self._find_period_locked_delay(w, search_dir=-1)
                self.xfade_pos = 0
                if self._splice_corr > 0.7:  # (in the voice; between words a jump says nothing about its pitch)
                    self._jump_least = min(self.delay_a - self.delay_b, 1.1 * self._jump_least)
                self.upper_bound = self._next_bound_jitter() + min(
                    max(2.05 * self._jump_least + 60.0, self.UPPER_LEAST), self.UPPER_BOUND)
            elif rate < 0.0 and (ahead < self.lower_bound or self._burst_needs_delay(head, rate, ahead)):
                self.delay_b = self._find_period_locked_delay(w, search_dir=1)
                self.xfade_pos = 0
                self._lower_extra = self.LOWER_JITTER * (0.5 + self._next_bound_jitter() / 280.0)

        va = self._va[:n]
        next_da = self._interp_cubic_head(w, n, self.delay_a, rate, self._da[:n], self._ra[:n], va)

        if self.xfade_pos < self.XFADE_LEN:
            vb = self._vb[:n]
            next_db = self._interp_cubic_head(w, n, self.delay_b, rate, self._db[:n], self._rb[:n], vb)

            gain_b = self._gain_b[:n]
            np.add(self._steps[:n], float(self.xfade_pos), out=gain_b)
            np.multiply(gain_b, 1.0 / float(self.XFADE_LEN), out=gain_b)
            np.minimum(gain_b, 1.0, out=gain_b)  # (never below 0: steps and xfade_pos are not negative)
            np.multiply(gain_b, np.pi, out=gain_b)
            np.cos(gain_b, out=gain_b)
            np.subtract(1.0, gain_b, out=gain_b)
            np.multiply(gain_b, 0.5, out=gain_b)

            r = self._splice_corr
            if r >= 0.9:
                # in phase (voiced speech): the plain raised-cosine crossfade keeps the level
                np.subtract(vb, va, out=vb)
                np.multiply(gain_b, vb, out=vb)
                np.add(va, vb, out=x)
            else:
                # Weakly related heads (breath, fricatives, a voice changing pitch fast) partly cancel in a plain
                # crossfade: two unrelated signals at half gain each dip 3 dB mid-splice, a flutter at the splice
                # rate. Scale both gains so the expected level stays constant for this correlation.
                gain_a = self._gain_a[:n]
                norm = self._xf_norm[:n]
                np.subtract(1.0, gain_b, out=gain_a)
                np.multiply(gain_a, gain_b, out=norm)               # ga * gb
                # (r floored at 0.25: the level can then rise by 2 dB at most if the heads turn out more alike than
                # their first 256 samples said, as at a voice onset)
                np.multiply(norm, 2.0 * max(r, 0.25), out=norm)     # 2 r ga gb
                np.multiply(gain_a, gain_a, out=x)
                np.add(norm, x, out=norm)
                np.multiply(gain_b, gain_b, out=x)
                np.add(norm, x, out=norm)                           # ga^2 + gb^2 + 2 r ga gb
                np.sqrt(norm, out=norm)
                np.divide(gain_a, norm, out=gain_a)
                np.divide(gain_b, norm, out=gain_b)
                np.multiply(va, gain_a, out=x)
                np.multiply(vb, gain_b, out=vb)
                np.add(x, vb, out=x)

            self.xfade_pos += n
            if self.xfade_pos >= self.XFADE_LEN:
                self.delay_a = self._safe_delay(next_db)
            else:
                self.delay_a = self._safe_delay(next_da)
                self.delay_b = self._safe_delay(next_db)
        else:
            np.copyto(x, va)
            self.delay_a = self._safe_delay(next_da)

    def _safe_delay(self, d: float) -> float:
        # Only a backstop (normal splicing keeps the heads between ~170 and ~2000 samples at any pitch): a head must
        # stay behind the write position, and inside the delay line
        return min(max(d, self.DELAY_FLOOR), self.DELAY_CEIL)


class PsychoacousticFormantAndGlottalEngine:
    """
    Zero-Allocation Minimum-Phase Cepstral Vocal-Tract Warper + Glottal Open-Quotient & Sub-Glottal Chest Engine.
    - 3-Zone Anatomical Vocal-Tract Curve: scales pharyngeal F1 (0.78x) and oral F2/F3 (1.0x) while anchoring
      the piriform fossa and lip radiation above 3.6 kHz so head size always sounds naturally human.
    - Glottal Open-Quotient (OQ) shaping models female H1-H2 fundamental softness and aspiration air sheen,
      or male glottal closure density + phase-coherent sub-glottal chest resonance (70-145 Hz).
    - The correction is the shifted voice's envelope (21 ms window, peak-dilated, 64-quefrency lifter) warped back,
      level-neutral by energy, smoothed by two one-pole stages, held through pauses, and applied as a 200-tap
      minimum-phase FIR crossfaded across each piece.
    """

    N_FFT = 512       # the filter's FFT convolution (the piece plus at least 256 samples of history)
    BINS = 257
    # The envelope is measured over 21 ms (two to four pitch periods of a voice) instead of the convolution's 10.7 ms.
    # With one period or so in the window, the estimate swung with where the glottal pulses fell, and the shifted
    # voice's harmonics were too close (1-2 bins of 94 Hz) to bridge without smearing F1 and F2 into one hump: the
    # correction hardly moved the formants back (the resampled F1 of an /a/ stayed where it was at +8 semitones).
    ANALYSIS_N = 1024
    ANALYSIS_BINS = 513
    DILATE = 4        # bins of 47 Hz either side: bridges the harmonics of voices up to ~375 Hz, as 2 of 94 Hz did
    # 1.33 ms quefrency cutoff @ 48 kHz: fine enough to separate F1 from F2, still below the shortest pitch period it
    # meets (~2 ms, a 500 Hz voice)
    LIFTER_CUT = 64
    FIR_TAPS = 200    # 4.2 ms causal minimum-phase impulse response (a finer envelope rings longer; < the 257 allowed)
    MAX_PIECE = 256
    # The envelope is re-estimated every piece, so each estimate still depends a little on where the pulses fall: with
    # one smoother the filter moved ~1 dB every 5.3 ms on a perfectly steady vowel, a random modulation at the piece rate
    # that put noise 15-20 dB above the shifter's own between the voice's harmonics (a rough, gritty, "processed"
    # texture). Two cascaded one-pole smoothers, 0.6 per 256-sample piece each, hold it to a third of that.
    SMOOTH_KEEP = 0.6
    QUIET_MS = 1e-6  # mean square of a piece below which there is no voice to follow (-60 dBFS)

    @staticmethod
    def _cosine_bases(n_a: int, n_f: int, cut: int):
        """The lifter keeps 64 quefrencies, so the cepstrum is a short cosine series and the four FFTs that went in and
        out of it (two of 1024 points, two of 512) computed ~16x more than was kept. These matrices compute only what is
        kept, from the same formulas (irfft of a real spectrum, rfft of an even cepstrum): ~25 us less per piece."""
        k = np.arange(cut, dtype=np.float64)
        w_a = np.full(n_a // 2 + 1, 2.0)
        w_a[0] = w_a[-1] = 1.0
        j_a = np.arange(n_a // 2 + 1, dtype=np.float64)
        cep = np.cos(2.0 * np.pi * np.outer(k, j_a) / n_a) * (w_a / n_a)        # log |spectrum| -> quefrency 0..cut-1
        b = np.arange(n_f // 2 + 1, dtype=np.float64)
        v = np.full(cut, 2.0)
        v[0] = 1.0
        env = np.cos(2.0 * np.pi * np.outer(b, k) / n_f) * v                   # ... -> envelope on the filter's bins
        w_f = np.full(n_f // 2 + 1, 2.0)
        w_f[0] = w_f[-1] = 1.0
        fold = np.cos(2.0 * np.pi * np.outer(k, b) / n_f) * (w_f / n_f) * v[:, None]   # log gain -> folded cepstrum
        ang = 2.0 * np.pi * np.outer(b, k) / n_f
        spec = np.stack([np.cos(ang), -np.sin(ang)], axis=1).reshape(2 * len(b), cut)  # ... -> complex64 bins, interleaved
        return tuple(np.ascontiguousarray(m, dtype=np.float32) for m in (cep, env, fold, spec))

    def __init__(self, sample_rate: int = 48000):
        self.sr = sample_rate
        self._to_cep, self._to_env, self._to_fold, self._to_spec = self._BASES
        self.mirror = ZeroRollMirrorBuffer(window_size=self.N_FFT)
        self.analysis = ZeroRollMirrorBuffer(window_size=self.ANALYSIS_N)
        self.win = np.hanning(self.ANALYSIS_N).astype(np.float32)
        self.bin_idx = np.arange(self.BINS, dtype=np.float32)
        self.freqs_hz = self.bin_idx * (float(sample_rate) / float(self.N_FFT))

        oral_rise = np.clip((self.freqs_hz - 220.0) / 800.0, 0.76, 1.02)
        piriform_anchor = 1.0 - 0.65 * np.clip((self.freqs_hz - 3600.0) / 3000.0, 0.0, 1.0)
        self.tract_scale_curve = (oral_rise * piriform_anchor).astype(np.float32)

        h1_warmth = 0.18 * np.exp(-(((self.freqs_hz - 240.0) / 140.0) ** 2))
        ear_canal_notch = -0.14 * np.exp(-(((self.freqs_hz - 2900.0) / 750.0) ** 2))
        air_sheen = (
            0.10
            * np.clip((self.freqs_hz - 5500.0) / 4500.0, 0.0, 1.0)
            * np.exp(-(((self.freqs_hz - 9000.0) / 5000.0) ** 2))
        )
        self.oq_curve = (h1_warmth + ear_canal_notch + air_sheen).astype(np.float32)

        # Only the tail of the minimum-phase response is tapered. A symmetric Tukey window also zeroed its first tap,
        # the one carrying most of the voice: the engine then cut the level by 6 to 22 dB depending on the preset
        # (Radio's 11 dB drive never saturated, and the bypass toggle jumped up by as much)
        self.win_tap = signal.windows.tukey(self.FIR_TAPS, alpha=0.2).astype(np.float32)
        self.win_tap[: self.FIR_TAPS // 2] = 1.0
        self.smooth_delta = np.zeros(self.BINS, dtype=np.float32)  # the envelope correction the filter is made from
        self._smooth_stage1 = np.zeros(self.BINS, dtype=np.float32)  # the first of the two smoothers
        # The vocal-tract filter runs as an FFT convolution over the analysis window (which ends with the piece and
        # holds >= 256 samples of history, so the piece never wraps), crossfading from the last piece's filter to this
        # one's. No filter state is carried, so a new filter never meets state left by the old one.
        self._tract_on = False  # the last piece was filtered (False: the plain voice went out)
        self._held = False      # the last piece held the correction (no voice in it)
        # row 0: the piece's frame, row 1: the new filter's taps, zero-padded; both go through one rfft call
        self._pair = np.zeros((2, self.N_FFT), dtype=np.float32)
        self._pair_spec = np.zeros((2, self.BINS), dtype=np.complex64)
        self._h_min = self._pair[1, : self.FIR_TAPS]  # the filter's taps, made in place
        self._h_spec_now = np.ones(self.BINS, dtype=np.complex64)  # the filter the last piece ended on (ones: none)
        self._conv_prod = np.zeros((2, self.BINS), dtype=np.complex64)  # through the old filter, and new - old
        self._conv = np.zeros((2, self.N_FFT), dtype=np.float32)
        self._left_frame = np.zeros(self.N_FFT, dtype=np.float32)  # the frame of the voice at the pitch being left
        self._left_spec = np.zeros(self.BINS, dtype=np.complex64)
        self._fir_ramp = np.zeros(self.MAX_PIECE, dtype=np.float32)
        self._fir_ramp_n = 0  # the piece length _fir_ramp was made for

        nyq = 0.5 * sample_rate
        low_c = min(0.45, max(0.002, 70.0 / nyq))
        high_c = min(0.85, max(low_c + 0.01, 145.0 / nyq))
        self.chest_sos = signal.butter(2, [low_c, high_c], btype="bandpass", output="sos").astype(np.float32)
        self.chest_zi = np.zeros((1, 2, 2), dtype=np.float32)
        self._chest_buf = np.zeros((1, MAX_BLOCK_SIZE), dtype=np.float32)
        self._chest_gain_applied = 0.0  # the chest resonance amount the last piece ended on (ramped from)
        self._chest_steps = np.arange(1, self.MAX_PIECE + 1, dtype=np.float32)
        self._chest_ramp = np.zeros(self.MAX_PIECE, dtype=np.float32)

        self._windowed = np.zeros(self.ANALYSIS_N, dtype=np.float32)
        self._a_spec = np.zeros(self.ANALYSIS_BINS, dtype=np.complex64)
        self._a_cep = np.zeros(self.LIFTER_CUT, dtype=np.float32)
        self._log_mag = np.zeros(self.ANALYSIS_BINS, dtype=np.float32)
        self._peak_scratch = np.zeros(self.ANALYSIS_BINS, dtype=np.float32)
        self._warp_grid = np.zeros(self.BINS, dtype=np.float32)
        self._delta_log = np.zeros(self.BINS, dtype=np.float32)
        self._last_pitch: Optional[float] = None
        self._last_formant: Optional[float] = None
        self._cached_oq = np.zeros(self.BINS, dtype=np.float32)
        # FFT / interpolation scratch: the callback path writes into these instead of allocating ~28 KB per block
        self._spec = np.zeros(self.BINS, dtype=np.complex64)
        self._cep = np.zeros(self.LIFTER_CUT, dtype=np.float32)
        self._spec_f = self._spec.view(np.float32)  # re, im, re, im ... for the cosine/sine matrix to write into
        self._env_sh = np.zeros(self.BINS, dtype=np.float32)
        self._env_target = np.zeros(self.BINS, dtype=np.float32)
        self._env_next = np.zeros(self.BINS, dtype=np.float32)
        self._level_w = np.zeros(self.BINS, dtype=np.float32)  # the correction's loudness check (see _process_piece)
        self._level_g = np.zeros(self.BINS, dtype=np.float32)
        self._h_full = np.zeros(self.N_FFT, dtype=np.float32)
        # the warp grid only changes with the sliders, so its interpolation indices and weights are made then
        self._warp_i0 = np.zeros(self.BINS, dtype=np.intp)
        self._warp_i1 = np.zeros(self.BINS, dtype=np.intp)
        self._warp_frac = np.zeros(self.BINS, dtype=np.float32)

    def _peak_dilate_log_mag(self, log_mag: np.ndarray, radius: int = DILATE) -> np.ndarray:
        """Each bin <- the largest within ``radius`` bins (fewer at the edges): one C call instead of 2 x radius."""
        return maximum_filter1d(log_mag, 2 * radius + 1, output=self._peak_scratch, mode="nearest")

    def process_into(self, x: np.ndarray, pitch_semitones: float, formant_semitones: float,
                     change: Optional[Tuple[np.ndarray, np.ndarray]] = None) -> None:
        """In place. ``change``: what the pitch shifter's change() gave for this block.

        At a new pitch the filter fitted to the last one used to fade out over the new voice's first 5 ms. A voice shifted
        down by an octave has next to nothing above 2-4 kHz, so its filter lifts what is there by up to 26 dB: on a voice
        that does have it that was a burst 15 dB louder than the voice, a loud crack for the whole team at a switch from
        a deep preset to a higher one (8 dB from -4 to +4.5 semitones). The new filter in turn was made from the old
        voice in the window, up to 10 dB too loud for the next 20 ms. Now each voice goes through its own filter, the
        new one's window holds the voice at the new pitch, and the two results are crossfaded."""
        n = len(x)
        if n <= self.MAX_PIECE:
            self._process_piece(x, pitch_semitones, formant_semitones, change)
            return
        for start in range(0, n, self.MAX_PIECE):
            self._process_piece(x[start : start + self.MAX_PIECE], pitch_semitones, formant_semitones, change)
            change = None

    def record(self, x: np.ndarray) -> None:
        """Keeps the analysis window current without touching ``x`` (while the AI voice uses the input). The preset
        path coming back fades the filter in from the plain voice, from a flat envelope."""
        self.mirror.push_and_get_view(x)
        self.analysis.push_and_get_view(x)
        self._tract_on = False
        self._held = False
        self._h_spec_now.fill(1.0)
        self.smooth_delta.fill(0.0)
        self._smooth_stage1.fill(0.0)
        self._chest_gain_applied = 0.0
        self.chest_zi.fill(0.0)

    def _process_piece(self, x: np.ndarray, pitch_semitones: float, formant_semitones: float,
                       change: Optional[Tuple[np.ndarray, np.ndarray]]) -> None:
        moved = change is not None
        voice = x
        if moved:
            left, voice = change
            np.copyto(self._left_frame, self.mirror.push_and_get_view(left))
            np.copyto(x, voice[-len(x) :])
        frame = self.mirror.push_and_get_view(voice)
        a_frame = self.analysis.push_and_get_view(voice)
        if abs(pitch_semitones) < 0.05 and abs(formant_semitones) < 0.05:
            if self._tract_on or moved:
                # switched off (both sliders at 0): one more piece fades the filter and the chest resonance out,
                # instead of cutting to the plain voice mid-waveform; the next setting grows from a flat envelope
                self._filter_piece(x, frame, False, moved)
                self._apply_chest(x, 0.0)
                self._tract_on = False
                self._held = False
                self.smooth_delta.fill(0.0)
                self._smooth_stage1.fill(0.0)
            return

        n = len(x)
        np.multiply(a_frame, self.win, out=self._windowed)
        retarget = moved or pitch_semitones != self._last_pitch or formant_semitones != self._last_formant
        if self._tract_on and not retarget and float(np.dot(x, x)) < self.QUIET_MS * n:
            # No voice in this piece (a pause, the gate closed): the envelope of the window's fading tail, then of
            # silence or the room's hiss, is not the speaker's, and following it walked the correction back to flat
            # within ~60 ms of every pause, so each word started uncorrected (5 dB off at its first piece) and took
            # another ~60 ms to get its formants back. The last word's correction is held instead: the same speaker and
            # preset, far closer than flat.
            self._filter_piece(x, frame, True)
            self._apply_chest(x, pitch_semitones)
            self._held = True
            return
        resumed, self._held = self._held, False
        spec = _rfft_into(self._windowed, self._a_spec)
        np.abs(spec, out=self._log_mag)
        np.add(self._log_mag, 1e-6, out=self._log_mag)
        np.log(self._log_mag, out=self._log_mag)

        peak_log = self._peak_dilate_log_mag(self._log_mag)
        # liftered cepstrum, then the smooth envelope on the filter's 257-bin grid (every other bin of the 513)
        np.dot(self._to_cep, peak_log, out=self._a_cep)
        env_sh = self._env_sh
        np.dot(self._to_env, self._a_cep, out=env_sh)

        if retarget:
            self._last_pitch = pitch_semitones
            self._last_formant = formant_semitones
            alpha = float(2.0 ** (pitch_semitones / 12.0))
            np.multiply(self.tract_scale_curve, formant_semitones / 12.0, out=self._warp_grid)
            np.power(2.0, self._warp_grid, out=self._warp_grid)
            np.divide(alpha, self._warp_grid, out=self._warp_grid)
            np.multiply(self.bin_idx, self._warp_grid, out=self._warp_grid)
            oq_amount = float(np.clip(pitch_semitones / 6.0, -1.0, 1.2))
            np.multiply(self.oq_curve, oq_amount, out=self._cached_oq)
            # np.interp(grid, bin_idx, env, right=env[-1]) as fixed indices + weights (grid >= 0 always)
            last = float(self.BINS - 1)
            pos = np.clip(self._warp_grid, 0.0, last)
            i0 = np.minimum(np.floor(pos), last - 1.0)
            self._warp_i0[:] = i0
            self._warp_i1[:] = i0 + 1.0
            self._warp_frac[:] = pos - i0

        env_target = self._env_target
        np.take(env_sh, self._warp_i0, out=env_target)
        np.take(env_sh, self._warp_i1, out=self._env_next)
        np.subtract(self._env_next, env_target, out=self._env_next)
        np.multiply(self._env_next, self._warp_frac, out=self._env_next)
        np.add(env_target, self._env_next, out=env_target)
        np.subtract(env_target, env_sh, out=self._delta_log)
        np.add(self._delta_log, self._cached_oq, out=self._delta_log)

        np.minimum(self._delta_log, 3.0, out=self._delta_log)
        np.maximum(self._delta_log, -3.0, out=self._delta_log)
        # Level: the correction must not change the voice's loudness, so it is scaled to leave the voice's energy where
        # it was (each bin weighted by the voice's own envelope). Holding its average in dB at 0 over 190-4200 Hz instead
        # let a correction that lifts the strong formants and cuts the weak bins between them raise the level, by more
        # the better it follows the formants: up to ~4 dB depending on the preset and the vowel.
        w, g = self._level_w, self._level_g
        np.subtract(env_sh, float(env_sh.max()), out=w)
        np.multiply(w, 2.0, out=w)
        np.exp(w, out=w)                                  # the voice's power per bin (relative)
        np.multiply(self._delta_log, 2.0, out=g)
        np.exp(g, out=g)                                  # the correction's power gain per bin
        level = 0.5 * math.log(float(np.dot(g, w)) / (float(np.add.reduce(w)) + 1e-30) + 1e-30)
        np.subtract(self._delta_log, level, out=self._delta_log)

        # two-stage envelope smoothing (see SMOOTH_KEEP), tuned per 256-sample piece; scaled so a 128 buffer (one
        # analysis per 128) smooths the same: s1 += (1 - keep) * (delta - s1), then the same from s1 into smooth_delta
        keep = self.SMOOTH_KEEP ** (n * 187.5 / self.sr)
        s1, s2, d = self._smooth_stage1, self.smooth_delta, self._delta_log
        if retarget:
            # new sliders or preset: the correction is wanted for another warp from now on, not blended in over ~40 ms
            # (the old one, made for the old shift, ran on the new voice meanwhile: a spectral tilt that raised the
            # waveform's steepest moves by ~60% for a few periods after a switch from a deep preset to pitch 0). The
            # filter still changes smoothly, crossfaded across this piece by _filter_piece.
            np.copyto(s1, d)
            np.copyto(s2, d)
        elif resumed:
            # the first piece of a word after a pause: the first smoother starts from this word's own estimate, the
            # second from the correction held through the pause (each word's onset is then ~0.3 dB closer to its
            # formants over its first 64 ms than either starting point alone gives, whether its vowel is the last word's
            # or another)
            np.copyto(s1, d)
        np.subtract(d, s1, out=d)
        np.multiply(d, 1.0 - keep, out=d)
        np.add(s1, d, out=s1)
        np.subtract(s1, s2, out=d)
        np.multiply(d, 1.0 - keep, out=d)
        np.add(s2, d, out=s2)

        # minimum phase: the correction's cepstrum folded onto positive quefrencies, back to a complex spectrum, exp
        np.dot(self._to_fold, self.smooth_delta, out=self._cep)
        np.dot(self._to_spec, self._cep, out=self._spec_f)
        H_min = self._spec
        np.exp(H_min, out=H_min)
        h_raw = _irfft_into(H_min, self._h_full)[: self.FIR_TAPS]
        np.multiply(h_raw, self.win_tap, out=self._h_min)

        self._filter_piece(x, frame, True, moved)
        self._tract_on = True
        self._apply_chest(x, pitch_semitones)

    def _filter_piece(self, x: np.ndarray, frame: np.ndarray, filtered: bool, moved: bool = False) -> None:
        """x <- this piece through the vocal-tract filter, crossfading from the filter the last piece ended on to the
        taps in ``_h_min`` (``filtered`` False: to no filter, the plain voice). The filter changes every piece as it
        follows the voice, and running each new one on the state the previous one left was a transient at every piece
        edge (worst at a preset switch). Two batched 512-point FFT calls into preallocated buffers, no allocation.
        ``moved``: the pitch changed, and the old filter gets the voice at the old pitch, in ``_left_frame``."""
        n = len(x)
        tail = self.N_FFT - n  # the piece's outputs in the circular convolution (no wrap: tail >= FIR_TAPS - 1)
        spec = self._pair_spec
        seg, new = spec[0], spec[1]
        if filtered:
            np.copyto(self._pair[0], frame)
            _rfft_into(self._pair, spec)
        else:
            _rfft_into(frame, seg)
            new.fill(1.0)
        old = self._h_spec_now
        prod = self._conv_prod
        np.multiply(_rfft_into(self._left_frame, self._left_spec) if moved else seg, old, out=prod[0])
        np.multiply(seg, new, out=prod[1])
        np.subtract(prod[1], prod[0], out=prod[1])
        conv = _irfft_into(prod, self._conv)
        y_old, y_diff = conv[0, tail:], conv[1, tail:]
        ramp = self._fir_ramp[:n]
        if n != self._fir_ramp_n:
            np.multiply(self._chest_steps[:n], 1.0 / n, out=ramp)  # 1/n .. 1: ends exactly on the new filter
            self._fir_ramp_n = n
        np.multiply(y_diff, ramp, out=y_diff)
        np.add(y_old, y_diff, out=x)
        np.copyto(old, new)

    def _apply_chest(self, x: np.ndarray, pitch_semitones: float) -> None:
        n = len(x)
        # Sub-glottal chest resonance for deep voices. Its amount ramps from the last piece's: switching between a deep
        # preset and one above -1 semitone added or dropped it at a block edge, a step twice the voice's largest
        # sample-to-sample move (a click). Faded out, its filter is cleared, so the next deep preset starts clean.
        chest_gain = float(min(0.42, abs(pitch_semitones) * 0.075)) if pitch_semitones < -1.0 else 0.0
        chest_prev = self._chest_gain_applied
        if chest_gain > 0.0 or chest_prev > 0.0:
            chest = self._chest_buf[:, :n]
            np.copyto(chest[0], x)
            _sosfilt(self.chest_sos, chest, self.chest_zi)
            if chest_gain == chest_prev:
                np.multiply(chest[0], chest_gain, out=chest[0])
            else:
                ramp = self._chest_ramp[:n]
                np.multiply(self._chest_steps[:n], (chest_gain - chest_prev) / n, out=ramp)
                np.add(ramp, chest_prev, out=ramp)
                np.multiply(chest[0], ramp, out=chest[0])
            np.add(x, chest[0], out=x)
            self._chest_gain_applied = chest_gain
            if chest_gain == 0.0:
                self.chest_zi.fill(0.0)


PsychoacousticFormantAndGlottalEngine._BASES = PsychoacousticFormantAndGlottalEngine._cosine_bases(
    PsychoacousticFormantAndGlottalEngine.ANALYSIS_N,
    PsychoacousticFormantAndGlottalEngine.N_FFT,
    PsychoacousticFormantAndGlottalEngine.LIFTER_CUT,
)  # shared by every instance (~400 KB once)


class VectorizedDarkReverb:
    """
    Schroeder / Freeverb-style room: four parallel damped comb lines, then a chain of allpass diffusers.
    The combs alone (three of them, until now) were a sparse train of evenly spaced echoes that rang at their own
    pitches: the metallic, "tin can" colour short reverbs are known for (about 7% of the echo density of a real room,
    measured). The allpasses smear every echo into a dense wash without colouring its spectrum.
    A comb line can only hand out as many delayed samples as it is long, so blocks longer than the shortest comb
    (1116 samples at 48 kHz; the app's blocks are 128-512) are processed in pieces of at most that length, and each
    allpass runs in sub-pieces no longer than its own delay. Everything is vectorised; nothing is allocated per block.
    """

    COMB_DELAYS = (1116, 1277, 1356, 1491)   # samples at 48 kHz, mutually prime-ish (Freeverb's tunings)
    ALLPASS_DELAYS = (605, 480, 371, 263)    # ~Freeverb's 556 / 441 / 341 / 225 at 44.1 kHz (263: one piece per 256 block)
    ALLPASS_GAIN = 0.5
    COMB_WET = 0.29                          # each comb's share of the wet sum (4 x 0.29 ~ the old 3 x 0.33 level)

    def __init__(self, sample_rate: int = 48000):
        scale = sample_rate / 48000.0
        self.comb_delays = [max(600, int(d * scale)) for d in self.COMB_DELAYS]
        self.comb_bufs = [np.zeros(d, dtype=np.float32) for d in self.comb_delays]
        self.comb_idxs = [0] * len(self.comb_delays)
        self._max_piece = min(self.comb_delays)
        self.ap_delays = [max(32, int(d * scale)) for d in self.ALLPASS_DELAYS]
        self.ap_bufs = [np.zeros(d, dtype=np.float32) for d in self.ap_delays]
        self.ap_idxs = [0] * len(self.ap_delays)

        # One-pole low-pass damping IIR: y[n] = (1 - d)*x[n] + d*y[n-1], as a single SOS section so _sosfilt can
        # run it in place (lfilter returned two new arrays per comb per block)
        damp = 0.45
        self._damp_sos = np.array([[1.0 - damp, 0.0, 0.0, 1.0, -damp, 0.0]], dtype=np.float32)
        self._damp_zis = [np.zeros((1, 1, 2), dtype=np.float32) for _ in self.comb_delays]
        self._idle = True  # comb lines are empty (reverb off since they were cleared)
        self._last_mix = 0.0  # the mix the last block ended on
        self._ramp_steps = np.arange(1, MAX_BLOCK_SIZE + 1, dtype=np.float32)
        self._mix_ramp = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._feedback = np.float32(0.62)

        # Pre-allocated scratch buffers
        self._wet = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._delayed = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._filtered_2d = np.zeros((1, MAX_BLOCK_SIZE), dtype=np.float32)
        self._write_scratch = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._ap_v = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)

    def reset(self) -> None:
        """Empties the comb and allpass lines and the damping state (no allocation); the next mix ramps in from 0."""
        for buf in self.comb_bufs + self.ap_bufs:
            buf.fill(0.0)
        for zi in self._damp_zis:
            zi.fill(0.0)
        for i in range(len(self.comb_idxs)):
            self.comb_idxs[i] = 0
        for i in range(len(self.ap_idxs)):
            self.ap_idxs[i] = 0
        self._last_mix = 0.0
        self._idle = True

    def go_idle(self) -> None:
        """Off at once, without the fade-out (for when its input has gone elsewhere): clears the lines the first time
        it is called, then costs nothing."""
        if not self._idle:
            self.reset()

    def process_into(self, x: np.ndarray, mix: float) -> None:
        target = mix if mix > 0.01 else 0.0
        prev = self._last_mix
        if target == 0.0 and prev == 0.0:
            # Off: the comb lines stop running, so they would keep the tail of whatever was said when reverb was last
            # on (minutes ago, maybe) and replay it as a ghost echo the moment a reverb preset comes back
            self.go_idle()
            return
        # A mix change (preset switch, slider) ramps over this block; switching reverb off fades it out over one
        # block before the lines go idle, instead of cutting the tail and the dry level in one step
        self._idle = False
        self._last_mix = target
        n = len(x)
        if n <= self._max_piece:
            self._process_piece(x, prev, target)
            return
        for start in range(0, n, self._max_piece):
            end = min(n, start + self._max_piece)
            self._process_piece(
                x[start:end], prev + (target - prev) * start / n, prev + (target - prev) * end / n
            )

    def _diffuse(self, wet: np.ndarray) -> None:
        """Runs ``wet`` through the allpass chain in place: v[n] = x[n] + g v[n-D], y[n] = v[n-D] - g v[n]."""
        g = self.ALLPASS_GAIN
        for a_i, buf in enumerate(self.ap_bufs):
            d_len = self.ap_delays[a_i]
            n = len(wet)
            for start in range(0, n, d_len):
                seg = wet[start : start + d_len]
                m = len(seg)
                idx = self.ap_idxs[a_i]
                end = idx + m
                v = self._ap_v[:m]
                if end <= d_len:
                    old = buf[idx:end]                        # v[n - D]
                    np.multiply(old, g, out=v)
                    np.add(seg, v, out=v)                     # v[n]
                    np.multiply(v, -g, out=seg)
                    np.add(seg, old, out=seg)                 # y[n] (old is read before it is overwritten below)
                    old[:] = v
                else:
                    first = d_len - idx
                    for lo, hi, b_lo in ((0, first, idx), (first, m, 0)):
                        old = buf[b_lo : b_lo + (hi - lo)]
                        vv, ss = v[lo:hi], seg[lo:hi]
                        np.multiply(old, g, out=vv)
                        np.add(ss, vv, out=vv)
                        np.multiply(vv, -g, out=ss)
                        np.add(ss, old, out=ss)
                        old[:] = vv
                self.ap_idxs[a_i] = end if end < d_len else end - d_len

    def _process_piece(self, x: np.ndarray, mix: float, mix_end: Optional[float] = None) -> None:
        n = len(x)
        wet = self._wet[:n]
        delayed = self._delayed[:n]
        write_scratch = self._write_scratch[:n]
        feedback = self._feedback

        for c_i, buf in enumerate(self.comb_bufs):
            d_len = self.comb_delays[c_i]
            idx = self.comb_idxs[c_i]

            # Read N delayed samples from circular comb line
            end = idx + n
            wraps = end > d_len
            if not wraps:
                delayed[:] = buf[idx:end]
            else:
                first = d_len - idx
                delayed[:first] = buf[idx:]
                delayed[first:] = buf[: end - d_len]

            # True sample-by-sample IIR low-pass damping in direct compiled C, in place in a scratch row
            filtered_2d = self._filtered_2d[:, :n]
            np.copyto(filtered_2d[0], delayed)
            _sosfilt(self._damp_sos, filtered_2d, self._damp_zis[c_i])
            filtered = filtered_2d[0]

            # Write x + feedback * filtered back to circular comb line (straight into the line when it does not wrap)
            target = buf[idx:end] if not wraps else write_scratch
            np.multiply(filtered, feedback, out=target)
            np.add(x, target, out=target)
            if wraps:
                first = d_len - idx
                buf[idx:] = write_scratch[:first]
                buf[: end - d_len] = write_scratch[first:]

            self.comb_idxs[c_i] = end if end < d_len else (end - d_len)
            if c_i == 0:
                np.copyto(wet, delayed)  # the first comb starts the sum: no separate zero-fill pass
            else:
                np.add(wet, delayed, out=wet)

        np.multiply(wet, self.COMB_WET, out=wet)
        self._diffuse(wet)

        # In-place wet/dry blend: x = x + mix * (wet - x)
        np.subtract(wet, x, out=wet)
        if mix_end is None or mix_end == mix:
            np.multiply(wet, mix, out=wet)
        else:
            ramp = self._mix_ramp[:n]
            np.multiply(self._ramp_steps[:n], (mix_end - mix) / n, out=ramp)
            np.add(ramp, mix, out=ramp)
            np.multiply(wet, ramp, out=wet)
        np.add(x, wet, out=x)


def allowed_cpu_count() -> int:
    """Logical CPUs this process may run on: fewer than ``os.cpu_count()`` once it is pinned (see
    configure_windows_process_isolation) or started with a restricted affinity."""
    if hasattr(os, "sched_getaffinity"):
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.WinDLL("kernel32")
            kernel32.GetCurrentProcess.restype = wintypes.HANDLE
            # (without these the process handle, -1 as 64 bits, "is too long to convert": every PC counted all its CPUs)
            kernel32.GetProcessAffinityMask.argtypes = [
                wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)
            ]
            process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
            if kernel32.GetProcessAffinityMask(
                kernel32.GetCurrentProcess(), ctypes.byref(process_mask), ctypes.byref(system_mask)
            ):
                return max(1, bin(process_mask.value).count("1"))
        except Exception:
            pass
    return os.cpu_count() or 4


# ONNX tensor element types -> NumPy, for feeding a model in the precision it was exported with (fp16 exports exist)
_ORT_DTYPES = {
    "tensor(float)": np.float32,
    "tensor(float16)": np.float16,
    "tensor(double)": np.float64,
    "tensor(int64)": np.int64,
    "tensor(int32)": np.int32,
}

# What each input of an RVC v2 generator carries, under the names the common exporters give it (RVC WebUI: phone,
# phone_lengths, pitch, pitchf, ds, rnd; w-okada / MoeSS: nsff0 and sid).
RVC_INPUT_KINDS = {
    "phone": "feats", "feats": "feats", "hubert": "feats",
    "phone_lengths": "length", "feats_lengths": "length",
    "pitch": "coarse",
    "pitchf": "f0", "nsff0": "f0",
    "sid": "speaker", "ds": "speaker",
    "rnd": "noise",
}


HUBERT_NAMES = ("vec-768-layer-12.onnx", "hubert_base.onnx")
RVC_OUTPUT_RATES = (32000, 40000, 44100, 48000)  # what voice models are trained at


def find_hubert(model_path: str) -> Optional[str]:
    """The HuBERT base model on this PC, or None: next to the voice model, where V-COMMS downloads it to, next to this
    program, or in an installed V-COMMS (its installer puts it in _internal\\models; only "models" was looked in, so
    running from source beside an installed copy downloaded all 360 MB a second time)."""
    here = os.path.dirname(os.path.abspath(__file__))
    exe_dir = os.path.dirname(sys.executable)
    installed = os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "V-COMMS")
    folders = (
        "models",
        os.path.dirname(os.path.abspath(model_path)),
        os.path.join(os.environ.get("APPDATA", ""), "V-COMMS", "models"),
        os.path.join(here, "models"),
        os.path.join(exe_dir, "models"),
        os.path.join(exe_dir, "_internal", "models"),
        os.path.join(installed, "_internal", "models"),
        os.path.join(installed, "models"),
        "",
    )
    for name in HUBERT_NAMES:
        for folder in folders:
            path = os.path.join(folder, name)
            try:
                if os.path.getsize(path) > 10_000_000 and os.path.isfile(path):
                    return os.path.abspath(path)
            except OSError:
                pass
    return None


class ONNXVoiceStreamer:
    """
    Hardware-Accelerated ONNX Runtime Wrapper (NVIDIA CUDA / TensorRT / DirectML / CPU)
    supporting both Direct Waveform models and full RVC v2 Generative neural pipelines.
    Includes a 6-stage Bio-Acoustic Conditioning & Phase-Locked WSOLA Streaming Engine:
      1. 80 ms Causal Historical Context Window (zero added latency, eliminates HuBERT/HiFi-GAN edge truncation)
      2. Phase-Locked WSOLA Splice Alignment, constant offset (eliminates 6.25 Hz SineGen phase-reset comb notches)
      3. Schmitt-Trigger Coarse Pitch Hysteresis + irregular micro-jitter & pitch-range expansion (no fixed-rate LFOs)
      4. Linear 100 Hz HuBERT Interpolation + Pre-HuBERT Vocal-Tract Pre-Conditioning
      5. Delay-Aligned Unvoiced Sibilant & Plosive High-Band Transient Bypass (fixes 16 kHz Nyquist lisp)
      6. Pitch-Synchronous Glottal Chink Aspiration Air + Lombard Dynamic Spectral Tilt
    """

    HOP_SAMPLES = 7680       # 160 ms @ 48kHz (2560 @ 16kHz = 8 HuBERT frames)
    OVERLAP_SAMPLES = 960    # 20 ms @ 48kHz (320 @ 16kHz = 1 HuBERT frame)
    CHUNK_SAMPLES = HOP_SAMPLES + OVERLAP_SAMPLES  # 8640 samples (180 ms = 9 HuBERT frames)

    # 80 ms Causal History Context (zero algorithmic latency: uses already-received past audio)
    CTX_SAMPLES_16K = 1280   # 80 ms @ 16kHz = 4 HuBERT frames (8 RVC frames @ 100Hz)
    HOP_SAMPLES_16K = 2560   # 160 ms @ 16kHz = 8 HuBERT frames
    CHUNK_SAMPLES_16K = 2880 # 180 ms @ 16kHz = 9 HuBERT frames
    CTX_FRAMES_100HZ = 8
    CHUNK_FRAMES_100HZ = 18
    TOTAL_FRAMES_100HZ = CTX_FRAMES_100HZ + CHUNK_FRAMES_100HZ  # 26 frames (fixed shape for DirectML/ORT)
    # HuBERT on a GPU hears 640 ms of the past instead of 80 (also audio already received). It names sounds by what
    # surrounds them: measured on real speech, its features for a chunk were only 0.52 like (cosine) the ones it gives with
    # the whole sentence at hand, and 0.70 with 640 ms; the converted voice came out 0.8 to 1.1 dB closer (log-mel) to
    # the one made from the whole recording. 3.9 ms per chunk against 2.9 on an RTX 5060. On the CPU it would triple.
    HUBERT_PAST_16K = 10240  # 640 ms @ 16kHz
    GAPS_WITHIN_S = 60.0     # speech skipped three times in this long: the PC is too slow for the model
    SLOW_CONVERT_MS = 80.0   # a GPU that needs half a hop per chunk with it gets the short past
    HUBERT_LENGTH_NAME = "sample_length"  # its input's free dimension, in the vec-768-layer-12.onnx everyone uses
    CTX_SAMPLES_48K = 3840   # 80 ms @ 48kHz = 8 * 480 samples
    MAX_WSOLA_LAG = 640      # splice search reads a chunk up to 13 ms early (one pitch period down to 75 Hz)
    BACKLOG_SAMPLES = 30720  # 640 ms of speech waiting to be converted: too much, only the newest BACKLOG_KEPT is
    BACKLOG_KEPT = 16320     # 340 ms (one hop and the chunk after it, 80 or 160 ms at a time alike)
    DIRECT_HOP = 1024        # a model that is not RVC converts this much at a time (21 ms at 48 kHz)
    DIRECT_WINDOW = 4096     # and hears this much of the newest sound for it
    DIRECT_PREROLL_MIN_MS = 20.0  # and its output starts this long after the first of them, at least
    STALE_OUTPUT_S = 0.25    # a gap this long between callback feeds means queued output is from before a pause
    RVC_SAMPLE_RATE = 48000  # the only engine rate the RVC pipeline's sizes (and its 3:1 decimation) are made for
    # The output starts PREROLL_FACTOR x the slowest recent conversion + PREROLL_EXTRA_MS after the first hop is queued,
    # within [PREROLL_MIN_MS, PREROLL_MAX_MS] (see _update_preroll). PREROLL_MAX_MS is the margin the old two-hop cushion
    # always gave.
    PREROLL_MIN_MS = 60.0
    PREROLL_MAX_MS = 160.0
    PREROLL_FACTOR = 1.3
    PREROLL_EXTRA_MS = 15.0
    # A conversion slower than PREROLL_MIN_MS now and then (a game that compiles shaders or loads a level) leaves a hole
    # in a word. The second within HITCH_HOLD_S widens the margin that is kept in the pauses to what covers them, until
    # none came for that long.
    HITCH_HOLD_S = 180.0
    HITCH_APART_S = 2.0      # slow conversions closer together are one hitch
    HITCH_MARGIN_MAX_MS = 250.0
    # How often the worker looks for a whole chunk. With time.sleep, which is exact: Event.wait(0.005) takes 16 ms on
    # Windows, and a chunk picked up that late came out of the output margin (with the GPU full the margin was down to
    # 0 ms at its lowest over 40 s of speech, and 16 ms or more is left now)
    POLL_S = 0.005
    PEAK_DECAY = 0.98        # per converted chunk: the slowest recent conversion forgets a spike over ~5 s of speech

    # f0 search range and YIN thresholds (see _extract_f0)
    F0_MIN_HZ = 50.0
    F0_MAX_HZ = 1100.0
    YIN_THRESHOLD = 0.15        # a dip of the normalised difference below this is a period
    BROKEN_AFTER = 5            # conversions failed in a row (0.8 s of speech): the model will not recover by itself
    HANGOVER_CHUNKS = 2         # chunks still converted after the voiced end of a word
    MEAN_F0_KEEP = 0.88         # how much of the speaker's mean pitch and level so far stays with each chunk
    MEAN_LEVEL_KEEP = 0.90
    YIN_LOOSE_THRESHOLD = 0.35  # no dip that deep: the deepest one still counts if it is below this (breathy voice)

    # The quicker AI voice (a switch in Settings): 80 ms of speech at a time, 80 ms less delay. The models hear as much
    # sound as ever, only more of it from the past, so both keep the shapes they were loaded with and it can be switched
    # while the voice plays. Measured with a real voice on an RTX 5060: as close to the conversion of the whole recording
    # as with 160 ms, 184 ms behind the mic instead of 263, for 21% of the GPU instead of 16% (12% without a voice).
    QUICK_SIZES = {
        "HOP_SAMPLES": 3840, "CHUNK_SAMPLES": 4800, "CTX_SAMPLES_48K": 7680,
        "HOP_SAMPLES_16K": 1280, "CHUNK_SAMPLES_16K": 1600, "CTX_SAMPLES_16K": 2560, "HUBERT_PAST_16K": 11520,
        "CHUNK_FRAMES_100HZ": 10, "CTX_FRAMES_100HZ": 16,
        # what is counted in chunks lasts as long as before
        "HANGOVER_CHUNKS": 4, "BROKEN_AFTER": 10, "PEAK_DECAY": 0.99, "MEAN_F0_KEEP": 0.938, "MEAN_LEVEL_KEEP": 0.949,
    }
    QUICK_CONVERT_MS = 40.0  # half of its hop: a PC that needs longer for a chunk keeps the usual sizes

    _slow_gpu = False  # found by the first model loaded (see SLOW_CONVERT_MS), and true for the next ones too

    def __init__(self, sample_rate: int = 48000):
        self.sr = sample_rate
        self.session = None
        self.hubert_session = None
        self._host: Optional[ai_host.AIHost] = None  # the process the models run in (None: in this one, or no model)
        self.active = False
        self.is_rvc = False
        self.input_name = ""
        self.hubert_input_name = "source"
        self._hubert_dtype = np.float32
        self._rvc_inputs: List[Tuple[str, str, type, int]] = []  # (name, kind, dtype, noise channels)
        self._in_ring = WaitFreeSpscRingBuffer(capacity=131072, max_lag_samples=48000, target_cushion=self.CHUNK_SAMPLES)
        # One hop of cushion, then the pre-roll (see _update_preroll). A hop that arrives late anyway sends the reader
        # back to waiting for a fresh hop and pre-roll at once (unprime_after_blocks=0): resuming the moment the late hop
        # landed left no margin at all, and the next slow conversion was another gap.
        self._out_ring = WaitFreeSpscRingBuffer(
            capacity=131072, max_lag_samples=48000, target_cushion=self.HOP_SAMPLES, unprime_after_blocks=0
        )
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.current_pitch_semitones: float = 0.0
        self.current_formant_semitones: float = 0.0
        self._speech_hangover: int = 0
        self.last_error = ""
        self.error_count = 0
        self._failed_in_a_row = 0
        self._last_feed_t: float = 0.0  # when the audio callback last fed the RVC pipeline
        self._block: int = 256  # and how much it takes at a time
        self.quick = False  # the quicker AI voice is wanted (see QUICK_SIZES)
        self.quick_fits = False  # and the PC converts quickly enough for it
        self._resized = False  # the sizes change: the callback starts the output afresh, as after a pause
        self._long_past = False  # HuBERT hears HUBERT_PAST_16K, not CTX_SAMPLES_16K
        self.loaded_path = ""  # the model file currently loaded ("" when none)
        self.load_message = ""  # what the load of that model said ("RVC Loaded on ...")
        # After a pause the callback publishes where the new audio starts (then bumps the generation); the worker skips
        # the input written before it and drops any chunk it was converting from it
        self._resume_write_pos: int = 0
        self._feed_generation: int = 0
        self.convert_ms: float = 0.0  # how long the worker took for its last chunk (model + post-processing)
        self.fell_behind = 0  # times speech was skipped because the conversions could not keep up with it
        self._skipped_at: Tuple[float, ...] = ()  # time.monotonic() of the last three of them
        self._convert_peak_ms: float = 0.0  # the slowest recent conversion (decays; see _update_preroll)
        self._hitch: Tuple[float, float, bool] = (0.0, 0.0, False)  # when, how many ms, and not the first (HITCH_HOLD_S)
        self._update_preroll(0.0)

        # Precompute raised-cosine overlap-add crossfade envelopes
        self._fade_out = (np.cos(np.linspace(0.0, np.pi / 2.0, self.OVERLAP_SAMPLES, dtype=np.float32)) ** 2)
        self._fade_in = (np.sin(np.linspace(0.0, np.pi / 2.0, self.OVERLAP_SAMPLES, dtype=np.float32)) ** 2)
        self._rng = np.random.default_rng()

        # Streaming context state (worker-thread owned)
        self._ctx_16k = np.zeros(self.CTX_SAMPLES_16K, dtype=np.float32)  # the past HuBERT hears (sized by load_model)
        self._rnd_cache: Optional[np.ndarray] = None

        # Bio-acoustic & prosody trackers
        self._ou_jitter_state: float = 0.0
        self._last_coarse_bin: int = 1
        self._mean_log_f0: float = float(np.log2(160.0))
        self._slow_chunk_rms: float = 0.025
        self._prosody_primed: bool = False  # the trackers above are seeded from the first voiced chunk of a stream
        self._prev_env_gain: float = 1.0
        self._tilt_state: float = 0.0

        # Pre-computed filter designs for transient bypass & glottal chink aspiration
        nyq = 0.5 * sample_rate
        sib_low = min(0.85, max(0.05, 4800.0 / nyq))
        sib_high = min(0.96, max(sib_low + 0.05, 14500.0 / nyq))
        self._sib_bp_sos = signal.butter(2, [sib_low, sib_high], btype="bandpass", output="sos").astype(np.float32)
        self._sib_bp_zi = np.zeros((2, 2), dtype=np.float32)

        synth_lp = min(0.85, max(0.05, 4800.0 / nyq))
        self._synth_lp_sos = signal.butter(2, synth_lp, btype="lowpass", output="sos").astype(np.float32)
        self._synth_lp_zi = np.zeros((1, 2), dtype=np.float32)

        glot_low = min(0.40, max(0.003, 95.0 / nyq))
        glot_high = min(0.60, max(glot_low + 0.01, 750.0 / nyq))
        self._glot_bp_sos = signal.butter(2, [glot_low, glot_high], btype="bandpass", output="sos").astype(np.float32)
        self._glot_bp_zi = np.zeros((2, 2), dtype=np.float32)

        air_low = min(0.85, max(0.05, 5000.0 / nyq))
        air_high = min(0.95, max(air_low + 0.05, 10800.0 / nyq))
        self._air_bp_sos = signal.butter(2, [air_low, air_high], btype="bandpass", output="sos").astype(np.float32)
        self._air_bp_zi = np.zeros((2, 2), dtype=np.float32)

        # WSOLA lag regularisation (lags -MAX_WSOLA_LAG .. 0): of two equally good matches, the nearer one wins
        lags = np.arange(-self.MAX_WSOLA_LAG, 1, dtype=np.float32)
        self._lag_penalty = (1.0 - 0.12 * ((lags / float(self.MAX_WSOLA_LAG)) ** 2)).astype(np.float32)

    def set_pitch(self, semitones: float, formant_semitones: float = 0.0) -> None:
        self.current_pitch_semitones = float(semitones)
        self.current_formant_semitones = float(formant_semitones)

    def set_quick(self, on: bool) -> None:
        """Switches the quicker AI voice on or off, also while the voice plays: that costs a gap as short as the delay."""
        if bool(on) == self.quick:
            return
        self.quick = bool(on)
        self.quick_fits = self._quick_enough()  # (it may have been given up: tried again)
        self._resized = True

    def _quick_enough(self) -> bool:
        return 0.0 < (self.convert_ms or self._convert_peak_ms) <= self.QUICK_CONVERT_MS

    def _size_chunks(self) -> None:
        """Takes up the sizes the voice is converted in from now on. The worker's (or done while there is none)."""
        quick = self.quick and self.quick_fits and self.is_rvc
        for name, value in self.QUICK_SIZES.items():
            if quick:
                setattr(self, name, value)
            else:
                self.__dict__.pop(name, None)  # (the class has the usual ones)
        past = self.HUBERT_PAST_16K if self._long_past else self.CTX_SAMPLES_16K
        if len(self._ctx_16k) != past:
            self._ctx_16k = np.zeros(past, dtype=np.float32)
        self._out_ring._target_cushion = self.hop_samples

    def _reset_stream_state(self) -> None:
        self._ctx_16k.fill(0.0)
        self._rnd_cache = None
        self._speech_hangover = 0
        self._ou_jitter_state = 0.0
        self._last_coarse_bin = 1
        self._prev_env_gain = 1.0
        self._tilt_state = 0.0
        self._prosody_primed = False
        self._sib_bp_zi.fill(0.0)
        self._synth_lp_zi.fill(0.0)
        self._glot_bp_zi.fill(0.0)
        self._air_bp_zi.fill(0.0)

    def _stop_worker(self, timeout: float = 0.2) -> None:
        self._stop_event.set()
        worker = self._worker_thread
        if worker is not None and worker.is_alive() and worker is not threading.current_thread():
            worker.join(timeout=timeout)
        self._worker_thread = None

    def _start_worker(self) -> None:
        self._stop_worker()
        self._in_ring.reset()
        self._out_ring.reset()
        self._size_chunks()
        self._reset_stream_state()
        stop = threading.Event()
        self._stop_event = stop
        self._worker_thread = threading.Thread(
            target=self._rvc_worker_loop if self.is_rvc else self._direct_worker_loop,
            args=(stop,), daemon=True, name="vcomms-rvc-worker",
        )
        self._worker_thread.start()

    def _remember_past(self, audio_16k: np.ndarray) -> None:
        """Keeps the sound right before the NEXT chunk (which starts one hop later) as its context."""
        past, hop = self._ctx_16k, self.HOP_SAMPLES_16K
        if len(past) <= hop:
            past[:] = audio_16k[hop - len(past) : hop]
        else:
            past[:-hop] = past[hop:].copy()
            past[-hop:] = audio_16k[:hop]

    def _precondition_16k_for_hubert(self, x_16k: np.ndarray) -> np.ndarray:
        """
        Pre-HuBERT spectral slope & formant pre-alignment:
        Compensates for missing FAISS .index retrieval by gently shifting spectral balance
        and pre-emphasis before 16 kHz HuBERT extraction when pitch/formant shifts are active.
        """
        shift = self.current_formant_semitones
        if abs(shift) < 0.1 and abs(self.current_pitch_semitones) >= 1.5:
            shift = 0.32 * self.current_pitch_semitones
        if abs(shift) < 0.15:
            return x_16k
        coeff = float(np.clip(shift * 0.045, -0.35, 0.35))
        out = np.empty_like(x_16k)
        out[0] = x_16k[0]
        # First-order spectral tilt alignment preserves energy while nudging F1/F2 dominance for HuBERT
        out[1:] = x_16k[1:] - coeff * x_16k[:-1]
        in_rms = float(np.sqrt(np.mean(x_16k * x_16k) + 1e-12))
        out_rms = float(np.sqrt(np.mean(out * out) + 1e-12))
        out *= (in_rms / out_rms)
        return out

    def _humanize_f0_and_coarse(self, nsff0: np.ndarray, chunk_rms: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Applies irregular micro-jitter, pitch-range expansion around the speaker's running mean,
        and Schmitt-trigger hysteresis on coarse mel pitch bins (1..255).
        """
        f0 = nsff0.ravel().copy()
        voiced_mask = f0 > 1.0
        n_frames = len(f0)

        if np.any(voiced_mask):
            # 1. Track running mean log2(f0) & apply natural prosodic range scaling
            voiced_f0 = f0[voiced_mask]
            curr_log_mean = float(np.mean(np.log2(np.maximum(voiced_f0, 50.0))))
            if not self._prosody_primed:
                # Seed the trackers from this speaker instead of a fixed 160 Hz / -32 dBFS guess: measured against the
                # guess, a 290 Hz voice read as 0.86 octave "above its mean" and the range expansion pushed the whole
                # first second of every stream ~0.8 semitone sharp (and a loud voice got a permanent stress boost).
                self._mean_log_f0 = curr_log_mean
                self._slow_chunk_rms = max(chunk_rms, 0.008)
                self._prosody_primed = True
            self._mean_log_f0 = self.MEAN_F0_KEEP * self._mean_log_f0 + (1.0 - self.MEAN_F0_KEEP) * curr_log_mean

            # Subtle prosodic expressiveness when shifting up (e.g. male -> female RVC)
            range_scale = 1.08 if self.current_pitch_semitones > 1.5 else (0.95 if self.current_pitch_semitones < -1.5 else 1.0)
            # (A "stress" bend used to raise each 180 ms chunk's whole pitch by up to 0.14 semitone when it was louder
            # than the recent level: a pitch step at every chunk boundary, 6 times a second, on top of the speaker's own
            # stress intonation, which the track already carries.)

            # Ornstein-Uhlenbeck (AR(1)) micro-jitter (~0.42% relative), advanced on voiced frames only: the pitch
            # track is measured over 40 ms windows and median-filtered, which irons out the voice's own fast jitter.
            # (Two sine LFOs, 4.8 and 1.9 Hz, used to add a steady "laryngeal tremor" on top. The track already
            # carries the speaker's own slow pitch movement, tremor included, and a fixed-rate vibrato is a periodic
            # wobble no speaking voice has: the same reasoning that took it out of the preset path's shifter.)
            noise = self._rng.normal(0.0, 0.045, int(np.count_nonzero(voiced_mask)))
            ou, _ = signal.lfilter([1.0], [1.0, -0.62], noise, zi=[0.62 * self._ou_jitter_state])
            self._ou_jitter_state = float(ou[-1])
            jitter_st = np.clip(ou, -0.14, 0.14)
            log_dev = np.log2(np.maximum(voiced_f0, 50.0)) - self._mean_log_f0
            mod_st = (range_scale - 1.0) * 12.0 * log_dev + jitter_st
            f0[voiced_mask] = np.clip(voiced_f0 * np.exp2(mod_st / 12.0), self.F0_MIN_HZ, self.F0_MAX_HZ)

        # 2. Schmitt-trigger hysteresis on coarse mel pitch bins (1..255) to prevent embedding chattering
        f0_mel = 1127.0 * np.log(1.0 + np.maximum(0.0, f0) / 700.0)
        f0_mel_min = 1127.0 * np.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * np.log(1.0 + 1100.0 / 700.0)
        f0_coarse_cont = (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0

        coarse_out = np.ones(n_frames, dtype=np.int64)
        last_b = self._last_coarse_bin
        for i in range(n_frames):
            if f0[i] <= 0.0:
                coarse_out[i] = 1
                last_b = 1
            else:
                target_b = float(np.clip(f0_coarse_cont[i], 1.0, 255.0))
                if last_b <= 1 or abs(target_b - float(last_b)) > 0.66:
                    last_b = int(np.clip(np.round(target_b), 2, 255))
                coarse_out[i] = last_b
        self._last_coarse_bin = last_b

        return f0.reshape(1, -1).astype(np.float32), coarse_out.reshape(1, -1)

    def _interpolate_feats_100hz(self, feats_50hz: np.ndarray) -> np.ndarray:
        """
        Replaces staircase np.repeat(feats_50hz, 2, axis=1) with smooth linear 100 Hz upsampling.
        Each chunk's features start 80 ms before it (the causal context), so consecutive chunks' features overlap and
        need no stitching. (The first frame used to be blended 25% with the previous chunk's last frame for
        "continuity", but that frame lies 80 ms after this one: 1280 samples at 16 kHz, (chunk end - 280) versus
        (hop - context + 40). Every chunk's first frame carried a quarter of the sound from 80 ms later, which the
        generator's attention spreads over the whole chunk.)
        """
        b, t50, c = feats_50hz.shape
        out = np.empty((b, t50 * 2, c), dtype=feats_50hz.dtype)

        # Even indices get exact 50 Hz centers; odd indices get linear midpoint interpolation
        out[:, 0::2, :] = feats_50hz
        if t50 > 1:
            out[:, 1:-1:2, :] = 0.5 * (feats_50hz[:, :-1, :] + feats_50hz[:, 1:, :])
        out[:, -1, :] = feats_50hz[:, -1, :]
        return out

    def _phase_locked_splice(self, synth_full: np.ndarray, prev_tail: Optional[np.ndarray]) -> np.ndarray:
        """
        Extracts CHUNK_SAMPLES from context-padded synth_full (12480), starting at index CTX_SAMPLES_48K or up to
        MAX_WSOLA_LAG samples before it, wherever its head best matches ``prev_tail`` (WSOLA phase locking by
        cross-correlation). Read at one constant offset, so the pitch is exactly the model's.
        """
        total_chunk = self.CHUNK_SAMPLES
        idx0 = self.CTX_SAMPLES_48K
        if len(synth_full) < idx0 + total_chunk:
            if len(synth_full) >= total_chunk:
                return synth_full[-total_chunk:].copy()
            return np.interp(
                np.linspace(0, len(synth_full), total_chunk, endpoint=False),
                np.arange(len(synth_full)),
                synth_full,
            ).astype(np.float32)

        if prev_tail is None or len(prev_tail) != self.OVERLAP_SAMPLES:
            return synth_full[idx0 : idx0 + total_chunk].copy()

        tail_energy = float(np.dot(prev_tail, prev_tail))
        if tail_energy < 1e-6:
            return synth_full[idx0 : idx0 + total_chunk].copy()

        max_lag = min(self.MAX_WSOLA_LAG, idx0)
        if max_lag < 16:
            return synth_full[idx0 : idx0 + total_chunk].copy()

        # Search the starts idx0 - max_lag .. idx0 for the one whose first 20 ms best matches the previous chunk's
        # tail (the crossfade then sums two copies of the voice in phase). The chunk is then read from there as it is,
        # one constant offset: no resampling. Only starts at or before idx0 exist all the way to the chunk's end.
        # (It used to search both ways and then relax the offset back to 0 across the chunk, a time warp: a 100-sample
        # offset relaxed over 160 ms plays the middle of the chunk 2% fast or slow. Measured on a steady tone, the
        # pitch bent by 35 cents on average and up to 85 within every chunk, a 6.25 Hz warble on every vowel.)
        ov = self.OVERLAP_SAMPLES
        search_start = idx0 - max_lag
        search_len = ov + max_lag
        search_seg = synth_full[search_start : search_start + search_len]

        nfft = 2048  # >= ov + max_lag: the circular correlation never wraps into the lags used
        spec_ref = np.fft.rfft(prev_tail, nfft)
        spec_cand = np.fft.rfft(search_seg, nfft)
        corr = np.fft.irfft(np.conj(spec_ref) * spec_cand, nfft)[: max_lag + 1]

        cand_sq = np.empty(search_len + 1, dtype=np.float64)
        cand_sq[0] = 0.0
        np.cumsum(search_seg.astype(np.float64) ** 2, out=cand_sq[1:])
        seg_energies = cand_sq[ov : ov + max_lag + 1] - cand_sq[: max_lag + 1]
        denom = np.sqrt(np.maximum(tail_energy * seg_energies, 1e-12))
        norm_corr = (corr / denom).astype(np.float32)

        penalized = norm_corr * self._lag_penalty[self.MAX_WSOLA_LAG - max_lag :]
        best_k = int(np.argmax(penalized))
        tau = best_k - max_lag  # <= 0: the chunk is read up to max_lag samples early

        # Only shift when periodic glottal correlation is strong (voiced speech)
        if float(norm_corr[best_k]) < 0.30 or tau == 0:
            return synth_full[idx0 : idx0 + total_chunk].copy()
        start = idx0 + tau
        return synth_full[start : start + total_chunk].copy()

    def _apply_bio_acoustics(
        self, synth: np.ndarray, raw_chunk: np.ndarray, pitch_18: np.ndarray, chunk_rms: float
    ) -> np.ndarray:
        """
        Post-vocoder acoustic conditioning on the chunk (180 ms, or 100 with the quicker voice):
          1. Delay-aligned unvoiced sibilant (/s/, /sh/, /f/) & plosive (/p/, /t/, /k/) high-band bypass
          2. Pitch-synchronous glottal chink aspiration air (5.0 - 10.8 kHz modulated by glottal pulses)
          3. Lombard vocal-effort dynamic spectral tilt & smooth syllable envelope restoration
        """
        n = len(synth)
        pitch_flat = pitch_18.ravel()

        # 1. Extract high-band (4.8 - 14.5 kHz) sibilant/transient signal from time-aligned raw_chunk
        raw_hf, self._sib_bp_zi = signal.sosfilt(self._sib_bp_sos, raw_chunk, zi=self._sib_bp_zi)
        synth_lf, self._synth_lp_zi = signal.sosfilt(self._synth_lp_sos, synth, zi=self._synth_lp_zi)

        # Shape sibilant brightness slightly for target vocal tract (brighter for female shift, darker for deep shift)
        if self.current_pitch_semitones > 1.5 and n > 1:
            # First-order pre-emphasis computed from the filtered band (not from a fresh np.empty_like buffer, which
            # injected uninitialised memory - NaN / 1e38 bursts - into every upward-shifted chunk)
            emphasized = np.empty_like(raw_hf)
            emphasized[0] = raw_hf[0]
            emphasized[1:] = raw_hf[1:] - 0.35 * raw_hf[:-1]
            raw_hf = emphasized

        # Per-frame (480 samples = 10 ms) unvoiced consonant blend mask, all frames at once
        frame_len = 480
        n_frames = min(len(pitch_flat), n // frame_len)
        frames = raw_chunk[: n_frames * frame_len].reshape(n_frames, frame_len)
        frames_hf = raw_hf[: n_frames * frame_len].reshape(n_frames, frame_len)
        seg_rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
        hf_ratio = np.sqrt(np.mean(frames_hf * frames_hf, axis=1) + 1e-12) / (seg_rms + 1e-7)
        crest = np.max(np.abs(frames), axis=1) / (seg_rms + 1e-7)
        unvoiced = pitch_flat[:n_frames] <= 1
        # unvoiced frames (pitch == 1) with sibilant energy or a plosive's crest get the input's high band
        sibilant = unvoiced & ((hf_ratio > 0.25) | (crest > 4.2)) & (seg_rms > 0.004)
        strength = np.clip(np.maximum((hf_ratio - 0.22) * 1.6, (crest - 4.0) * 0.18), 0.0, 0.72)
        # voiced fricatives (/z/, /v/) get a smaller high-band crispness assist
        voiced_fric = ~unvoiced & (hf_ratio > 0.52) & (seg_rms > 0.008)
        assist = np.clip((hf_ratio - 0.50) * 0.9, 0.0, 0.35)
        unvoiced_blend = np.where(sibilant, strength, np.where(voiced_fric, assist, 0.0)).astype(np.float32)

        # Smooth frame mask to sample rate without step discontinuities
        frame_centers = np.arange(n_frames, dtype=np.float32) * frame_len + (frame_len * 0.5)
        sample_grid = np.arange(n, dtype=np.float32)
        blend_env = np.interp(sample_grid, frame_centers, unvoiced_blend).astype(np.float32)

        # Duck swishy HiFi-GAN high frequencies during unvoiced sibilants and inject crisp >4.8 kHz natural turbulence
        synth = synth * (1.0 - 0.65 * blend_env) + synth_lf * (0.65 * blend_env) + raw_hf * (1.15 * blend_env)

        # 2. Pitch-Synchronous Glottal Chink Aspiration Air (5.0 - 10.8 kHz) on Voiced Speech
        glot_band, self._glot_bp_zi = signal.sosfilt(self._glot_bp_sos, synth_lf, zi=self._glot_bp_zi)
        glot_rect = np.maximum(glot_band, 0.0)
        white = self._rng.standard_normal(n).astype(np.float32)
        air_noise, self._air_bp_zi = signal.sosfilt(self._air_bp_sos, white, zi=self._air_bp_zi)
        air_gain = 0.032 if self.current_pitch_semitones >= 0.0 else 0.018
        voiced_env = 1.0 - np.clip(blend_env * 1.4, 0.0, 1.0)
        synth = synth + (air_gain * glot_rect * air_noise * voiced_env)

        # (A steady 11.3 Hz, +-2.4% amplitude modulation used to be applied here as "shimmer". Real shimmer is
        # cycle-to-cycle and irregular, and the synthesised voice follows the speaker's own level already; a fixed-rate
        # tremolo is one more periodic pattern that makes a voice sound machine-made.)

        # 3. Lombard Effort-Coupled Spectral Tilt & Smooth Dynamic Envelope Following
        keep = self.MEAN_LEVEL_KEEP
        self._slow_chunk_rms = keep * self._slow_chunk_rms + (1.0 - keep) * max(chunk_rms, 0.008)
        effort = float(np.clip((chunk_rms - self._slow_chunk_rms) / (self._slow_chunk_rms + 0.012), -0.8, 1.0))
        tilt_coeff = float(np.clip(-0.14 * effort, -0.16, 0.16))
        if abs(tilt_coeff) > 0.01 and n > 1:
            tilted = np.empty_like(synth)
            tilted[0] = synth[0] - tilt_coeff * self._tilt_state
            tilted[1:] = synth[1:] - tilt_coeff * synth[:-1]
            self._tilt_state = float(synth[-1])
            synth = tilted
        else:
            self._tilt_state = float(synth[-1]) if n > 0 else 0.0

        # Restore natural vocal dynamics (soft decay on phrase tails + expressive syllable peaks)
        ref_rms = 0.042
        if chunk_rms < ref_rms:
            target_gain = float(min(1.0, max(0.0, chunk_rms / ref_rms) ** 1.35))
        else:
            target_gain = float(min(1.22, 1.0 + 0.18 * np.tanh((chunk_rms - ref_rms) / 0.08)))
        # After a silent chunk (gain 0) the speech starts at its own gain: the chunk's head already fades in over the
        # 20 ms overlap. Ramping up from 0 across the whole 180 ms chunk as well put the first syllable after every
        # pause at a fraction of its level (a word starting with the chunk: under a quarter for its first 40 ms).
        start_gain = self._prev_env_gain if self._prev_env_gain > 0.0 else target_gain
        gain_ramp = np.linspace(start_gain, target_gain, n, dtype=np.float32)
        self._prev_env_gain = target_gain
        synth *= gain_ramp

        return synth

    def _rvc_worker_loop(self, stop: Optional[threading.Event] = None) -> None:
        stop = stop or self._stop_event
        overlap = self.OVERLAP_SAMPLES
        hop, total_chunk = self.HOP_SAMPLES, self.CHUNK_SAMPLES
        prev_tail: Optional[np.ndarray] = None
        seen_generation = self._feed_generation

        while not stop.is_set():
            if not self.active or self.session is None or self.hubert_session is None:
                stop.wait(0.02)
                prev_tail = None
                self._reset_stream_state()
                continue

            generation = self._feed_generation
            if generation != seen_generation:
                # the callback paused (mute / bypass / AI off) and resumed: speech still queued from before the pause
                # must not be converted and played now. (Or the quicker voice was switched on or off.)
                seen_generation = generation
                self._size_chunks()
                hop, total_chunk = self.HOP_SAMPLES, self.CHUNK_SAMPLES
                self._in_ring.skip_to(self._resume_write_pos)
                prev_tail = None
                self._reset_stream_state()

            avail = self._in_ring.available_read()
            if avail < 0:
                self._in_ring.discard_unread()  # cursors raced a reset (see read_into): start from the newest input
                continue
            if avail < total_chunk:
                time.sleep(self.POLL_S)
                continue

            # Real-Time Bound: If input accumulated a large backlog, skip older samples
            if avail > self.BACKLOG_SAMPLES:
                self.fell_behind += 1
                self._skipped_at = (*self._skipped_at[-2:], time.monotonic())
                if hop < type(self).HOP_SAMPLES and self._skips_often():
                    # the quicker voice is too much for this PC (with this game): back to the usual one, which gets a
                    # fair try. (The output has run dry long ago: it starts again with the new sizes.)
                    self.quick_fits = False
                    self._skipped_at = ()
                    self._size_chunks()
                    hop, total_chunk = self.HOP_SAMPLES, self.CHUNK_SAMPLES
                self._in_ring.skip_to_latest(self.BACKLOG_KEPT)
                prev_tail = None
                self._reset_stream_state()

            try:
                # Read total_chunk and advance by hop so consecutive chunks share 20ms overlap
                chunk = self._in_ring.peek_chunk(total_chunk)
                self._in_ring.advance_read(hop)

                # Polyphase anti-aliased 48k -> 16k decimation
                audio_16k = signal.resample_poly(chunk, 1, 3, padtype="line").astype(np.float32)

                # Extract Pitch & Energy for Unvoiced-Consonant-Aware Voice Activity Gate
                chunk_rms = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))
                nsff0, pitch = self._extract_f0(
                    audio_16k, target_len=self.CHUNK_FRAMES_100HZ, semitones=self.current_pitch_semitones
                )
                voiced_frames = int(np.count_nonzero(pitch > 1))

                # Detect unvoiced consonants (/s/, /sh/, /f/, /p/, /t/, /k/) via high-frequency energy & crest factor
                # so words starting/ending with unvoiced phonemes are NEVER chopped off by the silence gate.
                hf_diff = np.diff(chunk)
                hf_rms = float(np.sqrt(np.mean(hf_diff * hf_diff) + 1e-12))
                crest = float(np.max(np.abs(chunk))) / (chunk_rms + 1e-7)
                has_unvoiced_consonant = (chunk_rms >= 0.0045) and ((hf_rms / (chunk_rms + 1e-7) > 0.42) or (crest > 4.5))

                if voiced_frames > 0 or has_unvoiced_consonant:
                    held = self.HANGOVER_CHUNKS
                    self._speech_hangover = held if voiced_frames > 0 else max(self._speech_hangover, held // 2)
                elif self._speech_hangover > 0 and chunk_rms >= 0.0035:
                    self._speech_hangover -= 1
                else:
                    self._speech_hangover = 0

                is_silence = (chunk_rms < 0.0035) or (
                    voiced_frames == 0 and not has_unvoiced_consonant and self._speech_hangover == 0
                )

                if is_silence:
                    # Keep 16 kHz context updated even during silence transitions
                    self._remember_past(audio_16k)
                    self._prev_env_gain = 0.0
                    quiet = np.zeros(hop, dtype=np.float32)
                    spoken = 0
                    if prev_tail is not None and len(prev_tail) == overlap:
                        quiet[:overlap] = prev_tail * self._fade_out
                        prev_tail = None
                        spoken = overlap
                    # More is waiting to be played than the margin asks for: the conversions stalled (a game loading a
                    # map holds the GPU for a moment), the output ran dry, and everything said since was played that much
                    # later. For good: after one stall of 0.4 s the voice was half a second late for the rest of the
                    # match. A pause in the speech is where it catches up, by being that much shorter.
                    late = self._out_ring.available_read() - self._margin_to_keep() - self._block
                    self._out_ring.write(quiet[: max(spoken, hop - max(late, 0))])
                    continue

                # Humanize F0 (micro-jitter, pitch-range expansion) & apply Schmitt-trigger coarse hysteresis
                t_convert = time.perf_counter()
                nsff0_h, pitch_h = self._humanize_f0_and_coarse(nsff0, chunk_rms)

                synth = self._convert(
                    chunk,
                    audio_16k=audio_16k,
                    pitch=pitch_h,
                    nsff0=nsff0_h,
                    prev_tail=prev_tail,
                )
                if stop.is_set():
                    break

                # Apply post-vocoder bio-acoustics (sibilant/plosive bypass, glottal chink air, spectral tilt)
                synth = self._apply_bio_acoustics(synth, chunk, pitch_h, chunk_rms)
                self.convert_ms = (time.perf_counter() - t_convert) * 1000.0
                self._update_preroll(self.convert_ms)
                self._note_hitch(self.convert_ms)
                if self._feed_generation != seen_generation:
                    continue  # this chunk is from before a pause that ended while it was converted: drop it
                if stop.is_set():
                    # a reload stopped this worker while it was still busy (the join gave up after 0.2 s) and a new
                    # worker may already own the rings: a write from here would make the SPSC ring two-producer
                    break

                if not np.isfinite(synth).all():
                    # A model that emits NaN/Inf (fp16 overflow, a broken export) must not reach the callback: one
                    # NaN there poisons the formant filter state and the limiter for the rest of the session. Drop
                    # the chunk to silence, reset the filter states it went through, and record it.
                    self.error_count += 1
                    self._failed_in_a_row += 1
                    self.last_error = "Non-finite model output (NaN/Inf): chunk muted"
                    prev_tail = None
                    self._reset_stream_state()
                    self._out_ring.write(np.zeros(hop, dtype=np.float32))
                    continue

                self._failed_in_a_row = 0
                if len(synth) == total_chunk:
                    ready = np.concatenate([self._join_head(prev_tail, synth[:overlap]), synth[overlap:hop]])
                    prev_tail = synth[hop:total_chunk].copy()
                    self._out_ring.write(ready)
            except Exception as exc:
                if stop.is_set():
                    break
                prev_tail = None
                self.error_count += 1
                self._failed_in_a_row += 1
                self.last_error = f"{type(exc).__name__}: {exc}"

    def _direct_worker_loop(self, stop: threading.Event) -> None:
        """A model that is not RVC: every hop goes through it with the sound before it (its window of 4096 samples), and
        the end of its answer, that same hop, is played. This ran inside the audio callback. With the models in a
        process of their own the callback then waited for that process on every block, and for as long as it hung."""
        hop = self.DIRECT_HOP
        seen_generation = self._feed_generation
        window = ZeroRollMirrorBuffer(self.DIRECT_WINDOW)
        fresh = True  # the next hop does not follow on from the last one played: fade it in

        def behind() -> bool:
            # The output has run dry, and what was said meanwhile waits here: played in full, it would delay everything
            # after it. (While the output still plays from its margin, nothing is lost and all of it is converted.)
            return self._in_ring.available_read() > hop * 4 and not self._out_ring._primed

        while not stop.is_set():
            generation = self._feed_generation
            if generation != seen_generation:  # a pause ended: nothing from before it is converted or played now
                seen_generation = generation
                self._in_ring.skip_to(self._resume_write_pos)
                window = ZeroRollMirrorBuffer(self.DIRECT_WINDOW)
                fresh = True

            avail = self._in_ring.available_read()
            if avail < 0:
                self._in_ring.discard_unread()  # (as in the RVC loop)
                continue
            if avail < hop:
                time.sleep(self.POLL_S)
                continue
            if behind():
                self._in_ring.skip_to_latest(hop * 2)
                fresh = True
                self.fell_behind += 1
                self._skipped_at = (*self._skipped_at[-2:], time.monotonic())

            chunk = self._in_ring.peek_chunk(hop)
            self._in_ring.advance_read(hop)
            try:
                t_convert = time.perf_counter()
                view = window.push_and_get_view(chunk)
                out = self.session.run(None, {self.input_name: view.reshape(1, -1)})[0]
                out = np.asarray(out, dtype=np.float32).ravel()[-hop:]
                if len(out) != hop or not np.isfinite(out).all():
                    raise ValueError("the model returned no usable sound (too short, or NaN/Inf)")
            except Exception as exc:
                if stop.is_set():
                    break
                self.error_count += 1  # (nothing is written: silence, never the raw voice)
                self._failed_in_a_row += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                fresh = True
                continue
            if stop.is_set():
                break  # a new worker may own the rings already
            self._failed_in_a_row = 0
            self.convert_ms = (time.perf_counter() - t_convert) * 1000.0
            self._update_preroll(self.convert_ms)
            if self._feed_generation != seen_generation or behind():
                continue
            if fresh:
                fresh = False
                out = np.concatenate([out[: self.OVERLAP_SAMPLES] * self._fade_in, out[self.OVERLAP_SAMPLES :]])
            self._out_ring.write(out)

    @property
    def hop_samples(self) -> int:
        """How much of the voice the loaded model converts at a time."""
        return self.HOP_SAMPLES if self.is_rvc else self.DIRECT_HOP

    def _skips_often(self) -> bool:
        skipped = self._skipped_at
        return len(skipped) == 3 and time.monotonic() - skipped[0] <= self.GAPS_WITHIN_S

    def too_slow(self) -> str:
        """Why the AI voice has gaps, or "" while it keeps up (or only falls behind now and then: the PC woke from sleep,
        a game loaded a map)."""
        slow, hop_ms = self.convert_ms, self.hop_samples * 1000.0 / self.sr
        if not self.active or slow <= hop_ms or not self._skips_often():
            return ""
        on = "processor" if self.session.get_providers()[0] == "CPUExecutionProvider" else "graphics card"
        return f"Every {hop_ms:.0f} ms of speech takes this PC's {on} {slow:.0f} ms to convert"

    def broken(self) -> str:
        """Why the loaded model does not work any more ("" while it does): its process ended (a crash in the GPU
        driver), or every conversion fails (Windows reset the GPU, or its memory ran out). It stays that way until it
        is loaded again, and the AI voice is silence meanwhile."""
        if not self.active:
            return ""
        host = self._host
        if host is not None and not host.alive:
            return self.last_error or "the AI voice's process ended"
        return self.last_error if self._failed_in_a_row >= self.BROKEN_AFTER else ""

    def _update_preroll(self, convert_ms: float) -> None:
        """Sizes the output's start margin from how long conversions take. The worker writes one hop each time a chunk
        is converted, and the callback reads steadily from the moment it starts: every later hop must be converted by
        the time the reader reaches it, so the margin after the first hop must cover the slowest conversion (the first
        hop is usually a pause, written at once without the model). The output used to wait for two hops instead, a
        fixed 160 ms margin: 340 ms of delay plus the conversion even when the model takes 20 ms on a GPU. A margin
        that turns out short costs one gap, after which the reader runs that much later: the margin then holds, until a
        pause brings it back to _margin_to_keep."""
        self._convert_peak_ms = max(float(convert_ms), self._convert_peak_ms * self.PEAK_DECAY)
        margin = self.PREROLL_FACTOR * self._convert_peak_ms + self.PREROLL_EXTRA_MS
        margin = min(max(margin, self.PREROLL_MIN_MS if self.is_rvc else self.DIRECT_PREROLL_MIN_MS), self.PREROLL_MAX_MS)
        self._out_ring.preroll = int(margin * self.sr / 1000.0)

    def _note_hitch(self, convert_ms: float) -> None:
        if convert_ms <= self.PREROLL_MIN_MS:
            return
        now = time.monotonic()
        at, slowest, again = self._hitch
        if now - at > self.HITCH_HOLD_S:
            slowest, again = 0.0, False
        elif now - at > self.HITCH_APART_S:
            again = True
        self._hitch = (now, max(slowest, convert_ms), again)

    def _margin_to_keep(self) -> int:
        """How much of what is queued a pause leaves (in samples): the pre-roll. More when conversions hitch again and
        again: cut down to the pre-roll after each, every one of them broke a word, where only the first used to. One
        stall in a long while is not worth being late for."""
        at, slowest, again = self._hitch
        if not again or time.monotonic() - at > self.HITCH_HOLD_S:
            return self._out_ring.preroll
        margin = min(slowest + self.PREROLL_EXTRA_MS, self.HITCH_MARGIN_MAX_MS)
        return max(self._out_ring.preroll, int(margin * self.sr / 1000.0))

    def _join_head(self, prev_tail: Optional[np.ndarray], head: np.ndarray) -> np.ndarray:
        """The chunk's first 20 ms crossfaded with the previous chunk's last 20 ms (or faded in when there is none).
        The raised-cosine gains sum to 1, which keeps the level when the two are in phase (voiced speech after the
        splice). Two unrelated signals (breath, an "s", the generator's noise) summed that way dip by 3 dB mid-fade, a
        flutter 6 times a second on every fricative; the gains are scaled for the two pieces' correlation instead
        (as in the pitch shifter's splices), so the expected level stays constant."""
        if prev_tail is None or len(prev_tail) != len(head):
            return head * self._fade_in
        e_tail = float(np.dot(prev_tail, prev_tail))
        e_head = float(np.dot(head, head))
        if min(e_tail, e_head) < 1e-6:  # one side (nearly) silent: no level to keep, a plain fade
            r = 1.0
        else:
            r = float(np.dot(prev_tail, head)) / math.sqrt(e_tail * e_head)
        g_out, g_in = self._fade_out, self._fade_in
        if r >= 0.9:
            return prev_tail * g_out + head * g_in
        # (r is measured on exactly the two pieces summed here; floored at 0, so opposite-phase pieces are not boosted
        # beyond what unrelated ones get, 3 dB mid-fade at most)
        norm = np.sqrt(g_out * g_out + g_in * g_in + (2.0 * max(r, 0.0)) * g_out * g_in)
        return (prev_tail * g_out + head * g_in) / norm

    def _convert(
        self,
        chunk: np.ndarray,
        audio_16k: Optional[np.ndarray] = None,
        pitch: Optional[np.ndarray] = None,
        nsff0: Optional[np.ndarray] = None,
        prev_tail: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Converts one 180 ms chunk at 48 kHz through HuBERT and the RVC generator, returning CHUNK_SAMPLES (8640).
        Both hear some of the past before it (no added latency): the generator 80 ms, HuBERT 640 ms on a GPU. The
        result is joined to the previous chunk by phase-locked WSOLA splicing. (The quicker voice: 100 ms chunks, and
        80 ms more of the past for both.)
        """
        total_chunk = self.CHUNK_SAMPLES
        if audio_16k is None:
            audio_16k = signal.resample_poly(chunk, 1, 3, padtype="line").astype(np.float32)

        use_ctx = len(audio_16k) == self.CHUNK_SAMPLES_16K
        heard_16k = np.concatenate([self._ctx_16k, audio_16k]) if use_ctx else audio_16k
        full_16k = heard_16k[-(self.CTX_SAMPLES_16K + self.CHUNK_SAMPLES_16K) :]  # what the generator gets
        if use_ctx:
            self._remember_past(audio_16k)

        hubert_16k = self._precondition_16k_for_hubert(heard_16k)
        padded_16k = np.pad(hubert_16k, (160, 160), mode="reflect")
        h_inp = padded_16k.reshape(1, 1, -1).astype(self._hubert_dtype, copy=False)

        feats_50hz = self.hubert_session.run(None, {self.hubert_input_name: h_inp})[0]
        if feats_50hz.ndim == 2:
            feats_50hz = feats_50hz[np.newaxis, ...]
        if use_ctx:  # the generator gets the end of the past, as many frames as ever: its cost stays the same
            feats_50hz = feats_50hz[:, -(self.TOTAL_FRAMES_100HZ // 2) :]

        # Smooth 100 Hz feature interpolation (replaces staircase np.repeat)
        feats_100hz = self._interpolate_feats_100hz(feats_50hz)
        total_frames = feats_100hz.shape[1]

        if use_ctx and total_frames == self.TOTAL_FRAMES_100HZ:
            if nsff0 is None or pitch is None:
                nsff0_full, pitch_full = self._extract_f0(
                    full_16k, target_len=total_frames, semitones=self.current_pitch_semitones
                )
            else:
                ctx_f0, ctx_pitch = self._extract_f0(
                    full_16k[: self.CTX_SAMPLES_16K + 320],
                    target_len=self.CTX_FRAMES_100HZ,
                    semitones=self.current_pitch_semitones,
                )
                nsff0_full = np.concatenate([ctx_f0, nsff0], axis=1)
                pitch_full = np.concatenate([ctx_pitch, pitch], axis=1)
        else:
            if nsff0 is None or pitch is None:
                nsff0_full, pitch_full = self._extract_f0(
                    full_16k, target_len=total_frames, semitones=self.current_pitch_semitones
                )
            else:
                nsff0_full, pitch_full = nsff0, pitch

        out = self.session.run(None, self._rvc_feed(feats_100hz, pitch_full, nsff0_full))[0]
        synth_full = np.asarray(out, dtype=np.float32).ravel()

        if use_ctx and total_frames == self.TOTAL_FRAMES_100HZ and len(synth_full) > 0:
            expected_full = int(round(total_chunk * (total_frames / float(self.CHUNK_FRAMES_100HZ))))
            return self._phase_locked_splice(self._to_engine_rate(synth_full, expected_full), prev_tail)
        return self._to_engine_rate(synth_full, total_chunk)

    @staticmethod
    def _to_engine_rate(synth: np.ndarray, length: int) -> np.ndarray:
        """
        The generator's output as ``length`` samples at 48 kHz. RVC voices are trained at 32, 40 (most of them) or 48 kHz.
        Straight lines between the samples of a 40 kHz voice dulled it (3.5 dB down at 15 kHz) and mirrored its
        treble back above it: an "s" at 10 kHz came with a second one at 18 kHz, 18 dB under it (13 dB for 32 kHz
        voices). A proper (polyphase) filter does neither, in 0.25 ms.
        """
        n = len(synth)
        if n == length or n == 0:
            return synth
        measured = n * 48000.0 / length
        rate = min(RVC_OUTPUT_RATES, key=lambda r: abs(r - measured))
        if abs(rate - measured) > 0.01 * rate:  # not a rate voices have: stretched to fit, as well as lines can
            return np.interp(np.linspace(0, n, length, endpoint=False), np.arange(n), synth).astype(np.float32)
        divisor = math.gcd(48000, rate)
        out = signal.resample_poly(synth, 48000 // divisor, rate // divisor, padtype="line").astype(np.float32)
        if len(out) < length:  # a frame the generator left a few samples short
            out = np.concatenate([out, np.full(length - len(out), out[-1], dtype=np.float32)])
        return out[:length]

    def _rvc_feed(self, feats: np.ndarray, pitch: np.ndarray, nsff0: np.ndarray) -> Dict[str, np.ndarray]:
        frames = feats.shape[1]
        feed: Dict[str, np.ndarray] = {}
        for name, kind, dtype, channels in self._rvc_inputs:
            if kind == "feats":
                value = feats
            elif kind == "length":
                value = np.array([frames])
            elif kind == "coarse":
                value = pitch
            elif kind == "f0":
                value = nsff0
            elif kind == "speaker":
                value = np.array([0])
            else:
                # Persistent shifting flow noise: overlapping frames share identical noise realization
                hop_frames = self.HOP_SAMPLES // 480  # at 100 Hz
                if self._rnd_cache is None or self._rnd_cache.shape != (1, channels, frames):
                    self._rnd_cache = self._rng.standard_normal((1, channels, frames)).astype(np.float32)
                elif frames > hop_frames:
                    keep = frames - hop_frames
                    self._rnd_cache[:, :, :keep] = self._rnd_cache[:, :, hop_frames:]
                    self._rnd_cache[:, :, keep:] = self._rng.standard_normal((1, channels, hop_frames)).astype(np.float32)
                else:
                    self._rnd_cache = self._rng.standard_normal((1, channels, frames)).astype(np.float32)
                value = self._rnd_cache
            feed[name] = np.asarray(value).astype(dtype, copy=False)
        return feed

    def _plan_rvc_inputs(self, inputs) -> Optional[str]:
        """Reads what the generator wants; returns why it cannot be fed, or None."""
        plan = []
        for inp in inputs:
            kind = RVC_INPUT_KINDS.get(inp.name.lower())
            if kind is None:
                return f"The voice model has an input V-COMMS does not know how to fill: '{inp.name}'."
            channels = 192
            shape = getattr(inp, "shape", None) or []
            if kind == "noise" and len(shape) >= 2 and isinstance(shape[1], int) and shape[1] > 0:
                channels = shape[1]
            plan.append((inp.name, kind, _ORT_DTYPES.get(getattr(inp, "type", ""), np.float32), channels))
        if not any(kind == "feats" for _name, kind, _dtype, _channels in plan):
            return "The voice model has no HuBERT feature input (phone or feats)."
        self._rvc_inputs = plan
        return None

    @staticmethod
    def _session_threads() -> int:
        """As many threads as the cores this process may use (it keeps to four efficiency cores where there are any), at
        most 6: the others stay with the game."""
        return min(6, max(2, allowed_cpu_count()))

    @property
    def hosted(self) -> bool:
        """The loaded model runs in a process of its own (see ai_host), so another one can load beside it."""
        return self._host is not None

    def _open_session(self, model_path: str, fixed: Optional[Dict[str, int]] = None):
        """Loads one model file: in this streamer's AI process, or in this process when that one cannot be started (an
        antivirus blocking it). There the voice stops while it loads, and a second model must never load beside a
        playing one (see ai_host and AudioEngineManager.load_ai_model)."""
        if self._host is None and self.session is None:
            try:
                self._host = ai_host.AIHost()
            except ai_host.HostUnavailable as exc:
                applog.get_logger().warning("The AI voice runs inside V-COMMS itself: %s", exc)
        if self._host is not None:
            return self._host.open(model_path, self._session_threads(), fixed)
        return ai_host.open_session(_load_onnxruntime(), model_path, self._session_threads(), fixed)

    @staticmethod
    def _format_provider(raw_prov: str) -> str:
        cleaned = raw_prov.replace("ExecutionProvider", "")
        if cleaned == "Dml":
            return "GPU (DirectML)"  # (any DirectX 12 card: it said RTX on a Radeon too)
        elif cleaned in ("CUDA", "Tensorrt"):
            return f"GPU ({cleaned})"
        elif cleaned == "CPU":
            return "CPU"
        return cleaned

    def load_model(self, model_path: str) -> Tuple[bool, str]:
        if not ONNX_AVAILABLE:
            return False, "onnxruntime is not installed."
        if not os.path.isfile(model_path):
            return False, "Model file not found."
        self.unload()
        # errors belong to the model that made them: a fresh load must not report the previous model's failures
        self.error_count = 0
        self._failed_in_a_row = 0
        self.last_error = ""
        self.quick_fits = False  # found out below
        self._size_chunks()
        try:
            self.session = self._open_session(model_path)
            inputs = self.session.get_inputs()
            input_names = [inp.name.lower() for inp in inputs]

            # Detect whether this is an RVC Synthesizer (phone, pitch, nsff0, sid)
            is_rvc = any(name in RVC_INPUT_KINDS and name != "sid" for name in input_names) or len(inputs) > 2
            if is_rvc:
                self.is_rvc = True
                problem = self._plan_rvc_inputs(inputs)
                if problem:
                    self.unload()
                    return False, problem
                if self.sr != self.RVC_SAMPLE_RATE:
                    # Every size in the RVC pipeline is a count of 48 kHz samples and its input is decimated 3:1 to
                    # HuBERT's 16 kHz. At another rate (only a hand-edited profile sets one) HuBERT and the pitch tracker
                    # heard the voice time-stretched (8% at 44.1 kHz) and the AI voice came out at the wrong pitch and
                    # speed, with nothing saying why. Refused with the reason instead.
                    self.unload()
                    return False, (
                        f"The AI voice needs the audio engine at 48 kHz, and it is set to {self.sr} Hz. "
                        "Set \"sample_rate\" back to 48000 in the profile."
                    )
                hubert_path = find_hubert(model_path)
                if not hubert_path:
                    self.unload()  # do not keep the generator (hundreds of MB) resident while the download is offered
                    return False, "NEED_HUBERT:RVC model detected! HuBERT base model (vec-768-layer-12.onnx) is required."

                on_gpu = self.session.get_providers()[0] != "CPUExecutionProvider"
                self._long_past = on_gpu and not ONNXVoiceStreamer._slow_gpu
                self._size_chunks()
                past = len(self._ctx_16k)
                self.hubert_session = self._open_session(
                    hubert_path, {self.HUBERT_LENGTH_NAME: past + self.CHUNK_SAMPLES_16K + 320}
                )
                h_inps = self.hubert_session.get_inputs()
                self.hubert_input_name = h_inps[0].name if h_inps else "source"
                self._hubert_dtype = _ORT_DTYPES.get(getattr(h_inps[0], "type", ""), np.float32) if h_inps else np.float32

                # One silent chunk through the exact streaming path: compiles the GPU/CPU kernels for the streaming
                # shape before the first word, and a model that cannot run is reported now instead of going quiet.
                try:
                    self._convert(np.zeros(self.CHUNK_SAMPLES, dtype=np.float32))
                    # and once more, timed (the first run includes compiling the kernels): it sizes the output margin
                    test_ms = float("inf")
                    enough = self.QUICK_CONVERT_MS if on_gpu else self.SLOW_CONVERT_MS
                    for _ in range(3):  # (the best of a few when it looks slow: a game may be loading a map right now)
                        t_test = time.perf_counter()
                        self._convert(np.zeros(self.CHUNK_SAMPLES, dtype=np.float32))
                        test_ms = min(test_ms, (time.perf_counter() - t_test) * 1000.0)
                        if test_ms <= enough:
                            break
                    if test_ms > self.SLOW_CONVERT_MS and past > self.CTX_SAMPLES_16K:
                        # (loaded again from scratch: DirectML crashes when the newer of two sessions is let go)
                        ONNXVoiceStreamer._slow_gpu = True
                        inputs = h_inps = None  # (these keep a session of this process alive)
                        return self.load_model(model_path)
                    self._convert_peak_ms = 0.0
                    self._update_preroll(test_ms)
                    self.quick_fits = self._quick_enough()
                except Exception as exc:
                    self.unload()
                    return False, f"The voice model could not run a test chunk ({type(exc).__name__}: {exc})."

                self._reset_stream_state()
                # The rings are reset (by _start_worker) before the callback is let in. Reset while it ran, a read in
                # progress stored its old cursor back over the reset one: the output ring then looked emptier than
                # empty, and the AI voice stayed silent for as long as the stream had run before the switch.
                self._start_worker()
                self._expect_quick_answers()
                if self._host is not None:
                    self._host.loaded()
                self.active = True
                self.loaded_path = model_path
                self.load_message = f"RVC Loaded on {self.runs_on()}"
                return True, self.load_message
            else:
                self.is_rvc = False
                self.input_name = inputs[0].name
                problem = self._check_direct_model()
                if problem:
                    self.unload()
                    return False, problem
                self._update_preroll(0.0)
                self._start_worker()  # (before the callback is let in, as above)
                self._expect_quick_answers()
                self.active = True
                self.loaded_path = model_path
                self.load_message = f"Direct Model Loaded on {self.runs_on()}"
                return True, self.load_message
        except Exception as exc:
            # e.g. HuBERT fails to open after the generator did: leave nothing half loaded (is_rvc set, a session
            # held, the old worker's rings) that a status read or the next load would trip over
            self.unload()
            return False, str(exc)

    def runs_on(self) -> str:
        """What the loaded model runs on, e.g. "GPU (DirectML)" or "CPU" ("" when none is loaded)."""
        session = self.session
        return self._format_provider(session.get_providers()[0]) if session is not None else ""

    def _expect_quick_answers(self) -> None:
        """The model has run (its shaders are compiled): from now on a conversion that takes seconds is a GPU that hangs."""
        for session in (self.session, self.hubert_session):
            if isinstance(session, ai_host.RemoteSession):
                session.timeout = ai_host.LIVE_TIMEOUT_S

    def _check_direct_model(self) -> Optional[str]:
        """A model that is not RVC runs on the newest 4096 samples (see _direct_worker_loop). One silent window goes
        through it the same way before it is accepted: any ONNX file with one or two inputs (HuBERT itself, picked by mistake as
        the voice) loaded as "Direct Model Loaded", then failed on every block, and the AI voice stayed silent with
        the success message on screen; a model that returns something other than one waveform (features) would
        have played numbers as sound. Returns why it cannot be used, or None."""
        window = np.zeros((1, self.DIRECT_WINDOW), dtype=np.float32)
        try:
            out = np.asarray(self.session.run(None, {self.input_name: window})[0])
        except Exception as exc:
            return (
                "This is not a voice model V-COMMS can run: a test block through it failed "
                f"({type(exc).__name__}: {exc}). Pick an RVC voice model (.onnx)."
            )
        if (
            not np.issubdtype(out.dtype, np.floating)
            or out.size < MAX_BLOCK_SIZE
            or out.size != out.shape[-1]
            or not np.isfinite(out).all()
        ):
            return (
                f"This is not a voice model V-COMMS can run: it returns {out.dtype} {tuple(out.shape)}, not one "
                "waveform. Pick an RVC voice model (.onnx)."
            )
        return None

    def delay_ms(self) -> float:
        """How far the AI voice runs behind the mic. A chunk is converted once all of it has arrived (180 ms, or 100 with
        the quicker voice), and the output starts the pre-roll after the first hop is queued, so the first sample of each hop comes out
        (CHUNK + pre-roll) / rate later (240 ms at 48 kHz with a fast model: 60 ms of pre-roll), plus the conversion
        itself. A model that is not RVC converts 21 ms at a time instead (about 45 ms with a fast one)."""
        if not self.active:
            return 0.0
        chunk = self.CHUNK_SAMPLES if self.is_rvc else self.DIRECT_HOP
        return (chunk + self._out_ring.preroll) * 1000.0 / self.sr + self.convert_ms

    def restart_stream(self) -> str:
        """The loaded model goes on in a new audio stream (the engine restarted): the rings and the stream state start
        fresh and the worker is restarted, as after a load, without loading anything. Only while no callback feeds
        this streamer. Returns what the load of the model said."""
        if self.active:
            self._start_worker()
        return self.load_message

    def unload(self) -> None:
        """Forgets the model (and frees its memory). Stops the background worker thread."""
        self.active = False
        self.fell_behind = 0
        self._skipped_at = ()
        self.convert_ms = 0.0
        self._convert_peak_ms = 0.0
        self._hitch = (0.0, 0.0, False)
        self._stop_worker()
        self.loaded_path = ""
        self.load_message = ""
        self.session = None
        self.hubert_session = None
        host, self._host = self._host, None
        if host is not None:
            host.close()
        self.is_rvc = False
        self.input_name = ""
        self._rvc_inputs = []
        self._in_ring.reset()
        self._out_ring.reset()

    def _extract_f0(
        self,
        audio_16k: np.ndarray,
        target_len: Optional[int] = None,
        semitones: float = 0.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pitch per RVC frame with YIN (de Cheveigne & Kawahara, 2002), all frames at once:
          d(t)  = sum_j (x_j - x_{j+t})^2 = e0 + e_t - 2 r(t)   (r through one FFT product per frame)
          d'(t) = d(t) * t / sum_{k<=t} d(k)                     (cumulative mean normalisation)
        The period is the first dip of d' below YIN_THRESHOLD, followed down to its bottom and refined by a parabola.
        A plain autocorrelation peak cannot be used: it favours the shortest lags, so a voice whose energy sits in
        its fundamental (a low male voice, a hum) reads as 1.1 kHz.
        """
        sr = 16000
        if target_len is None:
            target_len = max(1, len(audio_16k) // 320)
        min_lag = int(sr / self.F0_MAX_HZ)   # 14
        max_lag = int(sr / self.F0_MIN_HZ)   # 320
        win = max_lag * 2                    # 640-sample integration window: two periods of the lowest pitch
        span = win + max_lag + 1             # samples one frame needs
        nfft = 1 << int(np.ceil(np.log2(span)))  # 1024: j + t < nfft for every term, so the FFT product never wraps

        x = np.asarray(audio_16k, dtype=np.float32)
        hop = len(x) / float(target_len)
        # Frame i is centred on i * hop. At the chunk edges the window slides inward instead of reading padding: a
        # reflected (time-reversed) waveform is not periodic, so padded edge frames read as unvoiced, and the edge
        # frames are exactly the 20 ms the overlap-add crossfade blends with the neighbouring chunks.
        starts = np.rint(np.arange(target_len) * hop - win / 2).astype(np.intp)
        if len(x) < span:
            x = np.pad(x, (0, span - len(x)))
        np.clip(starts, 0, len(x) - span, out=starts)
        frames = np.lib.stride_tricks.sliding_window_view(x, span)[starts]

        spec = np.fft.rfft(frames, nfft, axis=1)
        spec_head = np.fft.rfft(frames[:, :win], nfft, axis=1)
        r = np.fft.irfft(np.conj(spec_head) * spec, nfft, axis=1)[:, : max_lag + 1]
        energy = np.zeros((target_len, span + 1), dtype=np.float64)
        np.cumsum(frames * frames, axis=1, out=energy[:, 1:])
        e0 = energy[:, win] - energy[:, 0]
        e_t = energy[:, win : win + max_lag + 1] - energy[:, : max_lag + 1]
        diff = np.maximum(e0[:, None] + e_t - 2.0 * r, 0.0)
        diff[:, 0] = 0.0
        running = np.cumsum(diff[:, 1:], axis=1)
        cmnd = np.ones_like(diff)
        np.divide(diff[:, 1:] * np.arange(1, max_lag + 1), running, out=cmnd[:, 1:], where=running > 1e-12)

        candidates = cmnd[:, min_lag:max_lag]
        below = candidates < self.YIN_THRESHOLD
        has_dip = below.any(axis=1)
        first = np.argmax(below, axis=1)
        bottom = np.empty_like(below)  # True where the curve stops falling
        np.greater_equal(candidates[:, 1:], candidates[:, :-1], out=bottom[:, :-1])
        bottom[:, -1] = True
        bottom &= np.arange(max_lag - min_lag) >= first[:, None]
        k = np.where(has_dip, np.argmax(bottom, axis=1), np.argmin(candidates, axis=1))
        rows = np.arange(target_len)
        voiced = (e0 > 1e-4) & (has_dip | (candidates[rows, k] < self.YIN_LOOSE_THRESHOLD))

        lag_i = min_lag + k  # always 1 <= lag_i < max_lag, so both neighbours exist
        left, mid, right = cmnd[rows, lag_i - 1], cmnd[rows, lag_i], cmnd[rows, lag_i + 1]
        curve = left - 2.0 * mid + right
        safe = np.abs(curve) > 1e-12
        shift = np.where(safe, 0.5 * (left - right) / np.where(safe, curve, 1.0), 0.0)
        lag = lag_i + np.clip(shift, -1.0, 1.0)
        f0 = np.where(voiced, sr / lag, 0.0).astype(np.float32)

        # 3-tap median filtering removes octave-jump glitches and pitch flicker
        if target_len >= 3:
            f0 = signal.medfilt(f0, kernel_size=3).astype(np.float32)

        if abs(semitones) > 0.05:
            f0 *= 2.0 ** (semitones / 12.0)

        # nsff0: continuous f0 in Hz
        nsff0 = f0.reshape(1, -1).astype(np.float32)
        # pitch: coarse quantized mel bins (1..255)
        f0_mel = 1127.0 * np.log(1.0 + np.maximum(0.0, f0) / 700.0)
        f0_mel[f0 <= 0] = 0.0
        f0_mel_min = 1127.0 * np.log(1.0 + 50.0 / 700.0)
        f0_mel_max = 1127.0 * np.log(1.0 + 1100.0 / 700.0)
        f0_coarse = (f0_mel - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
        f0_coarse[f0 <= 0] = 1.0
        pitch = np.clip(np.round(f0_coarse), 1, 255).astype(np.int64).reshape(1, -1)
        return nsff0, pitch

    def process_into(self, x: np.ndarray) -> None:
        if not self.active or self.session is None:
            return
        # The model runs on the worker thread, whatever kind it is: wait-free SPSC ring buffers to it and back
        # 0. The callback stopped feeding us for a while (mic muted, bypass, AI voice switched off): whatever is still
        #    queued for output is speech from before that pause. Drop it instead of playing it on resume.
        now = time.perf_counter()
        if now - self._last_feed_t > self.STALE_OUTPUT_S or self._resized:
            self._resized = False
            self._out_ring.discard_unread()
            self._resume_write_pos = self._in_ring._write_pos  # first, then the generation the worker watches
            self._feed_generation += 1
        self._last_feed_t = now
        self._block = len(x)

        # 1. Enqueue incoming microphone audio to the neural inference queue
        self._in_ring.write(x)

        # 2. Dequeue synthesized neural audio into x.
        # If the output buffer is empty or priming, read_into fills x with silence (0.0),
        # ensuring the user's raw microphone voice NEVER leaks into the output.
        self._out_ring.read_into(x)

# ============================================================================
# 3. WAIT-FREE REAL-TIME DSP PIPELINE
# ============================================================================

# Filter designs shared by every DSP chain. The ones the built-in presets need are pinned at start-up (see
# prewarm_filter_designs); designs made while a slider is dragged go into a small least-recently-used cache. (Emptying
# it whole when full could throw away the band design a snapshot had just stored, in favour of its formant design.)
_PINNED_DESIGNS: Dict[tuple, np.ndarray] = {}
_SWEEP_DESIGNS: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
_SWEEP_DESIGN_LIMIT = 64


def biquad_peaking_eq(f0: float, q: float, gain_db: float, sr: int = 48000) -> np.ndarray:
    """Audio EQ Cookbook parametric peaking biquad (returns a 6-element SOS row: [b0, b1, b2, a0, a1, a2])."""
    A = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0 / float(sr)
    alpha = np.sin(w0) / (2.0 * q)
    b0 = 1.0 + alpha * A
    b1 = -2.0 * np.cos(w0)
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * np.cos(w0)
    a2 = 1.0 - alpha / A
    b = np.array([b0, b1, b2], dtype=np.float32) / a0
    a = np.array([a0, a1, a2], dtype=np.float32) / a0
    return signal.tf2sos(b, a)[0].astype(np.float32)


# The spectrum of speech over a long time, in dB per third of an octave (Byrne et al. 1994, men and women in 12 languages)
_SPEECH_HZ = 1000.0 * 10.0 ** (np.arange(-12, 13) / 10.0)  # 63 Hz ... 16 kHz
_SPEECH_DB = np.array([
    38.6, 43.5, 54.4, 57.7, 56.8, 60.2, 60.3, 59.0, 62.1, 62.1, 60.5, 56.8, 53.7, 53.0, 52.0, 48.7, 48.1, 46.8, 45.6, 44.5,
    44.3, 43.7, 43.4, 41.3, 40.7,
])


def speech_left_by(hpf_hz: float, lpf_hz: float) -> float:
    """How much of speech's level is left between these cutoffs (1.0: all of it), for the noise gate, which looks at the
    voice after the preset's band filter. Radio's band (420 to 2900 Hz) takes 4 dB of it away (up to 9, by the voice), so
    the same threshold was that much stricter there: on a microphone at -46 dBFS, whose words the other presets let through
    whole, Radio cut 17 to 50% of the speech away. A room's noise loses about as much to the filter. Never below -12 dB."""
    power = 10.0 ** (_SPEECH_DB / 10.0)
    kept = power / (1.0 + (hpf_hz / _SPEECH_HZ) ** 4) / (1.0 + (_SPEECH_HZ / lpf_hz) ** 4)  # both of 2nd order
    return min(1.0, max(math.sqrt(float(kept.sum() / power.sum())), 0.25))


class RealTimeDSPChain:
    """
    Lock-Free Real-Time Audio Pipeline.
    - All filter states (`zi`) are native float32.
    - Uses direct compiled Cython `_sosfilt` and fused SOS passes for 10x-40x lower latency on E-cores.
    - Parameter updates use atomic RCU snapshot swapping (`self._snapshot`).
    - All vector operations use pre-allocated scratch buffers for O(1) memory complexity.
    """

    # ~85 ms of input at 48 kHz: a new band filter run over this from rest has settled (its slowest pole, the 20 Hz
    # high-pass, decays by e^-7 over it), so it starts in the state it would have had if it had been running all along
    BAND_HISTORY = 4096
    HF_HISTORY = 8192  # > the pitch shifter's longest delay (~2000) + the largest block (2048)
    LIMIT_CEILING = 0.891  # -1.0 dBFS: the output never goes past it
    LIMIT_KNEE = 0.5       # -6 dBFS: below it the output stage is exactly linear
    # A voice louder than this is turned down before it gets there, at once, and comes back up after a while
    RIDE_PEAK = 0.8
    RIDE_HOLD_S = 0.05
    RIDE_RELEASE_S = 0.2
    # The gate opens at the preset's threshold and only closes once the level has stayed GATE_HYSTERESIS below it for
    # GATE_HOLD_S. With one threshold and no hold, a level hovering at it (a word's tail, a fan or a hum near the
    # threshold) flipped the gate open and shut block by block: the fast attack pumped the gain up a little each time
    # it opened, a 4% flutter at the block rate, and the short closures inside words (the silence before a "t" or a
    # "k") started the release just before the burst.
    GATE_HYSTERESIS = 0.708  # -3 dB
    GATE_HOLD_S = 0.03

    def __init__(self, sample_rate: int = 48000):
        self.sr = sample_rate
        self.human_shifter = CubicPeriodLockedPitchShifter(sample_rate)
        self.formant_engine = PsychoacousticFormantAndGlottalEngine(sample_rate)
        self.reverb = VectorizedDarkReverb(sample_rate)
        self.onnx_streamer = ONNXVoiceStreamer(sample_rate)

        # Persistent filter states for compiled C _sosfilt (2 sections per filter)
        self.ring_phase: float = 0.0
        self.gate_env: float = 0.0
        self._gate_open = False
        self._gate_hold_s = 0.0  # time left before an open gate may close
        self.level_at_gate = 0.0  # what it was judged by: the last block's rms, after the band filter
        self.boost = 1.0  # a quiet microphone's voice is turned up by this right after the gate, which hears it as it is
        self._gate_gain = 0.0  # gate and boost at the end of the last block
        self._gate_attack_len = max(1, int(0.001 * sample_rate))  # samples the gain takes to rise when it opens
        self.slow_rms: float = 0.01
        self._applied_out_gain: float = 1.0    # output gain the last block ended on
        self._drive_gain_applied: float = 0.0  # drive gain / norm the last block used (gain 0.0 = drive off)
        self._drive_norm_applied: float = 1.0
        self._drive_scratch = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._ring_mix_applied: float = 0.0    # ring-mod mix the last block ended on
        self._ring_hz: float = 50.0            # its carrier (kept while the effect fades out)
        self._prev_restore: float = 0.0        # last block's consonant restore amount (ramped from)
        self._onnx_applied: Optional[bool] = None  # the path (AI voice or preset effects) the last block ran
        self._path_fade_in = False                 # the last block faded its path out: fade the next one in
        self.band_zi = np.zeros((1, 2, 2), dtype=np.float32)
        self.formant_zi = np.zeros((1, 2, 2), dtype=np.float32)
        # The band filter's recent input, so a new cutoff (preset, slider) can start from the state it would have had
        # if it had been running all along, then crossfade from the old filter over one block (see _switch_band)
        self._band_hist = np.zeros(self.BAND_HISTORY, dtype=np.float32)
        self._band_hist_pos: int = 0
        self._band_warm_2d = np.zeros((1, self.BAND_HISTORY), dtype=np.float32)
        self._band_old_2d = np.zeros((1, MAX_BLOCK_SIZE), dtype=np.float32)
        self._band_sos_applied: Optional[np.ndarray] = None  # the design band_zi belongs to (None: nothing run yet)
        # The same for the AI voice's formant EQ (its input is the converted voice): a slider move or the EQ switching
        # on or off crossfades the old and the new filtering instead of stepping between them (see _switch_ai_eq)
        self._ai_eq_hist = np.zeros(self.BAND_HISTORY, dtype=np.float32)
        self._ai_eq_hist_pos: int = 0
        self._ai_eq_warm_2d = np.zeros((1, self.BAND_HISTORY), dtype=np.float32)
        self._ai_eq_old_2d = np.zeros((1, MAX_BLOCK_SIZE), dtype=np.float32)
        self._ai_eq_applied: Optional[np.ndarray] = None  # the EQ design formant_zi belongs to (None: EQ off)
        self._ai_eq_live = False  # the AI voice (and so its EQ history) ran since it was last left
        # Another AI model loaded while the AI voice plays: set by the thread that loaded it, taken by the callback at
        # the end of a block of the current model, which fades out over that block (see switch_ai_streamer)
        self._next_streamer: Optional["ONNXVoiceStreamer"] = None

        nyq = 0.5 * sample_rate
        sib_cut = min(0.90, max(0.05, 4200.0 / nyq))
        self.sib_sos = signal.butter(2, sib_cut, btype="highpass", output="sos").astype(np.float32)
        self.sib_zi = np.zeros((1, 1, 2), dtype=np.float32)
        # the same band of the processed voice, the part of it the consonant restore crossfades away from
        self.duck_zi = np.zeros((1, 1, 2), dtype=np.float32)
        self._duck_2d = np.zeros((1, MAX_BLOCK_SIZE), dtype=np.float32)

        # Pre-allocated scratch buffers for audio callback
        self._work_2d = np.zeros((1, MAX_BLOCK_SIZE), dtype=np.float32)
        self._sib_buf = np.zeros((1, MAX_BLOCK_SIZE), dtype=np.float32)
        # The consonant band's recent history, so its restore can be read out as late as the pitch shifter's voice
        self._hf_hist = np.zeros(self.HF_HISTORY, dtype=np.float32)
        self._hf_hist_pos: int = 0
        self._hf_aligned = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        # How much of the band to restore, sample by sample at the same positions, and how late both are read
        self._restore_hist = np.zeros(self.HF_HISTORY, dtype=np.float32)
        self._restore_ramp = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._quick_steps = np.minimum(self._gate_attack_len, np.arange(1, MAX_BLOCK_SIZE + 1)).astype(np.float32)
        self._restore_delay: int = 0
        self._restore_quiet: int = self.HF_HISTORY  # samples recorded since the last one to restore
        self._restore_fade_in = False
        self._scratch_a = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._scratch_b = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._time_steps = np.arange(MAX_BLOCK_SIZE, dtype=np.float32) / float(sample_rate)
        self._ramp_steps = np.arange(1, MAX_BLOCK_SIZE + 1, dtype=np.float32)  # 1..n: per-sample gain ramps
        # A noise nobody can hear (-300 dBFS), added to what goes into the filters. In silence (the mic muted, the gate
        # shut) their feedback shrinks into denormal numbers, which the CPU computes many times slower, and rounding
        # keeps it there: a player who said nothing cost five times as much as one who talked, for as long as it lasted
        # (Omen on an efficiency core: 0.42 ms per block speaking, 2.1 ms after 12 s of silence; now 0.28).
        self._hush = (1e-15 * np.random.default_rng(1).standard_normal(MAX_BLOCK_SIZE)).astype(np.float32)
        self._limit_scratch = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._ride: float = 1.0        # the gain ride the last block ended on (1.0: not turned down)
        self._ride_hold_s: float = 0.0

        # Atomic RCU snapshot pointer
        self._snapshot: DSPImmutableSnapshot = self._compile_snapshot(VoiceParameters())

    def _cached_design(
        self, key: tuple, build: Callable[[], np.ndarray], pin: bool = False
    ) -> np.ndarray:
        """
        Designing a filter with scipy costs several milliseconds, and holds the GIL the whole time.
        Reuse earlier results so a control that does not touch a filter never redesigns it while running.
        """
        key = (self.sr,) + key
        sos = _PINNED_DESIGNS.get(key)
        if sos is None:
            sos = _SWEEP_DESIGNS.get(key)
            if sos is not None:
                if pin:
                    _PINNED_DESIGNS[key] = sos
                else:
                    _SWEEP_DESIGNS.move_to_end(key)  # just used: the last to go
        if sos is None:
            sos = build()
            if pin:
                _PINNED_DESIGNS[key] = sos
            else:
                _SWEEP_DESIGNS[key] = sos
                while len(_SWEEP_DESIGNS) > _SWEEP_DESIGN_LIMIT:
                    _SWEEP_DESIGNS.popitem(last=False)  # the least recently used design goes
        return sos

    def _compile_snapshot(self, params: VoiceParameters, pin: bool = False) -> DSPImmutableSnapshot:
        """Runs on the UI thread to pre-calculate all float32 SOS matrices and scalar gains."""
        nyq = 0.5 * self.sr
        hpf_norm = float(np.clip(params.hpf_cutoff_hz / nyq, 0.001, 0.95))
        lpf_norm = float(np.clip(params.lpf_cutoff_hz / nyq, 0.01, 0.98))

        # Fused Bandpass (HPF Rumble + LPF High-Cut) into a single 2-section SOS matrix
        band_sos = self._cached_design(
            ("band", hpf_norm, lpf_norm),
            lambda: np.asarray(
                np.vstack([
                    signal.butter(2, hpf_norm, btype="highpass", output="sos"),
                    signal.butter(2, lpf_norm, btype="lowpass", output="sos"),
                ]),
                dtype=np.float32,
            ),
            pin,
        )

        shift_factor = 2.0 ** (params.formant_semitones / 12.0)
        f1_target = float(np.clip(550.0 * shift_factor, 200.0, 1400.0))
        f2_target = float(np.clip(1650.0 * shift_factor, 700.0, 3800.0))

        # Formant Peaking Biquad EQ (smooth vocal tract resonance without destructive cancellation)
        def design_formant() -> np.ndarray:
            gain1 = float(np.clip(params.formant_semitones * 0.8, -4.5, 4.5))
            gain2 = float(np.clip(params.formant_semitones * 0.7, -4.0, 4.0))
            s1 = biquad_peaking_eq(f1_target, 1.3, gain1, self.sr)
            s2 = biquad_peaking_eq(f2_target, 1.5, gain2, self.sr)
            return np.asarray(np.vstack([s1, s2]), dtype=np.float32)

        formant_sos = self._cached_design(
            ("formant_peaking", f1_target, f2_target, params.formant_semitones),
            design_formant,
            pin,
        )

        # (cut to a narrow band the voice is quieter, and has to reach that much less to be the same voice)
        thresh_lin = float(10.0 ** (params.gate_threshold_db / 20.0)) * speech_left_by(
            hpf_norm * nyq, lpf_norm * nyq)
        drive_gain = float(10.0 ** (params.drive_db / 20.0))
        dg_c = min(max(drive_gain, 1.0), 3.0)
        pade_at_drive = dg_c * (27.0 + dg_c * dg_c) / (27.0 + 9.0 * dg_c * dg_c)
        drive_norm = float(1.0 / max(pade_at_drive, 1e-6))
        out_gain = float(10.0 ** (params.output_gain_db / 20.0))

        has_formant = bool(abs(params.formant_semitones) >= 0.1)

        return DSPImmutableSnapshot(
            params=VoiceParameters(**asdict(params)),
            band_sos=band_sos,
            formant_sos=formant_sos,
            thresh_lin=thresh_lin,
            drive_gain=drive_gain,
            drive_norm=drive_norm,
            out_gain=out_gain,
            has_formant=has_formant,
        )

    def update_parameters(self, new_params: VoiceParameters) -> None:
        """Wait-free atomic pointer swap from UI thread."""
        self._snapshot = self._compile_snapshot(new_params)

    def prepare_parameters(self, params: VoiceParameters) -> None:
        """Designs and keeps the filters these parameters need without applying them."""
        self._compile_snapshot(params, pin=True)

    @staticmethod
    def _blend_band(x: np.ndarray, src: np.ndarray, b: np.ndarray, duck: float, x_band: np.ndarray, scratch: np.ndarray) -> None:
        """In place: x = x - duck * b * x_band + src * b: ``src`` crossfaded in over ``x_band``, the same band of x, by
        the amounts ``b`` (used up), and the rest of x left alone. No allocation."""
        np.multiply(src, b, out=scratch)
        np.add(x, scratch, out=x)
        np.multiply(b, -duck, out=b)
        np.multiply(b, x_band, out=b)
        np.add(x, b, out=x)

    def _note_restore(self, amount: float, n: int) -> None:
        """Records how much of the consonant band just recorded is to be restored: up from the last block's amount within
        1 ms (the edge of a burst), down across the block."""
        prev, ramp = self._prev_restore, self._restore_ramp[:n]
        if amount > 0.01 or prev > 0.01:
            self._restore_quiet = 0
        else:
            self._restore_quiet = min(self._restore_quiet + n, self.HF_HISTORY)
            amount = prev = 0.0
        if amount > prev:
            np.multiply(self._quick_steps[:n], (amount - prev) / float(self._quick_steps[n - 1]), out=ramp)
        else:
            np.multiply(self._ramp_steps[:n], (amount - prev) / n, out=ramp)
        np.add(ramp, prev, out=ramp)
        self._history_append(self._restore_hist, (self._hf_hist_pos - n) & (self.HF_HISTORY - 1), ramp)
        self._prev_restore = amount

    def _restore_consonants(self, x: np.ndarray, x_band: np.ndarray, semitones: float, scratch: np.ndarray) -> None:
        """Mixes the recorded band, by the recorded amounts, into the pitched voice, as late as the shifter plays it.

        Both are read at one delay, which stays put for as long as there is something to restore. The band used to be
        read at each block's own delay (it moves by 55-150 samples per block, and by hundreds at a splice): a cut in it
        at every block edge, a faint crackle below 3.5 kHz under every "s". And the amount was the one of the block
        coming in, not of the one coming out ~20 ms later: by the time a burst was played its restore was over."""
        n = len(x)
        shifter = self.human_shifter
        if abs(semitones) >= 0.05:
            late = max(int(shifter.delay_at_the_next_attack(semitones, n)), 1)
        else:
            late = 0  # nothing shifted: the voice is not delayed
        if self._restore_quiet >= max(late, self._restore_delay) + n:  # nothing to restore, whichever delay is used
            self._restore_delay = late
            self._restore_fade_in = False
            return
        amounts = self._restore_ramp[:n]
        self._history_read(self._restore_hist, self._hf_hist_pos - n - self._restore_delay, amounts)
        if late != self._restore_delay:
            if float(amounts.max()) <= 0.01:  # between two consonants: follow the shifter
                self._restore_delay = late
                self._history_read(self._restore_hist, self._hf_hist_pos - n - late, amounts)
                self._restore_fade_in = self._restore_fade_in or float(amounts[0]) > 0.01
            elif (late == 0) != (self._restore_delay == 0):  # to or from a voice without pitch: over this block and the next
                np.multiply(self._ramp_steps[:n], -1.0 / n, out=scratch)
                np.add(scratch, 1.0, out=scratch)
                np.multiply(amounts, scratch, out=amounts)
        band = self._hf_aligned[:n]
        self._history_read(self._hf_hist, self._hf_hist_pos - n - self._restore_delay, band)
        if self._restore_fade_in:
            np.multiply(self._ramp_steps[:n], 1.0 / n, out=scratch)
            np.multiply(amounts, scratch, out=amounts)
            self._restore_fade_in = False
        if (late == 0) != (self._restore_delay == 0):
            self._restore_delay = late
            self._restore_fade_in = True
        self._blend_band(x, band, amounts, 0.55, x_band, scratch)

    @staticmethod
    def _history_read(hist: np.ndarray, start: int, out: np.ndarray) -> None:
        """Copies ``len(out)`` samples from position ``start`` (any integer) of a power-of-two history ring."""
        n, h = len(out), len(hist)
        start &= h - 1
        stop = start + n
        if stop <= h:
            np.copyto(out, hist[start:stop])
        else:
            first = h - start
            out[:first] = hist[start:]
            out[first:] = hist[: stop - h]

    @staticmethod
    def _history_append(hist: np.ndarray, pos: int, x: np.ndarray) -> int:
        """Appends x to a power-of-two history ring at pos (at most two slice copies); returns the new position."""
        n = len(x)
        h = len(hist)
        end = pos + n
        if end <= h:
            hist[pos:end] = x
        else:
            first = h - pos
            hist[pos:] = x[:first]
            hist[: end - h] = x[first:]
        return end & (h - 1)

    def _record_band_input(self, x: np.ndarray) -> None:
        """Appends the block's input to the band filter's history (at most two slice copies)."""
        self._band_hist_pos = self._history_append(self._band_hist, self._band_hist_pos, x)

    def _switch_ai_eq(self, new_sos: Optional[np.ndarray], x_2d: np.ndarray, ramp: np.ndarray) -> None:
        """The AI voice's formant EQ changed (the formant slider, a preset, or the EQ switching on or off around 0):
        filters this block both ways and crossfades. Swapping the design under the old state, or adding and removing
        the EQ at a block edge, stepped the voice by up to ~7% of its peak at the switch. The new design starts from the
        state it settles to on the recent input (the history holds this block too, at its end). No allocation."""
        n = x_2d.shape[1]
        old_2d = self._ai_eq_old_2d[:, :n]
        np.copyto(old_2d, x_2d)
        if self._ai_eq_applied is not None:
            _sosfilt(self._ai_eq_applied, old_2d, self.formant_zi)  # what was playing, carrying on
        self.formant_zi.fill(0.0)
        if new_sos is not None:
            warm = self._ai_eq_warm_2d  # the history in time order (the oldest sample sits at the write position)
            h, pos = self.BAND_HISTORY, self._ai_eq_hist_pos
            warm[0, : h - pos] = self._ai_eq_hist[pos:]
            warm[0, h - pos :] = self._ai_eq_hist[:pos]
            _sosfilt(new_sos, warm[:, : h - n], self.formant_zi)  # up to this block
            _sosfilt(new_sos, x_2d, self.formant_zi)
        x, old = x_2d[0], old_2d[0]
        np.subtract(x, old, out=x)  # x = old + r * (new - old), r = 1/n .. 1
        np.multiply(self._ramp_steps[:n], 1.0 / n, out=ramp)
        np.multiply(x, ramp, out=x)
        np.add(x, old, out=x)

    def _switch_band(self, new_sos: np.ndarray, x_2d: np.ndarray, ramp: np.ndarray) -> None:
        """The cutoffs changed (preset, slider): filters this block with the old and the new design and crossfades
        them. Swapping the coefficients under the old state was a transient of up to 60% of the voice's peak at the
        switch, still audible blocks later when the high-pass came down (Radio's 420 Hz to 70 Hz). The new design
        starts from the state it settles to on the recent input, so it joins in step with the voice. No allocation."""
        n = x_2d.shape[1]
        old_2d = self._band_old_2d[:, :n]
        np.copyto(old_2d, x_2d)
        _sosfilt(self._band_sos_applied, old_2d, self.band_zi)  # what was playing, carrying on
        warm = self._band_warm_2d  # the history in time order (the oldest sample sits at the write position)
        h, pos = self.BAND_HISTORY, self._band_hist_pos
        warm[0, : h - pos] = self._band_hist[pos:]
        warm[0, h - pos :] = self._band_hist[:pos]
        self.band_zi.fill(0.0)
        _sosfilt(new_sos, warm, self.band_zi)
        _sosfilt(new_sos, x_2d, self.band_zi)
        x, old = x_2d[0], old_2d[0]
        np.subtract(x, old, out=x)  # x = old + r * (new - old), r = 1/n .. 1
        np.multiply(self._ramp_steps[:n], 1.0 / n, out=ramp)
        np.multiply(x, ramp, out=x)
        np.add(x, old, out=x)

    def switch_ai_streamer(self, streamer: "ONNXVoiceStreamer") -> None:
        """Hands the callback a loaded AI model to switch to. Its next AI block is the current model's last, faded out
        to silence, and the new model (which starts from silence, fading its first chunk in) takes over from the block
        after: swapped from another thread, the voice was cut off mid-waveform, a click. Any thread."""
        self._next_streamer = streamer

    def _leave_ai_eq(self) -> None:
        """The AI voice stopped (preset path, or its model went away): it comes back from silence (the path fades in),
        so its EQ starts again from rest, not from the state and history of minutes ago. Once per exit."""
        self._ai_eq_applied = None
        self._ai_eq_live = False
        self.formant_zi.fill(0.0)
        self._ai_eq_hist.fill(0.0)
        self._ai_eq_hist_pos = 0

    def process_block(self, audio_in: np.ndarray, use_onnx: bool = False) -> np.ndarray:
        """
        Executes in real-time WASAPI callback.
        Wait-free (zero locks) and zero steady-state heap allocations.
        """
        snap = self._snapshot
        p = snap.params
        n = len(audio_in)

        x_2d = self._work_2d[:, :n]
        scratch_a = self._scratch_a[:n]
        scratch_b = self._scratch_b[:n]
        np.add(audio_in, self._hush[:n], out=x_2d[0])

        # 1. High-Pass Rumble + Low-Pass Filter fused in a single direct compiled C pass
        if snap.band_sos is self._band_sos_applied or self._band_sos_applied is None:
            _sosfilt(snap.band_sos, x_2d, self.band_zi)
        else:
            self._switch_band(snap.band_sos, x_2d, scratch_a)
        self._band_sos_applied = snap.band_sos
        self._record_band_input(audio_in)
        x = x_2d[0]

        # 2. Noise gate with hysteresis and a 30 ms hold (see GATE_HYSTERESIS); the exponential release keeps word tails
        self.level_at_gate = block_rms = math.sqrt(float(np.dot(x, x)) / n + 1e-12)
        if block_rms >= snap.thresh_lin:
            self._gate_open = True
            self._gate_hold_s = self.GATE_HOLD_S
        elif self._gate_open:
            if block_rms >= snap.thresh_lin * self.GATE_HYSTERESIS:
                self._gate_hold_s = self.GATE_HOLD_S  # between the two thresholds: still speech, stays open
            else:
                self._gate_hold_s -= n / self.sr
                if self._gate_hold_s <= 0.0:
                    self._gate_open = False
        target_gate = 1.0 if self._gate_open else 0.0
        # The coefficients were tuned per 256-sample block at 48 kHz. Scaled to this block's real duration, so the gate
        # opens and releases equally fast with the 128 or 512 buffer (it used to release 2x faster at 128, cutting
        # word tails, and 2x slower at 512, letting breaths through)
        blocks_elapsed = n * 187.5 / self.sr  # 48000 / 256 = 187.5 reference blocks per second
        if target_gate > self.gate_env:
            alpha = 1.0 - 0.35 ** blocks_elapsed
        else:
            alpha = 1.0 - 0.92 ** blocks_elapsed
        prev_gate, boost = self.gate_env, self.boost
        self.gate_env = alpha * target_gate + (1.0 - alpha) * prev_gate
        prev_gain, gain = self._gate_gain, self.gate_env * boost
        self._gate_gain = gain
        block_rms *= boost  # (what follows compares it with the turned-up voice)
        if abs(gain - prev_gain) < 1e-6:
            np.multiply(x, gain, out=x)
        else:
            # Ramp from the last block's gain to the new one instead of stepping at the block edge (a step, up to 0.65
            # when the gate opens, is an audible click on every word onset and tail). Opening, the ramp takes 1 ms and
            # the block carries on at the new gain: ramped across the whole block, the first 5 ms of every word after
            # a pause went out at a third of its level on average, and a word-initial "p", "t" or "k" burst lives there.
            # Closing, it ramps across the block.
            m = min(n, self._gate_attack_len) if self.gate_env > prev_gate + 1e-6 else n
            ramp = scratch_a[:m]
            np.multiply(self._ramp_steps[:m], (gain - prev_gain) / m, out=ramp)
            np.add(ramp, prev_gain, out=ramp)
            scratch_a[m:].fill(gain)
            np.multiply(x, scratch_a, out=x)
        np.add(x, self._hush[:n], out=x)  # (again: a shut gate leaves nothing of the one above)

        # Consonant guard analysis (its restore is applied in step 4): the sibilant band filter and the slow level run
        # on every block, the AI voice's too, so switching the AI voice off neither replays a filter state frozen
        # mid-word (a click at the switch) nor judges onsets against a level from minutes ago
        sib_2d = self._sib_buf[:, :n]
        np.copyto(sib_2d[0], x)
        _sosfilt(self.sib_sos, sib_2d, self.sib_zi)
        self._hf_hist_pos = self._history_append(self._hf_hist, self._hf_hist_pos, sib_2d[0])
        keep = 0.88 ** blocks_elapsed  # same time constant at every block size (see the gate above)
        self.slow_rms = keep * self.slow_rms + (1.0 - keep) * block_rms

        # The AI voice switched on or off: the path in use fades out over this block and the requested one fades in
        # over the next. Cutting from one to the other at a block edge (mid-word, and often to silence while the AI
        # voice fills its buffer or loads) was a click the whole team heard.
        path_fade = 0
        if self._path_fade_in:
            self._path_fade_in = False
            path_fade = 1  # the last block ended silent: whichever path is wanted now comes in from zero
        elif self._onnx_applied is not None and use_onnx != self._onnx_applied:
            use_onnx = self._onnx_applied  # one more block of the path being left, fading out
            self._path_fade_in = True
            path_fade = -1
        self._onnx_applied = use_onnx

        # 3. Optional ONNX AI Voice Model Inference (Zero-Roll Mirror Buffer / Asynchronous SPSC Neural Pipeline)
        if use_onnx:
            # the preset effects are skipped while the AI voice runs; keep their input history current for the switch back
            self.human_shifter.record(x)  # (record, not process: a shift fading out must not reach the AI's input)
            self.formant_engine.record(x)
            self.reverb.go_idle()  # unused here: cleared once, so the switch back cannot replay the preset's old tail
            self._prev_restore = 0.0
            self._note_restore(0.0, n)  # nothing is restored on this path
            self.duck_zi.fill(0.0)
            nxt = self._next_streamer
            if nxt is not None:
                # another model is ready: this block is the current one's last, faded out to silence ((n-1)/n .. 0,
                # before the EQ, so the EQ's own tail carries on smoothly), and the new one takes over from the next
                if self.onnx_streamer.active:
                    self.onnx_streamer.set_pitch(p.pitch_semitones, p.formant_semitones)
                    self.onnx_streamer.process_into(x)
                    np.multiply(self._ramp_steps[:n], -1.0 / n, out=scratch_a)
                    np.add(scratch_a, 1.0, out=scratch_a)
                    np.multiply(x, scratch_a, out=x)
                else:
                    x.fill(0.0)
                self.onnx_streamer = nxt
                self._next_streamer = None
            elif self.onnx_streamer.active:
                self.onnx_streamer.set_pitch(p.pitch_semitones, p.formant_semitones)
                self.onnx_streamer.process_into(x)
            else:
                x.fill(0.0)  # no model running: silence, never the raw voice
            if self.onnx_streamer.active:
                self._ai_eq_hist_pos = self._history_append(self._ai_eq_hist, self._ai_eq_hist_pos, x)
                self._ai_eq_live = True
                eq = snap.formant_sos if snap.has_formant else None
                if eq is not self._ai_eq_applied:
                    self._switch_ai_eq(eq, x_2d, scratch_a)
                    self._ai_eq_applied = eq
                elif eq is not None:
                    _sosfilt(eq, x_2d, self.formant_zi)
            else:
                # User selected AI Voice Conversion, but model is loading, failed to load, or not selected.
                # Output silence so raw voice NEVER leaks into game comms!
                x.fill(0.0)
                if self._ai_eq_live:
                    self._leave_ai_eq()
        elif self._ai_eq_live:
            self._leave_ai_eq()

        # 4. Preset Character Effects (Automatically bypassed when ONNX AI Model is active)
        if not use_onnx:
            # Dual-Detector Consonant & Plosive Transient Guard (sib_2d and slow_rms were updated above):
            # (no epsilon inside this root: with one, digital silence read as 91% high band, a full sibilant restore,
            # which every word after a pause then started from)
            sib_rms = math.sqrt(float(np.dot(sib_2d[0], sib_2d[0])) / n)
            sib_ratio = min(1.0, sib_rms / (block_rms + 1e-7))
            onset_crest = min(max(block_rms / (self.slow_rms + 1e-5) - 1.6, 0.0), 1.0)
            sibilant_blend = min(max((sib_ratio - 0.32) * 1.45, 0.0), 0.70)
            # A level jump is a plosive's burst only if it brings high band with it: 14% of speech blocks jumped, and
            # nearly all were vowel onsets with almost nothing above 4.2 kHz (median 3.5% of the level). Those had 40%
            # of the input's band crossfaded in anyway, the real voice's own harmonics at its real pitch, a faint
            # mistuned edge on every syllable. Full restore from 15% high band (a /p/, /k/ or /t/ burst), none below 5%.
            plosive_blend = min(onset_crest * 0.45, 0.40) * min(max((sib_ratio - 0.05) * 10.0, 0.0), 1.0)
            restore = max(sibilant_blend, plosive_blend)
            self._note_restore(restore, n)  # (applied when the shifter plays these samples, see _restore_consonants)

            # 4a. 4-Point Cubic Period-Locked WSOLA Pitch Shifter
            # Called even at 0 semitones (it then only records the input): a delay line left unfed while a pitch-0
            # preset is on would replay ~170 ms of old speech when a pitched preset comes back
            self.human_shifter.process_into(x, p.pitch_semitones)

            # 4b. Minimum-Phase Cepstral Formant, Piriform Anchor & Glottal OQ Engine
            # (also called at 0: keeps its window current)
            self.formant_engine.process_into(x, p.pitch_semitones, p.formant_semitones, self.human_shifter.change())

            # Restore crisp natural sibilants and plosive attacks. Only the band above 4.2 kHz is restored, for onsets
            # too: the onset guard used to crossfade up to 40% of the whole unshifted input in at every syllable start
            # (14% of speech blocks, measured), so the player's real voice, at its real pitch, was heard as a ghost
            # under each word's attack. Above 4.2 kHz there is the consonant's crispness but little of the voice.
            # Only the same band of the shifted voice makes way for it. The whole shifted voice used to be ducked by up
            # to 38%: at every syllable onset (~10% of speech blocks) the vowel's body below 3.5 kHz dropped by up to
            # 2-3 dB for a block or several while the slow level caught up, a dip on every attack.
            x_band = self._duck_2d[:, :n]
            np.copyto(x_band[0], x)
            _sosfilt(self.sib_sos, x_band, self.duck_zi)  # (every block, so its state is current when a restore starts)
            self._restore_consonants(x, x_band[0], p.pitch_semitones, scratch_a)

            # 4c. Phase-Continuous Ring Modulator (In-place algebraic blend)
            # (the mix ramps from the last block's amount, so switching to or from a ring-mod preset fades the
            # effect in or out over one block instead of jumping the gain by up to 2x mid-waveform)
            ring_on = p.ring_mod_mix > 0.01 and p.ring_mod_hz > 1.0
            ring_target = p.ring_mod_mix if ring_on else 0.0
            ring_prev = self._ring_mix_applied
            if ring_on:
                self._ring_hz = p.ring_mod_hz
            if ring_target > 0.01 or ring_prev > 0.01:
                rad_freq = 2.0 * np.pi * self._ring_hz
                np.multiply(self._time_steps[:n], rad_freq, out=scratch_a)
                np.add(scratch_a, self.ring_phase, out=scratch_a)
                np.sin(scratch_a, out=scratch_a)
                self.ring_phase = float((self.ring_phase + rad_freq * (n / self.sr)) % (2.0 * np.pi))

                np.subtract(scratch_a, 1.0, out=scratch_a)
                if ring_target == ring_prev:
                    np.multiply(scratch_a, ring_target, out=scratch_a)
                else:
                    np.multiply(self._ramp_steps[:n], (ring_target - ring_prev) / n, out=scratch_b)
                    np.add(scratch_b, ring_prev, out=scratch_b)
                    np.multiply(scratch_a, scratch_b, out=scratch_a)
                np.add(scratch_a, 1.0, out=scratch_a)
                np.multiply(x, scratch_a, out=x)
            self._ring_mix_applied = ring_target

            # 4d. Comms Drive / Saturation (In-place Rational Pade Approximant)
            drive_on = p.drive_db > 0.1
            drive_gain_now = snap.drive_gain if drive_on else 0.0  # 0.0 = off (plain floats: nothing allocated)
            drive_gain_was = self._drive_gain_applied
            if drive_gain_now == drive_gain_was and (not drive_on or snap.drive_norm == self._drive_norm_applied):
                if drive_on:
                    np.multiply(x, snap.drive_gain, out=x)
                    fast_pade_tanh_inplace(x, scratch_a, scratch_b)
                    np.multiply(x, snap.drive_norm, out=x)
            else:
                # Drive switched on/off or changed (Radio has 11 dB: a small-signal jump of 11 dB at a block edge):
                # crossfade the old setting's output into the new one's over this block
                old_y = self._drive_scratch[:n]
                np.copyto(old_y, x)
                if drive_gain_was > 0.0:
                    np.multiply(old_y, drive_gain_was, out=old_y)
                    fast_pade_tanh_inplace(old_y, scratch_a, scratch_b)
                    np.multiply(old_y, self._drive_norm_applied, out=old_y)
                if drive_on:
                    np.multiply(x, snap.drive_gain, out=x)
                    fast_pade_tanh_inplace(x, scratch_a, scratch_b)
                    np.multiply(x, snap.drive_norm, out=x)
                np.subtract(x, old_y, out=x)  # x = old + r * (new - old), r = 1/n .. 1
                np.multiply(self._ramp_steps[:n], 1.0 / n, out=scratch_a)
                np.multiply(x, scratch_a, out=x)
                np.add(x, old_y, out=x)
                self._drive_gain_applied = drive_gain_now
                self._drive_norm_applied = snap.drive_norm if drive_on else 1.0

            # 4e. Vectorized Schroeder Dark Reverb (Direct _linear_filter damping)
            # Called at every mix, 0 included: a preset without reverb must reach it so it can fade its tail out over
            # one block and clear its lines. Skipping it froze the old tail, which replayed as a ghost echo (about
            # -18 dBFS) the moment a reverb preset came back. While off and cleared the call returns at once.
            self.reverb.process_into(x, p.reverb_mix)

        if path_fade:
            # 1/n .. 1 bringing the new path in, or 1 - 1/n .. 0 taking the old one out (it ends exactly silent)
            np.multiply(self._ramp_steps[:n], path_fade / n, out=scratch_a)
            if path_fade < 0:
                np.add(scratch_a, 1.0, out=scratch_a)
            np.multiply(x, scratch_a, out=x)

        # 9. Output Gain & Soft-Knee Limiter (-1.0 dBFS Ceiling = 0.891)
        prev_gain, gain = self._applied_out_gain, snap.out_gain
        if prev_gain == gain:
            np.multiply(x, gain, out=x)
        else:
            # a preset hotkey or a gain slider changes the output level: ramp it over this block instead of stepping
            # (up to 24 dB between presets, a loud click in the middle of a word)
            np.multiply(self._ramp_steps[:n], (gain - prev_gain) / n, out=scratch_a)
            np.add(scratch_a, prev_gain, out=scratch_a)
            np.multiply(x, scratch_a, out=x)
            self._applied_out_gain = gain
        self._ride_gain(x, scratch_a)
        self._soft_limit(x, scratch_a, scratch_b)
        return x

    def _ride_gain(self, x: np.ndarray, scratch: np.ndarray) -> None:
        """In place: turns a loud voice down so that its peaks end at RIDE_PEAK, within 1 ms, and brings it back slowly
        once it is quieter. The presets that add gain (the female ones up to 4.6 dB) sent a shout far into the soft
        limiter below, which bends every peak: 14 to 21% distortion with a steady voice whose peaks are at 0.95, harsh
        and buzzy. Normal speech never gets there and is left untouched. No allocation."""
        n = len(x)
        np.abs(x, out=scratch)
        peak = float(scratch.max())
        gain, wanted = self._ride, self.RIDE_PEAK / peak if peak > self.RIDE_PEAK else 1.0
        if wanted >= 1.0 and gain >= 1.0:
            return
        if wanted <= gain:
            new, self._ride_hold_s = wanted, self.RIDE_HOLD_S
            np.multiply(self._quick_steps[:n], (new - gain) / float(self._quick_steps[n - 1]), out=scratch)
        else:
            self._ride_hold_s -= n / self.sr
            new = gain
            if self._ride_hold_s <= 0.0:
                new = min(wanted, 1.0 - (1.0 - gain) * math.exp(-n / (self.RIDE_RELEASE_S * self.sr)))
                if new > 0.999:
                    new = 1.0
            np.multiply(self._ramp_steps[:n], (new - gain) / n, out=scratch)
        np.add(scratch, gain, out=scratch)
        np.multiply(x, scratch, out=x)
        self._ride = new

    def _soft_limit(self, x: np.ndarray, s_a: np.ndarray, s_b: np.ndarray) -> None:
        """In place: exactly linear up to LIMIT_KNEE, then the excess is bent smoothly (slope 1 at the knee, a Pade
        tanh) into the headroom left below LIMIT_CEILING, which the output never passes. This used to be a tanh over
        the whole range: every sample was distorted, even quiet speech (THD -42 dB at a 0.3 peak, -33 dB at 0.5, odd
        harmonics: a constant edge on every voice) and peaks lost up to 2 dB. A block that stays under the knee (most
        of them) now costs three array operations instead of ten. No allocation."""
        knee, head = self.LIMIT_KNEE, self.LIMIT_CEILING - self.LIMIT_KNEE
        np.abs(x, out=s_a)
        if float(s_a.max()) <= knee:
            return
        # |y| = min(|x|, knee) + head * tanh(u), u = the excess over the knee in units of the headroom, held at 3 (where
        # the Pade tanh below reaches exactly 1, flat: the ceiling) so that no sample, however large, can overflow
        # tanh(u) ~ u (27 + u^2) / (27 + 9 u^2) = u * (1/9 + 24 / (27 + 9 u^2))
        t = self._limit_scratch[: len(x)]
        np.minimum(s_a, knee, out=s_b)                    # the linear part
        np.minimum(s_a, knee + 3.0 * head, out=s_a)
        np.subtract(s_a, s_b, out=s_a)
        np.multiply(s_a, 1.0 / head, out=s_a)             # u, 0..3
        np.multiply(s_a, s_a, out=t)
        np.multiply(t, 9.0, out=t)
        np.add(t, 27.0, out=t)
        np.divide(24.0, t, out=t)
        np.add(t, 1.0 / 9.0, out=t)
        np.multiply(s_a, t, out=s_a)                      # tanh(u)
        np.multiply(s_a, head, out=s_a)
        np.add(s_a, s_b, out=s_a)                         # |y|
        np.copysign(s_a, x, out=x)


# ============================================================================
# 4. WASAPI DUAL-STREAM AUDIO ENGINE MANAGER
# ============================================================================

# (for AudioEngineManager.voice_at_the_gate: its window, and how much of itself that overlaps at each lag)
_VOICE_WINDOW = np.hanning(3072)
_VOICE_WINDOW_REPEATS = np.maximum(np.fft.irfft(np.abs(np.fft.rfft(_VOICE_WINDOW, 6144)) ** 2), 1e-3)


class AudioEngineManager:
    """
    Owns the two WASAPI streams (mic -> DSP -> cable, plus the optional "Hear Myself" monitor).

    No Qt in here. The real-time callback only overwrites a few plain numbers (meter levels, DSP time,
    xrun count); whoever hosts the engine reads them with ``read_telemetry()`` on its own schedule,
    so the audio thread never touches a UI object or emits a signal.
    """

    MIC_LAYOUT_SWITCH_BLOCKS = 8  # ~43 ms at 256 samples: how a stereo mic's channels are mixed changes only when it holds
    # Hear Myself's ring jumps to the newest audio once more than this is queued (clock drift between the two devices);
    # never less than three blocks, or two unsynced streams one block apart (normal jitter) would trip it
    MONITOR_MAX_LAG = 1536
    # equal-power fades for the drift guard's jump, one pair per length (made once: nothing is allocated in the callback)
    _SKIP_FADE_IN = tuple(
        np.sin(0.5 * np.pi * np.arange(1, k + 1, dtype=np.float64) / (k + 1)).astype(np.float32)
        for k in range(WaitFreeSpscRingBuffer.SKIP_FADE + 1)
    )
    _SKIP_FADE_OUT = tuple(np.ascontiguousarray(r[::-1]) for r in _SKIP_FADE_IN)

    def __init__(self, config: AppConfig, on_status: Optional[Callable[[str], None]] = None):
        keep_com_ready()
        self.config = config
        self.on_status = on_status  # called synchronously by start/stop_engine, on the caller's thread
        self.status_text = "STOPPED"
        self.last_error = ""
        self.failed_device = ""  # the device last_error is about, when only one of them did not open
        self.dsp = RealTimeDSPChain(config.sample_rate)
        self._boost = 1.0  # see set_boost
        self.apply_quick_ai()
        self.monitor_ring = WaitFreeSpscRingBuffer(max_lag_samples=self.MONITOR_MAX_LAG)
        self._stream_block_size: int = int(config.block_size)  # the block size the running streams were opened with
        self._stream_rate: int = int(config.sample_rate)  # and their sample rate

        self.primary_stream = None
        self.monitor_stream = None
        self.is_running = False
        self.onnx_message = ""  # what loading the AI voice model said at the last start ("" when none was loaded)

        # Published by the audio callback (single attribute stores, atomic under the GIL)
        self.latest_in_db: float = -80.0
        self.latest_out_db: float = -80.0
        self.latest_dsp_ms: float = 0.0
        self.peak_dsp_ms: float = 0.0   # slowest block since the last read_telemetry()
        self.xruns: int = 0             # PortAudio under/overflow flags seen by the primary callback (WASAPI never sets them)
        # a callback that starts later than the stream's buffers can cover leaves a hole in the audio: that is a stall
        self.stalls: int = 0
        self.callback_errors: int = 0         # blocks the DSP chain raised on (sent as silence instead of ending the stream)
        self.last_callback_error: str = ""    # the first of them since the engine started
        self._bad_run: int = 0                # blocks in a row the effects gave nothing usable for (0 once one is good)
        self._last_cb_t0: float = 0.0
        self._stream_opened_at: float = 0.0  # time.perf_counter() when the running streams were opened
        self._monitor_opened_at: float = 0.0
        self.monitor_error: str = ""  # why the headphones of Hear Myself did not open the last time
        self._mic_heard: bool = False  # the microphone has sent anything but silence since the streams were opened
        self._last_mon_t0: float = 0.0  # when the Hear Myself callback last ran (0: not since the stream opened)
        self.stall_threshold_s: float = 0.040   # re-derived from the stream's own output buffer when it starts
        # totals since the engine was last started (for problem reports); three plain numbers, written by the callback
        self._dsp_blocks: int = 0
        self._dsp_total_ms: float = 0.0
        self._dsp_worst_ms: float = 0.0
        self.stream_latency_ms: Tuple[float, float] = (0.0, 0.0)  # driver buffering reported by PortAudio when it started
        self._current_out_idx: Optional[int] = None
        self._scratch_mono = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._mute_gain: float = 1.0  # 1 = live, 0 = muted; a change is faded over one block
        self._closing: bool = False  # the engine is about to stop: the callback fades out as for a mute
        self._bypass_applied: bool = False  # the bypass state the last block was sent in (a change is crossfaded)
        self._fade_steps = np.arange(1, MAX_BLOCK_SIZE + 1, dtype=np.float32)
        self._fade_gain = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._monitor_gain: float = 0.0  # what the headphones got at the end of the last monitor block
        self._monitor_ramp = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)  # the monitor callback's own (another thread)
        self._monitor_volume_applied: float = float(config.monitor_volume)  # the Hear Myself volume the last block had
        self._scratch_monitor = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)  # a block written at a ramped volume
        self._skip_mix = np.zeros(WaitFreeSpscRingBuffer.SKIP_FADE, dtype=np.float32)  # the monitor callback's own
        self._scratch_out = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)
        self._silence = np.zeros(MAX_BLOCK_SIZE, dtype=np.float32)  # what the effects hear while muted (never written)
        self._mic_layout: int = -1       # stereo mic: 0 = the average of both channels, 1 = their sum (-1 = not yet)
        self._mic_layout_votes: int = 0  # consecutive blocks that asked for another layout
        self._fx_delay_avg: float = 0.0  # the pitch shifter's delay as the telemetry reports it (see read_telemetry)

    def _set_status(self, text: str) -> None:
        self.status_text = text
        if self.on_status is not None:
            self.on_status(text)

    def _pitch_shift_delay_ms(self) -> float:
        """How far behind the mic the pitch shifter's voice runs, averaged (0 when no shift goes out). Its read head
        sweeps between the splice bounds (5-30 ms), so each read is smoothed into the last: the Live page refreshes
        only a few times a second. Only the thread that reads the telemetry calls this."""
        cfg = self.config
        shifter = self.dsp.human_shifter if self.dsp else None
        now = 0.0
        if self.is_running and shifter is not None and shifter._engaged and not (cfg.enable_onnx or cfg.bypass_effects):
            now = shifter.delay_a * 1000.0 / shifter.sr
        avg = self._fx_delay_avg
        avg = now if (now == 0.0 or avg == 0.0) else avg + 0.1 * (now - avg)
        self._fx_delay_avg = avg
        return avg

    def read_telemetry(self) -> Dict[str, float]:
        """Plain-value snapshot of what the audio callback last published. Safe to call from any thread."""
        peak, self.peak_dsp_ms = self.peak_dsp_ms, 0.0
        streamer = self.dsp.onnx_streamer if self.dsp else None
        return {
            # the AI voice's own buffering, when it is the voice going out (it adds ~0.25 s or more to the round trip)
            "ai_delay_ms": streamer.delay_ms() if streamer is not None and self.config.enable_onnx else 0.0,
            # a pitched preset's own delay (15-20 ms on average: as much again as the buffers, which the readout left out)
            "fx_delay_ms": self._pitch_shift_delay_ms(),
            "in_db": self.latest_in_db,
            "out_db": self.latest_out_db,
            "dsp_ms": self.latest_dsp_ms,
            "peak_dsp_ms": peak,
            "xruns": self.xruns,
            "stalls": self.stalls,
            "callback_errors": self.callback_errors,
        }

    @property
    def stream_rate(self) -> int:
        """The sample rate the running streams were opened with (a profile's new rate only applies at the next start)."""
        return self._stream_rate

    def callback_silence_s(self) -> float:
        """Seconds since the audio callback last ran (0 while the engine is stopped). A stream that opened and then
        never called back once (a Bluetooth headset stuck between two devices, a broken driver) counts from
        FIRST_CALLBACK_GRACE_S after its start: the window said Live for good, and the game heard nothing."""
        return self._silent_for(self._last_cb_t0, self._stream_opened_at) if self.is_running else 0.0

    def monitor_silence_s(self) -> float:
        """The same for the Hear Myself stream (0 without one)."""
        return self._silent_for(self._last_mon_t0, self._monitor_opened_at) if self.monitor_stream is not None else 0.0

    def _silent_for(self, last_call: float, opened_at: float) -> float:
        since = last_call or opened_at + self.FIRST_CALLBACK_GRACE_S
        return max(0.0, time.perf_counter() - since)

    # A mean square (+12 dBFS) no microphone reaches: a driver's garbage. Sent into the effects as it is, one block of samples
    # at 1e15 came out as full-scale noise for as long as the filters and the reverb took to forget it
    MIC_GARBAGE = 16.0

    def effects_silent_for_s(self) -> float:
        """How long the effects have failed on every single block (0 while they work, or the engine is stopped)."""
        return self._bad_run * self._stream_block_size / self._stream_rate if self.is_running else 0.0

    def renew_effects(self) -> None:
        """Fresh effects for the running streams, in place of ones that fail block after block: whatever broke them (an
        invalid number caught in a filter's memory feeds itself for good) goes with them. The AI voice's model is taken
        over. A single attribute store hands them to the callback, whose first good block fades in."""
        old, new = self.dsp, RealTimeDSPChain(self._stream_rate)
        new.update_parameters(self.config.current_params)
        new.boost = self._boost
        new.onnx_streamer, new._next_streamer = old.onnx_streamer, old._next_streamer
        self._bad_run = 0
        self.dsp = new

    def set_boost(self, db: float) -> None:
        """Turns the voice up by this, for a microphone that is too quiet: now, and at every start."""
        self._boost = self.dsp.boost = 10.0 ** (db / 20.0)

    MIC_SILENCE = 3e-10  # mean square, -95 dBFS: below the noise of any open microphone, above a muted one's last bit

    def mic_silent_for_s(self) -> float:
        """Seconds since the start, while the microphone has sent nothing but silence (0 once it has sent anything)."""
        if self._mic_heard or not self.has_called_back:
            return 0.0
        return max(0.0, time.perf_counter() - self._stream_opened_at)

    def voice_at_the_gate(self, above: float) -> Tuple[float, float, bool]:
        """What the microphone has just picked up (the last 64 ms): its level, the pitch of the voice in Hz (0 when there is
        none louder than ``above``), and whether the noise gate is open. A voice repeats at its pitch (70 to 400 Hz); breath,
        keys and hiss do not. For the bridge, now and then: it reads the band filter's history, which the callback keeps
        anyway."""
        dsp = self.dsp
        pos, history = dsp._band_hist_pos, dsp._band_hist
        x = np.concatenate((history[pos:], history[:pos]))[-len(_VOICE_WINDOW) :]
        x = (x - x.mean()) * _VOICE_WINDOW
        level, is_open = math.sqrt(float(np.dot(x, x) / np.dot(_VOICE_WINDOW, _VOICE_WINDOW))), dsp._gate_open
        if not level > above:
            return level, 0.0, is_open
        power = np.abs(np.fft.rfft(x, 6144)) ** 2
        hz = self._stream_rate / 6144.0
        power[: int(80.0 / hz)] = 0.0  # (rumble and mains hum, and what lies over the voice's first harmonics)
        power[int(1000.0 / hz) :] = 0.0
        repeats = np.fft.irfft(power) / _VOICE_WINDOW_REPEATS
        first = int(self._stream_rate / 400.0)
        lags = repeats[first : int(self._stream_rate / 70.0)]
        best = float(lags.max())
        if not best > 0.6 * repeats[0] > 0.0:
            return level, 0.0, is_open
        # (it repeats after two and three periods as well: the first peak that is about as high)
        peaks = np.flatnonzero((lags[1:-1] >= lags[:-2]) & (lags[1:-1] > lags[2:]) & (lags[1:-1] > 0.9 * best))
        return level, self._stream_rate / (first + (int(peaks[0]) + 1 if len(peaks) else int(lags.argmax()))), is_open

    def mic_is_cut_off(self) -> bool:
        """The microphone reached full scale and stayed there, in the last 85 ms: the top of the voice is gone. (A shout
        that just touches it is one or two samples.) For the bridge, now and then, like voice_at_the_gate."""
        return int(np.count_nonzero(np.abs(self.dsp._band_hist) >= 0.985)) >= 20

    @property
    def has_called_back(self) -> bool:
        """Sound has gone through the running streams at least once."""
        return self.is_running and self._last_cb_t0 != 0.0

    def read_session_stats(self) -> Dict[str, float]:
        """DSP timing totals since the engine was last started, for the diagnostics of a problem report."""
        blocks = self._dsp_blocks
        return {
            "running": self.is_running,
            "blocks": blocks,
            "mean_dsp_ms": self._dsp_total_ms / blocks if blocks else 0.0,
            "worst_dsp_ms": self._dsp_worst_ms,
            "xruns": self.xruns + self.stalls,   # dropouts: the driver's flags plus real stalls
            "callback_errors": self.callback_errors,
            "last_callback_error": self.last_callback_error,
        }

    @staticmethod
    def list_audio_devices() -> Tuple[List[Tuple[int, str]], List[Tuple[int, str]]]:
        if not SOUNDDEVICE_AVAILABLE or sound_system_error:
            return [], []
        devices = sd.query_devices()
        hostapis = sd.query_hostapis()

        preferred_api_idx = None
        for idx, api in enumerate(hostapis):
            if "WASAPI" in api["name"].upper():
                preferred_api_idx = idx
                break

        inputs: List[Tuple[int, str]] = []
        outputs: List[Tuple[int, str]] = []
        seen_in = set()
        seen_out = set()

        for idx, dev in enumerate(devices):
            if preferred_api_idx is not None and dev["hostapi"] != preferred_api_idx:
                continue
            name = dev["name"].strip()
            api_name = hostapis[dev["hostapi"]]["name"]
            label = f"{name} [{api_name}]"
            if dev["max_input_channels"] > 0 and name not in seen_in:
                inputs.append((idx, label))
                seen_in.add(name)
            if dev["max_output_channels"] > 0 and name not in seen_out:
                outputs.append((idx, label))
                seen_out.add(name)

        if not inputs and not outputs:
            for idx, dev in enumerate(devices):
                name = dev["name"].strip()
                api_name = hostapis[dev["hostapi"]]["name"]
                label = f"{name} [{api_name}]"
                if dev["max_input_channels"] > 0 and name not in seen_in:
                    inputs.append((idx, label))
                    seen_in.add(name)
                if dev["max_output_channels"] > 0 and name not in seen_out:
                    outputs.append((idx, label))
                    seen_out.add(name)

        return inputs, outputs

    @staticmethod
    def default_devices() -> Tuple[Optional[int], Optional[int]]:
        """Windows' default recording and playback devices, as the host API the device lists come from (WASAPI)
        reports them: device ids, or None for one that is not set or cannot be read."""
        if not SOUNDDEVICE_AVAILABLE:
            return None, None
        try:
            api = next((a for a in sd.query_hostapis() if "WASAPI" in str(a.get("name", "")).upper()), None)
            if api is None:
                return None, None
            ids = (api.get("default_input_device", -1), api.get("default_output_device", -1))
        except Exception:
            return None, None
        return tuple(i if isinstance(i, int) and not isinstance(i, bool) and i >= 0 else None for i in ids)

    def _count_bad_block(self, reason: str) -> None:
        """A block sent as silence instead of what the callback would have sent (logged by the bridge)."""
        self.callback_errors += 1
        if self.callback_errors == 1:
            self.last_callback_error = reason

    def _effects_failed(self) -> None:
        """The voice goes on as silence: the next good block fades in (it used to start in the middle of a wave, a click)."""
        self._bad_run += 1
        self._mute_gain = 0.0

    @staticmethod
    def _mic_layout_for(ch0: np.ndarray, ch1: np.ndarray, prev: int) -> int:
        """How the two channels of a mic make one voice: 0 their average (a stereo mic: both hear the player), 1 their sum
        (one has the voice, the other nothing or something else), or ``prev`` when this block says nothing about it.

        An audio interface with the mic in input 1 has the noise of an empty preamp in input 2, not silence. Only a channel
        at digital zero counted as empty, so the voice went out 6 dB down, for good. The sum brings it to its full level
        whichever input it is on. (Taking the louder channel alone lost the voice: a hum on the other input was the louder
        one between the words, and then in them too.) Between words there is only noise, or digital silence (headsets
        with built-in noise suppression), and neither is a reason to change."""
        e0, e1 = float(np.dot(ch0, ch0)), float(np.dot(ch1, ch1))
        loud, quiet = (e0, e1) if e0 >= e1 else (e1, e0)
        spoken = loud > 1e-5 * len(ch0)  # above -50 dBFS
        if (spoken and quiet < 0.003 * loud) or (loud > 1e-7 and quiet < 1e-8):  # 25 dB apart, or one is empty
            return 1
        if prev < 0:
            return 0
        if spoken and quiet > 0.06 * loud and float(np.dot(ch0, ch1)) > 0.5 * math.sqrt(e0 * e1):
            return 0  # within 12 dB, and the same sound
        return prev

    def _primary_callback(self, indata: np.ndarray, outdata: np.ndarray, frames: int, time_info, status) -> None:
        t0 = time.perf_counter()
        if status:
            self.xruns += 1
        last, self._last_cb_t0 = self._last_cb_t0, t0
        if last and t0 - last > self.stall_threshold_s:
            self.stalls += 1

        if indata.ndim > 1:
            if indata.shape[1] == 1:
                mono_in = indata[:, 0]
            else:
                ch0 = indata[:, 0]
                ch1 = indata[:, 1]
                prev_layout = self._mic_layout
                wanted = self._mic_layout_for(ch0, ch1, prev_layout)
                # Hysteresis: channels near one of the thresholds would otherwise change it block by block, and every
                # change is a 6 dB step
                if wanted == prev_layout:
                    self._mic_layout_votes = 0
                else:
                    self._mic_layout_votes += 1
                    if self._mic_layout_votes >= self.MIC_LAYOUT_SWITCH_BLOCKS or prev_layout < 0:
                        self._mic_layout = wanted
                        self._mic_layout_votes = 0
                mono_in = self._scratch_mono[:frames]
                np.add(ch0, ch1, out=mono_in)
                gain = 1.0 if self._mic_layout == 1 else 0.5
                if 0 <= prev_layout != self._mic_layout:  # a real change: over this block instead of in one step
                    ramp = self._fade_gain[:frames]
                    np.multiply(self._fade_steps[:frames], (2.0 * gain - 1.5) / frames, out=ramp)
                    np.add(ramp, 1.5 - gain, out=ramp)
                    np.multiply(mono_in, ramp, out=mono_in)
                elif gain != 1.0:
                    np.multiply(mono_in, gain, out=mono_in)
        else:
            mono_in = indata
        # meters through math on plain floats: no NumPy scalar objects (or their ufunc dispatch) per block
        in_energy = float(np.dot(mono_in, mono_in))
        if not in_energy <= self.MIC_GARBAGE * frames:  # (NaN is not, either)
            # A driver glitch (some audio "enhancements", a device being handed over) can deliver NaN or inf. One such
            # block poisoned every filter state, delay line and the reverb for good: the voice was gone (or noise) until
            # the engine was restarted. The block is taken as silence instead and counted with the other bad blocks.
            self._count_bad_block("the microphone sent invalid samples (NaN, inf or far too large)")
            mono_in = self._silence[:frames]
            in_energy = 0.0
        if in_energy > self.MIC_SILENCE * frames:
            self._mic_heard = True
        in_rms = math.sqrt(in_energy / max(frames, 1) + 1e-12)
        self.latest_in_db = max(-80.0, 20.0 * math.log10(in_rms))

        muted = self.config.mic_muted or self._closing
        if muted and self._mute_gain == 0.0:  # fully muted (the fade-out already ran)
            outdata.fill(0.0)
            self.latest_out_db = -80.0
            if not self.config.enable_onnx:
                # The preset effects hear silence while muted, so their delay lines, reverb and filters settle as if
                # the player had stopped talking. Left frozen, they replayed the last syllable before the mute (pitched,
                # up to about -17 dBFS) the moment the mic came back. The mic itself never reaches them while muted. (The AI
                # voice is left alone: it drops whatever was queued before a pause by itself.)
                try:
                    self.dsp.process_block(self._silence[:frames], use_onnx=False)
                    self._bad_run = 0
                except Exception as exc:
                    self._bad_run += 1
                    self.callback_errors += 1
                    if self.callback_errors == 1:
                        self.last_callback_error = f"{type(exc).__name__}: {exc}"
            dsp_ms = (time.perf_counter() - t0) * 1000.0
            self.latest_dsp_ms = dsp_ms
            if dsp_ms > self.peak_dsp_ms:
                self.peak_dsp_ms = dsp_ms
            self._dsp_blocks += 1
            self._dsp_total_ms += dsp_ms
            if dsp_ms > self._dsp_worst_ms:
                self._dsp_worst_ms = dsp_ms
            return

        bypass = self.config.bypass_effects
        bypassed = bypass and self._bypass_applied
        try:
            # The effects run while bypassed too, their output unused, so their filters, delay lines, reverb and AI
            # voice stay current: turning the bypass off fades into the effect as it is now. Skipping them froze
            # whatever they held when the bypass went on, and the reverb tail of the words said just before it came
            # back as a ghost echo after it.
            processed = self.dsp.process_block(mono_in, use_onnx=self.config.enable_onnx)
            if bypassed:
                processed = mono_in
            elif bypass != self._bypass_applied:
                # the bypass hotkey: crossfade between the effect and the raw voice over this block instead of
                # switching mid-waveform (a click, and a level jump since the raw voice skips the limiter)
                src, dst = (processed, mono_in) if bypass else (mono_in, processed)
                ramp = self._fade_gain[:frames]
                np.multiply(self._fade_steps[:frames], 1.0 / frames, out=ramp)
                mixed = self._scratch_out[:frames]
                np.subtract(dst, src, out=mixed)
                np.multiply(mixed, ramp, out=mixed)
                np.add(mixed, src, out=mixed)
                processed = mixed
                self._bypass_applied = bypass
        except Exception as exc:
            self.callback_errors += 1
            if self.callback_errors == 1:
                self.last_callback_error = f"{type(exc).__name__}: {exc}"
            if not bypassed:
                self._effects_failed()
                # sounddevice aborts the stream on any exception that leaves the callback: the voice would be gone
                # until a restart. Send silence for this block (never the raw mic), count it, and keep streaming.
                outdata.fill(0.0)
                self.latest_out_db = -80.0
                return
            processed = mono_in  # bypassed: the raw voice was going out anyway, and still does

        target = 0.0 if muted else 1.0
        if self._mute_gain != target:
            # mute / unmute fades over this one block (~5 ms) instead of cutting mid-waveform: no click for the team
            prev = self._mute_gain
            ramp = self._fade_gain[:frames]
            np.multiply(self._fade_steps[:frames], (target - prev) / frames, out=ramp)
            np.add(ramp, prev, out=ramp)
            faded = self._scratch_out[:frames]
            np.multiply(processed, ramp, out=faded)  # into scratch: in bypass, processed is the driver's input buffer
            processed = faded
            self._mute_gain = target

        out_energy = float(np.dot(processed, processed))
        if not math.isfinite(out_energy):
            # never pass NaN or inf on to the game or the headphones (a full-scale burst there, or a muted app)
            self._count_bad_block("the effects produced invalid samples (NaN or inf)")
            self._effects_failed()
            processed = self._silence[:frames]
            out_energy = 0.0
        else:
            self._bad_run = 0
        out_rms = math.sqrt(out_energy / max(frames, 1) + 1e-12)
        self.latest_out_db = max(-80.0, 20.0 * math.log10(out_rms))

        if outdata.ndim > 1:
            outdata[:] = processed[:, None]  # one broadcast copy fills every channel
        else:
            outdata[:] = processed

        volume = float(self.config.monitor_volume)
        if self.config.hear_myself:
            prev = self._monitor_volume_applied
            if volume == prev or not frames:
                self.monitor_ring.write(processed, gain=volume)
            else:
                # a volume change (the slider being dragged) is ramped across the block: a step at every block edge
                # while the slider moves is a zipper noise in the player's headphones
                ramp = self._fade_gain[:frames]
                np.multiply(self._fade_steps[:frames], (volume - prev) / frames, out=ramp)
                np.add(ramp, prev, out=ramp)
                heard = self._scratch_monitor[:frames]
                np.multiply(processed, ramp, out=heard)
                self.monitor_ring.write(heard)
        self._monitor_volume_applied = volume  # while Hear Myself is off too: switched on, it starts at the new volume

        dsp_ms = (time.perf_counter() - t0) * 1000.0
        self.latest_dsp_ms = dsp_ms
        if dsp_ms > self.peak_dsp_ms:
            self.peak_dsp_ms = dsp_ms
        self._dsp_blocks += 1
        self._dsp_total_ms += dsp_ms
        if dsp_ms > self._dsp_worst_ms:
            self._dsp_worst_ms = dsp_ms

    def _monitor_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        self._last_mon_t0 = time.perf_counter()
        ring = self.monitor_ring
        heard = outdata[:, 0] if outdata.ndim > 1 else outdata
        ring.read_into(heard)
        k = ring.skipped
        if k:
            # The headphones' clock ran slower than the mic's and the ring jumped ~20 ms ahead to keep the delay down:
            # mid-waveform, a click in the player's ears every few minutes of drift. Crossfade (equal power: the two
            # sides are unrelated points of the voice) from what would have come next into where the read landed.
            ring.skipped = 0
            head = heard[:k]
            fade_in, fade_out = self._SKIP_FADE_IN[k], self._SKIP_FADE_OUT[k]
            np.multiply(head, fade_in, out=head)
            tail = self._skip_mix[:k]
            np.multiply(ring._skip_tail[:k], fade_out, out=tail)
            np.add(head, tail, out=head)
        # Hear Myself fades in and out over one block instead of cutting in or out mid-word: switched on or off, the
        # first block after the monitor opens, and the voice coming back after the ring ran dry (a block the ring could
        # not fill counts as silence, so the voice is faded out under it and faded in again when it returns)
        target = 1.0 if (self.config.hear_myself and ring._primed and ring._underrun_blocks == 0) else 0.0
        prev = self._monitor_gain
        if prev != target and frames > 0:
            ramp = self._monitor_ramp[:frames]
            np.multiply(self._fade_steps[:frames], (target - prev) / frames, out=ramp)
            np.add(ramp, prev, out=ramp)
            np.multiply(heard, ramp, out=heard)
            self._monitor_gain = target
        elif target == 0.0:
            heard.fill(0.0)
        if outdata.ndim > 1:
            for ch in range(1, outdata.shape[1]):
                outdata[:, ch] = heard

    def start_engine(self, in_idx: int, out_idx: int, mon_idx: Optional[int]) -> bool:
        self.last_error = ""
        self.failed_device = ""
        if not SOUNDDEVICE_AVAILABLE:
            self.last_error = sound_system_error or "sounddevice library not installed."
            self._set_status(f"ERROR: {self.last_error}")
            return False

        # The AI voice's model, when the one loaded is the one the AI voice uses, is kept for the new streams: loading it
        # again held every device switch with the AI voice on (and the first start after switching it on while
        # stopped, which had just loaded it) for seconds of silence: HuBERT alone is ~360 MB, plus two test chunks.
        kept_ai = self._loaded_ai_to_keep()
        self.stop_engine(keep_ai_model=kept_ai is not None)
        self._current_out_idx = out_idx
        self._stream_block_size = int(self.config.block_size)
        self._stream_rate = int(self.config.sample_rate)
        try:
            self.dsp = RealTimeDSPChain(self.config.sample_rate)
            self.dsp.update_parameters(self.config.current_params)
            self.dsp.boost = self._boost
            self.apply_quick_ai()
            # The AI model (and HuBERT, ~360 MB) is only loaded when the AI voice is on; switching it on later loads it
            # then (EngineBridge.set_flag). Loading it on every start costs seconds and memory for a voice not in use.
            self.onnx_message = ""
            if kept_ai is not None:
                self.dsp.onnx_streamer = kept_ai
                self.onnx_message = kept_ai.restart_stream()
            elif self.config.enable_onnx and self.config.onnx_model_path:
                _ok, self.onnx_message = self.dsp.onnx_streamer.load_model(self.config.onnx_model_path)

            in_info = sd.query_devices(in_idx)
            out_info = sd.query_devices(out_idx)
            in_ch = min(2, max(1, in_info["max_input_channels"]))
            out_ch = min(2, max(1, out_info["max_output_channels"]))

            # WASAPI shared mode with auto_convert: Windows converts between the engine's 48 kHz and whatever rate the
            # device runs at, so players never have to set 48 kHz by hand (measured: no added delay). Only for WASAPI
            # devices; an MME or DirectSound device refuses WASAPI settings and does its own conversion.
            extra_cfg = (wasapi_shared_settings(in_idx), wasapi_shared_settings(out_idx))

            # A numeric suggested latency really enlarges WASAPI's shared-mode buffer; "high" does not (it gives the
            # same buffer as "low"): more headroom against a busy PC for a few tens of ms more delay.
            latency = STABILITY_LATENCY_S if self.config.stability_buffer else "low"
            hand_over_gil_quickly()  # before the first callback: it must never wait out another thread's 5 ms slice
            settle_garbage_collector()  # while no stream runs: a collection later can no longer stall a block
            self.xruns = 0
            self.stalls = 0
            self.callback_errors = 0
            self.last_callback_error = ""
            self._bad_run = 0
            self._mic_layout = -1
            self._mic_layout_votes = 0
            self._mute_gain = 0.0  # the first block fades in: a start in the middle of a word was a click for the team
            self._closing = False
            self._bypass_applied = bool(self.config.bypass_effects)
            self._last_cb_t0 = 0.0
            self._mic_heard = False
            self.peak_dsp_ms = 0.0
            self._dsp_blocks = 0
            self._dsp_total_ms = 0.0
            self._dsp_worst_ms = 0.0
            self.primary_stream = sd.Stream(
                samplerate=self.config.sample_rate,
                blocksize=self.config.block_size,
                device=(in_idx, out_idx),
                channels=(in_ch, out_ch),
                dtype="float32",
                latency=latency,
                extra_settings=extra_cfg,
                callback=self._primary_callback,
            )
            self.primary_stream.start()
            try:  # what the driver really gave us, in milliseconds (input, output)
                lat = self.primary_stream.latency
                self.stream_latency_ms = (float(lat[0]) * 1000.0, float(lat[1]) * 1000.0)
            except Exception:
                self.stream_latency_ms = (0.0, 0.0)
            if self.stream_latency_ms[1] > 0.0:
                # measured on this PC: a hole starts once a stall passes about the output buffer; the gap between two
                # callbacks also holds one ordinary period, so 90% of the buffer is where the alarm sounds
                self.stall_threshold_s = max(0.025, 0.9 * self.stream_latency_ms[1] / 1000.0)

            self._stream_opened_at = time.perf_counter()
            self.is_running = True
            block_ms = (self.config.block_size / self.config.sample_rate) * 1000.0
            self._set_status(
                f"ACTIVE | {self.config.sample_rate}Hz | {self.config.block_size} spl ({block_ms:.1f}ms buf)"
            )

            if self.config.hear_myself and mon_idx is not None and mon_idx != out_idx:
                self.start_monitor(mon_idx)

            return True
        except Exception as exc:
            opening = self.primary_stream is None
            # The model stays loaded: the next try comes at once (back to the device that worked, a retry while a headset
            # reconnects) and loaded it all over again each time, seconds of silence more
            self.stop_engine(keep_ai_model=self._loaded_ai_to_keep() is not None)
            self.last_error = describe_audio_error(exc)
            self.failed_device = self._device_that_fails(in_idx, out_idx) if opening else ""
            if self.failed_device:
                self.last_error = f"{self.failed_device}: {self.last_error}"
            self._set_status(f"Audio Stream Error: {exc}")
            return False

    def _device_that_fails(self, in_idx: int, out_idx: int) -> str:
        """The name of the one device that does not open by itself, when both together did not; "" if that cannot be
        told (neither opens, or both do now)."""
        failing = []
        for idx, kind, stream in ((in_idx, "max_input_channels", sd.InputStream), (out_idx, "max_output_channels", sd.OutputStream)):
            try:
                info = sd.query_devices(idx)
                stream(
                    samplerate=self.config.sample_rate,
                    blocksize=self.config.block_size,
                    device=idx,
                    channels=min(2, max(1, info[kind])),
                    dtype="float32",
                    extra_settings=wasapi_shared_settings(idx),
                    callback=lambda *_: None,
                ).close()
            except Exception as exc:
                failing.append(str(info["name"]) if "opening" in str(exc) else "")
        return failing[0] if len(failing) == 1 else ""

    def start_monitor(self, mon_idx: Optional[int]) -> bool:
        self.stop_monitor()
        self.monitor_error = ""
        if mon_idx is None or mon_idx == self._current_out_idx or not self.is_running:
            return False
        try:
            latency = STABILITY_LATENCY_S if self.config.stability_buffer else "low"
            mon_info = sd.query_devices(mon_idx)
            mon_ch = min(2, max(1, mon_info["max_output_channels"]))
            # With the 1024 or 2048 buffer a profile may set, 1536 samples is less than two blocks: every time the
            # headphone stream fell one block behind the main one, a whole block of the voice was thrown away (a
            # 21-43 ms hole, and a click, several times a second)
            self.monitor_ring._max_lag = max(self.MONITOR_MAX_LAG, 3 * self._stream_block_size)
            self.monitor_ring.reset()
            self._monitor_gain = 0.0  # the new stream fades in (no monitor callback runs here: the old stream is closed)
            self._last_mon_t0 = 0.0
            self._monitor_opened_at = time.perf_counter()
            # The main stream's own block size and rate, not the settings': a buffer size picked on the Devices page (or
            # a profile loaded) while the engine runs applies at the next start, and Hear Myself switched on meanwhile
            # opened the headphones with it. Fed 256 samples at a time while reading 2048, the headphone ring (which
            # keeps at most 1536 queued) ran dry on every read: Hear Myself came out chopped to pieces. Another rate
            # played the voice at the wrong pitch and speed, and drifted.
            self.monitor_stream = sd.OutputStream(
                samplerate=self._stream_rate,
                blocksize=self._stream_block_size,
                device=mon_idx,
                channels=mon_ch,
                dtype="float32",
                latency=latency,
                extra_settings=wasapi_shared_settings(mon_idx),
                callback=self._monitor_callback,
            )
            self.monitor_stream.start()
            return True
        except Exception as exc:
            self.monitor_error = describe_audio_error(exc)
            self.stop_monitor()  # (opened but not started: closed again, it would hold the headphones)
            return False

    def stop_monitor(self) -> None:
        if self.monitor_stream is not None:
            try:
                self.monitor_stream.stop()
                self.monitor_stream.close()
            except Exception:
                pass
            self.monitor_stream = None
        self.monitor_ring.reset()
        self._monitor_gain = 0.0

    FIRST_CALLBACK_GRACE_S = 5.0  # a Bluetooth headset takes seconds to switch its microphone on
    AI_SWITCH_WAIT_S = 0.25  # how long a model switch waits for the callback to take the new model over

    def load_ai_model(self, model_path: str) -> Tuple[bool, str]:
        """Loads ``model_path`` as the AI voice's model. While the AI voice is playing, the new model loads beside the
        current one, which keeps playing, and takes over once it is ready; if it fails to load the current one simply
        goes on. Loading in place cut the voice to silence for the whole load (seconds: HuBERT alone is ~360 MB), and a
        model that then failed left the player with no AI voice at all. Otherwise (stopped, or the AI voice off)
        nothing is playing it, and the model loads in place. So does a model that runs inside this process (its own
        could not be started): two DirectML models in one process crash it (see ai_host)."""
        old = self.dsp.onnx_streamer
        if not (self.is_running and self.config.enable_onnx and old.active and old.hosted):
            return old.load_model(model_path)
        new = ONNXVoiceStreamer(old.sr)
        ok, message = new.load_model(model_path)
        if not ok:
            return False, message
        new.set_pitch(old.current_pitch_semitones, old.current_formant_semitones)
        new.set_quick(self.config.quick_ai)
        dsp = self.dsp
        dsp.switch_ai_streamer(new)  # the callback fades the current voice out over its next block, then switches
        deadline = time.perf_counter() + self.AI_SWITCH_WAIT_S
        while dsp._next_streamer is not None and time.perf_counter() < deadline:
            time.sleep(0.002)
        if dsp._next_streamer is not None:  # no AI block ran meanwhile (the device stalled, the AI voice went off)
            dsp.onnx_streamer = new
            dsp._next_streamer = None
        old.unload()
        return True, message

    def let_the_ai_voice_fade(self) -> None:
        """The AI voice was just switched off and its model is about to go: waits for the block the callback fades it
        out over (no longer than AI_SWITCH_WAIT_S, should no block run)."""
        deadline = time.perf_counter() + self.AI_SWITCH_WAIT_S
        while self.is_running and self.dsp._onnx_applied and time.perf_counter() < deadline:
            time.sleep(0.002)

    def apply_quick_ai(self) -> None:
        """Hands the switch for the quicker AI voice to the voice that plays, and to one about to take over."""
        for streamer in (self.dsp.onnx_streamer, self.dsp._next_streamer):
            if streamer is not None:
                streamer.set_quick(self.config.quick_ai)

    def _loaded_ai_to_keep(self) -> Optional["ONNXVoiceStreamer"]:
        """The loaded AI model, when a restart would load that same one again (AI voice on, same file, same rate)."""
        cfg = self.config
        streamer = self.dsp.onnx_streamer if self.dsp else None
        if (
            streamer is not None
            and streamer.active
            and cfg.enable_onnx
            and streamer.loaded_path == cfg.onnx_model_path
            and streamer.sr == cfg.sample_rate
            and not streamer.broken()
        ):
            return streamer
        return None

    def _fade_out(self) -> None:
        """Lets the callback fade the voice out before its stream is stopped. Stop, and every change of the microphone or
        the cable (which starts the streams again), cut the voice off mid-wave: a click for the whole team, and in the
        player's own headphones. Takes about as long as the audio still queued in the driver; nothing is waited for
        when no callback runs (a device that is gone) or the microphone is muted."""
        last, block_s = self._last_cb_t0, self._stream_block_size / self._stream_rate
        if self._mute_gain == 0.0 or not last or time.perf_counter() - last > 0.1:
            return
        self._closing = True
        deadline = time.perf_counter() + 0.02 + 3.0 * block_s
        while self._mute_gain != 0.0:
            if time.perf_counter() > deadline:
                return
            time.sleep(0.001)
        time.sleep(min(0.15, block_s + self.stream_latency_ms[1] / 1000.0))  # stopping drops what is still queued

    def stop_engine(self, keep_ai_model: bool = False) -> None:
        if self.is_running and self.primary_stream is not None:
            self._fade_out()
        self.is_running = False
        self.stop_monitor()
        if self.primary_stream is not None:
            try:
                self.primary_stream.stop()
                self.primary_stream.close()
            except Exception:
                pass
            self.primary_stream = None
        self._closing = False
        if self.dsp and self.dsp.onnx_streamer and not keep_ai_model:
            self.dsp.onnx_streamer.unload()
        self.latest_in_db = -80.0
        self.latest_out_db = -80.0
        self._set_status("STOPPED")


# What PortAudio's errors mean for the player. "Couldn't start the audio engine" used to show only PortAudio's own
# text ("Error opening Stream: Device unavailable [PaErrorCode -9985]"), which says neither why nor what to do. Matched
# on the WASAPI error a host error names first, then on the error code sounddevice puts in the message.
AUDIO_ERROR_HINTS: Tuple[Tuple[str, str], ...] = (
    ("AUDCLNT_E_DEVICE_IN_USE",
     "Another program is using this device on its own (exclusive mode). Close it, or turn off \"Allow applications to "
     "take exclusive control\" in the device's properties in Windows Sound settings."),
    ("AUDCLNT_E_DEVICE_INVALIDATED", "The device was unplugged or turned off. Plug it back in, then press Rescan devices."),
    ("AUDCLNT_E_SERVICE_NOT_RUNNING", "The Windows Audio service is not running. Restart the PC."),
    ("AUDCLNT_E_UNSUPPORTED_FORMAT", "The device does not accept this audio format. Pick its [Windows WASAPI] entry."),
    ("PaErrorCode -9985",
     "The device is busy: another program is using it on its own (exclusive mode), or it was just unplugged. Close that "
     "program, or turn off \"Allow applications to take exclusive control\" in the device's properties in Windows "
     "Sound settings."),
    ("PaErrorCode -9996", "That device is no longer there. Press Rescan devices on the Devices page and pick it again."),
    ("PaErrorCode -9997", "The device does not support this sample rate. Pick its [Windows WASAPI] entry, which converts it."),
    ("PaErrorCode -9998", "The device does not offer that many channels. Pick its [Windows WASAPI] entry."),
    ("PaErrorCode -9993", "The microphone and the cable must both be [Windows WASAPI] entries."),
)


def _wasapi_error(raw: str) -> str:
    """The WASAPI error behind a stream that did not open. PortAudio turns "in use by another program" into "Invalid
    device" (-9996), and sounddevice only asks for the cause when the error is -9999: V-COMMS told the player that a
    device another program held was no longer there, and to press Rescan."""
    if "opening" not in raw or "AUDCLNT" in raw:
        return ""
    try:
        info = sd._lib.Pa_GetLastHostErrorInfo()
        text = sd._ffi.string(info.errorText).decode(errors="replace") if info.errorText else ""
    except Exception:  # not Windows, or another sounddevice version
        return ""
    return text if text.startswith("AUDCLNT") else ""


def describe_audio_error(exc) -> str:
    """An audio error in the player's words, with PortAudio's own text in brackets (for a problem report)."""
    raw = str(exc).strip() or type(exc).__name__
    cause = _wasapi_error(raw)
    if cause:
        raw = f"{raw}, {cause}"
    hint = next((text for key, text in AUDIO_ERROR_HINTS if key in raw), "")
    return f"{hint} ({raw})" if hint else raw


load_sound_system()


def wasapi_shared_settings(dev_idx: int):
    """WasapiSettings(shared, auto_convert) for a WASAPI device, None for any other host API."""
    if not hasattr(sd, "WasapiSettings"):
        return None
    try:
        api_name = sd.query_hostapis(sd.query_devices(dev_idx)["hostapi"])["name"]
    except Exception:
        return None
    if "WASAPI" not in api_name.upper():
        return None
    settings = sd.WasapiSettings(exclusive=False, auto_convert=True)
    try:
        # PortAudio runs a shared-mode stream's callback as an "Audio" task of Windows' multimedia scheduler (priority
        # 21, measured) and keeps "Pro Audio" (24) for exclusive mode. The voice then waits behind every Pro Audio
        # thread, and behind the game itself on a PC with the usual "gaming tweak" that lifts the Games task to the High
        # category. sounddevice has no option for it, so it is set in the struct it hands to PortAudio.
        settings._streaminfo.flags |= sd._lib.paWinWasapiThreadPriority
        settings._streaminfo.threadPriority = sd._lib.eThreadPriorityProAudio
    except AttributeError:  # another sounddevice version: PortAudio's default
        pass
    return settings


PATH_TEST_GRACE_S = 5.0  # a Bluetooth headset can need two seconds before its first sound


def _take_finished(seconds: float) -> bool:
    """Waits until the running sd.rec() or sd.playrec(), ``seconds`` long, is over. False when the device delivers no
    sound: the streams opened, but Windows never calls them back. sounddevice waits for that without a time limit, and
    the audio path test ran for good: Start only answered "Wait for the audio path test to finish" until V-COMMS was
    restarted."""
    event = getattr(getattr(sd, "_last_callback", None), "event", None)  # set when the last sample is through
    if event is None or event.wait(seconds + PATH_TEST_GRACE_S):
        sd.wait()  # closes the streams
        return True
    # A driver that delivers nothing may not let go of its stream either: that must not hold the test up as well
    closing = threading.Thread(target=sd.stop, daemon=True, name="vcomms-path-test-stop")
    closing.start()
    closing.join(2.0)
    return False


def _cable_other_end(out_info: Dict) -> Optional[Dict]:
    """The recording device a game listens to, for a virtual cable's playback device: the one with the same name and
    "Output" for "Input", or of the same driver (the name in brackets; the player may have renamed the device itself).
    VB-Audio's further cables are named "CABLE-A Input (VB-Audio Cable A)" and "Hi-Fi Cable Input (...)": looked for by
    "CABLE Output" alone, their other end was not found, or VB-CABLE's own was listened to, and a working setup failed."""
    recorders = [
        (other_end_match(out_info["name"], dev["name"]), {**dev, "index": idx}) for idx, dev in enumerate(sd.query_devices())
        if dev["max_input_channels"] > 0 and dev["hostapi"] == out_info["hostapi"]
    ]
    match, listener = max(recorders, key=lambda r: r[0], default=(0, None))
    return listener if match else None


def other_end_match(output: str, recorder: str) -> int:
    """How surely ``recorder`` is the end of the virtual cable ``output`` that a game listens to (0: it is not)."""
    def parts(label: str) -> Tuple[str, str]:
        name, _, driver = label.partition(" [")[0].strip().upper().partition("(")
        return name.strip(), driver.rstrip(") ")

    (name, driver), (rec_name, rec_driver) = parts(output), parts(recorder)
    wanted = re.sub(r"\bINPUT\b", "OUTPUT", name)
    if rec_name == wanted and rec_driver == driver:
        return 3
    if rec_name == wanted != name:
        return 2
    return int(bool(driver) and rec_driver == driver and "CABLE" in driver)


def run_audio_path_test(
    in_idx: int,
    out_idx: int,
    params: VoiceParameters,
    sample_rate: int = 48000,
    block_size: int = 256,
) -> Tuple[bool, List[str]]:
    """
    Verifies the full routing chain on real hardware, one stage at a time:
      1. Records 2 s from the selected mic and checks that it picks up sound.
      2. Runs that recording through the DSP chain and checks output and block timing.
      3. If the output is VB-CABLE (or another of VB-Audio's cables), plays a 1 kHz tone into "CABLE Input" while
         recording "CABLE Output" (what Valorant hears) and checks that the tone arrives.
    Must not run while the audio engine holds the devices.
    """
    if not SOUNDDEVICE_AVAILABLE:
        return False, [f"[FAIL] {sound_system_error or 'sounddevice library not installed.'}"]

    lines: List[str] = []
    passed = True

    def to_db(value: float) -> float:
        return max(-80.0, 20.0 * float(np.log10(value + 1e-12)))

    # 1. Microphone capture, with as many channels as the engine opens (up to 2): a headset that only talks on its
    # right channel is fine for the engine (it picks the live channel) and must not fail this test as "silent"
    keep_com_ready()
    try:
        mic_channels = min(2, max(1, int(sd.query_devices(in_idx)["max_input_channels"])))
    except Exception:
        mic_channels = 1
    rec = sd.rec(
        int(2.0 * sample_rate),
        samplerate=sample_rate,
        channels=mic_channels,
        dtype="float32",
        device=in_idx,
        extra_settings=wasapi_shared_settings(in_idx),
    )
    if not _take_finished(2.0):
        return False, ["[FAIL] Mic: it opened, but Windows delivers no sound from it. Replug the headset or pick another "
                       "microphone, then run the test again."]
    rec = np.asarray(rec, dtype=np.float32).reshape(len(rec), -1)
    if rec.shape[1] >= 2:
        layout = AudioEngineManager._mic_layout_for(rec[:, 0], rec[:, 1], -1)  # the same choice the callback makes
        mic = (rec[:, 0] + rec[:, 1]) * (1.0 if layout == 1 else 0.5)
    else:
        mic = rec[:, 0]
    mic = np.ascontiguousarray(mic, dtype=np.float32)
    mic_peak_db = to_db(float(np.max(np.abs(mic))))
    mic_rms_db = to_db(float(np.sqrt(np.mean(mic * mic))))
    if mic_peak_db < -50.0:
        passed = False
        lines.append(
            f"[FAIL] Mic: silent (peak {mic_peak_db:.1f} dBFS). Check the device and Windows mic privacy settings."
        )
    else:
        lines.append(f"[PASS] Mic: peak {mic_peak_db:.1f} dBFS, average {mic_rms_db:.1f} dBFS.")

    # 2. DSP chain on the recorded voice, under the conditions the audio callback has. Timed on an ordinary thread, a
    # block also waited for the window (which could keep the GIL for 5 ms at a time before the first Start) and for a
    # game on the same CPU: the slowest measured 5.4 to 6.3 ms on a PC where they take 1 ms in the callback, and the
    # test announced crackling. The timing takes a tenth of a second: a virus scan or a game loading just then failed the
    # test too, with a larger buffer as the advice. Too slow three times, half a second apart, is the PC
    hand_over_gil_quickly()
    n_blocks = len(mic) // block_size
    processed = np.zeros(n_blocks * block_size, dtype=np.float32)
    timings_ms = np.zeros(n_blocks)
    gate_open = np.zeros(n_blocks, dtype=bool)  # whether the noise gate let each block through
    deadline_ms = (block_size / sample_rate) * 1000.0
    p99 = math.inf
    for attempt in range(3):
        time.sleep(0.5 if attempt else 0.0)
        dsp = RealTimeDSPChain(sample_rate)
        dsp.update_parameters(params)
        with audio_thread_priority():
            for i in range(n_blocks):
                block = mic[i * block_size : (i + 1) * block_size]
                t0 = time.perf_counter()
                processed[i * block_size : (i + 1) * block_size] = dsp.process_block(block)
                timings_ms[i] = (time.perf_counter() - t0) * 1000.0
                gate_open[i] = dsp._gate_open
        p99 = min(p99, float(np.percentile(timings_ms, 99)))
        if p99 < deadline_ms:
            break

    # How much of the voice gets past the noise gate. The mic check passes from a -50 dBFS peak, but the gate judges a
    # block by its level, which for speech sits 12-20 dB under its peaks: a quiet microphone (a voice peaking at -44
    # dBFS) kept every preset's gate (-52 / -54 dB) shut on every word, the game heard digital silence, and the test
    # said PASS at every step. The loud part of the take (its blocks within 10 dB of the loudest) is what was said.
    gate_db = float(params.gate_threshold_db)
    let_through = 1.0
    loudest_db = -80.0
    if n_blocks and mic_peak_db >= -50.0:
        levels = np.sqrt(np.mean(np.square(mic[: n_blocks * block_size].reshape(n_blocks, block_size)), axis=1))
        loudest = float(levels.max())
        loudest_db = to_db(loudest)
        said = levels >= loudest * 10.0 ** (-10.0 / 20.0)
        let_through = float(np.mean(gate_open[said]))

    if not np.all(np.isfinite(processed)) or float(np.max(np.abs(processed))) > 0.90:
        passed = False
        lines.append("[FAIL] DSP: output contains invalid samples or exceeds the limiter ceiling.")
    elif p99 >= deadline_ms:
        passed = False
        lines.append(
            f"[FAIL] DSP: slowest blocks take {p99:.2f} ms, over the {deadline_ms:.2f} ms budget. "
            "Expect crackling; try a larger buffer size."
        )
    elif let_through < 0.5:
        passed = False
        cut = (
            "Nothing you said got through the noise gate"
            if let_through == 0.0
            else f"Only {let_through * 100:.0f}% of what you said got through the noise gate"
        )
        lines.append(
            f"[FAIL] DSP: {cut}: your microphone's level reached {loudest_db:.0f} dB at most, and the gate opens at "
            f"{gate_db:.0f} dB, so the game hears silence. Speak during the test; if you did, raise the microphone's "
            "volume in Windows Sound settings, or lower the noise gate threshold on the Voice page."
        )
    else:
        lines.append(f"[PASS] DSP: slowest blocks take {p99:.2f} ms of a {deadline_ms:.2f} ms budget.")

    # 3. VB-CABLE loopback (what the game actually receives)
    out_info = sd.query_devices(out_idx)
    if "VOICEMEETER" in out_info["name"].upper():
        lines.append(
            f"[SKIP] Cable: output '{out_info['name']}' is part of VoiceMeeter, which decides where your voice goes from "
            "there. In the game, pick the VoiceMeeter output that you send it to as the microphone."
        )
        return passed, lines
    if "CABLE" not in out_info["name"].upper():
        lines.append(
            f"[SKIP] Cable: output '{out_info['name']}' is not VB-CABLE, so the game-side check was skipped."
        )
        return passed, lines

    listener = _cable_other_end(out_info)
    if listener is None:
        lines.append(f"[FAIL] Cable: could not find the recording device that belongs to '{out_info['name']}' (for CABLE "
                     "Input it is CABLE Output). Turn it on in Windows' Sound settings, under More sound settings, Recording.")
        return False, lines
    cable_rec_idx, heard_on = listener["index"], listener["name"].partition("(")[0].strip()

    lead = int(0.25 * sample_rate)
    t = np.arange(int(1.5 * sample_rate), dtype=np.float32) / sample_rate
    tone = np.concatenate([np.zeros(lead, dtype=np.float32), 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)])
    out_ch = min(2, max(1, out_info["max_output_channels"]))
    captured = sd.playrec(
        np.tile(tone[:, None], (1, out_ch)).astype(np.float32),
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=(cable_rec_idx, out_idx),
        extra_settings=wasapi_shared_settings(out_idx),
    )
    if not _take_finished(len(tone) / sample_rate):
        lines.append("[FAIL] Cable: it opened, but Windows moves no sound through it. Restart the PC, or install VB-CABLE "
                     "again if this stays.")
        return False, lines
    captured = captured[:, 0]

    onset = np.flatnonzero(np.abs(captured) > 0.025)
    if onset.size == 0:
        lines.append(f"[FAIL] Cable: nothing arrived on '{heard_on}'. Check that the cable is enabled in Windows.")
        return False, lines

    segment = captured[onset[0] : onset[0] + sample_rate // 2]
    spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment))))
    peak_hz = float(np.argmax(spectrum)) * sample_rate / len(segment)
    level_db = to_db(float(np.sqrt(np.mean(segment * segment))))
    latency_ms = (onset[0] - lead) * 1000.0 / sample_rate
    if abs(peak_hz - 1000.0) > 20.0:
        passed = False
        lines.append(f"[FAIL] Cable: signal arrived but is distorted (strongest tone at {peak_hz:.0f} Hz).")
    else:
        lines.append(
            f"[PASS] Cable: test tone reached '{heard_on}' at {level_db:.1f} dBFS, "
            f"about {max(latency_ms, 0.0):.0f} ms after it was sent."
        )
    return passed, lines


# ============================================================================
# 5. VANGUARD-SAFE WIN32 GLOBAL HOTKEY THREAD (ZERO-HOOK RegisterHotKey API)
# ============================================================================

class Win32HotkeyListener(threading.Thread):
    """
    Global hotkeys through the Win32 RegisterHotKey API inside one dedicated OS message pump. It installs no
    WH_KEYBOARD_LL hook (it sees nothing but the combinations it registered, costs no CPU while idle and stays inside
    what Riot Vanguard accepts) and adds MOD_NOREPEAT, so holding a combination fires it once.

    ``bindings`` maps each hotkey id to ``(modifiers, virtual key)`` or None (Not set); the default is the factory set.
    ``callback_fn(hotkey_id)`` is called on this thread for every press: hand the id to your UI thread from there.

    Windows ties a registration to the thread that made it, so every RegisterHotKey / UnregisterHotKey call is made on
    this thread. Other threads change the bindings with ``apply`` / ``suspend`` / ``resume``: each queues a command and
    wakes the pump without waiting, and the outcome comes back through ``on_result(dict)``, also called on this thread
    (emit a Qt signal from it): ``{"token", "kind", "suspended", "table", "registered", "errors", "reverted", "error"}``.
    A change Windows refuses (another program owns the combination) is put back to the previous combination, and its
    id is listed in ``reverted``. ``registered`` maps each bound hotkey id to whether Windows accepts it right now.

    Every combination is also registered with the keys a player holds while moving (see ``hotkeys.held_variants``),
    under ids of their own that ``callback_fn`` never sees.
    """

    WM_HOTKEY = 0x0312
    WM_QUIT = 0x0012
    WM_COMMANDS = 0x8001  # WM_APP + 1: commands are waiting in the queue
    MOD_ALT = 0x0001
    MOD_CONTROL = 0x0002
    MOD_SHIFT = 0x0004
    MOD_NOREPEAT = 0x4000
    ERROR_HOTKEY_ALREADY_REGISTERED = 1409

    HK_PRESET_1 = 101  # Ctrl + Alt + F1 by default
    HK_PRESET_2 = 102  # Ctrl + Alt + F2
    HK_PRESET_3 = 103  # Ctrl + Alt + F3
    HK_PRESET_4 = 104  # Ctrl + Alt + F4
    HK_BYPASS   = 105  # Ctrl + Alt + F9
    HK_MUTE     = 106  # Ctrl + Alt + F10
    HK_AI_VOICE = 107  # not set by default
    HELD_ID = 1000     # the first combination of an action with Shift or Ctrl held is its id + 1000, the next + 2000 ...

    @staticmethod
    def default_table() -> Dict[int, Optional[Tuple[int, int]]]:
        return hk.to_table(hk.default_bindings())

    def __init__(self, callback_fn, bindings: Optional[Dict[int, Optional[Tuple[int, int]]]] = None, on_result=None):
        super().__init__(daemon=True, name="vcomms-hotkeys")
        self.callback_fn = callback_fn
        self.on_result = on_result
        self.thread_id: Optional[int] = None
        self.running = True
        self.registered: Dict[int, bool] = {}
        self.errors: Dict[int, int] = {}                 # last Win32 error per hotkey id that Windows refused
        self.last_error = ""                             # an unexpected exception while running a command (the pump survives it)
        self.ready = threading.Event()                   # set once the first registrations have been attempted
        self._wanted: Dict[int, Optional[Tuple[int, int]]] = dict(
            bindings if bindings is not None else self.default_table()
        )
        self._active: Dict[int, Tuple[int, int]] = {}    # what Windows currently has registered for this thread
        self._held: List[int] = []                       # ... and the ids registered for the same with Shift or Ctrl held
        self._suspended = False
        self._commands: "queue.SimpleQueue[tuple]" = queue.SimpleQueue()
        self._owner: Optional[int] = None
        self._user32 = None

    # ---- any thread ----------------------------------------------------------------------------------------
    def apply(self, bindings: Dict[int, Optional[Tuple[int, int]]], token=None, resume: bool = False) -> None:
        """Makes the registrations match ``bindings`` (``resume`` also ends a suspension)."""
        self._post(("apply", token, dict(bindings), resume))

    def suspend(self, token=None) -> None:
        """Unregisters everything (the bindings are remembered), so the combinations reach whoever is listening."""
        self._post(("suspend", token))

    def resume(self, token=None) -> None:
        self._post(("resume", token))

    def retry(self) -> None:
        """Tries the combinations Windows refused again. Only answers when it accepts one now."""
        self._post(("retry", None))

    def stop(self) -> None:
        self.running = False
        if sys.platform == "win32" and self.thread_id is not None and self._user32 is not None:
            self._user32.PostThreadMessageW(self.thread_id, self.WM_QUIT, 0, 0)

    def _post(self, command: tuple) -> None:
        self._commands.put(command)  # before looking at thread_id: run() drains the queue once it is up
        if sys.platform == "win32" and self.thread_id is not None and self._user32 is not None:
            self._user32.PostThreadMessageW(self.thread_id, self.WM_COMMANDS, 0, 0)

    # ---- this thread only ----------------------------------------------------------------------------------
    def _register(self, hk_id: int, combo: Tuple[int, int]) -> int:
        """0 when Windows accepted the combination, otherwise its Win32 error code."""
        if threading.get_ident() != self._owner:
            raise RuntimeError("hotkeys must be registered on the listener thread")
        mods, vk = combo
        if self._user32.RegisterHotKey(None, hk_id, mods | self.MOD_NOREPEAT, vk):
            self._active[hk_id] = combo
            self.errors.pop(hk_id, None)
            return 0
        error = ctypes.get_last_error() or 1
        self.errors[hk_id] = error
        return error

    def _unregister(self, hk_id: int) -> None:
        if threading.get_ident() != self._owner:
            raise RuntimeError("hotkeys must be unregistered on the listener thread")
        if self._active.pop(hk_id, None) is not None:
            self._user32.UnregisterHotKey(None, hk_id)

    def _sync(self) -> Dict[int, int]:
        """Brings the registrations in line with ``_wanted`` (none while suspended). Everything that changes is
        unregistered before anything new is registered, so two actions can swap combinations. Returns the Win32 error
        for every combination Windows refused."""
        refused: Dict[int, int] = {}
        self._drop_held()  # an action may be about to get a combination that one of these has
        for hk_id in list(self._active):
            if self._suspended or self._active[hk_id] != self._wanted.get(hk_id):
                self._unregister(hk_id)
        if not self._suspended:
            for hk_id, combo in self._wanted.items():
                if combo is not None and hk_id not in self._active:
                    error = self._register(hk_id, combo)
                    if error:
                        refused[hk_id] = error
        return refused

    def _drop_held(self) -> None:
        for held_id in self._held:
            self._user32.UnregisterHotKey(None, held_id)
        self._held.clear()

    def _add_held(self) -> None:
        """Walking (Shift) or crouched (Ctrl), a hotkey did nothing: Windows only reports the exact combination. So each
        is registered with those held too, unless another action uses that combination; one that another program has
        stays with it, and nobody needs to know."""
        if self._suspended:
            return
        taken = {combo for combo in self._wanted.values() if combo is not None}
        variants = [(variant, combo[0], hk_id + k * self.HELD_ID) for hk_id, combo in self._active.items()
                    for k, variant in enumerate(hk.held_variants(combo), start=1)]
        # Of two actions that could have a combination, the one with the fewest keys added to it, then with Shift added:
        # with preset 1 on F1 and mute on Ctrl+F1, Ctrl+F1 while walking is still the mute
        added = lambda v: v[0][0] ^ v[1]  # noqa: E731
        variants.sort(key=lambda v: (bin(added(v)).count("1"), added(v) != self.MOD_SHIFT))
        for variant, _mods, held_id in variants:
            if variant in taken:
                continue
            if self._user32.RegisterHotKey(None, held_id, variant[0] | self.MOD_NOREPEAT, variant[1]):
                self._held.append(held_id)
                taken.add(variant)

    def _retry(self) -> Tuple[bool, Dict[int, int]]:
        """Whether a combination that another program had is ours now, and the errors of those still refused. Nothing
        that works is touched meanwhile: no press gets lost."""
        gained, refused = False, {}
        for hk_id, combo in self._wanted.items():
            if combo is not None and hk_id not in self._active and not self._suspended:
                error = self._register(hk_id, combo)
                if error:
                    refused[hk_id] = error
                else:
                    gained = True
        if gained:
            self._drop_held()
            self._add_held()
        return gained, refused

    def _apply(self, table, resume: bool) -> Tuple[Dict[int, int], List[int]]:
        previous = dict(self._wanted)
        if resume:
            self._suspended = False
        for hk_id, entry in table.items():
            self._wanted[hk_id] = tuple(entry) if entry else None
        refused = self._sync()
        reverted: List[int] = []
        for hk_id in refused:
            if previous.get(hk_id) != self._wanted.get(hk_id):  # a change Windows refused: keep what worked before
                back = previous.get(hk_id)
                if back is not None and any(o != hk_id and c == back for o, c in self._wanted.items()):
                    # another action took that combination over in this same change (a profile load or Restore
                    # defaults moves several at once): Not set, rather than two actions on one combination
                    back = None
                self._wanted[hk_id] = back
                reverted.append(hk_id)
                if back is not None:
                    self._register(hk_id, back)
        return refused, reverted

    def _publish(self, token, kind: str, refused: Dict[int, int], reverted: List[int]) -> None:
        if not self._suspended:  # while suspended nothing is registered on purpose: that is not "taken by another app"
            self.registered = {i: (i in self._active) for i, combo in self._wanted.items() if combo is not None}
        if self.on_result is None:
            return
        try:
            self.on_result(
                {
                    "token": token,
                    "kind": kind,
                    "suspended": self._suspended,
                    "table": dict(self._wanted),
                    "registered": dict(self.registered),
                    "errors": dict(refused),
                    "reverted": list(reverted),
                    "error": self.last_error,
                }
            )
        except Exception:
            pass  # the listener must outlive a bug in the receiver

    def _run_commands(self) -> None:
        while True:
            try:
                command = self._commands.get_nowait()
            except queue.Empty:
                return
            kind, token = command[0], command[1]
            self.last_error = ""
            try:
                if kind == "retry":
                    gained, refused = self._retry()
                    if gained:
                        self._publish(token, kind, refused, [])
                    continue
                if kind == "apply":
                    refused, reverted = self._apply(command[2], command[3])
                elif kind == "suspend":
                    self._suspended = True
                    refused, reverted = self._sync(), []
                else:  # resume
                    self._suspended = False
                    refused, reverted = self._sync(), []
                self._add_held()
            except Exception as exc:  # a bug here must not end the message pump: the hotkeys would just stop working
                refused, reverted = {}, []
                self.last_error = f"{type(exc).__name__}: {exc}"
            self._publish(token, kind, refused, reverted)

    def _pressed(self, registered_id: int) -> None:
        try:
            self.callback_fn(registered_id % self.HELD_ID)
        except Exception:
            pass

    def run(self) -> None:
        if sys.platform != "win32":
            self.ready.set()
            return
        user32 = self._user32 = ctypes.WinDLL("user32", use_last_error=True)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        user32.RegisterHotKey.restype = wintypes.BOOL
        user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
        user32.UnregisterHotKey.restype = wintypes.BOOL
        user32.GetMessageW.argtypes = [ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT]
        user32.GetMessageW.restype = ctypes.c_int
        user32.PeekMessageW.argtypes = [
            ctypes.POINTER(wintypes.MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT, wintypes.UINT,
        ]
        user32.PeekMessageW.restype = wintypes.BOOL
        user32.PostThreadMessageW.argtypes = [wintypes.DWORD, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        user32.PostThreadMessageW.restype = wintypes.BOOL
        user32.TranslateMessage.argtypes = [ctypes.POINTER(wintypes.MSG)]
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(wintypes.MSG)]
        kernel32.GetCurrentThreadId.restype = wintypes.DWORD
        self._owner = threading.get_ident()

        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0x0400, 0x0400, 0)  # creates this thread's message queue first
        self.thread_id = int(kernel32.GetCurrentThreadId())

        refused = self._sync()
        self._add_held()
        self._publish(None, "startup", refused, [])
        self.ready.set()
        self._run_commands()  # anything queued before the pump existed

        while self.running:
            status = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
            if status == 0 or status == -1:
                break
            if msg.message == self.WM_HOTKEY:
                self._pressed(int(msg.wParam))
            elif msg.message == self.WM_COMMANDS:
                self._run_commands()
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

        self._drop_held()
        for hk_id in list(self._active):
            self._unregister(hk_id)


# ============================================================================
# 6. PROFILES, PRESET COPIES & DEFAULT DEVICE SELECTION (UI-agnostic helpers)
# ============================================================================

PROFILE_FILENAME = "tactical_voice_profile.json"  # auto-loaded from the folder the app is launched from


def preset_parameters(name: str) -> VoiceParameters:
    """A fresh, independent copy of a tactical preset's parameters."""
    return VoiceParameters(**asdict(TACTICAL_PRESETS[name]))


def fitted_pitch(params: VoiceParameters, voice_hz: float) -> Optional[float]:
    """The shift, in semitones, that takes a player who talks at ``voice_hz`` to where a voice with these formants sounds
    natural; None for a voice that aims at no pitch (Radio, KAY/O, Pitch Clean). The female voices went up by the same step
    for everybody: a man who talks at 80 Hz came out at 109 Hz on Female Natural and at 126 Hz on Female Cute, a man's
    voice with a woman's formants. Women talk at 165 to 255 Hz, around 200 on average. A shift of 12 semitones costs no
    quality over one of 5.5 (DNSMOS 3.4 for both)."""
    if params.formant_semitones >= 1.5 and params.pitch_semitones >= 2.0:
        target, least, most = np.interp(params.formant_semitones, (1.8, 2.4, 3.0, 3.3), (175.0, 200.0, 220.0, 240.0)), 2.0, 12.0
    elif params.formant_semitones <= -1.5 and params.pitch_semitones <= -2.0:
        target, least, most = 95.0, -7.0, -2.5
    else:
        return None
    return round(min(max(12.0 * math.log2(float(target) / voice_hz), least), most), 1)


def room_and_voice(params: VoiceParameters, heard: Sequence[Tuple[float, float, float]]) -> Tuple[float, float]:
    """How loud the player's room and their vowels are (dBFS). ``heard``: looks at a few seconds of talking, pauses
    included: the level, the level at the noise gate, and the pitch (0 where there was no voice). The room is what the
    quietest looks heard, by the louder ones of their blocks (mains hum swings by 20 dB from one to the next) but not by
    the loudest (a word may start right there)."""
    db = lambda level: 20.0 * math.log10(max(float(level), 1e-6))
    looks = sorted(heard)
    levels = [at_gate for _level, at_gate, _hz in looks]
    room = max(db(np.percentile(levels[: max(3, len(looks) * 15 // 100)], 85)) - 3.0, db(np.percentile(levels, 10)))
    said = np.array([at_gate for _level, at_gate, hz in looks if hz])
    voice = db(np.median(said[said >= 0.25 * np.percentile(said, 95)]))
    left = db(speech_left_by(params.hpf_cutoff_hz, params.lpf_cutoff_hz))
    return room - left, voice - left


def fitted_gate(threshold: float, room: float, voice: float) -> Tuple[float, bool]:
    """The noise gate threshold (dBFS) that lets this player's words through and keeps their room out, and whether it can
    do both. Speech goes through whole up to 16 to 18 dB under the level of its vowels (at 12 dB, 1 to 3% of it is cut),
    and the room's noise no longer opens the gate from 6 dB over its own level. A threshold with room on both sides stays
    as it is; otherwise it goes to the middle."""
    if room + 6.0 <= threshold <= voice - 16.0:
        return threshold, True
    lo, hi = PARAM_RANGES["gate_threshold_db"]
    gate = float(min(max(round(0.5 * ((room + 8.0) + (voice - 18.0))), lo), hi))
    return gate, gate >= room + 5.0


def fitted_boost(voice: float) -> float:
    """By how much (dB) to turn a voice up whose microphone is too quiet: Radio's overdrive had nothing to bite on, and the
    team heard a player at -45 dBFS a quarter as loud as the others. Up to the usual -26 dBFS, by 18 dB at most."""
    return 0.0 if voice > -32.0 else round(min(-26.0 - voice, 18.0), 1)


def prewarm_filter_designs(sample_rate: int = 48000, extra: Iterable[VoiceParameters] = ()) -> None:
    """
    Designs the filters every built-in preset (and any ``extra`` ones, such as the player's saved presets) needs, a
    few ms each, while nothing is running, so switching presets later, by hotkey in the middle of a match, only
    swaps a pointer instead of redesigning them.
    """
    chain = RealTimeDSPChain(sample_rate)
    for params in list(TACTICAL_PRESETS.values()) + list(extra):
        chain.prepare_parameters(params)


# Numbers a profile may set, and where they must lie. A value outside a range (or of the wrong type) is ignored and
# the current setting kept: profiles are hand-editable files, and a block size of 999999 or a 192 kHz rate (the
# pitch shifter's 36 ms window would no longer fit its delay line) must never reach the audio callback.
PROFILE_LIMITS: Dict[str, Tuple[float, float]] = {
    "sample_rate": (16000, 96000),
    "block_size": (32, MAX_BLOCK_SIZE),
    "monitor_volume": (0.0, 1.0),
}


# What a profile neither sets nor keeps: the two switches of the moment. A profile saved earlier, loaded in the middle
# of a match, opened the microphone of a player who had muted it, and one saved while muted (or bypassed) started V-COMMS
# silent (or with the untouched voice) at every launch, whatever the switch said at the last quit.
PROFILE_SKIPS = ("mic_muted", "bypass_effects")


def _is_number(value) -> bool:
    """A finite int or float that a float can hold. JSON integers have no size limit: a hand-edited profile with a
    400-digit number used to raise OverflowError at the first float() of it, out of load_profile_into, and the app
    never finished starting (the profile is loaded at every start) until the file was deleted."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:  # an int too large for a float
        return False


def _profile_value(name: str, current, value):
    """``value`` checked against the type (and limits) of the setting it replaces; ``current`` when it does not fit."""
    if isinstance(current, bool):
        return value if isinstance(value, bool) else current
    if isinstance(current, str):
        return value if isinstance(value, str) else current
    if not _is_number(value):
        return current
    lo, hi = PROFILE_LIMITS.get(name, (float("-inf"), float("inf")))
    if isinstance(current, int):
        if float(value) != int(value) or not lo <= value <= hi:
            return current
        return int(value)
    return float(min(max(float(value), lo), hi))


def _profile_params(raw: dict) -> VoiceParameters:
    """Voice parameters from a profile: missing ones take their defaults, every number is clamped to its slider."""
    params = VoiceParameters()
    if isinstance(raw.get("name"), str):
        params.name = raw["name"]
    for key, (lo, hi) in PARAM_RANGES.items():
        value = raw.get(key)
        if _is_number(value):
            setattr(params, key, float(min(max(float(value), lo), hi)))
    return params


PROFILE_MAX_BYTES = 1_000_000  # a profile has about 2 KB


def _read_profile(path: Path) -> Optional[dict]:
    """The contents of a profile, or None for a file that is none. Any JSON object passed for one: picking an exported
    preset (or another program's file) under "Load a profile" said "Profile loaded" and changed nothing. And never more
    than the limit is read: a MemoryError at a damaged, huge startup profile ended the app at every launch."""
    try:
        with open(path, "rb") as f:
            data = f.read(PROFILE_MAX_BYTES + 1)
        raw = json.loads(data.decode("utf-8-sig")) if len(data) <= PROFILE_MAX_BYTES else None
    except (OSError, ValueError, RecursionError):
        return None
    return raw if isinstance(raw, dict) and any(f.name in raw for f in fields(AppConfig)) else None


def load_profile_into(config: AppConfig, path: Path) -> bool:
    """
    Applies a saved JSON profile onto ``config`` in place (the audio engine keeps seeing the same object). Everything
    is checked first and then applied in one go: a file that cannot be read changes nothing, and a single bad value
    is skipped instead of leaving the settings half loaded.
    """
    raw = _read_profile(path)
    if raw is None:
        return False
    updates = {}
    for f in fields(AppConfig):
        if f.name in ("current_params", "hotkeys", *PROFILE_SKIPS) or f.name not in raw:
            continue
        updates[f.name] = _profile_value(f.name, getattr(config, f.name), raw[f.name])
    params_raw = raw.get("current_params")
    if isinstance(params_raw, dict) and params_raw:
        updates["current_params"] = _profile_params(params_raw)
    if isinstance(raw.get("hotkeys"), dict):  # a profile from before hotkeys could be changed has none: keep the current ones
        updates["hotkeys"] = hk.normalize_bindings(raw["hotkeys"])
    for name, value in updates.items():
        setattr(config, name, value)
    return True


def save_profile(config: AppConfig, path: Path) -> None:
    """Atomic, like the preset library and hotkeys.json: the old file stays whole until the new one is complete."""
    path = Path(path)
    data = json.dumps({k: v for k, v in asdict(config).items() if k not in PROFILE_SKIPS}, indent=2)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# How a virtual cable's playback device is told from the others, the best first (searched for in the name in capitals)
CABLE_PATTERNS = (r"^CABLE INPUT\b", r"\bCABLE.* INPUT\b", r"\(VB-AUDIO.*\bCABLE\b", r"\bVOICEMEETER.* INPUT\b")


def is_virtual_cable(label: str) -> bool:
    """Whether a playback device is a way into another program's microphone (VB-CABLE, VoiceMeeter and the like)."""
    return any(word in label.upper() for word in ("CABLE", "VOICEMEETER", "VIRTUAL"))


def _find_device(saved: str, entries: List[Tuple[int, str]], twins: Collection[str] = ()) -> Optional[int]:
    """Position of a saved device: its exact label first, then the first label that contains it; None when it is gone.
    (Containment alone would take "USB Headset" for a saved "Headset".)

    Last, the same device under Windows' other name for it: plugged into another USB port, "Microphone (HyperX Cloud
    III)" is listed as "Microphone (2- HyperX Cloud III)". That was a different device here: V-COMMS went to another
    microphone, or waited for the old name to come back for as long as the headset stayed in that port. Not for a name in
    ``twins`` (see twin_devices): with two such devices the other one is another microphone, not the same one moved."""
    if not saved:
        return None
    for i, (_, label) in enumerate(entries):
        if label == saved:
            return i
    contained = next((i for i, (_, label) in enumerate(entries) if saved in label), None)
    if contained is not None:
        return contained
    wanted = _without_port_number(saved)
    if wanted in twins:
        return None
    return next((i for i, (_, label) in enumerate(entries) if _without_port_number(label) == wanted), None)


def _without_port_number(label: str) -> str:
    return re.sub(r"\(\d+- ", "(", label)


def twin_devices(entries: List[Tuple[int, str]]) -> Set[str]:
    """The names, without the port's number, of devices that are listed twice: two of the same model, or two USB sound
    chips that both call themselves "USB Audio Device"."""
    names = [_without_port_number(label) for _, label in entries]
    return {name for name in names if names.count(name) > 1}


def _default_position(device_id: Optional[int], entries: List[Tuple[int, str]]) -> Optional[int]:
    """Position of Windows' default device in a list, unless it is missing or a virtual cable."""
    if device_id is None:
        return None
    return next((i for i, (idx, label) in enumerate(entries) if idx == device_id and "CABLE" not in label.upper()), None)


def pick_device_targets(
    config: AppConfig,
    inputs: List[Tuple[int, str]],
    outputs: List[Tuple[int, str]],
    default_input: Optional[int] = None,
    default_output: Optional[int] = None,
    twins: Collection[str] = (),
) -> Tuple[int, int, int]:
    """
    Which entries (positions in ``inputs`` / ``outputs``, not device ids) to preselect for mic, cable and monitor.
    A saved device name wins. Otherwise (nothing saved, or the saved device is unplugged) the mic is Windows' default
    recording device (``default_input``, a device id) and the monitor its default playback device, the ones the player
    set in Sound settings and talks into or listens on; the cable is the first "CABLE Input" (outputs are listed
    WASAPI-first, so that is the WASAPI endpoint). Without a usable default, the mic is the first input that is not a
    virtual cable and the monitor the first output that is neither the cable output nor another virtual cable: the
    order Windows lists devices in says nothing about which one is in use (a webcam's mic was picked over the headset
    the player had set as the default). Windows often lists "CABLE Output" as the very first recording device, and some
    players make it the default; taking it as the mic would feed the engine its own output (a feedback loop straight
    into the game's voice chat).
    """
    in_target = _find_device(config.input_device_name, inputs, twins)
    if in_target is None:
        in_target = _default_position(default_input, inputs)
    if in_target is None:
        in_target = next((i for i, (_, label) in enumerate(inputs) if "CABLE" not in label.upper()), 0)

    # VB-CABLE, else another of VB-Audio's cables ("CABLE-A Input", "Hi-Fi Cable Input"), else VoiceMeeter: with only one
    # of those installed the output was the speakers, and the player was told to get a virtual cable; so it was with one
    # they had given another name in Windows, which only the driver in brackets tells
    cable_idx = next((i for pattern in CABLE_PATTERNS for i, (_, label) in enumerate(outputs)
                      if re.search(pattern, label.upper())), None)
    out_target = _find_device(config.output_device_name, outputs, twins)
    if out_target is None:
        out_target = cable_idx if cable_idx is not None else 0

    mon_target = _find_device(config.monitor_device_name, outputs, twins)
    if mon_target is None:
        default_mon = _default_position(default_output, outputs)
        if default_mon is not None and default_mon != out_target:
            mon_target = default_mon
    if mon_target is None:
        others = [i for i in range(len(outputs)) if i != out_target]
        physical = [i for i in others if "CABLE" not in outputs[i][1].upper()]
        mon_target = (physical or others or [0])[0]

    return in_target, out_target, mon_target


# ============================================================================
# 7. AUTOMATED SELF-TEST, MEMORY AUDIT & LATENCY BENCHMARK SUITE
# ============================================================================

def run_production_self_test() -> int:
    """
    Executes automated unit tests, numerical stability checks, SPSC ring buffer wraps,
    Zero-Roll mirror contiguity checks, and a 1,000-block latency & memory leak audit.
    """
    print("=" * 72)
    print("V-COMMS // AUTOMATED SELF-TEST & REAL-TIME COMPLEXITY BENCHMARK")
    print("=" * 72)

    sr = 48000
    block_size = 256
    block_deadline_ms = (block_size / sr) * 1000.0
    dsp = RealTimeDSPChain(sample_rate=sr)

    # 1. Test Wait-Free SPSC Ring Buffer wrap-around & drift protection
    spsc = WaitFreeSpscRingBuffer(max_lag_samples=1024)
    test_in = np.linspace(-0.8, 0.8, block_size, dtype=np.float32)
    test_out = np.zeros(block_size, dtype=np.float32)
    for _ in range(120):  # Force multiple wrap-arounds across 16,384 boundary
        spsc.write(test_in, gain=0.5)
        spsc.read_into(test_out)
    assert np.allclose(test_out, test_in * 0.5, atol=1e-6), "SPSC Ring Buffer wrap-around failed!"
    spsc.reset()
    spsc.write(test_in)
    peeked = spsc.peek_chunk(block_size)
    assert np.allclose(peeked, test_in, atol=1e-6), "peek_chunk failed!"
    assert spsc.available_read() == block_size, "peek_chunk modified read cursor!"
    spsc.advance_read(block_size)
    assert spsc.available_read() == 0, "advance_read failed!"
    print("[PASS] WaitFreeSpscRingBuffer: Wrap-around, drift guard & peek/advance verified.")

    # 2. Test ZeroRollMirrorBuffer contiguity & exact sample order
    mirror = ZeroRollMirrorBuffer(window_size=1024)
    stream_Reference = np.arange(3000, dtype=np.float32)
    for i in range(0, 3000, 250):
        view = mirror.push_and_get_view(stream_Reference[i : i + 250])
        assert view.flags["C_CONTIGUOUS"], "ZeroRollMirrorBuffer view is not C-contiguous!"
    assert np.array_equal(view, stream_Reference[-1024:]), "ZeroRollMirrorBuffer sample mismatch!"
    print("[PASS] ZeroRollMirrorBuffer: O(1) C-contiguous sliding window verified.")

    # 3. Benchmark all 4 Tactical Presets + Memory Allocation Audit
    t = np.arange(block_size, dtype=np.float32) / sr
    synth_voice = (0.35 * np.sin(2.0 * np.pi * 140.0 * t) + 0.15 * np.sin(2.0 * np.pi * 420.0 * t)).astype(
        np.float32
    )

    # Verify zero heap allocation during block processing
    tracemalloc.start()
    for preset_name, preset_params in TACTICAL_PRESETS.items():
        dsp.update_parameters(preset_params)
        for _ in range(20):
            _ = dsp.process_block(synth_voice, use_onnx=False)
    snap_before = tracemalloc.take_snapshot()
    for _ in range(50):
        _ = dsp.process_block(synth_voice, use_onnx=False)
    snap_after = tracemalloc.take_snapshot()
    tracemalloc.stop()
    import gc
    gc.collect()
    only_engine = [tracemalloc.Filter(True, __file__)]
    retained = sum(
        stat.size_diff
        for stat in snap_after.filter_traces(only_engine).compare_to(snap_before.filter_traces(only_engine), "lineno")
    )
    assert retained < 16 * 1024, f"DSP chain retained {retained} bytes over 50 blocks (memory leak)!"
    print(f"[PASS] Memory audit: {max(retained, 0)} bytes retained by the DSP chain over 50 blocks.")

    timings_ms: List[float] = []
    for preset_name, preset_params in TACTICAL_PRESETS.items():
        dsp.update_parameters(preset_params)
        # Warm up caches
        for _ in range(20):
            _ = dsp.process_block(synth_voice, use_onnx=False)

        with audio_thread_priority():  # as in the callback: a game's work is not part of the time a block takes
            for _ in range(250):
                t0 = time.perf_counter()
                out = dsp.process_block(synth_voice, use_onnx=False)
                timings_ms.append((time.perf_counter() - t0) * 1000.0)

                assert out.dtype == np.float32, f"{preset_name} output dtype is not float32!"
                assert np.all(np.isfinite(out)), f"{preset_name} produced NaN/Inf!"
                assert float(np.max(np.abs(out))) <= 0.90, f"{preset_name} exceeded -1.0 dBFS limiter ceiling!"
        print(f"[PASS] Preset '{preset_name}': 250 blocks clean | Max Peak: {np.max(np.abs(out)):.3f}")

    arr_ms = np.array(timings_ms)
    p50 = float(np.percentile(arr_ms, 50))
    p95 = float(np.percentile(arr_ms, 95))
    p99 = float(np.percentile(arr_ms, 99))
    duty_cycle = (p50 / block_deadline_ms) * 100.0

    print("-" * 72)
    print(f"Hardware Block Deadline (256 spl @ 48kHz) : {block_deadline_ms:.2f} ms")
    print(f"Callback Execution Latency (P50 Median)   : {p50:.3f} ms ({duty_cycle:.1f}% duty cycle)")
    print(f"Callback Execution Latency (P95)          : {p95:.3f} ms")
    print(f"Callback Execution Latency (P99)          : {p99:.3f} ms")
    print("=" * 72)
    assert p99 < block_deadline_ms, "P99 callback time exceeded hardware buffer deadline!"
    print("ALL PRODUCTION CHECKS PASSED.")
    return 0


def _cpu_sets() -> List[Tuple[int, int, int]]:
    """(logical processor, last-level cache, efficiency class) of every CPU, as Windows describes them; [] if it does
    not, or on a PC with several processor groups (more than 64 threads), where one mask cannot name them all."""
    query = ctypes.WinDLL("kernel32").GetSystemCpuSetInformation
    query.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), wintypes.HANDLE, ctypes.c_ulong]
    query.restype = wintypes.BOOL
    size = ctypes.c_ulong(0)
    query(None, 0, ctypes.byref(size), None, 0)
    if not size.value:
        return []
    buf = ctypes.create_string_buffer(size.value)
    if not query(buf, size, ctypes.byref(size), None, 0):
        return []
    cpus, at = [], 0
    while at + 20 <= size.value:
        entry_size, kind, _id, group, cpu, _core, cache, _numa, efficiency = struct.unpack_from("<IIIHBBBBB", buf, at)
        if kind == 0:  # CpuSetInformation
            if group != 0:
                return []
            cpus.append((cpu, cache, efficiency))
        if entry_size < 20:
            break
        at += entry_size
    return cpus


def background_cpus(cpus: List[Tuple[int, int, int]]) -> List[int]:
    """The logical processors V-COMMS keeps to: up to four efficiency cores, which leaves the performance cores to the
    game. [] when there are none to choose, and Windows places the threads. (The last four, or two, threads were taken
    for the E-cores on every CPU. On one with equal cores, a Ryzen for example, that is one or two cores the game runs
    on as well, and the voice, the window and the AI's CPU work were confined to them.)"""
    if not cpus:
        return []
    fastest = max(c[2] for c in cpus)
    slower = [c for c in cpus if c[2] < fastest]
    # The low-power island of a Core Ultra (two slow cores outside the shared cache) is not for real-time work
    main_caches = {c[1] for c in cpus if c[2] == fastest}
    near = [c for c in slower if c[1] in main_caches]
    if len(near) >= 2:
        slower = near
    if len(slower) < 2:
        return []
    best = max(c[2] for c in slower)  # (three kinds of cores: the quicker of the two slower ones, if there are enough)
    if sum(c[2] == best for c in slower) >= 2:
        slower = [c for c in slower if c[2] == best]
    return sorted(c[0] for c in slower)[-4:]


def configure_windows_process_isolation() -> None:
    """Raises the process's priority and, on a CPU that has efficiency cores, keeps it to a few of those."""
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL
        kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        kernel32.SetProcessAffinityMask.restype = wintypes.BOOL

        handle = kernel32.GetCurrentProcess()

        ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000
        kernel32.SetPriorityClass(handle, ABOVE_NORMAL_PRIORITY_CLASS)

        mask = sum(1 << cpu for cpu in background_cpus(_cpu_sets()))
        if mask:
            kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask))
    except Exception:
        pass
