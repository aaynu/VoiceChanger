"""
EngineBridge: the only door between the Fluent UI and the audio engine.

The bridge is a QObject that lives on its own thread (see ``start()``), owns ``engine.AudioEngineManager`` and the
Win32 hotkey listener, and talks to the UI exclusively through Qt signals and slots carrying plain Python values:

  UI -> bridge   slots such as ``apply_preset(str)`` and ``set_param(str, float)``; the window connects them to
                 pyqtSignals declared on the views. The views never import the engine or call the bridge.
  bridge -> UI   signals such as ``status_updated(dict)`` and ``params_changed(dict)``; the window connects them to
                 slots on the views (``update_status(data: dict)`` and friends).

The real-time audio callback never touches Qt: it overwrites a few plain numbers, and a ~30 Hz QTimer on the bridge
thread reads them (``AudioEngineManager.read_telemetry``) and emits ``status_updated``.
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import re
import shutil
import threading
import time
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from PyQt6.QtCore import QObject, QThread, QTimer, pyqtSignal, pyqtSlot

import appdata
import applog
import diagnostics
import engine as eng
import hotkeys as hk
import presets as pr
import reporting
import winintegration as wi

TELEMETRY_INTERVAL_MS = 33      # ~30 Hz meters and latency readout
LITE_TELEMETRY_INTERVAL_MS = 100  # Lite mode: 10 Hz is plenty for the numbers and bars, and a third of the painting
PARAM_FLUSH_INTERVAL_MS = 25    # slider drags are coalesced to at most ~40 snapshot rebuilds per second
VOICE_SAVE_DELAY_MS = 1000      # slider moves are kept for the next run once they settle, not at every flush
MONITOR_FADE_OUT_MS = 150      # Hear Myself off: the monitor stream stays open this long, so its fade-out is heard
AUDIO_WATCHDOG_INTERVAL_MS = 1000  # how often a running engine is checked for a stream that stopped calling back
HOTKEY_RETRY_INTERVAL_MS = 20_000  # how often a hotkey that another program had is tried again
MIC_SILENT_AFTER_S = 15.0      # that long without any sound from the microphone since the start: it is muted, or blocked
DROPOUT_WINDOW_S = 60.0        # over this long, this many dropouts, in this many different seconds: the voice crackles (a
DROPOUTS_HEARD = 12            # map being loaded makes several at once, and is over)
DROPOUT_SECONDS = 8
GATE_LOOK_MS = 100             # how often the noise gate is looked at after a start, until enough of the voice was heard:
GATE_LOOKS = 40                # that often a vowel was there (6 to 8 s of talking)
ROOM_LOOKS = 100               # ... and until the room alone was heard this often (10 s of nobody talking)
LOUD_LOOKS = 400               # a voice that is turned up is followed, over this many vowels (a minute of talking)
FIT_LOOK_MS = 50               # Fit to my voice: how often it looks at the pitch,
FIT_LOOKS = 40                 # until it has heard this many vowels (3 to 5 s of talking),
FIT_WAIT_S = 20.0              # or for this long
EFFECTS_DEAD_S = 0.5           # the voice effects failed on every block for that long: they do not recover by themselves
EFFECTS_RENEW_S = 60.0         # failing again this soon after a renewal: that did not help
AUDIO_LOST_AFTER_S = 3.0       # that long without a callback (normally one every ~5 ms): the device is gone
# Once the device is gone the engine is started again by itself, on the same devices only (never quietly onto another
# microphone), as soon as they are back: tried this many seconds apart, then every 30 s until it works or the player
# starts or picks something by hand
AUDIO_RETRY_S = (2.0, 4.0, 8.0, 15.0, 30.0)
AI_RESTART_MIN_S = 60.0        # an AI voice that breaks again this soon after its model was loaded again stays off
HOTKEY_CAPTURE_TIMEOUT_MS = 15000  # safety net: hotkeys are switched off while a new one is being picked, never for longer

BLOCK_SIZES = (128, 256, 512)
DEVICE_ROLES = ("input", "output", "monitor")
FLAG_NAMES = ("bypass_effects", "mic_muted", "hear_myself", "enable_onnx", "lite_mode", "stability_buffer", "quick_ai")
PARAM_NAMES = tuple(f for f in eng.VoiceParameters.__dataclass_fields__ if f != "name")

# What the UI shows for each preset: (one-line description, Fluent icon name). The DSP numbers live in
# engine.TACTICAL_PRESETS.
PRESET_META = {
    "Deep Shadow (Omen)": ("Sub-harmonic pitch and formant drop with a dark, roomy tail.", "QUIET_HOURS"),
    "Tactical Comms (Radio)": ("Tight 420 Hz to 2.9 kHz band-pass with an overdriven comms crunch.", "MEGAPHONE"),
    "Cybernetic Agent (KAY/O)": ("Phase-continuous 52 Hz ring modulator with a shifted vocal tract.", "ROBOT"),
    "Pitch Clean (Up / Helium-Lite)": ("Clean upward pitch and formant shift. No grit.", "UP"),
    "Female Natural (Clear)": ("Everyday female pitch with a clean, slightly warm top.", "PEOPLE"),
    "Female Bright (Young)": ("Higher and brighter, with a lifted vocal tract.", "BRIGHTNESS"),
    "Female Husky (Low)": ("Low alto with a dark, breathy grain. Closest to real female formants.", "MICROPHONE"),
    "Female Cute (Airy)": ("High, light and airy, with a touch of room.", "HEART"),
}
FEMALE_PRESETS = tuple(name for name in eng.TACTICAL_PRESETS if name.startswith("Female "))

# The Settings rows of the two switch hotkeys (the four preset hotkeys are described by the presets they select).
SWITCH_HOTKEYS = {
    "bypass": ("Bypass toggle", "Instant passthrough to your raw natural voice.", "SPEED_OFF"),
    "mute": ("Hardware mute toggle", "Zero-fills the output buffer instantly.", "MUTE"),
    # The AI voice could only be switched in the window: leaving a fullscreen match to try it, or to go back to a preset
    "ai_voice": ("AI voice toggle", "Switches your AI voice model on or off. Not set until you pick one.", "ROBOT"),
}


# What the app keeps between runs by itself, in settings.ini (key, AppConfig field, type): the Devices page's choices
# and the Performance switches. Nothing kept them unless the player saved a JSON profile over the startup one, so every
# launch (Start with Windows included) went back to the first microphone Windows lists, the default buffer, Hear Myself
# off and Lite mode off: a USB headset's mic had to be picked again every time, and the voice went out on the laptop's
# built-in mic until it was; an older PC ran without Lite mode or the Stability buffer until the player noticed, while
# the theme and Mica on the same Settings page were kept. The last choice wins over the startup profile's (that is a
# snapshot from whenever it was saved); loading a profile applies its own. Only a device the player picked is kept: one
# the app fell back to while theirs was unplugged is not, so the headset is picked again by itself once it is back.
REMEMBERED = (
    ("devices/input", "input_device_name", str),
    ("devices/output", "output_device_name", str),
    ("devices/monitor", "monitor_device_name", str),
    ("devices/block_size", "block_size", int),
    ("monitor/hear_myself", "hear_myself", bool),
    ("monitor/volume", "monitor_volume", float),
    ("performance/lite_mode", "lite_mode", bool),
    ("performance/stability_buffer", "stability_buffer", bool),
    # the AI voice model picked last, offered again (the AI voice itself starts off: loading it takes seconds)
    ("ai/model_path", "onnx_model_path", str),
    ("ai/quick", "quick_ai", bool),
)


# The voice as the player left it: the preset picked and every slider moved since, kept together (a preset name
# without its sliders, or sliders without the preset they started from, is not restored).
VOICE_PRESET_KEY = "voice/preset"
VOICE_PARAMS_KEY = "voice/params"
# The noise gate the player set by hand: it belongs to their mic and room, so every built-in preset plays with it
VOICE_GATE_KEY = "voice/noise_gate"
# The pitch the player talks at (Hz), measured by Fit to my voice: every built-in voice that aims at a pitch is fitted to it
VOICE_PITCH_KEY = "voice/own_pitch_hz"
# How much the voice is turned up, and the microphone that is so quiet: [name, dB]
VOICE_BOOST_KEY = "voice/own_boost"
FIT_TOLD_KEY = "voice/fit_suggested"  # the player was told once that Fit to my voice would suit them

# Whether the player left the audio engine running: the next launch starts it again (see _resume_engine). Only Start
# and Stop change it; quitting, signing out and a device that stops responding leave it as it was.
ENGINE_RUNNING_KEY = "engine/running"
# The microphone and the output it ran on: the next launch waits for them, also when the player never picked any
LAST_DEVICE_KEYS = (("engine/last_input", "input"), ("engine/last_output", "output"))
SEEN_INPUTS_KEY = "engine/inputs"  # all microphones that were there then: any other is new (see _follow_new_devices)

# Whether the player left the AI voice on: the next launch switches it on again once its model has loaded (see
# _resume_ai_voice). Not restored into the config directly: the AI voice without its model is silence.
AI_VOICE_KEY = "ai/enabled"

# Microphones that are silent until somebody talks (see _check_mic_sound), as a JSON list
QUIET_MICS_KEY = "devices/quiet_microphones"
# The microphone and the noise gate the player was last told about: the noise of the room goes through
NOISE_TOLD_KEY = "devices/noise_told"

# The devices that have been connected twice (see engine.twin_devices), as a JSON list
TWINS_KEY = "devices/twins"


def _remembered_value(raw, kind):
    """A value read back from settings.ini (where everything is text) as ``kind``, or None when it is not one."""
    if isinstance(raw, kind) and not (kind is int and isinstance(raw, bool)):
        return raw
    if not isinstance(raw, str):  # (a hand-edited value with a comma in it reads back as a list)
        return None
    text = raw.strip()
    if kind is bool:
        return {"true": True, "false": False}.get(text.lower())
    try:
        return kind(text)
    except (ValueError, OverflowError):
        return None


def _split_preset_name(name: str):
    """'Deep Shadow (Omen)' -> ('Deep Shadow', 'Omen')."""
    m = re.match(r"^(.*?)\s*\((.*)\)\s*$", name)
    return (m.group(1), m.group(2)) if m else (name, "")


def _short_device_name(label: str) -> str:
    """'Microphone (USB) [Windows WASAPI]' -> 'Microphone (USB)'."""
    return re.sub(r"\s*\[[^\]]*\]$", "", label)


def _summary(p: eng.VoiceParameters) -> str:
    """The few settings that make a custom preset sound the way it does, for its tile."""
    bits = []
    if abs(p.pitch_semitones) >= 0.05:
        bits.append(f"Pitch {p.pitch_semitones:+.1f} st")
    if abs(p.formant_semitones) >= 0.05:
        bits.append(f"Formant {p.formant_semitones:+.1f} st")
    if p.ring_mod_hz >= 0.5 and p.ring_mod_mix >= 0.005:
        bits.append(f"Ring mod {p.ring_mod_hz:.0f} Hz")
    if p.drive_db >= 0.05:
        bits.append(f"Drive {p.drive_db:.1f} dB")
    if p.reverb_mix >= 0.005:
        bits.append(f"Reverb {p.reverb_mix * 100:.0f}%")
    return ", ".join(bits[:3]) or "Plain voice, no effects."


class _AiLoad:
    """One AI voice model loading on a thread of its own (EngineBridge._start_ai_load)."""

    def __init__(self, path: str, done: Callable[["_AiLoad", bool, str], None]):
        self.path = path
        self.done = done        # called on the bridge thread with the result
        self.wanted = True      # the player still wants the AI voice on when it is ready
        self.result = (False, "")
        self.thread: Optional[threading.Thread] = None


class SliderValues(dict):
    """{voice parameter: value} for the window. ``moves`` is how many of the window's slider moves had arrived here when it
    was written: one made since is still on its way, and its slider must not go back to the value it had before."""

    def __init__(self, values: dict, moves: int):
        super().__init__(values)
        self.moves = moves


class EngineBridge(QObject):
    # ---- bridge -> UI --------------------------------------------------------------------------------------
    ready = pyqtSignal()                  # initial state has been published
    catalog_ready = pyqtSignal(object)    # {"hotkeys": [...], "onnx_available": bool, "preset_rules": {...}, ...}
    presets_changed = pyqtSignal(object)  # {"presets": [tile data], "custom_names": [str]}: built-ins, then the player's own
    preset_changed = pyqtSignal(str)      # active preset name
    params_changed = pyqtSignal(object)   # {voice parameter: value}
    fit_state = pyqtSignal(object)        # {"running": bool, "heard": 0..1}: Fit to my voice listens to the player
    flags_changed = pyqtSignal(object)    # {bypass_effects, mic_muted, hear_myself, enable_onnx, monitor_volume}
    devices_changed = pyqtSignal(object)  # {"inputs": [(id, label)], "outputs": [...], "selected": {role: id}, ...}
    engine_state_changed = pyqtSignal(object)  # {"state": stopped|starting|running|error, "text": str, ...}
    status_updated = pyqtSignal(object)   # ~30 Hz: meters, DSP time, load, estimated round trip
    path_test_state = pyqtSignal(object)  # {"running": bool}
    path_test_finished = pyqtSignal(object)    # {"passed": bool, "steps": [{"status", "stage", "text"}]}
    onnx_changed = pyqtSignal(object)     # {"available", "enabled", "path", "message"}
    hubert_download_requested = pyqtSignal(str)   # path of model waiting for HuBERT base model
    profile_changed = pyqtSignal(object)  # {"path": str, "autoloaded": bool}
    hotkeys_changed = pyqtSignal(object)  # {"items": [{id, text, bound, registered, conflict}], "all_default": bool}
    hotkey_capture_ready = pyqtSignal(str)  # action id: every hotkey is switched off, so the page can listen for keys
    notify = pyqtSignal(object)           # {"level": success|info|warning|error, "title": str, "text": str}
    report_ready = pyqtSignal(object)     # {"diagnostics": str, "wait_s": int, "sending": bool}: the form can be opened
    report_finished = pyqtSignal(object)  # reporting.submit() result: sent | fallback | rate_limited

    # ---- internal (emitted from other threads, delivered on the bridge thread) -------------------------------
    _hotkey_pressed = pyqtSignal(int)
    _hotkey_result = pyqtSignal(object)   # the listener thread's answer to apply / suspend / resume
    _path_test_done = pyqtSignal(object)
    _report_done = pyqtSignal(object)
    _ai_loaded = pyqtSignal(object)       # an _AiLoad whose thread has finished
    _shutdown_requested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self._thread = QThread()
        self._thread.setObjectName("vcomms-engine-bridge")
        self.moveToThread(self._thread)
        self._thread.started.connect(self._initialize)
        self._hotkey_pressed.connect(self._on_hotkey)
        self._hotkey_result.connect(self._on_hotkey_result)
        self._path_test_done.connect(self._on_path_test_done)
        self._report_done.connect(self._on_report_done)
        self._ai_loaded.connect(self._on_ai_loaded)
        self._shutdown_requested.connect(self._shutdown)

        self.config: eng.AppConfig = eng.AppConfig()
        self.engine: Optional[eng.AudioEngineManager] = None
        self._hotkeys: Optional[eng.Win32HotkeyListener] = None
        self._hk_registered: Dict[str, Optional[bool]] = {}   # action id -> does Windows accept its combination?
        self._hk_conflicts: Dict[str, str] = {}               # action id -> why the last change was refused
        self._hk_pending: Dict[int, dict] = {}                # command token -> what to do with the answer
        self._hk_tokens = itertools.count(1)
        self._hk_file_unreadable = False                      # hotkeys.json exists but is not a hotkeys file
        self._hk_suspended = False                            # a hotkey is being picked: nothing is registered
        self._hk_baseline: Dict[str, str] = hk.default_bindings()  # what is on disk (or was loaded at start)
        self._hk_watchdog: Optional[QTimer] = None
        self._hk_retry: Optional[QTimer] = None
        self._audio_watchdog: Optional[QTimer] = None
        self._mic_silence_told = ""  # the microphone just said to send only silence, until it does send something
        self._effects_renewed_at = -1e9  # when the effects were last started afresh
        self._effects_dead_told = False
        self._gate_timer: Optional[QTimer] = None  # runs until the noise gate has been judged (see _look_at_gate)
        self._gate_start = 0.0  # the start of the engine it looks at
        self._gate_floor, self._gate_kept, self._gate_through, self._gate_skip = 1.0, 0, 0, 0
        self._gate_room, self._gate_noisy = 0, 0  # looks at the room alone, and those with the gate open
        self._gate_pitches: List[float] = []  # the pitch at each look that got through
        self._gate_cut_off = 0  # ... and how many of those the microphone cut off at full scale
        self._loud_told = ""  # the microphone it told about last
        self._talks_at = 0.0  # what the player talks at (Hz), once enough of them was heard
        self._gate_told: Optional[Tuple[str, float]] = None  # the microphone and the threshold it told about last
        self._dropouts: deque = deque()  # (when, how many) of the last minute
        self._dropouts_seen = 0  # counted since the engine's start
        self._dropouts_start = 0.0
        self._dropouts_told = False
        self._mic_told_at = -1.0  # the start of the engine for which that was said
        self._audio_strikes = 0  # consecutive watchdog checks that found the stream silent
        self._recovering = False  # the device stopped: waiting for it to come back, to start the engine again
        self._ai_load: Optional[_AiLoad] = None  # the AI voice model being loaded
        self._ai_load_next: Optional[_AiLoad] = None  # picked while that one was loading
        self._ai_slow_said = ""  # the model this PC was reported to be too slow for
        self._quick_said = False  # it was said that the quicker AI voice is too much for this PC
        self._ai_restarts = 0  # how often a broken AI voice was loaded again (for the problem report)
        self._ai_restarted_at = -math.inf  # time.monotonic() when a broken AI voice was last loaded again
        self._ai_voice_kept = False  # the AI voice was on when V-COMMS last closed (see _resume_ai_voice)
        self._recover_tries = 0
        self._dead_starts = 0  # starts in a row whose streams opened but never delivered any sound
        self._recover_at = 0.0  # time.monotonic() of the next try
        self._monitor_strikes = 0  # the same for the Hear Myself stream
        self._inputs: List = []
        self._outputs: List = []
        self._selected: Dict[str, Optional[int]] = {r: None for r in DEVICE_ROLES}
        self._pending: Dict[str, float] = {}
        self._moves = 0  # slider moves that arrived from the window (see SliderValues)
        self._volume_moves = 0  # the same for the volume of Hear Myself
        self._path_test_running = False
        self._running_block_size = self.config.block_size
        self._offered_block_sizes = tuple(BLOCK_SIZES)  # what the Devices page's buffer box lists (see _devices_payload)
        self._profile_path = appdata.profile_path()  # %APPDATA%\V-COMMS; presets sit next to it
        self._profile_autoloaded = False
        self._library = pr.PresetLibrary(self._profile_path.with_name(pr.LIBRARY_FILENAME))  # next to the profile
        self._report_limiter = reporting.RateLimiter()
        self._report_sending = False
        self._flush_timer: Optional[QTimer] = None
        self._telemetry_timer: Optional[QTimer] = None
        self._callback_errors_logged = 0  # muted-block count already written to the log
        self._twins: set = set()  # names more than one device had at the same time (see engine.twin_devices)
        self._settings = None  # settings.ini (made on the bridge thread): what is remembered between runs
        self._voice_restored = False  # the voice came from settings.ini (it wins over the startup profile's)
        self._stand_ins: Dict[str, Tuple[str, str]] = {}  # role -> the missing device, and the one a start by hand used
        self._awaited: Dict[str, str] = {}  # role -> the device used last, not there at launch and never picked by hand
        self._seen_outputs: List[str] = []  # the outputs at the last start
        self._auto_monitor = ""  # the headphones Hear Myself uses because Windows does, not because they were picked
        self._own_gate: Optional[float] = None  # the noise gate set by hand, for every built-in preset (dBFS)
        self._own_pitch: Optional[float] = None  # what the player talks at (Hz), see fit_voice
        self._own_boost: Tuple[str, float] = ("", 0.0)  # the quiet microphone, and how much its voice is turned up (dB)
        self._loud_looks: deque = deque(maxlen=LOUD_LOOKS)  # how loud its last vowels were
        self._fit_timer: Optional[QTimer] = None
        self._fit_heard: List[Tuple[float, float, float]] = []  # (level, level at the gate, pitch or 0) of each look
        self._fit_until, self._fit_floor, self._fit_skip = 0.0, 1.0, 0
        self._voice_timer: Optional[QTimer] = None

    # ======================================================================================================
    # lifecycle (call from the GUI thread)
    # ======================================================================================================

    def start(self) -> None:
        self._thread.start()

    def request_shutdown(self, timeout_ms: int = 5000) -> None:
        """Stops hotkeys and audio on the bridge thread and waits for it to finish."""
        if self._thread.isRunning():
            self._shutdown_requested.emit()
            self._thread.wait(timeout_ms)

    @pyqtSlot()
    def _initialize(self) -> None:
        cfg = self.config
        self._profile_autoloaded = self._profile_path.is_file() and eng.load_profile_into(cfg, self._profile_path)
        saved = hk.load_store()
        self._hk_file_unreadable = saved is None and hk.store_path().exists()
        if saved is not None:
            cfg.hotkeys = saved  # the player's last choice in Settings wins over the hotkeys inside the startup profile
        self._hk_baseline = dict(cfg.hotkeys)
        self._settings = appdata.qsettings()
        self._restore_remembered()
        self.engine = eng.AudioEngineManager(cfg)
        self._library.load()
        # so a preset hotkey (or a click on a saved preset) never has to design filters mid-game
        eng.prewarm_filter_designs(cfg.sample_rate, extra=self._library.items.values())

        self._flush_timer = QTimer(self)
        self._flush_timer.setSingleShot(True)
        self._flush_timer.setInterval(PARAM_FLUSH_INTERVAL_MS)
        self._flush_timer.timeout.connect(self._flush_params)
        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(TELEMETRY_INTERVAL_MS)
        self._telemetry_timer.timeout.connect(self._tick)
        self._voice_timer = QTimer(self)
        self._voice_timer.setSingleShot(True)
        self._voice_timer.setInterval(VOICE_SAVE_DELAY_MS)
        self._voice_timer.timeout.connect(self._remember_voice)
        self._apply_lite()

        if self._profile_autoloaded or self._voice_restored:
            self.engine.dsp.update_parameters(cfg.current_params)
        elif cfg.active_preset in eng.TACTICAL_PRESETS:
            cfg.current_params = eng.preset_parameters(cfg.active_preset)
            self.engine.dsp.update_parameters(cfg.current_params)
        self._scan_devices()

        self._hk_watchdog = QTimer(self)
        self._hk_watchdog.setSingleShot(True)
        self._hk_watchdog.setInterval(HOTKEY_CAPTURE_TIMEOUT_MS)
        self._hk_watchdog.timeout.connect(self._hotkey_capture_timed_out)
        self._audio_watchdog = QTimer(self)  # not tied to the meters: it keeps watching while the window is in the tray
        self._audio_watchdog.setInterval(AUDIO_WATCHDOG_INTERVAL_MS)
        self._audio_watchdog.timeout.connect(self._check_audio_alive)
        self._audio_watchdog.start()
        self._gate_timer = QTimer(self)
        self._gate_timer.setInterval(GATE_LOOK_MS)
        self._gate_timer.timeout.connect(self._look_at_gate)
        self._fit_timer = QTimer(self)
        self._fit_timer.setInterval(FIT_LOOK_MS)
        self._fit_timer.timeout.connect(self._listen_for_pitch)
        self._hk_retry = QTimer(self)
        self._hk_retry.setInterval(HOTKEY_RETRY_INTERVAL_MS)
        self._hk_retry.timeout.connect(self._retry_hotkeys)
        self._hk_retry.start()
        # RegisterHotKey runs on the listener thread; the answer arrives as _hotkey_result
        self._hotkeys = eng.Win32HotkeyListener(self._hotkey_pressed.emit, hk.to_table(cfg.hotkeys), self._hotkey_result.emit)
        self._hotkeys.start()

        self.catalog_ready.emit(self._catalog())
        self._publish_everything()
        self._telemetry_timer.start()
        self.ready.emit()
        if _remembered_value(self._settings.value(ENGINE_RUNNING_KEY), bool):
            QTimer.singleShot(0, self._resume_engine)  # once the window has everything it needs to show it
        if self._ai_voice_kept:
            QTimer.singleShot(0, self._resume_ai_voice)  # after the engine: its preset voice plays while the model loads
        if eng.sound_system_error:  # the lists on the Devices page are empty: say why
            applog.get_logger().warning("No sound system: %s", eng.sound_system_error)
            self._notify("error", "No sound devices", eng.sound_system_error)
        if self._profile_path.is_file() and not self._profile_autoloaded:
            # As for the presets and the hotkeys: V-COMMS came up with other devices, hotkeys and another voice than the
            # profile's, and nothing anywhere said that the file had not been used
            name = self._profile_path.name
            applog.get_logger().warning("%s could not be read; the settings last used apply", self._profile_path)
            self._notify(
                "warning",
                "Your startup profile could not be read",
                f"{name} is damaged or is not a profile, so V-COMMS starts with the settings you used last. To replace it, "
                "save a profile over it on the Settings page.",
            )
        if self._library.load_error or self._library.skipped:
            self._set_damaged_library_aside()
        if self._hk_file_unreadable:
            applog.get_logger().warning("%s could not be read; the hotkeys come from the profile or the defaults", hk.store_path())
            self._notify(
                "warning",
                "Your saved hotkeys could not be read",
                f"{hk.store_path().name} is damaged, so the hotkeys from the profile or the defaults are used. Changing a hotkey saves a new file.",
            )

    @pyqtSlot()
    def _shutdown(self) -> None:
        if self._pending or (self._voice_timer is not None and self._voice_timer.isActive()):
            self._remember_voice()  # the last slider moves, still waiting for their flush or for the save delay
        for timer in (self._flush_timer, self._telemetry_timer, self._hk_watchdog, self._audio_watchdog, self._hk_retry,
                      self._voice_timer, self._gate_timer, self._fit_timer):
            if timer is not None:
                timer.stop()
        if self._hotkeys is not None:
            self._hotkeys.stop()
        if self.engine is not None:
            self.engine.stop_engine(keep_ai_model=self._ai_load is not None)  # a load in progress ends with the app
        if self._settings is not None:
            if self._ai_load is not None:  # quit while it was coming on: on next time
                self.config.onnx_model_path, on = self._ai_choice()
                self._remember("onnx_model_path")
                self._settings.setValue(AI_VOICE_KEY, on)
            self._settings.sync()
        QThread.currentThread().quit()

    def _resume_engine(self) -> None:
        """The audio engine was running when V-COMMS last closed (quit, sign-out or shutdown): start it again. Start with
        Windows only had the hotkeys ready ("before you open VALORANT"), and the tray has no Start: the game heard
        silence from the cable until the window was opened and Start pressed. The flag is cleared on disk before the
        start, so a start that takes the whole process down is not tried again at every launch.

        A Bluetooth or USB headset often connects a few seconds after Windows signs in, after V-COMMS has started: its
        mic is not there yet, and starting on another one (or failing) would leave the player without their voice.
        The engine waits for the player's devices then, as after a device that dropped out (_recover_audio)."""
        if self.engine is None or self.engine.is_running or self._path_test_running:
            return
        self._want_last_devices()
        missing = self._missing_devices()
        if missing:
            applog.get_logger().info("Waiting for %s to start the audio engine", " and ".join(missing))
            self._wait_for_devices()
            name = _short_device_name(missing[0])
            other = " To talk through another microphone, pick it on the Devices page." if self._gone("input") else ""
            self._notify("warning", "Waiting for your audio device",
                         f"{name} isn't connected yet. V-COMMS starts the audio engine as soon as it is.{other}")
            return
        self._remember_engine(False)
        self._settings.sync()
        applog.get_logger().info("Starting the audio engine: it was running when V-COMMS last closed")
        self.toggle_engine()

    @pyqtSlot()
    def _resume_ai_voice(self) -> None:
        """The AI voice was on when V-COMMS last closed: switch it on again, the way its switch does (the model loads
        first, while the preset voice keeps playing). Every launch went back to a preset voice: with the engine starting
        by itself, that was the voice the game heard until the player noticed. The flag is cleared on disk before the
        load, so a model that takes the whole process down is not loaded again at every launch; a model that fails to
        load says why once, and the next launch starts with the AI voice off."""
        self._ai_voice_kept = False
        cfg = self.config
        if self.engine is None or cfg.enable_onnx or not cfg.onnx_model_path or not eng.ONNX_AVAILABLE:
            return
        self._settings.setValue(AI_VOICE_KEY, False)
        self._settings.sync()
        applog.get_logger().info("Switching the AI voice on: it was on when V-COMMS last closed")
        self.set_flag("enable_onnx", True)  # kept as on again once the model has loaded

    def _want_last_devices(self) -> None:
        """A device never picked by hand is "the default one", and that is never missing: with the headset still
        connecting, Windows' default was the webcam, and the whole match heard the player through it. The device the
        engine ran on last is waited for too, if it is not there; while it is, the default is followed as before."""
        for key, role in LAST_DEVICE_KEYS:
            last = _remembered_value(self._settings.value(key), str)
            if last and not getattr(self.config, f"{role}_device_name") and self._id_of(role, last) is None:
                self._awaited[role] = last
        self._follow_new_devices()

    def _follow_new_devices(self) -> None:
        """What the engine ran on last is not waited for when there is something better: a microphone that was not there
        then and is Windows' default now (a new headset, or the player's other one: it waited for the old one as long as
        V-COMMS ran), or the virtual cable, once it is installed. The webcam that was there all along is neither."""
        for role in list(self._awaited):
            back = self._id_of(role, self._awaited[role])
            if back is not None and not getattr(self.config, f"{role}_device_name"):
                self._selected[role] = back
        if "input" in self._awaited and self._gone("input"):
            now, seen = self._label_for("input"), self._seen_inputs()
            if now and seen and eng._find_device(now, list(enumerate(seen)), self._twins) is None:
                del self._awaited["input"]
        if "output" in self._awaited and any(re.search(cable, label.upper()) for cable in eng.CABLE_PATTERNS
                                             for _, label in self._outputs):
            del self._awaited["output"]

    def _seen_inputs(self) -> list:
        try:
            seen = json.loads(_remembered_value(self._settings.value(SEEN_INPUTS_KEY), str) or "[]")
        except (ValueError, TypeError):
            return []
        return [str(name) for name in seen] if isinstance(seen, list) else []

    def _id_of(self, role: str, name: str) -> Optional[int]:
        """The id of the device called ``name``, or None when it is not in the device lists."""
        entries = self._inputs if role == "input" else self._outputs
        found = eng._find_device(name, entries, self._twins)
        return None if found is None else entries[found][0]

    def _gone(self, role: str) -> str:
        """The device chosen for ``role`` (or waited for, see _want_last_devices) when it is not in the device lists, else
        "" (a name left empty means the default one, which is never missing)."""
        name = getattr(self.config, f"{role}_device_name") or self._awaited.get(role, "")
        return name if name and self._id_of(role, name) is None else ""

    def _stand_in(self, role: str) -> Optional[int]:
        """The id of the device that a start by hand used instead of the chosen one, while only that one is there."""
        missing, used = self._stand_ins.get(role, ("", ""))
        return self._id_of(role, used) if missing and self._gone(role) == missing else None

    def _missing_devices(self) -> list:
        """The microphone and cable to wait for: the ones the player chose, not in the device lists."""
        return [self._gone(role) for role in ("input", "output") if self._gone(role) and self._stand_in(role) is None]

    def _wait_for_devices(self) -> None:
        """Starts waiting for the devices: the watchdog tries to start the engine at the times in AUDIO_RETRY_S."""
        self._recovering = True
        self._recover_tries = 0
        self._recover_at = time.monotonic() + AUDIO_RETRY_S[0]
        self.engine_state_changed.emit(self._engine_payload())
        self.devices_changed.emit(self._devices_payload())  # what it waits for, instead of what Windows offers

    def _remember_engine(self, running: bool) -> None:
        if self._settings is not None:
            self._settings.setValue(ENGINE_RUNNING_KEY, bool(running))
            for key, role in LAST_DEVICE_KEYS:
                if running and self._label_for(role):
                    self._settings.setValue(key, self._label_for(role))
            if running:
                self._settings.setValue(SEEN_INPUTS_KEY, json.dumps([label for _, label in self._inputs]))

    def _restore_remembered(self) -> None:
        """The settings kept from the last run (see REMEMBERED), each checked like a profile's value: a damaged or
        hand-edited settings.ini can only fall back to what is set already."""
        settings = self._settings
        cfg = self.config
        try:
            self._twins.update(str(name) for name in json.loads(_remembered_value(settings.value(TWINS_KEY), str) or "[]"))
        except (ValueError, TypeError):
            pass
        for key, name, kind in REMEMBERED:
            if not settings.contains(key):
                continue
            value = _remembered_value(settings.value(key), kind)
            if value is not None:
                setattr(cfg, name, eng._profile_value(name, getattr(cfg, name), value))
        if settings.contains(AI_VOICE_KEY):
            # the player's last choice wins over the startup profile's, like the devices: on again once the model has
            # loaded (_resume_ai_voice), never on without it (the profile's switch loaded it only at the engine start)
            self._ai_voice_kept = bool(_remembered_value(settings.value(AI_VOICE_KEY), bool)) and bool(cfg.onnx_model_path)
            cfg.enable_onnx = False
        preset = _remembered_value(settings.value(VOICE_PRESET_KEY), str)
        params = _remembered_value(settings.value(VOICE_PARAMS_KEY), str)
        if preset and params:
            try:
                raw = json.loads(params)
            except (ValueError, RecursionError):
                raw = None
            if isinstance(raw, dict) and raw:
                cfg.active_preset = preset
                cfg.current_params = eng._profile_params(raw)  # every number checked and clamped like a profile's
                cfg.current_params.name = preset
                self._voice_restored = True
        pitch = _remembered_value(settings.value(VOICE_PITCH_KEY), float)
        if pitch is not None and 60.0 <= pitch <= 450.0:
            self._own_pitch = pitch
        try:
            mic, boost = json.loads(_remembered_value(settings.value(VOICE_BOOST_KEY), str) or "")
            self._own_boost = (str(mic), min(18.0, max(0.0, float(boost))))  # (a NaN gives 0)
        except (ValueError, TypeError):
            pass
        gate = _remembered_value(settings.value(VOICE_GATE_KEY), float)
        if gate is not None and math.isfinite(gate):
            lo, hi = eng.PARAM_RANGES["gate_threshold_db"]
            self._own_gate = min(max(gate, lo), hi)
        elif self._voice_restored or self._profile_autoloaded:  # (settings from before the gate had its own key)
            self._adopt_gate()

    def _remember_voice(self) -> None:
        """Keeps the voice as it sounds now for the next run: the preset, and every slider moved since it was picked.
        Every launch went back to the first built-in preset: a player who uses another voice (or tuned the sliders)
        sounded like Omen until they noticed, and with the engine starting by itself that is the first thing heard."""
        if self._voice_timer is not None:
            self._voice_timer.stop()
        if self._settings is None:
            return
        params = asdict(self.config.current_params)
        params.pop("name", None)
        params.update(self._pending)  # a slider move not flushed yet
        self._settings.setValue(VOICE_PRESET_KEY, self.config.active_preset)
        self._settings.setValue(VOICE_PARAMS_KEY, json.dumps(params, sort_keys=True))
        if self._own_gate is None:
            self._settings.remove(VOICE_GATE_KEY)
        else:
            self._settings.setValue(VOICE_GATE_KEY, self._own_gate)
        if self._own_pitch is None:
            self._settings.remove(VOICE_PITCH_KEY)
        else:
            self._settings.setValue(VOICE_PITCH_KEY, self._own_pitch)
        if self._own_boost[1]:
            self._settings.setValue(VOICE_BOOST_KEY, json.dumps(self._own_boost))
        else:
            self._settings.remove(VOICE_BOOST_KEY)

    def _adopt_gate(self) -> None:
        """The voice came with its sliders (a profile): a gate that is not the built-in preset's own was set by hand."""
        cfg = self.config
        if cfg.active_preset in eng.TACTICAL_PRESETS:
            gate = cfg.current_params.gate_threshold_db
            self._own_gate = gate if gate != eng.TACTICAL_PRESETS[cfg.active_preset].gate_threshold_db else None

    def _remember(self, *names: str) -> None:
        """Keeps these settings for the next run (Qt writes settings.ini shortly after, and at shutdown)."""
        if self._settings is None:
            return
        for key, name, _kind in REMEMBERED:
            if name in names:
                self._settings.setValue(key, getattr(self.config, name))
        if "enable_onnx" in names:
            self._settings.setValue(AI_VOICE_KEY, bool(self.config.enable_onnx))

    def _remember_all(self) -> None:
        self._remember(*(name for _key, name, _kind in REMEMBERED), "enable_onnx")
        self._remember_voice()

    # ======================================================================================================
    # payloads
    # ======================================================================================================

    def _preset_hotkey(self, n: int):
        """(action id, chip text) of the hotkey that selects built-in preset number ``n``; none for presets past the
        fourth, which have no hotkey."""
        action = f"preset_{n}"
        if action not in hk.ACTION_BY_ID:
            return None, ""
        serial = self.config.hotkeys.get(action, "")
        return action, (hk.combo_text(serial) if serial else "No hotkey")

    def _preset_items(self) -> List[dict]:
        """Tile data: the built-ins (the first four carry the hotkeys set in Settings, Ctrl+Alt+F1..F4 at first, then
        the female voices), then the player's own presets in the order they made them."""
        items = []
        for n, name in enumerate(eng.TACTICAL_PRESETS, start=1):
            title, tag = _split_preset_name(name)
            blurb, icon = PRESET_META.get(name, ("", "MICROPHONE"))
            action, chip = self._preset_hotkey(n)
            female = name in FEMALE_PRESETS
            items.append(
                {
                    "key": name,
                    "title": title,
                    "tag": tag,
                    "hotkey": chip if action else ("Female" if female else ""),
                    "hotkey_action": action,
                    "blurb": blurb,
                    "icon": icon,
                    "custom": False,
                    "group": "female" if female else "tactical",
                }
            )
        for name, params in self._library.items.items():
            items.append(
                {
                    "key": name,
                    "title": name,
                    "tag": "Custom",
                    "hotkey": "Custom",
                    "hotkey_action": None,
                    "blurb": _summary(params),
                    "icon": "TAG",
                    "custom": True,
                    "group": "custom",
                }
            )
        return items

    def _presets_payload(self) -> dict:
        return {"presets": self._preset_items(), "custom_names": self._library.names()}

    def _params_for(self, name: str) -> Optional[eng.VoiceParameters]:
        """A fresh copy of a built-in or custom preset's parameters, or None when there is no such preset."""
        if name in eng.TACTICAL_PRESETS:
            return eng.preset_parameters(name)
        return self._library.get(name)

    def _action_label(self, action_id: str) -> str:
        """How a hotkey is named on screen: the preset it selects, or what it toggles."""
        if action_id in SWITCH_HOTKEYS:
            return SWITCH_HOTKEYS[action_id][0]
        if action_id.startswith("preset_"):
            n = int(action_id.split("_")[1])
            names = list(eng.TACTICAL_PRESETS)
            if n <= len(names):
                return f"Preset: {_split_preset_name(names[n - 1])[0]}"
        action = hk.ACTION_BY_ID.get(action_id)
        return action.label if action else action_id

    def _hotkey_rows(self) -> List[dict]:
        """One Settings row per hotkey action, in the order of ``hotkeys.ACTIONS``."""
        names = list(eng.TACTICAL_PRESETS)
        rows = []
        for action in hk.ACTIONS:
            if action.id in SWITCH_HOTKEYS:
                label, detail, icon = SWITCH_HOTKEYS[action.id]
            else:
                n = int(action.id.split("_")[1])
                if n > len(names):
                    continue
                blurb, icon = PRESET_META.get(names[n - 1], ("", "MICROPHONE"))
                label, detail = self._action_label(action.id), blurb
            rows.append(
                {
                    "id": action.id,
                    "action": label,
                    "detail": detail,
                    "icon": icon,
                    "default_text": hk.combo_text(action.default),
                }
            )
        return rows

    def _catalog(self) -> dict:
        return {
            "hotkeys": self._hotkey_rows(),
            "block_sizes": [
                {"samples": b, "ms": b / self.config.sample_rate * 1000.0} for b in BLOCK_SIZES
            ],
            "onnx_available": eng.ONNX_AVAILABLE,
            "profile_file": str(self._profile_path),
            "preset_file": pr.LIBRARY_FILENAME,
            "sample_rate": self.config.sample_rate,
            # what the naming dialogs need to validate a name as the player types it
            "preset_rules": {
                "reserved": sorted(pr.reserved_names()),
                "name_max": pr.NAME_MAX,
                "max_custom": pr.MAX_CUSTOM_PRESETS,
            },
        }

    def _flags_payload(self) -> dict:
        cfg = self.config
        return {
            "bypass_effects": cfg.bypass_effects,
            "mic_muted": cfg.mic_muted,
            "hear_myself": cfg.hear_myself,
            "enable_onnx": cfg.enable_onnx,
            "ai_loading": self._ai_wanted() and not cfg.enable_onnx,  # its switch stays on while the model loads
            "monitor_volume": cfg.monitor_volume,
            "volume_moves": self._volume_moves,
            "lite_mode": cfg.lite_mode,
            "stability_buffer": cfg.stability_buffer,
            "quick_ai": cfg.quick_ai,
        }

    def _apply_lite(self) -> None:
        """Lite mode slows the meters down; the window handles the rest (Mica, fades, memory) when it hears about it."""
        if self._telemetry_timer is not None:
            self._telemetry_timer.setInterval(
                LITE_TELEMETRY_INTERVAL_MS if self.config.lite_mode else TELEMETRY_INTERVAL_MS
            )

    def _params_payload(self) -> SliderValues:
        d = asdict(self.config.current_params)
        d.pop("name", None)
        return SliderValues(d, self._moves)

    def _devices_payload(self) -> dict:
        # A profile may set any buffer size from 32 to 2048 samples. Offered only 128 / 256 / 512, the Devices page fell
        # back to showing 256 for a profile's 1024 (the engine then started at 1024, unlike what the box said). Its own
        # size is offered too, also once another was picked, until the next profile or Reset all.
        self._offered_block_sizes = tuple(sorted({*self._offered_block_sizes, int(self.config.block_size)}))
        missing = {role: self._gone(role) for role in DEVICE_ROLES if self._gone(role) and self._selected[role] is None}
        if self._recovering:
            # The box showed the microphone Windows offers meanwhile, as if it were in use, and clicking it did nothing:
            # it was the one shown already
            missing.update((role, self._gone(role)) for role in ("input", "output")
                           if self._gone(role) and self._stand_in(role) is None)
        return {
            "inputs": list(self._inputs),
            "outputs": list(self._outputs),
            "selected": {role: None if role in missing else device for role, device in self._selected.items()},
            "missing": missing,
            "block_size": self.config.block_size,
            "block_sizes": list(self._offered_block_sizes),
        }

    def _block_size(self) -> int:
        """The buffer size the audio streams actually use (a change in the UI only applies at the next start)."""
        return self._running_block_size if self.engine and self.engine.is_running else self.config.block_size

    def _sample_rate(self) -> int:
        """The rate the audio streams actually run at. A profile loaded while they run sets the next start's rate: the
        Live page showed that one (and timed every block by it, so the load and the round trip were off) right away."""
        return self.engine.stream_rate if self.engine and self.engine.is_running else self.config.sample_rate

    def _engine_payload(self) -> dict:
        cfg = self.config
        running = bool(self.engine and self.engine.is_running)
        error = (self.engine.last_error if self.engine else "") or ""
        block = self._block_size()
        rate = self._sample_rate()
        return {
            "state": "running" if running else ("waiting" if self._recovering else ("error" if error else "stopped")),
            "running": running,
            "text": self.engine.status_text if self.engine else "STOPPED",
            "error": error,
            "block_size": block,
            "sample_rate": rate,
            "block_ms": block / rate * 1000.0,
            "driver_latency_ms": list(self.engine.stream_latency_ms) if running else [0.0, 0.0],
        }

    def _onnx_payload(self, message: str = "") -> dict:
        cfg = self.config
        return {
            "available": eng.ONNX_AVAILABLE,
            "enabled": cfg.enable_onnx,
            "path": cfg.onnx_model_path,
            "message": message,
            "loading": self._ai_load.path if self._ai_load is not None else "",
            "switching_on": self._ai_wanted() and not cfg.enable_onnx,
        }

    def _publish_everything(self) -> None:
        self._offered_block_sizes = tuple(BLOCK_SIZES)
        self.presets_changed.emit(self._presets_payload())
        self.preset_changed.emit(self.config.active_preset)
        self.params_changed.emit(self._params_payload())
        self.flags_changed.emit(self._flags_payload())
        self.devices_changed.emit(self._devices_payload())
        self.engine_state_changed.emit(self._engine_payload())
        self.onnx_changed.emit(self._onnx_payload())
        self._publish_hotkeys()
        self.profile_changed.emit(
            {"path": str(self._profile_path.resolve()) if self._profile_autoloaded else "",
             "autoloaded": self._profile_autoloaded}
        )

    def _notify(self, level: str, title: str, text: str = "", keep: bool = False) -> None:
        """``keep``: also there when the player comes back to the window (warnings and errors always are)."""
        self.notify.emit({"level": level, "title": title, "text": text, "keep": keep})

    # ======================================================================================================
    # devices
    # ======================================================================================================

    def _scan_devices(self, refresh: bool = False) -> None:
        if refresh and not (self.engine and self.engine.is_running):
            # Failed twice, PortAudio stayed shut down, and asking it for the devices raised: an error message at every
            # look for a device that dropped out, and Start and Rescan did nothing
            failed_before = eng.sound_system_error
            if not eng.restart_sound_system() and eng.sound_system_error != failed_before:
                applog.get_logger().warning("No sound system: %s", eng.sound_system_error)
        self._inputs, self._outputs = eng.AudioEngineManager.list_audio_devices()
        default_in, default_out = eng.AudioEngineManager.default_devices()  # what Windows' Sound settings name
        twins = eng.twin_devices(self._inputs) | eng.twin_devices(self._outputs)
        if not twins <= self._twins:  # kept for good: one of them may be unplugged the next time
            self._twins |= twins
            if self._settings is not None:
                self._settings.setValue(TWINS_KEY, json.dumps(sorted(self._twins)))
        default = eng._default_position(default_out, self._outputs)
        if (self._auto_monitor and self._gone("monitor") == self._auto_monitor and default is not None
                and eng._find_device(self._outputs[default][1], list(enumerate(self._seen_outputs)), self._twins) is None):
            self.config.monitor_device_name = ""  # never picked, and Windows' default is a new one: that (not the speakers)
        in_t, out_t, mon_t = eng.pick_device_targets(self.config, self._inputs, self._outputs, default_in, default_out,
                                                     self._twins)
        self._selected["input"] = self._inputs[in_t][0] if self._inputs else None
        self._selected["output"] = self._outputs[out_t][0] if self._outputs else None
        # The chosen headphones missing: no other device in their place. Hear Myself opened Windows' default one instead,
        # the speakers, and the player's own voice went from there back into the mic
        self._selected["monitor"] = self._outputs[mon_t][0] if self._outputs and not self._gone("monitor") else None
        self._follow_new_devices()
        for role in ("input", "output"):
            stand_in = self._stand_in(role)
            if stand_in is not None:
                self._selected[role] = stand_in

    def _label_for(self, role: str) -> str:
        devices = self._inputs if role == "input" else self._outputs
        idx = self._selected.get(role)
        return next((label for i, label in devices if i == idx), "")

    def _sync_device_names(self) -> None:
        """The names of the devices in use, for the profile and the next scan. A chosen one that is missing stays chosen:
        the start took over the name of whatever was used in its place, and the headset had to be picked again."""
        if not self.config.monitor_device_name:
            self._auto_monitor = self._label_for("monitor")
        for role in DEVICE_ROLES:
            if not self._gone(role):
                setattr(self.config, f"{role}_device_name", self._label_for(role))
        self._seen_outputs = [label for _, label in self._outputs]

    @pyqtSlot(str, int)
    @pyqtSlot(str, int, str)
    def select_device(self, role: str, device_index: int, label: str = "") -> None:
        devices = self._inputs if role == "input" else self._outputs
        if label and (device_index, label) not in devices:
            # The devices were read again after the list on the page: Windows' numbers had moved, and a click on one
            # microphone picked another. The one of that name is meant
            device_index = next((i for i, name in devices if name == label), -1)
        if role not in DEVICE_ROLES or all(i != device_index for i, _ in devices):
            return
        before = self._selected[role]
        self._selected[role] = device_index
        setattr(self.config, f"{role}_device_name", self._label_for(role))
        self._remember(f"{role}_device_name")
        self._stand_ins.pop(role, None)  # (a later dropout of the one picked now started the engine on the old stand-in)
        self._awaited.pop(role, None)
        if role == "monitor":
            self._auto_monitor = ""
        if role != "monitor":
            self._warn_of_a_loop()
        if self._recovering:
            self._recover_at = 0.0  # waiting for the old device: try the one just picked at the next check, not in 30 s
        # Picked while the devices were being read or the engine started, the box went back to the old device with that
        # answer, which was older than the pick, and showed it from then on while V-COMMS used the new one
        self.devices_changed.emit(self._devices_payload())
        if self.engine and self.engine.is_running:
            if role == "monitor":
                if self.config.hear_myself:
                    # through the same checks as switching Hear Myself on: picking the cable, or headphones that
                    # will not open, closed the old headphone stream and left the player hearing nothing, unexplained
                    self.engine.stop_monitor()
                    self._check_monitor()
            else:
                in_idx, out_idx = self._selected["input"], self._selected["output"]
                if in_idx is not None and out_idx is not None:
                    self._sync_device_names()
                    self._finish_ai_load()
                    ok = self._start_streams()
                    # the restart opens the streams with the buffer size picked since the last start: show that one
                    # (the Live page kept the old size and delay), and check Hear Myself like Start does (moving the
                    # cable onto the headphones closes the headphone stream)
                    self._running_block_size = self.config.block_size
                    if not ok:
                        ok = self._back_to_working_device(role, before)
                    self.engine_state_changed.emit(self._engine_payload())
                    if ok:
                        self._check_monitor()
                        self._check_ai_model()

    def _start_streams(self) -> bool:
        """Starts the engine on the selected devices, or again on others; the voice is turned up for the microphone that
        was found too quiet, and for no other."""
        self.engine.set_boost(self._boost())
        return self.engine.start_engine(self._selected["input"], self._selected["output"], self._selected["monitor"])

    def _boost(self) -> float:
        mic, boost = self._own_boost
        return boost if mic == self._label_for("input") else 0.0

    def _warn_of_a_loop(self) -> None:
        """CABLE Output, the end of the cable the game listens to, picked as the microphone (its name invites it): V-COMMS
        hears its own output, round and round, and not the player. (Another cable's end is no loop, an app may feed it, and
        VoiceMeeter's need not be one.)"""
        mic, out = self._label_for("input"), self._label_for("output")
        if "VOICEMEETER" not in out.upper() and eng.other_end_match(out, mic):
            end = mic.partition(" (")[0]
            self._notify("warning", "That is not your microphone",
                         f"{end} is where the game listens. With it as the microphone V-COMMS hears itself, not you: "
                         f"pick the microphone you talk into on the Devices page, and {end} in the game.")

    def _back_to_working_device(self, role: str, before: Optional[int]) -> bool:
        """The device just picked does not open (another app holds it on its own, a dock without a screen's speakers): the
        engine goes on with the one that worked a moment ago. It stayed stopped, mid-match perhaps, until the player had
        picked the old device again and pressed Start."""
        error = self.engine.last_error or self.engine.status_text
        tried = _short_device_name(self._label_for(role))
        if not self.engine.failed_device:  # (else the error starts with its name)
            error = f"{tried}: {error}"
        applog.get_logger().warning("Switching the %s to %s failed: %s", role, tried, error)
        ok = False
        if before is not None and before != self._selected[role]:
            self._selected[role] = before
            self._sync_device_names()
            self._remember(f"{role}_device_name")
            ok = self._start_streams()
            self.devices_changed.emit(self._devices_payload())
        kept = f" V-COMMS goes on with {_short_device_name(self._label_for(role))}." if ok else ""
        self._notify("error", "Couldn't switch audio device", f"{error}{kept}")
        return ok

    @pyqtSlot(int)
    def set_block_size(self, samples: int) -> None:
        if samples in BLOCK_SIZES or samples in self._offered_block_sizes:
            changed = samples != self.config.block_size
            self.config.block_size = int(samples)
            self._remember("block_size")
            self.devices_changed.emit(self._devices_payload())  # (see select_device)
            if changed and self.engine and self.engine.is_running and samples != self._running_block_size:
                # as for the stability buffer: the box changed, the delay and the crackling did not, and nothing said why
                self._notify("info", "Applies at the next start", "Restart the audio engine to use the new buffer size.")

    @pyqtSlot()
    def rescan_quietly(self) -> None:
        """For the first-run setup, whenever the player comes back to it: says nothing, and does nothing while the devices
        are in use."""
        if self.engine is None or self.engine.is_running or self._path_test_running or self._recovering:
            return
        before = (self._inputs, self._outputs, dict(self._selected))
        self._scan_devices(refresh=True)
        if (self._inputs, self._outputs, self._selected) != before:
            self.devices_changed.emit(self._devices_payload())

    @pyqtSlot()
    def rescan_devices(self) -> None:
        if self.engine and self.engine.is_running or self._path_test_running:
            self._notify("warning", "Stop first", "Stop the audio engine before rescanning devices.")
            return
        self._scan_devices(refresh=True)
        self.devices_changed.emit(self._devices_payload())
        if self._recovering:
            self._recover_at = 0.0  # the player plugged something in: try at the next check
        if eng.sound_system_error:
            self._notify("error", "No sound devices", eng.sound_system_error)
            return
        self._notify(
            "info",
            "Devices rescanned",
            f"{len(self._inputs)} inputs and {len(self._outputs)} outputs found.",
        )

    # ======================================================================================================
    # engine
    # ======================================================================================================

    @pyqtSlot()
    def toggle_engine(self) -> None:
        if self._path_test_running:
            self._notify("warning", "Test in progress", "Wait for the audio path test to finish.")
            return
        waiting, self._recovering = self._recovering, False  # a Start by hand: no start of its own after it
        if not self.engine.is_running and (
                eng.sound_system_error or any(self._gone(role) for role in DEVICE_ROLES)):
            self._scan_devices(refresh=True)  # it may have been plugged in since: PortAudio does not notice by itself
            self.devices_changed.emit(self._devices_payload())
        self._dead_starts = 0
        if self.engine.is_running:
            # a model still loading is left to finish (nothing else may touch its streamer): the next Start has it ready
            self.engine.stop_engine(keep_ai_model=self._ai_load is not None)
            self._remember_engine(False)
            applog.get_logger().info("Audio engine stopped")
            self.engine_state_changed.emit(self._engine_payload())
            return

        in_idx, out_idx = self._selected["input"], self._selected["output"]
        if in_idx is None or out_idx is None:
            # There is nothing to start on, so a wait goes on: Start ended it here, the window still said that V-COMMS
            # waits for the device, and plugging the headset in started nothing any more
            self._recovering = waiting
            if waiting:
                self.devices_changed.emit(self._devices_payload())  # (the box showed a device it does not wait for)
            if eng.sound_system_error:
                applog.get_logger().warning("Audio engine could not start: %s", eng.sound_system_error)
                self._notify("error", "Couldn't start the audio engine", eng.sound_system_error)
                return
            what, name = ("microphone", self._gone("input")) if in_idx is None else ("output device", self._gone("output"))
            then = "V-COMMS starts by itself once it is there." if waiting else "Then press Start again."
            self._notify("error", f"No {what} found", f"Windows lists no {what}. Connect "
                         f"{_short_device_name(name) if name else 'one'}, or switch it on in Windows' Sound settings. {then}")
            return

        picked_output = self.config.output_device_name
        self._sync_device_names()
        self._stand_ins = {role: (self._gone(role), self._label_for(role)) for role in ("input", "output") if self._gone(role)}
        self.engine_state_changed.emit({**self._engine_payload(), "state": "starting", "text": "Starting…"})
        self._finish_ai_load()
        ok = self._start_streams()
        self._running_block_size = self.config.block_size  # the buffer size only changes at the next start
        self.engine_state_changed.emit(self._engine_payload())
        self._remember_engine(ok)
        if not ok:
            error = self.engine.last_error or self.engine.status_text
            applog.get_logger().warning("Audio engine could not start: %s", error)
            self._notify("error", "Couldn't start the audio engine", self._mic_blocked() or error)
        else:
            applog.get_logger().info("Audio engine started: %s", self.engine.status_text)
            for role, (missing, used) in self._stand_ins.items():
                what = "microphone" if role == "input" else "output device"
                applog.get_logger().warning("The chosen %s is not connected; started on another one", what)
                self._notify(
                    "warning",
                    f"Your {what} isn't connected",
                    f"V-COMMS is using {_short_device_name(used)} instead of {_short_device_name(missing)}. "
                    "Once it is connected, stop and start the audio engine to go back to it.",
                )
            speakers = self._label_for("output")
            if not picked_output and not eng.is_virtual_cable(speakers):
                # Without VB-CABLE the output is Windows' first other device: the window said Live, the changed voice
                # came out of the speakers, and the team heard nothing (or the untouched voice)
                self._notify("warning", "No virtual cable found",
                             f"Your changed voice plays on {_short_device_name(speakers)}, where no game can hear it. Get "
                             "VB-CABLE (free, vb-audio.com), restart your PC, then pick CABLE Input on the Devices page.")
            self._warn_of_a_loop()
            self._check_monitor()
            self._check_ai_model()

    @pyqtSlot()
    def _check_audio_alive(self) -> None:
        """A device unplugged (or taken over by another app) mid-session just stops calling the stream back, without
        any error: the window kept saying Live, the tray stayed quiet, and nothing reached the game. Checked once a
        second; the engine is stopped, the player told, and the engine started again by itself once the devices are
        back (_recover_audio). Pressing Start meant leaving a fullscreen match for the tray window, after every sleep
        and resume of the PC, Bluetooth headset reconnect or USB replug."""
        engine = self.engine
        if self._recovering:
            self._recover_audio()
            return
        self._check_monitor_alive()
        self._check_ai_alive()
        silent = engine.callback_silence_s() if engine is not None else 0.0  # 0 while stopped
        if silent < AUDIO_LOST_AFTER_S:
            self._audio_strikes = 0
            if self._dead_starts and engine is not None and engine.has_called_back:
                self._dead_starts = 0
                self._voice_is_back()
            if engine is not None and engine.is_running:
                self._check_mic_sound(engine)
                self._watch_gate(engine)
                self._check_dropouts(engine)
                self._check_effects(engine)
            return
        # Twice in a row: the first check after the PC wakes from sleep can come before the stream has resumed
        self._audio_strikes += 1
        if self._audio_strikes < 2:
            return
        self._audio_strikes = 0
        worked = engine.has_called_back
        engine.stop_engine(keep_ai_model=True)  # starting again must not reload the AI voice's model for seconds
        self._wait_for_devices()
        if not worked:
            self._no_sound_came()
            return
        self._dead_starts = 0
        applog.get_logger().warning("The audio stream stopped calling back (%.1f s); engine stopped", silent)
        self._notify(
            "error",
            "Your audio device stopped",
            "The microphone or the virtual cable stopped responding (unplugged, or in use by another app). "
            "V-COMMS starts the audio engine again by itself as soon as they are back.",
        )

    def _check_effects(self, engine) -> None:
        """Effects that fail on every block (an invalid number caught in a filter's memory feeds itself for good) are silence
        for the team until the next start, and the only sign of it was a number on the Live page. They are renewed, which
        takes a moment; if they fail again at once, the AI voice gives way to the preset, and without it the player is
        told."""
        if engine.effects_silent_for_s() < EFFECTS_DEAD_S:
            return
        now, reason = time.monotonic(), engine.last_callback_error or "unknown"
        again = now - self._effects_renewed_at < EFFECTS_RENEW_S
        applog.get_logger().error("The voice effects failed on every block; %s (first error: %s)",
                                  "they fail again after a renewal" if again else "renewed", reason)
        if again and self.config.enable_onnx:
            self._ai_voice_failed("The AI voice stopped working", reason)
        engine.renew_effects()
        self._effects_renewed_at = now
        if not again:
            self._notify("warning", "Your voice was gone for a moment", "The voice effects failed and were started afresh.")
        elif not self._effects_dead_told:
            self._effects_dead_told = True
            self._notify("error", "Your voice does not go out", "The voice effects keep failing. Turn on Bypass to be heard "
                         "with your own voice, or restart V-COMMS. Settings > Report a problem tells the developer.")

    def _check_mic_sound(self, engine) -> None:
        """A microphone that is muted in Windows or with its own button, or that Windows' privacy settings keep from
        V-COMMS, opens like any other and sends silence: the window said Live, and nobody heard the player. Said once per
        start, when nothing at all has come since then. Some noise removers (NVIDIA Broadcast) are just as silent until the
        player talks: one that sounds after all is not told about again."""
        if self._mic_silence_told and engine._mic_heard:
            if not self._mic_blocked():
                quiet = self._quiet_mics() | {self._mic_silence_told}
                self._settings.setValue(QUIET_MICS_KEY, json.dumps(sorted(quiet)))
            self._mic_silence_told = ""
        if engine.mic_silent_for_s() < MIC_SILENT_AFTER_S or engine._stream_opened_at == self._mic_told_at:
            return
        self._mic_told_at = engine._stream_opened_at
        mic, blocked = self._label_for("input"), self._mic_blocked()
        if not blocked and mic in self._quiet_mics():
            return
        self._mic_silence_told = mic
        applog.get_logger().warning("The microphone has sent only silence since the start%s", " (Windows' privacy)" if blocked else "")
        self._notify("warning", "Nothing comes from your microphone", blocked or
                     f"{_short_device_name(mic)} has sent only silence since the start. If you have been talking, it is "
                     "muted: look at its own mute button, and at its volume in Windows' Sound settings.")

    def _check_dropouts(self, engine) -> None:
        """While a game takes all of the processor, blocks of the voice come too late: the team hears it crackle, the player
        does not, and the only sign of it was a number on the Live page. Told once per start, with what helps next."""
        now, count = time.monotonic(), engine.xruns + engine.stalls
        if engine._stream_opened_at != self._dropouts_start:
            self._dropouts_start = engine._stream_opened_at
            self._dropouts_seen, self._dropouts_told = 0, False
            self._dropouts.clear()
        if count > self._dropouts_seen:
            self._dropouts.append((now, count - self._dropouts_seen))
        self._dropouts_seen = count
        while self._dropouts and now - self._dropouts[0][0] > DROPOUT_WINDOW_S:
            self._dropouts.popleft()
        total = sum(n for _, n in self._dropouts)
        if self._dropouts_told or total < DROPOUTS_HEARD or len(self._dropouts) < DROPOUT_SECONDS:
            return
        self._dropouts_told = True
        cfg = self.config
        if not cfg.stability_buffer:
            advice = "Switch on Stability buffer in Settings (roughly 40 ms more delay), then stop and start the engine."
        elif self._block_size() < max(BLOCK_SIZES):
            advice = "Pick a larger buffer size on the Devices page, then stop and start the engine."
        else:
            advice = "Close programs that keep the processor busy, or limit the frame rate of the game."
        applog.get_logger().warning("%d dropouts in the last %.0f s (buffer %d samples, stability buffer %s)", total,
                                    now - self._dropouts[0][0], self._block_size(), "on" if cfg.stability_buffer else "off")
        self._notify("warning", "Your voice is breaking up",
                     f"The PC was too busy for it {total} times in the last minute, and your team hears that as crackling. {advice}")

    def _watch_gate(self, engine) -> None:
        """Every start: does the voice get through the noise gate, and does the room not?"""
        if engine._stream_opened_at != self._gate_start:
            self._gate_start = engine._stream_opened_at
            self._gate_floor, self._gate_kept, self._gate_through, self._gate_skip = 1.0, 0, 0, 0
            self._gate_room, self._gate_noisy, self._gate_pitches, self._gate_cut_off = 0, 0, [], 0
            self._loud_looks.clear()
            self._gate_timer.start()

    @pyqtSlot()
    def _look_at_gate(self) -> None:
        """With a microphone so quiet that the noise gate takes the voice for background noise, the input meter moved, the
        window said Live, and the team heard scraps of words, or nothing: only the audio path test said why. The gate is
        looked at whenever there is a voice, until enough of it was heard to tell."""
        engine, cfg = self.engine, self.config
        if engine is None or not engine.is_running:
            self._gate_timer.stop()
            return
        if cfg.mic_muted or cfg.bypass_effects:
            self._gate_skip = 2  # (the effects heard silence while muted: that is no noise floor)
            return
        if self._gate_skip:
            self._gate_skip -= 1
            return
        level, voice, is_open = engine.voice_at_the_gate(2.0 * self._gate_floor)
        room_alone = level <= 2.0 * self._gate_floor
        self._gate_floor = max(min(level, 1.01 * self._gate_floor), 1e-5)  # the noise between the words
        voice_told, room_told = self._gate_through + self._gate_kept >= GATE_LOOKS, self._gate_room >= ROOM_LOOKS
        boost = self._boost()
        if voice and boost:
            self._follow_the_volume(level, boost)
        if voice and is_open:
            self._gate_through += 1
            if not voice_told:
                self._gate_pitches.append(voice)
                self._gate_cut_off += engine.mic_is_cut_off()
        elif voice:
            self._gate_kept += 1
        elif room_alone:
            self._gate_room += 1
            self._gate_noisy += is_open
        if not voice_told and self._gate_through + self._gate_kept >= GATE_LOOKS:
            voice_told = True
            self._judge_voice()
        if not room_told and self._gate_room >= ROOM_LOOKS:
            room_told = True
            self._judge_room()
        if voice_told and room_told and not boost:
            self._gate_timer.stop()

    def _follow_the_volume(self, level: float, boost: float) -> None:
        """A microphone that was too quiet, turned up in Windows after all (by the player, or by a chat program that sets
        the volume by itself): with what V-COMMS adds on top the team heard them 10 to 15 dB louder than everybody else.
        Goes by the median of a minute of vowels, so that some shouting changes nothing. (As the voice was fitted it
        comes to -26 to -31 dBFS.)"""
        self._loud_looks.append(20.0 * math.log10(level))
        levels = sorted(self._loud_looks)
        if len(levels) < LOUD_LOOKS or levels[len(levels) // 2] + boost < -21.0:
            return
        voice = levels[len(levels) * 3 // 4]  # (up to half of them are from before)
        self._turn_up(min(boost, eng.fitted_boost(voice)))
        self._remember_voice()
        applog.get_logger().info("The microphone is louder now (the voice at %.0f dBFS): turned up by %.1f dB, not %.1f",
                                 voice, self._boost(), boost)

    def _judge_voice(self) -> None:
        mic, threshold = self._label_for("input"), self.config.current_params.gate_threshold_db
        through = self._gate_through / (self._gate_through + self._gate_kept)
        if through >= 0.5:
            self._talks_at = sorted(self._gate_pitches)[len(self._gate_pitches) // 2]
            if self._gate_cut_off < 0.3 * self._gate_through:
                self._suggest_a_fit()
            elif self._loud_told != mic:
                # A headset's microphone with Windows' boost on: every loud word goes in with its top cut off, which no
                # effect takes back, and the player hears a rough voice and looks for the reason in the voice changer
                self._loud_told = mic
                applog.get_logger().warning("The microphone is cut off at full scale in %d of %d looks", self._gate_cut_off,
                                            self._gate_through)
                self._notify("warning", "Your microphone is too loud",
                             f"{_short_device_name(mic)} is turned up so far that your louder words are cut off, and every voice "
                             "made from them sounds rough. Lower its volume in Windows' Sound settings, and its boost if it "
                             "has one.")
            return
        if self._gate_told == (mic, threshold):
            return
        self._gate_told = (mic, threshold)
        applog.get_logger().warning("The noise gate (%.0f dB) lets only %.0f%% of the voice through", threshold, 100.0 * through)
        self._notify("warning", "Your microphone is very quiet",
                     "If you have been talking, your team heard little of it: the noise gate takes your voice for background "
                     f"noise. Raise the volume of {_short_device_name(mic)} in Windows' Sound settings, or press Fit to my "
                     "voice on the Voice page, which lowers the noise gate and turns your voice up.")

    def _suggest_a_fit(self) -> None:
        """The built-in voices shift everybody by the same step. A man who talks at 100 Hz comes out at 137 Hz on Female
        Natural, a man's pitch on a woman's voice, and nothing said that Fit to my voice changes that. Said once, with the
        player's own numbers, when it would move them by two semitones or more; not to who set the pitch by hand."""
        cfg, voice = self.config, eng.TACTICAL_PRESETS.get(self.config.active_preset)
        if not self._talks_at or voice is None or self._own_pitch is not None or cfg.enable_onnx or self._pending:
            return
        now, fitted = cfg.current_params.pitch_semitones, eng.fitted_pitch(cfg.current_params, self._talks_at)
        if fitted is None or abs(fitted - now) < 2.0 or now != voice.pitch_semitones:
            return
        if _remembered_value(self._settings.value(FIT_TOLD_KEY), bool):
            return
        self._settings.setValue(FIT_TOLD_KEY, True)
        name, hz = cfg.active_preset.partition(" (")[0], self._talks_at
        self._notify("info", f"{name} can suit you better",
                     f"You talk at about {hz:.0f} Hz, so it plays you at about {hz * 2.0 ** (now / 12.0):.0f} Hz. It sounds "
                     f"more natural at about {hz * 2.0 ** (fitted / 12.0):.0f}: press Fit to my voice on the Voice page and "
                     "talk for a few seconds.", keep=True)

    def _judge_room(self) -> None:
        """A fan, the PC or mains hum louder than the noise gate goes out all the time, through the pitch shifter, and
        nothing said so: the player does not hear what the team hears. Said once for this microphone and gate."""
        if self._gate_noisy < 0.9 * self._gate_room or not self._room_not_told():
            return
        applog.get_logger().warning("The noise gate (%.0f dB) stays open for the noise of the room",
                                    self.config.current_params.gate_threshold_db)
        self._notify("warning", "Your team hears the noise of your room",
                     f"{_short_device_name(self._label_for('input'))} picks up a steady noise (a fan, the PC, hum) that is "
                     "louder than the noise gate, so it goes out all the time. Press Fit to my voice on the Voice page and "
                     "talk for a few seconds: it sets the gate over the noise.")

    def _room_not_told(self) -> bool:
        """Whether the noise of the room is news with this microphone and this gate; from now on it is not."""
        now = f"{self._label_for('input')}|{self.config.current_params.gate_threshold_db:.0f}"
        before = _remembered_value(self._settings.value(NOISE_TOLD_KEY), str)
        self._settings.setValue(NOISE_TOLD_KEY, now)
        return now != before

    @staticmethod
    def _mic_blocked() -> str:
        """What to do when Windows' privacy settings keep the microphone from V-COMMS, else ""."""
        what = {"device_off": "Microphone access is turned off for this PC", "all_apps_off": "Microphone access is off",
                "desktop_apps_off": "\"Let desktop apps access your microphone\" is off"}.get(wi.mic_privacy())
        return f"{what} in Windows (Settings > Privacy & security > Microphone), so V-COMMS hears nothing. Turn it on." if what else ""

    def _quiet_mics(self) -> set:
        try:
            return set(json.loads(_remembered_value(self._settings.value(QUIET_MICS_KEY), str) or "[]"))
        except (ValueError, TypeError):
            return set()

    def _no_sound_came(self) -> None:
        """The streams opened without an error, and not one block of sound came: the window said Live and the game heard
        nothing, for good. Often opening them again helps (a Bluetooth headset between two devices, a driver just
        updated). Tried less and less often, and said once: every such start looks like a good one at first."""
        self._dead_starts += 1
        self._recover_tries = min(self._dead_starts, len(AUDIO_RETRY_S)) - 1
        self._recover_at = time.monotonic() + AUDIO_RETRY_S[self._recover_tries]
        applog.get_logger().warning("The audio streams opened but never called back (start %d); engine stopped",
                                    self._dead_starts)
        if self._dead_starts == 1:
            self._notify(
                "error",
                "No sound comes from your devices",
                "The microphone and the virtual cable opened, but Windows delivers no sound through them. V-COMMS keeps "
                "trying. If this stays, replug the headset or pick another microphone on the Devices page.",
            )

    def _recover_audio(self) -> None:
        """One try at starting the engine again after its devices stopped (see _check_audio_alive), at the times in
        AUDIO_RETRY_S. PortAudio is restarted first: it only lists the devices it saw when it started, so a USB mic
        plugged back in (or a device that came back after sleep) is invisible to it until then. The engine only starts
        when the microphone and the cable it was using are both there again."""
        engine = self.engine
        if engine.is_running:  # started by hand meanwhile
            self._recovering = False
            return
        if self._path_test_running or time.monotonic() < self._recover_at:
            return
        self._recover_tries += 1
        self._recover_at = time.monotonic() + AUDIO_RETRY_S[min(self._recover_tries, len(AUDIO_RETRY_S) - 1)]
        cfg = self.config
        before = (self._inputs, self._outputs, dict(self._selected))
        self._scan_devices(refresh=True)
        if self._missing_devices() or self._selected["input"] is None or self._selected["output"] is None:
            if (self._inputs, self._outputs, self._selected) != before:
                self.devices_changed.emit(self._devices_payload())  # what is plugged in now (Start uses these)
            return
        self._sync_device_names()
        self._remember_engine(False)  # as at launch: a start that takes the process down is not tried at every launch
        self._settings.sync()
        self._finish_ai_load()
        ok = self._start_streams()
        self._remember_engine(True)  # running, or still meant to: the next launch starts it (or waits) again
        self._running_block_size = cfg.block_size
        if ok:
            self._recovering = False
        self.devices_changed.emit(self._devices_payload())  # PortAudio's device ids can change when it restarts
        self.engine_state_changed.emit(self._engine_payload())
        if not ok:
            applog.get_logger().info("Audio engine still cannot start (try %d): %s", self._recover_tries,
                                     engine.last_error or engine.status_text)
            return
        applog.get_logger().info("Audio engine started after its devices came back (try %d)", self._recover_tries)
        if not self._dead_starts:  # after streams that opened without sound: said once sound comes (_check_audio_alive)
            self._voice_is_back()
        self._check_monitor()
        self._check_ai_model()

    def _voice_is_back(self) -> None:
        mic = _short_device_name(self._label_for("input")) or "your microphone"
        self._notify("success", "Your voice is back", f"The audio engine started on {mic}.")

    def _check_monitor_alive(self) -> None:
        """The headphones of Hear Myself unplugged (or taken by another app): their stream stops calling back like the
        main one does, without an error, while the main stream carries on. The switch kept saying on and the player
        heard nothing, with no reason given. Two silent checks in a row close that stream, switch Hear Myself off (so
        switching it on again reopens the headphones) and say why."""
        engine = self.engine
        silent = engine.monitor_silence_s() if engine is not None and engine.is_running else 0.0
        if silent < AUDIO_LOST_AFTER_S:
            self._monitor_strikes = 0
            return
        self._monitor_strikes += 1
        if self._monitor_strikes < 2:
            return
        self._monitor_strikes = 0
        applog.get_logger().warning("The Hear Myself stream stopped calling back (%.1f s); Hear Myself switched off", silent)
        engine.stop_monitor()
        self.config.hear_myself = False
        self.flags_changed.emit(self._flags_payload())
        self._notify(
            "warning",
            "Your headphones stopped",
            "Hear Myself was switched off because the headphones stopped responding (unplugged, or in use by another "
            "app). Your voice still reaches the game. Switch Hear Myself on again once they are back.",
        )

    def _check_ai_alive(self) -> None:
        """The GPU driver crashed or was reset by Windows (an update in the background, a game that hung it), or its memory
        ran out: every conversion fails from then on, and the AI voice was silence for the rest of the session, with
        nothing on screen saying why. The model is loaded again by itself, once; the preset voice plays meanwhile, as
        at any other load, and stays on when the model breaks again or no longer loads."""
        engine, cfg = self.engine, self.config
        if engine is None or not engine.is_running or not cfg.enable_onnx or self._ai_load is not None:
            return
        streamer = engine.dsp.onnx_streamer
        reason = streamer.broken()
        if not reason:
            self._check_ai_speed(streamer)
            return
        applog.get_logger().warning("The AI voice stopped working: %s", reason)
        again = time.monotonic() - self._ai_restarted_at < AI_RESTART_MIN_S
        cfg.enable_onnx = False  # the preset voice, not silence
        if again:
            self._ai_voice_failed("The AI voice stopped working again", reason)
            return
        self._ai_restarted_at = time.monotonic()
        self._ai_restarts += 1
        self._start_ai_load(streamer.loaded_path or cfg.onnx_model_path, self._ai_voice_back)
        self._notify("warning", "The AI voice stopped working",
                     "The graphics driver was reset, or the graphics card ran out of memory. Your preset voice plays while "
                     "V-COMMS loads the AI voice again.")

    def _check_ai_speed(self, streamer) -> None:
        """A PC that cannot convert speech as fast as it is spoken drops some of it: teammates heard half words, and the
        player had no way to tell (Hear Myself sounded just as broken). Said once per model."""
        reason = streamer.too_slow()
        if reason and self._ai_slow_said != streamer.loaded_path:
            self._ai_slow_said = streamer.loaded_path
            applog.get_logger().warning("The AI voice cannot keep up: %s", reason)
            self._notify("warning", "The AI voice has gaps",
                         f"{reason}, so words get lost. A preset voice has no such trouble. Lower graphics settings in the "
                         "game or closing other programs may help.")
        if streamer.quick and streamer.is_rvc and not streamer.quick_fits and not self._quick_said:
            self._quick_said = True
            applog.get_logger().info("The quicker AI voice is too much for this PC: the usual one plays")
            self._notify("info", "The AI voice keeps its usual delay",
                         "This PC does not convert speech fast enough for the quicker AI voice at the moment. To try it "
                         "once more, switch it off and on again in Settings.", keep=True)

    def _ai_voice_back(self, job: _AiLoad, ok: bool, message: str) -> None:
        self._ai_restarted_at = time.monotonic()
        if not ok:
            self._ai_voice_failed("The AI voice could not be loaded again", message.split("NEED_HUBERT:")[-1])
            return
        applog.get_logger().info("The AI voice works again: %s", message)
        self.set_flag("enable_onnx", job.wanted)
        if job.wanted:
            self._notify("success", "Your AI voice is back", message)

    def _ai_voice_failed(self, title: str, reason: str) -> None:
        self.config.enable_onnx = False
        self.engine.dsp.onnx_streamer.unload()  # switching it on loads the model from scratch
        self._remember("enable_onnx")
        self.flags_changed.emit(self._flags_payload())
        self.onnx_changed.emit(self._onnx_payload())
        self._notify("error", title, f"{reason.rstrip('.')}. Your preset voice plays instead. Close other programs that use the "
                                     "graphics card, then switch the AI voice on again.")

    @pyqtSlot(bool)
    def set_telemetry_active(self, active: bool) -> None:
        """The window pauses the meters while it is hidden in the tray (hotkeys and audio keep running)."""
        if self._telemetry_timer is None:
            return
        if active and not self._telemetry_timer.isActive():
            self._telemetry_timer.start()
        elif not active:
            self._telemetry_timer.stop()

    def _tick(self) -> None:
        cfg = self.config
        t = self.engine.read_telemetry()
        errors = int(t.get("callback_errors", 0))
        if errors < self._callback_errors_logged:  # the engine restarted and its count began again
            self._callback_errors_logged = 0
        if errors > self._callback_errors_logged:
            # once per burst, not per block: the log is what a problem report carries
            applog.get_logger().warning(
                "Audio callback raised; %d block(s) muted so far (first: %s)",
                errors, self.engine.last_callback_error or "unknown",
            )
            self._callback_errors_logged = errors
        block_size = self._block_size()
        block_ms = block_size / self._sample_rate() * 1000.0
        peak = t["peak_dsp_ms"] or t["dsp_ms"]
        driver_ms = sum(self.engine.stream_latency_ms) if self.engine.is_running else 0.0
        driver_ms = driver_ms if driver_ms > 0.0 else 6.0  # until the driver reports its buffering, assume a typical 6 ms
        ai_ms = float(t.get("ai_delay_ms", 0.0))  # the AI voice's buffering and conversion (0 with a preset)
        fx_ms = float(t.get("fx_delay_ms", 0.0))  # a pitched preset's shifter delay (0 at pitch 0, bypassed, or AI)
        self.status_updated.emit(
            {
                "running": self.engine.is_running,
                "in_db": t["in_db"],
                "out_db": t["out_db"],
                "dsp_ms": t["dsp_ms"],
                "peak_dsp_ms": peak,
                "block_ms": block_ms,
                "block_size": block_size,
                "load": peak / block_ms if block_ms else 0.0,
                "roundtrip_ms": block_ms * 2.0 + t["dsp_ms"] + driver_ms + fx_ms + ai_ms,
                "driver_ms": driver_ms,
                "ai_delay_ms": ai_ms,
                "fx_delay_ms": fx_ms,
                # "dropouts" on screen: the driver's flags, real stalls, and blocks muted because the DSP raised
                "xruns": int(t["xruns"]) + int(t["stalls"]) + errors,
                "tag": "MUTED" if cfg.mic_muted else ("BYPASS" if cfg.bypass_effects else ((f"AI: {Path(cfg.onnx_model_path).stem}" if cfg.onnx_model_path else "AI Voice Model") if cfg.enable_onnx else cfg.active_preset)),
            }
        )

    # ======================================================================================================
    # voice controls
    # ======================================================================================================

    @pyqtSlot(str)
    def apply_preset(self, name: str) -> None:
        params = self._params_for(name)
        if params is None:
            return
        if self._own_gate is not None and name in eng.TACTICAL_PRESETS:
            # The gate was tuned to the player's mic and room (a loud keyboard, a fan): every preset hotkey put it back
            # to the preset's own, mid-match, and the noise went through again. A saved preset has its own on purpose.
            params.gate_threshold_db = self._own_gate
        if self._own_pitch is not None and name in eng.TACTICAL_PRESETS:
            fitted = eng.fitted_pitch(params, self._own_pitch)
            params.pitch_semitones = params.pitch_semitones if fitted is None else fitted
        self._pending.clear()
        cfg = self.config
        cfg.active_preset = name
        cfg.current_params = params
        self.engine.dsp.update_parameters(cfg.current_params)
        self._remember_voice()
        self.preset_changed.emit(name)
        self.params_changed.emit(self._params_payload())
        if self.engine.is_running:
            self._suggest_a_fit()

    @pyqtSlot()
    def reset_to_preset(self) -> None:
        if self._params_for(self.config.active_preset) is None:
            self._notify("info", "Nothing to reset to", "The active preset is no longer available. Pick another one.")
            return
        if self.config.active_preset in eng.TACTICAL_PRESETS:  # (a saved preset has its own gate: nothing to do with it)
            self._own_gate = self._own_pitch = None
        self._turn_up(0.0)
        self.apply_preset(self.config.active_preset)

    def _turn_up(self, db: float) -> None:
        self._own_boost = (self._label_for("input"), db) if db else ("", 0.0)
        self.engine.set_boost(db)
        self._loud_looks.clear()
        if db:
            self._gate_timer.start()  # (it stops by itself without an engine)

    @pyqtSlot()
    def fit_voice(self) -> None:
        """Fit to my voice: listens to the player talk for a few seconds, shifts them to where the voice they picked sounds
        natural (see eng.fitted_pitch), sets the noise gate between their words and their room (see eng.fitted_gate), now
        and whenever they pick one of the built-in voices, and turns them up if their microphone is too quiet (see
        eng.fitted_boost). Pressed again while it listens, it stops."""
        if self._fit_timer.isActive():
            self._end_fit()
        elif not self.engine.is_running:
            self._notify("info", "Start the audio engine first",
                         "V-COMMS listens to you talk for a few seconds, then sets the pitch and the noise gate.")
        elif self.config.mic_muted:
            self._notify("info", "Your microphone is muted",
                         "Unmute it, then press Fit to my voice again and talk for a few seconds.")
        else:
            self._fit_heard, self._fit_floor, self._fit_skip = [], 1.0, 2  # (the last sound may still be the unmuting's)
            self._fit_until = time.monotonic() + FIT_WAIT_S
            self._fit_timer.start()
            self.fit_state.emit({"running": True, "heard": 0.0})

    def _end_fit(self) -> None:
        self._fit_timer.stop()
        self.fit_state.emit({"running": False, "heard": 0.0})

    @pyqtSlot()
    def _listen_for_pitch(self) -> None:
        engine = self.engine
        if engine is None or not engine.is_running:
            self._end_fit()
            return
        if self.config.mic_muted:
            self._fit_skip = 2  # (the effects heard silence while muted: that is not what the room sounds like)
        elif self._fit_skip:
            self._fit_skip -= 1
        else:
            level, hz, _open = engine.voice_at_the_gate(2.0 * self._fit_floor)  # (hum repeats like a voice, but stays level)
            self._fit_floor = max(min(level, 1.01 * self._fit_floor), 1e-5)
            self._fit_heard.append((level, engine.dsp.level_at_gate, hz))
        said = sum(1 for _level, _at_gate, hz in self._fit_heard if hz)
        if said >= FIT_LOOKS:
            self._end_fit()
            self._use_what_was_heard()
        elif time.monotonic() > self._fit_until:
            self._end_fit()
            self._notify("warning", "Didn't hear enough of you",
                         "Press Fit to my voice and talk for a few seconds, the way you talk in a match.")
        elif said:
            self.fit_state.emit({"running": True, "heard": said / FIT_LOOKS})

    def _use_what_was_heard(self) -> None:
        self._flush_params()
        cfg = self.config
        name = cfg.active_preset.partition(" (")[0]
        voiced = sorted(hz for _level, _at_gate, hz in self._fit_heard if hz)
        hz = voiced[len(voiced) // 2]
        pitch = None if cfg.enable_onnx else eng.fitted_pitch(cfg.current_params, hz)  # (the AI voice has its own pitch)
        room, voice = eng.room_and_voice(cfg.current_params, self._fit_heard)
        before, told = cfg.current_params.gate_threshold_db, []
        gate, clear = eng.fitted_gate(before, room, voice)
        boost, boosted = eng.fitted_boost(voice), self._boost()
        if pitch is not None:
            self._own_pitch = hz
            self._set_param("pitch_semitones", pitch)
            told.append(f"You talk at about {hz:.0f} Hz: {name} now plays you at about {hz * 2.0 ** (pitch / 12.0):.0f} Hz "
                        f"({pitch:+.1f} semitones).")
        if gate != before:
            self._set_param("gate_threshold_db", gate)
            told.append(f"The noise gate went from {before:.0f} to {gate:.0f} dB, " +
                        ("over the noise of your room." if gate > before else "so that all of your words get through."))
        else:
            told.append(f"The noise gate ({gate:.0f} dB) fits your voice and your room as it is.")
        turned = abs(boost - boosted) > 1.0
        if turned:
            self._turn_up(boost)
            told.append(f"Your microphone is quiet, so your voice is turned up by {boost:.0f} dB." if boost else
                        "Your microphone is loud enough now: your voice is no longer turned up.")
        if not clear:
            told.append("There is a lot of noise in your room, and some of it still gets through: move the microphone closer "
                        "to your mouth.")
        if pitch is not None or gate != before or turned:
            self._flush_params()
            self._remember_voice()
            self.params_changed.emit(self._params_payload())
            told.append("The other built-in voices follow when you pick them. Reset to preset undoes it.")
        if not clear:
            self._room_not_told()
        applog.get_logger().info("Fit to my voice: pitch %s, noise gate %.0f dB (was %.0f), turned up by %.1f dB; the voice "
                                 "is at %.0f dBFS, the room at %.0f", pitch, gate, before, self._boost(), voice, room)
        self._notify("success" if clear else "warning", "Fitted to your voice", " ".join(told))

    @pyqtSlot(str, float)
    def set_param(self, name: str, value: float) -> None:
        """A slider was moved in the window."""
        self._moves += 1
        self._set_param(name, value)

    def _set_param(self, name: str, value: float) -> None:
        """Slider moves arrive far faster than filters should be redesigned, so they are coalesced."""
        if name not in PARAM_NAMES:
            return
        value = float(value)
        if not math.isfinite(value):  # a NaN would pass straight into the filter designs and the audio callback
            return
        lo, hi = eng.PARAM_RANGES.get(name, (-math.inf, math.inf))
        self._pending[name] = min(max(value, lo), hi)  # the bridge is the door to the engine: enforce the slider range
        if name == "gate_threshold_db":
            self._own_gate = self._pending[name]
        if not self._flush_timer.isActive():
            self._flush_timer.start()

    def _flush_params(self) -> None:
        if not self._pending:
            return
        d = asdict(self.config.current_params)
        d.update(self._pending)
        self._pending.clear()
        self.config.current_params = eng.VoiceParameters(**d)
        self.engine.dsp.update_parameters(self.config.current_params)
        if self._voice_timer is not None:
            self._voice_timer.start()  # kept for the next run once the slider settles

    @pyqtSlot(str, bool)
    def set_flag(self, name: str, value: bool) -> None:
        if name not in FLAG_NAMES:
            return
        streamer = self.engine.dsp.onnx_streamer if self.engine else None
        ready = (
            streamer is not None and streamer.active and not streamer.broken()
            and self.config.onnx_model_path in ("", streamer.loaded_path)  # (else a profile named another one since)
        )
        if name == "enable_onnx" and self._ai_load is not None:
            self._ai_load.wanted = bool(value)  # switched while a model loads: applies once it has loaded
            if self._ai_load_next is not None:
                self._ai_load_next.wanted = bool(value)
            if value and not ready:
                self.flags_changed.emit(self._flags_payload())
                return
        elif name == "enable_onnx" and value and streamer is not None and not ready:
            # Load first, switch after: the flag stays off while the model loads, so the preset voice keeps going.
            # Switching first muted the player for the whole load (seconds: HuBERT alone is ~360 MB), because the AI
            # voice without a model is silence.
            if not self.config.onnx_model_path:
                self.config.enable_onnx = False
                self._notify("warning", "No Model Selected", "Select an .onnx voice model first.")
                self.flags_changed.emit(self._flags_payload())
                self.onnx_changed.emit(self._onnx_payload("No model selected."))
                return
            self._start_ai_load(self.config.onnx_model_path, self._switch_ai_voice_on)
            return
        setattr(self.config, name, bool(value))
        self._remember(name)  # (the ones kept between runs: see REMEMBERED)
        if name == "lite_mode":
            self._apply_lite()
        elif name == "quick_ai":
            self._quick_said = False
            self.engine.apply_quick_ai()
        elif name == "enable_onnx":
            self.onnx_changed.emit(self._onnx_payload())
            self._tick()
        self.flags_changed.emit(self._flags_payload())
        if name == "hear_myself":
            if self.engine and self.engine.is_running:
                if value:
                    if not self._monitor_unusable():
                        self._open_monitor()
                else:
                    # the monitor callback fades the voice out on its next block (~5 ms); closing the stream now would
                    # cut it off mid-word instead, since only blocks already rendered are played out
                    QTimer.singleShot(MONITOR_FADE_OUT_MS, self._stop_monitor_if_off)
        elif name == "stability_buffer" and self.engine and self.engine.is_running:
            self._notify("info", "Applies at the next start", "Restart the audio engine to use the new buffer.")

    def _ai_wanted(self) -> bool:
        """The AI voice is on, or comes on by itself once its model has loaded."""
        job = self._ai_load_next or self._ai_load  # the model picked last decides
        return self.config.enable_onnx or (job is not None and job.wanted)

    def _ai_choice(self) -> tuple:
        """(model, whether the AI voice is on) as the player left them. The config only has a model that is still loading
        once it has loaded: a profile saved meanwhile named the old one with the AI voice off, and quitting forgot the
        one just picked."""
        job = self._ai_load_next or self._ai_load
        overtaken = job is None or job.done == self._ai_load_overtaken
        return (self.config.onnx_model_path if overtaken else job.path), self._ai_wanted()

    def _start_ai_load(self, path: str, done: Callable[[_AiLoad, bool, str], None], wanted: bool = True) -> None:
        """
        Loads an AI voice model on a thread of its own; ``done`` gets the result on this one. It used to load right
        here: for those seconds (3 on a fast PC, more on a slow disk) every hotkey waited in this thread's queue, so a
        player who pressed the mute key while the AI voice was coming on stayed live until it had loaded. Picked while
        another one loads, the model waits its turn; of several picked meanwhile only the last one loads.
        """
        job = _AiLoad(path, done)
        job.wanted = wanted
        if self._ai_load is not None:
            if path == self._ai_load.path:  # it is the one being loaded: no need to load it twice
                self._ai_load.done, self._ai_load.wanted, job = done, wanted, None
            self._ai_load_next = job
            self.flags_changed.emit(self._flags_payload())
            return
        self._ai_load = job
        engine = self.engine

        def load() -> None:
            try:
                job.result = engine.load_ai_model(path)
            except Exception as exc:  # the result must arrive whatever happens: the switch waits for it
                job.result = (False, f"{type(exc).__name__}: {exc}")
            try:
                self._ai_loaded.emit(job)
            except RuntimeError:  # V-COMMS was closed meanwhile, and the bridge is gone
                pass

        job.thread = threading.Thread(target=load, daemon=True, name="vcomms-ai-loader")
        job.thread.start()
        self.flags_changed.emit(self._flags_payload())
        self.onnx_changed.emit(self._onnx_payload())

    @pyqtSlot(object)
    def _on_ai_loaded(self, job: _AiLoad) -> None:
        if job is not self._ai_load:  # _finish_ai_load has already dealt with it
            return
        job.thread.join()
        self._ai_load = None
        job.done(job, *job.result)
        following, self._ai_load_next = self._ai_load_next, None
        if following is not None:
            self._start_ai_load(following.path, following.done, following.wanted)

    def _finish_ai_load(self) -> None:
        """Waits for a model that is still loading. Before starting the engine: a start makes a new DSP chain, and takes
        over the loaded model of the old one."""
        while self._ai_load is not None:
            self._ai_load.thread.join()
            self._on_ai_loaded(self._ai_load)

    def _ai_load_overtaken(self, job: _AiLoad, ok: bool, message: str) -> None:
        """A profile was loaded while this model was loading: the model and the switch are the profile's."""
        if job.wanted:  # switched on by hand since then
            self.set_flag("enable_onnx", True)
            return
        self.flags_changed.emit(self._flags_payload())
        self.onnx_changed.emit(self._onnx_payload())

    def _switch_ai_voice_on(self, job: _AiLoad, ok: bool, message: str) -> None:
        """The AI voice's switch, once its model has loaded."""
        if ok:
            self.set_flag("enable_onnx", job.wanted)  # switched off again (or a preset picked) meanwhile: stays off
            return
        self.config.enable_onnx = False
        if message.startswith("NEED_HUBERT"):  # same as picking the model: offer the download
            self.hubert_download_requested.emit(self.config.onnx_model_path)
        else:
            self._notify("error", "Model Load Failed", message)
        self.flags_changed.emit(self._flags_payload())
        self.onnx_changed.emit(self._onnx_payload(message))

    @pyqtSlot()
    def _stop_monitor_if_off(self) -> None:
        if not self.config.hear_myself and self.engine is not None:  # switched back on meanwhile: keep the new stream
            self.engine.stop_monitor()

    def _monitor_unusable(self) -> bool:
        """Hear Myself has nothing to play on. Says why."""
        gone, monitor = self._gone("monitor"), self._selected["monitor"]
        if gone and monitor is None:
            self._notify(
                "warning",
                "Your headphones aren't connected",
                f"Hear Myself is silent until {_short_device_name(gone)} is connected and the audio engine is started again, "
                "or until you pick other headphones on the Devices page.",
            )
            return True
        if monitor is None or monitor == self._selected["output"]:
            self._notify(
                "warning",
                "Hear Myself needs another device",
                "Pick headphones that differ from the Virtual Cable Output.",
            )
            return True
        return False

    def _check_monitor(self) -> None:
        """Hear Myself plays through a second stream, which only opens on a device other than the cable output."""
        if not self.config.hear_myself or self._monitor_unusable():
            return
        if self.engine and self.engine.is_running and self.engine.monitor_stream is None:
            self._open_monitor()

    def _open_monitor(self) -> None:
        """Opens the headphones for Hear Myself, or says which did not open and why. It said "Couldn't open monitor" and
        to check that they are plugged in, also when another program held them, and nothing was in the log."""
        if self.engine.start_monitor(self._selected["monitor"]):
            return
        name, why = _short_device_name(self._label_for("monitor")) or "Your headphones", self.engine.monitor_error
        if not why:  # a profile, or a reset, has chosen other devices, which apply at the next start
            self._notify("warning", "Hear Myself needs a restart of the audio engine",
                         f"{name} is still its output. Stop and start the engine to use the devices on the Devices page.")
            return
        applog.get_logger().warning("Hear Myself could not open the headphones: %s", why)
        self._notify("warning", "Hear Myself couldn't open your headphones", f"{name}: {why} Your team still hears you.")

    def _check_ai_model(self) -> None:
        """The AI voice is on but its model did not load when the engine started. The output is silent on purpose
        then (the raw voice must never reach the game), so say why instead of leaving the player talking into nothing."""
        cfg = self.config
        if not (cfg.enable_onnx and self.engine and self.engine.is_running) or self.engine.dsp.onnx_streamer.active:
            return
        message = self.engine.onnx_message or "No model selected."
        applog.get_logger().warning("AI voice model not loaded at start: %s", message)
        if message.startswith("NEED_HUBERT"):
            self.hubert_download_requested.emit(cfg.onnx_model_path)
        else:
            self._notify(
                "error",
                "AI voice model not loaded",
                f"{message} Your voice stays silent until a model loads or the AI voice is switched off.",
            )
        self.onnx_changed.emit(self._onnx_payload(message))

    @pyqtSlot(float)
    def set_monitor_volume(self, volume: float) -> None:
        self._volume_moves += 1
        volume = float(volume)
        if math.isfinite(volume):  # min/max let NaN through, and it would reach the headphones as the monitor gain
            self.config.monitor_volume = min(max(volume, 0.0), 1.0)
            self._remember("monitor_volume")

    # ======================================================================================================
    # the player's own presets (a JSON library next to the profile) and preset files
    # ======================================================================================================

    def _library_failed(self, title: str, exc: Exception) -> None:
        if isinstance(exc, pr.PresetError):
            self._notify("error", title, str(exc))
        else:
            reason = getattr(exc, "strerror", None) or str(exc)
            self._notify("error", title, f"{pr.LIBRARY_FILENAME} could not be written ({reason}).")

    def _set_damaged_library_aside(self) -> None:
        """A preset file that cannot be read is kept as ``custom_presets.json.bad`` so the next save cannot destroy it."""
        path = self._library.path
        aside = path.with_name(path.name + ".bad")
        try:
            shutil.copy2(path, aside)
            kept = f"A copy was kept as {aside.name}."
        except OSError:
            kept = ""
        why = self._library.load_error
        if not why:  # only some of them
            skipped = self._library.skipped
            why = f"{skipped} of the presets in {path.name} " + ("is" if skipped == 1 else "are") + " damaged, or over the limit"
        applog.get_logger().warning("Custom presets could not be loaded: %s", why)
        self._notify("warning", "Custom presets could not be loaded", f"{why}. {kept}".strip())

    @pyqtSlot(str)
    def save_preset(self, name: str) -> None:
        """Saves the current voice settings (sliders included) under ``name`` and selects it."""
        self._flush_params()
        try:
            saved = self._library.add(name, self.config.current_params)
        except (pr.PresetError, OSError) as exc:
            self._library_failed("Couldn't save the preset", exc)
            return
        self.engine.dsp.prepare_parameters(self._library.items[saved])
        self.config.active_preset = saved
        self._remember_voice()
        self.presets_changed.emit(self._presets_payload())
        self.preset_changed.emit(saved)
        self._notify("success", "Preset saved", f"{saved} is on the Live page.")

    @pyqtSlot(str, str)
    def rename_preset(self, old: str, new: str) -> None:
        try:
            renamed = self._library.rename(old, new)
        except (pr.PresetError, OSError) as exc:
            self._library_failed("Couldn't rename the preset", exc)
            return
        if self.config.active_preset == old:
            self.config.active_preset = renamed
            self._remember_voice()
        self.presets_changed.emit(self._presets_payload())
        self.preset_changed.emit(self.config.active_preset)
        self._notify("success", "Preset renamed", f"{old} is now {renamed}.")

    @pyqtSlot(str)
    def delete_preset(self, name: str) -> None:
        was_active = self.config.active_preset == name
        try:
            self._library.delete(name)
        except (pr.PresetError, OSError) as exc:
            self._library_failed("Couldn't delete the preset", exc)
            return
        self.presets_changed.emit(self._presets_payload())
        fallback = next(iter(eng.TACTICAL_PRESETS))
        if was_active:
            self.apply_preset(fallback)  # the voice would otherwise keep a preset that no longer exists
        title = _split_preset_name(fallback)[0]
        self._notify("success", "Preset deleted", f"{name} was removed." + (f" Switched to {title}." if was_active else ""))

    def _write_export(self, name: str, params: eng.VoiceParameters, path: str) -> None:
        try:
            pr.write_export(Path(path), name, params)
        except OSError as exc:
            self._notify("error", "Couldn't export the preset", f"{Path(path).name} could not be written ({exc.strerror or exc}).")
            return
        self._notify("success", "Preset exported", Path(path).name)

    @pyqtSlot(str, str)
    def export_preset(self, key: str, path: str) -> None:
        params = self._params_for(key)
        if params is None:
            self._notify("error", "Couldn't export the preset", "That preset no longer exists.")
            return
        self._write_export(key, params, path)

    @pyqtSlot(str)
    def export_current(self, path: str) -> None:
        """The voice exactly as it sounds now, sliders included, whichever preset it started from."""
        self._flush_params()
        cfg = self.config
        name = cfg.active_preset
        if name not in self._library.items:
            name = f"My {_split_preset_name(name)[0]}"
        self._write_export(name, cfg.current_params, path)

    @pyqtSlot(str)
    def import_preset(self, path: str) -> None:
        """Reads a preset file as data only. A name that is taken (or reserved) gets a number: 'Name (2)'."""
        try:
            wanted, params = pr.parse_preset_file(Path(path))
            saved = self._library.add(pr.unique_name(wanted, self._library.names()), params)
        except (pr.PresetError, OSError) as exc:
            self._library_failed("Couldn't import the preset", exc)
            return
        self.engine.dsp.prepare_parameters(self._library.items[saved])
        self.presets_changed.emit(self._presets_payload())
        self.apply_preset(saved)
        renamed = " (that name was taken)" if saved != pr.normalize_name(wanted) else ""
        self._notify("success", "Preset imported", f"{saved} is selected{renamed}.")

    @pyqtSlot(bool)
    def reset_all(self, delete_presets: bool) -> None:
        """
        Everything back to the first-launch state: effects, switches, devices (auto-detected again), buffer size and
        the saved startup profile. The player's presets are kept unless ``delete_presets``. A running engine keeps
        its streams until it is restarted, as when the device boxes are changed by hand.
        """
        if self._path_test_running:
            self._notify("warning", "Test in progress", "Wait for the audio path test to finish, then reset.")
            return
        self._ai_load_next = None
        self._finish_ai_load()  # nothing may touch the streamer while a model loads into it
        cfg = self.config
        running = bool(self.engine.is_running)
        self._pending.clear()
        if not running:  # back to the first-launch state: a stopped engine, not one about to start by itself
            self._recovering = False
            self._remember_engine(False)
        defaults = eng.AppConfig()
        for f in dataclasses.fields(defaults):          # in place: the audio engine holds this same object
            if f.name != "current_params":
                setattr(cfg, f.name, getattr(defaults, f.name))
        cfg.current_params = eng.preset_parameters(cfg.active_preset)
        self._own_gate = self._own_pitch = None
        self._turn_up(0.0)
        self.engine.dsp.update_parameters(cfg.current_params)
        self.engine.let_the_ai_voice_fade()  # (its switch is off by now; its model gone at once cut it off mid-word)
        self.engine.dsp.onnx_streamer.unload()

        problems = []
        if delete_presets and self._library.items:
            try:
                self._library.clear()
            except OSError as exc:
                problems.append(f"{pr.LIBRARY_FILENAME} could not be updated ({exc.strerror or exc})")
        self._stand_ins.clear()
        self._awaited.clear()
        self._scan_devices(refresh=not running)
        self._remember_all()                            # the next run starts from the defaults too
        for key in (SEEN_INPUTS_KEY, *(key for key, _role in LAST_DEVICE_KEYS)):
            self._settings.remove(key)
        self._apply_lite()
        self.engine.apply_quick_ai()
        self._hk_conflicts.clear()                      # the defaults came back with the loop above
        self._hotkey_commit(persist=True, restored=True)
        if self._profile_path.is_file():                # the file that is loaded on every start
            try:
                eng.save_profile(cfg, self._profile_path)
            except OSError as exc:
                problems.append(f"{self._profile_path.name} could not be rewritten ({exc.strerror or exc})")

        self._publish_everything()
        # Hear Myself is off by default: close the headphone stream once its fade-out has played, as the switch does
        # (it stayed open, playing silence, until the engine was stopped)
        QTimer.singleShot(MONITOR_FADE_OUT_MS, self._stop_monitor_if_off)
        if problems:
            self._notify("warning", "Reset, with a problem", "; ".join(problems) + ".")
            return
        kept = "Custom presets were deleted." if delete_presets else "Your custom presets were kept."
        later = " Devices and buffer size apply when you restart the audio engine." if running else ""
        self._notify("success", "Settings reset", f"Everything is back to its defaults. {kept}{later}")

    # ======================================================================================================
    # hotkeys
    # ======================================================================================================

    @pyqtSlot(int)
    def _on_hotkey(self, hk_id: int) -> None:
        presets = list(eng.TACTICAL_PRESETS.keys())
        listener = eng.Win32HotkeyListener
        slot = {
            listener.HK_PRESET_1: 0,
            listener.HK_PRESET_2: 1,
            listener.HK_PRESET_3: 2,
            listener.HK_PRESET_4: 3,
        }.get(hk_id)
        if slot is not None:
            if slot < len(presets):
                if self._ai_wanted():
                    # The AI voice plays instead of the presets: the hotkey changed a preset nobody could hear, in a
                    # fullscreen match where the player cannot see why. It switches to that voice now (the AI model
                    # stays loaded, so its switch or hotkey brings it back at once).
                    self.set_flag("enable_onnx", False)
                self.apply_preset(presets[slot])
        elif hk_id == listener.HK_BYPASS:
            self.set_flag("bypass_effects", not self.config.bypass_effects)
        elif hk_id == listener.HK_MUTE:
            self.set_flag("mic_muted", not self.config.mic_muted)
        elif hk_id == listener.HK_AI_VOICE:
            self.set_flag("enable_onnx", not self._ai_wanted())  # loads the last model picked if it must

    def _hotkeys_payload(self) -> dict:
        cfg = self.config
        items = []
        for action in hk.ACTIONS:
            serial = cfg.hotkeys.get(action.id, "")
            items.append(
                {
                    "id": action.id,
                    "text": hk.combo_text(serial),
                    "bound": bool(serial),
                    "registered": self._hk_registered.get(action.id) if serial else None,
                    "conflict": self._hk_conflicts.get(action.id, ""),
                }
            )
        return {"items": items, "all_default": hk.normalize_bindings(cfg.hotkeys) == hk.default_bindings()}

    def _publish_hotkeys(self) -> None:
        self.hotkeys_changed.emit(self._hotkeys_payload())

    # ---- changing a hotkey -----------------------------------------------------------------------------------
    # The Settings page asks for a capture first: every registration is dropped (a registered combination never
    # reaches the page, it would fire its action instead), then the page listens, and ends with one of change /
    # clear / cancel, which put the registrations back. All RegisterHotKey calls happen on the listener thread; this
    # thread only queues commands and reads the answers, so neither the GUI nor the audio thread ever waits for them.

    def _hotkey_command(self, **context) -> int:
        token = next(self._hk_tokens)
        self._hk_pending[token] = context
        return token

    def _hotkey_commit(self, **context) -> None:
        """Sends the bindings in ``config.hotkeys`` to the listener thread (and ends any capture)."""
        self._hk_watchdog.stop()
        self._hk_suspended = False
        if self._hotkeys is None:
            return
        context["requested"] = dict(self.config.hotkeys)
        self._hotkeys.apply(hk.to_table(self.config.hotkeys), self._hotkey_command(**context), resume=True)

    def _resume_hotkeys(self) -> None:
        self._hk_watchdog.stop()
        if self._hotkeys is not None and self._hk_suspended:
            self._hk_suspended = False
            self._hotkeys.resume(self._hotkey_command())

    @pyqtSlot(str)
    def begin_hotkey_capture(self, action_id: str) -> None:
        if self._hotkeys is None or action_id not in hk.ACTION_BY_ID:
            return
        self._hk_suspended = True
        self._hk_watchdog.start()
        self._hotkeys.suspend(self._hotkey_command(capture=action_id))

    @pyqtSlot()
    def cancel_hotkey_capture(self) -> None:
        self._resume_hotkeys()

    def _hotkey_capture_timed_out(self) -> None:
        if self._hk_suspended:
            applog.get_logger().warning("A hotkey capture was left open; the hotkeys were switched back on")
            self._resume_hotkeys()

    @pyqtSlot(str, int, int)
    def change_hotkey(self, action_id: str, mods: int, vk: int) -> None:
        if action_id not in hk.ACTION_BY_ID:
            self._resume_hotkeys()
            return
        combo = hk.Combo(mods, vk)
        try:
            warning = hk.validate_combo(self.config.hotkeys, action_id, combo, self._action_label)
        except hk.HotkeyError as exc:
            self._notify("error", f"Couldn't change {self._action_label(action_id)}", exc.message)
            self._resume_hotkeys()
            self._publish_hotkeys()
            return
        self.config.hotkeys[action_id] = combo.serial()
        self._hk_conflicts.pop(action_id, None)
        self._hotkey_commit(action=action_id, persist=True, warning=warning)

    @pyqtSlot(str)
    def clear_hotkey(self, action_id: str) -> None:
        if action_id not in hk.ACTION_BY_ID:
            self._resume_hotkeys()
            return
        self.config.hotkeys[action_id] = ""
        self._hk_conflicts.pop(action_id, None)
        self._hotkey_commit(action=action_id, persist=True)

    @pyqtSlot()
    def restore_default_hotkeys(self) -> None:
        self.config.hotkeys = hk.default_bindings()
        self._hk_conflicts.clear()
        self._hotkey_commit(persist=True, restored=True)

    @pyqtSlot()
    def _retry_hotkeys(self) -> None:
        """A hotkey that another program had when V-COMMS started (often one that starts with Windows too, and lets go of
        it, or is closed) stayed dead until V-COMMS was restarted, also long after the other program was gone."""
        if self._hotkeys is not None and not self._hk_suspended and False in self._hk_registered.values():
            self._hotkeys.retry()

    @pyqtSlot(object)
    def _on_hotkey_result(self, result: dict) -> None:
        """The listener thread's answer. Its table is the truth about what is bound now: a change Windows refused
        (another program owns the combination) has been put back on the previous combination there."""
        context = self._hk_pending.pop(result.get("token"), None) or {}
        kind = result["kind"]
        if result.get("error"):
            applog.get_logger().error("Hotkey listener: %s", result["error"])
            self._notify("error", "Hotkeys hit a problem", f"{result['error']}. Settings > Report a problem sends it to the developer.")
        if kind == "suspend":
            if "capture" in context and self._hk_suspended:
                self.hotkey_capture_ready.emit(context["capture"])
            return
        cfg = self.config
        for action in hk.ACTIONS:
            if action.hk_id in result["table"]:
                cfg.hotkeys[action.id] = hk.from_table_entry(result["table"][action.hk_id])
        registered, before = result["registered"], self._hk_registered
        self._hk_registered = {a.id: registered.get(a.hk_id) for a in hk.ACTIONS}
        if kind == "retry":
            for action_id, ok in self._hk_registered.items():
                if ok and before.get(action_id) is False:
                    label, combo = self._action_label(action_id), hk.combo_text(cfg.hotkeys.get(action_id, ""))
                    applog.get_logger().info("Hotkey %s works now: %s is free again", action_id, combo)
                    self._notify("info", f"{combo} works now", f"The other program let go of it: {label}.")

        requested = context.get("requested", {})
        for hk_id in result["reverted"]:
            action = hk.ACTION_BY_HK_ID[hk_id]
            label = self._action_label(action.id)
            tried, kept = hk.combo_text(requested.get(action.id, "")), hk.combo_text(cfg.hotkeys.get(action.id, ""))
            error = result["errors"].get(hk_id, 0)
            why = (
                "another program already uses it"
                if error == eng.Win32HotkeyListener.ERROR_HOTKEY_ALREADY_REGISTERED
                else f"Windows refused it (error {error})"
            )
            self._hk_conflicts[action.id] = f"{tried} is used by another program. Still {kept}."
            self._notify("error", f"Couldn't use {tried} for {label}", f"{why[0].upper()}{why[1:]}. {label} stays {kept}.")
            applog.get_logger().warning("Hotkey %s: %s refused (error %s); kept %s", action.id, tried, error, kept)

        if kind == "startup":
            bound = [ok for ok in registered.values()]
            taken = sum(1 for ok in bound if not ok)
            if taken:
                held = ", ".join(
                    f"{hk.ACTION_BY_HK_ID[i].id} {hk.combo_text(cfg.hotkeys.get(hk.ACTION_BY_HK_ID[i].id, ''))} "
                    f"(error {result['errors'].get(i, '?')})"
                    for i, ok in registered.items()
                    if not ok
                )
                applog.get_logger().warning("Hotkeys another program holds, not registered at start: %s", held)
                self._notify(
                    "warning",
                    "Some hotkeys are unavailable",
                    f"{taken} of {len(bound)} are used by another app, maybe a second V-COMMS. See Settings.",
                )
        warning, changed = context.get("warning"), context.get("action")
        if warning and changed and changed not in {hk.ACTION_BY_HK_ID[i].id for i in result["reverted"]}:
            now = hk.combo_text(cfg.hotkeys.get(changed, ""))
            self._notify("warning", f"{self._action_label(changed)} is now {now}", warning)
        if context.get("persist"):
            self._persist_hotkeys()
        self._publish_hotkeys()

    def _persist_hotkeys(self) -> None:
        """Saves the bindings the moment they change, so a restart keeps them without saving a profile."""
        cfg = self.config
        if cfg.hotkeys == self._hk_baseline:
            return
        try:
            hk.save_store(cfg.hotkeys)
        except OSError as exc:
            applog.get_logger().warning("Hotkeys could not be saved: %s", exc)
            self._notify(
                "warning",
                "Couldn't save your hotkeys",
                f"{hk.store_path()} could not be written ({exc.strerror or exc}). They work until you quit V-COMMS.",
            )
            return
        self._hk_baseline = dict(cfg.hotkeys)

    # ======================================================================================================
    # audio path test
    # ======================================================================================================

    @pyqtSlot()
    def run_path_test(self) -> None:
        if self._path_test_running:
            return
        if self.engine.is_running:
            self._notify("warning", "Stop the audio engine first", "Stop the audio engine before running the test.")
            return
        if eng.sound_system_error or any(self._gone(role) for role in DEVICE_ROLES):
            self._scan_devices(refresh=True)  # as for Start: it may have been plugged in since
            self.devices_changed.emit(self._devices_payload())
        in_idx, out_idx = self._selected["input"], self._selected["output"]
        if in_idx is None or out_idx is None:
            what = "microphone" if in_idx is None else "output device"
            self._notify("error", f"No {what} found", eng.sound_system_error or
                         f"Windows lists no {what}. Connect one, press Rescan devices, then run the test again.")
            return

        for role, what in (("input", "microphone"), ("output", "output device")):
            if self._gone(role):  # (a pass on the webcam's microphone says nothing about the headset's)
                self._notify("warning", f"Your {what} isn't connected",
                             f"The test uses {_short_device_name(self._label_for(role))} instead of "
                             f"{_short_device_name(self._gone(role))}.")

        cfg = self.config
        params = eng.VoiceParameters(**asdict(cfg.current_params))
        sample_rate, block_size = cfg.sample_rate, cfg.block_size
        self._path_test_running = True
        self.path_test_state.emit({"running": True})

        def worker() -> None:
            try:
                passed, lines = eng.run_audio_path_test(in_idx, out_idx, params, sample_rate, block_size)
            except Exception as exc:
                passed, lines = False, [f"[FAIL] Audio error: {eng.describe_audio_error(exc)}"]
            self._path_test_done.emit({"passed": passed, "lines": lines})

        threading.Thread(target=worker, daemon=True, name="vcomms-path-test").start()

    @pyqtSlot(object)
    def _on_path_test_done(self, result: dict) -> None:
        self._path_test_running = False
        steps = []
        for line in result["lines"]:
            m = re.match(r"^\[(PASS|FAIL|SKIP)\]\s*([^:]+):\s*(.*)$", line)
            if m:
                steps.append({"status": m.group(1).lower(), "stage": m.group(2).strip(), "text": m.group(3)})
            else:
                steps.append({"status": "fail" if "FAIL" in line else "info", "stage": "", "text": line})
        self.path_test_state.emit({"running": False})
        # With another output than VB-CABLE nothing is checked on the game's side, and all the rest can pass
        cable = any(step["stage"] == "Cable" and step["status"] == "pass" for step in steps)
        heard_on = next((m.group(1) for m in (re.search(r"reached '([^']+)'", step["text"]) for step in steps) if m), "")
        self.path_test_finished.emit({
            "passed": result["passed"], "cable_checked": cable, "steps": steps,
            "heard_on": heard_on,  # what the game has to listen to: "CABLE Output", "CABLE-A Output"...
            "voicemeeter": any(step["status"] == "skip" and "VoiceMeeter" in step["text"] for step in steps),
        })

    # ======================================================================================================
    # profiles & ONNX
    # ======================================================================================================

    @pyqtSlot(str)
    def save_profile(self, path: str) -> None:
        self._sync_device_names()
        try:
            model, on = self._ai_choice()
            eng.save_profile(dataclasses.replace(self.config, onnx_model_path=model, enable_onnx=on), Path(path))
        except Exception as exc:
            self._notify("error", "Couldn't save the profile", str(exc))
            return
        self._notify("success", "Profile saved", Path(path).name)

    @pyqtSlot(str)
    def load_profile(self, path: str) -> None:
        hotkeys_before = dict(self.config.hotkeys)
        if not eng.load_profile_into(self.config, Path(path)):
            why = f"{Path(path).name} is not a valid V-COMMS profile."
            try:
                pr.parse_preset_file(Path(path))
                why = (f"{Path(path).name} is a single preset. Add it on the Voice page, with Presets, Import preset.")
            except pr.PresetError:
                pass
            self._notify("error", "Couldn't load the profile", why)
            return
        self._pending.clear()
        self._ai_load_next = None
        if self._ai_load is not None:                   # the profile's model and switch win over one still loading
            self._ai_load.done, self._ai_load.wanted = self._ai_load_overtaken, False
        # The profile may name a headset plugged in since V-COMMS started, which the list from then did not have: another
        # one was shown and started on. And while V-COMMS waits for a device, the profile's are tried at the next check
        # (as one picked by hand is), not in up to 30 s
        self._scan_devices(refresh=not self._path_test_running)
        if self._recovering:
            self._recover_at = 0.0
        self._adopt_gate()
        self._remember_all()                            # what the profile set is the player's latest choice
        self._apply_lite()
        self.engine.apply_quick_ai()
        self.engine.dsp.update_parameters(self.config.current_params)
        if self.config.hotkeys != hotkeys_before:       # the profile carries its own hotkeys
            self._hk_conflicts.clear()
            self._hotkey_commit(persist=True)
        self._publish_everything()
        self.profile_changed.emit({"path": str(Path(path).resolve()), "autoloaded": False})
        # The device boxes and the buffer size show the profile's now, but running streams keep theirs until a restart
        # (as after a reset): say so, rather than show devices that are not the ones in use
        later = " Its devices and buffer size apply when you restart the audio engine." if self.engine.is_running else ""
        self._notify("success", "Profile loaded", f"{Path(path).name}.{later}" if later else Path(path).name)
        self._sync_ai_model_with_config()
        # A profile that switches Hear Myself on or off while the engine runs does what the switch does: on opens the
        # headphone stream (or says why it cannot; the voice went into the monitor buffer with nothing to play it),
        # off closes it once its fade-out has played
        if self.config.hear_myself:
            self._check_monitor()
        else:
            QTimer.singleShot(MONITOR_FADE_OUT_MS, self._stop_monitor_if_off)

    def _sync_ai_model_with_config(self) -> None:
        """A loaded profile can switch the AI voice on, or name another model. Without loading it here the callback
        would mute the voice (AI on, no model) until the next engine start, with nothing on screen saying why."""
        cfg = self.config
        streamer = self.engine.dsp.onnx_streamer
        if not cfg.enable_onnx or (
            streamer.active and streamer.loaded_path == cfg.onnx_model_path and not streamer.broken()
            and self._ai_load is None  # (else another model is about to take its place)
        ):
            return
        if cfg.onnx_model_path:
            if not streamer.active:
                cfg.enable_onnx = False  # on once it has loaded: until then the preset voice goes out, not silence
            self.load_onnx_model(cfg.onnx_model_path)  # reports success, a failure, or the HuBERT download
            return
        cfg.enable_onnx = False
        self._remember("enable_onnx")
        self._notify("warning", "No Model Selected", "The profile turns the AI voice on but names no model.")
        self.flags_changed.emit(self._flags_payload())
        self.onnx_changed.emit(self._onnx_payload("No model selected."))

    @pyqtSlot(str)
    def load_onnx_model(self, path: str) -> None:
        if not path:
            return
        self._start_ai_load(path, self._use_picked_model)  # beside the playing one, when the AI voice is playing

    def _use_picked_model(self, job: _AiLoad, ok: bool, message: str) -> None:
        path = job.path
        kept = not ok and self.engine.dsp.onnx_streamer.active  # it failed, and the AI voice goes on with its model
        if kept:
            message = f"{message} The current voice model keeps playing."
        else:
            self.config.onnx_model_path = path
            self.config.enable_onnx = ok and job.wanted
            self._remember("onnx_model_path", "enable_onnx")  # offered (or on) again at the next launch, no browsing
        self.flags_changed.emit(self._flags_payload())
        self.onnx_changed.emit(self._onnx_payload(message))
        self._tick()
        if ok:
            self._notify("success", "ONNX Voice Model", message)
        else:
            if message.startswith("NEED_HUBERT"):
                self.hubert_download_requested.emit(path)
            else:
                self._notify("error", "ONNX Voice Model", message)

    # ======================================================================================================
    # problem reports (Settings > Report a problem)
    # ======================================================================================================

    def _diagnostics_snapshot(self, qt_versions: str) -> dict:
        cfg = self.config
        payload = self._engine_payload()
        return {
            # the report said "stopped" (or "not started") while V-COMMS was waiting for an unplugged device, and never
            # why the last start failed: the one thing a "no audio" report needs
            "engine_state": payload["state"],
            "recover_tries": self._recover_tries if self._recovering else 0,
            "start_error": payload["error"] if not payload["running"] else "",
            "input": self._label_for("input"),
            "output": self._label_for("output"),
            "monitor": self._label_for("monitor"),
            "sample_rate": self._sample_rate(),
            "block_size": self._block_size(),
            "preset": cfg.active_preset,
            "flags": self._flags_payload(),
            "lite_mode": cfg.lite_mode,
            "stability_buffer": cfg.stability_buffer,
            "engine": self.engine.read_session_stats() if self.engine else {},
            "ai_model": self._ai_model_state(),
            "cpus_used": eng.allowed_cpu_count(),
            "qt_versions": qt_versions,
        }

    def _ai_model_state(self) -> dict:
        streamer = self.engine.dsp.onnx_streamer if self.engine else None
        if streamer is None:
            return {}
        return {
            "loaded": streamer.active,
            "kind": ("RVC" if streamer.is_rvc else "direct") if streamer.active else "",
            "runs_on": streamer.runs_on() if streamer.active else "",
            "own_process": streamer.hosted,
            "convert_ms": streamer.convert_ms,
            "hop_ms": streamer.hop_samples * 1000.0 / streamer.sr,
            "delay_ms": streamer.delay_ms(),
            "quick": streamer.quick,
            "fell_behind": streamer.fell_behind,
            "restarts": self._ai_restarts,
            "errors": streamer.error_count,
            "last_error": streamer.last_error,
        }

    @pyqtSlot(str)
    def prepare_report(self, qt_versions: str) -> None:
        """Gathers the diagnostics (the form shows them in full before anything is sent) and opens the form."""
        text = diagnostics.build_diagnostics(self._diagnostics_snapshot(qt_versions))
        self.report_ready.emit(
            {"diagnostics": text, "wait_s": self._report_limiter.wait_seconds(), "sending": self._report_sending}
        )

    @pyqtSlot(object)
    def submit_report(self, payload: dict) -> None:
        """Delivers the report on a worker thread, so the network never makes the UI (or the audio) wait."""
        if self._report_sending:
            self._notify("info", "Still sending", "The previous report has not finished yet.")
            return
        title = str(payload.get("title", ""))[:200]
        body = str(payload.get("body", ""))[: reporting.BODY_MAX]
        reply_to = str(payload.get("reply_to", "")).strip()
        if reply_to and not reporting.valid_email(reply_to):
            reply_to = ""
        self._report_sending = True
        applog.get_logger().info("Problem report: sending (%d characters)", len(body))

        def worker() -> None:
            try:
                result = reporting.submit(title, body, reply_to, self._report_limiter)
            except Exception as exc:  # the player's report must never be lost to a surprise
                result = {
                    "status": "fallback",
                    "reason": "failed",
                    "detail": f"unexpected error ({type(exc).__name__})",
                    "mailto": reporting.mailto_url(reporting.report_config.MAILTO_ADDRESS, title, body),
                    "text": reporting.report_text(title, body),
                    "address": reporting.report_config.MAILTO_ADDRESS,
                }
            self._report_done.emit(result)

        threading.Thread(target=worker, daemon=True, name="vcomms-report").start()

    @pyqtSlot(object)
    def _on_report_done(self, result: dict) -> None:
        self._report_sending = False
        detail = f" ({result['detail']})" if result.get("detail") else ""
        applog.get_logger().info("Problem report: %s%s", result.get("status"), detail)
        self.report_finished.emit(result)
