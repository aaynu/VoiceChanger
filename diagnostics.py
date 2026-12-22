"""
Plain-text description of this PC and the current audio setup. It is shown to the user in full before a problem
report is sent, so keep it short and free of anything personal: no audio, no files, and the Windows user name in
paths is replaced with %USERNAME%.
"""

from __future__ import annotations

import getpass
import os
import platform
import re
import sys
import sysconfig
from pathlib import Path
from typing import Dict, List

import applog
from appinfo import APP_NAME, APP_VERSION

LOG_LINES_IN_REPORT = 50


def scrub(text: str) -> str:
    """Replaces the Windows user name in any path (C:\\Users\\<name>\\..., /Users/<name>/...) with %USERNAME%."""
    names = set()
    for candidate in (os.environ.get("USERNAME"), _safe_getuser(), Path.home().name):
        if candidate and len(candidate) >= 2:
            names.add(candidate)
    for name in sorted(names, key=len, reverse=True):
        pattern = re.compile(r"(?<=[\\/])" + re.escape(name) + _NAME_END, re.IGNORECASE)
        text = pattern.sub("%USERNAME%", text)
    # The 8.3 short form Windows uses for a long user name or one with a space: %TEMP% is often
    # C:\Users\JOHNSM~1\AppData\Local\Temp, which still gave away most of the name
    return _SHORT_PROFILE.sub("%USERNAME%", text)


# what may follow a user name in a path: a separator, the end of the text, a quote, or the punctuation around a path
# quoted in a sentence or a tuple ("(C:\Users\name)", "C:\Users\name, ...")
_NAME_END = r"(?=[\\/]|\s|$|['\"),;\]])"
_SHORT_PROFILE = re.compile(r"(?<=[\\/]users[\\/])[^\\/\s'\"]{1,8}~\d+" + _NAME_END, re.IGNORECASE)


def _safe_getuser() -> str:
    try:
        return getpass.getuser()
    except Exception:
        return ""


def _registry_value(path: str, name: str):
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, path) as key:
            return winreg.QueryValueEx(key, name)[0]
    except Exception:
        return None


def windows_description() -> str:
    if sys.platform != "win32":
        return platform.platform()
    v = sys.getwindowsversion()
    name = "Windows 11" if v.build >= 22000 else "Windows 10"
    key = r"SOFTWARE\Microsoft\Windows NT\CurrentVersion"
    display = _registry_value(key, "DisplayVersion")
    revision = _registry_value(key, "UBR")
    build = f"build {v.build}" + (f".{revision}" if revision is not None else "")
    return f"{name}{' ' + str(display) if display else ''} ({build})"


def cpu_description() -> str:
    name = _registry_value(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0", "ProcessorNameString")
    name = " ".join(str(name).split()) if name else (platform.processor() or "unknown CPU")
    return f"{name} ({os.cpu_count() or '?'} logical cores)"


def architecture_description() -> str:
    """What the PC is versus what this Python was built for. An x64 Python on an ARM64 PC runs emulated."""
    host = platform.machine() or "unknown"
    build = sysconfig.get_platform()
    emulated = host.upper() == "ARM64" and build.lower().endswith("amd64")
    return f"{host} PC, Python build {build}" + (", x64 code emulated on ARM64" if emulated else "")


def build_diagnostics(snapshot: Dict, log_lines: int = LOG_LINES_IN_REPORT) -> str:
    """
    ``snapshot`` is assembled by the EngineBridge from the live engine: devices, sample rate, block size, preset,
    DSP statistics and the Lite mode state. Nothing else is collected.
    """
    s = snapshot
    stats = s.get("engine", {})
    on_off = lambda flag: "on" if flag else "off"
    flags = s.get("flags", {})
    block = s.get("block_size", 0)
    rate = s.get("sample_rate", 0) or 1
    lines: List[str] = [
        f"{APP_NAME} {APP_VERSION}",
        f"Windows: {windows_description()}",
        f"CPU: {cpu_description()}" + (f", V-COMMS uses {s['cpus_used']}" if s.get("cpus_used") else ""),
        f"Architecture: {architecture_description()}",
        f"Python {platform.python_version()}  |  {s.get('qt_versions', 'Qt: unknown')}",
        f"Microphone: {s.get('input', '-') or '-'}",
        f"Cable output: {s.get('output', '-') or '-'}",
        f"Headphone monitor: {s.get('monitor', '-') or '-'}",
        f"Sample rate: {rate} Hz  |  Block size: {block} samples ({block / rate * 1000.0:.1f} ms)",
        f"Preset: {s.get('preset', '-')}  |  Bypass: {on_off(flags.get('bypass_effects'))}  |  "
        f"Muted: {on_off(flags.get('mic_muted'))}  |  Hear Myself: {on_off(flags.get('hear_myself'))}  |  "
        f"AI model: {on_off(flags.get('enable_onnx'))}",
        f"Lite mode: {on_off(s.get('lite_mode'))}  |  Stability buffer: {on_off(s.get('stability_buffer'))}",
    ]
    known_state = s.get("engine_state", "")
    state = known_state or ("running" if stats.get("running") else "stopped")
    if state == "waiting":
        tries = s.get("recover_tries", 0)
        state = f"waiting for its devices to come back, {tries} {'try' if tries == 1 else 'tries'} so far"
    elif state == "error":
        state = "stopped after a failed start"
    if stats.get("blocks"):
        lines.append(
            f"Audio engine: {state}  |  "
            f"DSP time per block: mean {stats['mean_dsp_ms']:.2f} ms, worst {stats['worst_dsp_ms']:.2f} ms "
            f"over {stats['blocks']} blocks  |  dropouts: {stats.get('xruns', 0)}"
        )
        if stats.get("callback_errors"):
            lines.append(
                f"Audio callback errors: {stats['callback_errors']} blocks muted, first: "
                f"{str(stats.get('last_callback_error', ''))[:200]}"
            )
    elif known_state and known_state != "stopped":
        lines.append(f"Audio engine: {state} (no DSP timing yet)")
    else:
        lines.append("Audio engine: not started since launch (no DSP timing yet)")
    if s.get("start_error"):
        lines.append(f"Last start error: {str(s['start_error'])[:600]}")
    ai = s.get("ai_model") or {}
    if ai.get("loaded") or ai.get("errors") or ai.get("restarts"):
        line = f"AI model: {'loaded (' + ai.get('kind', '') + ')' if ai.get('loaded') else 'not loaded'}"
        if ai.get("runs_on"):
            line += f" on {ai['runs_on']}" + ("" if ai.get("own_process") else ", inside the app's own process")
        if ai.get("convert_ms"):
            line += f"  |  {ai['convert_ms']:.0f} ms per {ai['hop_ms']:.0f} ms of speech, {ai['delay_ms']:.0f} ms behind the microphone"
        if ai.get("quick"):
            line += "  |  quicker voice on"
        if ai.get("fell_behind"):
            line += f"  |  too slow {ai['fell_behind']} times (speech skipped)"
        if ai.get("restarts"):
            line += f"  |  loaded again {ai['restarts']} times after it broke"
        if ai.get("errors"):
            line += f"  |  {ai['errors']} conversion errors, last: {str(ai.get('last_error', ''))[:200]}"
        lines.append(line)

    log = applog.tail(log_lines)
    lines.append("")
    lines.append(f"Last {len(log)} log lines:" if log else "No log file yet.")
    lines.extend(log)
    return scrub("\n".join(lines))
