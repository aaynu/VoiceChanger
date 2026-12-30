"""reporting, appdata (folders and the v1.0.2 migration), diagnostics, applog, winintegration and the two model
downloaders (against a local HTTP server)."""

from __future__ import annotations

import hashlib
import http.server
import io
import json
import logging
import os
import random
import string
import sys
import threading
import time
import urllib.error
from contextlib import contextmanager, redirect_stdout
from pathlib import Path

import pytest
from PyQt6.QtCore import Qt

import appdata
import applog
import diagnostics
import engine as eng
import presets as pr
import report_config
import reporting
import winintegration as wi
from conftest import ITERATIONS, SEEDS


# ------------------------------------------------------------------------------------------------ reporting
@pytest.mark.parametrize("seed", SEEDS)
def test_validate_report_form(seed):
    rnd = random.Random(seed)
    summary = "".join(rnd.choice(string.ascii_letters + " ") for _ in range(rnd.randint(0, 100)))
    desc = "".join(rnd.choice(string.ascii_letters + " \n") for _ in range(rnd.randint(0, 4100)))
    reply = rnd.choice(["", "me@example.com", "not-an-email", "a@b", "x@y.co", " spaced@ex.org "])
    rtype = rnd.choice(list(reporting.REPORT_TYPES) + ["Other"])
    errors = reporting.validate(rtype, summary, desc, reply)
    assert ("type" in errors) == (rtype not in reporting.REPORT_TYPES)
    assert ("summary" in errors) == (not summary.strip() or len(summary.strip()) > reporting.SUMMARY_MAX)
    assert ("description" in errors) == (not desc.strip() or len(desc.strip()) > reporting.DESCRIPTION_MAX)
    assert ("reply_to" in errors) == (bool(reply.strip()) and not reporting.valid_email(reply))


@pytest.mark.parametrize("seed", SEEDS)
def test_mailto_link_always_fits_and_returns(seed):
    """Japanese / emoji text used to loop forever here (and the report thread held the GIL the whole time)."""
    rnd = random.Random(seed)
    alphabets = ["abc def ", "日本語のテキスト", "ü€ß", "😀🎮🔊", "%&?=#+ \n"]
    for _ in range(20):
        alphabet = rnd.choice(alphabets)
        title = reporting.build_title("Bug", "".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 80))))
        body = "".join(rnd.choice(rnd.choice(alphabets)) for _ in range(rnd.randint(0, 6000)))
        t0 = time.perf_counter()
        url = reporting.mailto_url("dev@example.com", title, body)
        assert time.perf_counter() - t0 < 1.0
        assert url.startswith("mailto:dev@example.com?subject=") and len(url) <= reporting.MAILTO_URL_MAX
    assert len(reporting.mailto_url("a@b.cd", "題" * 3000, "本" * 3000)) <= reporting.MAILTO_URL_MAX
    short = reporting.mailto_url("a@b.cd", "t", "short body")
    assert short.endswith("body=short%20body")


class FakeResponse:
    def __init__(self, status=200, body=b"{}"):
        self.status, self._body = status, body

    def read(self, n=-1):
        return self._body

    def getcode(self):
        return self.status

    def close(self):
        pass


@pytest.mark.parametrize("seed", SEEDS)
def test_post_report_outcomes(seed):
    rnd = random.Random(seed)
    sent = []

    def opener_for(result):
        def opener(request, timeout):
            sent.append(request)
            if isinstance(result, Exception):
                raise result
            return result
        return opener

    ok_cases = [FakeResponse(200, b'{"ok": true}'), FakeResponse(201, b""), FakeResponse(200, b"not json"),
                FakeResponse(200, b"[" * 100000)]  # a 2xx body nested past the recursion limit is not a crash
    bad_cases = [FakeResponse(500), FakeResponse(200, b'{"ok": false}'), FakeResponse(200, b'{"errors": ["x"]}'),
                 urllib.error.HTTPError("u", 403, "no", {}, None), urllib.error.URLError("dns"), TimeoutError()]
    reply = rnd.choice(["", "me@example.com"])
    reporting.post_report("https://formspree.io/f/abc", "T", "B" * rnd.randint(0, 20000), reply,
                          opener=opener_for(rnd.choice(ok_cases)))
    request = sent[-1]
    body = request.data.decode()
    assert request.get_method() == "POST" and "_subject=T" in body and len(body) < reporting.BODY_MAX * 3 + 500
    assert ("_replyto" in body) == bool(reply)
    with pytest.raises(reporting.ReportError):
        reporting.post_report("https://formspree.io/f/abc", "T", "B", "", opener=opener_for(rnd.choice(bad_cases)))
    with pytest.raises(reporting.ReportError):
        reporting.post_report("http://insecure.example", "T", "B", "", opener=opener_for(FakeResponse()))


def test_rate_limiter_and_submit():
    now = [1000.0]
    limiter = reporting.RateLimiter(interval=60, clock=lambda: now[0])
    first = reporting.submit("T", "B", "", limiter)  # the shipped config is a placeholder: mail fallback
    assert first["status"] == "fallback" and first["reason"] == "no_key" and first["mailto"].startswith("mailto:")
    assert reporting.submit("T", "B", "", limiter) == {"status": "rate_limited", "wait_s": 60}
    now[0] += 59.5
    assert reporting.submit("T", "B", "", limiter)["wait_s"] == 1
    now[0] += 1
    sent = reporting.submit("T", "B", "", limiter, endpoint="https://formspree.io/f/x",
                            opener=lambda r, t: FakeResponse(200, b'{"ok": true}'))
    assert sent == {"status": "sent"}
    now[0] += 61

    def explode(*_a):
        raise ValueError("surprise")

    failed = reporting.submit("T", "B", "", limiter, endpoint="https://formspree.io/f/x", opener=explode)
    assert failed["status"] == "fallback" and "ValueError" in failed["detail"] and failed["text"].startswith("Subject: T")
    assert reporting.is_placeholder(report_config.FORM_ENDPOINT)
    assert reporting.is_placeholder_address(report_config.MAILTO_ADDRESS)
    assert not reporting.is_placeholder_address("dev@realmail.com")
    assert reporting._NoRedirect().redirect_request(None, None, 302, "", {}, "https://evil.example") is None


# ------------------------------------------------------------------------------------------------ appdata
def test_folders_live_in_appdata(isolated_home):
    assert appdata.roaming_dir() == isolated_home / "Roaming" / "V-COMMS"
    assert appdata.local_dir() == isolated_home / "Local" / "V-COMMS"
    for fn, name in ((appdata.profile_path, "tactical_voice_profile.json"), (appdata.presets_path, "custom_presets.json"),
                     (appdata.hotkeys_path, "hotkeys.json"), (appdata.settings_path, "settings.ini")):
        assert fn() == appdata.roaming_dir() / name
    assert appdata.documents_dir().is_dir()


def _legacy_library(path: Path, names, drive=0.0):
    entries = [{"name": n, "params": {"pitch_semitones": i, "drive_db": drive}} for i, n in enumerate(names)]
    path.write_text(json.dumps({"format": pr.LIBRARY_FORMAT, "version": 1, "presets": entries}))


@pytest.mark.parametrize("seed", SEEDS)
def test_migration_from_v102(isolated_home, seed):
    rnd = random.Random(seed)
    home = isolated_home / "home"
    downloads, desktop = home / "Downloads", home / "Desktop"
    downloads.mkdir()
    desktop.mkdir()
    old_profile = json.dumps(asdict_config(block_size=128))
    (downloads / appdata.PROFILE_FILENAME).write_text(old_profile)
    newer = json.dumps(asdict_config(block_size=512))
    (desktop / appdata.PROFILE_FILENAME).write_text(newer)
    os.utime(downloads / appdata.PROFILE_FILENAME, (time.time() - 100, time.time() - 100))
    names_a = [f"A{i}" for i in range(rnd.randint(0, 5))] + ["Shared"]
    names_b = [f"B{i}" for i in range(rnd.randint(0, 5))] + ["Shared"]
    _legacy_library(downloads / appdata.PRESETS_FILENAME, names_a, drive=1.0)
    _legacy_library(desktop / appdata.PRESETS_FILENAME, names_b, drive=2.0)  # "Shared" differs between the two
    _legacy_library(home / "Documents" / appdata.PRESETS_FILENAME, names_a, drive=1.0) if (home / "Documents").is_dir() else None
    report = appdata.migrate_legacy()
    assert report["profile"].endswith(str(Path("Desktop") / appdata.PROFILE_FILENAME))  # the newest one
    assert appdata.profile_path().read_text() == newer
    lib = pr.PresetLibrary(appdata.presets_path())
    lib.load()
    assert set(lib.names()) >= set(names_a) | set(names_b) - {"Shared"}
    assert "Shared (2)" in lib.names()  # same name, different settings: kept as a copy
    assert (downloads / appdata.PRESETS_FILENAME).exists()  # the old files are never deleted
    assert appdata.migrate_legacy() == {"skipped": True}
    assert "skipped" not in appdata.migrate_legacy(force=True)


def asdict_config(**kw):
    from dataclasses import asdict

    return asdict(eng.AppConfig(**kw))


def test_migration_survives_a_damaged_library(isolated_home):
    downloads = isolated_home / "home" / "Downloads"
    downloads.mkdir()
    (downloads / appdata.PRESETS_FILENAME).write_text("{ damaged")
    appdata.presets_path().write_text("{ also damaged")
    report = appdata.migrate_legacy()
    assert any(e.startswith("presets:") for e in report["errors"])
    assert appdata.presets_path().read_text() == "{ also damaged"  # never overwritten


def test_migration_reads_an_installer_folder_list_written_in_ansi(isolated_home):
    """The installer writes legacy_dirs.txt in the ANSI code page: an accented user name must not stop the migration."""
    old = isolated_home / "home" / "Jos\u00e9e" / "Old V-COMMS"
    old.mkdir(parents=True)
    profile = json.dumps(asdict_config(block_size=512))
    (old / appdata.PROFILE_FILENAME).write_text(profile)
    listing = appdata.local_dir() / appdata.LEGACY_DIRS_FILENAME
    listing.write_bytes((str(old) + "\r\n").encode(appdata.ANSI_ENCODING))
    assert old in appdata._installer_dirs()
    report = appdata.migrate_legacy()
    assert report["profile"] == str(old / appdata.PROFILE_FILENAME) and not report["errors"]
    assert appdata.profile_path().read_text() == profile


def test_old_hotkeys_file_moves(isolated_home):
    appdata.local_dir().joinpath(appdata.HOTKEYS_FILENAME).write_text('{"hotkeys": {}}')
    report = appdata.migrate_legacy()
    assert report["hotkeys"] and appdata.hotkeys_path().exists()


# ------------------------------------------------------------------------------------------------ diagnostics & log
@pytest.mark.parametrize("seed", SEEDS)
def test_scrub_hides_the_user_name(monkeypatch, seed):
    rnd = random.Random(seed)
    name = "".join(rnd.choice(string.ascii_letters) for _ in range(rnd.randint(2, 12)))
    monkeypatch.setenv("USERNAME", name)
    text = f"C:\\Users\\{name}\\AppData\\x and /home/{name}/y and '{name}' alone and C:\\Users\\{name}"
    out = diagnostics.scrub(text)
    assert f"\\Users\\{name}\\" not in out and f"/{name}/" not in out
    assert out.count("%USERNAME%") >= 3


def test_scrub_hides_short_and_bracketed_user_names(monkeypatch):
    monkeypatch.setenv("USERNAME", "John Smith")
    text = ("TEMP=C:\\Users\\JOHNSM~1\\AppData\\Local\\Temp, home (C:\\Users\\John Smith), "
            "('C:/Users/John Smith', 2) and C:\\Users\\JOHNSM~12")
    out = diagnostics.scrub(text)
    assert "JOHNSM" not in out and "John Smith" not in out, out
    assert out.count("%USERNAME%") == 4
    assert diagnostics.scrub("C:\\Users\\Public\\x") == "C:\\Users\\Public\\x"  # not a user's own folder


def test_diagnostics_text(isolated_home):
    applog.setup_logging()
    applog.get_logger().info("hello from the test")
    for h in applog.get_logger().handlers:
        h.flush()
    snapshot = {"input": "Mic [WASAPI]", "output": "CABLE Input [WASAPI]", "monitor": "", "sample_rate": 48000,
                "block_size": 256, "preset": "Deep Shadow (Omen)", "flags": {"bypass_effects": True}, "lite_mode": False,
                "stability_buffer": True, "engine": {"blocks": 10, "running": True, "mean_dsp_ms": 0.1,
                                                     "worst_dsp_ms": 0.4, "xruns": 2, "callback_errors": 4,
                                                     "last_callback_error": "ValueError: boom"},
                "ai_model": {"loaded": True, "kind": "RVC", "errors": 3, "last_error": "RuntimeError: boom"},
                "qt_versions": "Qt x"}
    text = diagnostics.build_diagnostics(snapshot)
    assert "Block size: 256 samples (5.3 ms)" in text and "Bypass: on" in text and "dropouts: 2" in text
    assert "AI model: loaded (RVC)  |  3 conversion errors, last: RuntimeError: boom" in text
    assert "Audio callback errors: 4 blocks muted, first: ValueError: boom" in text
    assert "hello from the test" in text
    assert "not started" in diagnostics.build_diagnostics({})
    waiting = diagnostics.build_diagnostics({"engine_state": "waiting", "recover_tries": 1, "start_error": "OSError: x"})
    assert "Audio engine: waiting for its devices to come back, 1 try so far (no DSP timing yet)" in waiting
    assert "Last start error: OSError: x" in waiting


def test_logging_and_excepthook(isolated_home):
    logger = applog.setup_logging()
    assert applog.setup_logging() is logger  # idempotent: still exactly one file handler of ours
    assert sum(1 for h in logger.handlers if getattr(h, "_vcomms", False)) == 1
    seen = []
    old_hook, old_thread_hook = sys.excepthook, threading.excepthook
    try:
        applog.install_excepthooks(on_error=seen.append)
        stderr = io.StringIO()
        sys.__stderr__, real = stderr, sys.__stderr__
        try:
            try:
                raise ValueError("kaboom")
            except ValueError:
                sys.excepthook(*sys.exc_info())
            t = threading.Thread(target=lambda: 1 / 0)
            t.start()
            t.join()
        finally:
            sys.__stderr__ = real
    finally:
        sys.excepthook, threading.excepthook = old_hook, old_thread_hook
    assert seen == ["ValueError: kaboom", "ZeroDivisionError: division by zero"]
    for h in logger.handlers:
        h.flush()
    tail = "\n".join(applog.tail(200))
    assert "kaboom" in tail and "ZeroDivisionError" in tail
    assert applog.log_path().is_relative_to(isolated_home)


# ------------------------------------------------------------------------------------------------ winintegration
def test_second_copy_is_detected_from_the_saved_last_error(monkeypatch):
    """claim_instance reads the error ctypes saved right after CreateMutexW, not a later GetLastError() call."""
    import ctypes

    class FakeKernel32:
        class CreateMutexW:
            restype = None

            def __new__(cls, *_args):
                saved["error"] = wi.ERROR_ALREADY_EXISTS
                return 1234

        @staticmethod
        def GetLastError():
            return 0  # what a later call can see once something else has reset it

        @staticmethod
        def CloseHandle(handle):
            closed.append(handle.value)

    closed = []
    saved = {"error": 0}
    opened = []
    monkeypatch.setattr(wi.sys, "platform", "win32")
    monkeypatch.setattr(wi, "_mutex_handle", None)
    monkeypatch.setattr(ctypes, "WinDLL", lambda name, use_last_error=False: opened.append((name, use_last_error)) or FakeKernel32, raising=False)
    monkeypatch.setattr(ctypes, "get_last_error", lambda: saved["error"], raising=False)
    assert wi.claim_instance() is False and opened == [("kernel32", True)]
    assert closed == [1234] and wi._mutex_handle is None  # its own handle would keep the mutex alive after the other copy
    saved["error"] = 0
    FakeKernel32.CreateMutexW.__new__ = lambda cls, *_a: 99
    assert wi.claim_instance() is True and wi._mutex_handle == 99 and closed == [1234]


class _Clock:
    def __init__(self):
        self.now = 100.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_a_launch_right_after_exit_takes_over_from_the_copy_on_its_way_out(monkeypatch):
    """The copy that was still ending held the mutex and no longer answered: the new one asked it for its window for 30
    seconds and ended. Nothing opened."""
    import val_voice_changer
    import vcomms_main

    clock, asked, ran, told = _Clock(), [], [], []
    ends_at, answers = 103.0, False
    monkeypatch.setattr(vcomms_main, "time", clock)
    monkeypatch.setattr(vcomms_main, "_send", lambda command, timeout_ms=1500: asked.append(command) or answers)
    monkeypatch.setattr(wi, "claim_instance", lambda: clock.now >= ends_at)
    monkeypatch.setattr(wi, "message_box", told.append, raising=False)
    monkeypatch.setattr(val_voice_changer, "main", lambda argv=None: ran.append(argv) or 0)
    monkeypatch.setattr(appdata, "use_documents_as_working_dir", lambda: None)
    monkeypatch.setattr(wi, "repair_autostart", lambda: False, raising=False)
    assert vcomms_main.main([]) == 0
    assert ran == [[]] and clock.now < 104.0 and set(asked) == {"show"} and not told
    # a copy that is there and answers shows its window, and this one ends
    clock.now, ends_at, answers = 100.0, 1e9, True
    assert vcomms_main.main([]) == 0 and len(ran) == 1 and clock.now == 100.0
    # one that never answers (frozen): said, instead of a double click that does nothing
    answers = False
    assert vcomms_main.main([]) == 0 and len(ran) == 1 and 129.0 < clock.now < 132.0
    assert len(told) == 1 and "does not answer" in told[0]
    assert vcomms_main.main(["--background"]) == 0 and len(told) == 1  # at sign-in: nothing to show, nothing to say


def test_quit_reaches_a_copy_that_is_still_starting(monkeypatch):
    """--quit asked once: a copy that was still loading did not hear it, and the installer ran into its files."""
    import vcomms_main

    clock, asked, running = _Clock(), [], [True]

    def send(command, timeout_ms=1500):
        asked.append((command, clock.now))
        if clock.now < 102.0:
            return False  # its window is not there yet
        running.clear()
        return True

    monkeypatch.setattr(vcomms_main, "time", clock)
    monkeypatch.setattr(vcomms_main, "_send", send)
    monkeypatch.setattr(wi, "instance_running", lambda: bool(running))
    assert vcomms_main.main(["--quit"]) == 0 and not running and clock.now < 103.0
    assert vcomms_main.main(["--quit"]) == 0 and len({c for c, _ in asked}) == 1  # none running
    # once it has answered it is not asked again while it ends, and one that never ends is not waited for without end
    running.append(True)
    asked.clear()
    monkeypatch.setattr(vcomms_main, "_send", lambda command, timeout_ms=1500: asked.append(command) or True)
    assert vcomms_main.main(["--quit"]) == 1 and asked == ["quit"]


def test_window_icon_handles_keep_all_64_bits(monkeypatch):
    """A 64-bit exe's module base sits above 4 GB: GetModuleHandleW and LoadImageW must return pointers, not ints."""
    import ctypes

    import val_voice_changer as vvc

    calls = []

    class Fn:
        def __init__(self, name, result):
            self.name, self.result, self.restype, self.argtypes = name, result, None, None

        def __call__(self, *args):
            calls.append((self.name, args, self.restype, self.argtypes))
            return self.result

    base, icon = 0x7FF6_1234_0000, 0x1_0000_0ABC
    libs = {"kernel32": {"GetModuleHandleW": Fn("GetModuleHandleW", base)},
            "user32": {"LoadImageW": Fn("LoadImageW", icon), "SendMessageW": Fn("SendMessageW", 0)}}

    class Lib:
        def __init__(self, name):
            self.__dict__.update(libs[name])

    monkeypatch.setattr(ctypes, "WinDLL", Lib, raising=False)
    vvc.set_native_window_icons(0x1_2345_6789)
    by_name = {}
    for name, args, restype, argtypes in calls:
        by_name.setdefault(name, []).append((args, restype, argtypes))
    assert all(restype is ctypes.c_void_p for _a, restype, _t in by_name["GetModuleHandleW"] + by_name["LoadImageW"])
    assert all(args[0] == base and argtypes[0] is ctypes.c_void_p for args, _r, argtypes in by_name["LoadImageW"])
    sent = by_name["SendMessageW"]
    assert [args for args, _r, _t in sent] == [(0x1_2345_6789, 0x0080, 1, icon), (0x1_2345_6789, 0x0080, 0, icon)]
    assert all(argtypes == [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t] for _a, _r, argtypes in sent)


def test_the_exes_icon_is_only_put_on_the_window_in_the_built_exe(monkeypatch):
    """Run from source, the process's module is python.exe, whose icon resource 1 is Python's logo: setting it replaced
    the V-COMMS icon Qt had given the window and its taskbar button."""
    import val_voice_changer as vvc

    sent = []
    monkeypatch.setattr(vvc, "set_native_window_icons", sent.append)

    class Window:
        def winId(self):  # noqa: N802 (Qt's name)
            return 0x1_2345_6789

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert vvc.apply_native_window_icons(Window()) is False and sent == []  # from source: Qt's icon stays
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert vvc.apply_native_window_icons(Window()) is True and sent == [0x1_2345_6789]
    monkeypatch.setattr(sys, "platform", "linux")
    assert vvc.apply_native_window_icons(Window()) is False and len(sent) == 1

    def broken(_hwnd):
        raise OSError("no such resource")

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(vvc, "set_native_window_icons", broken)
    assert vvc.apply_native_window_icons(Window()) is False  # never stops the app from starting


class _FakeWinreg:
    """The registry as winintegration uses it: keys of named values, by path."""

    HKEY_CURRENT_USER, KEY_SET_VALUE, KEY_QUERY_VALUE, REG_SZ = "HKCU", 2, 1, 1

    def __init__(self, keys):
        self.keys = keys

    @contextmanager
    def OpenKey(self, hive, path, reserved=0, access=1):  # noqa: N802
        if path not in self.keys:
            raise FileNotFoundError(2, "no such key")
        yield (path, access)

    @contextmanager
    def CreateKey(self, hive, path):  # noqa: N802
        self.keys.setdefault(path, {})
        yield (path, 3)

    def QueryValueEx(self, key, name):  # noqa: N802
        if name not in self.keys[key[0]]:
            raise FileNotFoundError(2, "no such value")
        return self.keys[key[0]][name], 1

    def SetValueEx(self, key, name, reserved, kind, value):  # noqa: N802
        assert key[1] & self.KEY_SET_VALUE, "the key was opened for reading"
        self.keys[key[0]][name] = value

    def DeleteValue(self, key, name):  # noqa: N802
        if name not in self.keys[key[0]]:
            raise FileNotFoundError(2, "no such value")
        del self.keys[key[0]][name]


def test_start_with_windows_follows_v_comms_to_another_folder(monkeypatch, tmp_path):
    """The Run entry named the folder V-COMMS used to be in: Settings said On, and nothing started at sign-in."""
    old, new = tmp_path / "Downloads" / "V-COMMS.exe", tmp_path / "Games" / "V-COMMS.exe"
    new.parent.mkdir()
    new.write_bytes(b"")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(new))
    run = {wi.APP_NAME: f'"{old}" {wi.BACKGROUND_ARG}', "Other": '"C:\\gone.exe"'}
    disabled = {wi.APP_NAME: b"\x03" + bytes(11)}
    monkeypatch.setattr(wi, "_winreg", lambda: _FakeWinreg({wi.RUN_KEY: run, wi.STARTUP_APPROVED_KEY: disabled}))
    assert wi.repair_autostart() is True
    assert run == {wi.APP_NAME: f'"{new}" {wi.BACKGROUND_ARG}', "Other": '"C:\\gone.exe"'}
    assert disabled and wi.autostart_enabled() is False  # switched off in Task Manager: it stays off
    disabled.clear()
    assert wi.autostart_enabled() is True and wi.repair_autostart() is False
    old.parent.mkdir()
    old.write_bytes(b"")
    run[wi.APP_NAME] = f'"{old}" {wi.BACKGROUND_ARG}'
    assert wi.repair_autostart() is False and str(old) in run[wi.APP_NAME]  # another copy that is there: the player's choice
    del run[wi.APP_NAME]
    assert wi.repair_autostart() is False and wi.APP_NAME not in run  # off stays off
    assert wi.set_autostart(True) and str(new) in run[wi.APP_NAME] and wi.set_autostart(False) and wi.APP_NAME not in run


class _FakeAudioDevices(_FakeWinreg):
    """Windows' list of audio devices: (flow, name, driver, state), each under a GUID."""

    HKEY_LOCAL_MACHINE = "HKLM"

    def __init__(self, devices):
        super().__init__({f"{wi.MMDEVICES}\\Render": {}, f"{wi.MMDEVICES}\\Capture": {}})
        for n, (flow, name, driver, state) in enumerate(devices):
            root = f"{wi.MMDEVICES}\\{flow}\\{{{n}}}"
            self.keys[root] = {"DeviceState": state}
            self.keys[root + r"\Properties"] = {wi.PKEY_DEVICE_NAME: name, wi.PKEY_INTERFACE_NAME: driver}

    class Key(tuple):  # (a key can be kept, and closes itself at the end of a "with")
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

    def OpenKey(self, hive, path, reserved=0, access=1):  # noqa: N802
        path = path if isinstance(hive, str) else f"{hive[0]}\\{path}"
        if path not in self.keys:
            raise FileNotFoundError(2, "no such key")
        return self.Key((path, access))

    def EnumKey(self, key, i):  # noqa: N802
        subkeys = [k for k in self.keys if k.startswith(key[0] + "\\") and "\\" not in k[len(key[0]) + 1 :]]
        if i >= len(subkeys):
            raise OSError(259, "no more data")
        return subkeys[i][len(key[0]) + 1 :]


@pytest.mark.parametrize("seed", range(20))
def test_any_of_the_virtual_cables_will_do(monkeypatch, seed):
    """With CABLE-A or the Hi-Fi Cable, or a CABLE Output that the player had given a name of their own, the first-run setup
    told a player whose setup worked to install VB-CABLE."""
    rng = random.Random(seed)
    vb, a, hifi = "VB-Audio Virtual Cable", "VB-Audio Cable A", "VB-Audio Hi-Fi Cable"
    others = [("Render", "Speakers", "Realtek Audio", 1), ("Capture", "Microphone", "Realtek Audio", 1),
              ("Render", "HDMI cable", "NVIDIA High Definition Audio", 1), ("Capture", "Headset", "USB Audio", 8)]

    def status(*devices):
        listed = others + list(devices)
        rng.shuffle(listed)
        monkeypatch.setattr(wi, "_winreg", lambda: _FakeAudioDevices([(f, n, d, int(s)) for f, n, d, s in listed]))
        got = wi.cable_status()
        return got["input"], got["output"], got["input_name"], got["output_label"], got["voicemeeter"]

    def pair(driver, name, states=(1, 1)):
        return [("Render", f"{name} Input", driver, states[0]), ("Capture", f"{name} Output", driver, states[1])]

    assert status() == ("missing", "missing", "", "", "missing")
    good = ("ok", "ok", "CABLE Input", f"CABLE Output ({vb})", "missing")
    assert status(*pair(vb, "CABLE")) == good
    assert status(*pair(vb, "CABLE"), ("Render", "CABLE In 16ch", vb, 1), *pair(a, "CABLE-A"), *pair(hifi, "Hi-Fi Cable")) == good
    assert status(*pair(a, "CABLE-A")) == ("ok", "ok", "CABLE-A Input", f"CABLE-A Output ({a})", "missing")
    assert status(*pair(hifi, "Hi-Fi Cable"), *pair(vb, "CABLE", (2, 1)))[2] == "Hi-Fi Cable Input"  # (the other is off)
    renamed = status(("Render", "To the game", vb, 1), ("Capture", "My voice", vb, 1))
    assert renamed == ("ok", "ok", "To the game", f"My voice ({vb})", "missing")
    assert status(*pair(vb, "CABLE", (1, 2)))[:2] == ("ok", "disabled")
    assert status(*pair(vb, "CABLE", (2, 2)), *pair(vb, "CABLE", (1, 1)))[:2] == ("ok", "ok")  # an old copy, switched off
    assert status(("Render", "CABLE Input", vb, 1))[:2] == ("ok", "missing")
    meeter = "VB-Audio VoiceMeeter VAIO"
    assert status(*pair(meeter, "VoiceMeeter")) == ("missing", "missing", "", "", "ok")
    assert status(*pair(meeter, "VoiceMeeter"), *pair(vb, "CABLE")) == good[:4] + ("ok",)


@pytest.mark.skipif(sys.platform == "win32", reason="on Windows these write the real Run key and open Settings")
def test_windows_helpers_are_safe_elsewhere():
    assert wi.claim_instance() is True and wi.instance_running() is False
    assert wi.autostart_enabled() is False and wi.set_autostart(True) is False and wi.repair_autostart() is False
    assert wi.cable_status() == {"input": "unknown", "output": "unknown"} and wi.mic_privacy() == "unknown"
    assert wi.open_uri("ms-settings:sound") is False
    cmd = wi.launch_command()
    assert cmd.endswith(wi.BACKGROUND_ARG) and "vcomms_main.py" in cmd
    assert wi.server_name().startswith("V-COMMS-")
    wi.allow_other_to_take_focus()


# ------------------------------------------------------------------------------------------------ downloaders
class _Handler(http.server.BaseHTTPRequestHandler):
    routes = {}

    def do_GET(self):  # noqa: N802
        route = self.routes.get(self.path)
        if route is None:
            self.send_response(404)
            self.end_headers()
            return
        body, declared = route
        self.send_response(200)
        self.send_header("Content-Length", str(declared if declared is not None else len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


@contextmanager
def file_server(routes):
    _Handler.routes = routes
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("seed", SEEDS)
def test_cli_model_downloader(tmp_path, seed, monkeypatch):
    import download_rvc_models as dl

    rnd = random.Random(seed)
    good = os.urandom(rnd.randint(1000, 300000))
    digest = hashlib.sha256(good).hexdigest()
    routes = {"/good": (good, None), "/bad": (os.urandom(len(good)), None), "/short": (good[: len(good) // 2], len(good))}
    with file_server(routes) as base, redirect_stdout(io.StringIO()):
        dest = tmp_path / "model.onnx"
        assert dl.download_file([f"{base}/missing", f"{base}/bad", f"{base}/short", f"{base}/good"], dest, digest)
        assert dest.read_bytes() == good and not dest.with_suffix(".tmp").exists()
        dest.unlink()
        assert not dl.download_file([f"{base}/short"], dest, None)  # cut-off download: refused even without a hash
        assert not dl.download_file([f"{base}/bad"], dest, digest)
        assert not dest.exists() and not dest.with_suffix(".tmp").exists()
        big = tmp_path / "big.onnx"  # an existing file over 10 MB is only kept when its checksum matches
        big.write_bytes(b"\0" * 10_000_001)
        assert dl.download_file([f"{base}/good"], big, digest) and big.read_bytes() == good
    assert dl.SHA256["vec-768-layer-12.onnx"] == "b3886e7dff1495cda514f94f4680a7b1261e05d6929f5c764cdb17934b413c2a"


@pytest.mark.parametrize("seed", SEEDS)
def test_hubert_downloader(isolated_home, qapp, monkeypatch, seed):
    import hubert_downloader as hd

    rnd = random.Random(seed)
    good = os.urandom(rnd.randint(2000, 200000))
    monkeypatch.setattr(hd, "HUBERT_SHA256", hashlib.sha256(good).hexdigest())
    monkeypatch.setattr(hd, "MIN_MODEL_BYTES", 1000)
    routes = {"/good": (good, None), "/bad": (good[::-1], None), "/tiny": (b"<html>404</html>", None)}
    with file_server(routes) as base:
        monkeypatch.setattr(hd, "HUBERT_MIRRORS", [f"{base}/missing", f"{base}/bad", f"{base}/good"])
        worker = hd.HuBERTDownloadWorker()
        results, progress = [], []
        worker.finished.connect(lambda ok, msg: results.append((ok, msg)))
        worker.progress.connect(lambda *a: progress.append(a))
        worker.run()  # synchronously: the signals are delivered directly
        assert results and results[-1][0] is True, results
        assert worker.dest_path.read_bytes() == good and worker.dest_path.parent == appdata.roaming_dir() / "models"
        assert progress and progress[-1][0] == 100
        monkeypatch.setattr(hd, "HUBERT_MIRRORS", [f"{base}/tiny", f"{base}/missing"])
        results.clear()
        worker.run()
        assert results == [(False, hd.NO_MIRROR_MESSAGE + " (HTTP 404)")]  # the network's own reason, for support
        assert not list(worker.dest_path.parent.glob("*.tmp"))
        # every mirror answered, with the wrong file: not a connection problem
        monkeypatch.setattr(hd, "HUBERT_MIRRORS", [f"{base}/bad", f"{base}/tiny"])
        results.clear()
        worker.run()
        assert results == [(False, hd.MISMATCH_MESSAGE)]
        # the disk is full: said so, and the other mirrors are not downloaded for nothing
        monkeypatch.setattr(hd, "HUBERT_MIRRORS", [f"{base}/good", f"{base}/good"])
        replaced = []

        def full_disk(src, dst):
            replaced.append(dst)
            raise OSError(28, "No space left on device")

        real_replace = os.replace
        monkeypatch.setattr(hd.os, "replace", full_disk)
        results.clear()
        worker.run()
        monkeypatch.setattr(hd.os, "replace", real_replace)
        assert len(replaced) == 1 and len(results) == 1 and results[0][0] is False
        assert "No space left on device" in results[0][1] and "disk space" in results[0][1]
        assert not list(worker.dest_path.parent.glob("*.tmp"))
        # a models folder that cannot be made: the dialog is told (it used to wait on "Downloading..." for good)
        blocker = appdata.roaming_dir() / "not-a-folder"
        blocker.write_text("x")
        stuck = hd.HuBERTDownloadWorker(dest_path=blocker / "models" / hd.HUBERT_FILENAME)
        stuck.finished.connect(lambda ok, msg: results.append((ok, msg)))
        results.clear()
        stuck.run()
        assert len(results) == 1 and results[0][0] is False and results[0][1].startswith("Couldn't create the models folder")
        worker.cancel()
        results.clear()
        worker.run()
        assert results == []  # cancelled: no message at all


class _DroppingHandler(http.server.BaseHTTPRequestHandler):
    """Serves one file whose connection drops at the offsets in ``cuts`` (one per request), answering a Range request
    with the rest of the file (206) when ``ranges`` is on, or with the whole file again (200) when it is off."""

    body = b""
    cuts: list = []
    ranges = True
    asked: list = []

    def do_GET(self):  # noqa: N802
        wanted = self.headers.get("Range")
        self.asked.append(wanted)
        start = int(wanted.split("=")[1].split("-")[0]) if wanted and self.ranges else 0
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(self.body) - 1}/{len(self.body)}")
        self.send_header("Content-Length", str(len(self.body) - start))
        self.end_headers()
        stop = self.cuts.pop(0) if self.cuts else len(self.body)
        try:
            self.wfile.write(self.body[start:max(stop, start)])
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


@pytest.mark.parametrize("seed", SEEDS[:5])
def test_a_hubert_download_that_drops_picks_up_where_it_stopped(isolated_home, qapp, monkeypatch, seed):
    """A connection that dropped in the middle of the ~360 MB threw away everything downloaded so far, and the next
    mirror started from zero: on a flaky connection the download could never finish. It resumes with a Range request
    now (a few times per mirror), and starts over when the server sends the whole file again."""
    import hubert_downloader as hd

    rnd = random.Random(seed)
    good = os.urandom(rnd.randint(300_000, 600_000))
    monkeypatch.setattr(hd, "HUBERT_SHA256", hashlib.sha256(good).hexdigest())
    monkeypatch.setattr(hd, "MIN_MODEL_BYTES", 1000)
    _DroppingHandler.body = good
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DroppingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        def download(cuts, ranges=True, mirrors=("/model",)):
            _DroppingHandler.cuts, _DroppingHandler.ranges, _DroppingHandler.asked = list(cuts), ranges, []
            monkeypatch.setattr(hd, "HUBERT_MIRRORS", [base + m for m in mirrors])
            worker = hd.HuBERTDownloadWorker()
            results, progress = [], []
            worker.finished.connect(lambda ok, msg: results.append((ok, msg)))
            worker.progress.connect(lambda *a: progress.append(a))
            worker.run()
            return worker, results, progress

        a, b = sorted(rnd.sample(range(1000, len(good) - 1000), 2))
        worker, results, progress = download([a, b])  # dropped twice: picked up at a, then at b
        assert results == [(True, "HuBERT ContentVec base model verified and installed successfully.")]
        assert worker.dest_path.read_bytes() == good and not list(worker.dest_path.parent.glob("*.tmp"))
        assert _DroppingHandler.asked == [None, f"bytes={a}-", f"bytes={b}-"]
        assert progress[-1][0] == 100 and all(p1[1] <= p2[1] for p1, p2 in zip(progress, progress[1:]))
        worker.dest_path.unlink()

        worker, results, _ = download([a], ranges=False)  # a server that ignores Range: the whole file, from the top
        assert results[0][0] is True and worker.dest_path.read_bytes() == good
        assert _DroppingHandler.asked == [None, f"bytes={a}-"]
        worker.dest_path.unlink()

        # this mirror stops delivering: the next one, which has the same file, goes on from there
        monkeypatch.setattr(hd, "RETRY_WAITS_S", (0.0, 0.02, 0.02))
        worker, results, _ = download([a, a, a, a], mirrors=("/model", "/model"))
        assert results[0][0] is True and worker.dest_path.read_bytes() == good
        assert _DroppingHandler.asked == [None] + 4 * [f"bytes={a}-"]
        worker.dest_path.unlink()
        # ... and with none that delivers it ends, with the network's reason and nothing left behind
        worker, results, _ = download([a] * 9, mirrors=("/model", "/model"))
        assert len(results) == 1 and not results[0][0] and hd.NO_MIRROR_MESSAGE in results[0][1]
        assert len(_DroppingHandler.asked) == 5 and not list(worker.dest_path.parent.glob("*.tmp"))
    finally:
        server.shutdown()
        server.server_close()


def test_wifi_gone_for_a_few_seconds_does_not_throw_the_download_away(isolated_home, qapp, monkeypatch):
    """The tries to go on followed one another at once: all of them failed while the connection came back, and up to 360
    MB were thrown away. They wait now, longer each time, and count again from the start once it goes on."""
    import hubert_downloader as hd

    good = os.urandom(600_000)
    monkeypatch.setattr(hd, "HUBERT_SHA256", hashlib.sha256(good).hexdigest())
    monkeypatch.setattr(hd, "MIN_MODEL_BYTES", 1000)
    monkeypatch.setattr(hd, "PROGRESS_BYTES", 50_000, raising=False)
    clock = _Clock()
    offline, outages, lost = [], [], []  # when the connection is gone, on that clock; how long each time; the MB it had

    def interrupted(mb):
        if mb not in lost:
            offline[:] = [(clock.now, clock.now + outages.pop(0))]
        lost.append(mb)

    real_open = hd.urllib.request.urlopen

    def urlopen(request, timeout=None):
        if any(start <= clock.now < end for start, end in offline):
            raise urllib.error.URLError("[Errno 11001] getaddrinfo failed")
        return real_open(request, timeout=timeout)

    monkeypatch.setattr(hd.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(hd, "time", clock, raising=False)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _DroppingHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(hd, "HUBERT_MIRRORS", [f"http://127.0.0.1:{server.server_address[1]}/model"])
    _DroppingHandler.body, _DroppingHandler.ranges, _DroppingHandler.asked = good, True, []
    try:
        # gone once for 12 s, and twice for longer than all the tries of one time last together with the other's
        for cuts, gone in (([200_000], [12.0]), ([200_000, 400_000], [40.0, 60.0])):
            _DroppingHandler.cuts, outages[:] = list(cuts), gone
            lost.clear(), offline.clear()
            worker = hd.HuBERTDownloadWorker()
            results, got, began = [], [], clock.now
            worker.finished.connect(lambda ok, msg: results.append((ok, msg)))
            worker.interrupted.connect(interrupted)
            worker.progress.connect(lambda pct, mb, total: got.append(mb))
            worker.run()
            assert results == [(True, "HuBERT ContentVec base model verified and installed successfully.")], results
            assert worker.dest_path.read_bytes() == good and clock.now - began >= sum(gone)
            assert abs(lost[0] - 200_000 / 2**20) < 1e-6 and got == sorted(got) and len(set(lost)) == len(cuts)
            worker.dest_path.unlink()
        # Cancel does not wait for the next try
        _DroppingHandler.cuts, outages[:], results = [200_000], [1e9], []
        lost.clear(), offline.clear()
        worker = hd.HuBERTDownloadWorker()
        worker.finished.connect(lambda ok, msg: results.append((ok, msg)))
        worker.interrupted.connect(interrupted)
        worker.interrupted.connect(lambda mb: worker.cancel() if len(lost) == 3 else None)
        began = clock.now
        worker.run()
        assert not results and clock.now - began < 5.0 and not list(worker.dest_path.parent.glob("*.tmp"))
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("seed", SEEDS[:5])
def test_a_cancelled_hubert_download_leaves_the_next_one_alone(isolated_home, qapp, monkeypatch, seed):
    """Cancelled while it waited for the network (up to 25 s), a download still wrote the piece it had been waiting for
    and then deleted its file: the file that the next download, started meanwhile, was filling. That one then failed its
    check, or found its file gone, after up to 360 MB."""
    import hubert_downloader as hd

    good = random.Random(seed).randbytes(600_000)
    monkeypatch.setattr(hd, "HUBERT_SHA256", hashlib.sha256(good).hexdigest())
    monkeypatch.setattr(hd, "MIN_MODEL_BYTES", 1000)
    monkeypatch.setattr(hd, "HUBERT_MIRRORS", ["https://mirror.invalid/model"])
    piece = 256 * 1024
    first_waits, go_on, second_waits, carry_on = (threading.Event() for _ in range(4))

    class Response:
        """The first download's answers its second read late; so does the second download's, until the first has ended."""
        status = 200
        headers = {"Content-Length": str(len(good))}

        def __init__(self, waits, until):
            self.at, self.waits, self.until = 0, waits, until

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            pass

        def read(self, n):
            if self.at == piece:
                self.waits.set()
                assert self.until.wait(10)
            self.at += n
            return good[self.at - n: self.at]

    answers = [Response(first_waits, go_on), Response(second_waits, carry_on)]
    monkeypatch.setattr(hd.urllib.request, "urlopen", lambda *a, **k: answers.pop(0))
    left_over = hd.default_hubert_dest().with_suffix(".tmp")
    left_over.write_bytes(b"from a PC switched off in the middle")
    results, threads = [], []
    first, second = hd.HuBERTDownloadWorker(), hd.HuBERTDownloadWorker()
    for name, worker in (("first", first), ("second", second)):
        worker.finished.connect(lambda ok, msg, name=name: results.append((name, ok)), Qt.ConnectionType.DirectConnection)
        threads.append(threading.Thread(target=worker.run))
    threads[0].start()
    assert first_waits.wait(10)
    first.cancel()
    threads[1].start()
    assert second_waits.wait(10)
    go_on.set()
    threads[0].join(10)
    carry_on.set()
    threads[1].join(10)
    assert results == [("second", True)] and second.dest_path.read_bytes() == good
    assert not list(second.dest_path.parent.glob("*.tmp"))


def test_launchers_run_the_self_test_and_ignore_unknown_arguments(monkeypatch):
    """Both entry points route --self-test to the DSP self-test (no GUI); an argument the launcher does not know must
    not stop it (the windowed exe has no console to show argparse's usage error on)."""
    import val_voice_changer
    import vcomms_main

    ran = []
    monkeypatch.setattr(val_voice_changer, "run_production_self_test", lambda: ran.append("self-test") or 0)
    monkeypatch.setattr(val_voice_changer, "run_gui", lambda background=False: ran.append(("gui", background)) or 0)
    assert val_voice_changer.main(["--self-test"]) == 0
    assert vcomms_main.main(["--self-test", "--some-shell-flag"]) == 0
    assert val_voice_changer.main(["--background", "-unknown"]) == 0
    assert ran == ["self-test", "self-test", ("gui", True)]
