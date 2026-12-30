"""ai_host: the AI voice's models in a process of their own, with real ONNX Runtime sessions on both sides of the pipe."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import threading
import time

import numpy as np
import pytest

import ai_host
import engine as eng
from conftest import ITERATIONS, ROOT
from fakes import CABLE_IN, MIC

VOICED = (0.2 * (2.0 * ((150.0 * np.arange(eng.ONNXVoiceStreamer.CHUNK_SAMPLES) / 48000.0) % 1.0) - 1.0)).astype(np.float32)


def freeze(host) -> None:
    """Stops the AI voice's process where it is, as a hung GPU driver does."""
    if sys.platform == "win32":
        import ctypes

        assert ctypes.WinDLL("ntdll").NtSuspendProcess(ctypes.c_void_p(int(host._proc._handle))) == 0
    else:
        os.kill(host.pid, signal.SIGSTOP)


def gone(pid: int, timeout: float = 10.0) -> bool:
    """Whether process ``pid`` ends within ``timeout`` seconds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if sys.platform == "win32":
            listed = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
            if str(pid) not in listed:
                return True
        else:
            try:
                os.kill(pid, 0)
                with open(f"/proc/{pid}/stat") as f:  # a zombie has ended too
                    if f.read().rsplit(")", 1)[1].split()[0] == "Z":
                        return True
            except (OSError, IndexError):
                return True
        time.sleep(0.05)
    return False


def test_a_voice_model_runs_in_a_process_of_its_own(onnx_models):
    streamer = eng.ONNXVoiceStreamer(48000)
    ok, msg = streamer.load_model(str(onnx_models["rvc_okada"]))
    assert ok and msg.startswith("RVC Loaded")
    pid = streamer._host.pid
    assert streamer.hosted and pid != os.getpid() and streamer._host.alive
    assert streamer._host.info["pid"] == pid  # the process this side holds is the one doing the work (no launcher)
    assert [i.name for i in streamer.session.get_inputs()] == ["phone", "phone_lengths", "pitch", "nsff0", "sid"]
    streamer._stop_worker()
    assert np.abs(streamer._convert(VOICED)).max() > 0.05
    streamer.unload()
    assert not streamer.hosted and gone(pid)  # with everything it held, on the GPU too


def test_the_app_never_imports_onnxruntime(onnx_models):
    """Creating a session holds the GIL for its whole length (0.8 s for a voice model on an RTX 5060), and the audio
    callback stops for that long. Nothing of ONNX Runtime may run in the app's own process."""
    code = f"""
        import sys
        sys.path.insert(0, {str(ROOT)!r})
        import engine as eng
        s = eng.ONNXVoiceStreamer(48000)
        ok, msg = s.load_model({str(onnx_models["rvc_okada"])!r})
        assert ok, msg
        s.unload()
        assert "onnxruntime" not in sys.modules
        print("fine")
    """
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=120)
    assert done.stdout.strip() == "fine", done.stderr


@pytest.mark.parametrize("gpu", [False, True])
def test_a_model_on_the_cpu_gets_more_than_the_apps_few_cores(onnx_models, gpu):
    """Without a usable graphics card a real voice took 309 ms per 160 ms of speech on the four efficiency cores the app
    keeps to, and 105 with six threads on any core. With one, the AI process stays on those cores: they are enough."""
    code = f"""
        import ctypes, os, sys, threading
        from multiprocessing import Pipe
        sys.path.insert(0, {str(ROOT)!r})
        import ai_host, onnxruntime, engine
        if sys.platform == "win32":
            from ctypes import wintypes
            k = ctypes.WinDLL("kernel32"); k.GetCurrentProcess.restype = wintypes.HANDLE
            k.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
            assert k.SetProcessAffinityMask(k.GetCurrentProcess(), 1)
        opened = []
        class OnProvider:
            def __init__(self, session): self.session = session
            def __getattr__(self, name): return getattr(self.session, name)
            def get_providers(self): return [{"DmlExecutionProvider" if gpu else "CPUExecutionProvider"!r}]
        class Runtime:
            def __getattr__(self, name): return getattr(onnxruntime, name)
            def get_available_providers(self): return ["CPUExecutionProvider"]
            def InferenceSession(self, path, sess_options, providers):
                opened.append(sess_options.intra_op_num_threads)
                return OnProvider(onnxruntime.InferenceSession(path, sess_options=sess_options, providers=providers))
        ours, theirs = Pipe()
        threading.Thread(target=ai_host.serve, args=(theirs, Runtime()), daemon=True).start()
        for key, path in enumerate(({str(onnx_models["rvc_okada"])!r}, {str(onnx_models["hubert"])!r})):
            ours.send(("open", key, path, 1, None))
            ok, answer = ours.recv()
            assert ok, answer
        print(opened, engine.allowed_cpu_count(), os.cpu_count())
    """
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=120)
    opened, allowed, cpus = done.stdout.strip().rsplit(" ", 2) if done.stdout else ("", 0, done.stderr)
    threads = min(6, max(2, int(cpus) // 2))
    if gpu:
        assert opened == "[1, 1]" and (int(allowed) == 1 or sys.platform != "win32")
    else:  # the first one is opened a second time, with more threads
        assert opened == f"[1, {threads}, {threads}]" and allowed == cpus


@pytest.mark.skipif(sys.platform != "win32", reason="working sets")
def test_the_memory_of_a_loaded_model_goes_back_to_the_game(onnx_models):
    """750 MB of the PC's memory stayed with the AI process after loading a real voice, and it needs 22 to convert with
    the GPU: the rest is the weights' copies from which the GPU got its own."""
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), ("peak", ctypes.c_size_t), ("now", ctypes.c_size_t),
                    ("rest", ctypes.c_size_t * 6)]

    def memory(host) -> Counters:
        c = Counters(cb=ctypes.sizeof(Counters))
        get = ctypes.WinDLL("kernel32").K32GetProcessMemoryInfo
        get.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        assert get(int(host._proc._handle), ctypes.byref(c), c.cb)
        return c

    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        streamer._stop_worker()
        c = memory(streamer._host)
        if streamer.runs_on() == "CPU":
            assert c.now > 0.5 * c.peak  # there the weights are read all the time
        else:
            assert c.now < 0.4 * c.peak, (c.now, c.peak)
        assert np.abs(streamer._convert(VOICED)).max() > 0.05
    finally:
        streamer.unload()


def test_loading_and_dropping_a_model_leaves_the_playing_one_alone(onnx_models):
    """In one process, a second DirectML model loading beside the playing one, or a candidate released after it failed,
    crashed V-COMMS (an access violation inside onnxruntime, every time on an RTX 5060)."""
    playing = eng.ONNXVoiceStreamer(48000)
    assert playing.load_model(str(onnx_models["rvc_okada"]))[0]
    playing._stop_worker()
    stop, converted, errors = threading.Event(), [0], []

    def convert_all_the_time():
        while not stop.is_set():
            try:
                assert np.abs(playing._convert(VOICED)).max() > 0.05
                converted[0] += 1
            except Exception as exc:
                errors.append(exc)
                return

    runner = threading.Thread(target=convert_all_the_time)
    runner.start()
    try:
        for model in ("rvc_webui", "rvc_wrong_dim", "rvc_no_hubert", "rvc_okada", "rvc_unknown_input"):
            other = eng.ONNXVoiceStreamer(48000)
            ok, _msg = other.load_model(str(onnx_models[model]))
            assert ok == (model in ("rvc_webui", "rvc_okada"))
            before = converted[0]
            other.unload()
            deadline = time.monotonic() + 10.0
            while converted[0] < before + 3 and not errors and time.monotonic() < deadline:
                time.sleep(0.005)
            assert not errors and converted[0] >= before + 3, (model, errors)
    finally:
        stop.set()
        runner.join()
        playing.unload()


def test_a_crash_of_the_ai_process_is_an_error_not_a_crash_of_the_app(onnx_models):
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0]
    try:
        host = streamer._host
        host._proc.kill()  # what a crash in the GPU driver looks like from here
        assert gone(host.pid)
        streamer.process_into(np.concatenate([VOICED, VOICED[:256]]))
        deadline = time.monotonic() + 5.0
        while streamer.error_count == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert streamer.error_count >= 1 and "the AI voice's process" in streamer.last_error
        assert not host.alive
        with pytest.raises(ai_host.HostGone):
            streamer.session.run(None, {})
        # picking the model again starts a fresh process
        assert streamer.load_model(str(onnx_models["rvc_okada"]))[0] and streamer._host.alive
    finally:
        streamer.unload()


def test_a_call_that_never_returns_ends_the_process(onnx_models):
    """A hung GPU driver: the wait is bounded, and the stuck process is ended."""
    host = ai_host.AIHost()
    try:
        freeze(host)  # (a running one can answer before the wait has even begun)
        with pytest.raises(ai_host.HostGone, match="did not answer"):
            host.call("open", 0, str(onnx_models["hubert"]), 2, None, timeout=0.2)
        assert gone(host.pid)
        with pytest.raises(ai_host.HostGone):
            host.call("hello", timeout=1.0)
    finally:
        host.close()


def test_an_answer_that_comes_too_late_is_not_taken_for_the_next_ones(monkeypatch):
    """The process answered in the moment between the end of the wait and its kill: the answer stayed in the pipe, and
    the next call got it as its own."""
    host = ai_host.AIHost()
    try:
        pipe, late = host._conn, []

        class AnswerJustTooLate:
            """The wait is over without an answer, and it is there before the process is ended."""

            def __getattr__(self, name):
                return getattr(pipe, name)

            def poll(self, timeout):
                if late:
                    return pipe.poll(timeout)
                late.append(pipe.poll(20.0))
                return False

        monkeypatch.setattr(host, "_conn", AnswerJustTooLate())
        with pytest.raises(ai_host.HostGone, match="did not answer"):
            host.call("hello", timeout=0.1)
        assert late == [True]
        with pytest.raises(ai_host.HostGone, match="ended"):
            host.call("loaded", timeout=5.0)
    finally:
        host.close()


def test_a_frozen_process_is_ended_though_it_never_takes_the_request():
    """Only the wait for the answer had a time limit. A chunk of speech is bigger than the pipe's buffer, so handing it
    to a process that is stuck waited without end, and the AI voice stayed silent without ever being loaded again."""
    host = ai_host.AIHost()
    errors = []

    def convert():
        try:
            host.call("run", 0, None, {"audio": np.zeros(1 << 20, np.float32)}, timeout=0.3)
        except ai_host.HostGone as exc:
            errors.append(str(exc))

    caller = threading.Thread(target=convert, daemon=True)
    try:
        freeze(host)
        caller.start()
        time.sleep(0.6)
        assert host.alive and caller.is_alive()  # late, but not yet given up
        deadline = time.monotonic() + 10.0
        while host.alive and time.monotonic() < deadline:  # (the app asks this a few times a second)
            time.sleep(0.05)
        caller.join(5.0)
        assert not host.alive and len(errors) == 1 and gone(host.pid)
    finally:
        host._proc.kill()
        host.close()


def test_a_pc_that_slept_during_a_conversion_keeps_its_ai_voice():
    """The clock goes on while the PC sleeps: right after waking, a conversion that was running looks hours late."""
    host = ai_host.AIHost()
    try:
        for hours in range(1, ITERATIONS + 1):  # another conversion each time
            host._answer_by = time.monotonic() - 3600.0 * hours
            assert host.alive
            time.sleep(0.01)
            assert host.alive
        time.sleep(ai_host.LATE_GRACE_S)
        host._answer_by = time.monotonic() - 60.0  # and a later one is not blamed for the one before
        assert host.alive
        host._answer_by = 0.0  # the answer came
        assert host.alive and host.call("hello", timeout=5.0)["pid"] == host.pid
    finally:
        host.close()


def test_a_model_that_only_fails_is_reported_broken(onnx_models):
    """A GPU Windows has reset answers every conversion with an error, from a process that is still there. One failed
    conversion is not that: the next good one clears it."""
    streamer = eng.ONNXVoiceStreamer(48000)
    assert streamer.load_model(str(onnx_models["rvc_okada"]))[0] and streamer.broken() == ""
    assert streamer.session.timeout == streamer.hubert_session.timeout == ai_host.LIVE_TIMEOUT_S  # once loaded
    real, fail = streamer._convert, [True]

    def convert(*args, **kwargs):
        if fail[0]:
            raise RuntimeError("887A0005 The GPU device instance has been suspended")
        return real(*args, **kwargs)

    streamer._convert = convert
    n = np.arange(streamer.HOP_SAMPLES * 2)

    def speak_until(done):
        deadline = time.monotonic() + 20.0
        while not done() and time.monotonic() < deadline:
            streamer.process_into((0.2 * (2.0 * ((150.0 * n[:480] / 48000.0) % 1.0) - 1.0)).astype(np.float32))
            time.sleep(0.002)
        return done()

    assert speak_until(lambda: streamer._failed_in_a_row == 2) and streamer.broken() == ""
    fail[0] = False
    assert speak_until(lambda: streamer._failed_in_a_row == 0)
    fail[0] = True
    assert speak_until(lambda: streamer.broken() != "") and "887A0005" in streamer.broken()
    assert streamer._failed_in_a_row >= streamer.BROKEN_AFTER and streamer.active
    streamer.unload()
    assert streamer.broken() == ""  # nothing loaded: nothing broken


def test_fixed_sizes_are_used_and_optional(onnx_models, tmp_path):
    """DirectML compiles a model of fixed sizes into one GPU program: HuBERT ran in 2.9 ms instead of 6.9."""
    path = str(onnx_models["hubert"])
    n = 4480
    x = {"source": np.random.default_rng(0).standard_normal((1, 1, n)).astype(np.float32)}
    host = ai_host.AIHost()
    try:
        free, fixed, unknown = host.open(path), host.open(path, 2, {"N": n}), host.open(path, 2, {"no_such_size": n})
        assert free.get_inputs()[0].shape == [1, 1, "N"] and fixed.get_inputs()[0].shape == [1, 1, n]
        assert np.allclose(free.run(None, x)[0], fixed.run(None, x)[0], atol=1e-4)
        assert unknown.run(None, x)[0].shape == free.run(None, x)[0].shape
        with pytest.raises(ai_host.ModelError):  # it really is fixed
            fixed.run(None, {"source": x["source"][:, :, :3200]})
        # sizes the model does not work with: it is loaded without them
        assert host.open(path, 2, {"T": 3, "N": n}).run(None, x)[0].shape == (1, (n - 400) // 320 + 1, 768)
    finally:
        host.close()


def test_errors_keep_the_name_onnxruntime_gave_them(tmp_path):
    host = ai_host.AIHost()
    try:
        bad = tmp_path / "bad.onnx"
        bad.write_bytes(b"not a model")
        with pytest.raises(ai_host.ModelError) as caught:
            host.open(str(bad))
        assert type(caught.value).__name__ in ("InvalidProtobuf", "InvalidGraph", "Fail", "RuntimeException")
        with pytest.raises(ai_host.ModelError, match="unknown request"):
            host.call("nonsense", timeout=5.0)
        assert host.call("hello", timeout=5.0)["pid"] == host.pid  # and it goes on
    finally:
        host.close()


@pytest.mark.parametrize("hard", [False, True])
def test_the_ai_process_ends_with_the_app(hard):
    """Quit, or killed in Task Manager: the installer replaces the program's files right after, and a process left
    behind would keep them (and the GPU memory) in use."""
    code = f"""
        import os, sys, time
        sys.path.insert(0, {str(ROOT)!r})
        import ai_host
        host = ai_host.AIHost()
        print(host.pid, flush=True)
        if {hard}:
            os._exit(3)
    """
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, timeout=120)
    assert done.returncode == (3 if hard else 0), done.stderr
    assert gone(int(done.stdout), timeout=10.0 if hard else 1.0)


def test_a_blocked_ai_process_falls_back_to_this_one(fake_sd, onnx_models, monkeypatch):
    """An antivirus that refuses to start it must not cost the player the AI voice. In this process a second model
    never loads beside the playing one: that is what crashed."""

    def blocked():
        raise ai_host.HostUnavailable("blocked")

    monkeypatch.setattr(ai_host, "AIHost", blocked)
    manager = eng.AudioEngineManager(eng.AppConfig(onnx_model_path=str(onnx_models["rvc_okada"]), enable_onnx=True))
    assert manager.start_engine(MIC, CABLE_IN, None)
    streamer = manager.dsp.onnx_streamer
    assert streamer.active and not streamer.hosted
    ok, _msg = manager.load_ai_model(str(onnx_models["rvc_webui"]))
    assert ok and manager.dsp.onnx_streamer is streamer and streamer.loaded_path == str(onnx_models["rvc_webui"])
    manager.stop_engine()


def test_a_program_that_cannot_start_is_reported(monkeypatch, tmp_path):
    env = dict(os.environ)
    monkeypatch.setattr(ai_host, "_command", lambda: ([str(tmp_path / "missing.exe"), ai_host.HOST_ARG], env))
    with pytest.raises(ai_host.HostUnavailable):
        ai_host.AIHost()
    monkeypatch.setattr(ai_host, "_command", lambda: ([sys.executable, "-c", "raise SystemExit(7)"], env))
    with pytest.raises(ai_host.HostUnavailable, match="ended"):  # starts, then ends without a word
        ai_host.AIHost()


def test_a_broken_onnxruntime_is_reported_with_its_reason(monkeypatch, tmp_path):
    """One of its DLLs missing (quarantined by an antivirus): the error went to nobody, or in the installed app into a
    box over the game, with the app waiting 40 s for the process behind it."""
    (tmp_path / "onnxruntime.py").write_text("raise ImportError('DLL load failed while importing it')", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    started = time.monotonic()
    with pytest.raises(ai_host.HostUnavailable, match="DLL load failed"):
        ai_host.AIHost()
    assert time.monotonic() - started < 20


def test_the_exe_hands_the_ai_process_over(monkeypatch):
    """The installed app starts itself with HOST_ARG: that must never reach the window or the single-instance check."""
    import vcomms_main
    import winintegration

    seen = []
    monkeypatch.setattr(ai_host, "main", lambda argv: seen.append(argv) or 0)
    monkeypatch.setattr(winintegration, "claim_instance", lambda: pytest.fail("the AI process claimed the instance"))
    assert vcomms_main.AI_HOST_ARG == ai_host.HOST_ARG
    assert vcomms_main.main([ai_host.HOST_ARG, "12", "34"]) == 0 and seen == [[ai_host.HOST_ARG, "12", "34"]]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert ai_host._command()[0] == [sys.executable, ai_host.HOST_ARG]


@pytest.mark.parametrize("machine", ["AMD64", "x86_64", "ARM64", "aarch64"])
def test_provider_order(monkeypatch, machine):
    monkeypatch.setattr(ai_host.platform, "machine", lambda: machine)
    available = ["AzureExecutionProvider", "CPUExecutionProvider", "DmlExecutionProvider"]
    first = "CPUExecutionProvider" if machine.lower() in ("arm64", "aarch64") else "DmlExecutionProvider"
    order = ai_host.provider_order(available)
    assert order[0] == first and set(order) == {"CPUExecutionProvider", "DmlExecutionProvider"}


def test_a_round_trip_is_fast(onnx_models):
    """The pipe adds little to each conversion (two runs of ~8 and ~16 ms on an RTX 5060)."""
    host = ai_host.AIHost()
    try:
        times = []
        for _ in range(10 * ITERATIONS):
            t0 = time.perf_counter()
            host.call("hello", timeout=5.0)
            times.append(time.perf_counter() - t0)
        assert float(np.median(times)) < 0.002
    finally:
        host.close()
