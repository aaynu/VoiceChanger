"""
Checks a built V-COMMS.exe the way a player's PC runs it (the test suite only runs the source code).

  python packaging/smoke_test.py dist/V-COMMS/V-COMMS.exe [--no-window]

  1. the version in the exe is the one in appinfo.py
  2. --self-test: the voice effects run
  3. the AI voice's own process starts from the exe, loads the bundled HuBERT model and converts a second of sound;
     when that process is killed the app side is told, and a new one starts
  4. the app starts in the tray, writes its log and ends when asked to (skipped with --no-window, and it needs that no
     other V-COMMS runs)

APPDATA and LOCALAPPDATA point into a temporary folder, so no real settings are read or changed. Run it with the Python
of the build (it needs NumPy only). Exit code 0 when everything passed.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

import ai_host  # noqa: E402
import winintegration  # noqa: E402
from appinfo import APP_VERSION  # noqa: E402


def check(ok: bool, what: str) -> None:
    print(("[PASS] " if ok else "[FAIL] ") + what, flush=True)
    if not ok:
        raise SystemExit(1)


def run(exe: Path, *args: str, timeout: float) -> int:
    """The exe's exit code. An error in it opens a message box that nobody closes: that ends here as a timeout."""
    try:
        return subprocess.run([str(exe), *args], timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        return -1


def file_version(exe: Path) -> str:
    command = "(Get-Item -LiteralPath $env:VCOMMS_EXE).VersionInfo.ProductVersion"
    out = subprocess.run(["powershell", "-NoProfile", "-Command", command], capture_output=True, text=True,
                         env={**os.environ, "VCOMMS_EXE": str(exe)})
    return out.stdout.strip()


def check_ai_process(exe: Path) -> None:
    model = exe.parent / "_internal" / "models" / "vec-768-layer-12.onnx"
    check(model.is_file(), "the HuBERT model is in the package")
    sys.frozen, sys.executable = True, str(exe)  # ai_host starts the exe itself, as the packaged app does
    host = ai_host.AIHost()
    check(host.alive, f"the AI process starts from the exe (onnxruntime {host.info['onnxruntime']})")
    session = host.open(str(model))
    sound = 0.1 * np.sin(2 * np.pi * 150 * np.arange(16000, dtype=np.float32) / 16000).astype(np.float32)
    features = session.run(None, {session.get_inputs()[0].name: sound.reshape(1, 1, -1)})[0]
    check(768 in features.shape and bool(np.isfinite(features).all()),
          f"the model runs in it on {session.get_providers()[0]}: {features.shape}")
    host._proc.kill()
    try:
        host.call("hello", timeout=10)
        check(False, "a killed AI process is noticed")
    except ai_host.HostGone as exc:
        check(True, f"a killed AI process is noticed: {exc}")
    host.close()
    again = ai_host.AIHost()
    check(again.alive, "a new AI process starts after that")
    again.close()
    again.wait_closed(10)
    check(again._proc.poll() is not None, "it ends when the app closes it")


def check_window(exe: Path, local: Path) -> None:
    check(not winintegration.instance_running(), "no other V-COMMS is running")
    app = subprocess.Popen([str(exe), "--background"])
    log = local / "V-COMMS" / "vcomms.log"
    try:
        deadline = time.monotonic() + 90
        text = ""
        while time.monotonic() < deadline and app.poll() is None and f"{APP_VERSION} started" not in text:
            time.sleep(0.5)
            text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        check(app.poll() is None and f"{APP_VERSION} started" in text, "the app starts and says so in its log")
        time.sleep(5)
        check(app.poll() is None, "it keeps running")
        check(run(exe, "--quit", timeout=60) == 0, "--quit finds it and waits for it")
        check(app.wait(20) == 0, "it ends cleanly")
        text = log.read_text(encoding="utf-8", errors="replace")
        check(" ERROR " not in text and "Traceback" not in text, "there is no error in its log")
    finally:
        if app.poll() is None:
            app.kill()
        if log.is_file():
            print(log.read_text(encoding="utf-8", errors="replace"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("exe", type=Path)
    parser.add_argument("--no-window", action="store_true", help="skip starting the app itself")
    args = parser.parse_args()
    exe = args.exe.resolve()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        for name in ("APPDATA", "LOCALAPPDATA"):
            os.environ[name] = str(Path(folder) / name)
            Path(os.environ[name]).mkdir()
        check(file_version(exe) == APP_VERSION, f"the exe says it is version {APP_VERSION}")
        check(run(exe, "--self-test", timeout=300) == 0, "the self-test passes in the exe")
        check_ai_process(exe)
        if not args.no_window:
            check_window(exe, Path(os.environ["LOCALAPPDATA"]))
    print("The package works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
