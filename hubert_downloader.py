"""Background worker to download the HuBERT ContentVec base model on demand without freezing the UI."""

from __future__ import annotations

import hashlib
import http.client
import itertools
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlsplit

from PyQt6.QtCore import QObject, QThread, pyqtSignal

import appdata
import applog

HUBERT_FILENAME = "vec-768-layer-12.onnx"
HUBERT_SHA256 = "b3886e7dff1495cda514f94f4680a7b1261e05d6929f5c764cdb17934b413c2a"
MIN_MODEL_BYTES = 100_000_000  # the real file is ~360 MB; anything smaller is an error page or a cut-off download
# A connection that drops in the middle of the ~360 MB is picked up where it stopped (an HTTP Range request). These are
# the seconds waited before each try in a row that brings nothing new. The tries followed one another at once: Wi-Fi gone
# for the few seconds it takes to reconnect used them all up, and up to 360 MB were thrown away.
RETRY_WAITS_S = (0.0, 2.0, 5.0, 10.0, 20.0, 30.0)
PROGRESS_BYTES = 1_000_000  # this much more counts as going on again: the tries start over
HUBERT_MIRRORS = [
    "https://huggingface.co/DogManTC/test-rvc-onnx/resolve/main/vec-768-layer-12.onnx",
    "https://huggingface.co/NaruseMioShirakana/MoeSS-SUBModel/resolve/main/vec-768-layer-12.onnx",
    "https://huggingface.co/ozada/onnx_rvc/resolve/main/vec-768-layer-12.onnx",
]


NO_MIRROR_MESSAGE = "Could not download the base model from any mirror. Check your internet connection."
MISMATCH_MESSAGE = "The download mirrors sent a file that is not the expected model. Please try again later."


_serial = itertools.count(1)


class _SaveError(Exception):
    """Writing the file failed (disk full, no permission): no other mirror can help with that."""

    def __init__(self, exc: OSError):
        super().__init__(exc.strerror or str(exc))


class _NotTheModel(ValueError):
    """The server answered, but with something other than the HuBERT model (an error page, a cut-off or changed file)."""


def _reason(exc: BaseException) -> str:
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, urllib.error.URLError):
        return str(exc.reason)
    return str(exc) or type(exc).__name__


def default_hubert_dest() -> Path:
    dest_dir = appdata.roaming_dir() / "models"
    dest_dir.mkdir(parents=True, exist_ok=True)
    return dest_dir / HUBERT_FILENAME


class HuBERTDownloadWorker(QThread):
    progress = pyqtSignal(int, float, float)  # percent, downloaded_mb, total_mb
    interrupted = pyqtSignal(float)           # downloaded_mb: the connection is gone, and is tried again
    finished = pyqtSignal(bool, str)          # success, message

    def __init__(self, dest_path: Optional[Path] = None, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.dest_path = dest_path or default_hubert_dest()
        self._is_cancelled = False
        self._start_over()

    def _start_over(self) -> None:
        """Nothing downloaded so far counts."""
        self._hasher = hashlib.sha256()
        self._got = 0            # bytes of the file that are on disk (and in the hash)
        self._total = 0          # its size, once a server has said it
        self._tries = 0          # tries in a row without much progress
        self._got_before = 0     # _got when the first of them began

    def cancel(self) -> None:
        self._is_cancelled = True

    def run(self) -> None:
        # Every way out of here says why (the dialog waits for finished): a full disk used to be reported as "check your
        # internet connection", after trying every mirror for nothing, and a folder that could not be made left the
        # dialog on "Downloading..." for good
        try:
            self.dest_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.finished.emit(False, f"Couldn't create the models folder ({exc.strerror or exc}).")
            return
        # A file of its own. A cancelled download can sit in a network read for 25 s before it notices, and then it deleted
        # the file (or wrote into it) that the next download, started meanwhile, was filling
        for left_over in self.dest_path.parent.glob(f"{self.dest_path.stem}*.tmp"):  # (by a crash, or a PC switched off)
            self._remove(left_over)
        temp_path = self.dest_path.with_name(f"{self.dest_path.stem}.{os.getpid()}-{next(_serial)}.tmp")
        failures: List[BaseException] = []
        self._start_over()
        try:
            for url in HUBERT_MIRRORS:
                if self._is_cancelled:
                    return
                try:
                    self._download(url, temp_path)
                    if self._is_cancelled:
                        return
                    try:
                        os.replace(temp_path, self.dest_path)  # atomic, and replaces an older copy in one step
                    except OSError as exc:
                        raise _SaveError(exc) from exc
                    self.finished.emit(True, "HuBERT ContentVec base model verified and installed successfully.")
                    return
                except Exception as exc:
                    failures.append(exc)
                    # the log goes with a problem report: say which mirror failed and how
                    applog.get_logger().warning("HuBERT download from %s failed: %s", urlsplit(url).netloc, _reason(exc))
                    if isinstance(exc, _SaveError):
                        break  # the disk, not the mirror: another mirror would fail the same way
                    if isinstance(exc, _NotTheModel):
                        self._start_over()  # (else the next mirror, which has the same file, goes on from here)
        finally:
            self._remove(temp_path)
        if not self._is_cancelled:
            self.finished.emit(False, self._failure_message(failures))

    def _download(self, url: str, temp_path: Path) -> None:
        """The (rest of the) file from one mirror into temp_path, checked. Raises _SaveError, _NotTheModel or the
        network's own error; returns early when cancelled."""
        host = urlsplit(url).netloc
        while not self._is_cancelled:
            try:
                self._fetch(url, temp_path)
                if self._is_cancelled:
                    return
                if self._total and self._got < self._total:  # (http.client ends a cut-off body quietly, without an error)
                    raise ConnectionError(f"the connection closed after {self._got} of {self._total} bytes")
                break
            except (OSError, http.client.HTTPException) as exc:  # the network's (a full disk is a _SaveError)
                refused = isinstance(exc, urllib.error.HTTPError) and exc.code < 500 and exc.code not in (408, 429)
                if self._got - self._got_before >= PROGRESS_BYTES:
                    self._tries = 0
                if not self._got or refused or self._tries >= len(RETRY_WAITS_S):
                    raise
                if not self._tries:
                    self._got_before = self._got
                wait_s = RETRY_WAITS_S[self._tries]
                self._tries += 1
                got_mb = self._got / (1024 * 1024)
                applog.get_logger().info("HuBERT download from %s interrupted at %.0f MB (%s); resuming in %.0f s",
                                         host, got_mb, _reason(exc), wait_s)
                self.interrupted.emit(got_mb)
                until = time.monotonic() + wait_s
                while time.monotonic() < until and not self._is_cancelled:
                    time.sleep(0.05)
        if self._is_cancelled:
            return
        # Verify SHA256 integrity check against canonical HuBERT weights
        computed_hash = self._hasher.hexdigest().lower()
        if computed_hash != HUBERT_SHA256.lower():
            raise _NotTheModel(f"checksum mismatch (got {computed_hash[:12]}...)")
        if self._got <= MIN_MODEL_BYTES:
            raise _NotTheModel(f"only {self._got} bytes, too small to be the HuBERT model")

    def _fetch(self, url: str, temp_path: Path) -> None:
        """One request: what is still missing, appended to temp_path as it comes."""
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        if self._got:
            headers["Range"] = f"bytes={self._got}-"
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=25) as resp:
            if self._got and getattr(resp, "status", 200) != 206:
                self._start_over()  # the server sent the whole file again instead of the rest
            length = int(resp.headers.get("Content-Length", 0) or 0)
            if length and not self._total:
                self._total = self._got + length
            elif length and self._got + length != self._total:
                raise _NotTheModel(f"its size is {self._got + length} bytes, not the {self._total} of the file begun")
            total_mb = self._total / (1024 * 1024) if self._total else 360.2
            try:
                f = open(temp_path, "r+b" if self._got else "wb")
            except OSError as exc:
                raise _SaveError(exc) from exc
            with f:
                f.seek(self._got)
                while not self._is_cancelled:
                    chunk = resp.read(1024 * 256)
                    if not chunk or self._is_cancelled:  # (cancelled while it waited: a new download may own the file)
                        break
                    try:
                        f.write(chunk)
                    except OSError as exc:
                        raise _SaveError(exc) from exc
                    self._hasher.update(chunk)
                    self._got += len(chunk)
                    pct = int((self._got / self._total) * 100) if self._total else 0
                    self.progress.emit(pct, self._got / (1024 * 1024), total_mb)

    @staticmethod
    def _remove(path: Path) -> None:
        try:
            path.unlink()
        except OSError:
            pass

    @staticmethod
    def _failure_message(failures: List[BaseException]) -> str:
        save = next((f for f in failures if isinstance(f, _SaveError)), None)
        if save is not None:
            return f"Couldn't save the base model ({save}). Free up some disk space (it needs about 400 MB) and try again."
        if failures and all(isinstance(f, _NotTheModel) for f in failures):
            return MISMATCH_MESSAGE
        network = [f for f in failures if not isinstance(f, _NotTheModel)]
        return f"{NO_MIRROR_MESSAGE} ({_reason(network[-1])})" if network else NO_MIRROR_MESSAGE
