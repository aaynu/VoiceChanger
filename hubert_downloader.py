"""Background worker to download the HuBERT ContentVec base model on demand without freezing the UI."""

from __future__ import annotations

import hashlib
import http.client
import os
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
# A connection that drops in the middle of the ~360 MB is picked up where it stopped (an HTTP Range request), this many
# times per mirror: it used to throw away everything downloaded so far and start the next mirror from zero.
RESUME_TRIES = 4
HUBERT_MIRRORS = [
    "https://huggingface.co/DogManTC/test-rvc-onnx/resolve/main/vec-768-layer-12.onnx",
    "https://huggingface.co/NaruseMioShirakana/MoeSS-SUBModel/resolve/main/vec-768-layer-12.onnx",
    "https://huggingface.co/ozada/onnx_rvc/resolve/main/vec-768-layer-12.onnx",
]


NO_MIRROR_MESSAGE = "Could not download the base model from any mirror. Check your internet connection."
MISMATCH_MESSAGE = "The download mirrors sent a file that is not the expected model. Please try again later."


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
    finished = pyqtSignal(bool, str)          # success, message

    def __init__(self, dest_path: Optional[Path] = None, parent: Optional[QObject] = None):
        super().__init__(parent)
        self.dest_path = dest_path or default_hubert_dest()
        self._is_cancelled = False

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
        temp_path = self.dest_path.with_suffix(".tmp")
        failures: List[BaseException] = []
        for url in HUBERT_MIRRORS:
            if self._is_cancelled:
                return
            try:
                self._download(url, temp_path)
                if self._is_cancelled:
                    self._remove(temp_path)
                    return
                try:
                    os.replace(temp_path, self.dest_path)  # atomic, and replaces an older copy in one step
                except OSError as exc:
                    raise _SaveError(exc) from exc
                self.finished.emit(True, "HuBERT ContentVec base model verified and installed successfully.")
                return
            except Exception as exc:
                self._remove(temp_path)
                failures.append(exc)
                # the log goes with a problem report: say which mirror failed and how
                applog.get_logger().warning("HuBERT download from %s failed: %s", urlsplit(url).netloc, _reason(exc))
                if isinstance(exc, _SaveError):
                    break  # the disk, not the mirror: another mirror would fail the same way
        if not self._is_cancelled:
            self.finished.emit(False, self._failure_message(failures))

    def _download(self, url: str, temp_path: Path) -> None:
        """One mirror into temp_path, checked. Raises _SaveError, _NotTheModel or the network's own error."""
        hasher = hashlib.sha256()
        downloaded = 0
        total = 0
        resumes = 0
        f = None
        try:
            while True:
                headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
                if downloaded:
                    headers["Range"] = f"bytes={downloaded}-"
                req = urllib.request.Request(url, headers=headers)
                try:
                    with urllib.request.urlopen(req, timeout=25) as resp:
                        if f is None:
                            try:
                                f = open(temp_path, "wb")
                            except OSError as exc:
                                raise _SaveError(exc) from exc
                        if downloaded and getattr(resp, "status", 200) != 206:
                            # the server sent the whole file again instead of the rest: start over with it
                            f.seek(0)
                            f.truncate()
                            hasher = hashlib.sha256()
                            downloaded = 0
                        length = int(resp.headers.get("Content-Length", 0) or 0)
                        if not total and length:
                            total = downloaded + length
                        total_mb = total / (1024 * 1024) if total else 360.2
                        chunk_size = 1024 * 256
                        while not self._is_cancelled:
                            chunk = resp.read(chunk_size)
                            if not chunk:
                                break
                            try:
                                f.write(chunk)
                            except OSError as exc:
                                raise _SaveError(exc) from exc
                            hasher.update(chunk)
                            downloaded += len(chunk)
                            pct = int((downloaded / total) * 100) if total else 0
                            self.progress.emit(pct, downloaded / (1024 * 1024), total_mb)
                    if self._is_cancelled:
                        return
                    if total and downloaded < total:  # (http.client ends a cut-off body quietly, without an error)
                        raise ConnectionError(f"the connection closed after {downloaded} of {total} bytes")
                    break
                except (OSError, http.client.HTTPException) as exc:  # the network's (a full disk is a _SaveError)
                    if not downloaded or resumes >= RESUME_TRIES or self._is_cancelled:
                        raise
                    resumes += 1
                    applog.get_logger().info("HuBERT download from %s interrupted at %.0f MB (%s); resuming",
                                             urlsplit(url).netloc, downloaded / (1024 * 1024), _reason(exc))
        finally:
            if f is not None:
                f.close()
        # Verify SHA256 integrity check against canonical HuBERT weights
        computed_hash = hasher.hexdigest().lower()
        if computed_hash != HUBERT_SHA256.lower():
            raise _NotTheModel(f"checksum mismatch (got {computed_hash[:12]}...)")
        if downloaded <= MIN_MODEL_BYTES:
            raise _NotTheModel(f"only {downloaded} bytes, too small to be the HuBERT model")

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
