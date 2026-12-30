"""A scripted stand-in for the sounddevice module: a fixed device list, streams whose callbacks the test drives, and
rec / playrec answers the test sets."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Callable, List, Optional

import numpy as np

WASAPI, MME = 0, 1

DEVICES = [
    {"name": "Microphone (Realtek Audio)", "hostapi": WASAPI, "max_input_channels": 2, "max_output_channels": 0},
    {"name": "Speakers (Realtek Audio)", "hostapi": WASAPI, "max_input_channels": 0, "max_output_channels": 2},
    {"name": "CABLE Input (VB-Audio Virtual Cable)", "hostapi": WASAPI, "max_input_channels": 0, "max_output_channels": 2},
    {"name": "CABLE Output (VB-Audio Virtual Cable)", "hostapi": WASAPI, "max_input_channels": 2, "max_output_channels": 0},
    {"name": "Headphones (USB Headset)", "hostapi": WASAPI, "max_input_channels": 0, "max_output_channels": 2},
    {"name": "Headset Microphone (USB Headset)", "hostapi": WASAPI, "max_input_channels": 1, "max_output_channels": 0},
    {"name": "Microphone (Realtek Audio)", "hostapi": MME, "max_input_channels": 2, "max_output_channels": 0},
    {"name": "Speakers (Realtek Audio)", "hostapi": MME, "max_input_channels": 0, "max_output_channels": 2},
]
HOSTAPIS = [
    {"name": "Windows WASAPI", "default_input_device": 0, "default_output_device": 1},
    {"name": "MME", "default_input_device": 6, "default_output_device": 7},
]
MIC, SPEAKERS, CABLE_IN, CABLE_OUT, HEADPHONES, HEADSET_MIC = 0, 1, 2, 3, 4, 5


class WasapiSettings:
    def __init__(self, exclusive=False, auto_convert=False):
        self.exclusive, self.auto_convert = exclusive, auto_convert
        self._streaminfo = SimpleNamespace(flags=64 if auto_convert else 0, threadPriority=0)


class FakeStream:
    def __init__(self, sd: "FakeSoundDevice", kind: str, **kwargs):
        if sd.fail_open:
            raise RuntimeError(sd.fail_open)
        device = kwargs["device"]
        if sd.busy & set(device if isinstance(device, tuple) else (device,)):
            # what the real one says: the reason only in Pa_GetLastHostErrorInfo
            sd._lib.host_error = b"AUDCLNT_E_DEVICE_IN_USE"
            raise RuntimeError("Error opening Stream: Invalid device [PaErrorCode -9996]")
        self.sd, self.kind, self.kwargs = sd, kind, kwargs
        self.callback: Callable = kwargs["callback"]
        self.started = self.closed = False
        self.calling_back = threading.RLock()  # held while the callback runs, and by whoever checks that it still may
        self.latency = (0.010, 0.020) if kind == "duplex" else 0.020
        sd.streams.append(self)

    def start(self):
        self.started = True

    def stop(self):
        """Returns once the callback in progress has: PortAudio starts no other one after it."""
        with self.calling_back:
            self.started = False

    def close(self):
        with self.calling_back:
            self.closed = True

    def run_block(self, indata: Optional[np.ndarray] = None, status=0) -> np.ndarray:
        """Calls the stream's callback once like PortAudio would and returns what it wrote."""
        frames = self.kwargs["blocksize"]
        channels = self.kwargs["channels"]
        with self.calling_back:
            if self.kind == "duplex":
                in_ch, out_ch = channels
                outdata = np.zeros((frames, out_ch), dtype=np.float32)
                self.callback(np.ascontiguousarray(indata, dtype=np.float32), outdata, frames, None, status)
            else:
                outdata = np.zeros((frames, channels), dtype=np.float32)
                self.callback(outdata, frames, None, status)
        return outdata


class FakeSoundDevice:
    WasapiSettings = WasapiSettings
    _ffi = SimpleNamespace(string=lambda text: text)

    def __init__(self):
        self._lib = SimpleNamespace(
            paWinWasapiThreadPriority=16,
            eThreadPriorityProAudio=6,
            host_error=b"WdmSyncIoctl: DeviceIoControl GLE = 0x00000490",  # left over from loading PortAudio
            Pa_GetLastHostErrorInfo=lambda: SimpleNamespace(errorText=self._lib.host_error),
        )
        self.devices = [dict(d) for d in DEVICES]
        self.hostapis = [dict(h) for h in HOSTAPIS]
        self.streams: List[FakeStream] = []
        self.fail_open = ""
        self.busy = set()  # ids of the devices another program holds: opening one of them fails
        self.rec_result: Optional[np.ndarray] = None
        self.playrec_fn: Optional[Callable[[np.ndarray], np.ndarray]] = None
        self.initialized = True

    def query_devices(self, device=None):
        if device is None:
            return [dict(d) for d in self.devices]
        return dict(self.devices[device])

    def query_hostapis(self, index=None):
        if index is None:
            return [dict(h) for h in self.hostapis]
        return dict(self.hostapis[index])

    def Stream(self, **kwargs):  # noqa: N802 (sounddevice's names)
        return FakeStream(self, "duplex", **kwargs)

    def InputStream(self, **kwargs):  # noqa: N802
        return FakeStream(self, "input", **kwargs)

    def OutputStream(self, **kwargs):  # noqa: N802
        return FakeStream(self, "output", **kwargs)

    def rec(self, frames, samplerate, channels, dtype, device=None, extra_settings=None):
        data = self.rec_result if self.rec_result is not None else np.zeros(frames, np.float32)
        data = np.asarray(data[:frames], dtype=np.float32)
        if data.ndim == 2:  # a test gave per-channel data: hand back as many channels as were asked for
            return data[:, :channels]
        return np.tile(data.reshape(-1, 1), (1, channels))

    def playrec(self, data, samplerate, channels, dtype, device=None, extra_settings=None):
        out = self.playrec_fn(np.asarray(data)[:, 0]) if self.playrec_fn else np.zeros(len(data), np.float32)
        return np.asarray(out, dtype=np.float32).reshape(-1, 1)

    def wait(self):
        return None

    def _terminate(self):
        self.initialized = False

    def _initialize(self):
        self.initialized = True
