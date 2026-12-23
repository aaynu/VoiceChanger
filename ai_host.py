"""
The AI voice's models run in a small process of their own, and this module is both ends of it.

Why not simply call ONNX Runtime from the app (it used to):
  - onnxruntime-directml shares one D3D12 context between every session in a process. Loading a second voice model while
    the first one played crashed the whole app (an access violation inside onnxruntime, every time on an RTX 5060), and
    so did picking a model that could not be used: releasing its session left the playing one with a dead allocator.
  - Creating a session holds Python's GIL for its whole length (0.8 s for a voice model and 0.5 s for HuBERT, measured).
    The audio callback needs the GIL for every block, so the voice stopped for that long while a model loaded.
  - A GPU driver that crashes or hangs took the audio, the window and the hotkeys down with it.
Each loaded voice gets its own process, so two voices never share a D3D12 context, and unloading one frees everything it
used. A round trip through the pipe costs well under a millisecond per run.

The app side is AIHost (starts the process and talks to it) and RemoteSession (what AIHost.open returns: the few
InferenceSession methods the engine uses). The other side is main(): the same program started with HOST_ARG, which only
imports NumPy and ONNX Runtime. It ends by itself as soon as the app closes its end of the pipe or is gone.
"""

from __future__ import annotations

import atexit
import os
import platform
import subprocess
import sys
import threading
import time
import weakref
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

HOST_ARG = "--ai-host"
START_TIMEOUT_S = 40.0   # Python and onnxruntime starting (a first start is slow while an antivirus scans the DLLs)
LOAD_TIMEOUT_S = 180.0   # one model file (HuBERT is ~360 MB: a slow disk, an old GPU compiling its shaders)
RUN_TIMEOUT_S = 20.0     # a test run while loading (the first one compiles the GPU's shaders)
LIVE_TIMEOUT_S = 5.0     # a conversion once loaded; Windows resets a GPU that does not answer for ~2 s: it never will
LATE_GRACE_S = 1.5       # how much longer than that a call may take, from when it is first seen to be late (see alive)
EXIT_TIMEOUT_S = 3.0     # after the pipe closes, before the process is ended the hard way

_live: "weakref.WeakSet[AIHost]" = weakref.WeakSet()


class ModelError(RuntimeError):
    """An error ONNX Runtime raised in the other process. The class is named after the original one (InvalidArgument,
    Fail...), so messages built from ``type(exc).__name__`` read as they did when it ran in this process."""


class HostGone(RuntimeError):
    """The process ended (a crash in the GPU driver or in ONNX Runtime) or stopped answering."""


class HostUnavailable(RuntimeError):
    """The process could not be started at all (blocked by an antivirus, no memory)."""


class Node(NamedTuple):
    """An input or output of a model: the attributes the engine reads from onnxruntime's NodeArg."""

    name: str
    type: str
    shape: list


# ------------------------------------------------------------------------------------------------ both sides
def provider_order(available: Sequence[str]) -> List[str]:
    """
    Which of the ``available`` ONNX Runtime providers to use, best first.
      - ARM64 (Qualcomm Snapdragon X Elite): its 12 CPU cores with NEON run ~10x faster than DirectML's shaders on the
        Adreno GPU.
      - x86_64: NVIDIA through CUDA/TensorRT, then DirectML (any DirectX 12 GPU), then the CPU.
    """
    if platform.machine().lower() in ("arm64", "aarch64"):
        wanted = ("CUDAExecutionProvider", "TensorrtExecutionProvider", "CPUExecutionProvider", "DmlExecutionProvider")
    else:
        wanted = ("CUDAExecutionProvider", "TensorrtExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider")
    return [p for p in wanted if p in available]


def session_options(rt, threads: int, fixed: Optional[Dict[str, int]] = None):
    """
    ``fixed``: sizes for the model's named free dimensions (a name it does not have is ignored).
    ``threads`` CPU threads for the parts that run on the CPU. They must not spin-wait between runs: a spinning pool
    would burn the few cores V-COMMS keeps to (away from the game) and starve the audio thread.
    """
    opts = rt.SessionOptions()
    opts.graph_optimization_level = rt.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = int(threads)
    opts.inter_op_num_threads = 1
    try:
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        opts.add_session_config_entry("session.inter_op.allow_spinning", "0")
    except Exception:
        pass
    for name, size in (fixed or {}).items():
        opts.add_free_dimension_override_by_name(name, int(size))
    return opts


def open_session(rt, path: str, threads: int, fixed: Optional[Dict[str, int]] = None):
    """An InferenceSession on the best provider there is. DirectML compiles a model whose sizes are ``fixed`` into one GPU
    program and otherwise records every layer again on each run (HuBERT: 2.9 against 6.9 ms, most of it CPU time). A
    model that does not load with them fixed (some exports' shapes do not work out) loads without."""
    providers = provider_order(rt.get_available_providers())
    if fixed:
        try:
            return rt.InferenceSession(path, sess_options=session_options(rt, threads, fixed), providers=providers)
        except Exception:
            pass
    return rt.InferenceSession(path, sess_options=session_options(rt, threads), providers=providers)


def use_every_cpu() -> int:
    """Lets this process run on every CPU of the PC (it starts on the few cores the app keeps to) and returns how many
    threads a model that runs on the CPU gets: half of them, 2 to 6, so that the game keeps the rest."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        masks = ctypes.c_size_t(), ctypes.c_size_t()
        kernel32.GetProcessAffinityMask.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)
        ]
        kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        me = kernel32.GetCurrentProcess()
        if kernel32.GetProcessAffinityMask(me, ctypes.byref(masks[0]), ctypes.byref(masks[1])) and masks[1].value:
            kernel32.SetProcessAffinityMask(me, masks[1].value)
    return min(6, max(2, (os.cpu_count() or 4) // 2))


def release_memory() -> None:
    """Hands the physical memory of this process back to Windows; what is used again comes back by itself."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32EmptyWorkingSet.argtypes = [wintypes.HANDLE]
        kernel32.K32EmptyWorkingSet(kernel32.GetCurrentProcess())


def describe_nodes(args) -> List[tuple]:
    """Plain tuples (a Node made in the other process, where this module is __main__, would not unpickle here)."""
    return [(a.name, a.type, list(a.shape or [])) for a in args]


# ------------------------------------------------------------------------------------------------ the app's side
_error_classes: Dict[str, type] = {}


def _model_error(name: str, text: str) -> ModelError:
    if name not in _error_classes:
        _error_classes[name] = type(str(name), (ModelError,), {})
    return _error_classes[name](text)


class RemoteSession:
    """A model loaded in an AIHost's process."""

    def __init__(self, host: "AIHost", key: int, info: dict):
        self._host = host
        self._key = key
        self._info = info
        self._inputs = [Node(*fields) for fields in info["inputs"]]
        self._outputs = [Node(*fields) for fields in info["outputs"]]
        self.timeout = RUN_TIMEOUT_S

    def get_inputs(self) -> List[Node]:
        return self._inputs

    def get_outputs(self) -> List[Node]:
        return self._outputs

    def get_providers(self) -> List[str]:
        return self._info["providers"]

    def run(self, output_names, feed: dict) -> list:
        return self._host.call("run", self._key, output_names, feed, timeout=self.timeout)


def _command() -> Tuple[List[str], Dict[str, str]]:
    """The command line that starts the other side (without the pipe's handle), and its environment."""
    env = dict(os.environ)
    if getattr(sys, "frozen", False):  # the exe itself: vcomms_main hands HOST_ARG over to main() below
        return [sys.executable, HOST_ARG], env
    exe = sys.executable
    base = getattr(sys, "_base_executable", exe) or exe
    if sys.platform == "win32" and os.path.normcase(base) != os.path.normcase(exe):
        # In a virtual environment python.exe is a launcher that starts the real one as its child: started directly
        # instead (the way multiprocessing does it), so the process this side holds is the one doing the work
        env["__PYVENV_LAUNCHER__"] = exe
        exe = base
    return [exe, os.path.abspath(__file__), HOST_ARG], env


def _own_priority_class() -> int:
    """This process's Windows priority class, given to the other one too: it would start at Normal, and the AI voice
    must not wait behind a busy game any more than the audio does."""
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        kernel32.GetPriorityClass.restype = wintypes.DWORD
        return int(kernel32.GetPriorityClass(kernel32.GetCurrentProcess()))
    except Exception:
        return 0


class AIHost:
    """
    One AI process. ``open`` loads a model in it, ``close`` ends it. Calls wait in the pipe with the GIL released, so
    the audio callback runs on while a model loads. Raises HostUnavailable when the process cannot be started.
    """

    def __init__(self) -> None:
        from multiprocessing import Pipe

        self._lock = threading.Lock()  # one request at a time
        self._closed = True  # until there is a process to close
        self._next_key = 0
        self._conn, theirs = Pipe(duplex=True)
        command, env = _command()
        options: dict = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
        try:
            handle = theirs.fileno()
            if sys.platform == "win32":  # it inherits this one handle and nothing else, and never shows a console
                os.set_handle_inheritable(handle, True)
                startup = subprocess.STARTUPINFO()
                startup.lpAttributeList = {"handle_list": [handle]}
                options["startupinfo"] = startup
                options["creationflags"] = subprocess.CREATE_NO_WINDOW | _own_priority_class()
            else:
                options["pass_fds"] = (handle,)  # (which also makes it inheritable)
            self._proc = subprocess.Popen(command + [str(handle), str(os.getpid())], env=env, **options)
        except (OSError, ValueError) as exc:
            self._conn.close()
            raise HostUnavailable(f"the AI voice's process did not start ({exc})") from exc
        finally:
            theirs.close()  # only the other process holds that end now: this side is told when it ends
        self._closed = False
        self._gave_up = False  # a call went unanswered: whatever comes through the pipe after that is not an answer
        self._answer_by = 0.0  # time.monotonic() by which the running call must be over (0: none is running)
        self._late = (0.0, 0.0)  # the _answer_by last found to have passed, and when that was
        _live.add(self)
        try:
            self.info = self.call("hello", timeout=START_TIMEOUT_S)
        except (HostGone, ModelError) as exc:
            self.close()
            raise HostUnavailable(f"the AI voice's process did not start ({exc})") from exc

    @property
    def pid(self) -> int:
        return self._proc.pid

    @property
    def alive(self) -> bool:
        answer_by, now = self._answer_by, time.monotonic()
        if 0.0 < answer_by < now:
            # It does not even take the request: a chunk is bigger than the pipe's buffer, and writing it has no time
            # limit. Ending the process ends that write (V-COMMS looks here every second, see broken()). Not at the
            # first look: that clock goes on while the PC sleeps, and after waking the answer needs a moment.
            if self._late[0] != answer_by:
                self._late = (answer_by, now)
            elif now - self._late[1] > LATE_GRACE_S:
                self._proc.kill()
                return False
        return not self._closed and self._proc.poll() is None

    def open(self, path: str, threads: int = 2, fixed: Optional[Dict[str, int]] = None) -> RemoteSession:
        key = self._next_key
        self._next_key += 1
        return RemoteSession(self, key, self.call("open", key, path, threads, fixed, timeout=LOAD_TIMEOUT_S))

    def loaded(self) -> None:
        """All models are loaded and have run once. On a GPU their weights are in its memory now: the copies here are never
        read again, and held 730 MB of the PC's memory (real models on an RTX 5060: 750 MB after loading, 22 MB needed)
        that the game can use."""
        self.call("loaded", timeout=START_TIMEOUT_S)

    def call(self, *request, timeout: float):
        with self._lock:
            if self._closed:
                raise HostGone("the AI voice's process was closed")
            if self._gave_up:
                raise HostGone(f"the AI voice's process ended{self._exit_reason()}")
            self._answer_by = time.monotonic() + timeout
            try:
                self._conn.send(request)
                if not self._conn.poll(timeout):
                    # An answer that comes just before the kill stays in the pipe, and the next call would take it for
                    # its own: the sound of an older chunk, or another model's names
                    self._gave_up = True
                    self._proc.kill()  # stuck in the GPU driver: it will not come back
                    raise HostGone(f"the AI voice's process did not answer for {timeout:.0f} s")
                ok, answer = self._conn.recv()
            except (EOFError, OSError) as exc:
                raise HostGone(f"the AI voice's process ended{self._exit_reason()}") from exc
            finally:
                self._answer_by = 0.0
        if ok:
            return answer
        raise _model_error(*answer)

    def _exit_reason(self) -> str:
        try:
            code = self._proc.wait(1.0)
        except subprocess.TimeoutExpired:
            return ""
        return f" (exit code 0x{code & 0xFFFFFFFF:08X})" if code > 255 or code < 0 else f" (exit code {code})"

    def close(self) -> None:
        """Ends the process and frees its memory (system and GPU). Returns at once; the process needs ~0.1 s more."""
        if self._closed:
            return
        self._closed = True
        if self._lock.acquire(timeout=0.05):
            try:
                self._conn.close()  # it reads the end of the pipe and exits
            finally:
                self._lock.release()
        else:  # another thread waits for an answer: end the process, which ends that wait
            self._proc.kill()
        threading.Thread(target=self.wait_closed, args=(EXIT_TIMEOUT_S,), daemon=True, name="vcomms-ai-reaper").start()

    def wait_closed(self, timeout: float) -> None:
        try:
            self._proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self._proc.kill()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def close_all(timeout: float = EXIT_TIMEOUT_S) -> None:
    """At exit: no AI process may outlive the app (the installer replaces its files right after)."""
    hosts = list(_live)
    for host in hosts:
        host.close()
    deadline = time.monotonic() + timeout
    for host in hosts:
        host.wait_closed(max(0.0, deadline - time.monotonic()))


atexit.register(close_all)


# ------------------------------------------------------------------------------------------------ the other side
def _exit_with(parent_pid: int) -> None:
    """Ends this process when the app is gone, whatever it is doing (stuck in a GPU call it would never read the end of
    the pipe)."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        SYNCHRONIZE, INFINITE = 0x00100000, 0xFFFFFFFF
        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        parent = kernel32.OpenProcess(SYNCHRONIZE, False, parent_pid)
        if parent:
            kernel32.WaitForSingleObject(parent, INFINITE)
            os._exit(0)
        return
    while os.getppid() == parent_pid:
        time.sleep(1.0)
    os._exit(0)


def _quiet_crashes() -> None:
    """A crash in here is reported by the app: no Windows error box, and no wait for the crash reporter."""
    if sys.platform == "win32":
        import ctypes

        SEM_FAILCRITICALERRORS, SEM_NOGPFAULTERRORBOX = 0x0001, 0x0002
        ctypes.WinDLL("kernel32").SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX)


def serve(conn, rt) -> None:
    """Answers requests until the app closes its end of the pipe."""
    sessions: dict = {}
    cpu_threads = 0  # not 0: the models run on the CPU, with this many threads
    while True:
        try:
            request = conn.recv()
        except (EOFError, OSError):
            return
        try:
            kind, args = request[0], request[1:]
            if kind == "run":
                key, output_names, feed = args
                answer = sessions[key].run(output_names, feed)
            elif kind == "open":
                key, path, threads, fixed = args
                session = open_session(rt, path, cpu_threads or threads, fixed)
                if not cpu_threads and session.get_providers()[0] == "CPUExecutionProvider":
                    # No usable graphics card. The few efficiency cores that are plenty for the voice and for feeding a
                    # GPU took 309 ms to convert 160 ms of speech on an i5-14400F: the AI voice was mostly gaps. With
                    # six threads anywhere on the CPU it takes 105. (Threads belong to a session: it is opened again.)
                    cpu_threads = use_every_cpu()
                    session = None
                    session = open_session(rt, path, cpu_threads, fixed)
                sessions[key] = session
                answer = {
                    "inputs": describe_nodes(session.get_inputs()),
                    "outputs": describe_nodes(session.get_outputs()),
                    "providers": list(session.get_providers()),
                }
            elif kind == "loaded":
                if not cpu_threads:  # (on the CPU the weights are read for every conversion)
                    release_memory()
                answer = None
            elif kind == "hello":
                answer = {"pid": os.getpid(), "onnxruntime": rt.__version__}
            else:
                raise ValueError(f"unknown request {kind!r}")
            reply = (True, answer)
        except Exception as exc:
            reply = (False, (type(exc).__name__, str(exc)))
        try:
            conn.send(reply)
        except OSError:
            return


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``argv``: [..., HOST_ARG, pipe handle, parent's process id]."""
    argv = list(sys.argv[1:] if argv is None else argv)
    handle, parent_pid = (int(a) for a in argv[argv.index(HOST_ARG) + 1 :][:2])
    _quiet_crashes()
    threading.Thread(target=_exit_with, args=(parent_pid,), daemon=True, name="vcomms-parent-watch").start()
    from multiprocessing import connection

    kind = connection.PipeConnection if sys.platform == "win32" else connection.Connection
    conn = kind(handle)
    try:
        import onnxruntime
    except Exception as exc:
        # Told to the app, which gives the reason. Raised, it opened the packaged app's "Unhandled exception" box over
        # the game, and the app waited 40 s for an answer that could not come while the box was open.
        try:
            conn.recv()
            conn.send((False, (type(exc).__name__, str(exc))))
        except (EOFError, OSError):
            pass
        return 1
    serve(conn, onnxruntime)
    return 0


if __name__ == "__main__":
    sys.exit(main())
