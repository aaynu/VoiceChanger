"""
V-COMMS // Real-Time Low-Latency Tactical Voice Engine for Windows 11

Launcher:  python val_voice_changer.py            (Fluent GUI)
           python val_voice_changer.py --self-test (DSP verification and latency benchmark, no GUI needed)

Layout:
  engine.py          audio engine, DSP, hotkeys, profiles, self-test. No Qt anywhere.
  ai_host.py         the process the AI voice's models run in, and the engine's line to it.
  engine_bridge.py   EngineBridge (QObject): the only door between the UI and the engine (signals and slots).
  main_window.py     FluentWindow shell: navigation, Mica, tray.
  views/             one module per page (Live, Voice, Devices, Settings) plus shared widgets.
  styles/            design tokens and the few QSS rules.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import io
import sys

import applog
from appinfo import APP_NAME, APP_VERSION
from engine import *  # noqa: F401,F403  (keeps `import val_voice_changer` exposing the engine API)
from engine import configure_windows_process_isolation, run_production_self_test


def build_gui(background: bool = False):
    """Creates the QApplication and the main window (not shown yet). Returns ``(app, window)``."""
    # When running as a standalone frozen executable (PyInstaller), Windows already associates
    # the process and taskbar icon directly with V-COMMS.exe. Calling SetCurrentProcessExplicitAppUserModelID
    # with an unregistered custom string on an uninstalled portable executable tells Windows to search
    # for a registered Shell Link, which causes the taskbar to show a blank/missing icon.
    # Only set it when running from python.exe.
    if sys.platform == "win32" and not getattr(sys, "frozen", False):
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("V-COMMS.VoiceEngine")
        except Exception:
            pass

    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication

    # crisp fractional scaling (125%, 150%) instead of rounding up to the next whole step
    QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)

    with contextlib.redirect_stdout(io.StringIO()):  # qfluentwidgets prints a promo banner when imported
        from qfluentwidgets import setFontFamilies

        from main_window import MainWindow, make_app_icon

    # A bug in a slot must not silently end the app (PyQt6 aborts on an unhandled exception): log it, and tell the player
    applog.setup_logging()
    applog.install_excepthooks()  # logging only for now; the window adds its toast once it exists

    app = QApplication(sys.argv)
    app.setApplicationName("V-COMMS")
    app.setOrganizationName("V-COMMS")
    app.setQuitOnLastWindowClosed(False)  # closing the window hides it to the tray; Exit lives in the tray menu

    # Set application icon immediately upon QApplication creation
    app_icon = make_app_icon()
    app.setWindowIcon(app_icon)

    # Windows 11's own UI font first, then the classic one
    setFontFamilies(["Segoe UI Variable Text", "Segoe UI", "Microsoft YaHei", "PingFang SC"])
    from PyQt6.QtGui import QFont

    base_font = QFont()
    base_font.setFamilies(["Segoe UI Variable Text", "Segoe UI"])
    base_font.setPixelSize(14)
    app.setFont(base_font)

    window = MainWindow()
    window.setWindowIcon(app_icon)
    applog.install_excepthooks(on_error=window.errorOccurred.emit)  # any thread; the window shows one calm message
    import winapp_ui

    winapp_ui.attach(app, window, background)  # single instance, Start with Windows, data folder, first-run setup
    applog.get_logger().info("%s %s started", APP_NAME, APP_VERSION)
    app.commitDataRequest.connect(window.on_session_end, Qt.ConnectionType.DirectConnection)  # logoff / shutdown
    app.aboutToQuit.connect(window.shutdown_engine)
    return app, window


def set_native_window_icons(hwnd: int) -> None:
    """
    Gives the window the exe's own icon (PyInstaller embeds it as resource 1) at both sizes. The handles are 64-bit:
    with ctypes' default int restype, GetModuleHandleW's module base (0x140000000 or an ASLR address above 4 GB in a
    64-bit exe) came back cut to 32 bits, LoadImageW failed on it and the window never got its icon. A private WinDLL,
    so these prototypes do not change the shared ``ctypes.windll`` functions other modules call.
    """
    kernel32 = ctypes.WinDLL("kernel32")
    user32 = ctypes.WinDLL("user32")
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    user32.LoadImageW.restype = ctypes.c_void_p
    user32.LoadImageW.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_int, ctypes.c_int, ctypes.c_uint]
    user32.SendMessageW.restype = ctypes.c_ssize_t   # LRESULT
    user32.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
    WM_SETICON, ICON_SMALL, ICON_BIG = 0x0080, 0, 1
    IMAGE_ICON, LR_DEFAULTSIZE, LR_SHARED = 1, 0x0040, 0x8000

    h_instance = kernel32.GetModuleHandleW(None)
    resource = ctypes.c_void_p(1)  # MAKEINTRESOURCE(1)
    h_icon_big = user32.LoadImageW(h_instance, resource, IMAGE_ICON, 0, 0, LR_DEFAULTSIZE | LR_SHARED)
    h_icon_small = user32.LoadImageW(h_instance, resource, IMAGE_ICON, 16, 16, LR_SHARED)
    if h_icon_big:
        user32.SendMessageW(hwnd, WM_SETICON, ICON_BIG, h_icon_big)
    if h_icon_small:
        user32.SendMessageW(hwnd, WM_SETICON, ICON_SMALL, h_icon_small)


def apply_native_window_icons(window) -> bool:
    """
    The exe's own icon on the window's native handle, so the taskbar button keeps it in every Windows 11 shell state.
    Only in the built exe: run from source, the process's module is python.exe (or pythonw.exe), whose icon resource 1
    is Python's logo, and it replaced the V-COMMS icon Qt had already given the window and its taskbar button.
    Returns whether the icons were set.
    """
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return False
    try:
        set_native_window_icons(int(window.winId()))
    except Exception:
        return False
    return True


def run_gui(background: bool = False) -> int:
    app, window = build_gui(background)
    if not background:  # started at sign-in: stay in the tray
        window.show()
    apply_native_window_icons(window)
    return app.exec()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="V-COMMS Real-Time Tactical Voice Engine")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run automated DSP verification, memory audit, and latency benchmark.",
    )
    parser.add_argument("--background", action="store_true", help="Start in the system tray.")
    # parse_known_args: the windowed exe has no console, so an argument it does not know (a shortcut or launcher
    # adding its own flag) must not end it silently with argparse's usage error (exit code 2) before any window
    args, _unknown = parser.parse_known_args(argv)

    configure_windows_process_isolation()

    if args.self_test:
        return run_production_self_test()
    return run_gui(args.background)


if __name__ == "__main__":
    sys.exit(main())
