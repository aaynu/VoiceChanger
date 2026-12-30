"""
Fluent window shell: a FluentWindow with Mica, a collapsible navigation pane, the four pages, a tray icon and
the wiring between the pages and the EngineBridge. All engine traffic goes through signals and slots.
"""

from __future__ import annotations

import ctypes
import gc
import sys
import time
from collections import deque
from pathlib import Path

from PyQt6.QtCore import PYQT_VERSION_STR, QT_VERSION_STR, QEvent, QRectF, Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices, QGuiApplication, QIcon, QPainter, QPalette, QPen, QPixmap
from PyQt6.QtWidgets import QApplication, QSystemTrayIcon
from PyQt6 import sip
import qfluentwidgets
from qfluentwidgets import (
    Action,
    FluentIcon,
    FluentWindow,
    NavigationItemPosition,
    SystemThemeListener,
    SystemTrayMenu,
    Theme,
    isDarkTheme,
    setTheme,
    setThemeColor,
)

import appdata
import reporting
from appinfo import APP_NAME
from engine_bridge import EngineBridge
from views import DevicesView, LiveView, SettingsView, VoiceView
from views.dialogs import HuBERTDownloadDialog, ReportDialog
from hubert_downloader import HuBERTDownloadWorker
from views.devices_view import CABLE_NOT_CHECKED, VOICEMEETER_RESULT
from views.widgets import Toasts

THEME_KEYS = {"auto": Theme.AUTO, "light": Theme.LIGHT, "dark": Theme.DARK}
MICA_MIN_BUILD = 22000  # Windows 11
HUBERT_CANCEL_WAIT_MS = 2000  # quitting mid-download: how long the download may take to stop between two chunks


def mica_supported() -> bool:
    return sys.platform == "win32" and sys.getwindowsversion().build >= MICA_MIN_BUILD


def trim_working_set() -> None:
    """Hands the memory this process is not touching back to Windows (its pages stay in the standby list and come back
    on demand). Used by Lite mode while the window is hidden, so the audio engine and hotkeys cost the least RAM."""
    if sys.platform != "win32":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        ctypes.windll.psapi.EmptyWorkingSet.argtypes = [ctypes.c_void_p]
        ctypes.windll.psapi.EmptyWorkingSet(kernel32.GetCurrentProcess())
    except Exception:
        pass


class ThemeListener(SystemThemeListener):
    """Follows Windows' light or dark mode where that can be read. darkdetect does not know Windows Server and raised
    there at every start, which showed up as an error of V-COMMS in the log and as a message in the window."""

    def run(self) -> None:
        try:
            super().run()
        except NotImplementedError:
            pass


def make_app_icon() -> QIcon:
    """Rounded red square with a five-bar voice waveform, drawn at every size the shell asks for."""
    candidates = [
        Path(getattr(sys, "_MEIPASS", "")) / "app_icon.ico",
        Path(sys.executable).parent / "app_icon.ico",
        Path(__file__).resolve().parent / "app_icon.ico",
        Path.cwd() / "app_icon.ico",
    ]
    for c in candidates:
        if c.is_file():
            ico = QIcon(str(c))
            if not ico.isNull():
                return ico

    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256):
        pm = QPixmap(size, size)
        pm.fill(Qt.GlobalColor.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FF4655"))
        p.drawRoundedRect(QRectF(0, 0, size, size), size * 0.22, size * 0.22)
        p.setBrush(QColor("#FFFFFF"))
        heights = (0.30, 0.52, 0.72, 0.52, 0.30)
        bar_w, gap = size * 0.09, size * 0.065
        total = bar_w * len(heights) + gap * (len(heights) - 1)
        x = (size - total) / 2
        for h in heights:
            bh = size * h
            p.drawRoundedRect(QRectF(x, (size - bh) / 2, bar_w, bh), bar_w / 2, bar_w / 2)
            x += bar_w + gap
        p.end()
        icon.addPixmap(pm)
    return icon


WARNING_TOAST_MS = 8000
UNSEEN_TOAST_MS = 30 * 60 * 1000  # a warning in a window behind the game stays until the player is back at it


class MainWindow(FluentWindow):
    # window -> bridge (the only way the shell talks to the engine besides the views' own signals)
    engineToggleRequested = pyqtSignal()
    telemetryActive = pyqtSignal(bool)
    reportPrepareRequested = pyqtSignal(str)    # the Qt / library versions line (the engine side does not know the UI)
    reportSubmitRequested = pyqtSignal(object)  # {"title", "body", "reply_to"} from the report form
    onnxModelLoadRequested = pyqtSignal(str)    # load this voice model again once its HuBERT base model is installed
    errorOccurred = pyqtSignal(str)             # raised by the exception hooks, which can fire on any thread

    # Qt sends change events while the base class is still being constructed, before __init__ gets to set these
    _lite = False
    _trim_timer = None
    _unseen = ()
    _path_test_busy = False   # the audio path test owns the devices: no Start or Stop meanwhile

    def __init__(self) -> None:
        settings = appdata.qsettings()  # %APPDATA%\V-COMMS\settings.ini
        saved_theme = str(settings.value("appearance/theme", "auto"))
        if saved_theme not in THEME_KEYS:
            saved_theme = "auto"
        setTheme(THEME_KEYS[saved_theme])  # before any widget exists, so nothing flashes the wrong theme
        accent = QGuiApplication.palette().color(QPalette.ColorRole.Accent)  # the Windows accent colour
        setThemeColor(accent if accent.isValid() and accent.alpha() > 0 else QColor("#0078D4"))

        super().__init__()
        self.toasts = Toasts(self, self.navigationInterface)
        self.navigationInterface.installEventFilter(self)
        self.settings = settings
        self._quitting = False
        self._hubert_workers: list = []  # HuBERT downloads started from this window (stopped when it quits)
        self._hubert_dialog = None       # the one download dialog, while it is open
        self._hubert_target = ""         # the AI model that is loaded once the base model is there
        self._hubert_asked = False       # the question waits until the player is back at the window
        self._session_ending = False
        self._engine_live = False
        self._engine_state = "stopped"
        self._voice_off = ""             # why the team does not hear the changed voice, for the tray icon
        self._tray_marked = False
        self._first_show = True
        self._theme_key = saved_theme
        self._mica_pref = settings.value("appearance/mica", True, type=bool)
        self._last_error_toast = 0.0
        self._unseen: deque = deque(maxlen=Toasts.MAX_VISIBLE)  # messages that came while the window was away
        self._lite = False   # Lite mode: set by apply_flags once the bridge reports the saved setting
        self._trim_timer = QTimer(self)
        self._trim_timer.setSingleShot(True)
        self._trim_timer.setInterval(3000)
        self._trim_timer.timeout.connect(self._trim_memory)

        self.bridge = EngineBridge()
        self.themeListener = ThemeListener(self)
        self.liveView = LiveView(self)
        self.voiceView = VoiceView(self)
        self.devicesView = DevicesView(self)
        self.settingsView = SettingsView(self)

        self.setWindowTitle(APP_NAME)
        self.setWindowIcon(make_app_icon())
        self._place_window()

        self._init_navigation()
        self._wire()
        self._init_tray()
        self._init_backdrop()

        self.bridge.start()
        self.themeListener.start()

    # ------------------------------------------------------------------ construction
    def _place_window(self) -> None:
        """Where it was, or in the middle of the screen, and always whole on it. A 1080p laptop at 150 to 200 percent has
        only 960 x 492 to 1280 x 672 to give: the first window was taller than that and centred all the same, so its
        title bar, with every button that moves or closes it, was above the top of the screen."""
        areas = [s.availableGeometry() for s in QApplication.screens()]
        self.setMinimumSize(min([880, *(a.width() for a in areas)]), min([620, *(a.height() for a in areas)]))
        geometry = self.settings.value("window/geometry")
        if geometry is not None and self.restoreGeometry(geometry):
            return
        area = QApplication.primaryScreen().availableGeometry()
        width, height = min(1100, area.width()), min(780, area.height())
        self.resize(width, height)
        self.move(area.x() + (area.width() - width) // 2, area.y() + (area.height() - height) // 2)

    def _init_navigation(self) -> None:
        self.addSubInterface(self.liveView, FluentIcon.MICROPHONE, "Live")
        self.addSubInterface(self.voiceView, FluentIcon.MIX_VOLUMES, "Voice")
        self.addSubInterface(self.devicesView, FluentIcon.HEADPHONE, "Devices")
        self.engineNavItem = self.navigationInterface.addItem(
            routeKey="engineToggle",
            icon=FluentIcon.POWER_BUTTON,
            text="Start engine",
            onClick=self._on_engine_nav_clicked,
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
            tooltip="Start or stop the audio engine",
        )
        self.addSubInterface(self.settingsView, FluentIcon.SETTING, "Settings", NavigationItemPosition.BOTTOM)
        self.navigationInterface.setExpandWidth(220)
        self.navigationInterface.setReturnButtonVisible(False)
        self.stackedWidget.currentChanged.connect(self._sync_telemetry)

    def _wire(self) -> None:
        b, lv, vv, dv, sv = self.bridge, self.liveView, self.voiceView, self.devicesView, self.settingsView

        # views -> bridge  (user intent; queued onto the bridge thread)
        lv.engineToggleRequested.connect(b.toggle_engine)
        self.engineToggleRequested.connect(b.toggle_engine)
        lv.presetRequested.connect(b.apply_preset)
        lv.presetRenameRequested.connect(b.rename_preset)
        lv.presetExportRequested.connect(b.export_preset)
        lv.presetDeleteRequested.connect(b.delete_preset)
        lv.presetImportRequested.connect(b.import_preset)
        lv.flagToggled.connect(b.set_flag)
        lv.quitRequested.connect(self.quit_app)
        vv.paramChanged.connect(b.set_param)
        vv.resetRequested.connect(b.reset_to_preset)
        vv.fitRequested.connect(b.fit_voice)
        vv.presetRequested.connect(b.apply_preset)
        vv.presetSaveRequested.connect(b.save_preset)
        vv.presetImportRequested.connect(b.import_preset)
        vv.exportCurrentRequested.connect(b.export_current)
        dv.deviceSelected.connect(b.select_device)
        dv.blockSizeSelected.connect(b.set_block_size)
        dv.rescanRequested.connect(b.rescan_devices)
        dv.flagToggled.connect(b.set_flag)
        dv.monitorVolumeChanged.connect(b.set_monitor_volume)
        dv.pathTestRequested.connect(b.run_path_test)
        sv.flagToggled.connect(b.set_flag)
        sv.onnxModelSelected.connect(b.load_onnx_model)
        lv.onnxModelSelected.connect(b.load_onnx_model)
        sv.profileSaveRequested.connect(b.save_profile)
        sv.profileLoadRequested.connect(b.load_profile)
        sv.resetAllRequested.connect(b.reset_all)
        sv.hotkeyCaptureRequested.connect(b.begin_hotkey_capture)
        sv.hotkeyChosen.connect(b.change_hotkey)
        sv.hotkeyCleared.connect(b.clear_hotkey)
        sv.hotkeyCaptureCancelled.connect(b.cancel_hotkey_capture)
        sv.hotkeysRestoreRequested.connect(b.restore_default_hotkeys)
        sv.reportRequested.connect(self.request_report)
        self.reportPrepareRequested.connect(b.prepare_report)
        self.reportSubmitRequested.connect(b.submit_report)
        self.onnxModelLoadRequested.connect(b.load_onnx_model)
        self.telemetryActive.connect(b.set_telemetry_active)

        # bridge -> views  (state; delivered on the GUI thread)
        b.catalog_ready.connect(lv.set_catalog)
        b.catalog_ready.connect(vv.set_catalog)
        b.catalog_ready.connect(sv.set_catalog)
        b.presets_changed.connect(lv.set_presets)
        b.presets_changed.connect(vv.set_presets)
        b.preset_changed.connect(lv.apply_preset)
        b.preset_changed.connect(vv.apply_preset)
        b.params_changed.connect(vv.apply_params)
        b.flags_changed.connect(lv.apply_flags)
        b.flags_changed.connect(dv.apply_flags)
        b.flags_changed.connect(sv.apply_flags)
        b.flags_changed.connect(self.apply_flags)
        b.devices_changed.connect(dv.apply_devices)
        b.fit_state.connect(vv.apply_fit_state)
        b.engine_state_changed.connect(lv.apply_engine_state)
        b.engine_state_changed.connect(dv.apply_engine_state)
        b.engine_state_changed.connect(self.apply_engine_state)
        b.status_updated.connect(lv.update_status)
        b.path_test_state.connect(dv.apply_path_test_state)
        b.path_test_state.connect(self.apply_path_test_state)
        b.path_test_finished.connect(dv.show_path_test_result)
        b.path_test_finished.connect(self.on_path_test_finished)
        b.onnx_changed.connect(sv.apply_onnx)
        b.onnx_changed.connect(lv.apply_onnx)
        b.hubert_download_requested.connect(self.prompt_hubert_download)
        b.profile_changed.connect(sv.apply_profile)
        b.hotkeys_changed.connect(sv.apply_hotkeys)
        b.hotkeys_changed.connect(lv.apply_hotkeys)
        b.hotkey_capture_ready.connect(sv.begin_hotkey_listening)
        b.notify.connect(self.show_notification)
        b.report_ready.connect(self.open_report_dialog)
        b.report_finished.connect(self.on_report_finished)
        self.errorOccurred.connect(self.on_unhandled_error)

        # appearance is the window's own business (no engine involved)
        sv.themeSelected.connect(self.set_theme)
        sv.micaToggled.connect(self.set_mica)
        sv.resetAllRequested.connect(self.reset_appearance)
        sv.quitRequested.connect(self.quit_app)
        self.themeListener.systemThemeChanged.connect(self._on_system_theme_changed)

    def _init_tray(self) -> None:
        self.tray = QSystemTrayIcon(self.windowIcon(), self)
        self.tray.setToolTip(APP_NAME)
        menu = SystemTrayMenu(parent=self)
        menu.addAction(Action(FluentIcon.HOME, "Restore window", triggered=self.restore_from_tray))
        # Start and Stop from the tray: with the window hidden (Start with Windows, or closed to the tray) the engine
        # could only be started by opening the window first
        self.trayEngineAction = Action(FluentIcon.POWER_BUTTON, "Start engine", triggered=self._on_engine_nav_clicked)
        menu.addAction(self.trayEngineAction)
        menu.addSeparator()
        menu.addAction(Action(FluentIcon.CLOSE, f"Exit {APP_NAME}", triggered=self.quit_app))
        self.tray.setContextMenu(menu)
        self.tray.activated.connect(self._on_tray_activated)
        self.tray.show()

    def _init_backdrop(self) -> None:
        self._apply_backdrop()

    def _apply_backdrop(self) -> None:
        """Mica when the player wants it and the PC has it; a solid theme background otherwise, and in Lite mode."""
        supported = mica_supported()
        self.setMicaEffectEnabled(supported and self._mica_pref and not self._lite)
        self.settingsView.apply_appearance(self._theme_key, supported, self._mica_pref, self._lite)

    # ------------------------------------------------------------------ appearance
    def set_theme(self, key: str) -> None:
        if key not in THEME_KEYS:
            return
        self._theme_key = key
        self.settings.setValue("appearance/theme", key)
        setTheme(THEME_KEYS[key])

    def set_mica(self, enabled: bool) -> None:
        self._mica_pref = enabled
        self.settings.setValue("appearance/mica", enabled)
        if mica_supported():
            self.setMicaEffectEnabled(enabled and not self._lite)

    def reset_appearance(self, *_args) -> None:
        """Part of 'Reset all settings': follow Windows' theme again and bring Mica back."""
        self.set_theme("auto")
        self.set_mica(True)
        self.settingsView.apply_appearance("auto", mica_supported(), True, self._lite)

    def _on_system_theme_changed(self) -> None:
        setTheme(Theme.AUTO)

    def _onThemeChangedFinished(self) -> None:
        super()._onThemeChangedFinished()
        # DWM sometimes ignores the first re-application after a theme flip; the library's own demo retries too
        if self.isMicaEffectEnabled():
            QTimer.singleShot(100, lambda: self.windowEffect.setMicaEffect(self.winId(), isDarkTheme()))

    # ------------------------------------------------------------------ slots
    def _apply_animation_policy(self) -> None:
        """Page transitions repaint a whole page for 300 ms, enough to delay a live audio block (measured), so they
        only play while the audio engine is stopped."""
        self.stackedWidget.setAnimationEnabled(not (self._engine_live or self._lite))

    def apply_flags(self, flags: dict) -> None:
        """Lite mode is a window-level matter too: no Mica, no fades, and memory handed back while hidden."""
        self._voice_off = ("microphone muted" if flags.get("mic_muted") else
                           "bypass, your own voice goes out" if flags.get("bypass_effects") else "")
        self._render_engine_state()
        lite = bool(flags.get("lite_mode"))
        if lite == self._lite:
            return
        self._lite = lite
        self._apply_backdrop()
        self._apply_animation_policy()
        self.liveView.set_lite(lite)
        self._sync_telemetry()   # starts the memory trim when the window is already hidden

    def _trim_memory(self) -> None:
        if self._lite and not (self.isVisible() and not self.isMinimized()):
            if not self._engine_live:
                gc.collect()  # a full collection holds the GIL for tens of ms, which a running audio callback would feel
            trim_working_set()

    def apply_engine_state(self, data: dict) -> None:
        running = data["state"] == "running"
        self._engine_state = data["state"]
        self._engine_live = data["state"] in ("running", "starting")
        self._apply_animation_policy()
        self.engineNavItem.setText("Stop engine" if running else "Start engine")
        self.engineNavItem.setIcon(FluentIcon.PAUSE if running else FluentIcon.POWER_BUTTON)
        self.trayEngineAction.setText("Stop engine" if running else "Start engine")
        self.trayEngineAction.setIcon(FluentIcon.PAUSE if running else FluentIcon.POWER_BUTTON)
        self._render_engine_state()

    def apply_path_test_state(self, data: dict) -> None:
        self._path_test_busy = bool(data["running"])
        self.liveView.set_busy(bool(data["running"]))
        self._render_engine_state()

    def _render_engine_state(self) -> None:
        """Start and Stop in the navigation and the tray, and what the tray icon says and shows. It said "live" while the
        microphone was muted or the bypass sent the player's own voice, both of which a hotkey does (or a slip of the
        hand on one); an amber dot on the icon shows it without opening anything."""
        state = self._engine_state
        for item in (self.engineNavItem, self.trayEngineAction):
            item.setEnabled(state != "starting" and not self._path_test_busy)
        said = {"running": self._voice_off or "live", "waiting": "waiting for your audio device",
                "starting": "starting", "error": "couldn't start"}.get(state, "stopped")
        self.tray.setToolTip(f"{APP_NAME}  ·  {said}")
        marked = state == "running" and bool(self._voice_off)
        if marked != self._tray_marked:
            self._tray_marked = marked
            self.tray.setIcon(self._marked_icon() if marked else self.windowIcon())

    def _marked_icon(self) -> QIcon:
        icon = QIcon()
        for size in (16, 20, 24, 32, 48):
            pixmap = self.windowIcon().pixmap(size, size)
            ratio = pixmap.devicePixelRatio()
            side = pixmap.width() / ratio
            painter = QPainter(pixmap)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(QPen(QColor(0, 0, 0, 160), side / 16))
            painter.setBrush(QColor(255, 170, 0))
            painter.drawEllipse(QRectF(side * 0.5, side * 0.5, side * 0.46, side * 0.46))
            painter.end()
            icon.addPixmap(pixmap)
        return icon

    def on_path_test_finished(self, data: dict) -> None:
        if data["passed"] and data.get("voicemeeter"):
            self.show_notification({"level": "info", "title": "Audio path test passed up to VoiceMeeter",
                                    "text": VOICEMEETER_RESULT})
        elif data["passed"] and not data["cable_checked"]:
            self.show_notification({"level": "warning", "title": CABLE_NOT_CHECKED,
                                    "text": "The output device is not VB-CABLE. VALORANT only hears you through a virtual cable."})
        elif data["passed"]:
            self.show_notification({"level": "success", "title": "Audio path test passed", "text": ""})
        else:
            self.show_notification(
                {"level": "error", "title": "Audio path test failed", "text": "Details are on the Devices page."}
            )

    def _looked_at(self) -> bool:
        """The window is on screen, and the player is in it and not in the game in front of it."""
        return self.isVisible() and not self.isMinimized() and QApplication.activeWindow() is not None

    def show_notification(self, data: dict) -> None:
        """A toast in the window. A warning that nobody can see there (the window is minimized, in the tray, or behind the
        game) is a tray message too, and is there when the player comes back to the window: "Your audio device stopped"
        used to come and go inside a minimized window, and nothing said later why the team had heard nothing."""
        level, title, text = data["level"], data["title"], data.get("text", "")
        important = level in ("error", "warning")
        on_screen = self.isVisible() and not self.isMinimized()
        looked_at = self._looked_at()
        if important and not looked_at:
            self.tray.showMessage(title, text, QSystemTrayIcon.MessageIcon.Warning, 4000)
        if on_screen:
            self.toasts.show(level, title, text, UNSEEN_TOAST_MS if (important or data.get("keep")) and not looked_at else
                             max(WARNING_TOAST_MS if important else 4000, Toasts.reading_ms(title, text)))
        elif important or data.get("keep") or self._unseen:  # (what follows a warning, "Your voice is back", belongs to it)
            # (the same one again: the last time it came is what counts, and it takes no place from the others)
            for earlier in [m for m in self._unseen if m[:3] == (level, title, text)]:
                self._unseen.remove(earlier)
            self._unseen.append((level, title, text, time.strftime("%H:%M")))

    def _show_unseen(self) -> None:
        """The player is back at the window: the messages that came meanwhile, for as long as any other toast."""
        unseen, self._unseen = list(self._unseen), deque(maxlen=Toasts.MAX_VISIBLE)
        for level, title, text, when in unseen:
            self.toasts.show(level, title, f"{text} ({when})".strip(), UNSEEN_TOAST_MS)
        self.toasts.expire_within(WARNING_TOAST_MS)
        if self._hubert_asked:
            self._open_hubert_dialog()

    # ------------------------------------------------------------------ problem reports
    def request_report(self) -> None:
        versions = f"Qt {QT_VERSION_STR}  |  PyQt {PYQT_VERSION_STR}  |  QFluentWidgets {qfluentwidgets.__version__}"
        self.reportPrepareRequested.emit(versions)

    def prompt_hubert_download(self, target_model_path: str) -> None:
        """The AI voice was asked for and its base model is missing. One question at a time: the hotkey pressed again (or
        Start) put a second dialog over the first, and with both on "Download Now" two downloads wrote the same file, so
        that neither passed its check. Asked from inside a match, it waits: a dialog that opens over a fullscreen game
        takes the player out of it."""
        self._hubert_target = target_model_path
        if self._hubert_dialog is not None:
            self._hubert_dialog.set_model(Path(target_model_path).name)
        elif self._looked_at():
            self._open_hubert_dialog()
        else:
            self._hubert_asked = True
            self.show_notification({"level": "warning", "title": "The AI voice needs a download",
                                    "text": "Its base model (about 360 MB) is missing. Open V-COMMS to download it."})

    def _open_hubert_dialog(self) -> None:
        self._hubert_asked = False
        dialog = self._hubert_dialog = HuBERTDownloadDialog(self, target_model_name=Path(self._hubert_target).name)

        def forget(*_args) -> None:
            if self._hubert_dialog is dialog:
                self._hubert_dialog = None

        dialog.finished.connect(forget)

        def start_download() -> None:
            dialog.set_downloading()
            worker = HuBERTDownloadWorker(parent=dialog)
            self._hubert_workers = [w for w in self._hubert_workers if w.isRunning()] + [worker]
            # Any way the dialog is dismissed cancels the download, Esc included: only the Cancel button did, so Esc
            # hid the dialog while ~360 MB went on downloading unseen, and when it finished the model loaded and the
            # AI voice switched itself on (in the middle of a match, perhaps) for a download the player had cancelled
            dialog.rejected.connect(worker.cancel)
            worker.progress.connect(dialog.update_progress)
            worker.interrupted.connect(dialog.show_interrupted)

            def on_finished(success: bool, msg: str) -> None:
                dialog.close()
                if success:
                    self.show_notification({
                        "level": "success",
                        "title": "HuBERT Base Installed",
                        "text": "Loading your voice model now...",
                    })
                    # queued onto the bridge thread: loading takes seconds and must not run on (or freeze) this one
                    self.onnxModelLoadRequested.emit(self._hubert_target)
                else:
                    self.show_notification({
                        "level": "error",
                        "title": "Download Failed",
                        "text": msg,
                    })

            worker.finished.connect(on_finished)
            worker.start()

        dialog.yesButton.clicked.connect(start_download)
        dialog.open()

    def open_report_dialog(self, data: dict) -> None:
        if data["sending"]:
            self.show_notification({"level": "info", "title": "Still sending", "text": "The previous report has not finished yet."})
            return
        if data["wait_s"]:
            text = f"You can send another report in {data['wait_s']} seconds."
            self.show_notification({"level": "warning", "title": "Please wait a moment", "text": text})
            return
        dialog = ReportDialog(self, data["diagnostics"])
        dialog.accepted.connect(lambda: self.reportSubmitRequested.emit(dialog.payload()))
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def on_report_finished(self, result: dict) -> None:
        status = result.get("status")
        if status == "sent":
            self.show_notification({"level": "success", "title": "Report sent", "text": "Thank you. It reached the developer."})
        elif status == "rate_limited":
            text = f"You can send another report in {result.get('wait_s', 60)} seconds."
            self.show_notification({"level": "warning", "title": "Please wait a moment", "text": text})
        else:
            self._report_by_mail(result)

    def _report_by_mail(self, result: dict) -> None:
        """The form service is not set up or did not answer: the same report goes out through the mail program, or
        onto the clipboard when there is no address to mail or no mail program."""
        text, address = result.get("text", ""), result.get("address", "")
        if result.get("reason") == "no_key":
            why = "The report service is not set up yet."
        else:
            why = f"The report service could not be reached ({result.get('detail', 'unknown error')})."
        if reporting.is_placeholder_address(address):
            QApplication.clipboard().setText(text)
            self.show_notification(
                {"level": "info", "title": "Report copied", "text": f"{why} It is on your clipboard: paste it into an email or message to the developer."}
            )
        elif QDesktopServices.openUrl(QUrl.fromEncoded(result["mailto"].encode("ascii"))):
            self.show_notification(
                {"level": "info", "title": "Finish in your mail program", "text": f"{why} Your mail program opened with the report ready to send."}
            )
        else:
            QApplication.clipboard().setText(text)
            self.show_notification(
                {"level": "warning", "title": "Couldn't open a mail program", "text": f"The report is on your clipboard: paste it into an email to {address}."}
            )

    def on_unhandled_error(self, text: str) -> None:
        """A bug in a slot or a thread: it is already in the log; the player gets one calm message, not a crash."""
        now = time.monotonic()
        if now - self._last_error_toast < 5.0:
            return
        self._last_error_toast = now
        short = text if len(text) <= 140 else text[:137] + "..."
        self.show_notification(
            {"level": "error", "title": "Something went wrong", "text": f"{short}. It was logged. Settings > Report a problem sends it to the developer."}
        )

    def _on_engine_nav_clicked(self, *_args) -> None:
        self.engineToggleRequested.emit()

    # ------------------------------------------------------------------ tray & lifecycle
    def _on_tray_activated(self, reason: QSystemTrayIcon.ActivationReason) -> None:
        if reason == QSystemTrayIcon.ActivationReason.Trigger:
            self.restore_from_tray()

    def restore_from_tray(self) -> None:
        # Only no longer minimized: showNormal() also shrank a maximized window, each time it came back from the tray,
        # and at a click on the tray icon or a second start while it was open
        self.setWindowState(self.windowState() & ~Qt.WindowState.WindowMinimized)
        self.show()
        self.raise_()
        self.activateWindow()

    def _sync_telemetry(self, *_args) -> None:
        """The meters only run while the Live page is on screen; a hidden or minimized window, or another page,
        costs the audio engine nothing (hotkeys and audio keep running regardless)."""
        window_shown = self.isVisible() and not self.isMinimized()
        if window_shown:  # state changes that arrived while nobody could see them (hotkeys in a match)
            if self.isActiveWindow():
                self._show_unseen()
            if self._trim_timer is not None:
                self._trim_timer.stop()
            for page in (self.liveView, self.voiceView, self.devicesView, self.settingsView):
                page.flush_deferred()
        elif self._lite and self._trim_timer is not None:
            self._trim_timer.start()  # a few seconds after the window went away, give the memory back
        self.telemetryActive.emit(window_shown and self.stackedWidget.currentWidget() is self.liveView)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        toasts = getattr(self, "toasts", None)
        if toasts is not None:
            toasts.relayout()

    def eventFilter(self, obj, e) -> bool:
        if e.type() == QEvent.Type.Resize and obj is getattr(self, "navigationInterface", None):  # (called in __init__, too)
            self.toasts.relayout()  # they keep clear of it
        return super().eventFilter(obj, e)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if self._first_show:
            self._first_show = False
            QTimer.singleShot(0, lambda: self.navigationInterface.expand(useAni=False))  # labels visible by default
        self._sync_telemetry()

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        self._sync_telemetry()

    def changeEvent(self, e) -> None:
        super().changeEvent(e)
        self._sync_telemetry()

    def closeEvent(self, e) -> None:
        if not self._quitting:  # (quit_app has, before it hid the window) also when Windows shuts down with it open
            self.settings.setValue("window/geometry", self.saveGeometry())
        if self._quitting or self._session_ending:
            super().closeEvent(e)
            return
        # closing only hides the window: audio and hotkeys keep running from the tray
        e.ignore()
        self.hide()
        self.tray.showMessage(
            f"{APP_NAME} is still running",
            "Meters are paused. Your hotkeys stay active.",
            QSystemTrayIcon.MessageIcon.Information,
            2000,
        )

    def on_session_end(self, *_args) -> None:
        """Windows is logging off or shutting down: let the window really close instead of vetoing the shutdown."""
        self._session_ending = True

    def shutdown_engine(self) -> None:
        """Stops audio and hotkeys. Safe to call more than once; also wired to QApplication.aboutToQuit."""
        self._stop_theme_listener()
        self._stop_hubert_downloads()
        self.bridge.request_shutdown()

    def _stop_hubert_downloads(self) -> None:
        """A HuBERT download still running at quit: its thread belongs to the download dialog, and Qt aborts the whole
        process when a running thread is destroyed with its parent (a crash on exit, and up to 360 MB of partial file
        left behind). Cancel it; one stuck in a network read (up to its 25 s timeout) is let go instead of destroyed."""
        workers, self._hubert_workers = self._hubert_workers, []
        for worker in workers:
            if not worker.isRunning():
                continue
            worker.cancel()
            if worker.wait(HUBERT_CANCEL_WAIT_MS):
                continue  # stopped between two chunks and deleted its partial file
            worker.setParent(None)
            sip.transferto(worker, None)  # nothing destroys it now: it ends on its own, or with the process

    def _stop_theme_listener(self) -> None:
        listener = self.themeListener
        if not listener.isRunning():  # the second call (aboutToQuit after Quit) has nothing left to stop
            return
        if sys.platform != "win32":
            # Off Windows the listener polls once a second and stops when asked. Killing it instead can catch it in the
            # middle of Python code, and a thread killed there leaves its interpreter state behind (enough of those
            # crash the process).
            listener.requestInterruption()
            if listener.wait(3000):
                return
        # On Windows it waits inside RegNotifyChangeKeyValue, which nothing can interrupt; it runs no Python code (and
        # holds no lock) while it waits there, which is where terminate() finds it unless the theme is changing
        listener.terminate()
        listener.wait(500)

    def quit_app(self) -> None:
        if self._quitting:
            return
        self._quitting = True
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.hide()
        self.tray.hide()
        self.shutdown_engine()
        QApplication.quit()
