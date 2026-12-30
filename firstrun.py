"""
First-run setup: the steps an installer cannot do for the player. Pick the microphone, make sure Windows lets desktop
apps use it, confirm VB-CABLE is there, run the Test Audio Path, and show where VALORANT's voice input is set.

Opens by itself until the player presses Done, and again from Settings > Run setup again. Presentation only: the mic
choice goes through the Devices page's own box and the test through its own button, so the engine side is unchanged.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QGridLayout, QVBoxLayout, QWidget
from qfluentwidgets import (
    BodyLabel,
    CaptionLabel,
    FluentIcon,
    IconWidget,
    InfoBarIcon,
    PushButton,
    StrongBodyLabel,
    SubtitleLabel,
)

import winintegration as wi
from views.devices_view import VOICEMEETER_RESULT
from views.dialogs import FastMessageBox
from views.widgets import ElidedComboBox, muted

PRIVACY_TEXT = {
    "ok": "Windows lets desktop apps use your microphone.",
    "device_off": "Microphone access is turned off for this PC, so V-COMMS hears nothing. Turn it on in Privacy settings.",
    "all_apps_off": "Microphone access is off in Windows, so V-COMMS hears nothing. Turn it on in Privacy settings.",
    "desktop_apps_off": "\"Let desktop apps access your microphone\" is off, so V-COMMS hears nothing. Turn it on in Privacy settings.",
    "unknown": "Couldn't read Windows' microphone privacy setting.",
}


def _is_cable(label: str) -> bool:
    return "CABLE" in label.upper() and "VB-AUDIO" in label.upper()


def _windows_default_mic() -> str:
    """The name of Windows' default recording device (WASAPI), or '' when it cannot be read."""
    try:
        import sounddevice as sd

        for api in sd.query_hostapis():
            if "WASAPI" in api["name"].upper() and api["default_input_device"] >= 0:
                return str(sd.query_devices(api["default_input_device"])["name"])
    except Exception:
        pass
    return ""


class FirstRunDialog(FastMessageBox):
    rescanRequested = pyqtSignal()  # look for devices plugged in or switched on since, without a word about it

    def __init__(self, window, parent: Optional[QWidget] = None):
        super().__init__(parent or window)
        self._window = window
        self._devices = window.devicesView
        self._test_running = False
        self._test_result = ""  # what the last test in this window found
        self._engine_running = bool(getattr(window, "_engine_live", False))

        self.viewLayout.addWidget(SubtitleLabel("Set up V-COMMS"))
        intro = muted(CaptionLabel("Five quick checks so VALORANT hears your changed voice. You can redo them from Settings."))
        intro.setWordWrap(True)
        self.viewLayout.addWidget(intro)

        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(14)
        grid.setColumnStretch(1, 1)
        self.viewLayout.addLayout(grid)
        self._grid = grid
        self._row = 0

        # 1. microphone
        self.micCombo = ElidedComboBox(300)
        self.micCombo.currentIndexChanged.connect(self._mic_chosen)
        self.micIcon, self.micText = self._add_step("1. Your microphone", self.micCombo)

        # 2. privacy
        self.privacyButton = PushButton(FluentIcon.SETTING, "Privacy settings")
        self.privacyButton.clicked.connect(lambda: wi.open_uri(wi.PRIVACY_MIC_URI))
        self.privacyIcon, self.privacyText = self._add_step("2. Microphone access", self.privacyButton)

        # 3. cable
        self.cableButton = PushButton(FluentIcon.SYNC, "Check again")
        self.cableButton.clicked.connect(self._cable_action)
        self.cableIcon, self.cableText = self._add_step("3. Virtual cable (VB-CABLE)", self.cableButton)

        # 4. test
        self.testButton = PushButton(FluentIcon.PLAY, "Test audio path")
        self.testButton.clicked.connect(self._run_test)
        self.testIcon, self.testText = self._add_step("4. Test the audio path", self.testButton)

        # 5. VALORANT
        self.valorantIcon, self.valorantText = self._add_step("5. In VALORANT", None)
        self._set_icon(self.valorantIcon, "info")

        self.yesButton.setText("Done")
        self.cancelButton.setText("Later")
        self.widget.setMinimumWidth(640)
        self.widget.setMaximumWidth(720)

        bridge = window.bridge
        bridge.path_test_finished.connect(self._test_finished)
        bridge.path_test_state.connect(self._test_state)
        bridge.engine_state_changed.connect(self._engine_state)
        bridge.devices_changed.connect(self._devices_changed)  # (after the Devices page, whose list this one shows)
        self.rescanRequested.connect(bridge.rescan_quietly)
        QGuiApplication.instance().applicationStateChanged.connect(self._app_state)
        self.finished.connect(self._disconnect)

        self._fill_mics()
        self.refresh()

    # ------------------------------------------------------------------ layout
    def _add_step(self, title: str, action: Optional[QWidget]):
        icon = IconWidget(InfoBarIcon.INFORMATION)
        icon.setFixedSize(18, 18)
        box = QWidget()
        lay = QVBoxLayout(box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(StrongBodyLabel(title))
        text = muted(CaptionLabel(""))
        text.setWordWrap(True)
        lay.addWidget(text)
        self._grid.addWidget(icon, self._row, 0, Qt.AlignmentFlag.AlignTop)
        self._grid.addWidget(box, self._row, 1)
        if action is not None:
            self._grid.addWidget(action, self._row, 2, Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight)
        self._row += 1
        return icon, text

    @staticmethod
    def _set_icon(icon: IconWidget, state: str) -> None:
        icon.setIcon({"ok": InfoBarIcon.SUCCESS, "warn": InfoBarIcon.WARNING, "error": InfoBarIcon.ERROR}.get(
            state, InfoBarIcon.INFORMATION))

    # ------------------------------------------------------------------ checks
    def _app_state(self, state: Qt.ApplicationState) -> None:
        """The player is back from Windows' settings, or has just plugged the mic in. The steps still said what they had
        said before, "Microphone access is off", with nothing to press that would look again."""
        if state == Qt.ApplicationState.ApplicationActive:
            self.refresh()
            self.rescanRequested.emit()

    def _devices_changed(self, _data: dict) -> None:
        self._fill_mics()
        self.refresh()

    def refresh(self) -> None:
        privacy = wi.mic_privacy()
        self.privacyText.setText(PRIVACY_TEXT.get(privacy, PRIVACY_TEXT["unknown"]))
        self._set_icon(self.privacyIcon, "ok" if privacy == "ok" else ("info" if privacy == "unknown" else "error"))
        self.privacyButton.setVisible(privacy != "ok")

        cable = wi.cable_status()
        self._cable = cable
        into, out_of = cable.get("input_name") or "CABLE Input", cable.get("output_name") or "CABLE Output"
        listen_to = cable.get("output_label") or "CABLE Output (VB-Audio Virtual Cable)"
        voicemeeter = cable.get("voicemeeter") == "ok" and "missing" in (cable["input"], cable["output"])
        self.valorantText.setText(
            "Settings > Audio > Voice Chat > Input Device: choose "
            + ("the VoiceMeeter output that you route your voice to. " if voicemeeter else f"\"{listen_to}\". ")
            + "Discord and OBS use the same device as their microphone."
        )
        if voicemeeter:
            self.cableText.setText("VoiceMeeter found: V-COMMS sends your voice there, and VALORANT hears it on the VoiceMeeter "
                                   "output that you route it to. VB-CABLE (free, vb-audio.com) needs no routing.")
            self._set_icon(self.cableIcon, "info")
            self.cableButton.setText("Get VB-CABLE")
            self.cableButton.setIcon(FluentIcon.DOWNLOAD)
        elif cable["input"] == "ok" and cable["output"] == "ok":
            self.cableText.setText(f"{into} found: V-COMMS sends your voice there, and VALORANT hears it on {out_of}.")
            self._set_icon(self.cableIcon, "ok")
            self.cableButton.setText("Check again")
            self.cableButton.setIcon(FluentIcon.SYNC)
        elif "missing" in (cable["input"], cable["output"]):
            self.cableText.setText("VB-CABLE isn't installed. Run the V-COMMS installer again, or get it free from vb-audio.com, then restart your PC.")
            self._set_icon(self.cableIcon, "error")
            self.cableButton.setText("Get VB-CABLE")
            self.cableButton.setIcon(FluentIcon.DOWNLOAD)
        elif cable["input"] == "unknown":
            self.cableText.setText("Couldn't check for VB-CABLE on this system.")
            self._set_icon(self.cableIcon, "info")
        else:
            self.cableText.setText(f"VB-CABLE is installed but turned off in Windows. Turn on {into} and {out_of} in Sound settings.")
            self._set_icon(self.cableIcon, "warn")
            self.cableButton.setText("Sound settings")
            self.cableButton.setIcon(FluentIcon.SETTING)
        self._update_test_enabled()

    def _cable_action(self) -> None:
        if self._cable["input"] == "missing" or self._cable["output"] == "missing":
            wi.open_uri(wi.VB_CABLE_URL)
        elif self._cable["input"] in ("disabled", "unplugged") or self._cable["output"] in ("disabled", "unplugged"):
            wi.open_uri(wi.SOUND_SETTINGS_URI)
        else:
            self.refresh()

    # ------------------------------------------------------------------ microphone
    def _fill_mics(self) -> None:
        source = self._devices.inputCombo
        self.micCombo.blockSignals(True)
        self.micCombo.clear()
        for i in range(source.count()):
            label = source.itemText(i)
            if not _is_cable(label):  # CABLE Output is what VALORANT listens to, never the player's mic
                self.micCombo.addItem(label, userData=i)
        if source.count() and source.currentIndex() < 0:  # the engine waits for the player's own one: no other in its place
            self.micCombo.show_unlisted(source.full_text())
            self.micCombo.blockSignals(False)
            self.micText.setText("Connect this microphone, or pick another one you talk into.")
            self._set_icon(self.micIcon, "warn")
            return
        current = source.currentText()
        pick = self.micCombo.findText(current) if current and not _is_cable(current) else -1
        if pick < 0:
            default = _windows_default_mic()
            pick = next((i for i in range(self.micCombo.count()) if default and default in self.micCombo.itemText(i)), 0)
        self.micCombo.setCurrentIndex(pick if self.micCombo.count() else -1)
        self.micCombo.blockSignals(False)
        if self.micCombo.count():
            self._mic_chosen(self.micCombo.currentIndex())
        else:
            self.micText.setText("No microphone found. Plug one in, then click this window.")
            self._set_icon(self.micIcon, "error")

    def _mic_chosen(self, index: int) -> None:
        if index < 0:
            return
        source_index = self.micCombo.itemData(index)
        if source_index is not None and self._devices.inputCombo.currentIndex() != source_index:
            self._devices.inputCombo.setCurrentIndex(source_index)  # the Devices page tells the engine
        self.micText.setText("Pick the microphone you talk into. A [Windows WASAPI] entry gives the lowest delay.")
        self._set_icon(self.micIcon, "ok")

    # ------------------------------------------------------------------ test
    def _engine_state(self, data: dict) -> None:
        self._engine_running = data.get("state") in ("running", "starting")
        self._update_test_enabled()

    def _update_test_enabled(self) -> None:
        running = self._engine_running
        self.testButton.setEnabled(not self._test_running and not running)
        if self._test_running:
            return
        # Each time anew: "Stop the audio engine" stayed also once it had been stopped (from the tray, which works while
        # this window is open), next to a button that could be pressed; and an engine started later wiped the result
        if self._test_result:
            self.testText.setText(self._test_result)
        elif running:
            self.testText.setText("Stop the audio engine to run the test (it needs the microphone and the cable to itself).")
        else:
            self.testText.setText("Records 2 seconds from your mic, runs it through the voice effects and plays a tone through the cable.")

    def _run_test(self) -> None:
        # "Testing" is shown once the test has really started (_test_state): the request can be turned down (no
        # devices picked, the engine started meanwhile), and the step used to say "Testing" forever then
        self._devices.pathTestRequested.emit()

    def _test_state(self, data: dict) -> None:
        self._test_running = bool(data.get("running"))
        if self._test_running:
            self._test_result = ""
            self.testText.setText("Testing: say something into your microphone...")
            self._set_icon(self.testIcon, "info")
        self._update_test_enabled()

    def _test_finished(self, data: dict) -> None:
        if data.get("passed") and data.get("voicemeeter"):
            self._show_test_result(VOICEMEETER_RESULT, "ok")
            return
        if data.get("passed") and not data.get("cable_checked"):
            self._show_test_result("Your microphone and the effects work, but the output device is not VB-CABLE, so VALORANT "
                                   "would not hear you. Pick CABLE Input as the output on the Devices page, then test again.",
                                   "warn")
            return
        if data.get("passed"):
            heard_on = data.get("heard_on") or "CABLE Output"
            self._show_test_result(f"Passed: your voice reaches {heard_on}, which is what VALORANT listens to.", "ok")
            return
        failed = next((s for s in data.get("steps", []) if s.get("status") == "fail"), None)
        why = f"{failed['stage']}: {failed['text']}" if failed and failed.get("stage") else (failed or {}).get("text", "")
        self._show_test_result(f"Failed. {why} More detail is on the Devices page.".strip(), "error")

    def _show_test_result(self, text: str, state: str) -> None:
        self._test_result = text
        self.testText.setText(text)
        self._set_icon(self.testIcon, state)

    def _disconnect(self, *_args) -> None:
        bridge = self._window.bridge
        for signal, slot in ((bridge.path_test_finished, self._test_finished), (bridge.path_test_state, self._test_state),
                             (bridge.engine_state_changed, self._engine_state),
                             (bridge.devices_changed, self._devices_changed),
                             (QGuiApplication.instance().applicationStateChanged, self._app_state)):
            try:
                signal.disconnect(slot)
            except TypeError:
                pass
