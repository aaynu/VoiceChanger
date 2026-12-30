"""Live page: engine switch, voice presets, mute / bypass, level meters and the latency readout."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFileDialog, QGraphicsOpacityEffect, QHBoxLayout, QWidget
from qfluentwidgets import CaptionLabel, FluentIcon, PrimaryPushButton, PushButton, StrongBodyLabel, SwitchButton, TransparentPushButton

from styles import GAP_SM
from .dialogs import ConfirmDialog, NameDialog, ask_preset_export_path, ask_preset_import_path
from .widgets import (
    Card,
    Chip,
    GroupCard,
    LevelMeter,
    MeterBar,
    PageBase,
    PresetTile,
    ReflowGrid,
    StatBlock,
    StatusPill,
    icon_by_name,
    model_folder,
    muted,
    set_switch,
)


STATS_INTERVAL_S = 0.25  # how often the latency numbers refresh (the meters run at the full telemetry rate)


class LiveView(PageBase):
    # ---- user intent (the main window connects these to EngineBridge slots) ----
    engineToggleRequested = pyqtSignal()
    presetRequested = pyqtSignal(str)          # preset key
    presetRenameRequested = pyqtSignal(str, str)    # custom preset key, new name
    presetExportRequested = pyqtSignal(str, str)    # preset key, file path
    presetDeleteRequested = pyqtSignal(str)         # custom preset key
    presetImportRequested = pyqtSignal(str)         # file path
    flagToggled = pyqtSignal(str, bool)
    onnxModelSelected = pyqtSignal(str)
    quitRequested = pyqtSignal()        # "mic_muted" | "bypass_effects", new value

    MUTE_CAPTION = "Silences the output."
    BYPASS_CAPTION = "Raw voice, no effects."

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__("liveView", "Live", "Pick a voice, mute or bypass, and watch your levels.", parent)

        self._state = "stopped"
        self._error = ""  # why it could not start
        self._busy = False
        self._button_key = None
        self._tag = ""
        self._model_path = ""
        self._ai_on = False       # the AI voice plays instead of the presets (its switch goes on when its model starts to load)
        self._stats_at = 0.0
        self._tiles: Dict[str, PresetTile] = {}
        self._tile_actions: Dict[str, str] = {}   # built-in tile key -> the hotkey action that selects it
        self._active_preset = ""
        self._custom_names: List[str] = []
        self._reserved: List[str] = []
        self._lite = False

        # header: status + the one big button
        self.statusPill = StatusPill()
        self.engineButton = PrimaryPushButton(FluentIcon.PLAY, "Start audio engine")
        self.engineButton.setMinimumWidth(188)
        self.engineButton.clicked.connect(self.engineToggleRequested)
        self.quitButton = TransparentPushButton(FluentIcon.POWER_BUTTON, "Exit")
        self.quitButton.setToolTip("Completely quit and close V-COMMS")
        self.quitButton.clicked.connect(self.quitRequested)
        self.actions.addWidget(self.statusPill)
        self.actions.addWidget(self.engineButton)
        self.actions.addWidget(self.quitButton)

        # AI Neural Voice Model card (Presentable Box on Main Menu)
        self.aiCard = GroupCard("AI Voice Model (ONNX)")
        self.aiCard.headerLayout.addSpacing(GAP_SM)
        self.aiCard.headerLayout.addWidget(Chip("EXPERIMENTAL", accent=True))
        self.aiCard.headerLayout.addStretch(1)
        self.onnxSwitch = self._make_switch("enable_onnx")
        self.aiSwitchRow = self.aiCard.add_row(
            FluentIcon.ROBOT,
            "Enable ONNX AI voice model",
            "Bypasses regular presets and streams directly through your neural AI model.",
            self.onnxSwitch,
        )
        self.modelButton = PushButton(FluentIcon.FOLDER, "Select .ONNX Model…")
        self.modelButton.clicked.connect(self._pick_onnx_model)
        self.modelRow = self.aiCard.add_row(
            FluentIcon.MUSIC, "Active model", "No model selected.", self.modelButton
        )
        self.modelRow.contentLabel.setElideMode(Qt.TextElideMode.ElideMiddle)
        self.content.addWidget(self.aiCard)

        # voice presets (tiles are created by set_presets)
        section = QHBoxLayout()
        section.setContentsMargins(0, 0, 0, 0)
        self.presetsTitle = StrongBodyLabel("Voice presets")
        self.presetsTitle.setContentsMargins(2, GAP_SM, 0, 0)
        self.importButton = TransparentPushButton(FluentIcon.DOWNLOAD, "Import preset…")
        self.importButton.setToolTip("Add a preset someone sent you (a .json file)")
        self.importButton.clicked.connect(self._import_preset)
        section.addWidget(self.presetsTitle)
        section.addStretch(1)
        section.addWidget(self.importButton)
        self.content.addLayout(section)
        self.tileGrid = ReflowGrid(min_item_width=176, max_columns=4)
        self.content.addWidget(self.tileGrid)
        self.femaleTitle = StrongBodyLabel("Female voices")
        self.femaleTitle.setContentsMargins(2, GAP_SM, 0, 0)
        self.content.addWidget(self.femaleTitle)
        self.femaleGrid = ReflowGrid(min_item_width=176, max_columns=4)
        self.content.addWidget(self.femaleGrid)

        # quick controls + levels side by side (stacked on narrow windows)
        row = ReflowGrid(min_item_width=380, max_columns=2)
        self.controlsCard = GroupCard("Quick controls")
        self.muteSwitch = self._make_switch("mic_muted")
        self.bypassSwitch = self._make_switch("bypass_effects")
        self.muteRow = self.controlsCard.add_row(
            FluentIcon.MUTE, "Hardware mute", self.MUTE_CAPTION, self.muteSwitch
        )
        self.bypassRow = self.controlsCard.add_row(
            FluentIcon.SPEED_OFF, "Bypass effects", self.BYPASS_CAPTION, self.bypassSwitch
        )

        self.levelsCard = Card("Levels")
        self.micMeter = LevelMeter("Microphone input")
        self.cableMeter = LevelMeter("Virtual cable output")
        self.levelsCard.body.addWidget(self.micMeter)
        self.levelsCard.body.addWidget(self.cableMeter)
        row.add(self.controlsCard)
        row.add(self.levelsCard)
        self.content.addWidget(row)

        # latency
        self.latencyCard = Card("Latency")
        stats = ReflowGrid(min_item_width=170, max_columns=4)
        self.dspStat = StatBlock("DSP time per block")
        self.roundtripStat = StatBlock("Estimated round trip")
        self.bufferStat = StatBlock("Buffer")
        self.loadStat = StatBlock("Real-time load")
        for block in (self.dspStat, self.roundtripStat, self.bufferStat, self.loadStat):
            stats.add(block)
        self.latencyCard.body.addWidget(stats)
        self.loadBar = MeterBar()
        self.latencyCard.body.addWidget(self.loadBar)
        self.loadHint = muted(CaptionLabel("Slowest block against the buffer deadline. Keep it well under 100%."))
        self.latencyCard.body.addWidget(self.loadHint)
        self.content.addWidget(self.latencyCard)

        self.finish()
        self._render_engine()

    # ------------------------------------------------------------------ construction helpers
    def _make_switch(self, flag: str) -> SwitchButton:
        switch = SwitchButton()
        switch.setOnText("On")
        switch.setOffText("Off")
        switch.checkedChanged.connect(lambda checked, f=flag: self.flagToggled.emit(f, checked))
        return switch

    # ------------------------------------------------------------------ slots (bridge -> view)
    def _pick_onnx_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select ONNX Voice Model", model_folder(self._model_path), "ONNX Models (*.onnx)"
        )
        if path:
            self.onnxModelSelected.emit(path)

    def _update_presets_state(self, onnx_active: bool) -> None:
        self._ai_on = onnx_active
        self.tileGrid.setEnabled(not onnx_active)
        self.femaleGrid.setEnabled(not onnx_active)
        self.femaleTitle.setEnabled(not onnx_active)
        if onnx_active:
            self.presetsTitle.setText("Voice presets (Bypassed by AI Model)")
        else:
            self.presetsTitle.setText("Voice presets")

        for grid in (self.tileGrid, self.femaleGrid):
            if onnx_active:
                effect = grid.graphicsEffect()
                if not isinstance(effect, QGraphicsOpacityEffect):
                    effect = QGraphicsOpacityEffect(grid)
                    grid.setGraphicsEffect(effect)
                effect.setOpacity(0.38)
            elif grid.graphicsEffect() is not None:
                # an opacity effect renders the grid offscreen on every repaint, even at 1.0: only keep it while dimmed
                grid.setGraphicsEffect(None)

        self._select_tiles()

    def apply_onnx(self, data: dict) -> None:
        path = data.get("path", "")
        msg = data.get("message", "")
        self._model_path = path
        if path:
            name = Path(path).name
            if data.get("loading"):
                self.modelRow.contentLabel.setText(f"Loading {Path(data['loading']).name}…")
            elif msg.startswith("NEED_HUBERT"):
                self.modelRow.contentLabel.setText(f"{name} (needs the HuBERT base model)")
            elif msg and data.get("enabled") and "Failed" not in msg and "error" not in msg.lower():
                self.modelRow.contentLabel.setText(f"{name} ({msg})")  # a load report, e.g. "RVC Loaded on DML"
            else:
                self.modelRow.contentLabel.setText(name)
        elif data.get("loading"):
            self.modelRow.contentLabel.setText(f"Loading {Path(data['loading']).name}…")
        else:
            self.modelRow.contentLabel.setText("No model selected.")
        onnx_on = bool(data.get("enabled", False))
        set_switch(self.onnxSwitch, onnx_on or bool(data.get("switching_on")))
        self._update_presets_state(onnx_on)

    def set_catalog(self, data: dict) -> None:
        self._reserved = list(data["preset_rules"]["reserved"])
        self.onnxSwitch.setEnabled(data.get("onnx_available", False))
        self.modelButton.setEnabled(data.get("onnx_available", False))
        if not data.get("onnx_available", False):
            self.aiSwitchRow.contentLabel.setText("onnxruntime is not installed, so AI voice conversion is unavailable.")

    def set_presets(self, data: dict) -> None:
        """Built-in tiles first (Ctrl+Alt+F1..F4), then the player's own; the female voices get a section of their own."""
        self._custom_names = list(data["custom_names"])
        self.tileGrid.clear()
        self.femaleGrid.clear()
        self._tiles.clear()
        self._tile_actions.clear()
        for p in data["presets"]:
            tile = PresetTile(
                p["key"], p["title"], p["tag"], p["hotkey"], p["blurb"], icon_by_name(p["icon"]), custom=p["custom"]
            )
            if p.get("hotkey_action"):
                self._tile_actions[p["key"]] = p["hotkey_action"]
            tile.chosen.connect(self.presetRequested)
            if self._lite:
                tile.backgroundColorAni.setDuration(0)
            if p["custom"]:
                tile.renameRequested.connect(self._rename_preset)
                tile.exportRequested.connect(self._export_preset)
                tile.deleteRequested.connect(self._delete_preset)
            self._tiles[p["key"]] = tile
            (self.femaleGrid if p.get("group") == "female" else self.tileGrid).add(tile)
        has_female = any(p.get("group") == "female" for p in data["presets"])
        self.femaleTitle.setVisible(has_female)
        self.femaleGrid.setVisible(has_female)
        self.apply_preset(self._active_preset)

    def apply_hotkeys(self, data: dict) -> None:
        """The hotkeys shown next to the voices, mute and bypass follow the ones set in Settings."""
        def apply() -> None:
            by_id = {item["id"]: item for item in data["items"]}
            for row, action, caption in (
                (self.muteRow, "mute", self.MUTE_CAPTION),
                (self.bypassRow, "bypass", self.BYPASS_CAPTION),
            ):
                item = by_id.get(action)
                keys = item["text"] if item and item["bound"] else ""
                row.contentLabel.setText(f"{keys}  ·  {caption}" if keys else caption)
                switch = self.muteSwitch if action == "mute" else self.bypassSwitch
                switch.setToolTip(f"Hotkey: {keys}" if keys else "No hotkey is set. Choose one in Settings > Global hotkeys.")
            item = by_id.get("ai_voice")
            keys = item["text"] if item and item["bound"] else ""
            self.onnxSwitch.setToolTip(
                f"Hotkey: {keys}" if keys else "No hotkey is set. You can choose one in Settings > Global hotkeys."
            )
            for key, action in self._tile_actions.items():
                item = by_id.get(action)
                tile = self._tiles.get(key)
                if tile is not None:
                    tile.set_hotkey(item["text"] if item and item["bound"] else "No hotkey")

        self.update_when_shown("hotkeys", apply)

    def set_lite(self, lite: bool) -> None:
        """Lite mode: hover and selection colours switch at once instead of fading (every fade frame is Python painting)."""
        self._lite = lite
        for tile in self._tiles.values():
            tile.backgroundColorAni.setDuration(0 if lite else 120)

    # ------------------------------------------------------------------ custom preset actions (dialogs live here)
    def _rename_preset(self, key: str) -> None:
        dialog = NameDialog(
            self.window(), "Rename preset", "Rename", self._custom_names, self._reserved,
            initial=key, ignore=key, adding=False,
        )
        dialog.accepted.connect(lambda: self.presetRenameRequested.emit(key, dialog.name()))
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def _export_preset(self, key: str) -> None:
        path = ask_preset_export_path(self.window(), key)
        if path:
            self.presetExportRequested.emit(key, path)

    def _delete_preset(self, key: str) -> None:
        dialog = ConfirmDialog(
            self.window(), "Delete this preset?", f"“{key}” will be removed from this PC. This cannot be undone.", "Delete"
        )
        dialog.accepted.connect(lambda: self.presetDeleteRequested.emit(key))
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def _import_preset(self) -> None:
        path = ask_preset_import_path(self.window())
        if path:
            self.presetImportRequested.emit(path)

    def apply_preset(self, name: str) -> None:
        self._active_preset = name
        self.update_when_shown("preset", self._select_tiles)

    def _select_tiles(self) -> None:
        onnx_on = self._ai_on
        for key, tile in self._tiles.items():
            tile.set_selected(key == self._active_preset and not onnx_on)

    def apply_flags(self, flags: dict) -> None:
        def apply() -> None:
            set_switch(self.muteSwitch, bool(flags["mic_muted"]))
            set_switch(self.bypassSwitch, bool(flags["bypass_effects"]))
            if "enable_onnx" in flags:
                onnx_on = bool(flags["enable_onnx"])
                set_switch(self.onnxSwitch, onnx_on or bool(flags.get("ai_loading")))
                self._update_presets_state(onnx_on)

        self.update_when_shown("flags", apply)

    def apply_engine_state(self, data: dict) -> None:
        self._state = data["state"]
        self._error = data.get("error", "")
        self.bufferStat.set(
            f"{data['block_size']} samples", f"{data['block_ms']:.1f} ms at {data['sample_rate'] / 1000:g} kHz"
        )
        if self._state != "running":
            self.micMeter.reset()
            self.cableMeter.reset()
            self.dspStat.set("-")
            self.roundtripStat.set("-")
            self.loadStat.set("-")
            self.loadBar.set_state(0.0)
        self._render_engine()

    def set_busy(self, busy: bool) -> None:
        """True while the audio path test owns the devices."""
        self._busy = busy
        self._render_engine()

    def update_status(self, data: dict) -> None:
        """~30 Hz telemetry snapshot from the bridge."""
        tag = {"MUTED": "Muted", "BYPASS": "Bypass"}.get(data["tag"], data["tag"])
        if tag != self._tag:
            self._tag = tag
            self._render_engine()
        if not self.isVisible():
            return
        self.micMeter.set_level(data["in_db"])
        self.cableMeter.set_level(data["out_db"])
        now = time.monotonic()
        if data["running"] and now - self._stats_at >= STATS_INTERVAL_S:
            # numbers that change every block are unreadable at 30 Hz and repainting them is not free
            self._stats_at = now
            self.dspStat.set(f"{data['dsp_ms']:.2f} ms", f"slowest {data['peak_dsp_ms']:.2f} ms")
            detail = f"two buffers + DSP + {data['driver_ms']:.0f} ms driver"
            fx_ms = data.get("fx_delay_ms", 0.0)
            if fx_ms >= 0.5:  # a pitched preset's shifter runs 10-16 ms behind: as much again as the buffers
                detail += f" + {fx_ms:.0f} ms pitch shift"
            ai_ms = data.get("ai_delay_ms", 0.0)
            if ai_ms > 0.0:  # the AI voice buffers ~0.25 s on top: say so instead of showing a preset's ~17 ms
                detail += f" + {ai_ms:.0f} ms AI voice"
            self.roundtripStat.set(f"~{data['roundtrip_ms']:.0f} ms" if ai_ms > 0.0 else f"~{data['roundtrip_ms']:.1f} ms", detail)
            load = data["load"]
            self.loadStat.set(f"{load * 100:.0f}%", f"{data['xruns']} dropouts")
            self.loadBar.set_state(load, "danger" if load >= 0.85 else ("warn" if load >= 0.6 else "ok"))

    # ------------------------------------------------------------------ rendering
    def _render_engine(self) -> None:
        state = self._state
        if state == "running":
            # (green says that the changed voice goes out: not while muted, and least of all in the bypass)
            self.statusPill.set_status(f"Live  ·  {self._tag}" if self._tag else "Live",
                                       "busy" if self._tag in ("Muted", "Bypass") else "ok")
        elif state == "starting":
            self.statusPill.set_status("Starting…", "busy")
        elif state == "error":
            self.statusPill.set_status("Couldn't start", "error", self._error)
        elif state == "waiting":  # the device stopped: the engine starts again by itself once it is back
            self.statusPill.set_status("Waiting for your device…", "busy")
        else:
            self.statusPill.set_status("Stopped", "idle")

        # a preset or mute change only re-words the pill; re-creating the button's icon is not free
        key = (state, self._busy)
        if key == self._button_key:
            return
        self._button_key = key
        if state == "running":
            self.engineButton.setText("Stop audio engine")
            self.engineButton.setIcon(FluentIcon.PAUSE)
        elif state == "starting":
            self.engineButton.setText("Starting…")
        else:
            self.engineButton.setText("Start audio engine")
            self.engineButton.setIcon(FluentIcon.PLAY)
        self.engineButton.setEnabled(state != "starting" and not self._busy)
