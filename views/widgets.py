"""Reusable, theme-aware building blocks shared by the pages. Pure presentation: no engine, no business logic."""

from __future__ import annotations

import html
import re
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional

from PyQt6.QtCore import QEvent, QPoint, QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import (
    QColor,
    QContextMenuEvent,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QKeyEvent,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from qfluentwidgets import (
    Action,
    BodyLabel,
    CaptionLabel,
    CardWidget,
    ComboBox,
    DropDownPushButton,
    FluentIcon,
    GroupHeaderCardWidget,
    HeaderCardWidget,
    IconWidget,
    InfoBar,
    InfoBarIcon,
    InfoBarPosition,
    MenuAnimationType,
    PushButton,
    RoundMenu,
    ScrollArea,
    Slider,
    StrongBodyLabel,
    SubtitleLabel,
    SwitchButton,
    TitleLabel,
    TransparentToolButton,
    getFont,
    isDarkTheme,
    qconfig,
    themeColor,
)

import hotkeys
from styles import (
    CARD_PADDING,
    CARD_RADIUS,
    CONTENT_MAX_WIDTH,
    GAP,
    GAP_SM,
    PAGE_MARGIN,
    PageStyle,
    danger_color,
    stroke_color,
    success_color,
    text_primary,
    text_secondary,
    text_tertiary,
    track_color,
    warning_color,
)


# ======================================================================================================
# small helpers
# ======================================================================================================

def plain(label: QLabel) -> QLabel:
    """Shows its text as it is written. A Qt label takes text that looks like HTML for HTML, and names come from files and
    devices: a shared preset named '<img src=...>' put that picture into the window, wherever the picture was."""
    label.setTextFormat(Qt.TextFormat.PlainText)
    return label


def breakable(text: str) -> str:
    """Lets a very long word (a file name, a path) go on in the next line: a label cuts it off at its edge otherwise."""
    return re.sub(r"\S{24,}", lambda word: "\u200b".join(re.findall(r".{1,8}", word[0])), text)


def plain_tip(text: str) -> str:
    """The same for a tooltip, which has no such setting: what could be taken for HTML is made HTML that shows it as it is.
    (Qt.mightBeRichText would tell, but it does not exist when anything has used Qt before QtGui was imported.)"""
    return f"<qt>{html.escape(text)}</qt>" if "<" in text or "&lt;" in text else text


def muted(label: CaptionLabel) -> CaptionLabel:
    """Secondary text colour, light/dark aware."""
    label.setTextColor(QColor(96, 96, 96), QColor(206, 206, 206))
    return plain(label)


def icon_by_name(name: str, default=FluentIcon.MICROPHONE):
    """A FluentIcon looked up by member name (the bridge sends names, not UI objects)."""
    return getattr(FluentIcon, name, default)


def model_folder(path: str) -> str:
    """Where the voice-model picker opens: the folder of the model picked last, while it is still there. Otherwise ""
    lets Windows open the folder last used in this picker (an explicit folder, such as Documents, overrode that, and
    a player who keeps models elsewhere browsed there again every time)."""
    folder = Path(path).parent if path else None
    try:
        return str(folder) if folder is not None and str(folder) not in ("", ".") and folder.is_dir() else ""
    except OSError:
        return ""


def set_switch(switch: SwitchButton, checked: bool) -> None:
    """Moves a switch to ``checked`` without emitting checkedChanged."""
    if switch.isChecked() != checked:
        switch.blockSignals(True)
        switch.setChecked(checked)
        switch.blockSignals(False)


def tighten_group_card(card: GroupHeaderCardWidget) -> GroupHeaderCardWidget:
    """GroupHeaderCardWidget re-spaced to the 8 px grid with the same 8 px corners as every other card."""
    card.setBorderRadius(CARD_RADIUS)
    card.headerLayout.setContentsMargins(CARD_PADDING, 0, CARD_PADDING, 0)
    card.headerView.setFixedHeight(48)
    return card


class _ElideMixin:
    """One-line label text that ends in an ellipsis instead of forcing its card (and the page) wider. The full
    text stays in the tooltip. Mix in before the label class."""

    def _start_eliding(self, text: str) -> None:
        self._full = ""
        self._mode = Qt.TextElideMode.ElideRight
        plain(self)
        self.setText(text)

    def setElideMode(self, mode: Qt.TextElideMode) -> None:
        """ElideMiddle keeps the end of a file path (the file name) visible."""
        self._mode = mode
        self._elide()

    def fullText(self) -> str:
        return self._full

    def setText(self, text: str) -> None:
        self._full = text
        self._elide()
        self.updateGeometry()  # sizeHint follows the full text, not the elided one

    def _elide(self) -> None:
        metrics = QFontMetrics(self.font())
        shown = metrics.elidedText(self._full, self._mode, max(self.width() - 2, 24))
        if shown != self.text():
            QLabel.setText(self, shown)
        self.setToolTip(plain_tip(self._full) if shown != self._full else "")

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._elide()

    def sizeHint(self) -> QSize:
        return QSize(QFontMetrics(self.font()).horizontalAdvance(self._full) + 4, super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:
        return QSize(40, super().minimumSizeHint().height())


class ElidedCaption(_ElideMixin, CaptionLabel):
    def __init__(self, text: str = "", parent: Optional[QWidget] = None):
        CaptionLabel.__init__(self, parent)  # (the str overload re-enters __init__ with the wrong arguments in subclasses)
        self._start_eliding(text)


class ElidedStrongLabel(_ElideMixin, StrongBodyLabel):
    def __init__(self, text: str = "", parent: Optional[QWidget] = None):
        StrongBodyLabel.__init__(self, parent)
        self._start_eliding(text)


def tidy_group_row(group) -> None:
    """Row inside a GroupHeaderCardWidget: 16 px sides, 12 px top/bottom, 16 px icon gap, captions that elide."""
    group.hBoxLayout.setContentsMargins(CARD_PADDING, GAP, CARD_PADDING, GAP)
    group.hBoxLayout.setSpacing(CARD_PADDING)
    # swap the caption for one that cannot set the minimum width of the whole page
    caption = muted(ElidedCaption(group.contentLabel.text()))
    group.textLayout.replaceWidget(group.contentLabel, caption)
    group.contentLabel.hide()
    group.contentLabel.deleteLater()
    group.contentLabel = caption
    group.titleLabel.setMinimumWidth(80)


# ======================================================================================================
# cards
# ======================================================================================================

class Card(HeaderCardWidget):
    """HeaderCardWidget on the 8 px grid; add content to ``self.body`` (a vertical layout)."""

    def __init__(self, title: str, parent: Optional[QWidget] = None):
        super().__init__(parent)  # (the str overload re-enters __init__ with the wrong arguments in subclasses)
        self.setTitle(title)
        self.setBorderRadius(CARD_RADIUS)
        self.headerLayout.setContentsMargins(CARD_PADDING, 0, CARD_PADDING, 0)
        self.headerView.setFixedHeight(48)
        self.viewLayout.setContentsMargins(CARD_PADDING, CARD_PADDING, CARD_PADDING, CARD_PADDING)
        self.body = QVBoxLayout()
        self.body.setContentsMargins(0, 0, 0, 0)
        self.body.setSpacing(GAP)
        self.viewLayout.addLayout(self.body)


class GroupCard(GroupHeaderCardWidget):
    """GroupHeaderCardWidget (icon + title + caption + control rows) with Fluent 2 spacing."""

    def __init__(self, title: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setTitle(title)
        tighten_group_card(self)

    def add_row(self, icon, title: str, caption: str, widget: QWidget, stretch: int = 0):
        group = self.addGroup(icon, title, caption, widget, stretch)
        tidy_group_row(group)
        return group


# ======================================================================================================
# page scaffold
# ======================================================================================================

class PageBase(ScrollArea):
    """A scrolling page: title + caption header (with a slot for actions on the right) over a centred column."""

    def __init__(self, object_name: str, title: str, caption: str = "", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName(object_name)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.canvas = QWidget()
        self.canvas.setObjectName("pageContent")
        self.setWidget(self.canvas)

        outer = QHBoxLayout(self.canvas)
        outer.setContentsMargins(PAGE_MARGIN, 0, PAGE_MARGIN, 0)
        outer.setSpacing(0)
        self.column = QWidget(self.canvas)
        self.column.setMaximumWidth(CONTENT_MAX_WIDTH)
        outer.addStretch(1)
        outer.addWidget(self.column, 100)
        outer.addStretch(1)

        self.content = QVBoxLayout(self.column)
        self.content.setContentsMargins(0, GAP_SM, 0, PAGE_MARGIN)
        self.content.setSpacing(GAP)

        self.titleLabel = TitleLabel(title)
        self.captionLabel = muted(ElidedCaption(caption))
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.setContentsMargins(0, 0, 0, 0)
        titles.addWidget(self.titleLabel)
        titles.addWidget(self.captionLabel)

        self.actions = QHBoxLayout()
        self.actions.setSpacing(GAP)
        self.actions.setContentsMargins(0, 0, 0, 0)
        self._deferred: Dict[str, Callable[[], None]] = {}

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, GAP_SM)
        header.setSpacing(GAP)
        header.addLayout(titles, 1)
        header.addLayout(self.actions)
        self.content.addLayout(header)

        PageStyle.PAGE.apply(self)

    def add_section(self, text: str) -> StrongBodyLabel:
        label = StrongBodyLabel(text)
        label.setContentsMargins(2, GAP_SM, 0, 0)
        self.content.addWidget(label)
        return label

    def finish(self) -> None:
        """Call after the last widget has been added so spare height goes below the content, not between cards."""
        self.content.addStretch(1)

    # ---- state updates that nobody can see are postponed -------------------------------------------------
    def window_on_screen(self) -> bool:
        window = self.window()
        return window.isVisible() and not window.isMinimized()

    def update_when_shown(self, key: str, apply: Callable[[], None]) -> None:
        """
        Runs ``apply`` now when the window is on screen. While it is hidden to the tray or minimised (how the app is
        used in a match) there is nothing to see, so the work is kept, the newest per ``key``, and done when the
        window comes back. A preset hotkey then costs the GUI almost nothing.
        """
        if self.window_on_screen():
            self._deferred.pop(key, None)
            apply()
        else:
            self._deferred[key] = apply

    def flush_deferred(self) -> None:
        pending, self._deferred = self._deferred, {}
        for apply in pending.values():
            apply()


class ReflowGrid(QWidget):
    """Equal-width columns: as many as fit at ``min_item_width`` (at most ``max_columns``), re-flowed on resize."""

    def __init__(self, min_item_width: int, max_columns: int, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._min_w = min_item_width
        self._max_cols = max_columns
        self._items: List[QWidget] = []
        self._cols = 0
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(GAP)

    def add(self, widget: QWidget) -> None:
        widget.setParent(self)
        self._items.append(widget)
        self._place(force=True)

    def clear(self) -> None:
        while self._grid.count():
            self._grid.takeAt(0)
        for w in self._items:
            w.setParent(None)
            w.deleteLater()
        self._items.clear()
        self._cols = 0

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._place()

    def _place(self, force: bool = False) -> None:
        if not self._items:
            return
        width = self.width() if self.width() > 20 else 10_000
        cols = max(1, min(self._max_cols, len(self._items), (width + GAP) // (self._min_w + GAP)))
        if cols == self._cols and not force:
            return
        self._cols = cols
        while self._grid.count():
            self._grid.takeAt(0)
        for i, w in enumerate(self._items):
            self._grid.addWidget(w, i // cols, i % cols)
        for c in range(self._max_cols):
            self._grid.setColumnStretch(c, 1 if c < cols else 0)
        self.updateGeometry()


# ======================================================================================================
# notifications
# ======================================================================================================

class PlainInfoBar(InfoBar):
    """InfoBar for text with names in it (see ``plain``), which fits into its window."""

    LONGEST_LINE = 800  # px
    room = 0  # px for all of it, 0: the width of its parent

    def _adjustText(self) -> None:  # sets the text of both labels; called by the constructor, too
        plain(self.titleLabel)
        plain(self.contentLabel).setWordWrap(True)
        self.titleLabel.setText(self.title)
        self.contentLabel.setText(breakable(self.content))
        self._fit()

    def _fit(self) -> None:
        """As wide as its text, up to the room there is. (The library breaks the lines after a number of letters that goes
        by the window's width alone: next to a longer title their ends and the close button lay outside a small window,
        and the message could be neither read nor closed.)"""
        label, room = self.contentLabel, self.room or (self.parentWidget() or self).width()
        if not self.content:  # a title alone (the label is hidden, and has no height)
            self.adjustSize()
            return
        label.ensurePolished()
        width = min(label.fontMetrics().size(0, self.content).width() + 2, self.LONGEST_LINE)
        for _ in range(2):
            label.setMinimumSize(0, 0)  # (heightForWidth counts with, and gives, no less than that)
            label.setFixedSize(width, label.heightForWidth(width))
            self.textLayout.invalidate()  # (a layout in a layout keeps the size it had)
            self.adjustSize()
            width = max(width - max(self.width() - room, 0), 120)


class Toasts:
    """
    Transient InfoBars at the window's top-right, without the library's slide and fade animations. Those
    repaint a large part of the window for 200 ms per toast and measurably delay audio blocks while the
    engine is live, so a toast simply appears, stays and disappears.

    They keep clear of the navigation and of the page's header: "press Fit to my voice on the Voice page" lay over
    both the way to that page and the button, and "couldn't start" over the Start button.
    """

    TOP = 120     # below the title bar and the page's header
    MARGIN = 16
    MAX_VISIBLE = 4   # a burst of messages replaces the oldest instead of covering the window

    def __init__(self, window: QWidget, navigation: Optional[QWidget] = None):
        self._window, self._navigation = window, navigation
        self._bars: List[InfoBar] = []

    @staticmethod
    def reading_ms(title: str, text: str) -> int:
        """How long it takes to notice a message and to read it, at some 20 letters a second."""
        return 2000 + 50 * (len(title) + len(text))

    def show(self, level: str, title: str, text: str, duration_ms: int = 4000) -> None:
        icon = {
            "success": InfoBarIcon.SUCCESS,
            "error": InfoBarIcon.ERROR,
            "warning": InfoBarIcon.WARNING,
        }.get(level, InfoBarIcon.INFORMATION)
        # The same message again takes the place of the one on screen. A headset with a loose plug, or a button pressed
        # again, used to fill all four places with one message and push out the others, unread
        for bar in [b for b in self._bars if (b.icon, b.title, b.content) == (icon, title, text)]:
            self._drop(bar)
        while len(self._bars) >= self.MAX_VISIBLE:
            self._drop(self._bars[0])
        bar = PlainInfoBar(icon, title, text, Qt.Orientation.Horizontal, True, -1, InfoBarPosition.NONE, self._window)
        bar.setGraphicsEffect(None)  # InfoBar keeps an opacity effect attached, which forces offscreen rendering
        bar.closedSignal.connect(lambda b=bar: self._forget(b))
        self._bars.append(bar)
        bar.show()
        self.relayout()
        bar.raise_()
        # the expiry timer belongs to the toast, so it is gone with it: an ownerless singleShot can fire after the
        # toast (or the window) was deleted, and touching a deleted InfoBar raises inside Qt, which PyQt6 aborts on
        expiry = QTimer(bar)
        expiry.setSingleShot(True)
        expiry.timeout.connect(lambda b=bar: self._expire(b))
        expiry.start(duration_ms)
        bar.expiry = expiry

    def expire_within(self, duration_ms: int) -> None:
        """No toast stays longer than this from now on, or than it takes to read it."""
        for bar in self._bars:
            stay = max(duration_ms, self.reading_ms(bar.title, bar.content))
            if bar.expiry.remainingTime() > stay:
                bar.expiry.start(stay)

    def relayout(self) -> None:
        y, right = self.TOP, self._window.width() - self.MARGIN
        room = right - self.MARGIN - (self._navigation.width() if self._navigation is not None else 0)
        for bar in self._bars:
            if bar.room != room:
                bar.room = room
                bar._fit()
            bar.move(max(right - bar.width(), 0), y)
            y += bar.height() + GAP_SM

    def _drop(self, bar: InfoBar) -> None:
        bar.close()
        self._forget(bar)  # does nothing when closing it already removed it

    def _forget(self, bar: InfoBar) -> None:
        if bar in self._bars:
            self._bars.remove(bar)
            self.relayout()

    def _expire(self, bar: InfoBar) -> None:
        if bar in self._bars:
            bar.close()


# ======================================================================================================
# painted chips
# ======================================================================================================

class Chip(QWidget):
    """Small rounded label (hotkeys, EXPERIMENTAL). ``accent`` tints it with the theme colour."""

    def __init__(self, text: str, accent: bool = False, min_width: int = 0, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._accent = accent
        self._min_width = min_width
        self._font = getFont(12, QFont.Weight.DemiBold)
        self._text = ""
        self.setFixedHeight(22)
        self.setText(text)
        qconfig.themeChangedFinished.connect(self.update)

    def setText(self, text: str) -> None:
        self._text = text
        self.setFixedWidth(max(self._min_width, QFontMetrics(self._font).horizontalAdvance(text) + 16))
        self.update()

    def setAccent(self, accent: bool) -> None:
        if accent != self._accent:
            self._accent = accent
            self.update()

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        if self._accent:
            c = themeColor()
            fill = QColor(c.red(), c.green(), c.blue(), 46)
            stroke = QColor(c.red(), c.green(), c.blue(), 120)
            fg = c
        else:
            fill = QColor(255, 255, 255, 14) if isDarkTheme() else QColor(0, 0, 0, 10)
            stroke = stroke_color()
            fg = text_secondary()
        p.setBrush(fill)
        p.setPen(QPen(stroke, 1))
        p.drawRoundedRect(r, 6, 6)
        p.setPen(fg)
        p.setFont(self._font)
        p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._text)


class HotkeyEditor(QWidget):
    """
    The right-hand side of a hotkey row in Settings: whether Windows accepts the combination, the combination as a
    chip and a Change button. Change first asks the window to switch every hotkey off (a registered combination never
    reaches a window, it would run its action instead); when that is done ``listen()`` is called and the next
    combination is read here. Esc cancels, Backspace or Delete clears the hotkey ("Not set"). Clicking another control,
    switching windows, hiding the page or waiting ten seconds cancels as well, so hotkeys are never left switched off.
    """

    captureRequested = pyqtSignal(str)             # action id: please switch the hotkeys off
    combinationChosen = pyqtSignal(str, int, int)  # action id, modifier bits (hotkeys.MOD_*), virtual-key code
    cleared = pyqtSignal(str)
    cancelled = pyqtSignal(str)

    LISTEN_MS = 10000
    _MODIFIER_BITS = {
        Qt.Key.Key_Control: hotkeys.MOD_CONTROL,
        Qt.Key.Key_Alt: hotkeys.MOD_ALT,
        Qt.Key.Key_AltGr: hotkeys.MOD_CONTROL | hotkeys.MOD_ALT,
        Qt.Key.Key_Shift: hotkeys.MOD_SHIFT,
        Qt.Key.Key_Meta: hotkeys.MOD_WIN,
    }

    def __init__(self, action_id: str, label: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.action_id = action_id
        self._text = "Not set"
        self._waiting = False     # Change was pressed and the window has not said the hotkeys are off yet
        self._listening = False   # the next combination is read here
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(self.LISTEN_MS)
        self._timer.timeout.connect(self.cancel)

        self.status = CaptionLabel("")
        self.status.setFixedWidth(132)
        self.status.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.chip = Chip("Not set", min_width=128)
        self.button = PushButton("Change")
        self.button.setFixedWidth(88)
        self.button.setFocusPolicy(Qt.FocusPolicy.TabFocus)  # a click must not steal the focus the capture is about to use
        self.button.setAccessibleName(f"Change the hotkey for {label}")
        self.button.clicked.connect(self._button_clicked)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAccessibleName(f"{label} hotkey")

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(GAP_SM + 4)
        lay.addWidget(self.status)
        lay.addWidget(self.chip)
        lay.addWidget(self.button)

    # ---- state from the engine ----------------------------------------------------------------------------
    def set_state(self, text: str, bound: bool, registered: Optional[bool]) -> None:
        """``text`` is the combination ('Not set' when cleared); ``registered`` is whether Windows accepted it."""
        self._text = text
        if not self._listening:
            self.chip.setText(text)
        if not bound or registered is None:
            self.status.setText("")
            self.status.setToolTip("")
        elif registered:
            self.status.setText("Active")
            self.status.setTextColor(success_color(), success_color())
            self.status.setToolTip("")
        else:
            self.status.setText("In use by another app")
            self.status.setTextColor(danger_color(), danger_color())
            self.status.setToolTip(
                "Windows refused this shortcut because another program already uses it. "
                "That can be a second copy of V-COMMS: check the tray."
            )

    @property
    def active(self) -> bool:
        return self._waiting or self._listening

    # ---- capture --------------------------------------------------------------------------------------------
    def _button_clicked(self) -> None:
        if self.active:
            self.cancel()
            return
        self._waiting = True
        self.button.setText("Cancel")
        self._timer.start()
        self.captureRequested.emit(self.action_id)

    def listen(self) -> None:
        """Every hotkey is off: read the next combination."""
        if not self._waiting:
            return
        self._waiting, self._listening = False, True
        self.chip.setText("Press the new keys")
        self.chip.setAccent(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocus(Qt.FocusReason.OtherFocusReason)
        self._timer.start()

    def cancel(self) -> None:
        """Ends the capture without changing anything (and tells the window, which switches the hotkeys back on)."""
        if self.active:
            self._finish()
            self.cancelled.emit(self.action_id)

    def _finish(self) -> None:
        self._waiting = self._listening = False
        self._timer.stop()
        self.chip.setAccent(False)
        self.chip.setText(self._text)
        self.button.setText("Change")
        if self.hasFocus():
            self.button.setFocus(Qt.FocusReason.OtherFocusReason)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

    @staticmethod
    def _modifier_bits(modifiers) -> int:
        bits = 0
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            bits |= hotkeys.MOD_CONTROL
        if modifiers & Qt.KeyboardModifier.AltModifier:
            bits |= hotkeys.MOD_ALT
        if modifiers & Qt.KeyboardModifier.ShiftModifier:
            bits |= hotkeys.MOD_SHIFT
        if modifiers & Qt.KeyboardModifier.MetaModifier:
            bits |= hotkeys.MOD_WIN
        return bits

    def _preview(self, mods: int) -> None:
        held = hotkeys.mod_names(mods)
        self.chip.setText(" + ".join(held + ("…",)) if held else "Press the new keys")

    def event(self, e) -> bool:
        if self._listening and e.type() == QEvent.Type.ShortcutOverride:
            e.accept()  # the key is for the capture, not for a shortcut of the window
            return True
        if self._listening and e.type() == QEvent.Type.KeyPress:
            self.keyPressEvent(e)  # also Tab, which would otherwise move the focus away
            return True
        return super().event(e)

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if not self._listening:
            super().keyPressEvent(e)
            return
        e.accept()
        if e.isAutoRepeat():
            return
        mods = self._modifier_bits(e.modifiers())
        key = e.key()
        if key in self._MODIFIER_BITS:
            self._preview(mods | self._MODIFIER_BITS[key])
        elif key == Qt.Key.Key_Escape:
            self.cancel()
        elif key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete) and not (mods & hotkeys.MODIFIERS):
            self._finish()
            self.cleared.emit(self.action_id)
        else:
            self._finish()
            self.combinationChosen.emit(self.action_id, mods, int(e.nativeVirtualKey()))

    def keyReleaseEvent(self, e: QKeyEvent) -> None:
        if self._listening and e.key() in self._MODIFIER_BITS:
            held = self._modifier_bits(QGuiApplication.queryKeyboardModifiers())
            self._preview(held & ~self._MODIFIER_BITS[e.key()])
            e.accept()
        else:
            super().keyReleaseEvent(e)

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        if self._listening:
            self.cancel()

    def changeEvent(self, e) -> None:
        super().changeEvent(e)
        if e.type() == QEvent.Type.ActivationChange and self.active and not self.isActiveWindow():
            self.cancel()

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        self.cancel()


class StatusPill(QWidget):
    """Rounded status chip: coloured dot + text. kind: ok | idle | busy | error. A long text (it names the AI model) is
    cut in the middle where the page is narrow: at its full width it pushed Stop and Exit off the edge of the page."""

    MARGINS = 46

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._font = getFont(13, QFont.Weight.DemiBold)
        self._text = ""
        self._kind = "idle"
        self._tip = ""  # what there is to say about it
        self.setFixedHeight(32)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.set_status("Stopped", "idle")
        qconfig.themeChangedFinished.connect(self.update)

    def set_status(self, text: str, kind: str, tip: str = "") -> None:
        if (text, kind, tip) == (self._text, self._kind, self._tip):
            return
        self._text, self._kind, self._tip = text, kind, tip
        self.setAccessibleName(text)
        self.updateGeometry()
        self._fit()
        self.update()

    def sizeHint(self) -> QSize:
        return QSize(QFontMetrics(self._font).horizontalAdvance(self._text) + self.MARGINS, 32)

    def minimumSizeHint(self) -> QSize:
        return QSize(min(self.sizeHint().width(), 130), 32)

    def _fit(self) -> None:
        room = max(self.width() - self.MARGINS + 1, 0)
        self._shown = QFontMetrics(self._font).elidedText(self._text, Qt.TextElideMode.ElideMiddle, room)
        self.setToolTip(plain_tip(self._tip or self._text) if self._tip or self._shown != self._text else "")

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._fit()

    def _dot(self) -> QColor:
        return {
            "ok": success_color(),
            "busy": warning_color(),
            "error": danger_color(),
        }.get(self._kind, text_tertiary())

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        dot = self._dot()
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setBrush(QColor(dot.red(), dot.green(), dot.blue(), 38 if self._kind != "idle" else 20))
        p.setPen(QPen(stroke_color(), 1))
        p.drawRoundedRect(r, CARD_RADIUS, CARD_RADIUS)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(dot)
        p.drawEllipse(QPointF(18, self.height() / 2), 4.5, 4.5)
        p.setPen(text_primary())
        p.setFont(self._font)
        p.drawText(
            QRectF(30, 0, self.width() - 38, self.height()),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            self._shown,
        )


# ======================================================================================================
# meters
# ======================================================================================================

class MeterBar(QWidget):
    """Horizontal bar: track, fill, optional hold tick. Painted by hand; repaints only when something moved."""

    HEIGHT = 16

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setFixedHeight(self.HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._fraction = 0.0
        self._zone = "ok"
        self._hold: Optional[float] = None
        qconfig.themeChangedFinished.connect(self.update)

    def set_state(self, fraction: float, zone: str = "ok", hold: Optional[float] = None) -> None:
        fraction = min(max(fraction, 0.0), 1.0)
        if hold is not None:
            hold = min(max(hold, 0.0), 1.0)
        same_hold = (hold is None and self._hold is None) or (
            hold is not None and self._hold is not None and abs(hold - self._hold) < 0.004
        )
        if zone == self._zone and abs(fraction - self._fraction) < 0.004 and same_hold:
            return
        self._fraction, self._zone, self._hold = fraction, zone, hold
        self.update()

    def _fill(self) -> QColor:
        return {"warn": warning_color(), "danger": danger_color()}.get(self._zone, themeColor())

    def paintEvent(self, e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = min(CARD_RADIUS, r.height() / 2)

        track = QPainterPath()
        track.addRoundedRect(r, radius, radius)
        p.setPen(Qt.PenStyle.NoPen)
        p.fillPath(track, track_color())

        if self._fraction > 0.0:
            p.save()
            p.setClipPath(track)
            p.setBrush(self._fill())
            # left cap is clipped away; only the leading edge is rounded
            p.drawRoundedRect(
                QRectF(r.left() - radius, r.top(), r.width() * self._fraction + radius, r.height()), radius, radius
            )
            p.restore()

        if self._hold is not None and self._hold > 0.01:
            x = r.left() + r.width() * self._hold
            p.setBrush(text_primary())
            p.drawRoundedRect(QRectF(x - 1.5, r.top() + 3, 3, r.height() - 6), 1.5, 1.5)


class LevelMeter(QWidget):
    """Title + dBFS readout over a MeterBar. Fast attack, ~0.2 s release (same ballistics as before), 1.2 s peak hold."""

    FLOOR_DB = -65.0
    DECAY_PER_60HZ_TICK = 0.82
    HOLD_SECONDS = 1.2
    TEXT_INTERVAL = 0.12  # the bar moves every tick; the number is only readable ~8 times a second anyway

    def __init__(self, title: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.titleLabel = BodyLabel(title)
        self.valueLabel = muted(CaptionLabel("-80.0 dBFS"))
        self.valueLabel.setFixedWidth(84)
        self.valueLabel.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.bar = MeterBar()
        self._level = -80.0
        self._hold = -80.0
        self._hold_at = 0.0
        self._clock = time.perf_counter()
        self._text = ""
        self._text_at = 0.0

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.titleLabel)
        top.addStretch(1)
        top.addWidget(self.valueLabel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(GAP_SM - 2)
        lay.addLayout(top)
        lay.addWidget(self.bar)
        self._render()

    def set_level(self, db: float) -> None:
        now = time.perf_counter()
        dt = min(now - self._clock, 0.25)
        self._clock = now
        if db > self._level:
            self._level = db
        else:
            k = self.DECAY_PER_60HZ_TICK ** (dt * 60.0)
            self._level = self._level * k + db * (1.0 - k)
        if db >= self._hold:
            self._hold, self._hold_at = db, now
        elif now - self._hold_at > self.HOLD_SECONDS:
            self._hold = max(self._level, self._hold - 45.0 * dt)
        self._render()

    def reset(self) -> None:
        self._level = self._hold = -80.0
        self._render(force_text=True)

    def _render(self, force_text: bool = False) -> None:
        span = -self.FLOOR_DB
        fraction = (self._level - self.FLOOR_DB) / span
        hold = (self._hold - self.FLOOR_DB) / span if self._hold > self.FLOOR_DB + 3.0 else None
        zone = "danger" if self._level > -3.0 else ("warn" if self._level > -9.0 else "ok")
        self.bar.set_state(fraction, zone, hold)
        now = self._clock
        if force_text or now - self._text_at >= self.TEXT_INTERVAL:
            text = f"{max(self._level, -80.0):5.1f} dBFS"
            if text != self._text:
                self._text = text
                self._text_at = now
                self.valueLabel.setText(text)


class StatBlock(QWidget):
    """Caption over a large value with an optional detail line (latency numbers)."""

    def __init__(self, caption: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.captionLabel = muted(CaptionLabel(caption))
        self.valueLabel = SubtitleLabel("-")
        self.detailLabel = muted(CaptionLabel(""))
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        lay.addWidget(self.captionLabel)
        lay.addWidget(self.valueLabel)
        lay.addWidget(self.detailLabel)
        self._value = "-"
        self._detail = ""

    def set(self, value: str, detail: str = "") -> None:
        if value != self._value:
            self._value = value
            self.valueLabel.setText(value)
        if detail != self._detail:
            self._detail = detail
            self.detailLabel.setText(detail)


# ======================================================================================================
# controls
# ======================================================================================================

class PageSlider(Slider):
    """A slider that leaves the mouse wheel to its page. Scrolling the Voice page changed whatever slider came under the
    pointer (pitch by 3.6 semitones in one pass), the team heard it, and the page stood still meanwhile. The arrow keys
    still move it in small steps."""

    def __init__(self):
        super().__init__(Qt.Orientation.Horizontal)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)  # (WheelFocus took the focus while scrolling past)

    def wheelEvent(self, e) -> None:
        e.ignore()


class SliderRow(QWidget):
    """Title on the left, live value on the right, a Fluent slider underneath. Emits (name, real value)."""

    valueChanged = pyqtSignal(str, float)

    def __init__(
        self,
        name: str,
        title: str,
        minimum: float,
        maximum: float,
        scale: float,
        unit: str,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.name, self.scale, self.unit = name, scale, unit
        self._signed = minimum < 0.0 < maximum
        self._silent = False

        self.titleLabel = BodyLabel(title)
        self.valueLabel = muted(CaptionLabel("0"))
        self.valueLabel.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.valueLabel.setMinimumWidth(80)
        self.slider = PageSlider()
        self.slider.setRange(int(round(minimum * scale)), int(round(maximum * scale)))
        self.slider.setAccessibleName(title)
        self.slider.valueChanged.connect(self._on_slider)

        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.titleLabel)
        top.addStretch(1)
        top.addWidget(self.valueLabel)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(GAP_SM - 2)
        lay.addLayout(top)
        lay.addWidget(self.slider)

    def _format(self, value: float) -> str:
        if self.unit == "%":
            return f"{int(round(value * 100))}%"
        if self.scale == 1.0:
            return f"{int(round(value))} {self.unit}"
        return f"{value:+.1f} {self.unit}" if self._signed else f"{value:.1f} {self.unit}"

    def differs(self, value: float) -> bool:
        return self.slider.value() != int(round(value * self.scale)) or self.valueLabel.text() != self._format(value)

    def set_value(self, value: float) -> None:
        """Moves the slider to a value the engine reported (does not emit). Nothing is touched when it already shows it."""
        if not self.differs(value):
            return
        self._silent = True
        try:
            self.slider.setValue(int(round(value * self.scale)))
        finally:
            self._silent = False
        self.valueLabel.setText(self._format(value))

    def _on_slider(self, raw: int) -> None:
        value = raw / self.scale
        self.valueLabel.setText(self._format(value))
        if not self._silent:
            self.valueChanged.emit(self.name, value)


class ElidedComboBox(ComboBox):
    """ComboBox that elides a long device name in the middle ("... [Windows WASAPI]" stays visible)."""

    def __init__(self, width: int = 360, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._full = ""
        self.setFixedWidth(width)

    def setText(self, text: str) -> None:  # ComboBoxBase calls this whenever the current item changes
        self._full = text
        self._elide()

    def _elide(self) -> None:
        metrics = QFontMetrics(self.font())
        shown = metrics.elidedText(self._full, Qt.TextElideMode.ElideMiddle, max(self.width() - 52, 40))
        QPushButton.setText(self, shown)
        self.setToolTip(plain_tip(self._full) if shown != self._full else "")

    def full_text(self) -> str:
        return self._full

    def set_entries(self, entries) -> None:
        """The entries from now on, [(data, text), ...]. An open list of others is closed: a click in it picks by the place
        in the list, where another device is now (one was plugged in, or came back, while the player was choosing)."""
        if [tuple(e) for e in entries] != [(item.userData, item.text) for item in self.items]:
            self._closeComboMenu()
            self.clear()
            for data, text in entries:
                self.addItem(text, userData=data)

    def show_unlisted(self, text: str) -> None:
        """Shows a text that is none of the entries: none is selected, so that each of them can be picked."""
        self._currentIndex = -1
        self.setText(text)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._elide()

    def sizeHint(self) -> QSize:
        return QSize(self.width(), 33)


class QuietDropDownButton(DropDownPushButton):
    """DropDownPushButton whose menu simply appears: the stock slide-down animation repaints while audio may be live."""

    def _showMenu(self) -> None:
        menu = self.menu()
        if not menu:
            return
        menu.view.setMinimumWidth(self.width())
        menu.view.adjustSize()
        menu.adjustSize()
        x = -menu.width() // 2 + menu.layout().contentsMargins().left() + self.width() // 2
        menu.exec(self.mapToGlobal(QPoint(x, self.height())), aniType=MenuAnimationType.NONE)


# ======================================================================================================
# preset tile
# ======================================================================================================

class PresetTile(CardWidget):
    """
    Clickable voice-preset card: hotkey chip, name, character tag, one-line description, 'active' check. A custom
    (player-made) tile shows a 'Custom' chip instead of a hotkey and a "..." button with Rename, Export and Delete.
    """

    chosen = pyqtSignal(str)
    renameRequested = pyqtSignal(str)
    exportRequested = pyqtSignal(str)
    deleteRequested = pyqtSignal(str)
    _selected = False

    TOP_ROW = 24          # tiles in one row line up whether or not they carry the "..." button
    MORE_SIZE = 24

    def __init__(
        self,
        key: str,
        title: str,
        tag: str,
        hotkey: str,
        blurb: str,
        icon,
        custom: bool = False,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.key = key
        self.custom = custom
        self._title = title
        self._menu: Optional[RoundMenu] = None
        self.setBorderRadius(CARD_RADIUS)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumHeight(152)
        self.setAccessibleName(f"{title}, custom voice preset" if custom else f"{title} voice preset, {hotkey}")

        self.keyChip = Chip(hotkey, accent=custom)
        self.keyChip.setVisible(bool(hotkey))
        self.iconWidget = IconWidget(icon)
        self.iconWidget.setFixedSize(20, 20)
        self.titleLabel = ElidedStrongLabel(title)
        self.tagLabel = muted(ElidedCaption(tag))
        self.blurbLabel = muted(CaptionLabel(blurb))
        self.blurbLabel.setWordWrap(True)

        top_host = QWidget()
        top_host.setFixedHeight(self.TOP_ROW)
        top = QHBoxLayout(top_host)
        top.setContentsMargins(0, 0, 0, 0)
        top.addWidget(self.keyChip)
        top.addStretch(1)
        self.moreButton: Optional[TransparentToolButton] = None
        if custom:
            self.moreButton = TransparentToolButton(FluentIcon.MORE, self)
            self.moreButton.setFixedSize(self.MORE_SIZE, self.MORE_SIZE)
            self.moreButton.setToolTip("Rename, export or delete")
            self.moreButton.setAccessibleName(f"{title} options")
            self.moreButton.clicked.connect(self._open_menu_at_button)
            top.addWidget(self.moreButton)
        names = QVBoxLayout()
        names.setContentsMargins(0, 0, 0, 0)
        names.setSpacing(0)
        names.addWidget(self.titleLabel)
        names.addWidget(self.tagLabel)
        identity = QHBoxLayout()
        identity.setContentsMargins(0, 0, 0, 0)
        identity.setSpacing(GAP)
        identity.addWidget(self.iconWidget, 0, Qt.AlignmentFlag.AlignTop)
        identity.addLayout(names, 1)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(CARD_PADDING, GAP, CARD_PADDING, GAP)
        lay.setSpacing(GAP_SM)
        lay.addWidget(top_host)
        lay.addLayout(identity)
        lay.addWidget(self.blurbLabel)
        lay.addStretch(1)

        self.clicked.connect(self._emit)
        self.set_hotkey(hotkey)

    # ------------------------------------------------------------------ the "..." menu of a custom tile
    def _build_menu(self) -> RoundMenu:
        if self._menu is None:
            menu = RoundMenu(parent=self)
            menu.addAction(Action(FluentIcon.EDIT, "Rename…", triggered=lambda: self.renameRequested.emit(self.key)))
            menu.addAction(Action(FluentIcon.SHARE, "Export…", triggered=lambda: self.exportRequested.emit(self.key)))
            menu.addSeparator()
            menu.addAction(Action(FluentIcon.DELETE, "Delete…", triggered=lambda: self.deleteRequested.emit(self.key)))
            self._menu = menu
        return self._menu

    def _open_menu(self, global_pos: QPoint) -> None:
        # no slide animation: it would repaint while the audio engine may be live
        self._build_menu().exec(global_pos, aniType=MenuAnimationType.NONE)

    def _open_menu_at_button(self) -> None:
        button = self.moreButton
        self._open_menu(button.mapToGlobal(QPoint(0, button.height() + 2)))

    def contextMenuEvent(self, e: QContextMenuEvent) -> None:
        if self.custom:
            self._open_menu(e.globalPos())
            e.accept()
        else:
            super().contextMenuEvent(e)

    def _emit(self) -> None:
        self.chosen.emit(self.key)

    def set_hotkey(self, text: str) -> None:
        """The chip on a built-in tile shows the hotkey set in Settings ('No hotkey' once it is cleared)."""
        if self.custom:
            return
        self.keyChip.setText(text)
        self.keyChip.setVisible(bool(text))
        self.setAccessibleName(f"{self._title} voice preset" + (f", {text}" if text else ""))
        if not text:
            self.setToolTip("")
        elif text == "No hotkey":
            self.setToolTip("No hotkey is set for this voice. Choose one in Settings > Global hotkeys.")
        else:
            self.setToolTip(f"Hotkey: {text}. You can change it in Settings > Global hotkeys.")

    def set_selected(self, selected: bool) -> None:
        if selected == self._selected:
            return
        self._selected = selected
        # no fade: a preset can change in the middle of a match, and every animation frame is Python painting
        self.backgroundColorAni.stop()
        if self.isPressed:
            color = self._pressedBackgroundColor()
        elif self.isHover:
            color = self._hoverBackgroundColor()
        else:
            color = self._normalBackgroundColor()
        self.setBackgroundColor(color)
        self.update()

    # selected tiles get an accent wash on top of the normal card fill
    def _wash(self, alpha: int) -> QColor:
        c = themeColor()
        return QColor(c.red(), c.green(), c.blue(), alpha)

    def _normalBackgroundColor(self) -> QColor:
        return self._wash(34) if self._selected else super()._normalBackgroundColor()

    def _hoverBackgroundColor(self) -> QColor:
        return self._wash(46) if self._selected else super()._hoverBackgroundColor()

    def _pressedBackgroundColor(self) -> QColor:
        return self._wash(26) if self._selected else super()._pressedBackgroundColor()

    def keyPressEvent(self, e: QKeyEvent) -> None:
        if e.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self._emit()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        accent = themeColor()
        if self._selected:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(accent, 2))
            p.drawRoundedRect(r.adjusted(0.5, 0.5, -0.5, -0.5), CARD_RADIUS, CARD_RADIUS)
            # check badge, top right (left of the "..." button on a custom tile)
            shift = self.MORE_SIZE + GAP_SM if self.custom else 0
            c = QPointF(self.width() - CARD_PADDING - 10 - shift, GAP + self.TOP_ROW / 2)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(accent)
            p.drawEllipse(c, 10, 10)
            p.setPen(QPen(QColor(255, 255, 255) if accent.lightness() < 170 else QColor(0, 0, 0), 2,
                          Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin))
            tick = QPainterPath()
            tick.moveTo(c.x() - 4.5, c.y() + 0.5)
            tick.lineTo(c.x() - 1.2, c.y() + 3.6)
            tick.lineTo(c.x() + 4.6, c.y() - 3.2)
            p.drawPath(tick)
        if self.hasFocus() and not self._selected:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(text_primary(), 1.5))
            p.drawRoundedRect(r.adjusted(1, 1, -1, -1), CARD_RADIUS, CARD_RADIUS)
