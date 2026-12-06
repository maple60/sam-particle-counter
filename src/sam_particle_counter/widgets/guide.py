"""A small box over the window that says what to do next.

The same box as in understory-cover. Its texts are the
``guide.*`` entries of :mod:`..i18n`, and :mod:`.navigation` chooses which
one to show from the state of the layers; this module only shows the box
and lets it be dragged.
"""

from __future__ import annotations

from qtpy.QtCore import QEvent, QPoint, Qt, Signal
from qtpy.QtWidgets import QFrame, QHBoxLayout, QLabel, QToolButton, QVBoxLayout, QWidget

from ..i18n import tr

WIDTH = 280


class GuideBox(QWidget):
    """The guide, laid over the window; it can be dragged anywhere on it."""

    dismissed = Signal()

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self._host = parent
        self._drag_offset: QPoint | None = None
        self._positioned = False

        self.frame = QFrame(self)
        self.frame.setObjectName("sam_particle_counter_guide")
        self.frame.setStyleSheet(
            "QFrame#sam_particle_counter_guide {background: #fffde4;"
            " border: 1px solid #a8a58b; border-radius: 10px;}"
            "QFrame#sam_particle_counter_guide QLabel {color: #252525; background: transparent;}"
            "QFrame#sam_particle_counter_guide QToolButton {color: #555;"
            " background: transparent; border: none;}"
        )
        self.frame.setCursor(Qt.CursorShape.OpenHandCursor)
        self.frame.setToolTip(tr("guide.drag"))

        self.title = QLabel(tr("guide.title"))
        font = self.title.font()
        font.setBold(True)
        self.title.setFont(font)
        self.close_button = QToolButton()
        self.close_button.setText("×")
        self.close_button.setFixedSize(16, 16)
        self.close_button.setToolTip(tr("guide.hide"))
        self.close_button.clicked.connect(self.dismissed.emit)

        self.message = QLabel(tr("guide.open_image"))
        self.message.setWordWrap(True)
        self.message.setTextFormat(Qt.TextFormat.PlainText)
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        header = QHBoxLayout()
        header.addWidget(self.title, 1)
        header.addWidget(self.close_button, alignment=Qt.AlignmentFlag.AlignTop)
        frame_layout = QVBoxLayout(self.frame)
        frame_layout.setContentsMargins(12, 8, 10, 10)
        frame_layout.addLayout(header)
        frame_layout.addWidget(self.message)
        frame_layout.addStretch(1)  # any spare height goes below the text

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.frame)
        self.setFixedWidth(WIDTH)

        # Dragging works on the text too (not on the close button).
        for widget in (self.frame, self.title, self.message):
            widget.installEventFilter(self)
        self.hide()

    # --- Showing ----------------------------------------------------------------

    def show_on(self, host: QWidget, avoid: QWidget | None = None) -> None:
        """Show the box over ``host``, the window the panel is in (a floating panel too).

        At first it goes next to the top of ``avoid`` (the panel), over the image.
        """
        if host is not self._host:
            self._host.removeEventFilter(self)
            self.setParent(host)
            self._host = host
            self._positioned = False
        host.installEventFilter(self)
        self._fit_text()
        if not self._positioned:
            self.move(self._initial_position(host, avoid))
            self._positioned = True
        self._clamp_position()
        self.show()
        self.raise_()

    def _initial_position(self, host: QWidget, avoid: QWidget | None) -> QPoint:
        """The top corner of the image next to the panel: on the panel's left if it is on
        the right of the window, else on its right. Not at the bottom, where napari
        shows its messages."""
        x, y = host.width() - self.width() - 24, 48
        if avoid is not None and avoid is not host and avoid.isVisible():
            corner = avoid.mapTo(host, QPoint(0, 0))
            y = corner.y() + 8
            if corner.x() > host.width() / 2:
                x = corner.x() - self.width() - 24
            else:
                x = corner.x() + avoid.width() + 24
        return QPoint(x, y)

    def set_message(self, text: str) -> None:
        """Change the text (only if it changed; the box stays where it is)."""
        if self.message.text() == text:
            return
        self.message.setText(text)
        self._fit_text()
        self._clamp_position()

    def _fit_text(self) -> None:
        """Make the box as tall as its text (the width is fixed).

        adjustSize underestimates the height of wrapped text and cuts off the
        last lines, so the height for the current width is used.
        """
        self.ensurePolished()
        self.frame.layout().activate()
        self.layout().activate()
        height = self.heightForWidth(self.width())
        self.resize(self.width(), max(height, self.sizeHint().height()))

    def _clamp_position(self) -> None:
        host = self.parentWidget()
        if host is None:
            return
        self.move(
            max(0, min(self.x(), host.width() - self.width())),
            max(0, min(self.y(), host.height() - self.height())),
        )

    # --- Dragging -----------------------------------------------------------------

    def eventFilter(self, watched, event):
        # Qt can send events while the box is being deleted; hence getattr.
        if watched is getattr(self, "_host", None) and event.type() == QEvent.Type.Resize:
            self._clamp_position()
        elif watched in (
            getattr(self, "frame", None),
            getattr(self, "title", None),
            getattr(self, "message", None),
        ):
            kind = event.type()
            if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                self._drag_offset = event.globalPosition().toPoint() - self.mapToGlobal(QPoint())
                self.frame.setCursor(Qt.CursorShape.ClosedHandCursor)
                self.raise_()
                return True
            if kind == QEvent.Type.MouseMove and self._drag_offset is not None:
                target = event.globalPosition().toPoint() - self._drag_offset
                self.move(self.parentWidget().mapFromGlobal(target))
                self._clamp_position()
                return True
            if (
                kind == QEvent.Type.MouseButtonRelease
                and event.button() == Qt.MouseButton.LeftButton
            ):
                self._drag_offset = None
                self.frame.setCursor(Qt.CursorShape.OpenHandCursor)
                return True
        return super().eventFilter(watched, event)
