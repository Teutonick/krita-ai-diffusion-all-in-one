from __future__ import annotations

from math import hypot

from krita import Canvas, DockWidget, View

from ..document import KritaDocument
from ..image import Bounds, Image
from ..localization import translate as _
from ..model.model import DocumentModel
from ..model.properties import Binding
from ..model.root import root
from ..qt.core import QMetaObject, QPointF, QRectF, Qt, QTimer
from ..qt.gui import QMouseEvent, QPainter, QTransform, QWheelEvent
from ..qt.widgets import QCheckBox, QHBoxLayout, QToolButton, QVBoxLayout, QWidget


class LivePreviewSurface(QWidget):
    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setMinimumSize(160, 120)
        self.frame: tuple[Image, Bounds] | None = None
        self.manual: QTransform | None = None
        self.tracked: QTransform | None = None
        self.drag: QPointF | None = None

    @property
    def transform(self):
        if self.tracked is not None:
            return self.tracked
        if self.manual is not None:
            return self.manual
        if self.frame is None:
            return QTransform()
        _, bounds = self.frame
        scale = min(self.width() / max(1, bounds.width), self.height() / max(1, bounds.height))
        return QTransform(
            scale,
            0,
            0,
            scale,
            (self.width() - bounds.width * scale) / 2 - bounds.x * scale,
            (self.height() - bounds.height * scale) / 2 - bounds.y * scale,
        )

    def zoom(self, factor: float, anchor: QPointF):
        transform = self.transform
        scale = hypot(transform.m11(), transform.m12())
        factor = max(0.01, min(64.0, scale * factor)) / max(scale, 0.0001)
        self.manual = transform * QTransform(
            factor, 0, 0, factor, anchor.x() * (1 - factor), anchor.y() * (1 - factor)
        )
        self.update()

    def paintEvent(self, a0):
        painter = QPainter(self)
        if self.frame is None:
            painter.drawText(
                self.rect(), Qt.AlignmentFlag.AlignCenter, _("Start Live to see a preview")
            )
        else:
            image, bounds = self.frame
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.setTransform(self.transform)
            painter.drawImage(QRectF(*bounds), image._qimage)
        painter.end()

    def wheelEvent(self, a0: QWheelEvent | None):
        if a0 is not None and self.frame is not None and self.tracked is None:
            delta = a0.angleDelta().y() or a0.pixelDelta().y()
            self.zoom(1.2 ** (delta / 120), a0.position())
            a0.accept()
        else:
            super().wheelEvent(a0)

    def mousePressEvent(self, a0: QMouseEvent | None):
        if (
            a0 is not None
            and a0.button() == Qt.MouseButton.LeftButton
            and self.frame is not None
            and self.tracked is None
        ):
            self.drag = QPointF(a0.pos())
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            a0.accept()
        else:
            super().mousePressEvent(a0)

    def mouseMoveEvent(self, a0: QMouseEvent | None):
        if a0 is not None and self.drag is not None:
            position = QPointF(a0.pos())
            delta = position - self.drag
            self.manual = self.transform * QTransform.fromTranslate(delta.x(), delta.y())
            self.drag = position
            self.update()
            a0.accept()
        else:
            super().mouseMoveEvent(a0)

    def mouseReleaseEvent(self, a0: QMouseEvent | None):
        self.drag = None
        self.unsetCursor()
        super().mouseReleaseEvent(a0)


class LivePreviewDocker(DockWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(_("AI Live Preview"))
        panel = QWidget(self)
        self.surface = LivePreviewSurface(panel)
        self.follow = QCheckBox(_("Follow canvas"), panel)
        self._view: View | None = None
        self._native_document = None
        self._model: DocumentModel | None = None
        self._bindings: list[QMetaObject.Connection] = []
        self._sampling = False

        toolbar = QHBoxLayout()
        self._manual_buttons = [
            self._button(panel, "−", _("Zoom out"), lambda: self._zoom(1 / 1.2)),
            self._button(panel, "+", _("Zoom in"), lambda: self._zoom(1.2)),
            self._button(panel, _("Fit"), _("Fit preview"), self._fit),
        ]
        for button in self._manual_buttons:
            toolbar.addWidget(button)
        toolbar.addWidget(self.follow)
        toolbar.addStretch()
        layout = QVBoxLayout(panel)
        layout.addLayout(toolbar)
        layout.addWidget(self.surface, 1)
        self.setWidget(panel)

        self._poller = QTimer(self)
        self._poller.setInterval(50)
        self._poller.timeout.connect(self._sync_canvas)
        self.follow.toggled.connect(self._follow_changed)
        self.visibilityChanged.connect(self._visibility_changed)

    def _button(self, parent, label, tooltip, action):
        button = QToolButton(parent)
        button.setText(label)
        button.setToolTip(tooltip)
        button.clicked.connect(action)
        return button

    def canvasChanged(self, canvas: Canvas | None):
        self._set_model(None)
        self._native_document = None
        self._view = canvas.view() if canvas is not None else None
        self._visibility_changed(self.isVisible())

    def _visibility_changed(self, visible: bool):
        if visible and self._view is not None:
            self._poller.start()
        else:
            self._poller.stop()

    def _follow_changed(self, enabled: bool):
        self.surface.drag = None
        self.surface.unsetCursor()
        if not enabled:
            self.surface.tracked = None
        for button in self._manual_buttons:
            button.setEnabled(not enabled)
        self.surface.update()
        self._visibility_changed(self.isVisible())

    def _sync_canvas(self):
        view = self._view
        if view is None or self._sampling or not self.isVisible():
            return
        self._sampling = True
        try:
            native = view.document()
            if self._view is not view:
                return
            if self._model is None or native != self._native_document:
                document = KritaDocument.from_document(native)
                if self._view is not view:
                    return
                model = root.model_for_document(document)
                if self._view is not view:
                    return
                self._native_document = native
                self._set_model(model)
            if self.follow.isChecked() and self._model is not None:
                image_to_flake, valid = view.flakeToImageTransform().inverted()
                transform = image_to_flake * view.flakeToCanvasTransform() if valid else None
                if self._view is view and self.follow.isChecked():
                    tracked = (
                        transform if transform is not None and transform.isInvertible() else None
                    )
                    if tracked != self.surface.tracked:
                        self.surface.tracked = tracked
                        self.surface.update()
            elif self._model is not None:
                self._poller.stop()
        except RuntimeError:
            if self._view is view:
                self.canvasChanged(None)
        finally:
            self._sampling = False

    def _set_model(self, model: DocumentModel | None):
        Binding.disconnect_all(self._bindings)
        self._model = model
        self._bindings = []
        self.surface.manual = self.surface.tracked = None
        self.surface.drag = None
        self.surface.unsetCursor()
        if model is not None:
            self._bindings = [
                model.live.result_available.connect(self._update_frame),
                model.live_generation.preview_changed.connect(self._update_frame),
            ]
        self._update_frame()

    def _update_frame(self):
        model = self._model
        self.surface.frame = (
            (model.live_generation.preview or model.live.preview) if model else None
        )
        self.surface.update()

    def _zoom(self, factor: float):
        if self.surface.frame is not None:
            self.surface.zoom(factor, QPointF(self.surface.rect().center()))

    def _fit(self):
        self.surface.manual = None
        self.surface.update()
