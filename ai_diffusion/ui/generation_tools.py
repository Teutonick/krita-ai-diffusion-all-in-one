from __future__ import annotations

from ..backend.api import InpaintContext, InpaintMode, WorkflowKind
from ..image import Extent, Image
from ..localization import translate as _
from ..model.model import DocumentModel
from ..qt.core import QSize, Qt, pyqtSignal
from ..qt.gui import QCloseEvent, QColor, QImage, QPainter
from ..qt.widgets import (
    QComboBox,
    QDialog,
    QDockWidget,
    QFormLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)
from ..settings import settings
from ..util import client_logger as log


class ContextPreview(QDialog):
    def __init__(self, model: DocumentModel, parent: QWidget):
        super().__init__(parent)
        self.setWindowTitle(_("Context Preview"))
        self.model = model
        layout = QVBoxLayout(self)
        self.preview = QLabel(self)
        self.preview.setFixedSize(384, 288)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.preview)
        self.caption = QLabel(self)
        self.caption.setWordWrap(True)
        self.caption.setMaximumWidth(384)
        layout.addWidget(self.caption)
        form = QFormLayout()
        self.context = QComboBox(self)
        self.context.addItem(_("Keep current mode"), None)
        self.context.addItem(_("Automatic Context"), InpaintContext.automatic)
        self.context.addItem(_("Selection Bounds"), InpaintContext.mask_bounds)
        self.context.addItem(_("Entire Image"), InpaintContext.entire_image)
        if model.inpaint.mode is InpaintMode.custom:
            self.context.setCurrentIndex(max(0, self.context.findData(model.inpaint.context)))
        form.addRow(_("Custom inpaint context"), self.context)
        self.padding = self._percent(settings.selection_padding)
        self.feather = self._percent(settings.selection_feather)
        form.addRow(_("Selection Padding"), self.padding)
        form.addRow(_("Selection Feather"), self.feather)
        layout.addLayout(form)
        apply = QPushButton(_("Apply global selection settings and refresh"), self)
        apply.clicked.connect(self._apply)
        layout.addWidget(apply)
        self.refresh()

    def _percent(self, value: int):
        spin = QSpinBox(self)
        spin.setRange(0, 25)
        spin.setSuffix(" %")
        spin.setValue(value)
        return spin

    def _apply(self):
        if self.context.isEnabled() and isinstance(
            context := self.context.currentData(), InpaintContext
        ):
            self.model.inpaint.context = context
            self.model.inpaint.mode = InpaintMode.custom
        settings.selection_padding = self.padding.value()
        settings.selection_feather = self.feather.value()
        settings.save()
        self.refresh()

    def refresh(self):
        model = self.model
        self.preview.clear()
        try:
            pose = (
                model.pose_studio_available
                and model.pose_studio_enabled
                and bool(model.pose_studio_state)
            )
            context = model.generation_context(pose)
            kind, mask, bounds = context.kind, context.mask, context.bounds
            self.context.setEnabled(context.selection_bounds is not None and mask is not None)
            target = mask.bounds if mask else bounds
            self.caption.setText(
                _("Context")
                + f"  {bounds.width} × {bounds.height}   ·   "
                + _("Target")
                + f"  {target.width} × {target.height}"
            )
            if mask is None and kind is WorkflowKind.generate:
                self.preview.setText(_("Text to image — no canvas input"))
                return
            image = (
                model._get_edit_image(bounds)
                if model.is_editing
                else model._get_current_image(bounds)
            )
            pixmap = Image.scale_to_fit(image, Extent(384, 288)).to_pixmap()
            if mask:
                rect = target.relative_to(bounds)
                x, y = pixmap.width() / bounds.width, pixmap.height() / bounds.height
                size = QSize(max(1, round(rect.width * x)), max(1, round(rect.height * y)))
                overlay = QImage(size, QImage.Format.Format_ARGB32_Premultiplied)
                overlay.fill(QColor(255, 75, 38, 130))
                overlay.setAlphaChannel(mask.image.scaled(size))
                painter = QPainter(pixmap)
                painter.drawImage(round(rect.x * x), round(rect.y * y), overlay)
                painter.end()
                self.caption.setText(
                    self.caption.text()
                    + "\n"
                    + _("Orange shows the source mask before feathering.")
                )
            self.preview.setPixmap(pixmap)
        except Exception as e:
            log.exception("Context preview failed")
            self.caption.setText(str(e))


class HistoryDock(QDockWidget):
    closed = pyqtSignal()

    def closeEvent(self, event: QCloseEvent | None):
        super().closeEvent(event)
        self.closed.emit()
