import asyncio
from types import SimpleNamespace

import pytest
from krita import Canvas, Krita, View

from ai_diffusion.image import Bounds, Extent, Image
from ai_diffusion.model.jobs import JobParams
from ai_diffusion.model.root import root
from ai_diffusion.qt.core import QCoreApplication, QEvent, QPointF
from ai_diffusion.qt.gui import QTransform
from ai_diffusion.qt.widgets import QApplication, QMainWindow
from ai_diffusion.settings import settings
from ai_diffusion.ui.generation import GenerationWidget
from ai_diffusion.ui.live import LiveWidget
from ai_diffusion.ui.live_preview import LivePreviewDocker
from ai_diffusion.ui.wangp_movie import MoviePreview

from .conftest import qtapp


def test_generation_and_movie_widgets_initialize(monkeypatch):
    if not isinstance(QApplication.instance(), QApplication):
        pytest.skip("Requires QApplication")

    monkeypatch.setattr(settings, "auto_update", False)
    root.init()
    generation = GenerationWidget()
    window = QMainWindow()
    native = SimpleNamespace(qwindow=lambda: window)
    monkeypatch.setattr(Krita.instance(), "activeWindow", lambda: native, raising=False)
    generation.history_search.setText("fox")
    generation.detach.click()
    dock = generation.history_dock
    assert dock is not None and dock.widget() is generation.history_panel
    dock.close()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    assert generation.history_panel.parent() is generation
    assert generation.history_search.text() == "fox"
    movie = MoviePreview(generation)
    movie._select()
    movie.stop()
    generation.close()
    generation.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)


@qtapp
async def test_live_preview_follows_its_canvas_and_keeps_live_controls(monkeypatch):
    if not isinstance(QApplication.instance(), QApplication):
        pytest.skip("Requires QApplication")

    monkeypatch.setattr(settings, "auto_update", False)
    root.init()
    app = Krita.instance()
    first = app.openDocument("first.kra")
    second = app.openDocument("second.kra")
    first_view, second_view = View(), View()
    first_canvas, second_canvas = Canvas(), Canvas()
    monkeypatch.setattr(first_canvas, "view", lambda: first_view)
    monkeypatch.setattr(second_canvas, "view", lambda: second_view)
    for view, doc in ((first_view, first), (second_view, second)):
        monkeypatch.setattr(view, "document", lambda doc=doc: doc, raising=False)
        monkeypatch.setattr(view, "flakeToImageTransform", QTransform, raising=False)
        monkeypatch.setattr(
            view, "flakeToCanvasTransform", lambda: QTransform(2, 0, 0, 2, 17, 23), raising=False
        )

    dock = LivePreviewDocker()
    dock.show()
    try:
        dock.canvasChanged(first_canvas)
        dock._sync_canvas()
        model = dock._model
        assert model is not None
        assert model.name == "first"
        assert not model.live.is_active and not model.live_generation.is_active

        live_controls = LiveWidget()
        live_controls.model = model
        live_controls.active_button.click()
        assert model.live.is_active
        live_controls.active_button.click()
        assert not model.live.is_active
        monkeypatch.setattr(model.live, "_start_recording", lambda: True)
        live_controls.record_button.click()
        assert model.live.is_recording
        live_controls.record_button.click()
        assert not model.live.is_recording
        live_controls.close()
        live_controls.deleteLater()
        await asyncio.sleep(0)

        image = Image.create(Extent(128, 128))
        bounds = Bounds(10, 20, 128, 128)
        model.live.set_result(image, JobParams(bounds, "Live"))
        assert dock.surface.frame == model.live.preview
        anchor = QPointF(55, 60)
        original_pixel = dock.surface.transform.inverted()[0].map(anchor)
        dock.surface.zoom(1.2, anchor)
        new_pixel = dock.surface.transform.inverted()[0].map(anchor)
        assert (new_pixel - original_pixel).manhattanLength() < 1e-6
        dock._fit()
        assert dock.surface.manual is None

        dock.follow.setChecked(True)
        dock._sync_canvas()
        assert dock.surface.transform.map(QPointF(10, 20)) == QPointF(37, 63)
        assert not dock.surface.grab().isNull()
        model.live_generation.preview = image, bounds
        model.live_generation.preview_changed.emit()
        assert dock.surface.frame == (image, bounds)
        model.live_generation.suspend()
        assert dock.surface.frame == model.live.preview

        dock.canvasChanged(second_canvas)
        dock._sync_canvas()
        assert dock._model is not model
        model.live.result_available.emit(image)
        assert dock.surface.frame is None
        dock.canvasChanged(None)
        assert dock._model is None and not dock._poller.isActive()
    finally:
        dock.close()
        dock.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
