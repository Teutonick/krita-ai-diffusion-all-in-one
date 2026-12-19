from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pytest

from ai_diffusion.backend import workflow
from ai_diffusion.backend.api import ConditioningInput, WorkflowKind
from ai_diffusion.backend.client import CheckpointInfo, ClientEvent, ClientMessage, ClientModels
from ai_diffusion.backend.comfy_client import ComfyClient, _find_upscalers, _find_vae_models
from ai_diffusion.backend.resources import Arch, ResourceKind, UpscalerName, resource_id
from ai_diffusion.files import FileCollection, FileFormat, FileLibrary
from ai_diffusion.image import Bounds, Extent, Image, Mask
from ai_diffusion.model.jobs import JobKind, JobParams, JobQueue, JobState
from ai_diffusion.model.model import DocumentModel, GenerationContext, get_selection_modifiers
from ai_diffusion.qt.widgets import QApplication, QWidget
from ai_diffusion.settings import PerformanceSettings
from ai_diffusion.style import Style
from ai_diffusion.ui.generation_tools import ContextPreview


@pytest.mark.parametrize("editing", [False, True])
@pytest.mark.parametrize("turbo", [False, True])
def test_qwen21_graph(editing, turbo):
    arch = Arch.qwen2
    filename = "qwen-2-1-turbo.json" if turbo else "qwen-2-1.json"
    style = Style.load(Path(__file__).parents[1] / "ai_diffusion/styles" / filename)
    assert style is not None
    checkpoint = style.checkpoints[0]
    assert Arch.from_string("qwen-image21", filename=checkpoint) is arch
    models = ClientModels()
    models.checkpoints[checkpoint] = CheckpointInfo(checkpoint, arch, FileFormat.diffusion)
    models.resources = {
        resource_id(ResourceKind.text_encoder, arch, "qwen_3vl_8b"): "qwen3vl_8b_bf16.safetensors",
        resource_id(ResourceKind.vae, arch, "default"): "qwen_image_2.1_vae.safetensors",
    }
    canvas = Extent(1008, 832)
    work = workflow.prepare(
        WorkflowKind.refine if editing else WorkflowKind.generate,
        Image.create(canvas, fill=255) if editing else canvas,
        ConditioningInput("blue sky", edit_reference=editing),
        style,
        123,
        models,
        FileLibrary(FileCollection(), FileCollection()),
        PerformanceSettings(),
    )
    assert work.extent.initial.width % 32 == 0
    graph = workflow.create(work, models)
    nodes = {node["class_type"]: node["inputs"] for node in graph.root.values()}
    assert nodes["CLIPLoader"]["type"] == "qwen_image"
    encode = nodes["TextEncodeQwenImage21"]
    assert encode["prompt"] == "blue sky"
    assert encode["vae"]
    assert ("images.image_1" in encode) == editing
    assert ("ETN_ApplyMaskToImage" in nodes) == editing
    assert ("ManualSigmas" in nodes) == turbo
    if turbo:
        assert len(nodes["ManualSigmas"]["sigmas"].split(",")) == 9


def test_plksr_fallback():
    names = UpscalerName
    legacy = [names.default.value, names.fast_2x.value, names.fast_3x.value]

    def key(name):
        return resource_id(ResourceKind.upscaler, Arch.all, name)

    assert _find_upscalers(legacy)[key(names.default)] == names.default.value
    models = _find_upscalers(legacy + [names.plksr_4x.value, names.plksr_2x.value])
    assert models[key(names.default)] == names.plksr_4x.value
    assert models[key(names.fast_2x)] == names.plksr_2x.value
    assert models[key(names.fast_3x)] == names.fast_3x.value


def test_context_preview():
    if not isinstance(QApplication.instance(), QApplication):
        pytest.skip("Requires QApplication")
    parent = QWidget()
    model = Mock()
    model.jobs = JobQueue()
    bounds = Bounds(0, 0, 128, 128)
    model.is_editing = False
    model._get_current_image.return_value = Image.create(bounds.extent, fill=0xFF000000)
    model.generation_context.return_value = GenerationContext(
        WorkflowKind.generate,
        1.0,
        get_selection_modifiers(Arch.qwen2, workflow.InpaintMode.fill, 1),
        False,
        Mask.rectangle(Bounds(12, 12, 40, 40), bounds),
        bounds,
        bounds,
        None,
        None,
    )
    dialog = ContextPreview(model, parent)
    assert dialog.preview.pixmap() is not None
    assert "128" in dialog.caption.text()


async def test_cancel_only_requested_job(monkeypatch):
    client = ComfyClient(ComfyClient.default_url)
    post = AsyncMock(return_value={"cancelled": True})
    monkeypatch.setattr(client, "_post", post)
    client._active_job = Mock(id="running")
    client._waiting_job.set(Mock(id="waiting"))
    await client.cancel_job("waiting")
    post.assert_awaited_once_with("api/jobs/waiting/cancel", {})
    assert client._active_job.id == "running"
    assert client._waiting_job.peek() is None


def test_qwen_vae_isolation():
    name = "qwen_image_2.1_vae.safetensors"
    found = _find_vae_models([name])
    assert found[resource_id(ResourceKind.vae, Arch.qwen2, "default")] == name
    for arch in [Arch.qwen, Arch.qwen_e, Arch.qwen_l, Arch.krea2, Arch.anima]:
        assert found[resource_id(ResourceKind.vae, arch, "default")] is None


def test_cancel_waiting_preserves_current_progress():
    model = Mock()
    model.jobs = JobQueue()
    model.progress = 0.6
    params = JobParams(Bounds(0, 0, 16, 16), "batch")
    running = model.jobs.add(JobKind.diffusion, params)
    running.id = "running"
    model.jobs.notify_started(running)
    waiting = model.jobs.add(JobKind.diffusion, params)
    waiting.id = "waiting"
    model.jobs.notify_started(waiting, executing=False)
    waiting.cancel_requested = True
    model._preview_job_id = running.id
    DocumentModel.handle_message(model, ClientMessage(ClientEvent.interrupted, waiting.id))
    assert running.state is JobState.executing
    assert model.jobs.find(waiting.id) is None
    assert model.progress == 0.6
    assert model._preview_job_id == running.id
