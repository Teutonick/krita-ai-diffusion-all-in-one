import json
from pathlib import Path

import pytest

from ai_diffusion.backend import civitai, pov, workflow
from ai_diffusion.backend.api import (
    CheckpointInput,
    ConditioningInput,
    ImageInput,
    LoraInput,
    SamplingInput,
    WorkflowInput,
    WorkflowKind,
)
from ai_diffusion.backend.client import CheckpointInfo, ClientModels
from ai_diffusion.backend.comfy_workflow import ComfyObjectInfo
from ai_diffusion.backend.resources import Arch, ResourceKind, resource_id
from ai_diffusion.files import FileCollection, FileFormat, FileLibrary
from ai_diffusion.image import Extent, Image
from ai_diffusion.settings import PerformanceSettings, settings
from ai_diffusion.style import Style


@pytest.mark.parametrize("editing", [False, True])
@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("with_turbotime", [False, True])
def test_ideogram46_graph(editing, preview, with_turbotime):
    arch = Arch.ideogram46
    checkpoint = "ideogram_4.6_int8_convrot.safetensors"
    lora = "Civitai/ideogram46_style.safetensors"
    style = Style.load(Path(__file__).parents[1] / "ai_diffusion/styles/ideogram-46-dev.json")
    assert style is not None
    assert style.architecture is arch
    style.sampler_steps = 16
    models = ClientModels()
    models.checkpoints[checkpoint] = CheckpointInfo(checkpoint, arch, FileFormat.diffusion)
    adapter = f"TurboTime/{workflow.ideogram46_live_lora}"
    models.loras = [lora] + ([adapter] if with_turbotime else [])
    models.resources = {
        resource_id(ResourceKind.text_encoder, arch, "qwen_3vl_8b"): "qwen3vl_8b_bf16.safetensors",
        resource_id(ResourceKind.vae, arch, "default"): "flux2-vae.safetensors",
    }
    models.node_inputs = ComfyObjectInfo({
        "Ideogram4Scheduler": {"input": {"optional": {"alpha": ["FLOAT", {"default": 0.5}]}}},
        "Ideogram46Snapback": {},
    })
    canvas = Extent(1024, 832)
    work = workflow.prepare(
        WorkflowKind.refine if editing else WorkflowKind.generate,
        Image.create(canvas, fill=255) if editing else canvas,
        ConditioningInput("Draw a red fox.", edit_reference=editing),
        style,
        123,
        models,
        FileLibrary(FileCollection(), FileCollection()),
        PerformanceSettings(),
        loras=[LoraInput(lora, 0.75)],
        fast_preview=preview,
    )
    graph = workflow.create(work, models)
    nodes = {node["class_type"]: node["inputs"] for node in graph.root.values()}
    assert nodes["CLIPLoader"]["type"] == "ideogram4"
    assert nodes["LoraLoader"]["lora_name"] == lora
    assert nodes["LoraLoader"]["strength_model"] == 0.75
    if preview and with_turbotime:
        assert nodes["LoraLoaderModelOnly"]["lora_name"] == adapter
        assert nodes["LoraLoaderModelOnly"]["strength_model"] == 1.0
        assert nodes["Ideogram4Scheduler"]["steps"] == 4
    else:
        assert "LoraLoaderModelOnly" not in nodes
        assert nodes["Ideogram4Scheduler"]["steps"] == (12 if preview else 16)
    assert nodes["Ideogram4Scheduler"]["alpha"] == 0.25
    assert nodes["Ideogram4Scheduler"]["width"] == (768 if preview else canvas.width)
    assert "BasicGuider" in nodes
    assert "EmptyFlux2LatentImage" in nodes
    assert ("ReferenceLatent" in nodes) == editing
    assert ("Ideogram46Snapback" in nodes) == editing


def test_ideogram46_version_detection_and_civitai_filter():
    assert (
        Arch.from_string("ideogram4", filename="ideogram_4.6_bf16.safetensors") is Arch.ideogram46
    )
    assert Arch.from_string("ideogram4", filename="ideogram4_fp8_scaled.safetensors") is None
    model = civitai.CivitaiModel.from_api({
        "modelVersions": [
            {"baseModel": "Ideogram 4.0"},
            {"baseModel": "Ideogram 4.6"},
            {"baseModel": "Ideogram 4.5"},
        ],
    })
    assert [v.base_model for v in civitai.matching_versions(model, "ideogram46")] == [
        "Ideogram 4.6"
    ]


@pytest.mark.parametrize("views", [pov.pov_views, pov.pov_vertical_views])
def test_ideogram46_pov_graph(views):
    arch = Arch.ideogram46
    checkpoint = "ideogram_4.6_int8_convrot.safetensors"
    models = ClientModels()
    models.checkpoints[checkpoint] = CheckpointInfo(checkpoint, arch, FileFormat.diffusion)
    models.resources = {
        resource_id(
            ResourceKind.text_encoder, arch, "qwen_3vl_8b"
        ): "qwen3vl_8b_int8_convrot.safetensors",
        resource_id(ResourceKind.vae, arch, "default"): "flux2-vae.safetensors",
    }
    models.node_inputs = ComfyObjectInfo({
        "Ideogram4Scheduler": {"input": {"optional": {"alpha": ["FLOAT", {"default": 0.5}]}}},
        "Ideogram46Snapback": {},
    })
    assert pov.ideogram_checkpoint(models, checkpoint) == checkpoint
    images = ImageInput.from_extent(Extent(512, 512))
    images.initial_image = Image.create(Extent(512, 512), fill=255)
    source_ids, prompts = set(), set()
    for _, view in views:
        work = WorkflowInput(
            WorkflowKind.pov,
            images=images,
            models=CheckpointInput(
                checkpoint, arch, loras=[LoraInput("do-not-load.safetensors", 1.0)]
            ),
            sampling=SamplingInput("euler", "ideogram46", 1.0, 12, seed=123),
            conditioning=ConditioningInput("IGNORE THIS GENERATION PROMPT"),
            camera_view=view,
        )
        graph = workflow.create(work, models)
        nodes = {node["class_type"]: node["inputs"] for node in graph.root.values()}
        assert not {"Ideogram46Snapback", "LoraLoader", "LoraLoaderModelOnly"} & nodes.keys()
        assert nodes["Ideogram4Scheduler"]["steps"] == 12
        assert nodes["Ideogram4Scheduler"]["alpha"] == 0.25
        assert "BasicGuider" in nodes and "ReferenceLatent" in nodes
        assert "EmptyFlux2LatentImage" in nodes
        source_ids.add(nodes["ETN_LoadImageCache"]["id"])
        prompt = nodes["CLIPTextEncode"]["text"]
        prompts.add(prompt)
        assert "IGNORE THIS" not in prompt
        instruction = json.loads(prompt)["instruction_caption"]
        assert instruction["content_change_instructions"][0]["type"] == "perspective_shift"
    assert len(source_ids) == 1
    assert len(prompts) == len(views)


@pytest.mark.parametrize("editing", [False, True])
@pytest.mark.parametrize("use_heretic", [False, True])
@pytest.mark.parametrize("magic_enabled", [False, True])
def test_magic_after_translation_uses_separate_clip(
    monkeypatch, editing, use_heretic, magic_enabled
):
    arch = Arch.ideogram46
    checkpoint = "ideogram_4.6_int8_convrot.safetensors"
    default = "qwen3vl_8b_int8_convrot.safetensors"
    heretic = "qwen3-vl-8b-heretic-1.3.0-int8convrot.safetensors"
    magic = "qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors"
    models = ClientModels()
    models.checkpoints[checkpoint] = CheckpointInfo(checkpoint, arch, FileFormat.diffusion)
    models.resources = {
        resource_id(ResourceKind.text_encoder, arch, "qwen_3vl_8b"): default,
        resource_id(ResourceKind.text_encoder, arch, "heretic"): heretic,
        resource_id(ResourceKind.vae, arch, "default"): "flux2-vae.safetensors",
        resource_id(ResourceKind.lora, arch, "magic_prompt"): magic,
    }
    models.node_inputs = ComfyObjectInfo({
        "Ideogram4Scheduler": {"input": {"optional": {"alpha": ["FLOAT", {"default": 0.5}]}}},
        "Ideogram46MagicPrompt": {},
    })
    monkeypatch.setattr(settings, "ideogram_heretic", use_heretic)
    monkeypatch.setattr(settings, "ideogram_magic", magic_enabled)
    extent = Extent(512, 512)
    style = Style.load(Path(__file__).parents[1] / "ai_diffusion/styles/ideogram-46-dev.json")
    assert style is not None
    work = workflow.prepare(
        WorkflowKind.refine if editing else WorkflowKind.generate,
        Image.create(extent, fill=255) if editing else extent,
        ConditioningInput("Сделай свет теплее", language="ru", edit_reference=editing),
        style,
        42,
        models,
        FileLibrary(FileCollection(), FileCollection()),
        PerformanceSettings(),
    )
    graph = workflow.create(work, models).root
    if not magic_enabled:
        assert work.models is not None and not work.models.ideogram_magic
        assert not any(node["class_type"] == "Ideogram46MagicPrompt" for node in graph.values())
        assert not any(node["inputs"].get("lora_name") == magic for node in graph.values())
        return
    magic_id, magic_node = next(
        (key, node) for key, node in graph.items() if node["class_type"] == "Ideogram46MagicPrompt"
    )
    inputs = magic_node["inputs"]
    assert graph[inputs["prompt"][0]]["class_type"] == "KritaQuickMTTranslate"
    assert inputs["seed"] == 42
    lora = graph[inputs["clip"][0]]["inputs"]
    assert lora["lora_name"] == magic and lora["strength_model"] == 0
    assert graph[lora["clip"][0]]["inputs"]["clip_name"] == default
    text_node = next(node for node in graph.values() if node["class_type"] == "CLIPTextEncode")
    assert text_node["inputs"]["text"] == [magic_id, 0]
    assert graph[text_node["inputs"]["clip"][0]]["inputs"]["clip_name"] == (
        heretic if use_heretic else default
    )
    assert ("images.image1" in inputs) == editing
    if editing:
        assert graph[inputs["images.image1"][0]]["class_type"] == "ETN_LoadImageCache"
    else:
        assert inputs["width"] == inputs["height"] == 512
