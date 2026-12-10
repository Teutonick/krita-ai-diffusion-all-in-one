from pathlib import Path
from unittest.mock import ANY, AsyncMock

import pytest

from ai_diffusion.backend import resources, server
from ai_diffusion.backend.api import CheckpointInput, ConditioningInput, LoraInput
from ai_diffusion.backend.comfy_workflow import ComfyWorkflow, Output
from ai_diffusion.backend.resources import Arch, ControlMode
from ai_diffusion.backend.server import Server
from ai_diffusion.backend.workflow import (
    Conditioning,
    Control,
    ImageOutput,
    apply_krea2_edit_patch,
)
from ai_diffusion.qt.network import QNetworkAccessManager
from ai_diffusion.settings import settings
from ai_diffusion.vnccs_pose import vnccs_component

from .conftest import qtapp


@pytest.mark.parametrize(
    "name, boost",
    [("identity_edit_v2", 2.0), ("general_edit_v2", 4.0), ("identity_edit_v1_2", 1.0)],
)
def test_krea_reference_fidelity(name, boost):
    models = CheckpointInput("krea2.safetensors", Arch.krea2)
    models.loras = [LoraInput(f"krea2_{name}.safetensors", 1.0)]
    cond = Conditioning.from_input(ConditioningInput("change the background"), None, models)
    cond.edit_reference = True
    assert cond.copy().krea2_ref_boost == boost
    w = ComfyWorkflow()
    patch = apply_krea2_edit_patch(
        w, Output(1, 0), Output(2, 0), None, cond, Output(3, 0), Output(4, 0), False
    )
    assert w.root[str(patch.node)]["inputs"]["ref_boost"] == boost

    cond.control = [Control(ControlMode.reference, ImageOutput(Output(5, 0)), strength=0.75)]
    patch = apply_krea2_edit_patch(
        w, Output(1, 0), Output(2, 0), None, cond, Output(3, 0), Output(4, 0), False
    )
    inputs = w.root[str(patch.node)]["inputs"]
    assert inputs["ref_boost"] == 0.75 * boost
    assert inputs["ref_boost_a"] == 1.0

    cond.edit_reference = False
    cond.control.append(Control(ControlMode.reference, ImageOutput(Output(6, 0)), strength=0.5))
    patch = apply_krea2_edit_patch(
        w, Output(1, 0), None, None, cond, Output(3, 0), Output(4, 0), False
    )
    inputs = w.root[str(patch.node)]["inputs"]
    assert inputs["ref_boost"] == 0.5 * boost
    assert inputs["ref_boost_a"] == 0.75


def test_v2_download_does_not_accept_old_weights(tmp_path: Path):
    resource = resources.find_resource(resources.ResourceId.parse("lora-identity_edit-krea2"))
    assert resource is not None
    old = tmp_path / "models/loras/krea2_identity_edit_v1_2.safetensors"
    old.parent.mkdir(parents=True)
    old.touch()
    assert not resource.exists_in(tmp_path)
    assert resource.files[0].sha256
    (tmp_path / resource.files[0].path).touch()
    assert resource.exists_in(tmp_path)


def test_krea_v2_graph_keeps_pixel_path_and_grounding():
    w = ComfyWorkflow()
    positive = w.krea2_edit_grounded_encode(Output(1, 0), "restage", Output(2, 0), Output(3, 0))
    negative = w.krea2_edit_grounded_encode(Output(1, 0), "", Output(2, 0), Output(3, 0))
    patch = w.krea2_edit_model_patch(
        Output(4, 0),
        Output(5, 0),
        vae=Output(6, 0),
        source_image=Output(2, 0),
        source_image_b=Output(3, 0),
        target_latent=Output(7, 0),
        ref_position="beside (right of target)",
    )
    assert positive != negative
    inputs = w.root[str(patch.node)]["inputs"]
    assert inputs["target_latent"] == ["7", 0]
    assert inputs["fit_mode"] == "fit"
    assert inputs["ref_position"] == "beside (right of target)"
    assert inputs["ref_position_a"] == "aligned (trained)"


@pytest.mark.parametrize("fail", [False, True])
@qtapp
async def test_component_dependencies_and_rollback(tmp_path: Path, monkeypatch, fail: bool):
    srv = Server(str(tmp_path))
    srv.comfy_dir = tmp_path / "ComfyUI"
    pkg = next(p for p in resources.selectable_custom_nodes if p.name == "LoRA Browser metadata")
    folder = srv.comfy_dir / "custom_nodes" / pkg.folder
    folder.mkdir(parents=True)
    (folder / "existing.txt").write_text("keep")
    srv._cache_dir.mkdir(parents=True, exist_ok=True)

    async def extract(*args):
        extracted = folder.with_name(folder.name + "-" + pkg.version)
        extracted.mkdir()
        (extracted / "requirements.txt").write_text("aiosqlite")

    monkeypatch.setattr(server, "_download_cached", AsyncMock())
    monkeypatch.setattr(server, "_extract_archive", extract)
    pip = AsyncMock(side_effect=RuntimeError("pip failed") if fail else None)
    monkeypatch.setattr(srv, "_pip_install", pip)
    if fail:
        with pytest.raises(RuntimeError, match="pip failed"):
            await srv._install_custom_node(pkg, QNetworkAccessManager(), lambda *_: None)
        assert (folder / "existing.txt").read_text() == "keep"
        assert not srv.component_installed(pkg)
    else:
        await srv._install_custom_node(pkg, QNetworkAccessManager(), lambda *_: None)
        assert srv.component_installed(pkg)
        pip.assert_awaited_once_with(pkg.name, ["-r", str(folder / "requirements.txt")], ANY)
    assert not folder.with_name(folder.name + ".krita-backup").exists()


@qtapp
async def test_only_selected_components_are_installed(tmp_path: Path, monkeypatch):
    srv = Server(str(tmp_path))
    srv.comfy_dir = tmp_path / "ComfyUI"
    installed = AsyncMock()
    assets = AsyncMock()
    monkeypatch.setattr(srv, "_install_custom_node", installed)
    monkeypatch.setattr(srv, "check_install", lambda: None)
    monkeypatch.setattr(server, "install_vnccs_assets", assets)
    monkeypatch.setattr(server, "vnccs_assets_installed", lambda: False)
    previous = settings.server_components
    try:
        settings.server_components = []
        await srv.install_components(lambda *_: None)
        installed.assert_not_awaited()
        assets.assert_not_awaited()
        settings.server_components = ["LoRA Browser metadata"]
        await srv.install_components(lambda *_: None)
        assert installed.await_count == 1
        assert installed.await_args is not None
        assert installed.await_args.args[0].name == "LoRA Browser metadata"
        assets.assert_not_awaited()
        settings.server_components = [vnccs_component]
        await srv.install_components(lambda *_: None)
        assets.assert_awaited_once()
        assert [
            call.args[0] for call in installed.await_args_list[1:]
        ] == resources.pose_studio_custom_nodes

        assets.reset_mock()
        installed.reset_mock()
        monkeypatch.setattr(server, "vnccs_assets_installed", lambda: True)
        monkeypatch.setattr(srv, "component_installed", lambda pkg: pkg.folder == "RES4LYF")
        settings.server_components = [resources.pose_studio_custom_nodes[0].name]
        assert srv.pose_studio_selected
        await srv.install_components(lambda *_: None)
        assets.assert_not_awaited()
        assert installed.await_args is not None
        assert [
            call.args[0] for call in installed.await_args_list
        ] == resources.pose_studio_custom_nodes[:1]
    finally:
        settings.server_components = previous


def test_krea_selection_installs_base_and_encoders(tmp_path: Path):
    srv = Server(str(tmp_path))
    selected = srv.resolve_model_dependencies(["lora-identity_edit-krea2"])
    assert "checkpoint-turbo_fp8-krea2" in selected
    assert "text_encoder-qwen_3vl_4b-krea2" in selected
    assert "vae-default-krea2" in selected
    assert len(selected) == len(set(selected))
    base = resources.find_resource(resources.ResourceId.parse("checkpoint-turbo_fp8-krea2"))
    assert base is not None
    target = tmp_path / base.files[0].path
    target.parent.mkdir(parents=True)
    target.touch()
    assert "checkpoint-turbo_fp8-krea2" not in srv.resolve_model_dependencies([
        "lora-identity_edit-krea2"
    ])
    sdxl = srv.resolve_model_dependencies(["checkpoint-realvis-sdxl"])
    assert "checkpoint-realvis-sdxl" in sdxl
    assert "checkpoint-turbo_fp8-krea2" not in sdxl
    assert all(
        model.id.string in sdxl for model in resources.required_models if model.arch is Arch.sdxl
    )


@qtapp
async def test_krea_live_generation_is_a_standalone_install_option(tmp_path: Path, monkeypatch):
    srv = Server(str(tmp_path))
    package = "lora-live_generation-krea2"
    selected = srv.resolve_model_dependencies([package])
    assert {
        package,
        "checkpoint-turbo_fp8-krea2",
        "text_encoder-qwen_3vl_4b-krea2",
        "vae-default-krea2",
    } <= set(selected)
    monkeypatch.setattr(settings, "server_components", [])
    srv.enable_model_components(selected)
    resource = resources.find_resource(resources.ResourceId.parse(package))
    assert resource is not None
    srv.comfy_dir = tmp_path / "ComfyUI"

    async def download(_name, _network, _url, target, _progress):
        target.touch()

    downloader = AsyncMock(side_effect=download)
    monkeypatch.setattr(server, "_download_cached", downloader)
    await srv.download([package], lambda *_: None)
    assert [call.args[3] for call in downloader.await_args_list] == [
        tmp_path / file.path for file in resource.files
    ]
    assert srv._model_exists(resource)
    assert "Krea 2 Edit" not in [node.name for node in srv.selected_custom_nodes]


def test_h3_live_installer_adds_missing_models(tmp_path: Path):
    srv = Server(str(tmp_path))
    package = "lora-live_generation-minimax_h3_image"
    base = "checkpoint-int8-minimax_h3_image"
    selected = srv.resolve_model_dependencies([package])
    assert {package, base, "text_encoder-h3_qwen3vl-minimax_h3_image"} <= set(selected)
    assert any(item.startswith("vae-") and item.endswith("-minimax_h3_image") for item in selected)
    assert base not in srv.resolve_model_dependencies([package, "checkpoint-pdmd-minimax_h3_image"])


def test_moss_pose_installer_selects_sft(tmp_path: Path):
    srv = Server(str(tmp_path))
    package = "lora-pose_studio-moss"
    assert {package, "checkpoint-sft_int8_convrot-moss"} <= set(
        srv.resolve_model_dependencies([package])
    )


def test_moss_edit_dependencies_reuse_existing_checkpoint(tmp_path: Path):
    srv = Server(str(tmp_path))
    edit = "lora-image_edit-moss"
    sft = "checkpoint-sft_int8_convrot-moss"
    bf16 = "checkpoint-sft_bf16-moss"
    selected = srv.resolve_model_dependencies([edit])
    assert {edit, sft, "text_encoder-qwen_3.5_9b-moss", "vae-default-moss"} <= set(selected)
    assert sft not in srv.resolve_model_dependencies([edit, bf16])
    checkpoint = resources.find_resource(resources.ResourceId.parse(bf16))
    assert checkpoint is not None
    path = tmp_path / checkpoint.files[0].path
    path.parent.mkdir(parents=True)
    path.touch()
    assert sft not in srv.resolve_model_dependencies([edit])
