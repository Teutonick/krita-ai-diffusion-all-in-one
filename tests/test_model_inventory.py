import pytest

from ai_diffusion.backend.client import CheckpointInfo, ClientModels
from ai_diffusion.backend.model_inventory import delete_installed_model, installed_models
from ai_diffusion.backend.resources import Arch, ResourceId, ResourceKind


def test_inventory_ownership_and_safe_deletion(tmp_path):
    models_dir = tmp_path / "server" / "models"
    external_dir = tmp_path / "external"
    checkpoint = models_dir / "checkpoints" / "custom.safetensors"
    encoder = models_dir / "text_encoders" / "shared.safetensors"
    external = external_dir / "models" / "loras" / "external.safetensors"
    for path in (checkpoint, encoder, external):
        path.parent.mkdir(parents=True)
        path.write_bytes(b"weights")
    models = ClientModels()
    models.checkpoints[checkpoint.name] = CheckpointInfo(checkpoint.name, Arch.ideogram46)
    for arch in (Arch.ideogram46, Arch.flux2_9b):
        models.resources[ResourceId(ResourceKind.text_encoder, arch, "encoder").string] = (
            encoder.name
        )

    files = {file.path: file for file in installed_models(models_dir.parent, external_dir, models)}
    assert files[checkpoint].architectures == {Arch.ideogram46}
    assert files[checkpoint].managed and not files[checkpoint].shared
    assert files[encoder].architectures == {Arch.ideogram46, Arch.flux2_9b}
    assert files[encoder].shared
    assert not files[external].managed
    with pytest.raises(OSError):
        delete_installed_model(files[external], models_dir.parent)
    encoder.write_bytes(b"changed weights")
    with pytest.raises(OSError):
        delete_installed_model(files[encoder], models_dir.parent)
    delete_installed_model(files[checkpoint], models_dir.parent)
    assert not checkpoint.exists()
    assert encoder.exists() and external.exists()
