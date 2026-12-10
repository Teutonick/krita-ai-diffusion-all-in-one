import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .client import ClientModels
from .resources import Arch, ResourceId, ResourceKind, all_models

_folders = {
    ResourceKind.checkpoint: ("checkpoints", "diffusion_models", "unet"),
    ResourceKind.text_encoder: ("text_encoders", "clip"),
    ResourceKind.vae: ("vae",),
    ResourceKind.controlnet: ("controlnet",),
    ResourceKind.clip_vision: ("clip_vision",),
    ResourceKind.ip_adapter: ("ipadapter",),
    ResourceKind.lora: ("loras",),
    ResourceKind.model_patch: ("model_patches",),
    ResourceKind.upscaler: ("upscale_models",),
    ResourceKind.inpaint: ("inpaint",),
    ResourceKind.embedding: ("embeddings",),
}
_weight_suffixes = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx", ".sft"}


@dataclass(frozen=True)
class InstalledModel:
    path: Path
    name: str
    size: int
    architectures: frozenset[Arch]
    managed: bool
    identity: tuple[int, int, int]
    linked: bool

    @property
    def shared(self):
        return Arch.all in self.architectures or len(self.architectures) > 1 or self.linked


def _ownership(models: ClientModels | None):
    owners: dict[tuple[str, str], set[Arch]] = defaultdict(set)

    def add(folders: tuple[str, ...], name: str, arch: Arch):
        for folder in folders:
            owners[folder, name.replace("\\", "/").rsplit("/", 1)[-1].casefold()].add(arch)

    for model in all_models(include_deprecated=True):
        for path in [*(file.path for file in model.files), *(model.alternatives or [])]:
            if len(path.parts) > 2 and path.parts[0] == "models":
                add((path.parts[1],), path.name, model.id.arch)
    if models:
        for name, info in models.checkpoints.items():
            add(_folders[ResourceKind.checkpoint], name, info.arch)
        for key, name in models.resources.items():
            if name:
                try:
                    resource = ResourceId.parse(key)
                except (ValueError, KeyError):
                    continue
                add(_folders.get(resource.kind, ()), name, resource.arch)
    return owners


def installed_models(server_path: Path, comfy_dir: Path | None, models: ClientModels | None):
    owners = _ownership(models)
    base = server_path.resolve()
    roots = (base / "models", (comfy_dir or base / "ComfyUI") / "models")
    files: dict[Path, InstalledModel] = {}
    for root in roots:
        resolved_root = root.resolve()
        for directory, subdirs, names in os.walk(resolved_root):
            folder = Path(directory)
            subdirs[:] = [
                name
                for name in subdirs
                if not name.startswith(".") and (folder / name).resolve() == folder / name
            ]
            for name in names:
                candidate = folder / name
                relative = candidate.relative_to(resolved_root)
                category = relative.parts[0].lower()
                arches = owners.get((category, name.casefold()), set())
                if candidate.suffix.lower() not in _weight_suffixes and not arches:
                    continue
                try:
                    path = candidate.resolve(strict=True)
                    stat = path.stat()
                except (OSError, RuntimeError):
                    continue
                if path in files or not path.is_file():
                    continue
                if not arches and category in _folders[ResourceKind.checkpoint]:
                    if arch := Arch.from_string("unknown", filename=name):
                        arches = {arch}
                files[path] = InstalledModel(
                    path,
                    relative.as_posix(),
                    stat.st_size,
                    frozenset(arches),
                    resolved_root.is_relative_to(base) and path == candidate,
                    (stat.st_dev, stat.st_ino, stat.st_mtime_ns),
                    stat.st_nlink > 1,
                )
    return sorted(files.values(), key=lambda item: (item.name.casefold(), str(item.path)))


def delete_installed_model(item: InstalledModel, server_path: Path):
    path = item.path
    if not item.managed or not path.is_relative_to(server_path.resolve()) or path.resolve() != path:
        raise OSError("The file is outside the managed model folders.")
    stat = path.stat()
    if (stat.st_dev, stat.st_ino, stat.st_mtime_ns) != item.identity or stat.st_size != item.size:
        raise OSError("The file changed since the last scan.")
    path.unlink()
