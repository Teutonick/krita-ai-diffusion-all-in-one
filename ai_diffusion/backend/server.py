from __future__ import annotations

import asyncio
import os
import re
import shutil
import socket
import time
from collections.abc import Callable
from enum import Enum
from hashlib import file_digest
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import NamedTuple

from PyQt5.QtNetwork import QNetworkAccessManager, QSslSocket

from .. import eventloop, media_storage, util
from ..localization import translate as _
from ..platform_tools import (
    ZipFile,
    create_process,
    decode_pipe_bytes,
    determine_system_encoding,
    gpu_is_pascal_or_older,
    is_linux,
    is_windows,
    platform_id,
)
from ..settings import ServerBackend, settings
from ..util import client_logger as log
from ..util import server_logger as server_log
from ..vnccs_pose import (
    download_vnccs_asset_https,
    install_vnccs_assets,
    vnccs_assets_installed,
    vnccs_component,
)
from . import model_licenses, pov, resources
from .network import DownloadProgress, download
from .resources import (
    Arch,
    CustomNode,
    ModelResource,
    VerificationState,
    VerificationStatus,
)

_exe = ".exe" if is_windows else ""


def _sha256(path: Path):
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _uv_is_outdated(version: str):
    match = re.search(r"\buv (\d+)\.(\d+)\.(\d+)", version)
    return match is None or tuple(map(int, match.groups())) < (0, 13, 4)


class ServerState(Enum):
    not_installed = 0
    missing_resources = 2
    installing = 3
    stopped = 4
    starting = 5
    running = 6
    verifying = 7
    uninstalling = 8
    update_required = 9


class InstallationProgress(NamedTuple):
    stage: str
    progress: DownloadProgress | tuple[int, int] | None = None
    message: str = ""


Callback = Callable[[InstallationProgress], None]
InternalCB = Callable[[str, str | DownloadProgress], None]


class Server:
    path: Path
    url: str | None = None
    backend = ServerBackend.cuda
    state = ServerState.stopped
    missing_resources: list[str]
    comfy_dir: Path | None = None
    version: str | None = None

    _uv_cmd: Path | None = None
    _python_cmd: Path | None = None
    _cache_dir: Path
    _version_file: Path
    _start_task: asyncio.Task[str] | None = None
    _process: asyncio.subprocess.Process | None = None
    _task: asyncio.Task | None = None
    _installed_backend: ServerBackend | None = None

    def __init__(self, path: str | None = None, backend: ServerBackend | None = None):
        self.path = Path(path or settings.server_path)
        if not self.path.is_absolute():
            self.path = Path(__file__).parent / self.path
        self.backend = backend or settings.server_backend
        self.check_install()

    @property
    def comfy_release(self):
        if self.comfy_dir is not None:
            try:
                version = (self.comfy_dir / "comfyui_version.py").read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                return None
            if match := re.search(r'^__version__\s*=\s*["\']([0-9.]+)["\']', version, re.MULTILINE):
                return match[1]
        return None

    def check_install(self):
        self.missing_resources = []
        self._cache_dir = self.path / ".cache"

        self._version_file = self.path / ".version"
        self.version = None
        if self._version_file.exists():
            content = self._version_file.read_text().strip().split()
            if len(content) > 0:
                self.version = content[0]
            if len(content) > 1 and content[1] in ServerBackend.__members__:
                self._installed_backend = ServerBackend[content[1]]
        if self.version is not None:
            backend = f" [{self._installed_backend.name}]" if self._installed_backend else ""
            log.info(f"Found server installation v{self.version}{backend} at {self.path}")

        comfy_pkg = ["main.py", "nodes.py", "custom_nodes"]
        self.comfy_dir = _find_component(comfy_pkg, [self.path / "ComfyUI"])

        uv_exe = "uv.exe" if is_windows else "uv"
        self._uv_cmd = self.path / "uv" / uv_exe
        if not self._uv_cmd.exists():
            self._uv_cmd = None
            self._uv_cmd = _find_program(uv_exe)

        python_pkg = ["python.exe"] if is_windows else ["python3"]
        python_search_paths = [
            self.path / "venv" / "bin",
            self.path / "venv" / "Scripts",
        ]
        python_path = _find_component(python_pkg, python_search_paths)
        if python_path is not None:
            self._python_cmd = python_path / f"python{_exe}"

        gpu_backends = [
            ServerBackend.cuda,
            ServerBackend.directml,
            ServerBackend.xpu,
            ServerBackend.rocm,
        ]
        backend_mismatch = (
            self._installed_backend is not None
            and self._installed_backend != self.backend
            and self.backend in gpu_backends
            and self._installed_backend in (gpu_backends + [ServerBackend.cpu])
        )
        update_required = (
            self.has_comfy
            and self.version is not None
            and self.version != "incomplete"
            and (self.version != resources.version or backend_mismatch or not self.has_python)
        )

        if not self.has_comfy or not (self.has_python or update_required):
            self.state = ServerState.not_installed
            self.missing_resources = resources.all_resources
            return

        eventloop.run(determine_system_encoding(str(self._python_cmd), log))

        assert self.comfy_dir is not None
        missing_nodes = [
            package.name
            for package in resources.required_custom_nodes
            if not Path(self.comfy_dir / "custom_nodes" / package.folder).exists()
        ]
        self.missing_resources += missing_nodes

        model_folders = [self.path, self.comfy_dir]
        self.missing_resources += find_missing(model_folders, resources.required_models, Arch.all)
        if len(self.missing_resources) > 0:
            self.state = ServerState.missing_resources
        elif update_required:
            self.state = ServerState.update_required
        elif self.version == "incomplete":
            # At this point everything seems to be there, but the version file indicates
            # that installation did not complete successfully. Best bet is to try and re-install.
            self.state = ServerState.update_required
        else:
            self.state = ServerState.stopped

        self.missing_resources += find_missing(model_folders, resources.required_models)
        self.missing_resources += find_missing(model_folders, resources.default_checkpoints)
        self.missing_resources += find_missing(model_folders, resources.upscale_models)
        self.missing_resources += find_missing(model_folders, resources.optional_models)
        if self._process is not None and self._process.returncode is None:
            self.state = ServerState.running if self.url is not None else ServerState.starting

    async def _install(self, cb: InternalCB, *, preserve_data: Callable[[], None] | None = None):
        self.state = ServerState.installing
        cb("Installing", f"Installation started in {self.path}")
        if self.backend is ServerBackend.directml:
            raise RuntimeError("DirectML is obsolete and can no longer be installed.")

        network = QNetworkAccessManager()
        self._cache_dir = self.path / ".cache"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._version_file.write_text("incomplete")

        if self._uv_cmd is None or _uv_is_outdated(await get_python_version_string(self._uv_cmd)):
            await self._install_uv(network, cb)

        if self.comfy_dir is None:
            python_dir = self.path / "venv"
            await install_if_missing(python_dir, self._create_venv, cb)

        assert self._python_cmd is not None
        await self._log_python_version()
        await determine_system_encoding(str(self._python_cmd), log)

        comfy_dir = self.comfy_dir or self.path / "ComfyUI"
        if not self.has_comfy:
            await try_install(comfy_dir, self._install_comfy, comfy_dir, network, cb)
        if preserve_data is not None:
            preserve_data()

        for pkg in chain(
            resources.required_custom_nodes,
            resources.optional_custom_nodes,
            self.selected_custom_nodes,
        ):
            dir = comfy_dir / "custom_nodes" / pkg.folder
            await install_if_missing(dir, self._install_custom_node, pkg, network, cb)

        if preserve_data is None:
            self._version_file.write_text(f"{resources.version} {self.backend.name}")
        self.state = ServerState.stopped
        cb("Finished", f"Installation finished in {self.path}")
        self.check_install()

    @property
    def pose_studio_selected(self):
        selected = settings.server_components
        return vnccs_component in selected or any(
            p.name in selected for p in resources.pose_studio_custom_nodes
        )

    @property
    def selected_custom_nodes(self):
        selected_names = set(settings.server_components)
        if any(
            model.id.string in model_licenses.model_ids and self._model_exists(model)
            for model in resources.optional_models
        ):
            selected_names.add("Krea 2 Edit")
        selected = [p for p in resources.selectable_custom_nodes if p.name in selected_names]
        if self.pose_studio_selected:
            selected.extend(resources.pose_studio_custom_nodes)
        return selected

    def _model_exists(self, model: resources.ModelResource):
        return model.exists_in(self.path) or (
            self.comfy_dir is not None and model.exists_in(self.comfy_dir)
        )

    def enable_model_components(self, packages: list[str]):
        if model_licenses.model_ids.intersection(packages):
            if "Krea 2 Edit" not in settings.server_components:
                settings.server_components = [*settings.server_components, "Krea 2 Edit"]
                settings.save()

    def resolve_model_dependencies(self, packages: list[str]):
        if not packages:
            return []
        selected = [resources.ResourceId.parse(package) for package in packages]
        archs = {item.arch for item in selected}
        if archs.intersection((Arch.illu, Arch.illu_v)):
            archs.add(Arch.sdxl)
        if Arch.flux_k in archs:
            archs.add(Arch.flux)
        if Arch.flux2_9b in archs:
            archs.add(Arch.flux2_4b)
        dependencies = [m for m in resources.required_models if m.arch in archs | {Arch.all}]

        for arch, default in (
            (Arch.krea2, "checkpoint-turbo_fp8-krea2"),
            (Arch.moss, "checkpoint-sft_int8_convrot-moss"),
        ):
            if arch not in archs:
                continue
            checkpoints = [m for m in resources.default_checkpoints if m.arch is arch]
            if arch is Arch.moss and {
                "lora-live_generation-moss",
                "lora-pose_studio-moss",
            }.intersection(packages):
                checkpoints = [m for m in checkpoints if m.id.string.startswith("checkpoint-sft_")]
            if not any(m.id.string in packages or self._model_exists(m) for m in checkpoints):
                dependencies.append(next(m for m in checkpoints if m.id.string == default))

        if Arch.minimax_h3_image in archs:
            h3 = [m for m in resources.optional_models if m.arch is Arch.minimax_h3_image]
            checkpoints = [m for m in h3 if m.id.kind is resources.ResourceKind.checkpoint]
            if "lora-live_generation-minimax_h3_image" in packages and not any(
                m.id.string in packages or self._model_exists(m) for m in checkpoints
            ):
                dependencies.append(next(m for m in checkpoints if m.id.identifier == "int8"))
            encoders = [m for m in h3 if m.id.kind is resources.ResourceKind.text_encoder]
            if not any(m.id.string in packages or self._model_exists(m) for m in encoders):
                dependencies.append(next(m for m in encoders if m.id.identifier == "h3_qwen3vl"))
            dependencies.extend(m for m in h3 if m.id.kind is resources.ResourceKind.vae)

        return list(
            dict.fromkeys([
                *packages,
                *(m.id.string for m in dependencies if not self._model_exists(m)),
            ])
        )

    def pov_model_dependencies(self):
        if pov.pov_component not in settings.server_components:
            return []
        needed = []
        for id in (
            "checkpoint-turbo_fp8-krea2",
            "text_encoder-qwen_3vl_4b-krea2",
            "vae-default-krea2",
        ):
            model = resources.find_resource(resources.ResourceId.parse(id))
            assert model is not None
            if not model.exists_in(self.path) and not (
                self.comfy_dir and model.exists_in(self.comfy_dir)
            ):
                needed.append(id)
        return needed

    def component_installed(self, pkg: CustomNode):
        if self.comfy_dir is None:
            return False
        marker = self.comfy_dir / "custom_nodes" / pkg.folder / ".krita-component-version"
        if not self._component_runtime_installed(pkg, marker):
            return False
        if pkg.name == pov.pov_component:
            node = marker.parent / "krita_pov.py"
            return (
                node.is_file()
                and node.read_bytes() == Path(__file__).with_name("pov_node.py").read_bytes()
            )
        return True

    def _component_runtime_installed(self, pkg: CustomNode, marker: Path):
        if not marker.is_file() or marker.read_text().strip() != pkg.version:
            return False
        if pkg.name == pov.pov_component:
            assert self.comfy_dir is not None
            models = self.comfy_dir / "models"
            if not all((models / name).is_file() for name, _, _ in pov.pov_assets):
                return False
            if not (
                models / "krita_pov" / f"dinov3-{pov.pov_dino_revision}" / "hubconf.py"
            ).is_file():
                return False
        return True

    @property
    def needs_vnccs_assets(self):
        return self.pose_studio_selected and not vnccs_assets_installed()

    async def install_components(self, callback: Callback):
        network = QNetworkAccessManager()
        self._cache_dir.mkdir(parents=True, exist_ok=True)

        def cb(stage: str, message: str | DownloadProgress):
            log.info(str(message))
            callback(
                InstallationProgress(
                    stage,
                    message if isinstance(message, DownloadProgress) else None,
                    message if isinstance(message, str) else "",
                )
            )

        previous = self.state
        self.state = ServerState.installing
        try:
            if (
                pov.pov_component in settings.server_components
                and self.backend is not ServerBackend.cuda
            ):
                raise util.PluginError(_("Make POVs requires a CUDA-enabled NVIDIA server."))
            if self.needs_vnccs_assets:

                async def download_asset(url: str, target: Path):
                    if QSslSocket.supportsSsl():
                        await _download_cached(vnccs_component, network, url, target, cb)
                    else:
                        cb(f"Downloading {vnccs_component}", f"Downloading {target.name}")
                        await asyncio.to_thread(download_vnccs_asset_https, url, target)

                await install_vnccs_assets(download_asset)
                cb(f"Installing {vnccs_component}", f"Finished installing {vnccs_component}")
            for pkg in self.selected_custom_nodes:
                if not self.component_installed(pkg):
                    await self._install_custom_node(pkg, network, cb)
                if pkg.name == "Krea 2 Edit":
                    bundled = Path(__file__).parent.parent / "presets" / "workflows"
                    target = util.user_data_dir / "workflows"
                    target.mkdir(parents=True, exist_ok=True)
                    for source in bundled.glob("*.json"):
                        destination = target / source.name
                        if not destination.exists():
                            shutil.copy2(source, destination)

        finally:
            self.state = previous
            self.check_install()

    async def _log_python_version(self):
        if self._uv_cmd is not None:
            uv_ver = await get_python_version_string(self._uv_cmd)
            log.info(f"Using uv: {uv_ver}")
        if self._python_cmd is not None:
            python_ver = await get_python_version_string(self._python_cmd)
            log.info(f"Using Python: {python_ver}, {self._python_cmd}")
            if self._uv_cmd is None:
                pip_ver = await get_python_version_string(self._python_cmd, "-m", "pip")
                log.info(f"Using pip: {pip_ver}")

    async def _pip_install(self, name: str, args: list[str], cb: InternalCB):
        env = None
        if self._uv_cmd is not None:
            env = {"VIRTUAL_ENV": str(self.path / "venv")}
            if is_linux:  # Restrict concurrency to improve robustness #2232 #2201
                env["UV_CONCURRENT_DOWNLOADS"] = "2"
                env["UV_CONCURRENT_INSTALLS"] = "2"
            cmd = [self._uv_cmd, "pip", "install", *args]
        else:
            cmd = [self._python_cmd, "-su", "-m", "pip", "install", *args]
        constraints = Path(__file__).parent / "requirements" / "security.in"
        cmd += ["--constraint", str(constraints)]
        await _execute_process(name, cmd, self.path, cb, env=env)
        fixes = Path(__file__).parent / "dependency_security.py"
        await _execute_process(
            "Dependency security", [self._python_cmd, "-su", str(fixes)], self.path, cb
        )

    async def _install_uv(self, network: QNetworkAccessManager, cb: InternalCB):
        script_ext = ".ps1" if is_windows else ".sh"
        url = f"https://astral.sh/uv/0.13.4/install{script_ext}"
        script_path = self._cache_dir / f"install_uv_0.13.4{script_ext}"
        await _download_cached("Python", network, url, script_path, cb)

        env = {"UV_UNMANAGED_INSTALL": str(self.path / "uv")}
        if is_windows:
            if "PSModulePath" in os.environ:
                del os.environ["PSModulePath"]  # Don't inherit this from parent process
            cmd = ["powershell", "-ExecutionPolicy", "Bypass", "-File", str(script_path)]
            try:
                await _execute_process("Python", cmd, self.path, cb, env=env)
            except FileNotFoundError:
                sysroot = os.environ.get("SYSTEMROOT", "C:\\Windows")
                cmd[0] = f"{sysroot}\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"
                log.warning(f"powershell command not found, trying to find it at {cmd[0]}")
                await _execute_process("Python", cmd, self.path, cb, env=env)
        else:
            sh = _find_program("sh") or Path("/bin/sh")
            cmd = [str(sh), str(script_path)]
            await _execute_process("Python", cmd, self.path, cb, env=env)

        self._uv_cmd = self.path / "uv" / ("uv" + _exe)
        cb("Installing Python", f"Installed uv at {self._uv_cmd}")

    async def _create_venv(self, cb: InternalCB):
        cb("Creating Python virtual environment", f"Creating venv in {self.path / 'venv'}")
        assert self._uv_cmd is not None
        venv_cmd = [self._uv_cmd, "venv", "--python", "3.12", str(self.path / "venv")]
        await _execute_process("Python", venv_cmd, self.path, cb)

        if is_windows:
            self._python_cmd = self.path / "venv" / "Scripts" / "python.exe"
        else:
            self._python_cmd = self.path / "venv" / "bin" / "python3"

    async def _install_comfy(self, comfy_dir: Path, network: QNetworkAccessManager, cb: InternalCB):
        url = f"{resources.comfy_url}/archive/{resources.comfy_version}.zip"
        archive_path = self._cache_dir / f"ComfyUI-{resources.comfy_version}.zip"
        await _download_cached("ComfyUI", network, url, archive_path, cb)
        await _extract_archive("ComfyUI", archive_path, comfy_dir.parent, cb)
        temp_comfy_dir = comfy_dir.parent / f"ComfyUI-{resources.comfy_version}"

        req_dir = Path(__file__).parent / "requirements"
        backend_id = self.backend.name
        if self.backend is ServerBackend.cuda and gpu_is_pascal_or_older():
            backend_id = "cuda126"

        requirements_txt = req_dir / f"{platform_id}-{backend_id}.txt"
        await self._pip_install(
            "ComfyUI", ["-r", str(requirements_txt), "--index-strategy", "unsafe-best-match"], cb
        )

        # Install ComfyUI version-specific dependencies like frontend/assets/templates
        requirements_txt = temp_comfy_dir / "requirements.txt"
        await self._pip_install("ComfyUI", ["-r", str(requirements_txt)], cb)

        _configure_extra_model_paths(temp_comfy_dir)
        _create_extra_model_dirs(self.path / "models")
        await rename_extracted_folder("ComfyUI", comfy_dir, resources.comfy_version)
        self.comfy_dir = comfy_dir
        cb("Installing ComfyUI", "Finished installing ComfyUI")

    async def _install_custom_node(
        self, pkg: CustomNode, network: QNetworkAccessManager, cb: InternalCB
    ):
        assert self.comfy_dir is not None

        folder = self.comfy_dir / "custom_nodes" / pkg.folder
        if pkg.name == pov.pov_component and self._component_runtime_installed(
            pkg, folder / ".krita-component-version"
        ):
            shutil.copy2(Path(__file__).with_name("pov_node.py"), folder / "krita_pov.py")
            cb(f"Installing {pkg.name}", f"Updated {pkg.name} server node")
            return
        resource_url = pkg.url
        if not resource_url.endswith(".zip"):  # git repo URL
            resource_url = f"{pkg.url}/archive/{pkg.version}.zip"
        resource_zip_path = self._cache_dir / f"{pkg.folder}-{pkg.version}.zip"
        await _download_cached(pkg.name, network, resource_url, resource_zip_path, cb)
        await _extract_archive(pkg.name, resource_zip_path, folder.parent, cb)
        backup = folder.with_name(folder.name + ".krita-backup")
        managed = (
            pkg in resources.selectable_custom_nodes or pkg in resources.pose_studio_custom_nodes
        )
        if managed and folder.exists():
            if backup.exists():
                raise RuntimeError(f"Component backup already exists: {backup}")
            folder.rename(backup)
        try:
            await rename_extracted_folder(pkg.name, folder, pkg.version)
            if managed:
                requirements = folder / "requirements.txt"
                if requirements.exists():
                    if pkg.name == pov.pov_component:
                        runtime = [
                            line
                            for line in requirements.read_text(encoding="utf-8").splitlines()
                            if line and not line.startswith(("#", "git+")) and line != "pyrender"
                        ]
                        await self._pip_install(
                            pkg.name,
                            [
                                *runtime,
                                "freetype-py",
                                "imageio",
                                "networkx",
                                "scipy",
                                "six",
                                "PyOpenGL>=3.1.8",
                            ],
                            cb,
                        )
                    else:
                        await self._pip_install(pkg.name, ["-r", str(requirements)], cb)
                if pkg.name == pov.pov_component:
                    await self._pip_install(
                        pkg.name,
                        [
                            "--no-deps",
                            "pyrender==0.1.45",
                            "https://github.com/microsoft/MoGe/archive/07444410f1e33f402353b99d6ccd26bd31e469e8.zip",
                            "https://github.com/EasternJournalist/utils3d/archive/3fab839f0be9931dac7c8488eb0e1600c236e183.zip",
                        ],
                        cb,
                    )
                    await self._install_pov(folder, network, cb)
                (folder / ".krita-component-version").write_text(pkg.version)
        except Exception:
            if managed and folder.exists():
                remove_subdir(folder, origin=folder.parent)
            if backup.exists():
                backup.rename(folder)
            raise
        if backup.exists():
            remove_subdir(backup, origin=backup.parent)
        cb(f"Installing {pkg.name}", f"Finished installing {pkg.name}")

    async def _install_pov(self, folder: Path, network: QNetworkAccessManager, cb: InternalCB):
        assert self.comfy_dir is not None
        models = self.comfy_dir / "models"
        for name, url, digest in pov.pov_assets:
            destination = models / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            if destination.is_file() and await asyncio.to_thread(_sha256, destination) == digest:
                continue
            pending = destination.with_suffix(destination.suffix + ".krita-download")
            if QSslSocket.supportsSsl():
                await _download_cached(pov.pov_component, network, url, pending, cb)
            else:
                cb("Downloading Make POVs", destination.name)
                await asyncio.to_thread(download_vnccs_asset_https, url, pending)
            if await asyncio.to_thread(_sha256, pending) != digest:
                pending.unlink()
                raise util.PluginError(f"Make POVs checksum mismatch: {destination.name}")
            pending.replace(destination)

        revision = pov.pov_dino_revision
        asset_dir = models / "krita_pov"
        dino = asset_dir / f"dinov3-{revision}"
        if not (dino / "hubconf.py").is_file():
            archive = self._cache_dir / f"dinov3-{revision}.zip"
            url = f"https://github.com/facebookresearch/dinov3/archive/{revision}.zip"
            if QSslSocket.supportsSsl():
                await _download_cached(pov.pov_component, network, url, archive, cb)
            elif not archive.is_file():
                pending = archive.with_suffix(".partial")
                await asyncio.to_thread(download_vnccs_asset_https, url, pending)
                pending.replace(archive)
            if await asyncio.to_thread(_sha256, archive) != pov.pov_dino_sha256:
                archive.unlink()
                raise util.PluginError("Make POVs checksum mismatch: DINOv3")
            with TemporaryDirectory(prefix="dinov3-", dir=asset_dir) as temporary:
                await _extract_archive("DINOv3", archive, Path(temporary), cb)
                extracted = Path(temporary) / dino.name
                if not (extracted / "hubconf.py").is_file():
                    raise util.PluginError("Make POVs DINOv3 archive is incomplete.")
                if dino.exists():
                    remove_subdir(dino, origin=asset_dir)
                extracted.rename(dino)

        backbone = folder / "sam_3d_body" / "models" / "backbones" / "dinov3.py"
        source = backbone.read_text(encoding="utf-8")
        source = source.replace(
            "import torch",
            "from pathlib import Path\nfrom folder_paths import models_dir\n\nimport torch",
            1,
        )
        source = source.replace(
            '"facebookresearch/dinov3"',
            f'str(Path(models_dir) / "krita_pov" / "dinov3-{revision}")',
        ).replace('source="github"', 'source="local"')
        backbone.write_text(source, encoding="utf-8")
        loader = folder / "sam_3d_body" / "build_models.py"
        source = loader.read_text(encoding="utf-8").replace(
            "weights_only=False", "weights_only=True"
        )
        loader.write_text(source, encoding="utf-8")
        shutil.copy2(Path(__file__).with_name("pov_node.py"), folder / "krita_pov.py")
        with (folder / "__init__.py").open("a", encoding="utf-8") as file:
            file.write(
                "\nfrom .krita_pov import node_mappings\nNODE_CLASS_MAPPINGS.update(node_mappings)\n"
            )

    async def install(self, callback: Callback, *, preserve_data: Callable[[], None] | None = None):
        def cb(stage: str, message: str | DownloadProgress):
            out_message = ""
            progress = None
            filters = ["Downloading", "Installing", "Collecting", "Using"]
            if isinstance(message, str):
                log.info(message)
                if any(s in message[:16] for s in filters):
                    out_message = message
            elif isinstance(message, DownloadProgress):
                progress = message
            callback(InstallationProgress(stage, progress, out_message))

        try:
            assert self.state in (
                ServerState.not_installed,
                ServerState.missing_resources,
                ServerState.update_required,
            )

            await self._install(cb, preserve_data=preserve_data)
        except Exception as e:
            log.exception(f"Installation failed: {e}")
            self.state = ServerState.stopped
            self.check_install()
            raise RuntimeError(parse_common_errors(str(e)))

    @staticmethod
    def _ideogram_requires_access(resource: ModelResource):
        return resource.arch is Arch.ideogram46 and (
            resource.id.kind is resources.ResourceKind.checkpoint
            or resource.id.string == resources.ideogram46_magic_id
        )

    def needs_ideogram_access(self, packages: list[str]):
        return any(
            self._ideogram_requires_access(resource)
            and resource.id.string in packages
            and not resource.exists_in(self.path)
            and not (self.comfy_dir and resource.exists_in(self.comfy_dir))
            for resource in chain(resources.default_checkpoints, resources.optional_models)
        )

    async def download(
        self, packages: list[str], callback: Callback, *, huggingface_token: str = ""
    ):
        def cb(stage: str, message: str | DownloadProgress):
            if isinstance(message, str):
                log.info(message)
            progress = message if isinstance(message, DownloadProgress) else None
            callback(
                InstallationProgress(stage, progress, message if isinstance(message, str) else "")
            )

        model_licenses.require_accepted(packages)
        prev_state = self.state
        try:
            assert self.comfy_dir, "Must install ComfyUI before downloading models"
            network = QNetworkAccessManager()
            self.state = ServerState.installing

            all_models = chain(
                resources.required_models,
                resources.default_checkpoints,
                resources.upscale_models,
                resources.optional_models,
            )
            to_install = [r for r in all_models if r.id.string in packages]
            if len(to_install) != len(packages):
                not_found = set(packages) - {r.id.string for r in to_install}
                raise ValueError("Some requested models were not found: " + ", ".join(not_found))
            if model_licenses.requires_acceptance(packages):
                cb(
                    "Installing model license documents",
                    "Installing the V2 License, Krea Community License and NOTICE",
                )
                model_licenses.install_documents(
                    self.path, accepted_at=settings.krea2_v2_license_accepted_at
                )
            to_install.sort(key=lambda resource: not self._ideogram_requires_access(resource))
            for resource in to_install:
                if not resource.exists_in(self.path) and not resource.exists_in(self.comfy_dir):
                    for file in resource.files:
                        target_file = self.path / file.path
                        target_file.parent.mkdir(parents=True, exist_ok=True)
                        if self._ideogram_requires_access(resource):
                            await self._download_ideogram_checkpoint(
                                file.path, resource.name, cb, huggingface_token
                            )
                        else:
                            await _download_cached(
                                resource.name, network, file.url, target_file, cb
                            )
                if resource.id.string == resources.ideogram46_heretic_id:
                    settings.ideogram_heretic = True
                    settings.save()
        except Exception as e:
            log.exception(f"Download failed: {e}")
            raise
        finally:
            self.state = prev_state
            self.check_install()

    async def _download_ideogram_checkpoint(
        self, path: Path, name: str, cb: InternalCB, token: str = ""
    ):
        assert self._python_cmd is not None, "Install the managed server before downloading models"
        stage = f"{_('Downloading')} {name}"
        cb(stage, _("Connecting to Hugging Face…"))

        def report(_stage: str, message: str | DownloadProgress):
            if isinstance(message, str) and (
                match := re.fullmatch(r"HF_PROGRESS (\d+) (\d+) (\d+(?:\.\d+)?)", message)
            ):
                received, total, rate = map(float, match.groups())
                fraction = min(received / total, 1.0) if total else -1.0
                cb(stage, DownloadProgress(received / 1e6, total / 1e6, rate / 1e6, fraction))
            elif isinstance(message, str) and message:
                log.info(message.replace(token, "[redacted]") if token else message)

        try:
            await _execute_process(
                name,
                [
                    self._python_cmd,
                    "-su",
                    Path(__file__).with_name("huggingface_download.py"),
                    resources.ideogram46_model_repo,
                    path.relative_to("models").as_posix(),
                    self.path / "models",
                ],
                self.path,
                report,
                env={
                    "HF_HUB_DISABLE_PROGRESS_BARS": "0",
                    **({"HF_TOKEN": token} if token else {}),
                },
            )
        except RuntimeError as error:
            details = str(error)
            if token:
                details = details.replace(token, "[redacted]")
            log.error("Ideogram download failed: %s", details)
            if re.search(r"\b(401|403)\b|GatedRepoError", details):
                raise util.PluginError(
                    _(
                        "Hugging Face denied access. Accept the Ideogram 4.6 terms and use a read token from the same account."
                    )
                ) from None
            raise util.PluginError(
                _("Ideogram download failed. See the server log for details.")
            ) from None

    async def upgrade(self, callback: Callback):
        assert self.state is ServerState.update_required and self.comfy_dir is not None

        def info(message: str):
            log.info(message)
            callback(InstallationProgress("Upgrading", message=message))

        info(f"Starting upgrade from {self.version} to {resources.version}")
        previous_marker = self._version_file.read_bytes() if self._version_file.exists() else None
        comfy_dir = self.comfy_dir
        upgrade_dir = self.path / f"upgrade-{resources.version}"
        if upgrade_dir.exists():
            upgrade_dir = Path(mkdtemp(prefix=upgrade_dir.name + "-", dir=self.path))
        else:
            upgrade_dir.mkdir()
        upgrade_comfy_dir = upgrade_dir / "ComfyUI"
        migrated: list[Path] = []

        def migrate(path: Path):
            source = upgrade_comfy_dir / path
            if os.path.lexists(source):
                info(f"Restoring {path} from the server backup")
                _move_upgrade_path(source, comfy_dir / path, upgrade_dir / "new-defaults" / path)
                migrated.append(path)

        def preserve_data():
            # Restore shared model links before optional components look for their assets.
            for path in map(Path, ("models", "input", "output", "user")):
                migrate(path)
            _upgrade_extra_model_paths(upgrade_comfy_dir, comfy_dir)

        info(f"Backing up {comfy_dir} to {upgrade_comfy_dir}")
        comfy_dir.rename(upgrade_comfy_dir)
        self.comfy_dir = None

        try:
            _clean_embedded_python(self.path, callback)
            _clean_system_venv(self.path, self._uv_cmd, callback)
            await self.install(callback, preserve_data=preserve_data)
            migrate(Path("custom_nodes", "comfyui_controlnet_aux", "ckpts"))
            self._version_file.write_text(f"{resources.version} {self.backend.name}")
            self.check_install()
        except (Exception, asyncio.CancelledError):
            for path in reversed(migrated):
                (comfy_dir / path).rename(upgrade_comfy_dir / path)
            if comfy_dir.exists():
                comfy_dir.rename(upgrade_dir / "failed-ComfyUI")
            upgrade_comfy_dir.rename(comfy_dir)
            if previous_marker is None:
                self._version_file.unlink(missing_ok=True)
            else:
                self._version_file.write_bytes(previous_marker)
            self.check_install()
            raise

        info(
            f"Finished upgrade to {resources.version}. Previous server files are in {upgrade_dir}."
        )

    async def start(self, port: int | None = None):
        if self._start_task is not None and not self._start_task.done():
            return await asyncio.shield(self._start_task)
        if self._process is not None and self._process.returncode is None:
            if self.state is ServerState.running and self.url is not None:
                return self.url
            raise RuntimeError(
                "A managed server process is already active. Stop it before starting again."
            )
        assert self.state in [ServerState.stopped, ServerState.missing_resources]
        self._process = None
        self.state = ServerState.starting
        self.url = None
        task = self._start_task = asyncio.create_task(self._start(port))
        try:
            return await asyncio.shield(task)
        finally:
            if task.done() and self._start_task is task:
                self._start_task = None

    async def _start(self, port: int | None):
        last_line = ""

        try:
            assert self.state is ServerState.starting
            assert self._python_cmd and self.comfy_dir
            await self._log_python_version()

            if settings.keep_live_models_loaded:
                node = self.comfy_dir / "custom_nodes" / "krita_keep_live_models.py"
                try:
                    node.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(Path(__file__).with_name("krita_keep_live_models.py"), node)
                except OSError:
                    log.exception("Could not install the experimental Live VRAM node")

            quickmt = self.comfy_dir / "custom_nodes" / "krita_quickmt.py"
            try:
                quickmt.parent.mkdir(parents=True, exist_ok=True)
                catalog = quickmt.with_name("krita_quickmt_models.json")
                shutil.copyfile(Path(__file__).with_name(catalog.name), catalog)
                shutil.copyfile(Path(__file__).with_name(quickmt.name), quickmt)
            except OSError:
                log.exception("Could not install the QuickMT translation node")
            pov_package = next(
                p for p in resources.selectable_custom_nodes if p.name == pov.pov_component
            )
            pov_node = self.comfy_dir / "custom_nodes" / pov_package.folder / "krita_pov.py"
            if pov_node.is_file():
                try:
                    source = Path(__file__).with_name("pov_node.py")
                    if source.read_bytes() != pov_node.read_bytes():
                        shutil.copyfile(source, pov_node)
                except OSError:
                    log.exception("Could not update the Make POVs geometry node")
            args = ["-su", "main.py"]
            env = media_storage.managed_server_environment(self.path)
            env["KRITA_QUICKMT_MODELS"] = str(self.path / "models" / "translation")
            if self.backend is ServerBackend.cpu:
                args.append("--cpu")
            elif self.backend is ServerBackend.directml:
                args.append("--directml")
            if settings.server_arguments:
                args += settings.server_arguments.split(" ")
            args += media_storage.managed_server_arguments()
            configured_port = args[args.index("--port") + 1] if "--port" in args else None
            requested_port = port if port is not None else int(configured_port or 8188)
            selected_port = _available_port(
                requested_port, explicit=port is not None or configured_port is not None
            )
            args += ["--port", str(selected_port)]
            if self.backend is not ServerBackend.cpu:
                env["ONEDNN_MAX_CPU_ISA"] = "AVX2"  # workaround for #401

            log.info(f"Starting server with python {' '.join(args)}")
            self._process = await create_process(
                self._python_cmd, *args, cwd=self.comfy_dir, additional_env=env, is_job=True
            )

            assert self._process.stdout is not None
            async for line in self._process.stdout:
                text = decode_pipe_bytes(line).strip()
                last_line = text
                server_log.info(text)
                if url := _server_ready_url(text):
                    self.state = ServerState.running
                    self.url = url
                    break
        except asyncio.CancelledError:
            if self._process is not None and self._process.returncode is None:
                self._process.terminate()
                await self._process.wait()
            self._process = None
            self.state = ServerState.stopped
            raise
        except Exception as e:
            log.exception(f"Error during server start: {e!s}")
            if self._process is None:
                self.state = ServerState.stopped
                raise

        if self.state != ServerState.running:
            error = "Process exited unexpectedly"
            try:
                out, err = await asyncio.wait_for(self._process.communicate(), timeout=10)
                server_log.error(decode_pipe_bytes(out).strip())
                error = last_line + decode_pipe_bytes(err or out)
            except TimeoutError:
                self._process.kill()
            except Exception as e:
                log.exception(f"Error while waiting for process: {e!s}")
                error = str(e)

            self.state = ServerState.stopped
            ret = self._process.returncode
            self._process = None
            error_msg = parse_common_errors(error, ret)
            raise RuntimeError(_("Error during server startup") + f": {error_msg}")

        self._task = asyncio.create_task(self.run(self._process))
        assert self.url is not None
        return self.url

    async def run(self, process: asyncio.subprocess.Process):
        try:
            assert self.state is ServerState.running
            assert process.stdout is not None

            async for line in process.stdout:
                server_log.info(decode_pipe_bytes(line).strip())

            code = await asyncio.wait_for(process.wait(), timeout=1)
            if code != 0:
                log.error(f"Server process terminated with code {process.returncode}")
            elif code is not None:
                log.info("Server process was shut down sucessfully")

        except asyncio.CancelledError:
            pass
        except TimeoutError:
            log.warning("Server process did not terminate after the pipe was closed")

        if self._process is process:
            self.state = ServerState.stopped
            self._process = None

    async def stop(self):
        if self._start_task is not None and not self._start_task.done():
            self._start_task.cancel()
            try:
                await self._start_task
            except asyncio.CancelledError:
                pass
        if self._process is None:
            self.state = ServerState.stopped
            return
        try:
            assert self.state is ServerState.running
            if self._process and self._task:
                log.info("Stopping server")
                self._process.terminate()
                await asyncio.wait_for(self._task, timeout=5)
        except asyncio.CancelledError:
            pass
        except TimeoutError:
            log.warning("Server did not terminate in time")

    def terminate(self):
        try:
            if self._process is not None:
                self._process.terminate()
        except Exception as e:
            print(e)

    async def verify(self, callback: Callback):
        try:
            assert self.state in [ServerState.stopped, ServerState.missing_resources]
            self.state = ServerState.verifying

            loop = asyncio.get_running_loop()
            result = await asyncio.to_thread(self._verify, callback, loop)
            for status in result:
                log.warning(f"File verification failed for {status.file.path}: {status.state.name}")
                if status.state is VerificationState.mismatch:
                    log.info(f"-- expected sha256: {status.file.sha256} but got: {status.info}")
        except Exception as e:
            log.exception(f"Error during server verification: {e!s}")
            raise
        else:
            return result
        finally:
            self.state = ServerState.stopped

    def _verify(self, callback: Callback, loop: asyncio.AbstractEventLoop):
        assert self.comfy_dir is not None
        errors: list[VerificationStatus] = []
        total = sum(
            len(m.files)
            for m in resources.all_models()
            if m.exists_in(self.path) or m.exists_in(self.comfy_dir)
        )
        verified = 0

        for status in resources.verify_model_integrity(self.path):
            if status.state is VerificationState.in_progress:
                loop.call_soon_threadsafe(
                    callback,
                    InstallationProgress(
                        "Verifying model files",
                        message=status.file.name,
                        progress=(verified, total),
                    ),
                )
                verified += 1
            elif status.state in [VerificationState.mismatch, VerificationState.error]:
                errors.append(status)

        loop.call_soon_threadsafe(
            callback,
            InstallationProgress("Verification finished", message="", progress=(total, total)),
        )
        return errors

    async def fix_models(self, bad_models: list[VerificationStatus], callback: Callback):
        network = QNetworkAccessManager()
        prev_state = self.state
        self.state = ServerState.installing

        def cb(stage: str, message: str | DownloadProgress):
            if isinstance(message, str):
                log.info(message)
            progress = message if isinstance(message, DownloadProgress) else None
            callback(InstallationProgress(stage, progress))

        cb("Replacing files", "Trying to remove and re-download corrupted model files")
        try:
            for status in bad_models:
                if status.state is VerificationState.mismatch:
                    filepath = self.path / status.file.path
                    log.info(f"Removing {filepath}")
                    remove_file(filepath)
                    await _download_cached(status.file.name, network, status.file.url, filepath, cb)
        except Exception as e:
            log.exception(f"Error while replacing corrupted models: {e}")
            raise
        finally:
            self.state = prev_state
            self.check_install()

    async def uninstall(self, callback: Callback, delete_models=False):
        log.info(f"Uninstalling server at {self.path}")
        try:
            assert self.state in (
                ServerState.stopped,
                ServerState.missing_resources,
                ServerState.update_required,
            )
            self.state = ServerState.uninstalling
            loop = asyncio.get_running_loop()

            await asyncio.to_thread(self._uninstall, callback, delete_models, loop)
        except Exception as e:
            log.exception(f"Error during server uninstall: {e}")
            raise
        finally:
            self.state = ServerState.stopped
            self.check_install()

    def _uninstall(self, callback: Callback, delete_models: bool, loop: asyncio.AbstractEventLoop):
        def cb(msg: str):
            loop.call_soon_threadsafe(callback, InstallationProgress("Uninstalling", message=msg))

        try:
            assert self.state is ServerState.uninstalling

            if self.comfy_dir and self.comfy_dir.exists():
                cb("Removing ComfyUI")
                if not delete_models:
                    try:
                        safe_remove_dir(self.comfy_dir / "models")
                    except Exception as e:
                        raise RuntimeError(
                            str(e)
                            + f"\n\nPlease move model files located in\n{self.comfy_dir / 'models'}"
                            + f"\nto\n{self.path / 'models'}\nand try again."
                        )
                remove_subdir(self.comfy_dir, origin=self.path)

            # Embedded Python might be left-over from older versions, remove it
            python_dir = self.path / "python"
            if python_dir.exists():
                cb("Removing embedded Python")
                remove_subdir(python_dir, origin=self.path)

            venv_dir = self.path / "venv"
            if venv_dir.exists():
                cb("Removing Python venv")
                remove_subdir(venv_dir, origin=self.path)

            if self._cache_dir.exists():
                cb("Removing cache")
                remove_subdir(self._cache_dir, origin=self.path)

            uv_dir = self.path / "uv"
            if uv_dir.exists():
                cb("Removing uv")
                remove_subdir(uv_dir, origin=self.path)

            self._version_file.write_text("incomplete")

            if delete_models:
                model_dir = self.path / "models"
                if model_dir.exists():
                    cb("Removing models")
                    remove_subdir(model_dir, origin=self.path)

                remove_subdir(self.path, origin=self.path)

            cb("Finished uninstalling")
        except Exception as e:
            log.exception(f"Error during server uninstall: {e}")
            raise RuntimeError(f"Error during server uninstall: {e}")

    @property
    def has_python(self):
        return self._python_cmd is not None

    @property
    def has_comfy(self):
        return self.comfy_dir is not None

    def is_installed(self, package: str | ModelResource | CustomNode):
        return _package_id(package) not in self.missing_resources

    def all_installed(self, packages: list[str] | list[ModelResource] | list[CustomNode]):
        return all(self.is_installed(p) for p in packages)

    @property
    def can_install(self):
        if not self.path.exists():
            return True
        if self.path.is_dir():
            return self.version == "incomplete" or not any(self.path.iterdir())
        return False


def _package_id(package: str | ModelResource | CustomNode) -> str:
    if isinstance(package, ModelResource):
        return package.id.string
    elif isinstance(package, CustomNode):
        return package.name
    return package


def _find_component(files: list[str], search_paths: list[Path]):
    return next(
        (
            path
            for path in search_paths
            if all(p.exists() for p in [path] + [path / file for file in files])
        ),
        None,
    )


def _available_port(preferred: int, *, explicit: bool):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        try:
            probe.bind(("127.0.0.1", preferred))
        except OSError as e:
            if explicit:
                raise RuntimeError(
                    f"Port {preferred} is already in use. Stop the other server or choose another port."
                ) from e
            probe.bind(("127.0.0.1", 0))
            log.info(f"Port {preferred} is busy; using port {probe.getsockname()[1]}")
        return probe.getsockname()[1]


def _server_ready_url(line: str):
    clean = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", line)
    match = re.search(r"To see the GUI go to:\s*https?://([^\s]+)", clean)
    return match.group(1) if match else None


def _find_program(*commands: str):
    for command in commands:
        p = shutil.which(command)
        if p is not None:
            return Path(p)
    return None


async def _download_cached(
    name: str, network: QNetworkAccessManager, url: str, file: Path, cb: InternalCB
):
    if file.exists():
        cb(f"Found existing {name}", f"Using {file}")
    else:
        cb(f"Downloading {name}", f"Downloading {url} to {file}")
        async for progress in download(network, url, file):
            cb(f"Downloading {name}", progress)


async def _extract_archive(name: str, archive: Path, target: Path, cb: InternalCB):
    cb(f"Installing {name}", f"Extracting {archive} to {target}")
    with ZipFile(archive) as zip_file:
        zip_file.extractall(target)


async def _execute_process(
    name: str, cmd: list, cwd: Path, cb: InternalCB, env: dict | None = None
):
    errlog = ""

    cmd = [str(c) for c in cmd]
    cb(f"Installing {name}", f"Executing {' '.join(cmd)}")
    process = await create_process(cmd[0], *cmd[1:], cwd=cwd, additional_env=env, pipe_stderr=True)

    async def forward(stream: asyncio.StreamReader):
        async for line in stream:
            cb(f"Installing {name}", decode_pipe_bytes(line).strip())

    async def collect(stream: asyncio.StreamReader):
        nonlocal errlog
        async for line in stream:
            errlog += decode_pipe_bytes(line)

    assert process.stdout and process.stderr
    await asyncio.gather(forward(process.stdout), collect(process.stderr))

    if process.returncode != 0:
        if errlog == "":
            errlog = f"Process exited with code {process.returncode}"
        raise RuntimeError(_("Error during installation") + f": {errlog}")


async def try_install(path: Path, installer, *args):
    already_exists = path.exists()
    try:
        await installer(*args)
    except Exception:
        # Revert installation so it may be attempted again
        if not already_exists:
            shutil.rmtree(path, ignore_errors=True)
        raise


async def install_if_missing(path: Path, installer, *args):
    if not path.exists():
        await try_install(path, installer, *args)


def find_missing(folders: list[Path], resources: list[ModelResource], ver: Arch | None = None):
    return [
        res.id.string
        for res in resources
        if (not ver or res.arch is ver) and not any(res.exists_in(f) for f in folders)
    ]


async def rename_extracted_folder(name: str, path: Path, suffix: str):
    if path.exists() and path.is_dir() and not any(path.iterdir()):
        path.rmdir()
    elif path.exists():
        raise RuntimeError(f"Error during {name} installation: target folder {path} already exists")

    extracted_folder = path.parent / f"{path.name}-{suffix}"
    if not extracted_folder.exists():
        raise RuntimeError(
            f"Error during {name} installation: folder {extracted_folder} does not exist"
        )
    for tries in range(3):  # Because Windows, or virus scanners, or something #515
        try:
            extracted_folder.rename(path)
            return
        except Exception as e:
            log.warning(f"Rename failed during {name} installation: {e!s} - retrying...")
            await asyncio.sleep(1)
    extracted_folder.rename(path)


def safe_remove_dir(path: Path, max_size=12 * 1024 * 1024):
    if path.is_dir():
        for p in path.rglob("*"):
            if p.is_file():
                if p.stat().st_size > max_size:
                    raise RuntimeError(
                        f"Failed to remove {path}: found remaining large file {p.relative_to(path)}"
                    )
                if p.suffix == ".safetensors":
                    raise RuntimeError(
                        f"Failed to remove {path}: found remaining model {p.relative_to(path)}"
                    )
        shutil.rmtree(path, ignore_errors=True)


def remove_subdir(path: Path, *, origin: Path):
    assert path.is_dir() and path.is_relative_to(origin)
    errors = []

    def handle_error(func, path, excinfo):
        type, value, _traceback = excinfo
        if type is FileNotFoundError:
            return
        log.warning(f"Failed to remove {path}: [{type}] {value}")
        errors.append(value)

    for i in range(3):
        shutil.rmtree(path, onerror=handle_error)
        if len(errors) == 0:
            return
        elif i == 2:
            raise errors[0]
        time.sleep(0.1)
        errors.clear()


def remove_file(path: Path):
    if path.is_file():
        try:
            path.unlink()
            for i in range(3):
                if not path.exists():
                    return
                time.sleep(0.1)
            raise RuntimeError(f"Failed to remove {path}: file still exists")
        except Exception as e:
            log.warning(f"Failed to remove {path}: {e!s}")
            raise


async def get_python_version_string(python_cmd: Path, *args: str):
    proc = await asyncio.create_subprocess_exec(
        python_cmd, *args, "--version", stdout=asyncio.subprocess.PIPE
    )
    out, _ = await proc.communicate()
    return decode_pipe_bytes(out).strip()


async def get_python_version(python_cmd: Path, *args: str):
    string = await get_python_version_string(python_cmd, *args)
    matches = re.match(r"Python (\d+)\.(\d+)", string)
    if not matches:
        log.warning(f"Could not determine Python version: {string}")
        return string, None, None
    else:
        return string, int(matches.group(1)), int(matches.group(2))


def parse_common_errors(output: str, return_code: int | None = None):
    if "error while attempting to bind on address" in output:
        message_part = output.rsplit("bind on address", maxsplit=1)[-1].strip()
        return (
            _("Could not bind on address")
            + f" {message_part}. "
            + "<a href='https://docs.interstice.cloud/common-issues#bind-address'>More information...</a>"
        )

    nvidia_driver = "Found no NVIDIA driver on your system"
    nvidia_driver_translated = _("Found no NVIDIA driver on your system")
    if nvidia_driver in output:
        message_part = output.rsplit(nvidia_driver, maxsplit=1)[-1]
        return f"{nvidia_driver_translated} {message_part}<br>" + _(
            "If you do not have an NVIDIA GPU, select a different backend below. Server reinstall may be required."
        )

    readtimeout_pattern = re.compile(
        r"ReadTimeoutError: HTTPSConnectionPool\(host='(.+)'.+\): Read timed out"
    )
    if match := readtimeout_pattern.search(output):
        return _(
            "Connection to {host} timed out during download. Please make sure you have a stable internet connection and try again.",
            host=match.group(1),
        )

    if return_code is not None:
        return f"{output} [{return_code}]"
    return output


_extra_model_paths_yaml = """

krita-managed:
    base_path: ../models
    checkpoints: checkpoints
    clip: clip
    clip_vision: clip_vision
    controlnet: controlnet
    diffusion_models: diffusion_models
    embeddings: embeddings
    inpaint: inpaint
    ipadapter: ipadapter
    loras: loras
    model_patches: model_patches
    style_models: style_models
    text_encoders: text_encoders
    upscale_models: upscale_models
    unet: unet
    vae: vae
"""


def _configure_extra_model_paths(comfy_dir: Path):
    path = comfy_dir / "extra_model_paths.yaml"
    example = comfy_dir / "extra_model_paths.yaml.example"
    if not path.exists() and example.exists():
        example.rename(path)
    if not path.exists():
        raise RuntimeError(f"Could not find or create extra_model_paths.yaml in {comfy_dir}")
    contents = path.read_text()
    if "krita-managed" not in contents:
        log.info(f"Extending {path}")
        path.write_text(contents + _extra_model_paths_yaml)
    if "model_patches" not in contents:
        log.info(f"Adding model_patches to {path}")
        lines = contents.splitlines()
        new_lines = []
        for line in lines:
            new_lines.append(line)
            if line.strip().startswith("krita-managed:"):
                new_lines.append("    model_patches: model_patches")
        path.write_text("\n".join(new_lines))


model_dirs = [
    "checkpoints",
    "clip_vision",
    "controlnet",
    "diffusion_models",
    "inpaint",
    "ipadapter",
    "loras",
    "model_patches",
    "style_models",
    "text_encoders",
    "upscale_models",
    "vae",
]


def _create_extra_model_dirs(models_dir: Path):
    for path in model_dirs:
        (models_dir / path).mkdir(parents=True, exist_ok=True)


def _upgrade_extra_model_paths(src_dir: Path, dst_dir: Path):
    src = src_dir / "extra_model_paths.yaml"
    dst = dst_dir / "extra_model_paths.yaml"
    if src.exists():
        if dst.exists():
            dst.unlink()
        shutil.copy2(src, dst)
        _configure_extra_model_paths(dst_dir)


def _move_upgrade_path(source: Path, destination: Path, defaults: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(destination):
        defaults.parent.mkdir(parents=True, exist_ok=True)
        destination.rename(defaults)
    source.rename(destination)


def _clean_embedded_python(server_dir: Path, cb: Callback):
    emb_path = server_dir / "python"
    if is_windows and emb_path.exists():
        cb(InstallationProgress("Upgrading", message="Removing old embedded Python..."))
        log.info(f"Found old embedded Python at {emb_path}, removing...")
        try:
            remove_subdir(emb_path, origin=server_dir)
        except Exception as e:
            log.error(f"Could not remove embedded Python at {emb_path}: {e!s}")


def _clean_system_venv(server_dir: Path, uv_cmd: Path | None, cb: Callback):
    # Old installations used system Python + pip to create the venv.
    # Current requirements files use uv-specific features (--extra-index-url,
    # --index-strategy), so raw pip installation is broken.
    # If uv is not available, remove the old venv to trigger a fresh install.
    has_venv = (server_dir / "venv").exists()
    if has_venv and uv_cmd is None:
        cb(InstallationProgress("Upgrading", message="Removing old Python venv..."))
        log.warning(f"Removing old system Python venv at {server_dir / 'venv'} (uv not available)")
        try:
            remove_subdir(server_dir / "venv", origin=server_dir)
        except Exception as e:
            log.error(f"Could not remove old Python venv at {server_dir / 'venv'}: {e!s}")
