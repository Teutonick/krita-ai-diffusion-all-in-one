import asyncio
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import is_zipfile

import pytest
from aiohttp import web

from ai_diffusion.backend import network, resources, server
from ai_diffusion.backend.resources import VerificationState
from ai_diffusion.backend.server import (
    InstallationProgress,
    Server,
    ServerBackend,
    ServerState,
    model_dirs,
)
from ai_diffusion.platform_tools import get_cuda_devices
from ai_diffusion.qt.network import QNetworkAccessManager, QSslSocket
from ai_diffusion.style import Arch

from .config import server_dir
from .conftest import qtapp

workload_sd15 = [p.id.string for p in resources.required_models if p.arch in (Arch.all, Arch.sd15)]
workload_sd15 += [resources.default_checkpoints[0].id.string]


@qtapp
async def test_download_reuses_files_from_both_model_folders(tmp_path, monkeypatch):
    managed = Server(str(tmp_path))
    comfy = tmp_path / "ComfyUI"
    managed.comfy_dir = comfy
    package = next(model for model in resources.required_models if model.name == "Fooocus Inpaint")
    head, patch = package.files
    external_head = comfy / head.path
    external_head.parent.mkdir(parents=True)
    external_head.write_bytes(b"existing head")
    downloaded = []

    async def download(name, network, url, target, callback):
        downloaded.append(target)
        target.write_bytes(b"downloaded patch")

    monkeypatch.setattr(server, "_download_cached", download)
    monkeypatch.setattr(managed, "check_install", lambda: None)
    called = [package.id.string]
    assert server.find_missing([tmp_path, comfy], [package]) == called
    await managed.download(called, lambda _: None)
    assert downloaded == [tmp_path / patch.path]
    assert not (tmp_path / head.path).exists()
    assert external_head.read_bytes() == b"existing head"
    assert not server.find_missing([tmp_path, comfy], [package])
    await managed.download(called, lambda _: None)
    assert downloaded == [tmp_path / patch.path]


@pytest.mark.parametrize("mode", ["from_scratch", "resume"])
@qtapp
async def test_download(mode):
    net = QNetworkAccessManager()
    content = bytes(range(256)) * 1024
    requests = []

    async def serve(request):
        offset = 0
        headers = {"Accept-Ranges": "bytes"}
        requested_range = request.headers.get("Range")
        requests.append(requested_range)
        if requested_range:
            offset = int(requested_range.removeprefix("bytes=").removesuffix("-"))
            headers["Content-Range"] = f"bytes {offset}-{len(content) - 1}/{len(content)}"
        return web.Response(
            body=content[offset:], status=206 if requested_range else 200, headers=headers
        )

    app = web.Application()
    app.router.add_get("/test.zip", serve)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        await _check_download(net, f"http://127.0.0.1:{port}/test.zip", content, mode)
        assert requests == (["bytes=10-"] if mode == "resume" else [None])
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("fail", [False, True])
@qtapp
async def test_upgrade_preserves_models_before_installing_components(tmp_path, monkeypatch, fail):
    managed = Server(str(tmp_path))
    comfy = tmp_path / "ComfyUI"
    models = comfy / "models"
    models.mkdir(parents=True)
    (models / "existing.safetensors").write_bytes(b"existing model")
    managed.comfy_dir = comfy
    managed.version = "previous"
    managed._version_file.write_text("previous cuda")
    managed.state = ServerState.update_required
    monkeypatch.setattr(managed, "check_install", lambda: None)

    async def install(callback, *, preserve_data):
        managed.comfy_dir = comfy
        models.mkdir(parents=True)
        (models / "placeholder").touch()
        preserve_data()
        assert (models / "existing.safetensors").is_file()
        (models / "component.ckpt").write_bytes(b"component data")
        if fail:
            raise RuntimeError("component failure")

    required = next(m.id.string for m in resources.required_models if m.arch is resources.Arch.all)
    managed.missing_resources = [required, resources.default_checkpoints[0].id.string]
    downloads = []

    async def download(packages, callback):
        downloads.extend(packages)

    monkeypatch.setattr(managed, "download", download)
    monkeypatch.setattr(managed, "install", install)
    backup = tmp_path / f"upgrade-{resources.version}"
    if fail:
        with pytest.raises(RuntimeError, match="component failure"):
            await managed.upgrade(lambda _: None)
        assert managed._version_file.read_text() == "previous cuda"
        assert (backup / "failed-ComfyUI").is_dir()
    else:
        await managed.upgrade(lambda _: None)
        assert managed._version_file.read_text().startswith(resources.version)
        assert (backup / "ComfyUI").is_dir()
    assert downloads == ([] if fail else [required])
    assert (models / "existing.safetensors").read_bytes() == b"existing model"
    assert (models / "component.ckpt").read_bytes() == b"component data"
    assert (backup / "new-defaults/models/placeholder").is_file()


@qtapp
async def test_ideogram_download_access_error(tmp_path, monkeypatch, caplog):
    managed = Server(str(tmp_path))
    model = Path("models/diffusion_models/ideogram_4.6_int8_convrot.safetensors")
    package = "checkpoint-int8_convrot-ideogram46"
    token = "test_read_token_not_for_logs"
    managed._python_cmd = Path("python")
    progress = []

    async def download(name, command, cwd, callback, *, env):
        assert token not in command
        assert env == {"HF_TOKEN": token, "HF_HUB_DISABLE_PROGRESS_BARS": "0"}
        callback("download", "HF_PROGRESS 450000000 1000000000 25000000.000")
        raise RuntimeError(f"Traceback: HTTP 401 {token}")

    monkeypatch.setattr(server, "_execute_process", download)
    assert managed.needs_ideogram_access([package])
    with pytest.raises(server.util.PluginError, match="Hugging Face denied access") as failure:
        await managed._download_ideogram_checkpoint(
            model, "Ideogram", lambda _, value: progress.append(value), token
        )
    assert progress[-1] == network.DownloadProgress(450, 1000, 25, 0.45)
    assert "Traceback" not in str(failure.value)
    assert token not in caplog.text
    (tmp_path / model).parent.mkdir(parents=True)
    (tmp_path / model).touch()
    assert not managed.needs_ideogram_access([package])


@qtapp
async def test_https_download(pytestconfig):
    if pytestconfig.getoption("--ci"):
        pytest.skip("External HTTPS integration is disabled on CI")
    assert QSslSocket.supportsSsl(), "The test Python's Qt runtime cannot load OpenSSL"
    await _check_download(
        QNetworkAccessManager(),
        "https://files.interstice.cloud/plugin/krita_ai_diffusion-1.25.0.zip",
        None,
        "from_scratch",
    )


async def _check_download(net, url, content, mode):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "test.zip"
        if mode == "resume":
            assert content is not None
            part = Path(tmp) / "test.zip.part"
            part.touch()
            part.write_bytes(content[:10])
        got_finished = False
        async for progress in network.download(net, url, path):
            if progress and progress.total > 0:
                assert progress.value >= 0 and progress.value <= 1
                assert progress.received <= progress.total
                assert progress.speed >= 0
                got_finished = got_finished or progress.value == 1
            elif progress and progress.total == 0:
                assert progress.value == -1
        assert got_finished and path.exists() and path.stat().st_size > 0
        if content is not None:
            assert path.read_bytes() == content
        else:
            assert is_zipfile(path)


def clear_test_server():
    if server_dir.exists():
        shutil.rmtree(server_dir, ignore_errors=True)
    server_dir.mkdir(exist_ok=True)


def get_backend():
    if len(get_cuda_devices()) > 0:
        return ServerBackend.cuda
    return ServerBackend.cpu


@qtapp
async def test_install_and_run(pytestconfig, local_download_server):
    """Test installing and running ComfyUI server from scratch.
    * Takes a while, only runs with --test-install
    * Starts and downloads from local file server instead of huggingface/civitai
      * Required to run `scripts/download_models.py -m scripts/downloads` to download models once
      * Remove `local_download_server` fixture to download from original urls
    * Also tests upgrading server from "previous" version
      * In this case it's the same version, but it removes & re-installs anyway
    """
    if not pytestconfig.getoption("--test-install"):
        pytest.skip("Only runs with --test-install")

    clear_test_server()

    server = Server(str(server_dir), get_backend())
    assert server.state in [ServerState.not_installed, ServerState.missing_resources]

    last_stage = ""

    def handle_progress(report: InstallationProgress):
        nonlocal last_stage
        assert (
            not isinstance(report.progress, network.DownloadProgress)
            or report.progress.value == -1
            or (report.progress.value >= 0 and report.progress.value <= 1)
        )
        assert report.stage != ""
        if report.progress is None and report.stage != last_stage:
            last_stage = report.stage
            print(report.stage, flush=True)  # live in CI logs, not at the end

    await server.install(handle_progress)
    assert server.state is ServerState.missing_resources
    await server.download(workload_sd15, handle_progress)
    assert server.state is ServerState.stopped and server.version == resources.version

    url = await server.start(port=8191)
    assert server.state is ServerState.running
    assert url == "127.0.0.1:8191"

    await server.stop()
    assert server.state is ServerState.stopped

    version_file = server_dir / ".version"
    assert version_file.exists()
    with version_file.open("w", encoding="utf-8") as f:
        f.write("1.0.42")
    server.check_install()
    assert server.state is ServerState.update_required
    await server.upgrade(handle_progress)
    assert server.state is ServerState.stopped and server.version == resources.version


@qtapp
async def test_run_external(pytestconfig):
    if not pytestconfig.getoption("--test-install"):
        pytest.skip("Only runs with --test-install")
    if not (server_dir / "ComfyUI").exists():
        pytest.skip("ComfyUI installation not found")

    server = Server(str(server_dir), get_backend())
    assert server.has_python
    assert server.state in [ServerState.stopped, ServerState.missing_resources]

    url = await server.start(port=8192)
    assert server.state is ServerState.running
    assert url == "127.0.0.1:8192"

    await server.stop()
    assert server.state is ServerState.stopped


def test_extra_model_dirs(pytestconfig):
    if not pytestconfig.getoption("--test-install"):
        pytest.skip("Only runs with --test-install")

    server = Server(str(server_dir), get_backend())
    # Requires test_install_and_run to setup the server
    assert server.state in [ServerState.stopped]

    for dir in model_dirs:
        assert (server_dir / "models" / dir).exists()


@qtapp
async def test_verify_and_fix(pytestconfig, local_download_server):
    if not pytestconfig.getoption("--test-install"):
        pytest.skip("Only runs with --test-install")

    server = Server(str(server_dir), get_backend())
    # Requires test_install_and_run to setup the server
    assert server.state in [ServerState.stopped]

    model_file = resources.required_models[0]
    model_path = server_dir / model_file.files[0].path
    assert model_path.exists()

    # Break the model file
    with model_path.open("w", encoding="utf-8") as f:
        f.write("test")

    def handle_progress(report: InstallationProgress):
        print(report.stage, report.message)

    verify_result = await server.verify(handle_progress)
    assert len(verify_result) == 1
    mismatch = verify_result[0]
    assert mismatch.state is VerificationState.mismatch
    assert mismatch.file.path == model_file.files[0].path
    assert server.state is ServerState.stopped

    await server.fix_models(verify_result, handle_progress)
    fixed_result = await server.verify(handle_progress)
    assert len(fixed_result) == 0
    assert server.state is ServerState.stopped


@qtapp
async def test_uninstall(pytestconfig, local_download_server):
    if not pytestconfig.getoption("--test-install"):
        pytest.skip("Only runs with --test-install")

    temp_server_dir = server_dir.parent / "temp-server"
    if temp_server_dir.exists():
        shutil.rmtree(temp_server_dir, ignore_errors=True)
    server = Server(str(temp_server_dir), get_backend())
    assert server.state is ServerState.not_installed

    def handle_progress(report: InstallationProgress):
        print(report.stage, report.message)

    await server.install(handle_progress)
    await server.download(workload_sd15, handle_progress)
    await server.uninstall(handle_progress)
    assert server.state is ServerState.not_installed
    assert (temp_server_dir / "models").exists()
    assert server.comfy_dir is None

    server.state = ServerState.stopped
    await server.uninstall(handle_progress, delete_models=True)
    assert server.state is ServerState.not_installed
    assert not temp_server_dir.exists()


@qtapp
async def test_install_if_missing():
    installed = False

    async def install_func(target: Path):
        nonlocal installed
        installed = True
        target.mkdir()
        (target / "file").touch()

    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "test"
        await server.install_if_missing(target, install_func, target)
        assert installed and (target / "file").exists()

        installed = False
        await server.install_if_missing(target, install_func, target)
        assert not installed


@qtapp
async def test_try_install():
    async def install_func(target: Path):
        target.mkdir()
        raise ValueError("test")

    with TemporaryDirectory() as tmp:
        target = Path(tmp) / "test"
        with pytest.raises(ValueError):
            await server.install_if_missing(target, install_func, target)
        assert not target.exists()

        target.mkdir()
        with pytest.raises(FileExistsError):
            await server.try_install(target, install_func, target)
        assert target.exists()


@pytest.mark.parametrize("scenario", ["default", "target-empty", "target-exists", "source-missing"])
def test_rename_extracted_folder(scenario):
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "test-sffx"
        if scenario != "source-missing":
            source.mkdir()
            (source / "file").touch()

        target = Path(tmp) / "test"
        if scenario in ["target-exists", "target-empty"]:
            target.mkdir()
        if scenario == "target-exists":
            (target / "file").touch()

        try:
            asyncio.run(server.rename_extracted_folder("Test", target, "sffx"))
            assert not source.exists()
            assert (target / "file").exists()
        except Exception:
            assert scenario in ["target-exists", "source-missing"]


@pytest.mark.parametrize("scenario", ["regular-file", "large-file", "model-file"])
def test_safe_remove_dir(scenario):
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "test"
        path.mkdir()
        if scenario == "regular-file":
            (path / "file").touch()
        elif scenario == "large-file":
            large_file = path / "large_file"
            with large_file.open("wb") as f:
                f.write(b"0" * 1032)
        elif scenario == "model-file":
            (path / "model.safetensors").touch()
        try:
            server.safe_remove_dir(path, max_size=1024)
            assert scenario == "regular-file" and not path.exists()
        except Exception:
            assert scenario != "regular-file"


@qtapp
async def test_python_version():
    python_executable = Path(sys.executable)
    py, major, minor = await server.get_python_version(python_executable)
    assert py.startswith("Python 3.")
    assert major is not None and minor is not None and major >= 3 and minor >= 9


common_errors = {
    "timeout": {
        "original": "pip._vendor.urllib3.exceptions.ReadTimeoutError: HTTPSConnectionPool(host='download.pytorch.org', port=443): Read timed out.",
        "expected": "Connection to download.pytorch.org timed out during download. Please make sure you have a stable internet connection and try again.",
    }
}


@pytest.mark.parametrize("errors", common_errors.values(), ids=common_errors.keys())
def test_common_errors(errors):
    assert server.parse_common_errors(errors["original"]) == errors["expected"]
