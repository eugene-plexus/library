"""Row 67a-2: a download keeps repo folders when its files need them.

Before, every file landed by its name alone, so a diffusers folder's
`unet/config.json` and `vae/config.json` landed on one path. Now
`keepFolders` writes each at its repo path, and without it two files with
one name are refused before a byte moves, naming both. A download can also
carry a profile, saved once the model is in the Library.
"""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from eugene_plexus_library import downloads, hub
from eugene_plexus_library._generated.models import (
    DownloadSpec,
    DownloadState,
    EngineKind,
    LibraryModel,
    ModelFormat,
    ModelProfileSpec,
    ModelStatus,
)
from eugene_plexus_library.store import StateStore

FILES = {
    "model_index.json": b'{"_class_name": "StableDiffusionPipeline"}',
    "unet/config.json": b'{"sample_size": 64}',
    "unet/diffusion_pytorch_model.safetensors": b"U" * 4096,
    "vae/config.json": b'{"latent_channels": 4}',
    "vae/diffusion_pytorch_model.safetensors": b"V" * 2048,
}


@pytest.fixture(autouse=True)
def _no_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(downloads, "BACKOFF_SECONDS", (0, 0, 0, 0))


def _tree() -> list[dict]:
    out = []
    for path, body in FILES.items():
        if path.endswith(".safetensors"):
            digest = hashlib.sha256(body).hexdigest()
            out.append(
                {
                    "type": "file",
                    "path": path,
                    "size": len(body),
                    "oid": "0" * 40,
                    "lfs": {"oid": digest, "size": len(body)},
                }
            )
        else:
            out.append(
                {"type": "file", "path": path, "size": len(body), "oid": hub.git_blob_sha1(body)}
            )
    return out


def _handler(request: httpx.Request) -> httpx.Response:
    path = request.url.path
    if "/tree/" in path:
        return httpx.Response(200, json=_tree())
    if path.startswith("/api/models/"):
        return httpx.Response(200, json={"sha": "commit1"})
    repo_path = path.split("/resolve/", 1)[1].split("/", 1)[1]
    body = FILES[repo_path]
    if request.method == "HEAD":
        digest = (
            hashlib.sha256(body).hexdigest()
            if repo_path.endswith(".safetensors")
            else hub.git_blob_sha1(body)
        )
        return httpx.Response(
            302,
            headers={
                "Location": "https://cdn.example/blob",
                "X-Linked-Size": str(len(body)),
                "X-Linked-ETag": f'"{digest}"',
                "X-Repo-Commit": "commit1",
                "Accept-Ranges": "bytes",
            },
        )
    return httpx.Response(200, content=body)


def _manager(tmp_path: Path) -> tuple[downloads.DownloadManager, StateStore, Path]:
    root = tmp_path / "models"
    root.mkdir(exist_ok=True)
    inner = httpx.AsyncClient(transport=httpx.MockTransport(_handler), follow_redirects=False)
    client = hub.HubClient(client=inner)
    client.configure(base_url="https://hub.example", token=None, enabled=True)
    store = StateStore(tmp_path / "state.json")
    manager = downloads.DownloadManager(
        client=client,
        store=store,
        scan_manager=None,
        roots=lambda: [root],
        layout=lambda: "publisher_repo",
        concurrency=lambda: 1,
    )
    return manager, store, root


async def _drain(manager: downloads.DownloadManager, record_id: str):  # type: ignore[no-untyped-def]
    job = manager._jobs[record_id]
    if job.task is not None:
        await job.task
    return job.record


async def test_keep_folders_writes_each_file_at_its_repo_path(tmp_path: Path) -> None:
    manager, _store, root = _manager(tmp_path)
    try:
        record = await manager.start(
            DownloadSpec(repo="pub/SD", files=list(FILES), keepFolders=True)
        )
        record = await _drain(manager, record.id)
        assert record.state is DownloadState.done, record.error
        folder = root / "pub" / "SD"
        for path, body in FILES.items():
            assert (folder / path).read_bytes() == body
    finally:
        await manager.shutdown()


async def test_two_files_with_one_name_are_refused_naming_both(tmp_path: Path) -> None:
    manager, _store, root = _manager(tmp_path)
    try:
        with pytest.raises(downloads.DownloadError) as refused:
            await manager.start(DownloadSpec(repo="pub/SD", files=list(FILES)))
        assert refused.value.code == "NameCollision"
        assert "unet/config.json" in str(refused.value)
        assert "vae/config.json" in str(refused.value)
        assert not any(root.rglob("*"))
    finally:
        await manager.shutdown()


async def test_keep_folders_never_leaves_the_destination(tmp_path: Path) -> None:
    manager, _store, _root = _manager(tmp_path)
    try:
        with pytest.raises(downloads.DownloadError) as refused:
            await manager.start(
                DownloadSpec(
                    repo="pub/SD",
                    files=["unet/config.json"],
                    keepFolders=True,
                    subdirectory="a",
                    root=None,
                ).model_copy(update={"files": ["../../../escape.json"]})
            )
        # Refused for where it would land, before the hub is asked.
        assert refused.value.code == "PathTraversal"
    finally:
        await manager.shutdown()


async def test_a_downloads_profile_is_saved_once_the_model_is_in_the_library(
    tmp_path: Path,
) -> None:
    manager, store, root = _manager(tmp_path)
    profile = ModelProfileSpec(
        name="Parts from the Library",
        engine=EngineKind.sd_cpp,
        slots={"vae": str(root / "elsewhere" / "ae.safetensors")},
    )
    try:
        record = await manager.start(
            DownloadSpec(
                repo="pub/SD",
                files=["unet/diffusion_pytorch_model.safetensors"],
                profile=profile,
            )
        )
        record = await _drain(manager, record.id)
        assert record.state is DownloadState.done
        assert record.profile is not None
        landed = Path(record.files[0].destinationPath)
        # The Library lists it (as a scan would), then the next poll links it.
        store.add_model(
            LibraryModel(
                id="m1",
                path=str(landed),
                name=landed.name,
                format=ModelFormat.safetensors,
                status=ModelStatus.present,
            ),
            seen_at=datetime.now(tz=UTC),
        )
        polled = manager.get(record.id)
        assert polled is not None and polled.modelId == "m1"
        saved = store.list_profiles("m1")
        assert [(p.name, {k: v.root for k, v in (p.slots or {}).items()}) for p in saved] == [
            ("Parts from the Library", {"vae": str(root / "elsewhere" / "ae.safetensors")})
        ]
        assert polled.profile is None
        # Polled again: saved once.
        manager.get(record.id)
        assert len(store.list_profiles("m1")) == 1
    finally:
        await manager.shutdown()
