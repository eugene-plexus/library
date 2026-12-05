"""Operator run intents and narrowly scoped execution grants for assigned agents."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Iterable
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path as FilePath
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request
from pydantic import BaseModel

from .. import prepared, prepared_uploads, tokens
from .._generated.models import DownloadSpec, LibraryModel, ModelProfileSpec
from ..dependencies import require_authorized, require_operator
from ..paths import in_ollama_store, is_within, normalize, ollama_store_refusal
from ..run_operations import (
    TERMINAL,
    Checkpoint,
    ClaimedOperation,
    Intent,
    Journal,
    Operation,
    OperationList,
    PreparedFileComplete,
    PreparedFileRequest,
    PreparedFileState,
    PreparedRequest,
    ProfileRequest,
    public,
)

log = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/run-operations", tags=["run operations"])


def journal(request: Request) -> Journal:
    return request.app.state.run_operations  # type: ignore[no-any-return]


def assigned_agent(
    request: Request,
    claims: Annotated[tokens.Claims | None, Depends(require_authorized)],
    node: str | None = None,
) -> str | None:
    if claims is None:  # explicit unauthenticated development mode
        return node
    if not claims.is_service or claims.sub != tokens.SUB_AGENT:
        raise HTTPException(403, "An assigned node agent is required")
    return _unjoined_is_null(claims.issuer_node)


def _unjoined_is_null(node: str | None) -> str | None:
    """An agent that has not joined a root signs as `local`, and the console
    names its node `null` (it has no name to send): one node, so one value.
    Without this its one-click Run waited at *checking* for ever (library#7)."""
    return None if node == tokens.STANDALONE_NODE else node


def install_members(request: Request) -> frozenset[str] | None:
    """The machines the install lists, from the trust bundle this library
    holds; None when it holds none, or one with no key of the root (a
    standalone node, or a root failing closed), which says nothing about
    who was removed."""
    auth = getattr(request.app.state, "auth_state", None)
    source = getattr(auth, "bundle", None)
    bundle = source.get() if source is not None else None
    if bundle is None or not any(
        key.issuer == tokens.ISSUER_CONTROL and tokens.GRANT_AUTHORITY in key.grants
        for key in bundle.keys.values()
    ):
        return None
    members: frozenset[str] = bundle.members
    return members


def _fail_removed(request: Request) -> None:
    members = install_members(request)
    if members is None:
        return
    for id in journal(request).fail_removed(members):
        log.warning("run %s ended: its machine was removed from the install", id)


@router.get("", response_model=OperationList, dependencies=[Depends(require_operator)])
def list_operations(request: Request) -> dict[str, Any]:
    _fail_removed(request)
    return {"operations": [public(r) for r in journal(request).list()]}


@router.get("/assigned", response_model=OperationList)
def assigned(request: Request, node: str | None = Depends(assigned_agent)) -> dict[str, Any]:
    return {
        "operations": [
            public(r)
            for r in journal(request).list(pending_only=True)
            if r["node"] == node and r["step"] not in TERMINAL | {"downloading"}
        ]
    }


@router.put(
    "/{id}", status_code=202, response_model=Operation, dependencies=[Depends(require_operator)]
)
def submit(
    request: Request, intent: Intent, id: str = Path(pattern="^[a-zA-Z0-9_-]{1,100}$")
) -> dict[str, Any]:
    def resolve() -> dict[str, Any] | None:
        if intent.modelId is not None:
            found = request.app.state.state_store.get_model(intent.modelId)
            if found is None:
                raise HTTPException(404, "Model is not in the Library")
            return found.model_dump(mode="json")  # type: ignore[no-any-return]
        return None

    intent = intent.model_copy(update={"node": _unjoined_is_null(intent.node)})
    members = install_members(request)
    if intent.node is not None and members is not None and intent.node not in members:
        raise HTTPException(
            409,
            f"No machine named {intent.node!r} is in the install. It may have been removed; "
            "choose another machine.",
        )
    return public(journal(request).create(id, intent, resolve))


class Answer(BaseModel):
    answer: Literal["install", "skip"]


@router.get("/{id}", response_model=Operation, dependencies=[Depends(require_operator)])
def get_operation(request: Request, id: str) -> dict[str, Any]:
    return public(journal(request).get(id))


@router.post("/{id}/answer", response_model=Operation, dependencies=[Depends(require_operator)])
def answer(request: Request, id: str, body: Answer) -> dict[str, Any]:
    def update(record: dict[str, Any]) -> None:
        if record["answer"] is not None:
            if record["answer"] == body.answer:
                return
            raise HTTPException(409, "This run already has an install decision")
        if record["step"] != "awaiting-install":
            if record["answer"] == body.answer:
                return
            raise HTTPException(409, "Run is not waiting for an install decision")
        if body.answer == "skip" and record["intent"].get("preparation"):
            # Without the engine nothing can be prepared (LS5, B54).
            raise HTTPException(
                409, "A preparation needs its engine: install it, or cancel the preparation"
            )
        record.update(
            answer=body.answer,
            step="installing" if body.answer == "install" else "settings",
            lease=None,
            leaseUntil=0,
        )

    return public(journal(request).change(id, update))


@router.post("/{id}/cancel", response_model=Operation, dependencies=[Depends(require_operator)])
def cancel(request: Request, id: str) -> dict[str, Any]:
    def update(record: dict[str, Any]) -> None:
        if record["step"] not in TERMINAL:
            record.update(step="cancelled", lease=None, leaseUntil=0)

    return public(journal(request).change(id, update))


@router.delete("/{id}", status_code=204, dependencies=[Depends(require_operator)])
def dismiss(request: Request, id: str) -> None:
    def update(record: dict[str, Any]) -> None:
        if record["step"] not in TERMINAL:
            raise HTTPException(409, "Cancel the run before dismissing it")
        record["dismissed"] = True

    journal(request).change(id, update)


@router.post("/{id}/claim", response_model=ClaimedOperation)
def claim(request: Request, id: str, node: str | None = Depends(assigned_agent)) -> dict[str, Any]:
    return journal(request).claim(id, node)


@router.post("/{id}/checkpoint", response_model=Operation)
def checkpoint(
    request: Request, id: str, patch: Checkpoint, node: str | None = Depends(assigned_agent)
) -> dict[str, Any]:
    return public(journal(request).checkpoint(id, node, patch))


@router.post("/{id}/profile", response_model=Operation)
def profile(
    request: Request, id: str, body: ProfileRequest, node: str | None = Depends(assigned_agent)
) -> dict[str, Any]:
    store = request.app.state.state_store

    def ensure(record: dict[str, Any]) -> None:
        journal(request).verify_lease(record, node, body.lease)
        if record["step"] != "settings" or record["engine"] != body.engine:
            raise HTTPException(409, "Run is not choosing a profile for this engine")
        if record.get("profile") is not None:
            return
        model_id = record["model"]["id"]
        profiles = store.list_profiles(model_id)
        matching = [p for p in profiles if p.engine.value == body.engine]
        chosen = next((p for p in matching if p.default), matching[0] if matching else None)
        if chosen is None:
            name = (
                "default"
                if not any(p.name == "default" for p in profiles)
                else f"default-{body.engine}"
            )
            spec = ModelProfileSpec.model_validate(
                {
                    "name": name,
                    "engine": body.engine,
                    "default": not profiles,
                    "flags": body.flags
                    if body.flags is not None
                    else {"contextSize": body.contextSize}
                    if body.contextSize
                    else {},
                    "extraArgs": [],
                    "env": {},
                }
            )
            chosen = store.create_profile(model_id, spec)
        record["profile"] = chosen.model_dump(mode="json")

    return public(journal(request).change(id, ensure))


def _no_writable_folder() -> HTTPException:
    return HTTPException(
        409,
        "The model is in an Ollama store, which the Library never writes to, and no other "
        "Library folder is set up to hold what is prepared from it. Add a folder under "
        "Library, Folders, then prepare it again.",
    )


def _adopt(
    roots: list[FilePath], body: PreparedRequest, stores: list[FilePath] | None = None
) -> tuple[FilePath, FilePath]:
    """Write the provenance file beside the prepared entry: `(file, its Library
    folder)`. Blocking, so the route runs it in a thread.

    `roots` are the folders that may be written. A model from an Ollama store
    (`stores`, CX9) is prepared on its node under the store's own path, and its
    files were received into the first writable folder (`_preparing_folder`): the
    entry is that folder's, at the same place under it."""
    entry = body.provenance.entry
    try:
        prepared.plain(entry, "entry file")
    except prepared.PreparedError as exc:
        raise HTTPException(400, f"Nothing was written: {exc}") from None
    for store in stores or []:
        if prepared.is_absolute(entry) and is_within(entry, store):
            if not roots:
                raise _no_writable_folder()
            entry = os.path.join(roots[0], os.path.relpath(entry, store))
            body = body.model_copy(
                update={"provenance": body.provenance.model_copy(update={"entry": entry})}
            )
            break
    root = next((r for r in roots if prepared.is_absolute(entry) and is_within(entry, r)), None)
    if root is None:
        raise HTTPException(
            400,
            f"The prepared entry {entry} is not inside a Library folder "
            f"({', '.join(str(r) for r in roots) or 'none configured'}).",
        )
    folder = FilePath(entry).parent
    for path in (folder, FilePath(entry)):
        matched = in_ollama_store(path, stores)
        if matched is not None:
            raise HTTPException(
                409, ollama_store_refusal(path, matched, suffix="Nothing was written.")
            )
    if not prepared.inside(entry, root):
        # Through a linked folder that points out (library#20).
        raise HTTPException(
            400,
            f"The prepared entry {entry} is not inside the Library folder {root} once its "
            "links are followed. Nothing was written.",
        )
    target = folder / f"{body.name}{prepared.SUFFIX}"
    for path in (target, target.with_name(target.name + ".partial")):
        matched = in_ollama_store(path, stores)
        if matched is not None:
            raise HTTPException(
                409, ollama_store_refusal(path, matched, suffix="Nothing was written.")
            )
    written = prepared.written_entry(entry, folder)
    if not os.path.isfile(prepared.entry_path(target, written)):
        raise HTTPException(400, f"The prepared entry {entry} is not there. Nothing was written.")
    provenance = body.provenance.model_copy(
        update={
            "formatVersion": body.provenance.formatVersion or prepared.FORMAT_VERSION,
            "entry": written,
            "preparedAt": body.provenance.preparedAt or datetime.now(tz=UTC),
        }
    )
    # Every file the node lists is in the Library folder (library#20): a list
    # that leaves it is refused, so no such provenance file is ever written.
    try:
        prepared.listed_files(target, provenance, root)
    except prepared.PreparedError as exc:
        raise HTTPException(400, f"Nothing was written: {exc}") from None
    replace = target.exists()
    if replace and not prepared.replaces(target, provenance, written):
        raise HTTPException(
            409,
            f"{target} already exists and was not made by this preparation. Nothing was written.",
        )
    try:
        prepared.write(target, provenance, replace=replace)
    except FileExistsError:
        raise HTTPException(409, f"{target} appeared while it was written.") from None
    except OSError as exc:
        raise HTTPException(400, f"Could not write {target}: {exc}") from exc
    return target, root


@router.post("/{id}/prepared", response_model=Operation)
async def prepared_model(
    request: Request, id: str, body: PreparedRequest, node: str | None = Depends(assigned_agent)
) -> dict[str, Any]:
    """The node prepared the model (LS5): list it and go on with it."""
    jobs = journal(request)
    record = await asyncio.to_thread(jobs.get, id)
    jobs.verify_lease(record, node, body.lease)
    preparation = record["intent"].get("preparation")
    if record["step"] != "preparing" or not preparation:
        raise HTTPException(409, "Run is not preparing a model")
    if body.provenance.engine.value != preparation["engine"]:
        raise HTTPException(409, "Run prepares for another engine")
    config = request.app.state.config_store
    target, root = await asyncio.to_thread(
        _adopt, config.writable_roots(), body, config.ollama_roots()
    )
    store = request.app.state.state_store
    scans = getattr(request.app.state, "scan_manager", None)
    if scans is not None:
        await scans.wait()
    found = await asyncio.to_thread(prepared.model_from, target, root)
    model = prepared.link_sources([*store.list_models(), found])[-1]
    model = store.add_model(model, seen_at=datetime.now(tz=UTC))
    listed = model.model_dump(mode="json")

    def update(record: dict[str, Any]) -> None:
        jobs.verify_lease(record, node, body.lease)
        if record["step"] != "preparing":
            raise HTTPException(409, "Run is not preparing a model")
        if record.get("preparedFrom") is None:
            record["preparedFrom"] = record["model"]
        record["model"] = listed

    return public(await asyncio.to_thread(jobs.change, id, update))


# -------- a preparation's files, written by the library (LS10) --------


async def _preparing_folder(request: Request, id: str, node: str | None, lease: str) -> FilePath:
    """The Library folder the run's model is in, while its node prepares it
    under its lease (B105)."""
    jobs = journal(request)
    record = await asyncio.to_thread(jobs.get, id)
    jobs.verify_lease(record, node, lease)
    if record["step"] != "preparing" or not record["intent"].get("preparation"):
        raise HTTPException(409, "Run is not preparing a model")
    root = (record.get("model") or {}).get("root")
    config = request.app.state.config_store
    if root and any(normalize(r) == normalize(root) for r in config.ollama_roots()):
        # Ollama's store is never written to: what is prepared from its model goes to
        # the first writable folder.
        writable = config.writable_roots()
        if not writable:
            raise _no_writable_folder()
        return FilePath(writable[0])
    folder = next(
        (r for r in config.writable_roots() if root and normalize(r) == normalize(root)), None
    )
    if folder is None:
        raise HTTPException(
            409, f"The run's Library folder {root} is not one of the Library's folders now."
        )
    return FilePath(folder)


def _target(
    folder: FilePath, path: str, protected: Iterable[FilePath] = ()
) -> prepared_uploads.Target:
    try:
        return prepared_uploads.target(folder, path, tuple(protected))
    except prepared_uploads.UploadRefused as exc:
        raise HTTPException(exc.status, exc.detail) from None


async def _refused(call: Any, *args: Any) -> Any:
    try:
        return await asyncio.to_thread(call, *args)
    except prepared_uploads.UploadRefused as exc:
        raise HTTPException(exc.status, exc.detail) from None


@router.post("/{id}/files/state", response_model=PreparedFileState)
async def prepared_file_state(
    request: Request, id: str, body: PreparedFileRequest, node: str | None = Depends(assigned_agent)
) -> dict[str, Any]:
    """What the library holds of one file of the preparation: whole (its
    size and SHA-256), and what has arrived of a send not complete."""
    folder = await _preparing_folder(request, id, node, body.lease)
    found = _target(folder, body.path, request.app.state.config_store.ollama_roots())
    return {"path": body.path, **await _refused(prepared_uploads.state, found)}


@router.put(
    "/{id}/files",
    response_model=PreparedFileState,
    openapi_extra={
        "requestBody": {
            "required": True,
            "content": {
                "application/octet-stream": {"schema": {"type": "string", "format": "binary"}}
            },
        }
    },
)
async def prepared_file_chunk(
    request: Request,
    id: str,
    path: Annotated[str, Query(min_length=1, max_length=1024)],
    offset: Annotated[int, Query(ge=0)],
    lease: Annotated[str, Query()],
    node: str | None = Depends(assigned_agent),
) -> dict[str, Any]:
    """One chunk of a file of the preparation, at `offset`: what has arrived
    so far, or 0 to start the file again (B104)."""
    folder = await _preparing_folder(request, id, node, lease)
    found = _target(folder, path, request.app.state.config_store.ollama_roots())
    data = await _capped_body(request)
    received = await _refused(prepared_uploads.write, found, offset, data)
    return {"path": path, "sizeBytes": None, "sha256": None, "receivedBytes": received}


@router.post("/{id}/files/complete", response_model=PreparedFileState)
async def prepared_file_complete(
    request: Request,
    id: str,
    body: PreparedFileComplete,
    node: str | None = Depends(assigned_agent),
) -> dict[str, Any]:
    """Every byte is sent: checked against the size and SHA-256 the node
    states, then under its own name. Again for a file in place: no change."""
    folder = await _preparing_folder(request, id, node, body.lease)
    found = _target(folder, body.path, request.app.state.config_store.ollama_roots())
    held = await _refused(prepared_uploads.complete, found, body.sizeBytes, body.sha256)
    return {"path": body.path, **held}


async def _capped_body(request: Request) -> bytes:
    """The chunk, refused past what one may carry: a declared length before
    a byte is read, and what arrives as it is counted."""
    limit = prepared_uploads.MAX_CHUNK_BYTES
    declared = request.headers.get("content-length")
    too_large = HTTPException(413, f"A chunk carries at most {limit // (1024 * 1024)} MiB.")
    if declared is not None and declared.strip().isdigit() and int(declared) > limit:
        raise too_large
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > limit:
            raise too_large
        chunks.append(chunk)
    return b"".join(chunks)


async def advance_downloads(app: Any) -> None:
    """Persist intent before starting downloads; reconcile after every restart."""
    jobs: Journal = app.state.run_operations
    manager = app.state.download_manager
    while True:
        for record in await asyncio.to_thread(jobs.list, all_records=True, pending_only=True):
            try:
                intent = record["intent"]
                download_id = record["id"]
                if (
                    record["step"] == "cancelled"
                    and intent.get("download")
                    and not record.get("downloadCancelled")
                ):
                    if manager.get(download_id) is not None:
                        await manager.cancel(download_id)
                    await asyncio.to_thread(
                        jobs.change, record["id"], lambda r: r.update(downloadCancelled=True)
                    )
                    continue
                if record["step"] != "downloading":
                    continue
                download = manager.get(download_id)
                if download is None and intent.get("download"):
                    download = await manager.start(
                        DownloadSpec.model_validate(intent["download"]), download_id=download_id
                    )
                if download is None:
                    raise ValueError("The download was removed")
                # Only an operation's own transfer is resumed automatically.
                if (
                    download.state.value == "paused"
                    and intent.get("download")
                    and not record.get("downloadPaused")
                ):
                    # The listing can predate an operator's pause. Serialize
                    # recovery with pause/resume, and consult the current intent.
                    async with app.state.run_download_lock:
                        current = await asyncio.to_thread(jobs.get, record["id"])
                        download = manager.get(download_id)
                        if download is None:
                            raise ValueError("The download was removed")
                        if (
                            current["step"] == "downloading"
                            and not current.get("downloadPaused")
                            and download.state.value == "paused"
                        ):
                            download = await manager.resume(download_id)
                data = download.model_dump(mode="json")
                model = (
                    app.state.state_store.get_model(download.modelId) if download.modelId else None
                )

                def update(
                    r: dict[str, Any],
                    data: dict[str, Any] = data,
                    model: LibraryModel | None = model,
                ) -> None:
                    if r["step"] != "downloading":
                        return
                    r["download"] = data
                    if data["state"] in {"failed", "cancelled"}:
                        r.update(
                            step="failed",
                            failedStep="download",
                            error=data.get("message") or "Download failed",
                        )
                    elif model is not None and data["state"] == "done":
                        r.update(model=model.model_dump(mode="json"), step="checking")
                    elif data["state"] == "done":
                        since = r.setdefault("catalogueSince", jobs.clock())
                        if jobs.clock() - since > 120:
                            r.update(
                                step="failed",
                                failedStep="download",
                                error=(
                                    "The file downloaded but Library could not catalogue it. "
                                    "Scan the folder, then run it from Library."
                                ),
                            )

                await asyncio.to_thread(jobs.change, record["id"], update)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("run download %s: %s", record["id"], exc)
                message = str(exc)

                def failed(r: dict[str, Any], message: str = message) -> None:
                    if r["step"] == "downloading":
                        r.update(step="failed", failedStep="download", error=message)

                with suppress(Exception):
                    await asyncio.to_thread(
                        jobs.change,
                        record["id"],
                        failed,
                    )
        await asyncio.sleep(2)


async def set_download_pause(request: Request, download_id: str, *, paused: bool) -> None:
    """An explicit pause must survive restarts and override automatic recovery."""
    jobs = journal(request)
    for record in await asyncio.to_thread(jobs.list, pending_only=True):
        if (
            record["step"] == "downloading"
            and record["id"] == download_id
            and record["intent"].get("download")
        ):
            await asyncio.to_thread(
                jobs.change, record["id"], lambda r: r.update(downloadPaused=paused)
            )
