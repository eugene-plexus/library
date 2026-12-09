"""Fetching a model into a directory the operator chose.

## One job, N files

A split GGUF is two to nine files, a multimodal model is a quant plus a
projector, and a safetensors model is a directory of which nothing is
optional — `config.json` and the tokenizer files are as necessary as the
weights. "Download this model" is one operator action, so it is one
record with per-file progress inside it.

## The loop, proven end to end before it was written

    1. resolve   HEAD the resolve URL, no redirect following
    2. compare   X-Linked-ETag and X-Linked-Size against what we stored
    3. continue  Range: bytes=<size of .part>-      expect 206
    4. verify    digest over the whole finished file
    5. rename    .part -> final, atomically

Measured against the live hub: 13.6 MB in two legs with the connection
abandoned mid-stream, `Range: bytes=5242880-` answering 206, sha256
matching upstream's own digest, `.part` renamed. Step 2 is the one that
matters — see `_resume_offset`.

## The `.part` is ours; the finished file is the operator's

That single line decides the delete semantics. Cancelling removes the
`.part`, because that file only ever existed as a side effect of a job
just abandoned. Nothing here ever deletes a completed model file — the
same guarantee `DELETE /v1/models/{id}` makes. Pausing keeps the
`.part`, which is why pause and cancel are different verbs.

A `.part` in a scanned root is reported by the scan as
`incomplete_download`, the reason M2 shipped one milestone early for
exactly this.

## Retries are automatic; resume is what a retry does

A 40 GB transfer over a domestic link will meet a transient failure, and
treating that as terminal makes the feature useless. So a failed
transfer re-resolves and continues with backoff, up to a budget, and
only then goes `failed` with the attempt count visible.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import os
import shutil
import socket
import time
import uuid
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

import httpx

from . import operations, prepared
from . import paths as path_utils
from ._generated.models import (
    Download,
    DownloadFile,
    DownloadSpec,
    DownloadState,
    LibraryModel,
    ModelFileRole,
    ModelProfile,
    ModelStatus,
)
from .catalogue_sources import HubClients
from .hub import FileMetadata, HubClient, HubError, git_blob_sha1
from .scan_manager import ScanManager
from .store import StateStore

log = logging.getLogger(__name__)

PART_SUFFIX = ".part"

CHUNK_BYTES = 1024 * 1024

MAX_ATTEMPTS = 5
"""Transfer attempts per download before it goes `failed`. Each one
re-resolves upstream and continues from the bytes on disk, so five
attempts on a large file is five chances to survive a blip, not five
restarts."""

MAX_DIGEST_ATTEMPTS = 2
"""Attempts allowed when the failure was a *digest mismatch*, which is
a different kind of failure from a dropped connection: the bytes on disk
are wrong, so the partial is discarded and the retry starts clean. One
retry covers corruption in flight; beyond that the download is
re-fetching 40 GB to compute the same wrong hash, and upstream
disagreeing with its own published digest is not something more attempts
will fix."""

BACKOFF_SECONDS = (2, 5, 15, 45)

RATE_WINDOW_SECONDS = 10.0
"""Progress rate is measured over a trailing window rather than the
whole transfer: a job that stalled for a minute and then recovered
should read as fast again, because the number is there to tell an
operator whether it is moving *now*."""

DISK_HEADROOM_BYTES = 512 * 1024 * 1024
"""Refuse a download that would leave less than this free. Filling the
operator's disk to zero while fetching a model they can then not load is
a worse outcome than a legible refusal."""


class DownloadError(Exception):
    """A download could not be set up. Carries the status a route returns."""

    def __init__(self, message: str, *, status: int = 400, code: str | None = None) -> None:
        super().__init__(message)
        self.status = status
        self.code = code


class OwnerOnly(DownloadError):
    """library#25: what a download with an operations token may not write."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status=403, code="OwnerOnly")


def _already_there(path: Path, *, started_by_operations: bool = False) -> OwnerOnly:
    if started_by_operations:
        return OwnerOnly(
            f"{path} is already there, and a person with the Models power started this "
            "download, so it does not replace the file. Nothing was written. The owner can "
            "start the download again to replace it."
        )
    return OwnerOnly(
        f"Only the owner can download over {path}: a file is already there. "
        "Nothing was written. Choose another folder, or ask the owner."
    )


def _split(text: str) -> list[str]:
    """`text`'s parts as written, without its drive or UNC share, which is
    never a name (`C:` has a colon that is no stream)."""
    _, rest = os.path.splitdrive(text)
    return [part for part in rest.replace("\\", "/").split("/") if part]


def _parts_below(path: Path, root: Path) -> list[str]:
    """The parts of `path` below `root`, as written. Not `os.path.relpath`:
    it makes both absolute first, and on Windows that drops the very dots
    and spaces looked for. `root` is matched as written and normalized (a
    folder configured as `...\\side\\..\\models`), part by part and with the
    case folding paths use; a `path` under neither gives all its parts."""
    parts = _split(str(path))
    folded = [path_utils._case_fold(part) for part in parts]
    drive = path_utils._case_fold(os.path.splitdrive(str(path))[0])
    for base in (str(root), os.path.normpath(str(root))):
        if path_utils._case_fold(os.path.splitdrive(base)[0]) != drive:
            continue
        prefix = [path_utils._case_fold(part) for part in _split(base)]
        if folded[: len(prefix)] == prefix:
            return parts[len(prefix) :]
    return parts


def trailing_part(path: Path, root: Path) -> tuple[str, str] | None:
    """The first part of `path` below `root` that Windows would write under
    another name, and why: one that ends in a dot or a space (Windows drops
    them, so `x.eugene-prepared.json.` lands as `x.eugene-prepared.json` and
    `trusted ` as `trusted`), or one with a colon (Windows reads
    `a.gguf::$DATA` as the file `a.gguf` itself)."""
    for part in _parts_below(path, root):
        if part in (".", ".."):
            continue
        if part != part.rstrip(". "):
            return part, "it ends in a dot or a space, which Windows drops"
        if ":" in part:
            return part, "it has a colon, which Windows reads as a part of another file"
    return None


def refuse_trailing(path: Path, root: Path, *, restricted: bool) -> None:
    """A destination Windows would write under another name: refused for an
    operations token on every platform, and for anyone on Windows, before a
    byte moves and with that cause."""
    found = trailing_part(path, root)
    if found is None:
        return
    part, cause = found
    if restricted:
        raise OwnerOnly(
            f"Only the owner can download to {part!r} ({path}): {cause}, so the file "
            "could land under another name. Nothing was written."
        )
    if os.name == "nt":
        raise DownloadError(
            f"{part!r}: {cause}, so the file would land under another name ({path}). "
            "Change the name, and start the download again.",
            code="TrailingDotOrSpace",
        )


def refuse_for_operations(
    entries: list[DownloadFile],
    models: list[LibraryModel],
    root: Path,
    profiles: Iterable[ModelProfile] = (),
) -> None:
    """library#25 and library#26: a download started with an operations token
    never replaces a file that is already there, never writes at or inside the
    path of a model the Library lists that is not a file there now (a folder
    model, or a model listed missing or unreadable, which a scan would bring
    back with the owner's profiles), never writes at or inside any path named
    by a path flag on a saved profile with owner privileges (`trustRemoteCode`,
    non-empty `env`, or non-empty `extraArgs`), nor inside an engine's own
    prepared files, and never writes a file the Library would list as a
    prepared model (a provenance file names what the owner later runs) or the
    marker that hides a folder's models. Raises `OwnerOnly` naming the first."""
    folders = [
        (Path(model.path), model.displayName or model.name, model.status is not ModelStatus.present)
        for model in models
        if model.path and not os.path.isfile(model.path)
    ]
    protected_paths = operations.protected_profile_paths(profiles)
    for entry in entries:
        destination = Path(entry.destinationPath)
        refuse_trailing(destination, root, restricted=True)
        name = destination.name.rstrip(". ")
        if prepared.is_provenance(name) or name.lower() == prepared.ENGINE_FILES_MARKER:
            raise OwnerOnly(
                f"Only the owner can download {name}: the Library lists such a file as a "
                "prepared model, or as a folder of an engine's own files. Nothing was "
                "written. Ask the owner."
            )
        if os.path.lexists(destination):
            raise _already_there(destination)
        for folder, model_name, gone in folders:
            if path_utils.is_within(destination, folder) or path_utils.real_within(
                destination, folder
            ):
                # The Models power may Forget a missing entry (and its profiles).
                forget = " Or Forget the missing entry, then download again." if gone else ""
                raise OwnerOnly(
                    f"Only the owner can download into {folder}: it is the place of the "
                    f"model {model_name} in the Library. Nothing was written. Choose another "
                    f"folder, or ask the owner.{forget}"
                )
        for protected, profile_name in protected_paths:
            if path_utils.is_within(destination, protected) or path_utils.real_within(
                destination, protected
            ):
                raise OwnerOnly(
                    f"Only the owner can download into {protected}: the profile "
                    f"{profile_name!r} uses it. Nothing was written. Choose another "
                    "folder, or ask the owner."
                )
        for parent in destination.parents:
            if not path_utils.is_within(parent, root):
                break
            if (parent / prepared.ENGINE_FILES_MARKER).is_file():
                raise OwnerOnly(
                    f"Only the owner can download into {parent}: it holds an engine's own "
                    "prepared files. Nothing was written. Choose another folder, or ask "
                    "the owner."
                )


def _now() -> datetime:
    return datetime.now(tz=UTC)


def _role_for(path: str, *, index: int) -> ModelFileRole:
    name = PurePosixPath(path).name.lower()
    if "mmproj" in name:
        return ModelFileRole.projector
    if name.endswith(".gguf") and name.startswith(("mtp-", "draft-")):
        # A drafting companion (SD1), named as llama.cpp's own download
        # names an MTP file; the scan reads its tensors to be sure.
        return ModelFileRole.draft
    if name.endswith(".gguf") or name.endswith(".safetensors"):
        return ModelFileRole.weights if index == 0 else ModelFileRole.shard
    if name.endswith(".index.json"):
        return ModelFileRole.index
    if "tokenizer" in name or name in ("vocab.json", "merges.txt"):
        return ModelFileRole.tokenizer
    if name.endswith(".json") or name.endswith(".jinja"):
        return ModelFileRole.config
    return ModelFileRole.other


def _in_store(path: Path, stores: list[Path] | None) -> Path | None:
    """The Ollama store `path` is, or is inside, if any (CX9)."""
    return path_utils.in_ollama_store(path, stores)


def _refuse_store(path: Path, store: Path) -> DownloadError:
    return DownloadError(
        path_utils.ollama_store_refusal(path, store),
        status=409,
        code="ReadOnlyFolder",
    )


def resolve_destination(
    *,
    repo: str,
    roots: list[Path],
    root: str | None,
    subdirectory: str | None,
    layout: str,
    read_only: list[Path] | None = None,
) -> tuple[Path, Path]:
    """`(root, directory)` for a download, never in or inside a `read_only` store.

    The check is on the directory it comes to, not on the root named: a store can
    sit inside a writable folder, and `subdirectory` can lead into it.
    """
    chosen, directory = _resolve_destination(
        repo=repo,
        roots=roots,
        root=root,
        subdirectory=subdirectory,
        layout=layout,
        read_only=read_only,
    )
    store = _in_store(directory, read_only)
    if store is not None:
        raise _refuse_store(directory, store)
    return chosen, directory


def _resolve_destination(
    *,
    repo: str,
    roots: list[Path],
    root: str | None,
    subdirectory: str | None,
    layout: str,
    read_only: list[Path] | None = None,
) -> tuple[Path, Path]:
    """`(root, directory)` for a download. Refuses anything outside a root.

    Root must be one of the configured model roots: this component will
    not write into a directory the operator did not nominate, which is
    the whole of the rule the milestone exists to honour. The default is
    the first configured root, which the `path_list` config type has
    promised since M2.

    `roots` are the folders that may be written; `read_only` are the ones that
    may not (an Ollama store, CX9), so a download that names one is refused
    with that reason rather than as an unknown folder.
    """
    if root is not None and (store := _in_store(Path(root), read_only)) is not None:
        raise _refuse_store(Path(root), store)
    if root is not None and any(path_utils.same_path(r, root) for r in read_only or []):
        raise DownloadError(
            f"{root} is an Ollama model store. Ollama manages the files in it and the Library "
            "never writes there, so a download cannot land in it. Choose another folder.",
            status=409,
            code="ReadOnlyFolder",
        )
    if not roots:
        # Where, precisely, and on which machine. The first operator to hit
        # this was browsing from a GPU worker while the library ran in a
        # container on a NAS, and could not tell which host's directory the
        # setting wanted. It wants this host's.
        raise DownloadError(
            "No model directories are configured, so there is nowhere to put a download. "
            "Add one under Config → Library → Model directories (`modelRoots`). Those are "
            f"paths on the machine the library runs on ({socket.gethostname()}) — inside its "
            "container, if it runs in one — and downloads land in the first of them.",
            status=409,
            code="NoRootsConfigured",
        )

    if root is None:
        chosen = roots[0]
    else:
        match = next((r for r in roots if path_utils.same_path(r, root)), None)
        if match is None:
            configured = ", ".join(str(r) for r in roots)
            raise DownloadError(
                f"{root!r} is not one of this library's configured model directories "
                f"({configured}). Downloads only ever land in a directory you nominated.",
                code="UnknownRoot",
            )
        chosen = match

    if subdirectory:
        # The sibling check `resolve_file` below exists to match. If you
        # are adding a third field that joins onto a destination, it
        # needs one too.
        candidate = (chosen / subdirectory).expanduser()
        if not path_utils.is_within(candidate, chosen):
            raise DownloadError(
                f"{subdirectory!r} resolves outside {chosen}. A download destination has "
                "to stay inside the root it names.",
                code="PathTraversal",
            )
        return chosen, candidate

    if layout == "flat":
        return chosen, chosen

    owner, _, name = repo.partition("/")
    if not name:
        return chosen, chosen / owner
    return chosen, chosen / owner / name


def resolve_file(
    *, directory: Path, root: Path, name: str, read_only: list[Path] | None = None
) -> Path:
    """Where one file of a download lands. Refuses anything outside `root`.

    **The rule is calling #3 and it was stated rather than enforced.**
    `resolve_destination` above `is_within`-checks `subdirectory`; its
    sibling field `filename` was joined onto the resolved directory two
    functions later with nothing in between, so a single-file spec could
    name a destination anywhere this process can write. Review §6.2 #14;
    roadmap R1.2. A rule the product does not enforce is a slogan, and
    this is the one the product calls non-negotiable.

    **Every file, not just the renamed one.** The check is on the
    resolved path rather than on the shape of a field, so the upstream
    repo path gets it by the same line — and a future field that joins
    onto a destination gets it by calling this.

    **Refused, never sanitised.** A silently renamed file is worse than
    a 400: the operator asked for a name and got a different one, and
    either finds out when a runtime points at a path that is not there,
    or does not find out and keeps a library whose names no longer say
    what is in them. `PathTraversal` is the code `resolve_destination`
    already uses, so no caller needs a new case.

    Note `..` is not itself the subject: a name that climbs out and back
    in is fine, because the question is where the bytes land. Checking
    the spelling instead would refuse a legitimate name and still miss
    an absolute one, which discards everything to its left in a join and
    needs no `..` at all.
    """
    if not name or not name.strip():
        raise DownloadError(
            "A download file needs a name. An empty one resolves to the directory itself.",
            code="PathTraversal",
        )
    # `os.path.normpath`, not `path_utils.normalize`: that one
    # case-folds for identity comparison, and this value is stored and
    # shown -- a Windows install would get its model files renamed to
    # lowercase by the fix for a path bug. Not `resolve()` either, which
    # follows symlinks (see `paths.py`'s module docstring).
    candidate = Path(os.path.normpath((directory / name).expanduser()))
    if not path_utils.is_within(candidate, root) or path_utils.same_path(candidate, directory):
        raise DownloadError(
            f"{name!r} resolves outside {root}. A download only ever writes inside the "
            "model directory it names -- your model files stay where you put them, so a "
            "name that leaves the folder is refused rather than quietly changed.",
            code="PathTraversal",
        )
    store = _in_store(candidate, read_only)
    if store is not None:
        raise _refuse_store(candidate, store)
    return candidate


def written_name(repo_path: str, *, keep_folders: bool) -> str:
    """The name a file of a download is written under, relative to the
    destination: its repo path when the download keeps folders (row 67a-2),
    else its name alone, as every download before did. `resolve_file` still
    checks where either lands."""
    if keep_folders:
        return str(PurePosixPath(repo_path))
    return PurePosixPath(repo_path).name


def refuse_name_collisions(files: list[str], *, keep_folders: bool) -> None:
    """Two files of one download that would land on one path, refused
    before a byte moves and naming both (row 67a-2): a diffusers folder's
    `unet/config.json` and `vae/config.json` would otherwise overwrite each
    other. Compared as names are on Windows and macOS (case folded)."""
    seen: dict[str, str] = {}
    for repo_path in files:
        key = written_name(repo_path, keep_folders=keep_folders).casefold()
        first = seen.get(key)
        if first is not None and first != repo_path:
            hint = (
                ""
                if keep_folders
                else " Download them with keepFolders, so each keeps its folder from the repo."
            )
            raise DownloadError(
                f"{first} and {repo_path} would be written to the same file in one "
                f"download. Nothing was written.{hint}",
                code="NameCollision",
            )
        seen[key] = repo_path


def _part_path(destination: Path) -> Path:
    return destination.with_name(destination.name + PART_SUFFIX)


async def _hash_file(path: Path, algorithm: str) -> str:
    """Digest a finished file off the request path.

    A 40 GB sha256 is tens of seconds of CPU, so it runs in a worker
    thread: the event loop is answering progress polls for this very
    download while this happens.
    """

    def run() -> str:
        if algorithm == "git-blob-sha1":
            # Git's blob hash needs the length in the prefix, so this is
            # a two-pass read for the small non-LFS sidecars — which is
            # free, because they are kilobytes.
            return git_blob_sha1(path.read_bytes())
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(CHUNK_BYTES), b""):
                digest.update(block)
        return digest.hexdigest()

    return await asyncio.to_thread(run)


class DownloadJob:
    """One download's mutable state, and the transfer that advances it."""

    def __init__(
        self,
        *,
        record: Download,
        files: list[FileMetadata],
        client: HubClient | Callable[[], HubClient],
        store: StateStore,
        scan_manager: ScanManager | None,
        guard: Callable[[Path], None] | None = None,
    ) -> None:
        self.record = record
        self.metadata = {f.path: f for f in files}
        # A callable since LS4: the hub this record names, resolved from live
        # config at each use, so a token saved mid-download reaches the next
        # file and a source removed since says so rather than using another.
        self._get_client = client if callable(client) else (lambda: client)
        self._store = store
        self._scan_manager = scan_manager
        self._guard = guard or (lambda path: None)
        #: library#25: a person with the Models power started it. Stored with
        #: the record (`StateStore.started_by_operations`), so it holds after
        #: a restart and whoever resumes it: it never replaces a file.
        self.started_by_operations = False
        #: Resumed with an operations token: the run that resume starts. Every
        #: resume sets it, so the owner's next resume is the owner's again.
        self.restricted_run = False
        self.task: asyncio.Task[None] | None = None
        self._samples: list[tuple[float, int]] = []

    @property
    def _client(self) -> HubClient:
        return self._get_client()

    # -- progress ---------------------------------------------------------

    def _observe(self, total: int) -> None:
        """Record a progress sample and refresh rate and ETA."""
        now = time.perf_counter()
        self._samples.append((now, total))
        while len(self._samples) > 2 and now - self._samples[0][0] > RATE_WINDOW_SECONDS:
            self._samples.pop(0)

        self.record.bytesDownloaded = total
        if len(self._samples) >= 2:
            (t0, b0), (t1, b1) = self._samples[0], self._samples[-1]
            elapsed = t1 - t0
            if elapsed > 0.5 and b1 > b0:
                rate = (b1 - b0) / elapsed
                self.record.bytesPerSecond = rate
                remaining = (self.record.bytesTotal or 0) - total
                self.record.etaSeconds = int(remaining / rate) if rate > 0 and remaining > 0 else 0

    def _sum_downloaded(self) -> int:
        return sum(f.bytesDownloaded or 0 for f in self.record.files)

    # -- the transfer -------------------------------------------------------

    async def run(self) -> None:
        """Transfer every file, verify each, then find the library entry.

        Cancellation propagates: `pause` and `cancel` both cancel this
        task and then decide what happens to the `.part` files.
        """
        attempt = 0
        digest_attempts = 0
        while True:
            attempt += 1
            self.record.attempts = attempt
            try:
                await self._transfer_all()
            except asyncio.CancelledError:
                raise
            except DownloadError as exc:
                self._fail(str(exc), code=exc.code)
                return
            except HubError as exc:
                # Upstream said no in a way that says why. A gated repo
                # or a deleted file will not succeed on a retry, so
                # those stop immediately with the reason intact.
                if exc.status in (400, 403, 404, 409):
                    self._fail(str(exc), code=exc.code)
                    return
                if exc.code == "DigestMismatch":
                    digest_attempts += 1
                    if digest_attempts >= MAX_DIGEST_ATTEMPTS:
                        self._fail(str(exc), code=exc.code)
                        return
                    # The bytes on disk are wrong, so keeping them and
                    # resuming would compute the same wrong hash again.
                    try:
                        self._discard_partials()
                    except DownloadError as refused:
                        self._fail(str(refused), code=refused.code)
                        return
                elif attempt >= MAX_ATTEMPTS:
                    self._fail(str(exc), code=exc.code)
                    return
                await self._backoff(attempt, str(exc))
                continue
            except (httpx.HTTPError, OSError) as exc:
                if attempt >= MAX_ATTEMPTS:
                    self._fail(
                        f"{exc}. Gave up after {attempt} attempts; the bytes already "
                        "fetched are kept, so resuming continues from there.",
                    )
                    return
                await self._backoff(attempt, str(exc))
                continue
            break

        # Consumers stop following a finished transfer. Keep it active until the
        # scan has supplied the model id needed by Run (or an actionable reason).
        self.record.state = DownloadState.verifying
        self.record.message = "Adding to your Library"
        self.record.etaSeconds = 0
        await self._locate_model()
        self.record.state = DownloadState.done
        self.record.finishedAt = _now()

    async def _backoff(self, attempt: int, reason: str) -> None:
        delay = BACKOFF_SECONDS[min(attempt - 1, len(BACKOFF_SECONDS) - 1)]
        self.record.message = (
            f"attempt {attempt} failed ({reason}); retrying in {delay}s from "
            f"{self._sum_downloaded():,} bytes"
        )
        log.warning("download %s: %s", self.record.id, self.record.message)
        await asyncio.sleep(delay)

    def _discard_partials(self) -> None:
        """Throw away every partial file and start the next attempt clean.

        Only for a verification failure: for a dropped connection the
        bytes on disk are good and discarding them would turn a blip
        into a full re-download.
        """
        for entry in self.record.files:
            if entry.state is DownloadState.done:
                continue
            part = _part_path(Path(entry.destinationPath))
            if part.exists():
                with contextlib.suppress(OSError):
                    self._guard(part)
                    part.unlink()
            entry.bytesDownloaded = 0
            entry.state = DownloadState.queued

    def _fail(self, reason: str, *, code: str | None = None) -> None:
        self.record.state = DownloadState.failed
        self.record.error = reason
        self.record.errorCode = code
        self.record.finishedAt = _now()
        log.error("download %s failed: %s", self.record.id, reason)

    async def _transfer_all(self) -> None:
        self.record.state = DownloadState.resolving
        self.record.message = "resolving upstream"
        self.record.error = None
        self.record.errorCode = None

        for entry in self.record.files:
            if entry.state is DownloadState.done:
                continue
            await self._transfer_one(entry)

        self.record.state = DownloadState.verifying

    async def _transfer_one(self, entry: DownloadFile) -> None:
        destination = Path(entry.destinationPath)
        part = _part_path(destination)
        self._guard(destination)
        self._guard(part)
        destination.parent.mkdir(parents=True, exist_ok=True)

        if (
            destination.exists()
            and entry.sizeBytes
            and destination.stat().st_size == entry.sizeBytes
        ):
            # Already there at the right size. Verified below rather than
            # trusted, then left exactly as found: re-fetching a file the
            # operator already has is the one thing this whole component
            # is meant to avoid.
            entry.bytesDownloaded = entry.sizeBytes
            await self._verify(entry, destination)
            return

        resolved = await self._client.head_file(
            repo=self.record.repo,
            revision=self.record.resolvedCommit or self.record.revision or "main",
            path=entry.path,
        )
        offset = await self._resume_offset(entry, part, resolved.sha256)
        if resolved.sha256:
            # Authoritative at transfer time. The tree API's digest was
            # read when the download was created, and a file replaced
            # upstream since then would otherwise be verified against
            # the hash of the file that used to be there -- which can
            # never pass, however many times it is retried.
            entry.sha256 = resolved.sha256
        if resolved.size and entry.sizeBytes != resolved.size:
            entry.sizeBytes = resolved.size
            self.record.bytesTotal = sum(f.sizeBytes or 0 for f in self.record.files)

        self.record.state = DownloadState.downloading
        self.record.message = f"downloading {PurePosixPath(entry.path).name}"
        entry.state = DownloadState.downloading

        mode = "ab" if offset else "wb"
        base = self._sum_downloaded() - (entry.bytesDownloaded or 0) + offset
        async with self._client.stream(
            repo=self.record.repo,
            revision=self.record.resolvedCommit or self.record.revision or "main",
            path=entry.path,
            first=offset or None,
        ) as response:
            if response.status_code >= 400:
                await response.aread()
                raise HubError(
                    f"Upstream returned {response.status_code} for {entry.path}.",
                    status=502 if response.status_code >= 500 else response.status_code,
                    code=response.headers.get("X-Error-Code"),
                )
            if offset and response.status_code != 206:
                # The server ignored the Range header and is sending the
                # whole file. Appending it to what is on disk would
                # produce a plausible-sized corrupt file, so start over.
                log.warning(
                    "download %s: upstream ignored Range for %s; restarting the file",
                    self.record.id,
                    entry.path,
                )
                offset = 0
                mode = "wb"
                base = self._sum_downloaded() - (entry.bytesDownloaded or 0)

            written = offset
            self._guard(part)
            with part.open(mode) as handle:
                async for chunk in response.aiter_bytes(CHUNK_BYTES):
                    handle.write(chunk)
                    written += len(chunk)
                    entry.bytesDownloaded = written
                    self._observe(base + written - offset)

        entry.bytesDownloaded = written
        await self._verify(entry, destination, part=part)

    async def _resume_offset(
        self, entry: DownloadFile, part: Path, remote_digest: str | None
    ) -> int:
        """How many bytes on disk can be kept.

        **The load-bearing step.** When the remote digest disagrees with
        what this download recorded, upstream has replaced the file —
        publishers requantize under the same filename — and appending the
        tail of the new file to the head of the old one yields exactly
        the right number of bytes and a corrupt model. The only correct
        move is to discard the partial and say so.
        """
        if not part.exists():
            return 0

        have = part.stat().st_size
        if have == 0:
            return 0

        expected = entry.sha256 or self.metadata.get(entry.path, FileMetadata(entry.path, 0)).sha256
        if expected and remote_digest and expected != remote_digest:
            log.warning(
                "download %s: %s changed upstream (%s -> %s); discarding %d partial bytes",
                self.record.id,
                entry.path,
                expected[:12],
                remote_digest[:12],
                have,
            )
            self._guard(part)
            part.unlink(missing_ok=True)
            entry.sha256 = remote_digest
            entry.bytesDownloaded = 0
            self.record.restartedFromZero = True
            self.record.message = (
                f"{PurePosixPath(entry.path).name} was replaced upstream since this "
                "download started, so the partial file was discarded and it is being "
                "fetched again from the beginning."
            )
            return 0

        if entry.sizeBytes and have > entry.sizeBytes:
            # More on disk than the file has bytes: a previous run wrote
            # something else here. Not resumable in any safe sense.
            log.warning(
                "download %s: %s is larger than expected; starting over",
                self.record.id,
                part.name,
            )
            self._guard(part)
            part.unlink(missing_ok=True)
            return 0

        entry.bytesDownloaded = have
        return have

    async def _verify(
        self, entry: DownloadFile, destination: Path, *, part: Path | None = None
    ) -> None:
        """Digest, then rename. Never the other way round.

        A file that fails stays a `.part` with the record in `failed`,
        so nothing that exists at `destinationPath` was written
        unverified — and a failed verification is never silently retried
        into the same bytes.
        """
        source = part if part is not None else destination
        # `entry.sha256` is kept current from the HEAD that preceded this
        # transfer; the tree metadata is the fallback and the only source
        # for the non-LFS sidecars, which have a git blob hash instead.
        digest: tuple[str, str] | None = None
        if entry.sha256:
            digest = ("sha256", entry.sha256)
        else:
            meta = self.metadata.get(entry.path)
            digest = meta.digest if meta else None

        if digest is None:
            # Upstream published no digest for this file. Size is the
            # only check available, and the record says as much rather
            # than claiming a verification that did not happen.
            entry.verified = False
            if entry.sizeBytes and source.stat().st_size != entry.sizeBytes:
                raise HubError(
                    f"{entry.path} finished at {source.stat().st_size} bytes, expected "
                    f"{entry.sizeBytes}.",
                )
            log.info(
                "download %s: %s has no upstream digest; size checked only",
                self.record.id,
                entry.path,
            )
        else:
            self.record.state = DownloadState.verifying
            self.record.message = f"verifying {PurePosixPath(entry.path).name}"
            algorithm, expected = digest
            actual = await self._hash(source, algorithm)
            if actual != expected:
                entry.error = (
                    f"{algorithm} mismatch: upstream says {expected}, the downloaded file "
                    f"is {actual}. The partial file is kept for inspection and was not "
                    "moved into place."
                )
                entry.state = DownloadState.failed
                raise HubError(entry.error, status=502, code="DigestMismatch")
            entry.verified = True

        if part is not None:
            self._guard(part)
            self._guard(destination)
            restricted = self.started_by_operations or self.restricted_run
            if restricted and os.path.lexists(destination):
                # Appeared since the download started (library#25).
                raise _already_there(destination, started_by_operations=self.started_by_operations)
            os.replace(part, destination)
        entry.state = DownloadState.done

    async def _hash(self, path: Path, algorithm: str) -> str:
        return await _hash_file(path, algorithm)

    async def _locate_model(self) -> None:
        """Scan the library so the new model becomes a library entry.

        This is what closes discovery -> download -> library -> profile
        -> launch without the UI polling for a model to appear. The scan
        is incremental, so the cost is a stat per known file plus one
        header read for what just arrived.
        """
        if self._scan_manager is None:
            self.record.message = (
                "Downloaded. Scan the Library to make this model available to run."
            )
            return

        try:
            if not self._scan_manager.running:
                await self._scan_manager.start()
            await self._scan_manager.wait()
        except Exception as exc:  # a scan failure must not fail the download
            log.warning("download %s: post-download scan did not run (%s)", self.record.id, exc)
            self.record.message = f"Downloaded, but the Library scan failed: {exc}"

        if self.refresh_model_id():
            return
        if self.record.message == "Adding to your Library":
            self.record.message = (
                "Downloaded, but the Library has not recognized a runnable model. "
                "Scan the Library again or inspect the downloaded files."
            )
        log.info("download %s: no library entry matched yet", self.record.id)

    def save_profile(self) -> bool:
        """Save the profile the download carries (row 67a-2) for the model it
        became, once: a profile of that name already on the model is kept.
        A failure is the record's message, never a failed download. True when
        the record changed."""
        spec = self.record.profile
        if spec is None or not self.record.modelId:
            return False
        model_id = self.record.modelId
        try:
            if not any(p.name == spec.name for p in self._store.list_profiles(model_id)):
                self._store.create_profile(model_id, spec)
        except (ValueError, OSError) as exc:
            self.record.message = f"Ready to run. The profile {spec.name!r} was not saved: {exc}"
            log.warning("download %s: profile not saved (%s)", self.record.id, exc)
        self.record.profile = None
        return True

    def refresh_model_id(self) -> bool:
        """Reconnect a finished download after a later successful Library scan."""
        if self.record.modelId:
            return self.save_profile()
        weights = next(
            (f for f in self.record.files if f.role is ModelFileRole.weights),
            self.record.files[0] if self.record.files else None,
        )
        if weights is None:
            return False
        target = Path(weights.destinationPath)
        # A safetensors model is a directory; a GGUF is the file itself.
        for candidate in (target, target.parent):
            found = self._store.find_by_path(str(candidate))
            if found is not None:
                self.record.modelId = found.id
                self.record.message = "Ready to run"
                self.save_profile()
                return True
        return False


class DownloadManager:
    """The collection, the queue, and the concurrency cap.

    A collection rather than M1's singleton install: several downloads
    can be queued, and `maxConcurrentDownloads` decides how many
    transfer at once. The default is 1 — two 40 GB fetches sharing one
    link both finish later than one after the other, and the progress
    bar people watch is the one they started first.
    """

    def __init__(
        self,
        *,
        client: HubClient | None = None,
        clients: HubClients | None = None,
        store: StateStore,
        scan_manager: ScanManager | None,
        roots: Callable[[], list[Path]],
        layout: Callable[[], str],
        concurrency: Callable[[], int],
        read_only_roots: Callable[[], list[Path]] | None = None,
    ) -> None:
        if clients is None and client is None:
            raise ValueError("a download manager needs a hub client or the hub sources")
        self._clients = clients
        self._single = client
        self._store = store
        self._scan_manager = scan_manager
        self._roots = roots
        self._read_only_roots = read_only_roots or (lambda: [])
        self._layout = layout
        self._concurrency = concurrency
        self._jobs: dict[str, DownloadJob] = {}
        self._lock = asyncio.Lock()

        for record in store.list_downloads():
            job = DownloadJob(
                record=record,
                files=[],
                client=self._client_of(record.source),
                store=store,
                scan_manager=scan_manager,
                guard=self._guard_path,
            )
            job.started_by_operations = store.started_by_operations(record.id)
            self._jobs[record.id] = job

    def _resolve(self, source: str | None) -> tuple[str | None, HubClient]:
        """The hub a download names (LS4), or the default, and its id; raises
        `SourceProblem` (a `HubError`) naming why it cannot be used."""
        if self._clients is None:
            assert self._single is not None
            return source, self._single
        hub, client = self._clients.resolve(source)
        return hub.id, client

    def _client_of(self, source: str | None) -> Callable[[], HubClient]:
        return lambda: self._resolve(source)[1]

    def _guard_path(self, path: Path) -> None:
        store = _in_store(path, self._read_only_roots())
        if store is not None:
            raise _refuse_store(path, store)
        if not any(
            path_utils.is_within(path, root) and path_utils.real_within(path, root)
            for root in self._roots()
        ):
            raise DownloadError(f"{path} is outside a writable Library folder.", status=409)
        if path.exists() and path.stat().st_nlink > 1:
            raise DownloadError(
                f"{path} shares its bytes with another file. Nothing was written.", status=409
            )

    # -- reporting ----------------------------------------------------------

    def records(self) -> list[Download]:
        """Every record, newest first.

        Named `records` rather than `list`: a method called `list` on a
        class shadows the builtin for every annotation inside that
        class body, which silently turned `list[str]` into a reference
        to this method.
        """
        for job in self._jobs.values():
            self._refresh_finished(job)
        return sorted(
            (job.record for job in self._jobs.values()),
            key=lambda r: r.startedAt or _now(),
            reverse=True,
        )

    def get(self, download_id: str) -> Download | None:
        job = self._jobs.get(download_id)
        if job:
            self._refresh_finished(job)
        return job.record if job else None

    def _refresh_finished(self, job: DownloadJob) -> None:
        if job.record.state is DownloadState.done and job.refresh_model_id():
            self._persist(job.record)

    def _persist(self, record: Download) -> None:
        self._store.put_download(record)

    # -- starting -----------------------------------------------------------

    async def start(
        self, spec: DownloadSpec, *, download_id: str | None = None, restricted: bool = False
    ) -> Download:
        """Create a record, resolve its destination, and queue it.

        The destination is resolved and reported **before a byte
        moves** — the operator can see where their model is going while
        there is still time to change it.

        `restricted`: started with an operations token (library#25,
        `refuse_for_operations`).
        """
        if download_id is not None and (existing := self.get(download_id)) is not None:
            return existing
        if not spec.files:
            raise DownloadError("A download needs at least one file to fetch.")

        root, directory = resolve_destination(
            repo=spec.repo,
            roots=self._roots(),
            root=spec.root,
            subdirectory=spec.subdirectory,
            layout=self._layout(),
            read_only=self._read_only_roots(),
        )

        # Before the network: a folder or a name Windows writes under another
        # name gets that cause now, not "outside a writable folder" later.
        refuse_trailing(directory, root, restricted=restricted)
        if spec.filename:
            refuse_trailing(directory / spec.filename, root, restricted=restricted)

        if spec.filename and len(spec.files) > 1:
            raise DownloadError(
                "`filename` renames a single file, and this download has "
                f"{len(spec.files)} of them. Renaming one shard of a set breaks the set, "
                "so the upstream names are kept.",
            )
        # Row 67a-2: before the network, naming both files.
        refuse_name_collisions(list(spec.files), keep_folders=bool(spec.keepFolders))

        # Before the network, not after: a name that cannot be written
        # should not cost a round trip to learn about, and a refusal
        # that arrives after `_file_metadata` is a refusal an operator
        # waits for.
        if spec.filename:
            resolve_file(
                directory=directory,
                root=root,
                name=spec.filename,
                read_only=self._read_only_roots(),
            )
        elif spec.keepFolders:
            # Row 67a-2: a kept folder path joins the destination like a
            # chosen name does, so it is checked before the network too.
            for repo_path in spec.files:
                resolve_file(
                    directory=directory,
                    root=root,
                    name=written_name(repo_path, keep_folders=True),
                    read_only=self._read_only_roots(),
                )

        revision = spec.revision or "main"
        # The hub, resolved once and recorded, so a resume asks the same one
        # even after the sources are reordered.
        source, client = self._resolve(spec.source)
        metadata = await self._file_metadata(client, spec.repo, revision, list(spec.files))
        commit = await self._pin_commit(client, spec.repo, revision, list(spec.files))

        entries: list[DownloadFile] = []
        for index, repo_path in enumerate(spec.files):
            meta = metadata[repo_path]
            name = (
                spec.filename
                if spec.filename
                else written_name(repo_path, keep_folders=bool(spec.keepFolders))
            )
            entries.append(
                DownloadFile(
                    path=repo_path,
                    destinationPath=str(
                        resolve_file(
                            directory=directory,
                            root=root,
                            name=name,
                            read_only=self._read_only_roots(),
                        )
                    ),
                    sizeBytes=meta.size,
                    bytesDownloaded=0,
                    state=DownloadState.queued,
                    sha256=meta.sha256,
                    role=_role_for(repo_path, index=index),
                )
            )

        if restricted:
            refuse_for_operations(
                entries,
                self._store.list_models(),
                root,
                profiles=self._store.all_profiles(),
            )
        for entry in entries:
            refuse_trailing(Path(entry.destinationPath), root, restricted=False)
        total = sum(e.sizeBytes or 0 for e in entries)
        self._check_disk(directory, total)

        record = Download(
            id=download_id or uuid.uuid4().hex[:12],
            state=DownloadState.queued,
            repo=spec.repo,
            source=source,
            revision=revision,
            resolvedCommit=commit,
            root=str(root),
            destinationDirectory=str(directory),
            files=entries,
            bytesTotal=total,
            bytesDownloaded=0,
            attempts=0,
            startedAt=_now(),
            message=f"queued; {len(entries)} file(s) into {directory}",
            profile=spec.profile,
        )

        job = DownloadJob(
            record=record,
            files=list(metadata.values()),
            client=self._client_of(source),
            store=self._store,
            scan_manager=self._scan_manager,
            guard=self._guard_path,
        )
        job.started_by_operations = restricted
        async with self._lock:
            if download_id is not None and (existing := self.get(download_id)) is not None:
                return existing
            self._check_conflicts(entries)
            self._jobs[record.id] = job
            self._store.put_download(record, operations=restricted)
            self._maybe_start_locked()
        return record

    async def _file_metadata(
        self, client: HubClient, repo: str, revision: str, wanted: list[str]
    ) -> dict[str, FileMetadata]:
        """Sizes and digests for the requested files, from the tree API.

        One call for the whole repo rather than a HEAD per file: the
        tree is where sizes and `lfs.oid` live, and a 30-file repo would
        otherwise cost 30 requests against the resolver budget.
        """
        tree = await client.tree(repo, revision=revision)
        by_path = {f.path: f for f in tree}
        missing = [p for p in wanted if p not in by_path]
        if missing:
            raise DownloadError(
                f"{repo} at {revision} does not contain: {', '.join(missing)}. The file "
                "list comes from the catalogue detail response; a repo re-uploaded since "
                "then may have renamed things.",
                status=404,
                code="FileNotInRepo",
            )
        return {p: by_path[p] for p in wanted}

    async def _pin_commit(
        self, client: HubClient, repo: str, revision: str, files: list[str]
    ) -> str | None:
        """Resolve `main` to a commit and hold it for the whole download.

        `main` moves — repos are requantized and re-uploaded under the
        same filenames — so a transfer that starts on today's `main` and
        resumes next week against a moved branch would splice two
        different files together. Fetching by commit makes that
        impossible rather than merely detectable.
        """
        try:
            resolved = await client.head_file(repo=repo, revision=revision, path=files[0])
        except HubError as exc:
            if exc.status in (403, 404):
                raise
            log.warning("could not pin a commit for %s@%s (%s)", repo, revision, exc)
            return None
        return resolved.commit

    def _check_disk(self, directory: Path, needed: int) -> None:
        probe = directory
        while not probe.exists() and probe.parent != probe:
            probe = probe.parent
        try:
            free = shutil.disk_usage(probe).free
        except OSError as exc:
            log.warning("could not read free space on %s (%s)", probe, exc)
            return
        if needed and free < needed + DISK_HEADROOM_BYTES:
            raise DownloadError(
                f"This download needs {needed / 1024**3:.1f} GiB and {probe} has "
                f"{free / 1024**3:.1f} GiB free. Refusing rather than filling the disk: "
                "a model that arrives on a full disk cannot be loaded anyway.",
                status=507,
                code="InsufficientStorage",
            )

    def _check_conflicts(self, entries: list[DownloadFile]) -> None:
        """Refuse a second download writing the same destination.

        Two jobs appending to one `.part` interleave their bytes and
        produce a file of the right length that fails verification, with
        nothing in either record explaining why.
        """
        active = {
            f.destinationPath
            for job in self._jobs.values()
            if job.record.state
            not in (DownloadState.done, DownloadState.failed, DownloadState.cancelled)
            for f in job.record.files
        }
        clash = [e.destinationPath for e in entries if e.destinationPath in active]
        if clash:
            raise DownloadError(
                f"Another download is already writing {clash[0]}. Wait for it, or cancel it first.",
                status=409,
                code="DestinationBusy",
            )

    def _maybe_start_locked(self) -> None:
        """Promote queued jobs up to the concurrency cap."""
        limit = max(1, self._concurrency())
        running = sum(
            1 for job in self._jobs.values() if job.task is not None and not job.task.done()
        )
        for job in sorted(self._jobs.values(), key=lambda j: j.record.startedAt or _now()):
            if running >= limit:
                return
            if job.record.state is not DownloadState.queued:
                continue
            if job.task is not None and not job.task.done():
                continue
            job.task = asyncio.create_task(self._supervise(job))
            running += 1

    async def _supervise(self, job: DownloadJob) -> None:
        try:
            await job.run()
        except asyncio.CancelledError:
            # pause/cancel set the state before cancelling, so there is
            # nothing to decide here.
            raise
        except Exception as exc:  # a job must never take the process down
            log.exception("download %s crashed", job.record.id)
            job.record.state = DownloadState.failed
            job.record.error = str(exc)
            job.record.finishedAt = _now()
        finally:
            self._persist(job.record)
            async with self._lock:
                self._maybe_start_locked()

    # -- control ------------------------------------------------------------

    async def pause(self, download_id: str) -> Download:
        job = self._require(download_id)
        if job.record.state in (DownloadState.done, DownloadState.cancelled):
            raise DownloadError(f"This download is already {job.record.state.value}.", status=409)
        await self._stop(job)
        job.record.state = DownloadState.paused
        job.record.message = (
            f"paused at {job.record.bytesDownloaded or 0:,} of "
            f"{job.record.bytesTotal or 0:,} bytes; the partial files are kept and will "
            "show up in the next scan as incomplete downloads"
        )
        self._persist(job.record)
        return job.record

    async def resume(self, download_id: str, *, restricted: bool = False) -> Download:
        """`restricted`: resumed with an operations token. The download may
        finish its own files, even in a folder the Library has listed as a
        model since; for this run it never replaces a file (library#25). One
        a person with the Models power started never does, whoever resumes
        it (`DownloadJob.started_by_operations`)."""
        job = self._require(download_id)
        if job.record.state not in (
            DownloadState.paused,
            DownloadState.failed,
            DownloadState.queued,
        ):
            raise DownloadError(
                f"Only a paused or failed download can be resumed; this one is "
                f"{job.record.state.value}.",
                status=409,
            )

        # Re-read sizes and digests: the point of a resume is to check
        # whether upstream still holds the file this started on.
        if not job.metadata:
            with contextlib.suppress(HubError, DownloadError):
                job.metadata = await self._file_metadata(
                    self._resolve(job.record.source)[1],
                    job.record.repo,
                    job.record.resolvedCommit or job.record.revision or "main",
                    [f.path for f in job.record.files],
                )

        for entry in job.record.files:
            if entry.state is not DownloadState.done:
                entry.state = DownloadState.queued
                entry.error = None
        job.record.state = DownloadState.queued
        job.record.error = None
        job.record.errorCode = None
        job.record.finishedAt = None
        job.record.message = "resuming"
        async with self._lock:
            # Set under the lock that starts runs, for the run this starts.
            job.restricted_run = restricted
            self._maybe_start_locked()
        self._persist(job.record)
        return job.record

    async def cancel(self, download_id: str) -> None:
        """Stop, remove the `.part` files, and forget the record.

        The `.part` goes because it is ours — created as a side effect
        of a job the operator just abandoned. Anything already finished
        and renamed into place stays: that is the operator's file now,
        and this component does not delete those.
        """
        job = self._require(download_id)
        await self._stop(job)

        removed = 0
        for entry in job.record.files:
            part = _part_path(Path(entry.destinationPath))
            if part.exists():
                with contextlib.suppress(OSError):
                    self._guard_path(part)
                    part.unlink()
                    removed += 1
        log.info(
            "download %s cancelled; removed %d partial file(s), kept every completed one",
            download_id,
            removed,
        )

        async with self._lock:
            self._jobs.pop(download_id, None)
            self._store.delete_download(download_id)
            self._maybe_start_locked()

    async def _stop(self, job: DownloadJob) -> None:
        task = job.task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        job.task = None

    def _require(self, download_id: str) -> DownloadJob:
        job = self._jobs.get(download_id)
        if job is None:
            raise DownloadError(f"No download with id {download_id!r}.", status=404)
        return job

    async def shutdown(self) -> None:
        """Stop every transfer at process exit, keeping the partials.

        A download in flight when the process goes away comes back as
        `paused` on the next start, which is what makes a 40 GB fetch
        survive a restart instead of beginning again.
        """
        for job in self._jobs.values():
            if job.task is not None and not job.task.done():
                job.record.state = DownloadState.paused
                job.record.message = "paused by shutdown; resume to continue"
                self._persist(job.record)
                await self._stop(job)
