"""Delete a model from the Library, any format (LS8).

library-sources-and-engines.md §6.8 (Troy: a Delete for every model) and
§6.11. Today's `DELETE /v1/models/{id}` forgets a missing entry and touches
no file; this removes a present model's files from disk.

**One rule for shared parts.** A file a model is made of is kept when
another listed model names the same file (a projector several quants share,
Strata's MTP helper, and later an image model's VAE or text encoder): no
special case per format or engine. What a model is made of is its
`LibraryModel.files`, which the scan fills per format (a GGUF's shards and
projector, a safetensors folder's files, a prepared model's provenance,
entry and recorded files).

**All or nothing per delete.** Each file is first moved aside under a hidden
name in its own folder; if one cannot be (Windows refuses to move a file a
running engine holds), the ones already moved are put back and nothing is
deleted. Then the moved files are removed, and folders left empty are
removed up to the Library folder.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._generated.models import (
    DownloadState,
    KeptModelFile,
    LibraryModel,
    ModelDeletion,
    ModelFile,
    ModelFileRole,
    ModelFormat,
    ModelRef,
    ModelStatus,
    PreparedDependent,
)
from .paths import (
    has_control,
    in_ollama_store,
    is_within,
    link_on_the_way,
    normalize,
    ollama_store_refusal,
    real_within,
    same_path,
    shown,
)

#: Downloads still writing files.
WRITING = {
    DownloadState.queued,
    DownloadState.resolving,
    DownloadState.downloading,
    DownloadState.verifying,
    DownloadState.paused,
}
#: Run operation steps after which nothing more is done to the model.
FINISHED_STEPS = {"ready", "skipped", "failed", "cancelled"}
MOVED_ASIDE = ".eugene-deleting-"


class DeleteRefused(Exception):
    """Nothing was deleted, and why; `title` says it in a few words."""

    def __init__(self, detail: str, *, title: str = "A file is in use") -> None:
        super().__init__(detail)
        self.title = title


class _Escaped(Exception):
    """A path left its Library folder between the check and the move."""


def _key(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


_SEPARATORS = re.compile(r"[\\/]")


def held_by(path: str, roots: Sequence[Path]) -> Path | None:
    """The Library folder `path` may be removed from, or None (library#20).

    The path must be absolute, with no `..`, and lie below a folder in
    `roots` as written and once this machine resolves the links and
    junctions of its folders, so a linked folder inside a Library folder
    that points out is outside. The file itself is removed as an entry, so
    a link there goes and its target stays; a folder is never removed by
    this call, and the Library folder least of all."""
    if has_control(path) or not os.path.isabs(path) or ".." in _SEPARATORS.split(path):
        return None
    if os.path.isdir(path):
        return None
    folder = os.path.dirname(path)
    for root in roots:
        if (
            is_within(path, root)
            and not same_path(path, root)
            and is_within(folder, root)
            and real_within(folder, root)
        ):
            return root
    return None


def _below_a_link(path: str, roots: Sequence[Path]) -> tuple[str, str] | None:
    """The link inside a Library folder that `path` is below, and its target,
    when that is why `path` is not held (the `followSymlinks` setting lists
    models below such links)."""
    for root in roots:
        found = link_on_the_way(os.path.dirname(path), root)
        if found is not None:
            return found
    return None


def _outside(path: str, roots: Sequence[Path]) -> str:
    link = _below_a_link(path, roots)
    if link is not None:
        return (
            f"{shown(path)} is below {link[0]}, a link to {link[1]}, which is not in a Library "
            "folder. To delete it here, add that folder as a Library folder."
        )
    named = ", ".join(str(r) for r in roots) or "none configured"
    what = "a folder" if os.path.isdir(path) else "outside the Library folders"
    return f"{shown(path)} is {what} ({named}), and the Library deletes only a model's files there."


def _marks(path: str) -> list[tuple[Any, ...]]:
    """What makes two spellings one file: its text, and where it can be
    statted, its file identity (device and file number), which another
    spelling (case, a short name, a link, a hard link) shares."""
    marks: list[tuple[Any, ...]] = [("path", _key(path))]
    try:
        # lstat: a link as the last part is removed as a link, its target
        # untouched, so it is not the file it points to.
        stat = os.lstat(path)
    except (OSError, ValueError):
        return marks
    if stat.st_ino:
        marks.append(("file", stat.st_dev, stat.st_ino))
    return marks


def own_files(model: LibraryModel) -> list[ModelFile]:
    """Every file the model is made of, as the scan listed it; a folder
    model (safetensors) by every file in its folder too, so nothing of it
    is left behind."""
    files = list(model.files or [])
    seen = {_key(f.path) for f in files}
    if model.format is ModelFormat.safetensors and os.path.isdir(model.path):
        for directory, _dirs, names in os.walk(model.path):
            for name in sorted(names):
                path = os.path.join(directory, name)
                if _key(path) in seen:
                    continue
                seen.add(_key(path))
                try:
                    size: int | None = os.stat(path).st_size
                except OSError:
                    size = None
                files.append(ModelFile(path=path, role=ModelFileRole.other, sizeBytes=size))
    return files


def _users(
    listed: Sequence[LibraryModel], skip: set[str]
) -> dict[tuple[Any, ...], list[LibraryModel]]:
    """Each file another model (not in `skip`) names, by each of its
    `_marks`, and who names it."""
    out: dict[tuple[Any, ...], list[LibraryModel]] = {}
    for other in listed:
        if other.id in skip:
            continue
        for f in own_files(other):
            for mark in _marks(f.path):
                named = out.setdefault(mark, [])
                if all(m.id != other.id for m in named):
                    named.append(other)
    return out


def _profile_users(
    profiles: Iterable[tuple[LibraryModel, Any]], skip: set[str]
) -> dict[tuple[Any, ...], list[ModelRef]]:
    """Each file a profile names (row 67a): an image model's slot choices
    and its LoRA stack, and a language model's adapters (row 61), by each of
    the file's `_marks`. A profile of a model
    being deleted does not hold anything."""
    out: dict[tuple[Any, ...], list[ModelRef]] = {}
    for owner, profile in profiles:
        if owner.id in skip:
            continue
        named = [
            *(getattr(v, "root", v) for v in (profile.slots or {}).values()),
            *(entry.path for entry in profile.loras or []),
            # Row 61: a language model's adapters.
            *(entry.path for entry in getattr(profile, "adapters", None) or []),
        ]
        ref = ModelRef(id=owner.id, name=f"{owner.name} (profile {profile.name})")
        for path in named:
            if not isinstance(path, str) or not path:
                continue
            for mark in _marks(path):
                refs = out.setdefault(mark, [])
                if all(r.name != ref.name for r in refs):
                    refs.append(ref)
    return out


def _named_by_profiles(path: str, users: dict[tuple[Any, ...], list[ModelRef]]) -> list[ModelRef]:
    found: list[ModelRef] = []
    for mark in _marks(path):
        for ref in users.get(mark, []):
            if all(r.name != ref.name for r in found):
                found.append(ref)
    return found


def _used_by(path: str, users: dict[tuple[Any, ...], list[LibraryModel]]) -> list[LibraryModel]:
    found: list[LibraryModel] = []
    for mark in _marks(path):
        for model in users.get(mark, []):
            if all(m.id != model.id for m in found):
                found.append(model)
    return found


def refusal(
    model: LibraryModel,
    files: Iterable[ModelFile],
    *,
    downloads: Iterable[Any],
    operations: Iterable[dict[str, Any]],
) -> str | None:
    """Why it cannot be deleted now: a download writing into its files or
    its folder, or a run operation still working on it."""
    keys = {_key(f.path) for f in files}
    folder = model.path if model.format is ModelFormat.safetensors else None
    for download in downloads:
        if download.state not in WRITING:
            continue
        for item in download.files or []:
            target = item.destinationPath
            if target and (
                _key(target) in keys or (folder is not None and is_within(target, folder))
            ):
                return (
                    f"A download is writing into it ({download.repo}): let it finish or cancel "
                    "it in Downloads first."
                )
        if download.modelId == model.id:
            return (
                f"A download is writing into it ({download.repo}): let it finish or cancel it "
                "in Downloads first."
            )
    for record in operations:
        if record.get("step") in FINISHED_STEPS:
            continue
        ids = {
            (record.get("model") or {}).get("id"),
            (record.get("preparedFrom") or {}).get("id"),
        }
        if model.id in ids:
            return (
                f"Run is {record.get('step') or 'working'} on it: let it finish or cancel it first."
            )
    return None


@dataclass
class Plan:
    model: LibraryModel
    files: list[ModelFile]
    kept: list[KeptModelFile]
    refusal: str | None
    profiles: int
    prepared_from: list[LibraryModel] = field(default_factory=list)

    @property
    def bytes_freed(self) -> int:
        return sum(f.sizeBytes or 0 for f in self.files)

    @property
    def token(self) -> str:
        body = json.dumps(
            {
                "files": sorted((f.path, f.sizeBytes) for f in self.files),
                "kept": sorted(k.path for k in self.kept),
                "prepared": sorted(m.id for m in self.prepared_from),
            }
        )
        return hashlib.sha256(body.encode()).hexdigest()[:32]


def plan(
    model: LibraryModel,
    listed: Sequence[LibraryModel],
    *,
    downloads: Iterable[Any] = (),
    operations: Iterable[dict[str, Any]] = (),
    also: Iterable[str] = (),
    roots: Sequence[Path] | None = None,
    profiles: Iterable[tuple[LibraryModel, Any]] = (),
) -> Plan:
    """What deleting `model` (and the models in `also` with it) would
    remove and keep. A file is kept when a model not being deleted names it.

    With `roots` (the writable Library folders), a file outside them is
    neither removed nor kept: it is left out of the plan, and the plan is
    refused naming it (library#20).

    `profiles` are every saved profile with its model: a file a profile
    names (an image model's slot choice or LoRA, row 67a) is kept too."""
    downloads = list(downloads)
    operations = list(operations)
    skip = {model.id, *also}
    users = _users(listed, skip)
    named = _profile_users(profiles, skip)
    files: list[ModelFile] = []
    kept: list[KeptModelFile] = []
    stray: str | None = None
    for f in own_files(model):
        if roots is not None and held_by(f.path, roots) is None:
            stray = stray or f.path
            continue
        others = [ModelRef(id=o.id, name=o.name) for o in _used_by(f.path, users)]
        others += _named_by_profiles(f.path, named)
        if others:
            kept.append(KeptModelFile(path=f.path, sizeBytes=f.sizeBytes, usedBy=others))
        else:
            files.append(f)
    prepared_from = [
        m
        for m in listed
        if m.id != model.id and m.prepared is not None and m.prepared.sourceModelId == model.id
    ]
    why = refusal(model, files, downloads=downloads, operations=operations)
    if why is None and stray is not None and roots is not None:
        link = _below_a_link(stray, roots)
        if link is not None:
            why = (
                f"It has a file below {link[0]}, a link to {link[1]}, which is not in a "
                "Library folder, so the Library deletes none of its files. To delete it "
                "here, add that folder as a Library folder."
            )
        else:
            why = (
                f"It lists a file outside the Library folders ({shown(stray)}), so the Library "
                "deletes none of its files. Scan the Library again, then delete it."
            )
    if why is None and model.status is not ModelStatus.present:
        why = "Its files are not there: Forget removes it from the Library."
    return Plan(
        model=model,
        files=files,
        kept=kept,
        refusal=why,
        profiles=model.profileCount or 0,
        prepared_from=prepared_from,
    )


def as_answer(p: Plan, listed: Sequence[LibraryModel], **context: Any) -> ModelDeletion:
    dependents = []
    for m in p.prepared_from:
        theirs = plan(m, listed, **context)
        dependents.append(
            PreparedDependent(
                id=m.id, name=m.name, bytesFreed=theirs.bytes_freed, refusal=theirs.refusal
            )
        )
    return ModelDeletion(
        modelId=p.model.id,
        files=p.files,
        kept=p.kept,
        bytesFreed=p.bytes_freed,
        profiles=p.profiles,
        preparedFrom=dependents,
        refusal=p.refusal,
        token=p.token,
    )


def remove(
    paths: Sequence[str], roots: Sequence[Path], *, protected: Sequence[Path] = ()
) -> list[str]:
    """Move every file aside, then remove them; or move them back and
    refuse, naming the file that could not be moved. Folders left empty go,
    up to the Library folder holding them.

    A file inside a `protected` folder (an Ollama store, CX9) is never touched,
    nor one that is not inside a folder in `roots` (`held_by`, library#20):
    the whole call is refused before anything moves. This holds whatever list
    a caller builds."""
    for path in paths:
        store = in_ollama_store(path, protected)
        if store is not None:
            raise DeleteRefused(
                ollama_store_refusal(path, store, action="deletes", suffix="Nothing was deleted."),
                title="Ollama manages this model",
            )
        if held_by(path, roots) is None:
            raise DeleteRefused(
                f"{_outside(path, roots)} Nothing was deleted.", title="Outside the Library"
            )
    moved: list[tuple[str, str]] = []
    tag = secrets.token_hex(4)

    def put_back() -> None:
        for original, hidden in reversed(moved):
            with contextlib.suppress(OSError):
                os.replace(hidden, original)

    # A folder on a share can become a link after the first check. Each file
    # is checked again just before it moves and where it lies just after,
    # and every moved file once more before any is removed. That narrows the
    # window between a check and the move; it does not close it.
    for path in paths:
        if not os.path.exists(path):
            continue
        aside = os.path.join(os.path.dirname(path), f"{MOVED_ASIDE}{tag}-{os.path.basename(path)}")
        try:
            if held_by(path, roots) is None:
                raise _Escaped(path)
            os.replace(path, aside)
            moved.append((path, aside))
            if held_by(aside, roots) is None:
                raise _Escaped(path)
        except _Escaped:
            put_back()
            raise DeleteRefused(
                f"{_outside(path, roots)} Nothing was deleted.", title="Outside the Library"
            ) from None
        except OSError as exc:
            put_back()
            raise DeleteRefused(
                f"{path} is in use ({exc.strerror or exc}): stop the model on every machine "
                "running it, then delete it again. Nothing was deleted."
            ) from exc
    for original, hidden in moved:
        if held_by(hidden, roots) is None:
            put_back()
            raise DeleteRefused(
                f"{_outside(original, roots)} Nothing was deleted.", title="Outside the Library"
            )
    deleted = []
    for original, hidden in moved:
        try:
            os.remove(hidden)
        except OSError:
            # Moved aside already: the model is gone from its place; a
            # leftover hidden file is reported by the next scan's size.
            continue
        deleted.append(original)
    for original, _hidden in moved:
        _prune(Path(original).parent, roots)
    return deleted


def _prune(folder: Path, roots: Sequence[Path]) -> None:
    matching = [r for r in roots if is_within(str(folder), r)]
    if not matching:
        return
    # Stop at the nearest configured Library folder holding `folder`, and
    # never remove any configured Library folder itself (library#24).
    root = max(matching, key=lambda r: len(Path(normalize(r)).parts))
    root_norms = {normalize(r) for r in roots}
    current = folder
    while normalize(current) not in root_norms and is_within(str(current), root):
        try:
            current.rmdir()  # only when empty
        except OSError:
            return
        current = current.parent
