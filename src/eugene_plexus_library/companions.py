"""The parts an image model needs, found before a download (row 67a-2).

An image model is often several files: the diffusion network, a VAE, one to
three text encoders. A quantized repo (`unsloth/Z-Image-Turbo-GGUF`) usually
publishes only the first. This module answers, for one candidate, which
parts it needs and where each can come from, so one click downloads the set.

**Which parts.** The engine's own recipe, when one names the repo:
stable-diffusion.cpp declares each model family's slots in its built-in
recipes, which the agent reads from the installed build's source at its tag
(`EngineModelList.recipes`) and the console sends here. A recipe is linked by
the repo's `base_model` (the publisher's repo, which the recipe's
`model_url` names) or by the repo itself. With no recipe, the publisher's
own diffusers folders say which encoders the model was made with (each
`text_encoder*/config.json`), and a diffusion network alone needs a VAE.
Nothing here is a list of models.

**Where from**, in this order (the brief's): a file the Library already
holds (the same file as an offer below, by name and size); the model's own
repo; the publisher's repo; a hub search for the part's kind (the recipe's
words for it, and the size of the publisher's own encoder when known),
smallest that fits first. A combination is never refused here: the engine
checks the files when it loads, and its message is shown.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from . import fit as fit_mod
from . import image_catalogue, image_files
from . import preflight as preflight_mod
from ._generated.models import (
    CatalogueCompanionOffer,
    CatalogueCompanionOrigin,
    CatalogueCompanionPlan,
    CatalogueCompanionRecipe,
    CatalogueCompanionRequest,
    CatalogueCompanionSlot,
    CatalogueFile,
    CatalogueLicense,
    CatalogueRecipeMatch,
    ComponentRole,
    DownloadSpec,
    EngineKind,
    EngineRecipe,
    GateKind,
    ImageModelLayout,
    ImageSlotFiles1,
    LibraryItemKind,
    LibraryModel,
    MemoryBudget,
    ModelFileRole,
    ModelProfileSpec,
    ModelStatus,
)
from .catalogue import LOW_QUALITY_BPW, _gguf_groups
from .formats import safetensors
from .hub import FileMetadata, HubClient, HubError, RepoInfo, gather_limited
from .store import StateStore

log = logging.getLogger(__name__)

#: The slots that hold the model's own weights: `files` fills them.
WEIGHT_SLOTS = frozenset({"model", "diffusion_model"})
#: stable-diffusion.cpp's slot ids by the kind of file they take (api.md,
#: "Slot IDs | Search directories", master-1206): `vae` and `vae_approx`
#: folders hold VAEs, `text_encoders` and `clip_vision` the encoders.
_VAE_SLOTS = frozenset({"vae", "tae", "taesd", "audio_vae"})
_TEXT_SLOTS = frozenset(
    {
        "clip_l",
        "clip_g",
        "t5xxl",
        "llm",
        "llm_vision",
        "clip_vision",
        "audio_encoder",
        "embeddings_connectors",
        "text_encoder",
    }
)
#: Words in a recipe's slot label that name the kind, not the model.
_GENERIC_WORDS = frozenset({"text", "encoder", "encoders", "model", "the", "a"})
_SIZE_RE = re.compile(r"\b\d+(?:\.\d+)?\s*[bm]\b", re.IGNORECASE)
_BYTES_PER_PARAMETER = {"float32": 4, "float16": 2, "bfloat16": 2}
#: How far a hub search result's parameter count may be from the publisher's
#: own encoder and still be offered as the same model: a vision-language
#: encoder's GGUF leaves its vision tower out (Qwen2.5-VL 7B: 7.6 billion
#: of the publisher's 8.3).
PARAMETER_RANGE = (0.8, 1.15)
HUB_SEARCH_ROWS = 10
HUB_SEARCH_REPOS = 2
PROFILE_NAME = "Library parts"
#: Slot ids whose own name is what a person searches the hub for, as files
#: published for the engine are named (`t5xxl_fp16.safetensors`, `clip_l`).
_SEARCHABLE_IDS = frozenset({"t5xxl", "clip_l", "clip_g"})


class CompanionProblem(Exception):
    """A request this plan cannot answer, with its status."""

    def __init__(self, message: str, *, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class _Repo:
    """A repo read for the plan: its metadata, files and placed parts."""

    repo: str
    info: RepoInfo
    files: list[FileMetadata]
    parts: list[image_catalogue.Placed] = field(default_factory=list)
    #: Each diffusers `text_encoder*` folder's config, by folder.
    encoders: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Each such folder's weights, summed, by folder.
    encoder_bytes: dict[str, int] = field(default_factory=dict)


@dataclass
class _Slot:
    id: str
    kind: ComponentRole
    required: bool = False
    label: str | None = None
    any_of: list[str] = field(default_factory=list)
    first_of_group: bool = True
    bundled: bool = False
    offers: list[CatalogueCompanionOffer] = field(default_factory=list)
    chosen: str | None = None
    need: str | None = None


def slot_kind(slot: str) -> ComponentRole:
    if slot in _VAE_SLOTS:
        return ComponentRole.vae
    if slot in _TEXT_SLOTS:
        return ComponentRole.text_encoder
    return ComponentRole.diffusion


def repo_from_url(url: str | None) -> str | None:
    """`black-forest-labs/FLUX.1-dev` from a hub model page's address."""
    if not url:
        return None
    match = re.match(r"^https?://[^/]+/([^/?#]+/[^/?#]+)", url.strip())
    return match.group(1) if match else None


def recipe_repo(recipe: EngineRecipe) -> str | None:
    return recipe.repoId or repo_from_url(recipe.modelUrl)


def match_recipe(
    engines: Sequence[Any] | None, repo: str, bases: Sequence[str]
) -> tuple[EngineKind, EngineRecipe, CatalogueRecipeMatch] | None:
    """The recipe naming this repo's publisher (its `base_model`, in the
    card's order), else the repo itself."""
    found: list[tuple[EngineKind, EngineRecipe]] = [
        (listed.engine, recipe) for listed in engines or [] for recipe in listed.recipes or []
    ]
    for base in bases:
        for engine, recipe in found:
            if (recipe_repo(recipe) or "").casefold() == base.casefold():
                return engine, recipe, CatalogueRecipeMatch.base_model
    for engine, recipe in found:
        if (recipe_repo(recipe) or "").casefold() == repo.casefold():
            return engine, recipe, CatalogueRecipeMatch.repo
    return None


def slot_from_config(config: dict[str, Any]) -> str:
    """Which slot a diffusers text encoder fills, from its `config.json`:
    a T5 encoder `t5xxl`, a CLIP text model `clip_l` or (at 1024 wide or
    more) `clip_g`, any other (a causal language model) `llm`. The
    transformers vocabulary, not a list of models."""
    model_type = str(config.get("model_type") or "").lower()
    arch = ""
    names = config.get("architectures")
    if isinstance(names, list) and names and isinstance(names[0], str):
        arch = names[0]
    if model_type in ("t5", "umt5", "mt5") or "T5" in arch:
        return "t5xxl"
    if model_type.startswith("clip") or arch.startswith("CLIP"):
        width = config.get("hidden_size")
        text = config.get("text_config")
        if not isinstance(width, int) and isinstance(text, dict):
            width = text.get("hidden_size")
        return "clip_g" if isinstance(width, int) and width >= 1024 else "clip_l"
    return "llm"


def _offer_id(origin: CatalogueCompanionOrigin, repo: str | None, path: str) -> str:
    return f"{origin.value}:{repo or ''}:{path}"


def _name(path: str) -> str:
    return PurePosixPath(path.replace("\\", "/")).name.casefold()


def _catalogue_file(meta: FileMetadata, kind: ComponentRole, slot: str) -> CatalogueFile:
    return CatalogueFile(
        path=meta.path,
        sizeBytes=meta.size,
        sha256=meta.sha256,
        gitBlobSha1=meta.git_blob_sha1,
        role=ModelFileRole.vae if kind is ComponentRole.vae else ModelFileRole.text_encoder,
        lfs=meta.lfs,
        slot=slot,
    )


# -- reading repos ---------------------------------------------------------------------


async def _read_repo(
    client: HubClient, repo: str, *, revision: str = "main", headers: bool = True
) -> _Repo:
    info, files = await _gather(
        client.repo_info(repo, revision=revision), client.tree(repo, revision=revision)
    )
    read: dict[str, safetensors.SafetensorsHeader | None] = {}
    if headers:
        paths = image_catalogue.header_paths(files)
        values = await gather_limited([_header(client, repo, revision, p) for p in paths], limit=4)
        read = {
            p: v if isinstance(v, safetensors.SafetensorsHeader) else None
            for p, v in zip(paths, values, strict=True)
        }
    placed = image_catalogue.place(files, headers=read)
    found = _Repo(repo=repo, info=info, files=files, parts=list(placed.companions))
    for root, members in placed.diffusers:
        await _diffusers_parts(client, found, root, members, revision)
    return found


async def _gather(*coros: Any) -> Any:
    return await asyncio.gather(*coros)


async def _header(
    client: HubClient, repo: str, revision: str, path: str
) -> safetensors.SafetensorsHeader | None:
    try:
        header, _ = await preflight_mod.read_safetensors_header(
            client, repo=repo, revision=revision, path=path
        )
        return header
    except HubError as exc:
        log.info("companions %s: no header for %s (%s)", repo, path, exc)
        return None


async def _config(client: HubClient, repo: str, revision: str, path: str) -> dict[str, Any] | None:
    try:
        raw = json.loads(await client.read_small(repo, revision=revision, path=path))
    except (HubError, ValueError) as exc:
        log.info("companions %s: no config at %s (%s)", repo, path, exc)
        return None
    return raw if isinstance(raw, dict) else None


async def _diffusers_parts(
    client: HubClient,
    found: _Repo,
    root: str,
    members: list[FileMetadata],
    revision: str,
) -> None:
    """A diffusers folder's VAE and text encoders as parts, when each is one
    file (the engine loads one file a part); a split encoder still says what
    it is (its config) and how big (its bytes), for the hub search."""
    folders: dict[str, list[FileMetadata]] = {}
    for meta in members:
        parts = PurePosixPath(meta.path[len(root) + 1 :] if root else meta.path).parts
        if len(parts) == 2:
            folders.setdefault(parts[0].lower(), []).append(meta)
    for folder, metas in sorted(folders.items()):
        weights = [m for m in metas if _name(m.path).endswith(".safetensors")]
        if not weights:
            continue
        if folder.startswith("vae") and len(weights) == 1:
            found.parts.append(image_catalogue.Placed(weights[0], image_files.VAE, slot="vae"))
            continue
        if not folder.startswith("text_encoder"):
            continue
        config_meta = next((m for m in metas if _name(m.path) == "config.json"), None)
        config = (
            await _config(client, found.repo, revision, config_meta.path) if config_meta else None
        )
        if config is not None:
            found.encoders[folder] = config
        found.encoder_bytes[folder] = sum(m.size for m in weights)
        if len(weights) == 1 and config is not None:
            found.parts.append(
                image_catalogue.Placed(
                    weights[0], image_files.TEXT_ENCODER, slot=slot_from_config(config)
                )
            )


async def _main_layout(
    client: HubClient, repo: str, revision: str, files: list[FileMetadata], weights: FileMetadata
) -> tuple[ImageModelLayout, str | None]:
    """How the candidate's weights are laid out, from their own tensors: a
    whole checkpoint (its VAE and text encoders inside) or the diffusion
    network alone. A file that cannot be read counts as the network alone,
    so its parts are offered rather than assumed."""
    names = {_name(f.path) for f in files}
    if image_catalogue.MODEL_INDEX in names:
        return ImageModelLayout.diffusers, None
    path = weights.path
    try:
        if _name(path).endswith(".gguf"):
            meta, _ = await preflight_mod.read_gguf_header(
                client, repo=repo, revision=revision, path=path
            )
            found = image_files.classify_gguf(
                kv=meta.kv, tensor_names=meta.tensor_names, general_type=meta.general_type
            )
        else:
            header, _ = await preflight_mod.read_safetensors_header(
                client, repo=repo, revision=revision, path=path
            )
            found = image_files.classify(
                sorted(header.elements), shapes=header.shapes, metadata=header.metadata
            )
    except HubError as exc:
        log.info("companions %s: could not read %s (%s)", repo, path, exc)
        return ImageModelLayout.diffusion, None
    if found.kind == image_files.CHECKPOINT:
        return ImageModelLayout.checkpoint, found.family
    return ImageModelLayout.diffusion, found.family


# -- the slots ---------------------------------------------------------------------------


def _recipe_slots(recipe: EngineRecipe, layout: ImageModelLayout) -> list[_Slot]:
    groups = [list(g) for g in recipe.requiredAny or []]
    out: list[_Slot] = []
    for entry in recipe.slots:
        if entry.id in WEIGHT_SLOTS:
            continue
        group = next((g for g in groups if entry.id in g), None)
        first = group is None or group[0] == entry.id
        out.append(
            _Slot(
                id=entry.id,
                kind=slot_kind(entry.id),
                required=bool(entry.required) or (group is not None and first),
                label=entry.label,
                any_of=[s for s in group if s != entry.id] if group else [],
                first_of_group=first,
            )
        )
    if layout is ImageModelLayout.checkpoint:
        for slot in out:
            if slot.kind is not ComponentRole.diffusion:
                slot.required = False
    return out


def _file_slots(layout: ImageModelLayout, publishers: list[_Repo]) -> list[_Slot]:
    """With no recipe: a diffusion network alone needs a VAE and the text
    encoders the publisher's own folders hold, else one text encoder."""
    if layout is not ImageModelLayout.diffusion:
        return []
    out = [_Slot(id="vae", kind=ComponentRole.vae, required=True, any_of=["tae"])]
    seen: set[str] = set()
    for publisher in publishers:
        for _folder, config in sorted(publisher.encoders.items()):
            slot = slot_from_config(config)
            if slot not in seen:
                seen.add(slot)
                out.append(_Slot(id=slot, kind=ComponentRole.text_encoder, required=True))
        if seen:
            break
    if not seen:
        out.append(_Slot(id="text_encoder", kind=ComponentRole.text_encoder, required=True))
    return out


def _fits_slot(placed: image_catalogue.Placed, slot: _Slot) -> bool:
    if slot.kind is ComponentRole.vae:
        return placed.role == image_files.VAE and (placed.slot or "vae") == slot.id
    if slot.kind is ComponentRole.text_encoder:
        if placed.role != image_files.TEXT_ENCODER:
            return False
        return slot.id == "text_encoder" or placed.slot == slot.id
    return False


def _repo_offers(
    found: _Repo, slot: _Slot, origin: CatalogueCompanionOrigin, revision: str, source: str | None
) -> list[CatalogueCompanionOffer]:
    out = []
    for placed in found.parts:
        if not _fits_slot(placed, slot):
            continue
        out.append(
            CatalogueCompanionOffer(
                id=_offer_id(origin, found.repo, placed.meta.path),
                origin=origin,
                repo=found.repo,
                source=source,
                revision=revision,
                file=_catalogue_file(placed.meta, slot.kind, slot.id),
                sizeBytes=placed.meta.size,
                license=found.info.license,
                gated=found.info.gated,
                note=_origin_note(origin, slot),
            )
        )
    out.sort(key=lambda o: o.sizeBytes or 0)
    return out


def _origin_note(origin: CatalogueCompanionOrigin, slot: _Slot) -> str:
    what = slot.label or ("the VAE" if slot.kind is ComponentRole.vae else "the text encoder")
    if origin is CatalogueCompanionOrigin.same_repo:
        return f"{what} from this model's repo"
    if origin is CatalogueCompanionOrigin.publisher_repo:
        return f"{what} from the publisher's repo"
    return what


# -- the hub search ------------------------------------------------------------------------


def _parameters_of(publishers: list[_Repo], slot: str) -> tuple[int | None, str | None]:
    """The publisher's own encoder for `slot`: its parameter count (its
    weights' bytes by its dtype) and its `model_type`."""
    for publisher in publishers:
        for folder, config in sorted(publisher.encoders.items()):
            if slot_from_config(config) != slot and slot != "text_encoder":
                continue
            dtype = str(config.get("torch_dtype") or config.get("dtype") or "bfloat16")
            per = _BYTES_PER_PARAMETER.get(dtype, 2)
            size = publisher.encoder_bytes.get(folder)
            model_type = config.get("model_type")
            return (
                size // per if size else None,
                model_type if isinstance(model_type, str) else None,
            )
    return None, None


def search_words(slot: _Slot, parameters: int | None, model_type: str | None) -> str | None:
    """What to search the hub for: the recipe's words for the part, less the
    words that name its kind, with the publisher's encoder size added when
    the words carry none ("Qwen 3 Text Encoder" -> "Qwen 3 4B"); else the
    publisher's `model_type`; else a slot id that files are named by."""
    words: list[str] = []
    if slot.label:
        words = [w for w in re.split(r"\s+", slot.label.strip()) if w.lower() not in _GENERIC_WORDS]
        words = [w for w in words if not w.startswith("(")]
    if not words and model_type:
        words = [model_type]
    if not words and slot.id in _SEARCHABLE_IDS:
        words = [slot.id]
    if not words:
        return None
    text = " ".join(words)
    if parameters and not _SIZE_RE.search(text):
        billions = parameters / 1e9
        text += f" {round(billions)}B" if billions >= 1 else f" {round(parameters / 1e6)}M"
    return text


async def _hub_offers(
    client: HubClient,
    slot: _Slot,
    publishers: list[_Repo],
    source: str | None,
) -> tuple[list[CatalogueCompanionOffer], dict[str, RepoInfo]]:
    parameters, model_type = _parameters_of(publishers, slot.id)
    words = search_words(slot, parameters, model_type)
    if not words:
        return [], {}
    try:
        rows, _next, _cached = await client.search(
            query=words, gguf_only=True, limit=HUB_SEARCH_ROWS
        )
    except HubError as exc:
        log.info("companions: the hub search for %r failed (%s)", words, exc)
        return [], {}
    rows = [r for r in rows if isinstance(r, dict) and r.get("id")]
    if parameters:
        low, high = PARAMETER_RANGE

        def near(row: dict[str, Any]) -> bool:
            block = row.get("gguf")
            total = block.get("total") if isinstance(block, dict) else None
            return isinstance(total, int) and low * parameters <= total <= high * parameters

        rows = [r for r in rows if near(r)]
    if model_type:
        same = [
            r
            for r in rows
            if isinstance(r.get("gguf"), dict) and r["gguf"].get("architecture") == model_type
        ]
        rows = same or rows
    out: list[CatalogueCompanionOffer] = []
    infos: dict[str, RepoInfo] = {}
    for row in rows[:HUB_SEARCH_REPOS]:
        repo = str(row["id"])
        try:
            files = await client.tree(repo)
        except HubError as exc:
            log.info("companions: could not list %s (%s)", repo, exc)
            continue
        groups, _projectors, _drafts, _other = _gguf_groups(files)
        total = (row.get("gguf") or {}).get("total") if isinstance(row.get("gguf"), dict) else None
        license_tag = next(
            (
                t.split(":", 1)[1]
                for t in row.get("tags") or []
                if isinstance(t, str) and t.startswith("license:")
            ),
            None,
        )
        infos[repo] = RepoInfo(repo=repo, raw=row)
        for group in sorted(groups, key=lambda g: g.size):
            if len(group.files) != 1:
                continue  # one file a part
            meta = group.files[0]
            bits = fit_mod.bits_per_weight(group.size, total if isinstance(total, int) else None)
            note = f"found by a hub search for {words}; the engine checks it when it loads" + (
                f" ({bits:.1f} bits per weight)" if bits else ""
            )
            out.append(
                CatalogueCompanionOffer(
                    id=_offer_id(CatalogueCompanionOrigin.hub_search, repo, meta.path),
                    origin=CatalogueCompanionOrigin.hub_search,
                    repo=repo,
                    source=source,
                    revision="main",
                    file=_catalogue_file(meta, slot.kind, slot.id),
                    sizeBytes=meta.size,
                    license=license_tag,
                    gated=infos[repo].gated,
                    note=note,
                )
            )
        if out:
            break
    return out, infos


def _bits(offer: CatalogueCompanionOffer, infos: dict[str, RepoInfo]) -> float | None:
    info = infos.get(offer.repo or "")
    total = info.gguf.get("total") if info is not None else None
    return fit_mod.bits_per_weight(offer.sizeBytes or 0, total if isinstance(total, int) else None)


# -- the Library ------------------------------------------------------------------------------


def _library_offers(
    store: StateStore, slot: _Slot, remote: list[CatalogueCompanionOffer]
) -> list[CatalogueCompanionOffer]:
    """Library files that are the same file as a remote offer (name and size
    within a MiB), first; then components of the part's kind, last, never
    chosen by themselves."""
    models = [
        m for m in store.list_models() if m.status is ModelStatus.present and m.ollama is None
    ]
    out: list[CatalogueCompanionOffer] = []
    taken: set[str] = set()
    for offer in remote:
        if offer.file is None:
            continue
        for model in models:
            if model.id in taken or _name(model.path) != _name(offer.file.path):
                continue
            if model.sizeBytes and abs(model.sizeBytes - (offer.sizeBytes or 0)) > 1024 * 1024:
                continue
            taken.add(model.id)
            out.append(
                _library_offer(model, slot, f"in your Library: the same file as {offer.repo}'s")
            )
    for model in models:
        if (
            model.id in taken
            or model.kind is not LibraryItemKind.component
            or model.component is None
        ):
            continue
        kind_matches = model.component.role is slot.kind and (
            slot.id == "text_encoder" or (model.component.slot or "") == slot.id
        )
        if kind_matches:
            out.append(_library_offer(model, slot, "in your Library, of this kind"))
    return out


def _library_offer(model: LibraryModel, slot: _Slot, note: str) -> CatalogueCompanionOffer:
    return CatalogueCompanionOffer(
        id=f"library:{model.id}",
        origin=CatalogueCompanionOrigin.library,
        modelId=model.id,
        path=model.path,
        sizeBytes=model.sizeBytes,
        note=note,
    )


# -- the plan ------------------------------------------------------------------------------------


def default_subdirectory(repo: str, layout: str) -> str | None:
    """The folder the configured layout gives a repo (`downloads`' rule)."""
    if layout == "flat":
        return None
    owner, _, name = repo.partition("/")
    return f"{owner}/{name}" if name else owner


def _need(slot: _Slot) -> str:
    if slot.label:
        return f"needs a {slot.label}"
    if slot.kind is ComponentRole.vae:
        return "needs a VAE"
    if slot.id == "text_encoder":
        return "needs the text encoder this model was made with"
    return f"needs a text encoder ({slot.id})"


def _choose(
    slot: _Slot,
    chosen: dict[str, str],
    infos: dict[str, RepoInfo],
    budget: MemoryBudget,
    so_far: int,
) -> str | None:
    """The person's choice, else the first offer of the order, else (for a
    hub search) the smallest of 4 bits a weight or more that fits."""
    wanted = chosen.get(slot.id)
    if wanted and any(o.id == wanted for o in slot.offers):
        return wanted
    if not slot.offers or not slot.required:
        return None
    first = slot.offers[0]
    if first.origin is not CatalogueCompanionOrigin.hub_search:
        if (
            first.origin is CatalogueCompanionOrigin.library
            and first.note
            and "of this kind" in first.note
        ):
            # A Library file only of the same kind is never chosen by itself.
            others = [o for o in slot.offers if o.origin is not CatalogueCompanionOrigin.library]
            return others[0].id if others else None
        return first.id
    searched = [o for o in slot.offers if o.origin is CatalogueCompanionOrigin.hub_search]
    good = [o for o in searched if (_bits(o, infos) or LOW_QUALITY_BPW) >= LOW_QUALITY_BPW]
    for offer in good:
        fit = fit_mod.compute_image(weights_bytes=so_far + (offer.sizeBytes or 0), budget=budget)
        if fit.verdict.value == "fits":
            return offer.id
    return (good or searched)[0].id


async def plan(
    *,
    client: HubClient,
    source: str | None,
    store: StateStore,
    body: CatalogueCompanionRequest,
    budget: MemoryBudget,
    layout: str,
) -> CatalogueCompanionPlan:
    """The parts of one image-model candidate, each with its offers in the
    module's order, and the downloads one click starts."""
    revision = body.revision or "main"
    main = await _read_repo(client, body.repo, revision=revision)
    by_path = {f.path: f for f in main.files}
    missing = [p for p in body.files if p not in by_path]
    if missing:
        raise CompanionProblem(
            f"{body.repo} has no {', '.join(missing)} at {revision}. Take `files` from the "
            "candidate's own list (GET /v1/catalogue/model)."
        )
    weights = by_path[body.files[0]]
    candidate = [by_path[p] for p in body.files]
    layout_found, family = await _main_layout(client, body.repo, revision, candidate, weights)

    bases = image_catalogue.base_models(main.info)
    linked = match_recipe(body.engines, body.repo, bases)
    publisher_ids = [b for b in bases if b.casefold() != body.repo.casefold()]
    if linked is not None:
        repo_id = recipe_repo(linked[1])
        if repo_id and repo_id not in publisher_ids and repo_id.casefold() != body.repo.casefold():
            publisher_ids.append(repo_id)
    publishers: list[_Repo] = []
    warnings: list[str] = []
    if layout_found is ImageModelLayout.diffusion:
        for publisher_id in publisher_ids[:2]:
            try:
                publishers.append(await _read_repo(client, publisher_id))
            except HubError as exc:
                warnings.append(f"Could not read the publisher's repo {publisher_id}: {exc}")

    slots = (
        _recipe_slots(linked[1], layout_found)
        if linked is not None
        else _file_slots(layout_found, publishers)
    )
    if layout_found is ImageModelLayout.diffusers:
        slots = []

    infos: dict[str, RepoInfo] = {main.repo: main.info, **{p.repo: p.info for p in publishers}}
    chosen_by_person = dict(body.choose or {})
    so_far = sum(f.size for f in candidate)
    for slot in slots:
        if slot.kind is ComponentRole.diffusion:
            if slot.required:
                slot.need = _need(slot)
            continue
        remote = _repo_offers(main, slot, CatalogueCompanionOrigin.same_repo, revision, source)
        for publisher in publishers:
            remote += _repo_offers(
                publisher, slot, CatalogueCompanionOrigin.publisher_repo, "main", source
            )
        if not remote and slot.first_of_group and slot.kind is ComponentRole.text_encoder:
            searched, found = await _hub_offers(client, slot, publishers, source)
            remote += searched
            infos.update(found)
        slot.offers = [*_library_offers(store, slot, remote), *remote]
        slot.chosen = _choose(slot, chosen_by_person, infos, budget, so_far)
        if slot.chosen:
            so_far += next((o.sizeBytes or 0) for o in slot.offers if o.id == slot.chosen)
    # A group's other members fill in when its first has nothing.
    for slot in slots:
        if slot.first_of_group or slot.chosen:
            continue
        leader = next((s for s in slots if s.first_of_group and slot.id in s.any_of), None)
        if leader is not None and leader.chosen is None and slot.offers:
            slot.chosen = slot.offers[0].id
    for slot in slots:
        if slot.chosen or not slot.required:
            continue
        others = [s for s in slots if s.id in slot.any_of]
        if not any(s.chosen for s in others):
            slot.need = _need(slot)

    subdirectory = body.subdirectory or default_subdirectory(body.repo, layout)
    main_files = list(body.files)
    from_library: dict[str, ImageSlotFiles1] = {}
    other_downloads: dict[str, list[str]] = {}
    for slot in slots:
        picked = next((o for o in slot.offers if o.id == slot.chosen), None)
        if picked is None:
            continue
        if picked.origin is CatalogueCompanionOrigin.library and picked.path:
            from_library[slot.id] = ImageSlotFiles1(picked.path)
        elif picked.repo == body.repo and picked.file is not None:
            if picked.file.path not in main_files:
                main_files.append(picked.file.path)
        elif picked.repo and picked.file is not None:
            files = other_downloads.setdefault(picked.repo, [])
            if picked.file.path not in files:
                files.append(picked.file.path)
    engine = linked[0] if linked is not None else EngineKind.sd_cpp
    downloads = [
        DownloadSpec(
            repo=body.repo,
            source=source,
            revision=revision,
            files=main_files,
            root=body.root,
            subdirectory=subdirectory,
            keepFolders=True if layout_found is ImageModelLayout.diffusers else None,
            profile=(
                ModelProfileSpec(name=PROFILE_NAME, engine=engine, slots=from_library)
                if from_library
                else None
            ),
        ),
        *(
            DownloadSpec(
                repo=repo,
                source=source,
                revision="main",
                files=files,
                root=body.root,
                subdirectory=subdirectory,
            )
            for repo, files in other_downloads.items()
        ),
    ]
    names: dict[str, str] = {}
    for spec in downloads[1:] if layout_found is ImageModelLayout.diffusers else downloads:
        for path in spec.files:
            key = _name(path)
            if key in names and names[key] != f"{spec.repo}/{path}":
                warnings.append(
                    f"{path} from {spec.repo} has the same name as {names[key]}: one would "
                    "replace the other in the model's folder. Choose another file for one of them."
                )
            names.setdefault(key, f"{spec.repo}/{path}")

    licenses = []
    for spec in downloads:
        info = infos.get(spec.repo)
        if info is not None and spec.repo not in (main.repo, *(p.repo for p in publishers)):
            with contextlib.suppress(HubError):
                info = await client.repo_info(spec.repo)
        if info is None:
            licenses.append(CatalogueLicense(repo=spec.repo))
            continue
        licenses.append(
            CatalogueLicense(
                repo=spec.repo,
                license=info.license,
                licenseName=image_catalogue.license_name(info),
                licenseLink=image_catalogue.license_link(info),
                gated=info.gated,
            )
        )
        if info.gated is not GateKind.open:
            warnings.append(
                f"{spec.repo} is gated: accept its licence on its own page and give this hub a "
                "token (the Library's settings, Where to find models) before the download."
            )

    return CatalogueCompanionPlan(
        repo=body.repo,
        revision=revision,
        layout=layout_found,
        family=family,
        recipe=(
            CatalogueCompanionRecipe(
                engine=linked[0],
                id=linked[1].id,
                name=linked[1].name,
                repoId=recipe_repo(linked[1]),
                matchedBy=linked[2],
                build=linked[1].build,
            )
            if linked is not None
            else None
        ),
        slots=[
            CatalogueCompanionSlot(
                id=s.id,
                label=s.label,
                kind=s.kind,
                required=s.required,
                anyOf=s.any_of or None,
                bundled=s.bundled or None,
                offers=s.offers,
                chosen=s.chosen,
                need=s.need,
            )
            for s in slots
        ],
        downloads=downloads,
        licenses=licenses,
        warnings=warnings,
    )
