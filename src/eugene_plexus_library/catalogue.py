"""Turning an upstream repo into choices an operator can act on.

## The work this does that a file listing does not

Verified on `unsloth/Qwen3.8-27B-GGUF`: 35 tree entries, 30 of them
`.gguf`, and **25 actual choices**.

    24  single-file quant candidates      Qwen3.8-27B-UD-Q4_K_M.gguf
     1  split candidate, two shards       BF16/…-00001-of-00002.gguf + …-00002…
     2  vision projectors                 mmproj-BF16.gguf, mmproj-F16.gguf
     1  imatrix calibration file          imatrix_unsloth.gguf
     1  MTP draft model                   MTP/mtp-Qwen3.8-27B-Q4_0.gguf

List the `.gguf` files and you offer four things that cannot be launched
and one that is half a model. The rules are the scanner's, applied to a
remote listing instead of a local directory — which is the reason they
are worth having in one shape: a projector is a projector whether it is
on disk or on the hub.

## Sizes are per candidate, never per file

`BF16/…-00001-of-00002.gguf` is 46.55 GiB and the model is 50.90 GiB.
Score the file named on the launch line and you understate the candidate
by the size of every other shard.

## The quant label is filename-derived here, and says so

The hub exposes no per-file quant, so at listing time the name is all
there is — the very thing a local scan refuses to trust. Hence
`quantSource: filename`, and hence `preflight`, which reads
`general.file_type` over HTTP Range and upgrades it to `metadata`. Fit
is computed from the size either way, which is authoritative, so a
mislabelled file changes what is displayed and never what is promised.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from . import fit as fit_mod
from . import image_catalogue, quants
from ._generated.models import (
    AlreadyOwned,
    Basis,
    CatalogueCandidate,
    CatalogueFile,
    CatalogueModel,
    CatalogueRecommendation,
    CatalogueSearchResult,
    DraftKind,
    EligibilityCandidate,
    EngineKind,
    EngineModelList,
    Fit,
    FitVerdict,
    GateKind,
    KvCacheType,
    LibraryItemKind,
    LibraryModel,
    MatchedOn,
    MemoryBudget,
    ModelFileRole,
    ModelFormat,
    ModelStatus,
    ModelTask,
    QuantSource,
)
from .formats import gguf, safetensors
from .formats.registry import FORMAT_REGISTRY
from .hub import FileMetadata, RepoInfo
from .store import StateStore

log = logging.getLogger(__name__)

LOW_QUALITY_BPW = 4.0
"""Below this, say so. Recommending a 1.81-bits-per-weight quant without
comment is how a first impression becomes "this thing is stupid", and
the failure is ours rather than the model's."""

_SAFETENSORS_SIDECARS = {
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    # SentencePiece: the only tokenizer some Llama, Mistral and Gemma
    # repos ship. Left out, the download was a folder nothing could load.
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "preprocessor_config.json",
    "chat_template.jinja",
}

_DOC_NAMES = {"readme.md", "license", "license.txt", ".gitattributes", "notice"}

_PROJECTOR_RE = re.compile(r"(^|[/_-])mmproj", re.IGNORECASE)
_IMATRIX_RE = re.compile(r"imatrix", re.IGNORECASE)
_DRAFT_RE = re.compile(
    r"(^|/)(mtp|draft|dflash|dspark|eagle3)[-_/]|(^|[/_-])(mtp|draft|dflash|dspark|eagle3)\.",
    re.IGNORECASE,
)
# Does a label look like a quant tier at all? Loose on purpose: the
# point is to tell `Q4_K_XL` and `UD-IQ2_S` (tiers we have never heard
# of) from `instruct` or a bare model name, not to validate a list.
_TIER_SHAPED_RE = re.compile(r"(?:^|[-_.])(?:I?Q\d|BF16|F16|F32|MXFP4|TQ\d)", re.IGNORECASE)


@dataclass
class _Group:
    """Files that make up one candidate, before it is scored."""

    label: str
    format: ModelFormat
    files: list[FileMetadata] = field(default_factory=list)
    quant: str | None = None
    shard_total: int | None = None

    @property
    def size(self) -> int:
        return sum(f.size for f in self.files)


def _role_for(path: str, fmt: ModelFormat, *, index: int) -> ModelFileRole:
    return FORMAT_REGISTRY.file_role(fmt, path, index=index)


def _to_catalogue_file(meta: FileMetadata, role: ModelFileRole) -> CatalogueFile:
    match = _DRAFT_RE.search(meta.path) if role is ModelFileRole.draft else None
    prefix = (match.group(2) or match.group(4)).lower() if match else None
    return CatalogueFile(
        path=meta.path,
        sizeBytes=meta.size,
        sha256=meta.sha256,
        gitBlobSha1=meta.git_blob_sha1,
        role=role,
        lfs=meta.lfs,
        draftKind=DraftKind("simple" if prefix == "draft" else prefix) if prefix else None,
    )


def _common_prefix(stems: list[str]) -> str:
    """The longest prefix every candidate stem shares, cut at a separator.

    Within one repo the stems are `Qwen3.8-27B-UD-Q4_K_M`,
    `Qwen3.8-27B-Q4_0`, `Qwen3.8-27B-BF16` — so the shared prefix is the
    model's own name and what remains is exactly what distinguishes one
    choice from another. Cut at a separator so a shared `Q` between
    `Q4_0` and `Q8_0` does not eat into the tier itself.
    """
    if len(stems) < 2:
        return ""
    shortest = min(stems, key=len)
    limit = 0
    for index in range(len(shortest)):
        if any(stem[index] != shortest[index] for stem in stems):
            break
        limit = index + 1
    prefix = shortest[:limit]
    cut = max(prefix.rfind("-"), prefix.rfind("_"), prefix.rfind("."))
    return prefix[: cut + 1] if cut >= 0 else ""


def label_from_stem(stem: str, prefix: str) -> str:
    """What to show in the list for one candidate.

    Deliberately **not** matched against llama.cpp's `file_type` names.
    Publishers invent tiers constantly — `Q4_K_XL`, `UD-Q8_K_XL`,
    whatever the next importance-matrix family is called — and a fixed
    list produced two visible failures on the first real repo: four
    different files all reading `UD-Q6_K` because only the `Q6_K` part
    matched, and other files falling back to their whole filename
    because nothing matched at all. Four identical rows on a screen
    whose whole job is "pick one" is the worst thing this could do.
    """
    remainder = stem[len(prefix) :].strip("-_.") if prefix else stem
    return remainder or stem


def quant_from_label(label: str) -> str | None:
    """The label, when it looks like a quant tier rather than a name.

    Loose by design: this decides whether to *call* the thing a quant,
    and the reference text for it is looked up separately by
    `quants.describe`, which tolerates decorations it does not know.
    """
    return label if _TIER_SHAPED_RE.search(label) else None


def quant_label(filename: str) -> str | None:
    """The tier from one filename alone, for callers with no repo context.

    Used by the preflight, which is handed a single path. Falls back to
    the `file_type`-derived family, so it can be shorter than the
    catalogue's label for the same file.
    """
    quant = gguf.quant_from_filename(filename)
    if quant is None:
        return None
    if re.search(r"(?:^|[._-])UD[._-]", filename, re.IGNORECASE):
        return f"UD-{quant}"
    return quant


def _gguf_groups(
    files: Iterable[FileMetadata],
) -> tuple[list[_Group], list[FileMetadata], list[FileMetadata], list[FileMetadata]]:
    """`(candidates, projectors, drafts, other)` for the `.gguf` half of a repo."""
    candidates: dict[str, _Group] = {}
    projectors: list[FileMetadata] = []
    drafts: list[FileMetadata] = []
    other: list[FileMetadata] = []

    gguf_adapter = FORMAT_REGISTRY.require(ModelFormat.gguf)
    for meta in files:
        path = PurePosixPath(meta.path)
        if not gguf_adapter.detect_file(meta.path):
            continue

        # A projector belongs to the model beside it, is 0.9-1.8 GB, and
        # is never a candidate on its own. A repo commonly ships two
        # precisions of one and the operator picks.
        if _PROJECTOR_RE.search(meta.path):
            projectors.append(meta)
            continue
        # The calibration matrix a publisher used to make the IQ quants.
        # A `.gguf` that is not a model at all.
        if _IMATRIX_RE.search(meta.path):
            other.append(meta)
            continue
        # Multi-token-prediction / speculative-draft weights, sometimes in
        # their own subdirectory. Like a projector, a companion belongs to
        # the model beside it (SD1), and a repo commonly ships several
        # precisions of one (library#13).
        if _DRAFT_RE.search(meta.path):
            drafts.append(meta)
            continue

        shard = gguf.shard_position(PurePosixPath(path.name))  # type: ignore[arg-type]
        if shard is not None:
            stem, _index, total = shard
            key = f"{path.parent}/{stem}"
            group = candidates.get(key)
            if group is None:
                group = _Group(
                    label=stem,
                    format=ModelFormat.gguf,
                    shard_total=total,
                )
                candidates[key] = group
            group.files.append(meta)
            continue

        candidates[meta.path] = _Group(
            label=path.stem,
            format=ModelFormat.gguf,
        )
        candidates[meta.path].files.append(meta)

    # Labels are relative to the repo, so they can only be decided once
    # every candidate is known.
    prefix = _common_prefix([g.label for g in candidates.values()])
    for group in candidates.values():
        group.label = label_from_stem(group.label, prefix)
        group.quant = quant_from_label(group.label)
        # Shard 1 first: it is the file that goes on the launch line, and
        # the only one whose header carries the metadata.
        group.files.sort(key=lambda m: m.path)

    return list(candidates.values()), projectors, drafts, other


def _safetensors_groups(
    files: Iterable[FileMetadata], *, repo: str
) -> tuple[list[_Group], list[FileMetadata]]:
    """`(candidates, other)` for the safetensors half of a repo.

    One candidate per directory holding weights, because a repo can
    publish a base model at the root and variants in subdirectories. The
    sidecars come with it: `config.json` and the tokenizer files are not
    optional, and a download that fetches only the `.safetensors` files
    produces a directory nothing can load.
    """
    by_directory: dict[str, list[FileMetadata]] = {}
    other: list[FileMetadata] = []

    for meta in files:
        path = PurePosixPath(meta.path)
        by_directory.setdefault(str(path.parent), []).append(meta)

    candidates: list[_Group] = []
    for directory, members in by_directory.items():
        member_names = {PurePosixPath(m.path).name for m in members}
        detected = FORMAT_REGISTRY.detect_folder(Path(directory), member_names)
        checkpoint = detected is not None and detected.model_format is ModelFormat.kev_checkpoint
        if not checkpoint:
            other.extend(m for m in members if _name(m.path) in _DOC_NAMES)
            members = [
                m
                for m in members
                if _name(m.path).endswith(".safetensors")
                or _name(m.path) in _SAFETENSORS_SIDECARS
                or _name(m.path).endswith(".index.json")
            ]
        weights = [m for m in members if m.path.lower().endswith(".safetensors")]
        if not weights and not checkpoint:
            # Sidecars with no weights beside them: a tokenizer-only
            # directory, or a config for a variant published elsewhere.
            other.extend(members)
            continue
        label = repo.split("/")[-1] if directory in (".", "") else PurePosixPath(directory).name
        members.sort(key=lambda m: (not m.path.lower().endswith(".safetensors"), m.path))
        group_format = (
            detected.model_format
            if checkpoint and detected is not None and detected.model_format is not None
            else ModelFormat.safetensors
        )
        candidates.append(
            _Group(
                label=label,
                format=group_format,
                files=members,
                shard_total=len(weights) if len(weights) > 1 and not checkpoint else None,
            )
        )
    return candidates, other


def _name(path: str) -> str:
    return PurePosixPath(path.replace("\\", "/")).name.lower()


def _owned(group: _Group, store: StateStore) -> AlreadyOwned | None:
    """Is this candidate already on the disk?

    The join only this component can make, and what stops a 16 GB
    re-download of a file the operator already has. Matching is by
    filename and total size: the library deliberately never hashes model
    content — a 40 GB read per scan is not on the table — so `matchedOn`
    labels this as the strong guess it is rather than a certainty.
    """
    weights = group.files[0] if group.files else None
    if weights is None:
        return None
    wanted = _name(weights.path)
    if FORMAT_REGISTRY.is_folder_format(group.format):
        return _owned_folder(group, wanted, store)
    for model in store.list_models():
        if model.status is not ModelStatus.present or model.ollama is not None:
            # Ollama's models are read in place and never a place to put a file.
            continue
        if _name(model.path) != wanted:
            continue
        if model.sizeBytes and abs(model.sizeBytes - group.size) > 1024 * 1024:
            # Same name, materially different size: a requantized
            # re-upload, or a truncated copy. Not the same file, and
            # claiming it were would talk an operator out of a download
            # they need.
            continue
        return _already_owned(model, folder=Path(model.path).parent)
    return None


def _owned_folder(group: _Group, wanted: str, store: StateStore) -> AlreadyOwned | None:
    """The same question for a safetensors folder, whose model path is the
    folder rather than a file: it never matched a weights file's name, so
    such a candidate never said *already on disk* (design doc section 7).
    Matched on the first weights file's name inside the folder, and on the
    weights' total size, which leaves out tokenizer files a copy may lack."""
    want = sum(f.size for f in group.files if f.path.lower().endswith(".safetensors"))
    for model in store.list_models():
        if (
            model.status is not ModelStatus.present
            or model.format is not group.format
            or model.ollama is not None
        ):
            continue
        names = {_name(f.path): f for f in model.files or []}
        if wanted not in names:
            continue
        held = sum(f.sizeBytes or 0 for n, f in names.items() if n.endswith(".safetensors"))
        if held and abs(held - want) > 1024 * 1024:
            continue
        return _already_owned(model, folder=Path(model.path))
    return None


def _already_owned(model: LibraryModel, *, folder: Path) -> AlreadyOwned:
    """The match, with where a file meant to land beside it goes: its
    configured root and its folder under it (library#13), or neither when
    it sits outside every root."""
    root: str | None = None
    relative: str | None = None
    if model.root:
        try:
            relative = folder.relative_to(model.root).as_posix()
            root = model.root
        except ValueError:
            pass
    return AlreadyOwned(
        modelId=model.id,
        path=model.path,
        matchedOn=MatchedOn.name_and_size,
        root=root,
        folder=relative,
    )


# -- facts for the judge (LS2) ----------------------------------------------

MAX_CONFIG_READS = 8
"""Folders whose `config.json` one detail call reads. A repo publishing more
variants than this is rare; the rest are judged with the marker unknown."""


def config_path(group: _Group) -> str | None:
    return next((f.path for f in group.files if _name(f.path) == safetensors.CONFIG_NAME), None)


def config_paths(files: list[FileMetadata], *, repo: str) -> list[str]:
    """The `config.json` of each safetensors candidate, for the detail call to read."""
    groups, _ = _safetensors_groups(files, repo=repo)
    paths = [p for p in (config_path(g) for g in groups) if p is not None]
    return paths[:MAX_CONFIG_READS]


def _gguf_architecture(info: RepoInfo) -> str | None:
    """`general.architecture` as the hub read it. Not `RepoInfo.architecture`,
    which falls back to the config's `model_type`: another vocabulary."""
    value = info.gguf.get("architecture")
    return value if isinstance(value, str) else None


def candidate_facts(
    group: _Group,
    *,
    repo: str,
    info: RepoInfo,
    configs: dict[str, safetensors.ModelConfig | None],
) -> EligibilityCandidate:
    """One version's facts, as `POST /v1/eligibility` judges them."""
    ident = f"catalogue:{repo}:{group.label}"
    if group.format is ModelFormat.gguf:
        first = group.files[0].path if group.files else ""
        return EligibilityCandidate(
            id=ident,
            format=ModelFormat.gguf,
            architecture=_gguf_architecture(info),
            quantization=gguf.quant_from_filename(PurePosixPath(first).name),
            file=PurePosixPath(first).name or None,
            # The weights an engine's fit is computed from (LS6): the same
            # sum this version's own `fit` is.
            sizeBytes=group.size,
        )
    path = config_path(group)
    config = configs.get(path) if path else None
    return EligibilityCandidate(
        id=ident,
        format=group.format,
        architecture=config.architecture if config else None,
        mlxQuantized=(config.mlx_quantization is not None) if config else None,
        sizeBytes=group.size,
    )


def search_facts(
    repo: str,
    formats: list[ModelFormat],
    entry: dict,
    *,
    source: str | None = None,
    task: ModelTask | None = None,
) -> list[EligibilityCandidate]:
    """A search row's facts, one per format it appears to serve: guesses from
    its tags and the hub's repo-level GGUF block, so always approximate.

    `source` (LS4) is in each id, so one repo on two hubs is two rows the
    judge answers apart."""
    where = f"{source}:{repo}" if source else repo
    tags = [t for t in (entry.get("tags") or []) if isinstance(t, str)]
    block = entry.get("gguf")
    gguf_arch = block.get("architecture") if isinstance(block, dict) else None
    config = entry.get("config")
    names = config.get("architectures") if isinstance(config, dict) else None
    st_arch = names[0] if isinstance(names, list) and names and isinstance(names[0], str) else None
    out = []
    for fmt in formats:
        if fmt is ModelFormat.gguf:
            out.append(
                EligibilityCandidate(
                    id=f"search:{where}:gguf",
                    format=fmt,
                    task=task,
                    architecture=gguf_arch if isinstance(gguf_arch, str) else None,
                    approximate=True,
                )
            )
        else:
            out.append(
                EligibilityCandidate(
                    id=f"search:{where}:{fmt.value}",
                    format=fmt,
                    task=task,
                    architecture=st_arch,
                    mlxQuantized="mlx" in tags or entry.get("library_name") == "mlx",
                    approximate=True,
                )
            )
    return out


def _shape_from_repo(info: RepoInfo) -> fit_mod.ModelShape:
    """What the repo-level metadata can contribute to the KV term.

    Almost nothing, and that is the point: the hub reports a repo's
    architecture, parameter count and trained context, but nothing about
    layers or attention heads. So a catalogue fit is `basis: estimate`
    until someone preflights the file — which is exactly the distinction
    the field exists to draw.
    """
    return fit_mod.ModelShape(
        context_length=info.context_length,
        parameters=info.parameters,
    )


def score(
    group: _Group,
    *,
    budget: MemoryBudget,
    context_length: int,
    shape: fit_mod.ModelShape,
    kv_cache_type: KvCacheType,
) -> Fit:
    return fit_mod.compute(
        weights_bytes=group.size,
        budget=budget,
        context_length=context_length,
        shape=shape,
        kv_cache_type=kv_cache_type,
    )


def _sort_key(candidate: CatalogueCandidate) -> tuple[float, int]:
    """Smallest first, by measured width where it is known.

    Bits per weight rather than raw size so a repo holding two model
    sizes still reads as an ordered list of quality steps; size breaks
    the tie and covers the candidates with no parameter count.
    """
    return (candidate.bitsPerWeight or 0.0, candidate.sizeBytes)


def recommend(
    candidates: list[CatalogueCandidate], *, context_length: int, budget: MemoryBudget
) -> tuple[CatalogueRecommendation | None, list[str]]:
    """The largest candidate that fully fits, and what to say about it.

    Not the largest that *runs*: partial offload is materially slower and
    is a decision the operator should make knowingly rather than inherit
    from a recommendation.
    """
    warnings: list[str] = []
    fitting = [c for c in candidates if c.fit and c.fit.verdict is FitVerdict.fits]

    if not fitting:
        runnable = [
            c for c in candidates if c.fit and c.fit.verdict in (FitVerdict.tight, FitVerdict.split)
        ]
        if runnable:
            best = max(runnable, key=_sort_key)
            free = fit_mod.format_bytes(budget.vramFreeBytes)
            warnings.append(
                f"Nothing here fits entirely in {free} of free GPU memory at "
                f"{context_length:,} tokens of context. The closest is {best.label} "
                f"({fit_mod.format_bytes(best.sizeBytes)}), which would need "
                f"{fit_mod.format_bytes(best.fit.requiredBytes if best.fit else None)}. "
                "Lower the context, accept partial CPU offload, or pick a smaller model."
            )
        else:
            warnings.append(
                "No candidate in this repo fits this machine at any of the offered sizes. "
                "A smaller model is the answer, not a smaller quant."
            )
        return None, warnings

    best = max(fitting, key=_sort_key)
    assert best.fit is not None
    reason_parts = [
        f"{best.label} is the largest option that fits entirely in GPU memory at "
        f"{context_length:,} tokens: {fit_mod.format_bytes(best.sizeBytes)} of weights plus "
        f"{fit_mod.format_bytes(best.fit.kvCacheBytes)} of KV cache, "
        f"{fit_mod.format_bytes(best.fit.requiredBytes)} in total against "
        f"{fit_mod.format_bytes(budget.vramFreeBytes)} free."
    ]
    if best.bitsPerWeight:
        reason_parts.append(f"That works out to {best.bitsPerWeight:.2f} bits per weight.")
    if best.fit.basis is Basis.estimate:
        reason_parts.append(
            "The KV-cache figure is an estimate — preflight this file for the real one."
        )

    low_quality = None
    if best.bitsPerWeight is not None and best.bitsPerWeight < LOW_QUALITY_BPW:
        low_quality = (
            f"{best.label} is only {best.bitsPerWeight:.2f} bits per weight. Below 4 bits "
            "quality is noticeably worse and below 3 it is severe, so this is a "
            "compromise rather than a recommendation: a shorter context, partial CPU "
            "offload, or a smaller model at a higher quant are all likely to serve you "
            "better."
        )
        warnings.append(low_quality)

    return (
        CatalogueRecommendation(
            label=best.label,
            reason=" ".join(reason_parts),
            lowQualityWarning=low_quality,
        ),
        warnings,
    )


def build_model(
    *,
    info: RepoInfo,
    files: list[FileMetadata],
    revision: str,
    store: StateStore,
    budget: MemoryBudget,
    context_length: int,
    kv_cache_type: KvCacheType = KvCacheType.f16,
    configs: dict[str, safetensors.ModelConfig | None] | None = None,
    headers: dict[str, safetensors.SafetensorsHeader | None] | None = None,
) -> CatalogueModel:
    """Assemble the detail response: candidates, guidance, warnings.

    `configs` are the safetensors folders' remote `config.json`s by path, as
    the route read them (`config_paths`); a missing one is not known.
    `headers` are an image repo's safetensors headers the route read
    (`image_catalogue.header_paths`, row 67a-2)."""
    if image_task(info, files) is ModelTask.image_generation:
        return build_image_model(
            info=info,
            files=files,
            revision=revision,
            store=store,
            budget=budget,
            headers=headers or {},
        )
    gguf_groups, projectors, drafts, gguf_other = _gguf_groups(files)
    st_groups, st_other = _safetensors_groups(files, repo=info.repo)

    shape = _shape_from_repo(info)
    parameters = info.parameters

    candidates: list[CatalogueCandidate] = []
    for group in [*gguf_groups, *st_groups]:
        roles = [_role_for(f.path, group.format, index=i) for i, f in enumerate(group.files)]
        candidates.append(
            CatalogueCandidate(
                label=group.label,
                format=group.format,
                files=[_to_catalogue_file(f, r) for f, r in zip(group.files, roles, strict=True)],
                sizeBytes=group.size,
                quantization=group.quant,
                quantSource=QuantSource.filename if group.quant else None,
                bitsPerWeight=fit_mod.bits_per_weight(group.size, parameters),
                fit=score(
                    group,
                    budget=budget,
                    context_length=context_length,
                    shape=shape,
                    kv_cache_type=kv_cache_type,
                ),
                alreadyOwned=_owned(group, store),
                gated=info.gated is not GateKind.open,
                facts=candidate_facts(group, repo=info.repo, info=info, configs=configs or {}),
            )
        )

    candidates.sort(key=_sort_key)
    recommendation, warnings = recommend(candidates, context_length=context_length, budget=budget)

    if info.gated is GateKind.manual:
        warnings.insert(
            0,
            "This model is gated and needs manual approval from its publisher, which can "
            "take days. Browsing and sizing work now; the download will fail with a 403 "
            "until access is granted and this hub has a token (the Library's settings, "
            "Where to find models).",
        )
    elif info.gated is GateKind.auto:
        warnings.insert(
            0,
            "This model is gated. Accept its licence on the model's own page and give "
            "this hub a token in the Library's settings (Where to find models); the "
            "download will fail with a 403 until both are done.",
        )

    if projectors:
        warnings.append(
            f"This is a multimodal model: {len(projectors)} vision "
            f"{'projector is' if len(projectors) == 1 else 'projectors are'} published "
            "separately, and one has to be downloaded alongside the quant for the model "
            "to see images. They are listed under `projectors`."
        )

    formats: list[ModelFormat] = []
    if gguf_groups:
        formats.append(ModelFormat.gguf)
    if st_groups:
        formats.append(ModelFormat.safetensors)

    other = [_to_catalogue_file(f, ModelFileRole.other) for f in [*gguf_other, *st_other]]

    return CatalogueModel(
        repo=info.repo,
        owner=info.owner,
        name=info.name,
        revision=revision,
        resolvedCommit=info.sha,
        gated=info.gated,
        private=bool(info.raw.get("private")),
        downloads=info.raw.get("downloads"),
        likes=info.raw.get("likes"),
        trendingScore=info.raw.get("trendingScore"),
        license=info.license,
        licenseName=image_catalogue.license_name(info),
        licenseLink=image_catalogue.license_link(info),
        baseModels=image_catalogue.base_models(info) or None,
        tags=info.tags,
        pipelineTag=info.raw.get("pipeline_tag"),
        libraryName=info.raw.get("library_name"),
        createdAt=info.raw.get("createdAt"),
        lastModified=info.raw.get("lastModified"),
        formats=formats,
        parameters=parameters,
        architecture=info.architecture,
        contextLength=info.context_length,
        chatTemplate=info.chat_template,
        candidates=candidates,
        projectors=[_to_catalogue_file(f, ModelFileRole.projector) for f in projectors],
        draftFiles=[_to_catalogue_file(f, ModelFileRole.draft) for f in drafts],
        otherFiles=other,
        totalSizeBytes=sum(f.size for f in files),
        recommended=recommendation,
        warnings=warnings,
    )


def build_search_result(
    entry: dict, *, source: str | None = None, hub_source: str | None = None
) -> CatalogueSearchResult:
    """One search row. No sizes, and deliberately so.

    `source` and `hub_source` name the hub it came from (`POST` search, LS4).

    Upstream's search response carries filenames without sizes, so a fit
    verdict on a row would cost one extra call per row — fifty API
    requests for one keystroke, against a budget of 500 per five
    minutes. Sizes and guidance live on the detail response.
    """
    repo = str(entry.get("id") or entry.get("modelId") or "")
    tags = [t for t in (entry.get("tags") or []) if isinstance(t, str)]

    formats = FORMAT_REGISTRY.detect_search_formats(entry)

    gated_raw = entry.get("gated")
    gated = (
        GateKind.auto
        if gated_raw == "auto"
        else GateKind.manual
        if gated_raw == "manual"
        else GateKind.open
    )

    license_tag = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
    task = image_catalogue.repo_task(entry.get("pipeline_tag"), entry.get("library_name"), tags)
    if task is not None and not formats:
        # A diffusers or single-file repo the tags do not label: its weights
        # are safetensors.
        formats = [ModelFormat.safetensors]

    return CatalogueSearchResult(
        repo=repo,
        owner=entry.get("author") or (repo.split("/")[0] if "/" in repo else None),
        name=repo.split("/")[-1] if repo else None,
        source=source,
        hubSource=hub_source,
        formats=formats,
        facts=search_facts(repo, formats, entry, source=source, task=task),
        task=task,
        kind=LibraryItemKind.lora if image_catalogue.is_lora_repo(tags) else None,
        gated=gated,
        private=bool(entry.get("private")),
        downloads=entry.get("downloads"),
        likes=entry.get("likes"),
        trendingScore=entry.get("trendingScore"),
        pipelineTag=entry.get("pipeline_tag"),
        libraryName=entry.get("library_name"),
        license=license_tag,
        tags=tags,
        createdAt=entry.get("createdAt"),
        lastModified=entry.get("lastModified"),
    )


def _words_match(query: str | None, haystack: Iterable[str | None]) -> bool:
    """Every word of the query is somewhere in the haystack, ignoring case."""
    words = (query or "").casefold().split()
    text = " ".join(h for h in haystack if h).casefold()
    return all(word in text for word in words)


def supported_rows(
    lists: Iterable[EngineModelList],
    *,
    source: str,
    hub_source: str | None,
    engine: EngineKind | None = None,
    query: str | None = None,
    fmt: ModelFormat | None = None,
    author: str | None = None,
) -> list[CatalogueSearchResult]:
    """An `engine_list` source's results (LS4): the models the engines say
    they support, in each engine's own order, filtered as a hub's are.

    Exact, not approximate: an entry names one file at a pinned revision, so
    its facts are that file's. The quantization follows the scan's filename
    rule, as every other candidate's does (B12); the engine's own name for
    the size is in `supported.quantization`."""
    rows: list[CatalogueSearchResult] = []
    for listed in lists:
        if engine is not None and listed.engine != engine:
            continue
        for model in listed.models:
            repo = model.source.repoId or ""
            owner = repo.split("/")[0] if "/" in repo else None
            if fmt is not None and model.format != fmt:
                continue
            if author and (owner or "").casefold() != author.casefold():
                continue
            haystack = [
                model.title,
                model.about,
                model.publisher,
                repo,
                model.quantization,
                model.id,
                listed.engine.value,
            ]
            if not _words_match(query, haystack):
                continue
            file = PurePosixPath(model.source.file).name if model.source.file else None
            rows.append(
                CatalogueSearchResult(
                    repo=repo,
                    owner=owner,
                    name=model.title,
                    source=source,
                    hubSource=hub_source,
                    engine=listed.engine,
                    supported=model,
                    formats=[model.format],
                    facts=[
                        EligibilityCandidate(
                            id=f"list:{source}:{listed.engine.value}:{model.id}",
                            format=model.format,
                            architecture=model.architecture,
                            quantization=(
                                gguf.quant_from_filename(file)
                                if file and model.format is ModelFormat.gguf
                                else None
                            ),
                            file=file,
                            sizeBytes=model.sizeBytes,
                        )
                    ],
                )
            )
    return rows


def candidate_size(files: list[FileMetadata], path: str) -> int | None:
    """The whole candidate's size, given one of its files.

    A split model's shards sum to more than the file on the launch line,
    so a preflight that scored the file it probed would understate the
    candidate by every other shard — 46.55 GiB against a real 50.90 GiB
    on the one verified example.
    """
    groups, _, _, _ = _gguf_groups(files)
    for group in groups:
        if any(f.path == path for f in group.files):
            return group.size
    return None


def candidate_shards(files: list[FileMetadata], path: str) -> list[str]:
    """The other shard paths belonging to the same GGUF candidate as `path`.

    Used by preflight to read secondary shard tensor tables (which carry no
    tokenizer and are a few kilobytes each) so MoE `expertBytes` and PLE
    `lazyBytes` are summed across the whole model instead of dropped on
    split files.
    """
    groups, _, _, _ = _gguf_groups(files)
    for group in groups:
        if any(f.path == path for f in group.files):
            return [f.path for f in group.files if f.path != path]
    return []


def quant_notes(tier: str | None) -> list[str]:
    """Reference prose for one tier, for a UI that wants it inline."""
    described = quants.describe(tier)
    notes = []
    if described is not None and described.guidance:
        notes.append(described.guidance)
    notes.extend(quants.suffix_notes(tier))
    return notes


# -- image repos (row 67a-2) ----------------------------------------------------


def pipelines_for(task: ModelTask | None) -> tuple[str | None, ...]:
    """The hub task labels one search by `task` asks for, one query each;
    `(None,)` is one query with no task filter, as before."""
    if task is ModelTask.image_generation:
        return image_catalogue.IMAGE_PIPELINES
    return (None,)


_SORT_KEYS = {
    "downloads": "downloads",
    "likes": "likes",
    "trending": "trendingScore",
    "modified": "lastModified",
    "created": "createdAt",
}


def merge_search_rows(rows: list[dict], *, sort: object, descending: bool) -> list[dict]:
    """One hub's rows from several queries (one per task label), once each,
    in the order the hub sorted each query by. A single query's rows keep
    the hub's own order unchanged."""
    seen: set[str] = set()
    unique = []
    for row in rows:
        repo = str(row.get("id") or row.get("modelId") or "")
        if repo in seen:
            continue
        seen.add(repo)
        unique.append(row)
    if len(unique) == len(rows) and not _from_several(rows):
        return unique
    field = _SORT_KEYS.get(getattr(sort, "value", str(sort)), "downloads")

    def key(row: dict) -> tuple[int, object]:
        value = row.get(field)
        return (0, value) if value is not None else (1, 0)

    present = [r for r in unique if r.get(field) is not None]
    absent = [r for r in unique if r.get(field) is None]
    present.sort(key=lambda r: r.get(field), reverse=descending)  # type: ignore[arg-type,return-value]
    return present + absent


def _from_several(rows: list[dict]) -> bool:
    return len({r.get("pipeline_tag") for r in rows}) > 1


def image_task(info: RepoInfo, files: list[FileMetadata]) -> ModelTask | None:
    """`image_generation` when the hub labels the repo so, or its files hold
    a diffusers folder."""
    task = image_catalogue.repo_task(
        info.raw.get("pipeline_tag"), info.raw.get("library_name"), info.tags
    )
    if task is None and image_catalogue.diffusers_roots(files):
        return ModelTask.image_generation
    return task


def _diffusers_role(path: str, index: int) -> ModelFileRole:
    parts = PurePosixPath(path).parts
    folder = parts[-2].lower() if len(parts) > 1 else ""
    name = _name(path)
    if name.endswith(".safetensors"):
        if folder in ("unet", "transformer"):
            return ModelFileRole.weights if index == 0 else ModelFileRole.shard
        if folder.startswith("vae"):
            return ModelFileRole.vae
        if folder.startswith("text_encoder"):
            return ModelFileRole.text_encoder
        return ModelFileRole.other
    if name.endswith(".json"):
        return ModelFileRole.config
    if folder.startswith("tokenizer"):
        return ModelFileRole.tokenizer
    return ModelFileRole.other


def _image_files(group: _Group, *, diffusers: bool) -> list[CatalogueFile]:
    if not diffusers:
        return [
            _to_catalogue_file(f, ModelFileRole.weights if i == 0 else ModelFileRole.shard)
            for i, f in enumerate(group.files)
        ]
    out = []
    weights_seen = 0
    for meta in group.files:
        role = _diffusers_role(meta.path, weights_seen)
        if role in (ModelFileRole.weights, ModelFileRole.shard):
            weights_seen += 1
        out.append(_to_catalogue_file(meta, role))
    return out


def _companion_file(placed: image_catalogue.Placed) -> CatalogueFile:
    entry = _to_catalogue_file(placed.meta, image_catalogue.companion_role(placed))
    return entry.model_copy(update={"slot": placed.slot})


def _image_recommendation(
    candidates: list[CatalogueCandidate], budget: MemoryBudget
) -> CatalogueRecommendation | None:
    """The largest image model that fits with room for one picture at the
    default size. The parts it needs are added on the companion plan."""
    fitting = [
        c
        for c in candidates
        if c.kind is not LibraryItemKind.lora and c.fit and c.fit.verdict is FitVerdict.fits
    ]
    if not fitting:
        return None
    best = max(fitting, key=_sort_key)
    assert best.fit is not None
    side = fit_mod.IMAGE_DEFAULT_SIDE
    return CatalogueRecommendation(
        label=best.label,
        reason=(
            f"{best.label} is the largest option that fits in GPU memory with room for one "
            f"{side}x{side} image: {fit_mod.format_bytes(best.sizeBytes)} of weights, "
            f"{fit_mod.format_bytes(best.fit.requiredBytes)} in total against "
            f"{fit_mod.format_bytes(budget.vramFreeBytes)} free. Its VAE and text encoders "
            "add to that; the parts list says how much."
        ),
    )


def build_image_model(
    *,
    info: RepoInfo,
    files: list[FileMetadata],
    revision: str,
    store: StateStore,
    budget: MemoryBudget,
    headers: dict[str, safetensors.SafetensorsHeader | None],
) -> CatalogueModel:
    """An image repo's detail (row 67a-2): diffusion candidates, one per quant;
    a diffusers folder as one candidate that keeps its folders; a LoRA each;
    and the VAEs and text encoders as `companions`."""
    lora_repo = image_catalogue.is_lora_repo(info.tags)
    placed = image_catalogue.place(files, headers=headers, lora_repo=lora_repo)
    parameters = info.parameters
    gguf_models = [p.meta for p in placed.models if _name(p.meta.path).endswith(".gguf")]
    gguf_groups, _projectors, _drafts, gguf_other = _gguf_groups(gguf_models)

    groups: list[tuple[_Group, bool, LibraryItemKind | None]] = [
        (g, False, None) for g in gguf_groups
    ]
    shards: dict[str, _Group] = {}
    for item in placed.models:
        if _name(item.meta.path).endswith(".gguf"):
            continue
        path = PurePosixPath(item.meta.path)
        shard = safetensors.shard_position(path)  # type: ignore[arg-type]
        if shard is not None:
            key = f"{path.parent}/{shard[0]}"
            group = shards.get(key)
            if group is None:
                group = shards[key] = _Group(
                    label=shard[0], format=ModelFormat.safetensors, shard_total=shard[2]
                )
                groups.append((group, False, None))
            group.files.append(item.meta)
            continue
        groups.append(
            (
                _Group(label=path.stem, format=ModelFormat.safetensors, files=[item.meta]),
                False,
                None,
            )
        )
    for root, members in placed.diffusers:
        label = PurePosixPath(root).name if root else info.name
        groups.append(
            (_Group(label=label, format=ModelFormat.safetensors, files=members), True, None)
        )
    for item in placed.loras:
        path = PurePosixPath(item.meta.path)
        groups.append(
            (
                _Group(
                    label=path.stem,
                    format=image_catalogue.candidate_format(item.meta.path),
                    files=[item.meta],
                ),
                False,
                LibraryItemKind.lora,
            )
        )

    arch = _gguf_architecture(info)
    candidates: list[CatalogueCandidate] = []
    for group, diffusers, kind in groups:
        group.files.sort(key=lambda m: (diffusers and _name(m.path) != "model_index.json", m.path))
        lora = kind is LibraryItemKind.lora
        is_gguf = group.format is ModelFormat.gguf
        first = PurePosixPath(group.files[0].path).name if group.files else None
        candidates.append(
            CatalogueCandidate(
                label=group.label,
                format=group.format,
                kind=kind,
                task=None if lora else ModelTask.image_generation,
                keepFolders=diffusers or None,
                files=_image_files(group, diffusers=diffusers),
                sizeBytes=group.size,
                quantization=group.quant if is_gguf else None,
                quantSource=QuantSource.filename if is_gguf and group.quant else None,
                bitsPerWeight=(
                    fit_mod.bits_per_weight(group.size, parameters) if is_gguf else None
                ),
                fit=None
                if lora
                else fit_mod.compute_image(weights_bytes=group.size, budget=budget),
                alreadyOwned=_owned(group, store),
                gated=info.gated is not GateKind.open,
                facts=None
                if lora
                else EligibilityCandidate(
                    id=f"catalogue:{info.repo}:{group.label}",
                    format=group.format,
                    task=ModelTask.image_generation,
                    architecture=arch if is_gguf else None,
                    quantization=gguf.quant_from_filename(first) if is_gguf and first else None,
                    file=first if not diffusers else None,
                    sizeBytes=group.size,
                ),
            )
        )
    candidates.sort(key=lambda c: (c.kind is LibraryItemKind.lora, *_sort_key(c)))

    warnings: list[str] = []
    if info.gated is GateKind.manual:
        warnings.append(
            "This model is gated and needs manual approval from its publisher, which can "
            "take days. The download will fail until access is granted and this hub has a "
            "token (the Library's settings, Where to find models)."
        )
    elif info.gated is GateKind.auto:
        warnings.append(
            "This model is gated. Accept its licence on the model's own page and give this "
            "hub a token in the Library's settings (Where to find models); the download "
            "will fail until both are done."
        )
    for root, members in placed.diffusers:
        if not any(
            m.path.lower().endswith("unet/diffusion_pytorch_model.safetensors") for m in members
        ):
            warnings.append(
                f"The diffusers folder {root or info.name!r} has no unet/: stable-diffusion.cpp "
                "does not load it as one model. Use a single-file or GGUF version."
            )
            break

    formats = sorted({c.format for c in candidates}, key=lambda f: f.value)
    other = [*placed.other, *gguf_other]
    return CatalogueModel(
        repo=info.repo,
        owner=info.owner,
        name=info.name,
        revision=revision,
        resolvedCommit=info.sha,
        gated=info.gated,
        private=bool(info.raw.get("private")),
        downloads=info.raw.get("downloads"),
        likes=info.raw.get("likes"),
        trendingScore=info.raw.get("trendingScore"),
        license=info.license,
        licenseName=image_catalogue.license_name(info),
        licenseLink=image_catalogue.license_link(info),
        tags=info.tags,
        pipelineTag=info.raw.get("pipeline_tag"),
        task=ModelTask.image_generation,
        kind=LibraryItemKind.lora if lora_repo else None,
        baseModels=image_catalogue.base_models(info) or None,
        companions=[_companion_file(p) for p in placed.companions],
        libraryName=info.raw.get("library_name"),
        createdAt=info.raw.get("createdAt"),
        lastModified=info.raw.get("lastModified"),
        formats=formats,
        parameters=parameters,
        architecture=info.architecture,
        candidates=candidates,
        projectors=[],
        draftFiles=[],
        otherFiles=[_to_catalogue_file(f, ModelFileRole.other) for f in other],
        totalSizeBytes=sum(f.size for f in files),
        recommended=_image_recommendation(candidates, budget),
        warnings=warnings,
    )
