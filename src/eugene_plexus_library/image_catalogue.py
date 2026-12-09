"""Image repos on the hub, before a download (row 67a-2).

**No list of models** (Troy, 2026-12-08: no model kind uses a curated list).
A repo is an image repo when the hub says so (its task label, its library)
or its files do (a `model_index.json`), and every file is told apart by
where it sits and what its own tensors are:

* a folder name that is a convention of the engine and the formats, not a
  model: stable-diffusion.cpp's model-folder categories (`vae`,
  `text_encoders`, `diffusion_models`, `loras`, ...) and diffusers' part
  folders (`vae/`, `text_encoder/`, `unet/`, `transformer/`);
* else the file's own safetensors header, read over HTTP Range (two small
  requests), classified as a scan classifies a file on disk
  (`image_files.classify`);
* else its name, as a last guess the person can override.

What comes out has the shape a language model's repo has: candidates (the
diffusion weights, one per quant; a diffusers folder as one; a LoRA each)
and `companions` (VAEs and text encoders, each with the slot it fills), the
way `projectors` sit beside a language model.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any

from . import image_files
from ._generated.models import LibraryItemKind, ModelFileRole, ModelFormat, ModelTask
from .formats import safetensors
from .hub import FileMetadata, RepoInfo

#: The hub's task labels for image models: what a search by
#: `image_generation` asks for, one hub query each.
IMAGE_PIPELINES = ("text-to-image", "image-to-image")
#: The hub's library names that mean diffusion weights.
IMAGE_LIBRARIES = ("diffusers", "diffusion-single-file")
MODEL_INDEX = "model_index.json"

#: Folder names, by the part they hold. stable-diffusion.cpp's own
#: model-folder categories (examples/server/api.md, slot ids and search
#: directories, master-1206) and diffusers' part folders; ComfyUI's `clip`
#: and `unet` mean the same.
_VAE_DIRS = frozenset({"vae", "vae_approx"})
_TEXT_DIRS = frozenset(
    {"text_encoders", "text_encoder", "text_encoder_2", "text_encoder_3", "clip"}
)
_LORA_DIRS = frozenset({"loras", "lora"})
#: The engine's own model-folder names (api.md), which a diffusers pipeline
#: never uses for a part (its folders are singular: `text_encoder`, `vae`):
#: a repo that holds a diffusers folder and single files for the engine
#: (`text_encoders/t5xxl_fp16.safetensors`) keeps the second set single.
_ENGINE_DIRS = frozenset(
    {"text_encoders", "diffusion_models", "checkpoints", "loras", "vae_approx", "clip"}
)
#: Folders whose files are none of the above: the engine loads them for
#: another feature (ControlNet, IP-Adapter, ...), or they are not weights.
_OTHER_DIRS = frozenset(
    {
        "controlnet",
        "model_patches",
        "clip_vision",
        "ipadapter",
        "photomaker",
        "pulid",
        "motion_modules",
        "upscale_models",
        "embeddings",
        "tokenizer",
        "tokenizers",
        "scheduler",
        "assets",
        "images",
        "samples",
    }
)
_WEIGHT_SUFFIXES = (".gguf", ".safetensors", ".sft")
#: A diffusers folder's files: its weights and the small files beside them.
#: Pickles (`.bin`, `.ckpt`, `.pt`) run code when loaded and are left out.
_DIFFUSERS_SUFFIXES = (".json", ".safetensors", ".txt", ".model", ".jinja")
_VARIANT_RE = re.compile(r"\.(fp16|bf16|fp32|non_ema|ema)\.safetensors$", re.IGNORECASE)

MAX_HEADER_READS = 16
"""Safetensors headers one detail call reads to tell a file's part (two
small Range requests each, cached). A repo with more undecided files keeps
the rest to its folder and name."""


def repo_task(pipeline_tag: Any, library_name: Any, tags: Iterable[str] = ()) -> ModelTask | None:
    """`image_generation` when the hub says the repo makes images."""
    if pipeline_tag in IMAGE_PIPELINES or library_name in IMAGE_LIBRARIES:
        return ModelTask.image_generation
    if any(t in IMAGE_PIPELINES for t in tags):
        return ModelTask.image_generation
    return None


def is_lora_repo(tags: Iterable[str]) -> bool:
    """A LoRA repo, as the hub tags one."""
    return any(t == "lora" or t.startswith("base_model:adapter:") for t in tags)


def base_models(info: RepoInfo) -> list[str]:
    """The repos the card names as its `base_model`, in its order, then any
    the hub's tags add (`base_model:<repo>`)."""
    out: list[str] = []
    raw = info.card_data.get("base_model")
    for value in raw if isinstance(raw, list) else [raw]:
        if isinstance(value, str) and "/" in value and value not in out:
            out.append(value.strip())
    for tag in info.tags:
        if tag.startswith("base_model:"):
            rest = tag.split(":", 1)[1]
            if ":" not in rest and "/" in rest and rest not in out:
                out.append(rest)
    return out


def license_name(info: RepoInfo) -> str | None:
    value = info.card_data.get("license_name")
    return value if isinstance(value, str) and value else None


def license_link(info: RepoInfo) -> str | None:
    value = info.card_data.get("license_link")
    return value if isinstance(value, str) and value else None


def _dirs(path: str) -> list[str]:
    return [part.lower() for part in PurePosixPath(path).parts[:-1]]


def _name(path: str) -> str:
    return PurePosixPath(path).name.lower()


def is_weights(path: str) -> bool:
    return _name(path).endswith(_WEIGHT_SUFFIXES)


def diffusers_roots(files: Iterable[FileMetadata]) -> list[str]:
    """The folders holding a `model_index.json` (`""` for the repo root)."""
    roots = []
    for meta in files:
        if _name(meta.path) == MODEL_INDEX:
            parent = str(PurePosixPath(meta.path).parent)
            roots.append("" if parent == "." else parent)
    return sorted(roots, key=len, reverse=True)


def _in_root(path: str, root: str) -> bool:
    """Inside a diffusers folder's part folders (not a file beside its
    `model_index.json`, which a repo like FLUX.1-dev uses for its single
    files)."""
    inner = path[len(root) + 1 :] if root else path
    if root and not path.startswith(root + "/"):
        return False
    if "/" in inner:
        return inner.split("/", 1)[0].lower() not in _ENGINE_DIRS
    return inner.lower() == MODEL_INDEX


def diffusers_files(files: Sequence[FileMetadata], root: str) -> list[FileMetadata]:
    """A diffusers folder's files, without pickles, pictures or a weights
    variant whose plain file is there too (`x.fp16.safetensors` beside
    `x.safetensors`)."""
    members = [
        f for f in files if _in_root(f.path, root) and _name(f.path).endswith(_DIFFUSERS_SUFFIXES)
    ]
    names = {f.path.lower() for f in members}
    kept = []
    for meta in members:
        if _VARIANT_RE.search(meta.path):
            plain = _VARIANT_RE.sub(".safetensors", meta.path).lower()
            if plain in names:
                continue
        kept.append(meta)
    kept.sort(key=lambda m: (_name(m.path) != MODEL_INDEX, m.path))
    return kept


@dataclass
class Placed:
    """Where one weights file of an image repo goes."""

    meta: FileMetadata
    role: str  # image_files kinds: checkpoint, diffusion, vae, text_encoder, lora, unknown
    slot: str | None = None
    family: str | None = None


@dataclass
class ImageRepo:
    """An image repo's files, sorted into what a person picks from."""

    diffusers: list[tuple[str, list[FileMetadata]]] = field(default_factory=list)
    models: list[Placed] = field(default_factory=list)
    companions: list[Placed] = field(default_factory=list)
    loras: list[Placed] = field(default_factory=list)
    other: list[FileMetadata] = field(default_factory=list)


def header_paths(files: Sequence[FileMetadata], *, lora_repo: bool = False) -> list[str]:
    """The safetensors files whose headers decide their part: a single file
    no folder decides, and a text encoder whose slot only its tensors say."""
    roots = diffusers_roots(files)
    out = []
    for meta in files:
        name = _name(meta.path)
        if not name.endswith((".safetensors", ".sft")) or any(
            _in_root(meta.path, r) for r in roots
        ):
            continue
        if safetensors.shard_position(PurePosixPath(name)) is not None:  # type: ignore[arg-type]
            continue
        dirs = set(_dirs(meta.path))
        if dirs & (_VAE_DIRS | _LORA_DIRS | _OTHER_DIRS) or lora_repo:
            continue
        out.append(meta.path)
    # Text encoders first: their slot has no other source; a loose file's
    # part falls back to its name.
    out.sort(key=lambda p: (not set(_dirs(p)) & _TEXT_DIRS, p))
    return out[:MAX_HEADER_READS]


def _slot_by_name(path: str, role: str) -> str:
    """The slot a part's name suggests: the engine's own slot ids appear in
    the files published for it (`clip_l.safetensors`, `t5xxl_fp16`)."""
    name = _name(path)
    if role == image_files.VAE:
        return "tae" if re.search(r"(^|[^a-z])tae", name) else "vae"
    for slot in ("clip_l", "clip_g", "t5xxl"):
        if slot in name:
            return slot
    if re.search(r"(^|[^a-z0-9])u?mt5|(^|[^a-z0-9])t5", name):
        return "t5xxl"
    return "llm"


def _by_name(path: str) -> str:
    """A loose weights file's part when nothing else says: a VAE or a LoRA by
    its name, else the model's own weights."""
    stem = PurePosixPath(path).stem.lower()
    words = set(re.split(r"[^a-z0-9]+", stem))
    if "vae" in words or stem in ("ae", "vae") or "taesd" in words:
        return image_files.VAE
    if "lora" in words:
        return image_files.LORA
    return image_files.DIFFUSION


def place(
    files: Sequence[FileMetadata],
    *,
    headers: Mapping[str, safetensors.SafetensorsHeader | None] | None = None,
    lora_repo: bool = False,
) -> ImageRepo:
    """Sort an image repo's files (module docstring)."""
    headers = headers or {}
    repo = ImageRepo()
    roots = diffusers_roots(files)
    taken: set[str] = set()
    for root in roots:
        members = [f for f in diffusers_files(files, root) if f.path not in taken]
        if any(m.path.lower().endswith(".safetensors") for m in members):
            repo.diffusers.append((root, members))
        taken.update(m.path for m in members)
    for meta in files:
        if meta.path in taken:
            continue
        if not is_weights(meta.path):
            repo.other.append(meta)
            continue
        dirs = set(_dirs(meta.path))
        header = headers.get(meta.path)
        found = (
            image_files.classify(
                sorted(header.elements), shapes=header.shapes, metadata=header.metadata
            )
            if header is not None
            else None
        )
        if dirs & _OTHER_DIRS:
            repo.other.append(meta)
        elif (
            lora_repo or dirs & _LORA_DIRS or (found is not None and found.kind == image_files.LORA)
        ):
            repo.loras.append(
                Placed(meta, image_files.LORA, family=found.family if found else None)
            )
        elif dirs & _VAE_DIRS:
            slot = found.slot if found and found.kind == image_files.VAE else None
            repo.companions.append(
                Placed(meta, image_files.VAE, slot=slot or _slot_by_name(meta.path, "vae"))
            )
        elif dirs & _TEXT_DIRS:
            if safetensors.shard_position(PurePosixPath(_name(meta.path))) is not None:  # type: ignore[arg-type]
                # One part of a split encoder: no single file to give the
                # engine, which loads one file a part.
                repo.other.append(meta)
                continue
            slot = found.slot if found and found.kind == image_files.TEXT_ENCODER else None
            if slot is None and found is not None and found.kind == image_files.LLM:
                slot = "llm"
            repo.companions.append(
                Placed(
                    meta,
                    image_files.TEXT_ENCODER,
                    slot=slot or _slot_by_name(meta.path, image_files.TEXT_ENCODER),
                    family=found.family if found else None,
                )
            )
        elif found is not None and found.kind in (image_files.VAE, image_files.TEXT_ENCODER):
            repo.companions.append(
                Placed(meta, found.kind, slot=found.slot or _slot_by_name(meta.path, found.kind))
            )
        elif found is not None and found.kind in (image_files.CHECKPOINT, image_files.DIFFUSION):
            repo.models.append(Placed(meta, found.kind, slot=found.slot, family=found.family))
        elif found is not None and found.kind == image_files.UNKNOWN and header is not None:
            repo.other.append(meta)
        else:
            kind = _by_name(meta.path)
            if kind == image_files.VAE:
                repo.companions.append(Placed(meta, kind, slot=_slot_by_name(meta.path, kind)))
            elif kind == image_files.LORA:
                repo.loras.append(Placed(meta, kind))
            else:
                repo.models.append(Placed(meta, kind))
    return repo


def companion_role(placed: Placed) -> ModelFileRole:
    return ModelFileRole.vae if placed.role == image_files.VAE else ModelFileRole.text_encoder


def item_kind(placed: Placed) -> LibraryItemKind | None:
    return LibraryItemKind.lora if placed.role == image_files.LORA else None


def candidate_format(path: str) -> ModelFormat:
    return ModelFormat.gguf if _name(path).endswith(".gguf") else ModelFormat.safetensors


__all__ = [
    "IMAGE_LIBRARIES",
    "IMAGE_PIPELINES",
    "MAX_HEADER_READS",
    "ImageRepo",
    "Placed",
    "base_models",
    "candidate_format",
    "companion_role",
    "diffusers_files",
    "diffusers_roots",
    "header_paths",
    "is_lora_repo",
    "item_kind",
    "license_link",
    "license_name",
    "place",
    "repo_task",
]
