"""Image models, their parts and LoRAs, told apart by their own tensors (row 67a).

**No list of architectures** (Troy, 2026-12-08: no curated model list of any
kind). Which diffusion families an engine runs is the engine's business, read
off its adapter's `accepts` and decided when it loads. All this module does is
tell a file's *kind* from the shape of its tensor names:

* a language model (llama.cpp's `blk.N.` naming, a tokenizer, a context
  length) is left alone, whatever else it is: a Qwen 3 GGUF is a chat model
  and can still fill an image model's `llm` slot;
* diffusion weights (UNet blocks or diffusion-transformer blocks), alone or
  bundled with their VAE and text encoders (a whole checkpoint);
* a VAE (an encoder and a decoder) or a TAE;
* a text encoder (T5, CLIP, or a language model's layers in one file);
* a LoRA (`lora_up`/`lora_down`, `lora_A`/`lora_B`, `.alpha`), with the family
  of base it was trained on, read from its own metadata first.

A family is a display label ("SDXL LoRA"), never a gate: a combination that
looks wrong is shown as a warning and the engine's own refusal is what fails.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ._generated.models import (
    ComponentDetail,
    ComponentRole,
    ImageModelDetail,
    ImageModelLayout,
    ImageSlot,
    ImageSlotSource,
    LibraryItemKind,
    LibraryModel,
    LoraDetail,
    LoraFamilySource,
    ModelCapabilities,
    ModelFile,
    ModelFileRole,
    ModelTask,
)

# --- what a file is ----------------------------------------------------------

LLM = "llm"
CHECKPOINT = "checkpoint"
DIFFUSION = "diffusion"
VAE = "vae"
TEXT_ENCODER = "text_encoder"
LORA = "lora"
UNKNOWN = "unknown"

#: Blocks only a denoising network has: UNet blocks (as a checkpoint prefixes
#: them, and as a bare UNet names them) and the diffusion-transformer block
#: lists, plus the timestep embedder every diffusion network carries. A
#: structural signature, not a list of models: a new transformer that keeps
#: any of these names is recognised without a change here.
_DIFFUSION_MARKERS = (
    "model.diffusion_model.",
    "double_blocks.",
    "single_blocks.",
    "joint_blocks.",
    "transformer_blocks.",
    "single_transformer_blocks.",
    "input_blocks.",
    "output_blocks.",
    "down_blocks.",
)
_TIMESTEP_MARKERS = (
    "time_embed",
    "time_embedding",
    "time_in.",
    "t_embedder.",
    "timestep_embed",
    "time_text_embed",
    "adaln_single",
)
#: A checkpoint bundles its VAE and text encoders under these prefixes.
_BUNDLED_VAE = ("first_stage_model.", "vae.")
_BUNDLED_TEXT = ("cond_stage_model.", "conditioner.embedders.", "text_encoders.", "te.")
_LORA_RE = re.compile(r"(lora_up|lora_down|lora_A|lora_B|lora\.up|lora\.down)\b|\.alpha$")
_LAYER_RE = re.compile(r"(?:layers|layer|blocks|block)\.(\d+)\.")


@dataclass(frozen=True)
class FileKind:
    """What one file is, read off its tensors and metadata."""

    kind: str
    #: The engine slot it most likely fills (`vae`, `tae`, `t5xxl`, `clip_l`,
    #: `clip_g`, `llm`), or for diffusion weights `model` (a whole checkpoint)
    #: or `diffusion_model`.
    slot: str | None = None
    family: str | None = None
    #: LoRA only.
    lora_task: ModelTask | None = None
    family_source: LoraFamilySource | None = None
    base_model: str | None = None
    rank: int | None = None

    @property
    def is_image_model(self) -> bool:
        return self.kind in (CHECKPOINT, DIFFUSION)


def _starts(names: Sequence[str], prefixes: Iterable[str]) -> bool:
    prefixes = tuple(prefixes)
    return any(name.startswith(prefixes) for name in names)


def _contains(names: Sequence[str], parts: Iterable[str]) -> bool:
    parts = tuple(parts)
    return any(part in name for name in names for part in parts)


def _max_layer(names: Iterable[str]) -> int | None:
    found = [int(m.group(1)) for n in names if (m := _LAYER_RE.search(n))]
    return max(found) if found else None


def _diffusion_family(names: Sequence[str], gguf_arch: str | None) -> str | None:
    """A display label for diffusion weights: the GGUF's own architecture when
    it declares one, else what the block names show."""
    if gguf_arch:
        return gguf_arch
    if _contains(names, ("double_blocks.",)):
        return "flux"
    if _contains(names, ("joint_blocks.",)):
        return "sd3"
    if _starts(names, ("conditioner.embedders.1.",)) or _contains(names, ("label_emb.",)):
        return "sdxl"
    if _starts(names, ("cond_stage_model.",)):
        return "sd1"
    return None


def _lora_family(names: Sequence[str], metadata: Mapping[str, Any]) -> tuple[str | None, Any]:
    """`(family, source)` of a LoRA: its own metadata first, then its tensors."""
    for key in ("ss_base_model_version", "modelspec.architecture", "general.architecture"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            text = value.strip().lower()
            for label, words in (
                ("sdxl", ("sdxl", "stable-diffusion-xl")),
                ("sd3", ("sd3", "stable-diffusion-3")),
                ("flux", ("flux",)),
                ("sd1", ("sd_v1", "sd1", "stable-diffusion-v1")),
                ("sd2", ("sd_v2", "sd2", "stable-diffusion-v2")),
            ):
                if any(w in text for w in words):
                    return label, LoraFamilySource.metadata
            # Keep the file's own word for a family this does not label.
            return text.split("/")[0], LoraFamilySource.metadata
    if _contains(names, ("double_blocks", "single_transformer_blocks", "single_blocks")):
        return "flux", LoraFamilySource.tensors
    if _contains(names, ("lora_te2_", "text_encoder_2")):
        return "sdxl", LoraFamilySource.tensors
    if _contains(names, ("joint_blocks",)):
        return "sd3", LoraFamilySource.tensors
    if _contains(names, ("lora_unet_", "lora_te_", "lora_te1_")):
        return "sd1", LoraFamilySource.tensors
    return None, None


def _lora_rank(names: Sequence[str], shapes: Mapping[str, Sequence[int]] | None) -> int | None:
    if not shapes:
        return None
    for name in names:
        if ("lora_down" in name or "lora_A" in name or "lora.down" in name) and name in shapes:
            shape = shapes[name]
            if shape:
                return int(shape[0])
    return None


def _text_encoder_slot(names: Sequence[str], shapes: Mapping[str, Sequence[int]] | None) -> str:
    """Which text-encoder slot a lone text encoder fills, from its tensors."""
    if _starts(names, ("encoder.block.", "shared.", "enc.blk.")) or _contains(
        names, ("relative_attention_bias",)
    ):
        return "t5xxl"
    if _contains(names, ("text_model.", "token_embedding")):
        width = None
        if shapes:
            for name, shape in shapes.items():
                if name.endswith("token_embedding.weight") and len(shape) == 2:
                    width = int(shape[1])
        if width is None:
            layers = _max_layer(names)
            return "clip_g" if layers is not None and layers >= 20 else "clip_l"
        return "clip_g" if width >= 1024 else "clip_l"
    return "llm"


def classify(
    names: Sequence[str],
    *,
    shapes: Mapping[str, Sequence[int]] | None = None,
    metadata: Mapping[str, Any] | None = None,
    gguf_arch: str | None = None,
) -> FileKind:
    """What a file of these tensors is. `metadata` is a safetensors header's
    `__metadata__` or a GGUF's key-value block."""
    metadata = metadata or {}
    if not names:
        return FileKind(UNKNOWN)
    if any(_LORA_RE.search(n) for n in names):
        family, source = _lora_family(names, metadata)
        llm_shaped = _contains(names, ("self_attn.", "mlp.", "q_proj", "blk.")) and not _contains(
            names, ("lora_unet", "lora_te", "double_blocks", "transformer_blocks", "unet.")
        )
        return FileKind(
            LORA,
            family=family,
            family_source=source,
            lora_task=ModelTask.text if llm_shaped else ModelTask.image_generation,
            base_model=_text(metadata.get("ss_sd_model_name"))
            or _text(metadata.get("general.base_model.0.name")),
            rank=_lora_rank(names, shapes),
        )
    diffusion = _starts(names, _DIFFUSION_MARKERS) or _contains(
        names, ("double_blocks.", "joint_blocks.", "transformer_blocks.")
    )
    timestep = _contains(names, _TIMESTEP_MARKERS)
    if diffusion or (timestep and not _starts(names, ("decoder.", "encoder."))):
        family = _diffusion_family(names, gguf_arch)
        bundled = _starts(names, _BUNDLED_VAE) and _starts(names, _BUNDLED_TEXT)
        if bundled:
            return FileKind(CHECKPOINT, slot="model", family=family)
        return FileKind(DIFFUSION, slot="diffusion_model", family=family)
    if _starts(names, ("decoder.", "encoder.")) and _contains(
        names, ("conv_in", "conv_out", "mid_block", "mid.", "layers.", "up_blocks", "up.")
    ):
        if _starts(names, ("encoder.block.",)):
            return FileKind(TEXT_ENCODER, slot="t5xxl", family="t5")
        tae = _contains(names, ("decoder.layers.", "encoder.layers.")) and not _contains(
            names, ("mid_block", "mid.", "up_blocks", "up.")
        )
        return FileKind(VAE, slot="tae" if tae else "vae")
    if _starts(names, ("first_stage_model.",)) and not _starts(names, _BUNDLED_TEXT):
        return FileKind(VAE, slot="vae")
    if _starts(
        names,
        ("encoder.block.", "shared.", "enc.blk.", "text_model.", "model.layers.", "model.embed_"),
    ) or _contains(names, ("text_model.encoder.",)):
        slot = _text_encoder_slot(names, shapes)
        family = {"t5xxl": "t5", "clip_l": "clip_l", "clip_g": "clip_g"}.get(slot)
        return FileKind(TEXT_ENCODER, slot=slot, family=family)
    return FileKind(UNKNOWN)


def _text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def classify_gguf(
    *,
    kv: Mapping[str, Any],
    tensor_names: Sequence[str] | None,
    general_type: str | None,
    lora_rank: int | None = None,
) -> FileKind:
    """What a GGUF is. A language model (a tokenizer or a context length, or
    llama.cpp's `blk.N.` tensors) is `llm` and stays what it was, except a
    llama.cpp LoRA (`general.type` `adapter`), which is a `lora` (row 61's
    shape) and an encoder-only T5, which is a text encoder."""
    arch = kv.get("general.architecture")
    arch = arch if isinstance(arch, str) else None
    names = list(tensor_names or ())
    if general_type == "adapter":
        return FileKind(
            LORA,
            family=arch,
            family_source=LoraFamilySource.metadata if arch else None,
            lora_task=ModelTask.text,
            base_model=_text(kv.get("general.base_model.0.name")),
            rank=lora_rank,
        )
    if names and _starts(names, ("enc.blk.",)) and not _starts(names, ("blk.", "dec.blk.")):
        return FileKind(TEXT_ENCODER, slot="t5xxl", family="t5")
    language = (
        "tokenizer.ggml.model" in kv
        or (arch is not None and f"{arch}.context_length" in kv)
        or _starts(names, ("blk.", "token_embd."))
    )
    if language:
        return FileKind(LLM)
    if not names:
        return FileKind(UNKNOWN)
    return classify(names, metadata=kv, gguf_arch=arch)


# --- turning a file into a library item ---------------------------------------


def as_image_model(
    model: LibraryModel, found: FileKind, *, layout: ImageModelLayout | None = None
) -> LibraryModel:
    """`model` (already built for its format) as an image model: no chat, no
    context, its weights in the slot they fill."""
    chosen = layout or (
        ImageModelLayout.checkpoint if found.kind == CHECKPOINT else ImageModelLayout.diffusion
    )
    weight_slot = "model" if chosen is not ImageModelLayout.diffusion else "diffusion_model"
    files = [
        f.model_copy(update={"slot": weight_slot}) if f.role is ModelFileRole.weights else f
        for f in model.files or []
    ]
    slots = [
        ImageSlot(
            id=weight_slot,
            kind=ComponentRole.diffusion,
            required=True,
            path=model.path,
            source=ImageSlotSource.bundled,
        )
    ]
    capabilities = (model.capabilities or ModelCapabilities()).model_copy(
        update={
            "chat": False,
            "embedding": False,
            "rerank": False,
            "vision": False,
            "chatTemplate": None,
            "imageGeneration": True,
        }
    )
    update: dict[str, Any] = {
        "kind": LibraryItemKind.model,
        "task": ModelTask.image_generation,
        "capabilities": capabilities,
        "contextLength": None,
        "files": files,
        "image": ImageModelDetail(layout=chosen, family=found.family, slots=slots, missing=[]),
    }
    if model.gguf is not None:
        update["gguf"] = model.gguf.model_copy(
            update={"chatTemplateFallback": None, "projectorPath": None}
        )
    return model.model_copy(update=update)


def as_component(model: LibraryModel, found: FileKind) -> LibraryModel:
    role = ComponentRole.vae if found.kind == VAE else ComponentRole.text_encoder
    file_role = ModelFileRole.vae if found.kind == VAE else ModelFileRole.text_encoder
    files = [
        f.model_copy(update={"role": file_role, "slot": found.slot})
        if f.role is ModelFileRole.weights
        else f
        for f in model.files or []
    ]
    capabilities = (model.capabilities or ModelCapabilities()).model_copy(
        update={"chat": False, "embedding": False, "rerank": False, "chatTemplate": None}
    )
    return model.model_copy(
        update={
            "kind": LibraryItemKind.component,
            "task": None,
            "contextLength": None,
            "capabilities": capabilities,
            "files": files,
            "component": ComponentDetail(role=role, slot=found.slot, family=found.family),
        }
    )


def as_lora(model: LibraryModel, found: FileKind) -> LibraryModel:
    capabilities = (model.capabilities or ModelCapabilities()).model_copy(
        update={"chat": False, "embedding": False, "rerank": False, "chatTemplate": None}
    )
    return model.model_copy(
        update={
            "kind": LibraryItemKind.lora,
            "task": None,
            "contextLength": None,
            "capabilities": capabilities,
            "lora": LoraDetail(
                task=found.lora_task,
                baseFamily=found.family,
                familySource=found.family_source,
                baseModel=found.base_model,
                rank=found.rank,
            ),
        }
    )


def as_item(model: LibraryModel, found: FileKind) -> LibraryModel | None:
    """The item `found` makes of `model`, or None when it is none of ours
    (an `llm` is returned unchanged by the caller; `unknown` is skipped)."""
    if found.is_image_model:
        return as_image_model(model, found)
    if found.kind in (VAE, TEXT_ENCODER):
        return as_component(model, found)
    if found.kind == LORA:
        return as_lora(model, found)
    return None


# --- diffusers folders ---------------------------------------------------------

MODEL_INDEX = "model_index.json"
#: The part a diffusers folder is loaded through by stable-diffusion.cpp, read
#: off its loader (`model_loader.cpp`, master-1206): it opens
#: `unet/diffusion_pytorch_model.safetensors` and the VAE and text encoders
#: beside it. A transformer folder (FLUX, SD3, ...) is not loaded as a folder.
DIFFUSERS_UNET = "unet/diffusion_pytorch_model.safetensors"
_FOLDER_ROLES = {
    "vae": ModelFileRole.vae,
    "vae_large": ModelFileRole.vae,
    "text_encoder": ModelFileRole.text_encoder,
    "text_encoder_2": ModelFileRole.text_encoder,
    "text_encoder_3": ModelFileRole.text_encoder,
}


def diffusers_files(directory: Path) -> list[ModelFile]:
    """Every file below a diffusers folder, with its role."""
    out: list[ModelFile] = []
    for current, dirs, names in os.walk(directory):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        for name in sorted(names):
            path = Path(current) / name
            try:
                size = path.stat().st_size
            except OSError:
                size = None
            relative = path.relative_to(directory).as_posix()
            part = relative.split("/", 1)[0] if "/" in relative else ""
            if name.endswith(".safetensors") and part in ("unet", "transformer"):
                role = ModelFileRole.weights if part == "unet" else ModelFileRole.shard
            elif name.endswith(".safetensors") and part in _FOLDER_ROLES:
                role = _FOLDER_ROLES[part]
            elif name.endswith(".json"):
                role = ModelFileRole.config
            elif part.startswith("tokenizer"):
                role = ModelFileRole.tokenizer
            else:
                role = ModelFileRole.other
            out.append(ModelFile(path=str(path), role=role, sizeBytes=size))
    if not any(f.role is ModelFileRole.weights for f in out):
        # A transformer folder: its first transformer file stands for its
        # weights, so the item has the one weights file every model has.
        for index, f in enumerate(out):
            if f.role is ModelFileRole.shard:
                out[index] = f.model_copy(update={"role": ModelFileRole.weights})
                break
    return out


def diffusers_architecture(directory: Path) -> str | None:
    try:
        raw = json.loads((directory / MODEL_INDEX).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    name = raw.get("_class_name") if isinstance(raw, dict) else None
    return name if isinstance(name, str) else None


def diffusers_note(directory: Path) -> str | None:
    """Why no engine here runs this folder, when that is so."""
    if (directory / DIFFUSERS_UNET).is_file():
        return None
    return (
        "No engine here runs this folder as one model: stable-diffusion.cpp loads a "
        "diffusers folder only through its UNet (unet/). Use a single-file or GGUF "
        "version of this model."
    )


# --- companions ------------------------------------------------------------------


def _parent(path: str) -> str:
    return os.path.normcase(os.path.dirname(os.path.normpath(path)))


def pair_companions(models: list[LibraryModel]) -> list[LibraryModel]:
    """Fill each image model's slots from the files beside it (same folder).

    Run over a whole scan's items, cached ones included, because a companion
    downloaded beside a model leaves the model's own file unchanged. What was
    paired before is cleared first, so a removed VAE stops being named.

    * A VAE or TAE component fills `vae` or `tae`.
    * Text-encoder components fill the slots their tensors show (`t5xxl`,
      `clip_l`, `clip_g`, `llm`).
    * With no text-encoder component beside it, exactly one language model
      GGUF beside it fills `llm` (Z-Image beside its Qwen 3); two or more
      leave the choice to the person, since any of them could be wrong.

    A diffusion network alone needs a VAE (or TAE) and at least one text
    encoder; a missing one is named in `ImageModelDetail.missing` and the
    slot's `need`. Which encoder an architecture needs is the engine's
    knowledge: it names the one it misses when it loads.
    """
    by_folder: dict[str, list[LibraryModel]] = {}
    for model in models:
        if model.path:
            by_folder.setdefault(_parent(model.path), []).append(model)
    out: list[LibraryModel] = []
    for model in models:
        if model.image is None or model.image.layout is not ImageModelLayout.diffusion:
            out.append(model)
            continue
        out.append(_paired(model, by_folder.get(_parent(model.path), [])))
    return out


def _paired(model: LibraryModel, neighbours: list[LibraryModel]) -> LibraryModel:
    own = [
        f
        for f in model.files or []
        if f.role not in (ModelFileRole.vae, ModelFileRole.text_encoder)
    ]
    weight_slots = (
        [s for s in model.image.slots if s.kind is ComponentRole.diffusion] if model.image else []
    )
    slots: list[ImageSlot] = list(weight_slots)
    files = list(own)
    components = [
        n
        for n in neighbours
        if n.kind is LibraryItemKind.component and n.component is not None and n.id != model.id
    ]
    taken: set[str] = set()
    for item in sorted(components, key=lambda m: m.path):
        slot = item.component.slot if item.component else None
        if not slot or slot in taken:
            continue
        taken.add(slot)
        kind = item.component.role if item.component else ComponentRole.vae
        slots.append(
            ImageSlot(
                id=slot,
                kind=kind,
                required=False,
                path=item.path,
                modelId=item.id,
                source=ImageSlotSource.same_folder,
            )
        )
        role = ModelFileRole.vae if kind is ComponentRole.vae else ModelFileRole.text_encoder
        for f in item.files or []:
            if f.role in (ModelFileRole.vae, ModelFileRole.text_encoder, ModelFileRole.weights):
                files.append(f.model_copy(update={"role": role, "slot": slot}))
    encoders = {"t5xxl", "clip_l", "clip_g", "llm", "llm_vision"}
    if not taken & encoders:
        llms = [
            n
            for n in neighbours
            if (n.kind in (None, LibraryItemKind.model))
            and n.task in (None, ModelTask.text)
            and n.format.value == "gguf"
            and n.id != model.id
            and n.capabilities is not None
            and n.capabilities.chat
        ]
        if len(llms) == 1:
            item = llms[0]
            taken.add("llm")
            slots.append(
                ImageSlot(
                    id="llm",
                    kind=ComponentRole.text_encoder,
                    required=False,
                    path=item.path,
                    modelId=item.id,
                    source=ImageSlotSource.same_folder,
                )
            )
            for f in item.files or []:
                if f.role in (ModelFileRole.weights, ModelFileRole.shard):
                    files.append(
                        f.model_copy(update={"role": ModelFileRole.text_encoder, "slot": "llm"})
                    )
    missing: list[str] = []
    if not taken & {"vae", "tae"}:
        missing.append("vae")
        slots.append(
            ImageSlot(
                id="vae",
                kind=ComponentRole.vae,
                required=True,
                source=ImageSlotSource.none,
                need="Add a VAE for this model: its file holds the diffusion network alone.",
            )
        )
    else:
        for index, entry in enumerate(slots):
            if entry.id in ("vae", "tae"):
                slots[index] = entry.model_copy(update={"required": True})
                break
    if not taken & encoders:
        missing.append("text_encoder")
        slots.append(
            ImageSlot(
                id="text_encoder",
                kind=ComponentRole.text_encoder,
                required=True,
                source=ImageSlotSource.none,
                need=(
                    "Add the text encoder this model was made with: its file holds the "
                    "diffusion network alone."
                ),
            )
        )
    size = sum(f.sizeBytes or 0 for f in files)
    assert model.image is not None
    return model.model_copy(
        update={
            "files": files,
            "fileCount": len(files),
            "sizeBytes": size or model.sizeBytes,
            "image": model.image.model_copy(update={"slots": slots, "missing": missing}),
        }
    )
