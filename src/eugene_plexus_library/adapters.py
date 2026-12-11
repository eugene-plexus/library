"""A language model's LoRA adapters and the Library models they apply to (row 61).

An adapter is a `lora` item whose `lora.task` is `text`: a llama.cpp GGUF
adapter (`general.type` `adapter`) or a PEFT adapter folder
(`adapter_config.json` and its weights). This module answers one question
two ways:

* at every scan, which Library models each adapter applies to
  (`LoraDetail.baseModelIds`), so the console lists it under its base;
* when a profile is saved, whether its `adapters` fit its model, so a
  mismatch is refused naming both rather than found when the engine loads.

**The judge is structural where it can be.** A GGUF adapter carries the
base's hyperparameters (`convert_lora_to_gguf.py` writes them), and
llama.cpp refuses an adapter whose architecture or tensor shapes differ
from the model's. So a GGUF adapter fits a GGUF model of the same
architecture, block count and embedding width, whatever either is called:
every quant of one base matches, and a base named `/content/stories15M_MOE`
in the adapter's metadata (a real one) still finds its model. A folder
adapter carries only the name it was trained against
(`base_model_name_or_path`), so it fits a model of that name.

No list of models or families: the base is read off the two files.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from ._generated.models import (
    EngineKind,
    LibraryItemKind,
    LibraryModel,
    ModelFormat,
    ModelStatus,
    ModelTask,
)


class Fit(Enum):
    FITS = "fits"
    MISMATCH = "mismatch"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Verdict:
    fit: Fit
    #: Why not, in one sentence naming both, when `fit` is `MISMATCH`.
    reason: str | None = None


def is_text_adapter(item: LibraryModel) -> bool:
    """A language model's adapter: a `lora` whose task is `text`."""
    return (
        item.kind is LibraryItemKind.lora
        and item.lora is not None
        and item.lora.task is ModelTask.text
    )


def _is_text_model(model: LibraryModel) -> bool:
    if model.kind not in (None, LibraryItemKind.model):
        return False
    if model.image is not None:
        return False
    return model.task in (None, ModelTask.text)


def _shape(item: LibraryModel) -> tuple[str, int, int] | None:
    """`(architecture, block count, embedding width)` from a GGUF's own KV
    block, or None when it does not carry all three."""
    if item.format is not ModelFormat.gguf or item.gguf is None:
        return None
    kv: dict[str, Any] = item.gguf.metadata or {}
    arch = kv.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        return None
    blocks = kv.get(f"{arch}.block_count")
    width = kv.get(f"{arch}.embedding_length")
    if not isinstance(blocks, int) or isinstance(blocks, bool):
        return None
    if not isinstance(width, int) or isinstance(width, bool):
        return None
    return arch, blocks, width


def _last_part(name: str | None) -> str | None:
    """`Qwen/Qwen2.5-0.5B-Instruct` -> `qwen2.5-0.5b-instruct`; a URL or a
    path keeps its last part. Case-folded, spaces read as dashes."""
    if not isinstance(name, str):
        return None
    text = name.strip().rstrip("/\\")
    if not text:
        return None
    text = text.replace("\\", "/").rsplit("/", 1)[-1]
    text = "-".join(text.split()).casefold()
    return text or None


def _adapter_names(adapter: LibraryModel) -> set[str]:
    names: set[str] = set()
    if adapter.lora is not None:
        part = _last_part(adapter.lora.baseModel)
        if part:
            names.add(part)
    kv: dict[str, Any] = (adapter.gguf.metadata or {}) if adapter.gguf is not None else {}
    for key in ("general.base_model.0.repo_url", "general.base_model.0.name"):
        part = _last_part(kv.get(key))
        if part:
            names.add(part)
    return names


def _model_names(model: LibraryModel) -> set[str]:
    names: set[str] = set()
    for value in (
        model.name,
        model.displayName,
        model.safetensors.repoId if model.safetensors is not None else None,
    ):
        part = _last_part(value)
        if part:
            names.add(part)
    return names


def _describe_shape(shape: tuple[str, int, int]) -> str:
    arch, blocks, width = shape
    return f"{arch}, {blocks} layers, width {width}"


def judge(adapter: LibraryModel, model: LibraryModel) -> Verdict:
    """Whether `adapter` applies to `model`, read off the two items."""
    if not is_text_adapter(adapter):
        return Verdict(
            Fit.MISMATCH,
            f"{adapter.name} is not a language model's LoRA adapter, so it cannot be held "
            f"beside {model.name}.",
        )
    if not _is_text_model(model):
        return Verdict(
            Fit.MISMATCH,
            f"{adapter.name} is a language model's adapter and {model.name} is not a "
            "language model.",
        )
    if adapter.format is ModelFormat.gguf:
        if model.format is not ModelFormat.gguf:
            return Verdict(
                Fit.MISMATCH,
                f"{adapter.name} is a GGUF adapter, which only llama.cpp loads, and "
                f"{model.name} is not a GGUF model.",
            )
        mine, theirs = _shape(adapter), _shape(model)
        if mine is not None and theirs is not None:
            if mine == theirs:
                return Verdict(Fit.FITS)
            return Verdict(
                Fit.MISMATCH,
                f"{adapter.name} was made for a model of {_describe_shape(mine)}; "
                f"{model.name} is {_describe_shape(theirs)}.",
            )
    elif model.format is ModelFormat.gguf:
        return Verdict(
            Fit.MISMATCH,
            f"{adapter.name} is an adapter folder, which only vLLM loads, and {model.name} "
            "is a GGUF model. Use a GGUF adapter with llama.cpp.",
        )
    if _adapter_names(adapter) & _model_names(model):
        return Verdict(Fit.FITS)
    return Verdict(Fit.UNKNOWN)


def match_bases(models: list[LibraryModel]) -> list[LibraryModel]:
    """Every text adapter with `lora.baseModelIds` set from this scan's
    models; every other item unchanged."""
    bases = [m for m in models if _is_text_model(m) and m.status is ModelStatus.present]
    out: list[LibraryModel] = []
    for item in models:
        if not is_text_adapter(item) or item.lora is None:
            out.append(item)
            continue
        ids = sorted(m.id for m in bases if judge(item, m).fit is Fit.FITS)
        if ids != (item.lora.baseModelIds or []):
            item = item.model_copy(
                update={"lora": item.lora.model_copy(update={"baseModelIds": ids})}
            )
        out.append(item)
    return out


#: Which adapter format each engine loads (row 61). An engine not here
#: loads no adapters beside a model.
ENGINE_FORMATS: dict[EngineKind, ModelFormat] = {
    EngineKind.llama_cpp: ModelFormat.gguf,
    EngineKind.vllm: ModelFormat.safetensors,
}


def profile_problem(
    model: LibraryModel,
    engine: EngineKind | None,
    entries: Sequence[Any],
    find: Any,
) -> str | None:
    """Why a profile of `model` may not hold `entries` (`AdapterEntry`), in
    one sentence, or None. `find(path)` is the store's item at a path."""
    if not entries:
        return None
    names: set[str] = set()
    for entry in entries:
        if entry.name in names:
            return f"Two adapters are named {entry.name}. Give each its own name."
        names.add(entry.name)
    if engine is not None and engine not in ENGINE_FORMATS:
        return (
            f"{engine.value} loads no LoRA adapters beside a model. Use llama.cpp or vLLM, "
            "or remove the adapters."
        )
    for entry in entries:
        item = find(entry.path)
        if item is None:
            return f"{entry.path} is not in the Library. Scan its folder, or choose another."
        verdict = judge(item, model)
        if verdict.fit is Fit.MISMATCH:
            return verdict.reason
        listed = item.lora.baseModelIds if item.lora is not None else None
        if verdict.fit is Fit.UNKNOWN and listed:
            return f"{item.name} was made for another model in your Library, not {model.name}."
        wanted = ENGINE_FORMATS.get(engine) if engine is not None else None
        if engine is not None and wanted is not None and item.format is not wanted:
            kind = "a GGUF adapter" if wanted is ModelFormat.gguf else "an adapter folder"
            return f"{engine.value} loads {kind}; {item.name} is not one."
    return None
