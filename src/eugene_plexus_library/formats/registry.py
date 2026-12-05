"""Explicit format and source-store adapter contract (`FORMAT_REGISTRY`).

One `FormatAdapter` per on-disk model format or manifest-backed store. Each
adapter owns:
- its unique `format_id` (and wire `ModelFormat`, when applicable),
- file and folder detection (`detect_file`, `detect_folder`),
- header/config/manifest metadata reading (`read_metadata`),
- standalone LoRA/adapter classification (`classify_adapter`),
- per-file role mapping (`file_role`) and hub search matching
  (`matches_search_entry`).

`scanner.py` and `catalogue.py` query `FORMAT_REGISTRY` instead of duplicating
format-specific switch blocks, so adding or overriding a format requires only
implementing `FormatAdapter` and registering it.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Set
from pathlib import Path, PurePosixPath
from typing import Any, Protocol, runtime_checkable

from .. import prepared
from .._generated.models import ModelFileRole, ModelFormat
from . import gguf, kev, ollama, safetensors


@runtime_checkable
class FormatAdapter(Protocol):
    """Contract implemented by every model format or source-store adapter."""

    @property
    def format_id(self) -> str:
        """Unique string identifier (e.g. `'gguf'`, `'safetensors'`, `'ollama'`)."""
        ...

    @property
    def model_format(self) -> ModelFormat | None:
        """Wire `ModelFormat` for this adapter, or None for unmapped custom formats."""
        ...

    @property
    def is_folder_format(self) -> bool:
        """True when a model of this format is represented by a directory."""
        ...

    @property
    def is_store_format(self) -> bool:
        """True when this adapter represents an external manifest-backed store (e.g. Ollama)."""
        ...

    @property
    def priority(self) -> int:
        """Lower runs first when multiple adapters could match (e.g. kev before safetensors)."""
        ...

    def detect_file(self, filename: str) -> bool:
        """Return True if a loose filename or path belongs to this format."""
        ...

    def detect_folder(self, directory: Path, names: Set[str]) -> bool:
        """Return True if `directory` with direct file basenames `names` matches this format."""
        ...

    def read_metadata(self, path: Path) -> Any:
        """Read header, config, or manifest metadata from `path` without loading weights."""
        ...

    def classify_adapter(self, directory: Path, names: Set[str]) -> bool:
        """Return True if `directory` is a standalone LoRA/adapter rather than a runnable model."""
        ...

    def file_role(self, path: str, *, index: int = 0) -> ModelFileRole:
        """Classify a file path inside a model of this format into a `ModelFileRole`."""
        ...

    def matches_search_entry(self, entry: Mapping[str, Any]) -> bool:
        """Return True if a hub search response entry advertises this format."""
        ...


def _siblings_by_dir(entry: Mapping[str, Any]) -> dict[str, set[str]] | None:
    siblings = entry.get("siblings")
    if not isinstance(siblings, list):
        return None
    by_dir: dict[str, set[str]] = {}
    for item in siblings:
        if isinstance(item, dict) and isinstance(item.get("rfilename"), str):
            path = PurePosixPath(item["rfilename"])
            by_dir.setdefault(str(path.parent), set()).add(path.name)
    return by_dir


class PreparedFormatAdapter:
    """Engine-prepared models identified by `<name>.eugene-prepared.json`."""

    format_id: str = ModelFormat.prepared.value
    model_format: ModelFormat | None = ModelFormat.prepared
    is_folder_format: bool = False
    is_store_format: bool = False
    priority: int = 5

    def detect_file(self, filename: str) -> bool:
        return prepared.is_provenance(PurePosixPath(filename.replace("\\", "/")).name)

    def detect_folder(self, directory: Path, names: Set[str]) -> bool:
        return prepared.ENGINE_FILES_MARKER in names

    def read_metadata(self, path: Path) -> Any:
        return prepared.read(path)

    def classify_adapter(self, directory: Path, names: Set[str]) -> bool:
        return False

    def file_role(self, path: str, *, index: int = 0) -> ModelFileRole:
        return ModelFileRole.weights if index == 0 else ModelFileRole.other

    def matches_search_entry(self, entry: Mapping[str, Any]) -> bool:
        return False


class GgufFormatAdapter:
    """Single-file and sharded `.gguf` models."""

    format_id: str = ModelFormat.gguf.value
    model_format: ModelFormat | None = ModelFormat.gguf
    is_folder_format: bool = False
    is_store_format: bool = False
    priority: int = 10

    def detect_file(self, filename: str) -> bool:
        return PurePosixPath(filename.replace("\\", "/")).suffix.lower() == ".gguf"

    def detect_folder(self, directory: Path, names: Set[str]) -> bool:
        return False

    def read_metadata(self, path: Path) -> gguf.GgufMetadata:
        return gguf.read_metadata(path, tensors=True)

    def classify_adapter(self, directory: Path, names: Set[str]) -> bool:
        return False

    def file_role(self, path: str, *, index: int = 0) -> ModelFileRole:
        return ModelFileRole.weights if index == 0 else ModelFileRole.shard

    def matches_search_entry(self, entry: Mapping[str, Any]) -> bool:
        tags = [t for t in (entry.get("tags") or []) if isinstance(t, str)]
        return "gguf" in tags or entry.get("library_name") == "gguf"


class KevCheckpointFormatAdapter:
    """Kev decision checkpoints (`adapter_config.json` + `head.pt`).

    Higher priority than `SafetensorsFormatAdapter` so a checkpoint folder with
    `adapter_config.json` + `head.pt` is recognised as a launchable decision
    model rather than skipped as an ordinary LoRA adapter.
    """

    format_id: str = ModelFormat.kev_checkpoint.value
    model_format: ModelFormat | None = ModelFormat.kev_checkpoint
    is_folder_format: bool = True
    is_store_format: bool = False
    priority: int = 20

    def detect_file(self, filename: str) -> bool:
        return False

    def detect_folder(self, directory: Path, names: Set[str]) -> bool:
        return kev.is_checkpoint(set(names))

    def read_metadata(self, path: Path) -> dict[str, Any]:
        target = path / safetensors.ADAPTER_CONFIG_NAME if path.is_dir() else path
        raw = json.loads(target.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}

    def classify_adapter(self, directory: Path, names: Set[str]) -> bool:
        return False

    def file_role(self, path: str, *, index: int = 0) -> ModelFileRole:
        return kev.file_role(PurePosixPath(path.replace("\\", "/")).name.lower())

    def matches_search_entry(self, entry: Mapping[str, Any]) -> bool:
        by_dir = _siblings_by_dir(entry)
        if by_dir is None:
            return False
        return any(kev.is_checkpoint(names) for names in by_dir.values())


class SafetensorsFormatAdapter:
    """HuggingFace / MLX safetensors model directories."""

    format_id: str = ModelFormat.safetensors.value
    model_format: ModelFormat | None = ModelFormat.safetensors
    is_folder_format: bool = True
    is_store_format: bool = False
    priority: int = 30

    def detect_file(self, filename: str) -> bool:
        return PurePosixPath(filename.replace("\\", "/")).suffix.lower() == ".safetensors"

    def detect_folder(self, directory: Path, names: Set[str]) -> bool:
        return any(name.endswith(".safetensors") for name in names)

    def read_metadata(self, path: Path) -> safetensors.ModelConfig | safetensors.SafetensorsHeader:
        if path.is_dir():
            return safetensors.read_config(path / safetensors.CONFIG_NAME)
        return safetensors.read_header(path)

    def classify_adapter(self, directory: Path, names: Set[str]) -> bool:
        return safetensors.is_adapter_dir(directory, set(names))

    def file_role(self, path: str, *, index: int = 0) -> ModelFileRole:
        name = PurePosixPath(path.replace("\\", "/")).name.lower()
        if name.endswith(".safetensors"):
            return ModelFileRole.weights if index == 0 else ModelFileRole.shard
        if name.endswith(".index.json"):
            return ModelFileRole.index
        if "tokenizer" in name or name in ("vocab.json", "merges.txt"):
            return ModelFileRole.tokenizer
        if name.endswith(".json") or name.endswith(".jinja"):
            return ModelFileRole.config
        return ModelFileRole.other

    def matches_search_entry(self, entry: Mapping[str, Any]) -> bool:
        tags = [t for t in (entry.get("tags") or []) if isinstance(t, str)]
        tagged = (
            "safetensors" in tags
            or "mlx" in tags
            or entry.get("library_name") in ("transformers", "mlx")
        )
        if not tagged:
            return False
        by_dir = _siblings_by_dir(entry)
        if by_dir is None:
            return True
        has_kev = any(kev.is_checkpoint(names) for names in by_dir.values())
        if not has_kev:
            return True
        return any(
            not kev.is_checkpoint(names) and any(n.lower().endswith(".safetensors") for n in names)
            for names in by_dir.values()
        )


class OllamaStoreAdapter:
    """Manifest-backed Ollama model store (`blobs/` + `manifests[-v2]/`)."""

    format_id: str = "ollama"
    model_format: ModelFormat | None = ModelFormat.gguf
    is_folder_format: bool = True
    is_store_format: bool = True
    priority: int = 40

    def detect_file(self, filename: str) -> bool:
        return False

    def detect_folder(self, directory: Path, names: Set[str]) -> bool:
        return ollama.is_store(directory)

    def read_metadata(self, path: Path) -> tuple[list[ollama.StoreModel], list[ollama.StoreSkip]]:
        return ollama.read_store(path)

    def classify_adapter(self, directory: Path, names: Set[str]) -> bool:
        return False

    def file_role(self, path: str, *, index: int = 0) -> ModelFileRole:
        return ModelFileRole.weights if index == 0 else ModelFileRole.other

    def matches_search_entry(self, entry: Mapping[str, Any]) -> bool:
        return False


class FormatRegistry:
    """Registry of `FormatAdapter` instances keyed by unique `format_id`."""

    def __init__(self, adapters: Iterable[FormatAdapter] = ()) -> None:
        self._adapters: dict[str, FormatAdapter] = {}
        for adapter in adapters:
            self.register(adapter)

    def register(self, adapter: FormatAdapter, *, replace: bool = False) -> None:
        """Register an adapter. Rejects duplicate `format_id` unless `replace=True`."""
        if not isinstance(adapter, FormatAdapter):
            raise TypeError(f"{adapter!r} does not implement FormatAdapter")
        ident = adapter.format_id
        if not isinstance(ident, str) or not ident.strip():
            raise ValueError("FormatAdapter.format_id must be a non-empty string")
        if ident in self._adapters and not replace:
            raise ValueError(f"Format adapter {ident!r} is already registered")
        self._adapters[ident] = adapter

    def unregister(self, format_id: str) -> FormatAdapter | None:
        """Remove and return the adapter registered under `format_id`, or None."""
        return self._adapters.pop(format_id, None)

    def get(self, format_id: str | ModelFormat) -> FormatAdapter | None:
        """Return the adapter for `format_id` (or `ModelFormat`), or None."""
        key = format_id.value if isinstance(format_id, ModelFormat) else format_id
        return self._adapters.get(key)

    def require(self, format_id: str | ModelFormat) -> FormatAdapter:
        """Return the adapter for `format_id`, raising `KeyError` if unregistered."""
        found = self.get(format_id)
        if found is None:
            raise KeyError(f"No format adapter registered for {format_id!r}")
        return found

    def all(self) -> tuple[FormatAdapter, ...]:
        """All registered adapters ordered deterministically by `(priority, format_id)`."""
        return tuple(sorted(self._adapters.values(), key=lambda a: (a.priority, a.format_id)))

    def ids(self) -> tuple[str, ...]:
        """Registered `format_id`s in priority order."""
        return tuple(a.format_id for a in self.all())

    def detect_file(
        self, filename: str, *, include_folder_formats: bool = False
    ) -> FormatAdapter | None:
        """Return the highest-priority adapter matching loose file `filename`."""
        for adapter in self.all():
            if not include_folder_formats and adapter.is_folder_format:
                continue
            if adapter.detect_file(filename):
                return adapter
        return None

    def detect_folder(
        self,
        directory: Path,
        names: Set[str],
        *,
        include_stores: bool = False,
        folder_only: bool = True,
    ) -> FormatAdapter | None:
        """Return the highest-priority adapter matching `directory` and its file basenames."""
        for adapter in self.all():
            if folder_only and not adapter.is_folder_format:
                continue
            if not include_stores and adapter.is_store_format:
                continue
            if adapter.detect_folder(directory, names):
                return adapter
        return None

    def classify_adapter(self, directory: Path, names: Set[str]) -> bool:
        """Return True when the matching folder adapter classifies `directory` as a LoRA/adapter."""
        matched = self.detect_folder(directory, names)
        if matched is None:
            return False
        return matched.classify_adapter(directory, names)

    def read_metadata(self, format_id: str | ModelFormat, path: Path) -> Any:
        """Invoke the registered adapter's metadata reader for `path`."""
        return self.require(format_id).read_metadata(path)

    def is_folder_format(self, format_id: str | ModelFormat) -> bool:
        """Return True if `format_id` is registered as a directory-based model format."""
        adapter = self.get(format_id)
        return bool(adapter is not None and adapter.is_folder_format)

    def file_role(
        self, format_id: str | ModelFormat, path: str, *, index: int = 0
    ) -> ModelFileRole:
        """Map `path` to a `ModelFileRole` using the registered adapter for `format_id`."""
        adapter = self.get(format_id)
        if adapter is None:
            return ModelFileRole.other
        return adapter.file_role(path, index=index)

    def detect_search_formats(self, entry: Mapping[str, Any]) -> list[ModelFormat]:
        """Return every distinct `ModelFormat` advertised by a hub search result entry."""
        formats: list[ModelFormat] = []
        for adapter in self.all():
            if adapter.model_format is None or adapter.is_store_format:
                continue
            if adapter.matches_search_entry(entry) and adapter.model_format not in formats:
                formats.append(adapter.model_format)
        return formats

    def copy(self) -> FormatRegistry:
        """Return a shallow copy containing the same registered adapters."""
        return FormatRegistry(self.all())


FORMAT_REGISTRY = FormatRegistry(
    (
        PreparedFormatAdapter(),
        GgufFormatAdapter(),
        KevCheckpointFormatAdapter(),
        SafetensorsFormatAdapter(),
        OllamaStoreAdapter(),
    )
)

__all__ = [
    "FORMAT_REGISTRY",
    "FormatAdapter",
    "FormatRegistry",
    "GgufFormatAdapter",
    "KevCheckpointFormatAdapter",
    "OllamaStoreAdapter",
    "PreparedFormatAdapter",
    "SafetensorsFormatAdapter",
]
