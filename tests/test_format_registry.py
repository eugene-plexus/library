"""Unit tests for the explicit FormatAdapter contract and FORMAT_REGISTRY (TD-8)."""

from __future__ import annotations

import json
from collections.abc import Mapping, Set
from pathlib import Path
from typing import Any

import pytest

from eugene_plexus_library import catalogue
from eugene_plexus_library._generated.models import (
    LibraryModel,
    ModelFileRole,
    ModelFormat,
    ModelStatus,
    SkipReason,
)
from eugene_plexus_library.formats.registry import (
    FORMAT_REGISTRY,
    FormatAdapter,
)
from eugene_plexus_library.scanner import Scanner
from tests.conftest import qwen_like_kv, write_gguf, write_hf_model, write_safetensors


def test_every_builtin_format_is_registered_and_distinct() -> None:
    expected_ids = {fmt.value for fmt in ModelFormat} | {"ollama"}
    registered_ids = FORMAT_REGISTRY.ids()

    # All IDs are unique and cover every ModelFormat plus the Ollama store adapter.
    assert len(registered_ids) == len(set(registered_ids))
    assert set(registered_ids) == expected_ids

    for fmt in ModelFormat:
        adapter = FORMAT_REGISTRY.require(fmt)
        assert isinstance(adapter, FormatAdapter)
        assert adapter.format_id == fmt.value
        assert adapter.model_format is fmt

    ollama_adapter = FORMAT_REGISTRY.require("ollama")
    assert isinstance(ollama_adapter, FormatAdapter)
    assert ollama_adapter.is_store_format is True
    assert ollama_adapter.is_folder_format is True
    assert ollama_adapter.model_format is ModelFormat.gguf


def test_registry_enforces_protocol_and_uniqueness() -> None:
    registry = FORMAT_REGISTRY.copy()

    class NotAnAdapter:
        format_id = "broken"

    with pytest.raises(TypeError, match="FormatAdapter"):
        registry.register(NotAnAdapter())  # type: ignore[arg-type]

    existing = registry.require(ModelFormat.gguf)
    with pytest.raises(ValueError, match="already registered"):
        registry.register(existing)

    # Explicit replace=True is allowed.
    registry.register(existing, replace=True)
    assert registry.get("gguf") is existing

    # Unregister removes the adapter cleanly.
    removed = registry.unregister("gguf")
    assert removed is existing
    assert registry.get("gguf") is None
    with pytest.raises(KeyError):
        registry.require("gguf")


def test_builtin_detection_metadata_and_lora_classification(tmp_path: Path) -> None:
    # GGUF file detection + metadata reading + file role.
    gguf_path = write_gguf(tmp_path / "demo-Q4_K_M.gguf", qwen_like_kv())
    file_adapter = FORMAT_REGISTRY.detect_file(gguf_path.name)
    assert file_adapter is not None and file_adapter.format_id == "gguf"
    meta = FORMAT_REGISTRY.read_metadata(ModelFormat.gguf, gguf_path)
    assert meta.architecture == "llama"
    assert FORMAT_REGISTRY.file_role(ModelFormat.gguf, "a-00001-of-00002.gguf", index=0) is (
        ModelFileRole.weights
    )
    assert FORMAT_REGISTRY.file_role(ModelFormat.gguf, "a-00002-of-00002.gguf", index=1) is (
        ModelFileRole.shard
    )

    # Safetensors full model directory vs standalone LoRA adapter.
    hf_dir = write_hf_model(tmp_path / "hf-model")
    hf_names = {p.name for p in hf_dir.iterdir()}
    folder_adapter = FORMAT_REGISTRY.detect_folder(hf_dir, hf_names)
    assert folder_adapter is not None and folder_adapter.format_id == "safetensors"
    assert FORMAT_REGISTRY.classify_adapter(hf_dir, hf_names) is False
    config = FORMAT_REGISTRY.read_metadata(ModelFormat.safetensors, hf_dir)
    assert config.architecture is not None

    lora_dir = tmp_path / "plain-lora"
    lora_dir.mkdir()
    (lora_dir / "adapter_config.json").write_text(json.dumps({"r": 8}), encoding="utf-8")
    write_safetensors(lora_dir / "adapter_model.safetensors", {"w": ("F32", [4])})
    lora_names = {p.name for p in lora_dir.iterdir()}
    assert FORMAT_REGISTRY.detect_folder(lora_dir, lora_names) is FORMAT_REGISTRY.require(
        ModelFormat.safetensors
    )
    assert FORMAT_REGISTRY.classify_adapter(lora_dir, lora_names) is True

    # Kev checkpoint takes precedence over safetensors and is NOT classified as a LoRA adapter.
    kev_dir = tmp_path / "kev-ckpt"
    kev_dir.mkdir()
    (kev_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-0.8B-Base"}), encoding="utf-8"
    )
    write_safetensors(kev_dir / "adapter_model.safetensors", {"w": ("F32", [4])})
    (kev_dir / "head.pt").write_bytes(b"head")
    kev_names = {p.name for p in kev_dir.iterdir()}
    assert FORMAT_REGISTRY.detect_folder(kev_dir, kev_names) is FORMAT_REGISTRY.require(
        ModelFormat.kev_checkpoint
    )
    assert FORMAT_REGISTRY.classify_adapter(kev_dir, kev_names) is False
    kev_meta = FORMAT_REGISTRY.read_metadata(ModelFormat.kev_checkpoint, kev_dir)
    assert kev_meta["base_model_name_or_path"] == "Qwen/Qwen3.5-0.8B-Base"

    # Ollama store is excluded from normal folder detection unless include_stores=True.
    ollama_dir = tmp_path / "ollama-store"
    (ollama_dir / "blobs").mkdir(parents=True)
    (ollama_dir / "manifests").mkdir(parents=True)
    assert FORMAT_REGISTRY.detect_folder(ollama_dir, set()) is None
    assert FORMAT_REGISTRY.detect_folder(
        ollama_dir, set(), include_stores=True
    ) is FORMAT_REGISTRY.require("ollama")


def test_custom_file_and_folder_adapters_work_without_editing_core_switches(
    tmp_path: Path,
) -> None:
    """Registering new file and folder FormatAdapters works end-to-end in
    FormatRegistry, Scanner, and search-entry matching without modifying core
    switch blocks."""

    class CustomFileAdapter:
        format_id = "custom_tensor_file"
        model_format = ModelFormat.prepared
        is_folder_format = False
        is_store_format = False
        priority = 15

        def detect_file(self, filename: str) -> bool:
            return filename.lower().endswith(".cmod")

        def detect_folder(self, directory: Path, names: Set[str]) -> bool:
            return False

        def read_metadata(self, path: Path) -> LibraryModel:
            data = json.loads(path.read_text(encoding="utf-8"))
            return LibraryModel(
                id=f"custom:{path.stem}",
                path=str(path),
                root=str(path.parent),
                format=ModelFormat.prepared,
                name=data["name"],
                status=ModelStatus.present,
                sizeBytes=path.stat().st_size,
                fileCount=1,
            )

        def classify_adapter(self, directory: Path, names: Set[str]) -> bool:
            return False

        def file_role(self, path: str, *, index: int = 0) -> ModelFileRole:
            return ModelFileRole.weights if path.endswith(".cmod") else ModelFileRole.other

        def matches_search_entry(self, entry: Mapping[str, Any]) -> bool:
            return "custom_tensor_file" in (entry.get("tags") or [])

    class CustomFolderAdapter:
        format_id = "custom_bundle_dir"
        model_format = None
        is_folder_format = True
        is_store_format = False
        priority = 12

        def detect_file(self, filename: str) -> bool:
            return False

        def detect_folder(self, directory: Path, names: Set[str]) -> bool:
            return "bundle.manifest.json" in names

        def read_metadata(self, path: Path) -> LibraryModel:
            manifest = json.loads((path / "bundle.manifest.json").read_text(encoding="utf-8"))
            return LibraryModel(
                id=f"bundle:{path.name}",
                path=str(path),
                root=str(path.parent),
                format=ModelFormat.prepared,
                name=manifest["title"],
                status=ModelStatus.present,
                sizeBytes=42,
                fileCount=1,
            )

        def classify_adapter(self, directory: Path, names: Set[str]) -> bool:
            return "is_lora.flag" in names

        def file_role(self, path: str, *, index: int = 0) -> ModelFileRole:
            return ModelFileRole.config if path.endswith(".json") else ModelFileRole.weights

        def matches_search_entry(self, entry: Mapping[str, Any]) -> bool:
            return False

    registry = FORMAT_REGISTRY.copy()
    registry.register(CustomFileAdapter())
    registry.register(CustomFolderAdapter())

    assert isinstance(registry.require("custom_tensor_file"), FormatAdapter)
    assert isinstance(registry.require("custom_bundle_dir"), FormatAdapter)
    assert registry.file_role("custom_bundle_dir", "bundle.manifest.json") is ModelFileRole.config
    assert registry.detect_search_formats({"tags": ["custom_tensor_file"]}) == [
        ModelFormat.prepared
    ]

    # Populate a root with:
    # 1. a custom loose model file (.cmod)
    # 2. a custom bundle directory (runnable)
    # 3. a custom bundle directory flagged as a LoRA adapter (must be skipped as adapter)
    # 4. a regular built-in GGUF model (built-ins remain unaffected)
    models = tmp_path / "models"
    models.mkdir()
    (models / "tiny.cmod").write_text(json.dumps({"name": "Tiny Custom"}), encoding="utf-8")

    bundle = models / "my-bundle"
    bundle.mkdir()
    (bundle / "bundle.manifest.json").write_text(
        json.dumps({"title": "My Custom Bundle"}), encoding="utf-8"
    )

    bundle_lora = models / "my-bundle-lora"
    bundle_lora.mkdir()
    (bundle_lora / "bundle.manifest.json").write_text(
        json.dumps({"title": "Bundle LoRA"}), encoding="utf-8"
    )
    (bundle_lora / "is_lora.flag").write_text("", encoding="utf-8")

    write_gguf(models / "standard.gguf", qwen_like_kv())

    result = Scanner(registry=registry).scan([models])
    names = {m.name for m in result.models}
    assert names == {"Tiny Custom", "My Custom Bundle", "standard"}
    adapter_skips = {s.path for s in result.skipped if s.reason is SkipReason.adapter}
    assert str(bundle_lora) in adapter_skips


def test_catalogue_uses_registry_for_roles_and_search_formats() -> None:
    assert catalogue._role_for("model.gguf", ModelFormat.gguf, index=0) is ModelFileRole.weights
    assert catalogue._role_for("head.pt", ModelFormat.kev_checkpoint, index=2) is (
        ModelFileRole.weights
    )
    assert catalogue._role_for("tokenizer.json", ModelFormat.safetensors, index=3) is (
        ModelFileRole.tokenizer
    )

    row = catalogue.build_search_result({"id": "mlx-community/demo", "tags": ["mlx"]})
    assert row.formats == [ModelFormat.safetensors]

    both = catalogue.build_search_result({"id": "org/dual", "tags": ["gguf", "safetensors"]})
    assert both.formats == [ModelFormat.gguf, ModelFormat.safetensors]
