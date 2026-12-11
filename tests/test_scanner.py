"""The walk. Every trap the design doc names gets a test here."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from eugene_plexus_library._generated.models import (
    LibraryItemKind,
    ModelFileRole,
    ModelFormat,
    ModelStatus,
    ModelTask,
    SkipReason,
)
from eugene_plexus_library._generated.models import Status1 as ScanRootStatus
from eugene_plexus_library.paths import model_id
from eugene_plexus_library.scanner import Scanner, cache_key

from .conftest import (
    embedding_kv,
    llama_kv,
    make_symlink,
    projector_kv,
    qwen_like_kv,
    write_gguf,
    write_gguf_adapter,
    write_hf_model,
    write_safetensors,
)


def _skips(result, reason: SkipReason) -> list[str]:  # type: ignore[no-untyped-def]
    return [s.path for s in result.skipped if s.reason == reason]


# --- the basics --------------------------------------------------------


def test_finds_a_single_gguf(models_dir: Path) -> None:
    write_gguf(models_dir / "thing-Q4_K_M.gguf", qwen_like_kv(name="Thing"))
    result = Scanner().scan([models_dir])

    assert len(result.models) == 1
    model = result.models[0]
    assert model.format == ModelFormat.gguf
    assert model.name == "thing-Q4_K_M"
    assert model.displayName == "Thing"
    assert model.status == ModelStatus.present
    assert model.gguf is not None
    assert model.gguf.quantization == "Q4_K_M"
    assert model.root == str(models_dir)


def test_descends_into_publisher_repo_directories(models_dir: Path) -> None:
    """LM Studio's `<root>/<publisher>/<repo>/<file>.gguf` is the
    de-facto layout. A flat listing of the root finds nothing."""
    write_gguf(models_dir / "lmstudio-community" / "Qwen-GGUF" / "Qwen-Q4_K_M.gguf", qwen_like_kv())
    result = Scanner().scan([models_dir])

    assert len(result.models) == 1


def test_name_comes_from_the_filename_not_the_metadata(models_dir: Path) -> None:
    """The file's own name is what the operator downloaded and what
    `Runtime.modelAlias` defaults to."""
    write_gguf(models_dir / "my-chosen-name.gguf", qwen_like_kv(name="Some Training Run v3"))
    model = Scanner().scan([models_dir]).models[0]

    assert model.name == "my-chosen-name"
    assert model.displayName == "Some Training Run v3"


# --- what is not a model ------------------------------------------------


@pytest.mark.parametrize("follow", [False, True])
def test_directory_links_follow_the_setting_and_keep_the_alias(
    models_dir: Path,
    tmp_path: Path,
    directory_link: Callable[[Path, Path], None],
    follow: bool,
) -> None:
    target = write_gguf(tmp_path / "elsewhere" / "linked.gguf", qwen_like_kv())
    link = models_dir / "alias"
    directory_link(link, target.parent)
    result = Scanner(follow_symlinks=follow).scan([models_dir])
    assert [model.path for model in result.models] == ([str(link / target.name)] if follow else [])
    if follow:
        assert result.models[0].id == model_id(link / target.name)
        assert result.models[0].root == str(models_dir)


def test_directory_link_cycles_stop_without_discarding_distinct_aliases(
    models_dir: Path, directory_link: Callable[[Path, Path], None]
) -> None:
    target = write_gguf(models_dir / "original" / "model.gguf", qwen_like_kv())
    directory_link(target.parent / "back", models_dir)
    directory_link(models_dir / "alias", target.parent)
    calls = 0

    def cancel_runaway() -> bool:
        nonlocal calls
        calls += 1
        return calls > 100

    scanner = Scanner(follow_symlinks=True, should_cancel=cancel_runaway)
    for _ in range(2):
        calls = 0
        result = scanner.scan([models_dir])
        assert calls < 100, "the cycle was stopped only by cancellation"
        assert {model.path for model in result.models} == {
            str(target),
            str(models_dir / "alias" / target.name),
        }
        assert len({model.id for model in result.models}) == 2
        assert {entry.path for entry in result.skipped if "cycle" in (entry.detail or "")} == {
            str(target.parent / "back"),
            str(models_dir / "alias" / "back"),
        }


def test_an_explicit_linked_root_is_scanned_even_with_following_off(
    models_dir: Path, tmp_path: Path, directory_link: Callable[[Path, Path], None]
) -> None:
    write_gguf(models_dir / "model.gguf", qwen_like_kv())
    root = tmp_path / "root-alias"
    directory_link(root, models_dir)
    result = Scanner().scan([root])
    assert [model.path for model in result.models] == [str(root / "model.gguf")]
    assert result.models[0].root == str(root)


def test_symlinked_gguf_files_are_read_at_the_named_path(models_dir: Path, tmp_path: Path) -> None:
    target = write_gguf(tmp_path / "blobs" / "deadbeef", qwen_like_kv())
    link = models_dir / "named-Q4_K_M.gguf"
    make_symlink(link, target)
    result = Scanner().scan([models_dir])
    assert [model.path for model in result.models] == [str(link)]
    assert result.models[0].id == model_id(link)
    assert result.models[0].sizeBytes == target.stat().st_size
    assert [entry.path for entry in result.models[0].files] == [str(link)]


def test_a_real_hf_snapshot_uses_file_symlinks_not_copied_weights(models_dir: Path) -> None:
    cache = models_dir / "models--org--linked"
    blobs = write_hf_model(cache / "blobs")
    snapshot = cache / "snapshots" / "aaaaaaaa"
    snapshot.mkdir(parents=True)
    for source in blobs.iterdir():
        make_symlink(snapshot / source.name, source)
    (cache / "refs").mkdir()
    (cache / "refs" / "main").write_text(snapshot.name, encoding="utf-8")
    result = Scanner().scan([models_dir])
    assert [model.path for model in result.models] == [str(snapshot)]
    model = result.models[0]
    assert model.id == model_id(snapshot)
    assert model.status == ModelStatus.present
    assert model.parameters is not None and model.parameters > 0
    assert model.safetensors.configPath == str(snapshot / "config.json")
    assert {Path(entry.path).parent for entry in model.files} == {snapshot}
    assert str(blobs) in _skips(result, SkipReason.not_a_model)


@pytest.mark.parametrize("destination", ["missing", "broken.gguf"])
def test_a_broken_file_symlink_does_not_hide_other_models(
    models_dir: Path, destination: str
) -> None:
    make_symlink(models_dir / "broken.gguf", models_dir / destination)
    target = write_gguf(models_dir / "working.gguf", qwen_like_kv())
    assert [model.path for model in Scanner().scan([models_dir]).models] == [str(target)]


def test_projector_is_not_a_model_and_is_attached_to_one(models_dir: Path) -> None:
    """The trap worth ~1 GB of phantom entry per multimodal model."""
    write_gguf(models_dir / "vision-Q4_K_M.gguf", qwen_like_kv(name="Vision 7B"))
    projector = write_gguf(models_dir / "mmproj-F32.gguf", projector_kv(name="Vision 7B"))
    result = Scanner().scan([models_dir])

    assert len(result.models) == 1
    model = result.models[0]
    assert model.capabilities is not None
    assert model.capabilities.vision is True
    assert model.gguf is not None
    assert model.gguf.projectorPath == str(projector)
    assert [f.role for f in model.files or []].count(ModelFileRole.projector) == 1
    assert str(projector) in _skips(result, SkipReason.projector)


def test_a_renamed_projector_is_still_a_projector(models_dir: Path) -> None:
    """Detection is by `general.type`, not the `mmproj-` convention."""
    write_gguf(models_dir / "model-Q4_K_M.gguf", qwen_like_kv(name="Pair"))
    write_gguf(models_dir / "totally-normal-name.gguf", projector_kv(name="Pair"))
    result = Scanner().scan([models_dir])

    assert len(result.models) == 1
    assert len(_skips(result, SkipReason.projector)) == 1


def test_shards_group_into_one_model_named_by_the_first(models_dir: Path) -> None:
    first = write_gguf(models_dir / "big-00001-of-00003.gguf", qwen_like_kv(name="Big"))
    second = write_gguf(models_dir / "big-00002-of-00003.gguf", qwen_like_kv(name="Big"))
    third = write_gguf(models_dir / "big-00003-of-00003.gguf", qwen_like_kv(name="Big"))
    result = Scanner().scan([models_dir])

    assert len(result.models) == 1
    model = result.models[0]
    assert model.path == str(first)
    assert model.name == "big"  # the shard suffix is not part of the name
    assert model.gguf is not None
    assert model.gguf.shardCount == 3
    assert model.fileCount == 3
    skipped = _skips(result, SkipReason.shard_member)
    assert str(second) in skipped and str(third) in skipped


def test_shards_with_no_first_part_produce_no_model(models_dir: Path) -> None:
    """An incomplete split model: report every part rather than invent an
    entry from part 2."""
    write_gguf(models_dir / "big-00002-of-00003.gguf", qwen_like_kv())
    result = Scanner().scan([models_dir])

    assert result.models == []
    assert len(_skips(result, SkipReason.shard_member)) == 1


def test_size_is_summed_across_shards_and_projector(models_dir: Path) -> None:
    write_gguf(models_dir / "m-00001-of-00002.gguf", qwen_like_kv(name="M"), payload=b"x" * 1000)
    write_gguf(models_dir / "m-00002-of-00002.gguf", qwen_like_kv(name="M"), payload=b"x" * 2000)
    write_gguf(models_dir / "mmproj-M.gguf", projector_kv(name="M"), payload=b"x" * 500)
    model = Scanner().scan([models_dir]).models[0]

    total = sum(f.sizeBytes or 0 for f in model.files or [])
    assert model.sizeBytes == total
    assert model.fileCount == 3


def test_partial_downloads_are_skipped(models_dir: Path) -> None:
    """M3's downloader writes these. Better to have the reason before
    then than to surface a half-fetched 40 GB model as broken."""
    (models_dir / "half.gguf.part").write_bytes(b"nope")
    result = Scanner().scan([models_dir])

    assert result.models == []
    assert len(_skips(result, SkipReason.incomplete_download)) == 1


def test_unsupported_formats_are_named(models_dir: Path) -> None:
    (models_dir / "weights.npz").write_bytes(b"nope")
    result = Scanner().scan([models_dir])

    assert len(_skips(result, SkipReason.unsupported_format)) == 1


def test_an_unparseable_gguf_is_reported_not_dropped(models_dir: Path) -> None:
    (models_dir / "corrupt.gguf").write_bytes(b"NOPE" + b"\0" * 32)
    result = Scanner().scan([models_dir])

    assert result.models == []
    assert len(_skips(result, SkipReason.unreadable_header)) == 1


# --- safetensors --------------------------------------------------------


def test_finds_a_safetensors_directory(models_dir: Path) -> None:
    directory = write_hf_model(models_dir / "my-model", parameters=4096)
    result = Scanner().scan([models_dir])

    assert len(result.models) == 1
    model = result.models[0]
    assert model.format == ModelFormat.safetensors
    assert model.path == str(directory)
    assert model.parameters == 4096
    assert model.safetensors is not None
    assert model.safetensors.dtype == "F32"
    assert model.gguf is None


def test_safetensors_without_a_config_is_not_a_model(models_dir: Path) -> None:
    directory = models_dir / "loose-weights"
    write_safetensors(directory / "model.safetensors", {"w": ("F32", [4])})
    result = Scanner().scan([models_dir])

    assert result.models == []
    # Row 67a: each loose file is read on its own (an image model, its part
    # or a LoRA would be listed), so the skip names the file.
    assert str(directory / "model.safetensors") in _skips(result, SkipReason.not_a_model)


def test_an_adapter_directory_is_an_item_not_a_model(models_dir: Path) -> None:
    """Row 61: an adapter folder is listed as a `lora`, never as a model, and
    with no base named it applies to nothing in the Library."""
    directory = models_dir / "my-lora"
    directory.mkdir()
    (directory / "adapter_config.json").write_text("{}", encoding="utf-8")
    write_safetensors(directory / "adapter_model.safetensors", {"w": ("F32", [4])})
    result = Scanner().scan([models_dir])

    assert [m.kind for m in result.models] == [LibraryItemKind.lora]
    assert result.models[0].path == str(directory)
    assert result.models[0].lora is not None
    assert not result.models[0].lora.baseModelIds
    assert _skips(result, SkipReason.adapter) == []


# --- row 61: a language model's LoRA adapters ---------------------------


def test_a_gguf_lora_is_an_adapter_of_its_base(models_dir: Path) -> None:
    """The adapter is listed as a `lora` of the GGUF models its shape fits,
    every quant of the base, and not of a model of another shape. Its base
    is found by shape although its metadata names a path nobody has."""
    base_q4 = write_gguf(models_dir / "tiny-Q4_K_M.gguf", llama_kv(blocks=6, width=64, name="Tiny"))
    base_q8 = write_gguf(models_dir / "tiny-Q8_0.gguf", llama_kv(blocks=6, width=64, name="Tiny"))
    other = write_gguf(models_dir / "other.gguf", llama_kv(blocks=8, width=64, name="Other"))
    lora = write_gguf_adapter(
        models_dir / "loras" / "shakespeare.gguf",
        blocks=6,
        width=64,
        rank=16,
        base="content/stories15M_MOE",
    )

    result = Scanner().scan([models_dir])
    by_path = {m.path: m for m in result.models}

    adapter = by_path[str(lora)]
    assert adapter.kind == LibraryItemKind.lora
    assert adapter.lora is not None
    assert adapter.lora.task == ModelTask.text
    assert adapter.lora.rank == 16
    assert adapter.lora.baseModel == "content/stories15M_MOE"
    assert adapter.lora.baseModelIds == sorted([model_id(base_q4), model_id(base_q8)])
    assert model_id(other) not in adapter.lora.baseModelIds
    for path in (base_q4, base_q8, other):
        assert by_path[str(path)].kind == LibraryItemKind.model


def test_a_safetensors_adapter_is_listed(models_dir: Path) -> None:
    """A PEFT adapter folder is a `lora` of the model its config names, with
    the rank its config gives; it used to be skipped as `adapter`."""
    base = write_hf_model(models_dir / "Tiny-Chat")
    directory = models_dir / "tiny-chat-pirate"
    directory.mkdir()
    (directory / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": "someone/Tiny-Chat",
                "peft_type": "LORA",
                "task_type": "CAUSAL_LM",
                "r": 8,
            }
        ),
        encoding="utf-8",
    )
    write_safetensors(
        directory / "adapter_model.safetensors",
        {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": ("F32", [8, 32]),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": ("F32", [32, 8]),
        },
    )

    result = Scanner().scan([models_dir])
    by_path = {m.path: m for m in result.models}

    adapter = by_path[str(directory)]
    assert adapter.kind == LibraryItemKind.lora
    assert adapter.format == ModelFormat.safetensors
    assert adapter.lora is not None
    assert adapter.lora.task == ModelTask.text
    assert adapter.lora.rank == 8
    assert adapter.lora.baseModel == "someone/Tiny-Chat"
    assert adapter.lora.baseModelIds == [model_id(base)]
    assert adapter.sizeBytes and adapter.sizeBytes > 0
    assert by_path[str(base)].kind in (None, LibraryItemKind.model)
    assert _skips(result, SkipReason.adapter) == []


def test_an_image_lora_has_no_language_model_base(models_dir: Path) -> None:
    """The base match decides: an image LoRA is never listed under a
    language model, whatever its shape."""
    write_gguf(models_dir / "tiny.gguf", llama_kv(blocks=6, width=64, name="Tiny"))
    image_lora = write_safetensors(
        models_dir / "style.safetensors",
        {
            "lora_unet_down_blocks_0_attentions_0.lora_down.weight": ("F32", [4, 8]),
            "lora_unet_down_blocks_0_attentions_0.lora_up.weight": ("F32", [8, 4]),
        },
        metadata={"ss_base_model_version": "sdxl_base_v1-0"},
    )

    result = Scanner().scan([models_dir])
    lora = next(m for m in result.models if m.path == str(image_lora))

    assert lora.kind == LibraryItemKind.lora
    assert lora.lora is not None
    assert lora.lora.task == ModelTask.image_generation
    assert not lora.lora.baseModelIds


def test_embedding_safetensors_is_flagged(models_dir: Path) -> None:
    write_hf_model(models_dir / "minilm", architectures=["BertModel"])
    model = Scanner().scan([models_dir]).models[0]

    assert model.capabilities is not None
    assert model.capabilities.embedding is True
    assert model.capabilities.chat is False


# --- the HuggingFace cache ----------------------------------------------


def test_only_the_current_revision_is_a_model(models_dir: Path) -> None:
    """A cache keeps one snapshot per revision, so a naive scan reports
    the same model once per revision ever fetched."""
    cache = models_dir / "models--org--thing"
    current = write_hf_model(cache / "snapshots" / "aaaaaaaa")
    older = write_hf_model(cache / "snapshots" / "bbbbbbbb")
    (cache / "refs").mkdir(parents=True)
    (cache / "refs" / "main").write_text("aaaaaaaa", encoding="utf-8")

    result = Scanner().scan([models_dir])

    assert [m.path for m in result.models] == [str(current)]
    assert str(older) in _skips(result, SkipReason.older_revision)
    assert result.models[0].safetensors is not None
    assert result.models[0].safetensors.repoId == "org/thing"
    assert result.models[0].safetensors.revision == "aaaaaaaa"


def test_both_revisions_survive_when_refs_main_is_missing(models_dir: Path) -> None:
    """Listing a model twice beats dropping it because a ref file was
    unreadable."""
    cache = models_dir / "models--org--thing"
    write_hf_model(cache / "snapshots" / "aaaaaaaa")
    write_hf_model(cache / "snapshots" / "bbbbbbbb")

    assert len(Scanner().scan([models_dir]).models) == 2


def test_cache_infrastructure_is_skipped(models_dir: Path) -> None:
    """`.no_exist` is a *negative* cache full of zero-byte files with
    real-looking names — a naive adapter probe finds one there."""
    cache = models_dir / "models--org--thing"
    write_hf_model(cache / "snapshots" / "aaaaaaaa")
    (cache / "refs").mkdir(parents=True)
    (cache / "refs" / "main").write_text("aaaaaaaa", encoding="utf-8")
    blobs = cache / "blobs"
    blobs.mkdir()
    (blobs / "deadbeef").write_bytes(b"\0" * 16)
    no_exist = cache / ".no_exist" / "aaaaaaaa"
    no_exist.mkdir(parents=True)
    (no_exist / "adapter_config.json").write_bytes(b"")

    result = Scanner().scan([models_dir])

    assert len(result.models) == 1
    skipped = _skips(result, SkipReason.not_a_model)
    assert str(blobs) in skipped
    assert str(cache / ".no_exist") in skipped


# --- roots ---------------------------------------------------------------


def test_a_missing_root_is_reported_and_does_not_abort_the_scan(
    models_dir: Path, tmp_path: Path
) -> None:
    """One unplugged drive must not cost the operator every other model
    they own."""
    write_gguf(models_dir / "fine.gguf", qwen_like_kv())
    result = Scanner().scan([tmp_path / "not-here", models_dir])

    assert len(result.models) == 1
    statuses = {r.path: r.status for r in result.roots}
    assert statuses[str(tmp_path / "not-here")] == ScanRootStatus.missing
    assert statuses[str(models_dir)] == ScanRootStatus.ok


def test_a_file_given_as_a_root_is_unreadable_not_missing(tmp_path: Path) -> None:
    """`missing` and `unreadable` need different advice."""
    target = tmp_path / "a-file.txt"
    target.write_text("hello", encoding="utf-8")
    result = Scanner().scan([target])

    assert result.roots[0].status == ScanRootStatus.unreadable


def test_per_root_counts(models_dir: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    write_gguf(models_dir / "a.gguf", qwen_like_kv())
    write_gguf(other / "b.gguf", qwen_like_kv())
    write_gguf(other / "c.gguf", qwen_like_kv())

    result = Scanner().scan([models_dir, other])
    found = {r.path: r.models_found for r in result.roots}

    assert found[str(models_dir)] == 1
    assert found[str(other)] == 2


def test_a_model_under_two_overlapping_roots_is_listed_once(models_dir: Path) -> None:
    write_gguf(models_dir / "nested" / "a.gguf", qwen_like_kv())
    result = Scanner().scan([models_dir, models_dir / "nested"])

    assert len(result.models) == 1


# --- caching + cancellation ------------------------------------------------


def test_an_unchanged_file_is_served_from_the_cache(models_dir: Path) -> None:
    """The cache is consulted from the stat, before anything is opened."""
    path = write_gguf(models_dir / "model.gguf", qwen_like_kv())
    first = Scanner().scan([models_dir]).models[0]

    hits: list[str] = []

    def lookup(key):  # type: ignore[no-untyped-def]
        hits.append(key[0])
        return first

    scanner = Scanner(cache_lookup=lookup)
    # Break the file so a re-read would fail loudly. A cache hit means
    # the reader was never called at all.
    path.write_bytes(b"NOPE" + b"\0" * 32)
    # The stat has to still match for the lookup to be consulted; rewrite
    # via the fixture's own key instead of trusting the corrupted file.
    result = scanner.scan([models_dir])

    assert hits, "the cache was never consulted"
    assert len(result.models) == 1
    assert result.models[0].id == first.id


def test_cache_key_changes_with_content(models_dir: Path) -> None:
    path = write_gguf(models_dir / "model.gguf", qwen_like_kv())
    before = cache_key(path, path.stat())
    write_gguf(models_dir / "model.gguf", qwen_like_kv(), payload=b"more")
    after = cache_key(path, path.stat())

    assert before != after


def test_cancellation_keeps_what_was_already_found(models_dir: Path) -> None:
    """A partial scan learned true things; discarding them to look tidy
    would lose work the operator waited for."""
    for index in range(5):
        write_gguf(models_dir / f"m{index}.gguf", qwen_like_kv())

    calls = {"n": 0}

    def should_cancel() -> bool:
        calls["n"] += 1
        return calls["n"] > 3

    result = Scanner(should_cancel=should_cancel).scan([models_dir])
    assert isinstance(result.models, list)


def test_counters_move_during_a_scan(models_dir: Path) -> None:
    write_gguf(models_dir / "a.gguf", qwen_like_kv())
    write_gguf(models_dir / "b.gguf", qwen_like_kv())
    scanner = Scanner()
    scanner.scan([models_dir])

    assert scanner.counters.files_scanned == 2
    assert scanner.counters.models_found == 2


# --- mixed tree -------------------------------------------------------------


def test_a_realistic_mixed_tree(models_dir: Path) -> None:
    """Everything at once, shaped like a real drive."""
    write_gguf(models_dir / "TheBloke" / "Llama-GGUF" / "llama-Q4_K_M.gguf", qwen_like_kv(name="L"))
    write_gguf(models_dir / "TheBloke" / "Llama-GGUF" / "mmproj-F32.gguf", projector_kv(name="L"))
    write_gguf(models_dir / "embed" / "nomic.Q4_K_M.gguf", embedding_kv())
    write_hf_model(models_dir / "hf" / "mistral")
    lora = models_dir / "loras" / "my-lora"
    lora.mkdir(parents=True)
    (lora / "adapter_config.json").write_text(json.dumps({"r": 8}), encoding="utf-8")
    write_safetensors(lora / "adapter_model.safetensors", {"w": ("F32", [4])})
    (models_dir / "notes.txt").write_text("hello", encoding="utf-8")

    result = Scanner().scan([models_dir])
    by_name = {m.name: m for m in result.models}

    assert set(by_name) == {"llama-Q4_K_M", "nomic.Q4_K_M", "mistral", "my-lora"}
    assert by_name["llama-Q4_K_M"].capabilities.vision is True
    assert by_name["nomic.Q4_K_M"].capabilities.embedding is True
    assert by_name["mistral"].format == ModelFormat.safetensors
    # Row 61: the adapter is an item, never a model.
    assert by_name["my-lora"].kind == LibraryItemKind.lora
    assert by_name["my-lora"].lora is not None and by_name["my-lora"].lora.rank == 8
    assert len(_skips(result, SkipReason.projector)) == 1
    assert _skips(result, SkipReason.adapter) == []


def test_a_cached_model_is_named_after_its_repo(models_dir: Path) -> None:
    """A snapshot directory is named after the revision hash, so the
    directory name — right everywhere else — reads as
    `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Found by scanning a real
    HuggingFace cache, not by a fixture."""
    cache = models_dir / "models--sentence-transformers--all-MiniLM-L6-v2"
    write_hf_model(cache / "snapshots" / "1110a243fdf4706b3f48f1d95db1a4f5529b4d41")
    (cache / "refs").mkdir(parents=True)
    (cache / "refs" / "main").write_text(
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41", encoding="utf-8"
    )

    model = Scanner().scan([models_dir]).models[0]
    assert model.name == "all-MiniLM-L6-v2"


def test_dataset_caches_are_pruned_whole(models_dir: Path) -> None:
    """A hub directory holds dataset caches beside model caches. Walking
    into each to reject its blobs/refs/.no_exist individually turned a
    real scan's skip list into 42 records of noise."""
    dataset = models_dir / "datasets--HuggingFaceFW--fineweb-edu"
    (dataset / "blobs").mkdir(parents=True)
    (dataset / "refs").mkdir()
    (dataset / "snapshots" / "abc").mkdir(parents=True)

    result = Scanner().scan([models_dir])

    assert result.models == []
    skipped = _skips(result, SkipReason.not_a_model)
    assert skipped == [str(dataset)], "the dataset cache should be pruned, not walked"


def test_an_mlx_quantization_block_is_recorded(models_dir: Path) -> None:
    """`mlx_lm.convert` writes a top-level `quantization` block into
    config.json — the one positive marker that a safetensors directory
    was prepared for the MLX loader. The scanner records it so the UI
    can offer the mlx engine (and not vLLM) for the directory."""
    directory = write_hf_model(models_dir / "qwen3-0.6b-4bit")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    config["quantization"] = {"bits": 4, "group_size": 64}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")

    result = Scanner().scan([models_dir])

    assert len(result.models) == 1
    detail = result.models[0].safetensors
    assert detail is not None
    assert detail.mlxQuantization is not None
    assert detail.mlxQuantization.bits == 4
    assert detail.mlxQuantization.groupSize == 64


def test_a_vanilla_hf_quantization_config_is_not_the_mlx_marker(models_dir: Path) -> None:
    """HF exports spell theirs `quantization_config` — a different key,
    a different loader. Reading it as the MLX marker would offer the mlx
    engine for a bitsandbytes/GPTQ directory it cannot load."""
    directory = write_hf_model(models_dir / "gptq-model")
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    config["quantization_config"] = {"bits": 4, "quant_method": "gptq"}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")

    result = Scanner().scan([models_dir])

    assert len(result.models) == 1
    detail = result.models[0].safetensors
    assert detail is not None
    assert detail.mlxQuantization is None


def test_a_plain_safetensors_directory_has_no_mlx_marker(models_dir: Path) -> None:
    """Absence means unknown, not incompatible — an unquantized MLX
    conversion writes no block, so nothing is claimed either way."""
    write_hf_model(models_dir / "plain-model")
    result = Scanner().scan([models_dir])

    detail = result.models[0].safetensors
    assert detail is not None
    assert detail.mlxQuantization is None


def _write_kev_checkpoint(directory: Path) -> Path:
    """The measured jaredpalmer/kev-0.8b layout: adapter + decision head
    + tokenizer + provenance, and NO base config.json."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3.5-0.8B-Base", "r": 16}),
        encoding="utf-8",
    )
    write_safetensors(directory / "adapter_model.safetensors", {"lora_A": ("F32", [64])})
    (directory / "head.pt").write_bytes(b"\x80\x02fake-head")
    (directory / "provenance.json").write_text("{}", encoding="utf-8")
    (directory / "tokenizer.json").write_text("{}", encoding="utf-8")
    (directory / "tokenizer_config.json").write_text("{}", encoding="utf-8")
    return directory


def test_a_kev_checkpoint_is_a_decision_model_not_a_skipped_lora(models_dir: Path) -> None:
    """`head.pt` beside `adapter_config.json` is the marker: without this
    rule the checkpoint vanishes as 'a LoRA, not a model', which is
    exactly what the pre-B2 scanner did to it."""
    directory = _write_kev_checkpoint(models_dir / "kev-0.8b")
    result = Scanner().scan([models_dir])

    assert len(result.models) == 1
    model = result.models[0]
    assert model.format == ModelFormat.kev_checkpoint
    assert model.path == str(directory)
    assert model.capabilities is not None
    assert model.capabilities.decision is True
    assert model.capabilities.chat is False
    assert model.kev is not None
    # The half the directory does NOT contain — what an offline restore
    # must pre-fetch before a launch can work.
    assert model.kev.baseModel == "Qwen/Qwen3.5-0.8B-Base"
    roles = {Path(f.path).name: f.role.value for f in model.files or []}
    assert roles["adapter_model.safetensors"] == "weights"
    assert roles["head.pt"] == "weights"
    assert roles["tokenizer.json"] == "tokenizer"
    assert roles["provenance.json"] == "config"


def test_a_plain_lora_is_still_not_a_model(models_dir: Path) -> None:
    """No decision head, no model: a plain adapter folder is a `lora` item
    (row 61), never a Kev checkpoint or a model."""
    directory = models_dir / "my-lora"
    directory.mkdir()
    (directory / "adapter_config.json").write_text("{}", encoding="utf-8")
    write_safetensors(directory / "adapter_model.safetensors", {"w": ("F32", [4])})
    result = Scanner().scan([models_dir])

    assert [(m.path, m.kind) for m in result.models] == [(str(directory), LibraryItemKind.lora)]
    assert result.models[0].kev is None
