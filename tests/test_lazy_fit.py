"""Lazy-read PLE/Engram tensors (`per_layer_token_embd.weight` > 4 GiB) and
multi-shard Hub preflight.

In llama.cpp b13045 (`src/llama-model-loader.cpp`, `lazy_read::add`),
`LLAMA_LAZY_MODE_AUTO` keeps `per_layer_token_embd.weight` lazily memory-mapped
on host/disk rather than loading it into GPU VRAM whenever its size strictly
exceeds 4 GiB (Qwen 4 PLE, Gemma 4 PLE, DeepSeek V4.1 / HY-V4-Flash Engram).
"""

from __future__ import annotations

import io
import struct
from pathlib import Path

import pytest

from eugene_plexus_library import catalogue, engine_fit, hub, preflight
from eugene_plexus_library import fit as fit_mod
from eugene_plexus_library._generated.models import (
    EligibilityEngine,
    EngineFitModel,
    FitModelKind,
    FitOffload,
    FitQuestion,
    FitVerdict,
    HostHardware,
    KvCacheType,
)
from eugene_plexus_library.formats import gguf

from .conftest import pad_gguf, qwen_like_kv, write_gguf

GIB = 2**30
F32, Q8_0, Q4_K, UNKNOWN = 0, 8, 12, 99


def _tensor(name: str, dims: list[int], ggml_type: int, offset: int = 0) -> bytes:
    raw = name.encode()
    out = struct.pack("<Q", len(raw)) + raw + struct.pack("<I", len(dims))
    out += b"".join(struct.pack("<Q", d) for d in dims)
    return out + struct.pack("<I", ggml_type) + struct.pack("<Q", offset)


def _header_bytes(
    kv: dict[str, object], tensors: list[tuple[str, list[int], int]], tmp_path: Path, name: str
) -> bytes:
    payload = b"".join(_tensor(n, d, t) for n, d, t in tensors)
    path = write_gguf(tmp_path / name, kv, tensor_count=len(tensors), payload=payload)
    return path.read_bytes()


def _qwen4_kv(shard_no: int = 0, shard_count: int = 2) -> dict[str, object]:
    return {
        "general.architecture": "qwen4exp",
        "general.file_type": 15,
        "general.name": "Qwen4-35B-A3B",
        "qwen4exp.block_count": 41,
        "qwen4exp.full_attention_interval": 4,
        "qwen4exp.context_length": 1_048_576,
        "qwen4exp.embedding_length": 2048,
        "qwen4exp.attention.head_count": 16,
        "qwen4exp.attention.head_count_kv": 2,
        "qwen4exp.attention.key_length": 256,
        "qwen4exp.attention.value_length": 256,
        "split.no": shard_no,
        "split.count": shard_count,
        "tokenizer.ggml.tokens": [f"t{i}" for i in range(16)],
    }


def _budget(vram_gib: float, ram_gib: float, *, vram_total_gib: float | None = None):
    hardware = HostHardware.model_validate(
        {"hostname": "t", "os": "windows", "arch": "x64", "gpus": [], "ramTotalBytes": 64 * GIB}
    )
    return fit_mod.budget_from_hardware(
        hardware,
        vram_override=int(vram_gib * GIB),
        ram_override=int(ram_gib * GIB),
        vram_total_override=int(vram_total_gib * GIB) if vram_total_gib is not None else None,
    )


# --------------------------------------------------------------------------- #
# GGUF tensor table: lazy_bytes classification
# --------------------------------------------------------------------------- #


def test_per_layer_token_embd_over_4gib_is_recorded_as_lazy_bytes(tmp_path: Path) -> None:
    # 128 * 160_000_000 in Q4_K -> 128 * 160_000_000 // 256 * 144 = 11,520,000,000 B (> 4 GiB)
    raw = _header_bytes(
        _qwen4_kv(shard_no=1, shard_count=2),
        [("per_layer_token_embd.weight", [128, 160_000_000], Q4_K)],
        tmp_path,
        "ple-big.gguf",
    )
    meta = gguf.read_metadata_stream(io.BytesIO(raw), name="ple-big.gguf", tensors=True)
    expected = 128 * 160_000_000 // 256 * 144
    assert meta.lazy_bytes == expected
    assert meta.expert_bytes == 0
    assert meta.tensor_bytes == expected


def test_per_layer_token_embd_at_or_below_4gib_is_not_lazy(tmp_path: Path) -> None:
    # Exactly 4 GiB in F32: 1024 * 1024 * 1024 elements * 4 bytes = 4 GiB exactly.
    # llama.cpp lazy_read::add checks `nbytes <= auto_min_size` -> NOT lazy.
    raw = _header_bytes(
        _qwen4_kv(shard_no=0, shard_count=1),
        [("per_layer_token_embd.weight", [1024, 1024 * 1024], F32)],
        tmp_path,
        "ple-4gib.gguf",
    )
    meta = gguf.read_metadata_stream(io.BytesIO(raw), name="ple-4gib.gguf", tensors=True)
    assert meta.lazy_bytes == 0


def test_plain_model_has_zero_lazy_bytes_and_unknown_type_yields_none(tmp_path: Path) -> None:
    plain_raw = _header_bytes(
        qwen_like_kv(), [("blk.0.attn_q.weight", [256, 256], Q4_K)], tmp_path, "plain.gguf"
    )
    plain = gguf.read_metadata_stream(io.BytesIO(plain_raw), name="plain.gguf", tensors=True)
    assert plain.lazy_bytes == 0

    unk_raw = _header_bytes(
        qwen_like_kv(),
        [
            ("per_layer_token_embd.weight", [128, 160_000_000], Q4_K),
            ("weird.weight", [256], UNKNOWN),
        ],
        tmp_path,
        "unk.gguf",
    )
    unk = gguf.read_metadata_stream(io.BytesIO(unk_raw), name="unk.gguf", tensors=True)
    assert unk.lazy_bytes is None and unk.expert_bytes is None


# --------------------------------------------------------------------------- #
# Fit arithmetic on Qwen4-35B-A3B-UD-Q4_K_M measured numbers
# --------------------------------------------------------------------------- #

QWEN4_WEIGHTS = 35_180_000_000
QWEN4_LAZY = 11_520_258_048
QWEN4_EXPERTS = 20_703_084_544


def _qwen4_shape() -> fit_mod.ModelShape:
    return fit_mod.ModelShape(
        block_count=41,
        attention_layers=10,
        head_count_kv=2,
        key_length=256,
        value_length=256,
        context_length=1_048_576,
    )


def test_qwen4_35b_fits_on_rtx_5090_when_lazy_ple_is_excluded() -> None:
    budget = _budget(30, 64, vram_total_gib=32)

    # Without lazy_bytes, the 35.18 GB total exceeds 32 GiB and splits.
    naive = fit_mod.compute(
        weights_bytes=QWEN4_WEIGHTS,
        budget=budget,
        context_length=16384,
        shape=_qwen4_shape(),
        expert_bytes=QWEN4_EXPERTS,
    )
    assert naive.verdict is FitVerdict.split

    # With lazy_bytes, only 23.66 GB of weights load into VRAM -> fits!
    result = fit_mod.compute(
        weights_bytes=QWEN4_WEIGHTS,
        budget=budget,
        context_length=16384,
        shape=_qwen4_shape(),
        expert_bytes=QWEN4_EXPERTS,
        lazy_bytes=QWEN4_LAZY,
    )
    assert result.verdict is FitVerdict.fits
    assert result.lazyBytes == QWEN4_LAZY
    assert result.weightsBytes == QWEN4_WEIGHTS - QWEN4_LAZY
    assert result.requiredBytes == (
        (result.weightsBytes or 0) + (result.kvCacheBytes or 0) + (result.overheadBytes or 0)
    )
    assert any("per_layer_token_embd.weight" in n for n in result.notes or [])

    longest = fit_mod.max_context_that_fits(
        weights_bytes=QWEN4_WEIGHTS,
        budget=budget,
        shape=_qwen4_shape(),
        lazy_bytes=QWEN4_LAZY,
    )
    assert longest is not None and longest >= 131_072


def test_qwen4_35b_on_16gb_card_offloads_experts_not_layers() -> None:
    budget = _budget(14, 64, vram_total_gib=16)
    result = fit_mod.compute(
        weights_bytes=QWEN4_WEIGHTS,
        budget=budget,
        context_length=16384,
        shape=_qwen4_shape(),
        expert_bytes=QWEN4_EXPERTS,
        lazy_bytes=QWEN4_LAZY,
    )
    assert result.verdict is FitVerdict.split
    assert result.offload is FitOffload.experts
    offered = fit_mod.max_context_experts_in_ram(
        weights_bytes=QWEN4_WEIGHTS,
        expert_bytes=QWEN4_EXPERTS,
        lazy_bytes=QWEN4_LAZY,
        budget=budget,
        shape=_qwen4_shape(),
    )
    assert offered is not None and offered >= 131_072


def test_qwen4_35b_on_low_ram_machine_still_reports_no() -> None:
    # 7 GiB free VRAM + 12 GiB available RAM = 19 GiB < 23.66 GB loaded weights.
    budget = _budget(7, 12, vram_total_gib=8)
    result = fit_mod.compute(
        weights_bytes=QWEN4_WEIGHTS,
        budget=budget,
        context_length=16384,
        shape=_qwen4_shape(),
        expert_bytes=QWEN4_EXPERTS,
        lazy_bytes=QWEN4_LAZY,
    )
    assert result.verdict is FitVerdict.no
    assert (
        fit_mod.max_context_experts_in_ram(
            weights_bytes=QWEN4_WEIGHTS,
            expert_bytes=QWEN4_EXPERTS,
            lazy_bytes=QWEN4_LAZY,
            budget=budget,
            shape=_qwen4_shape(),
        )
        is None
    )


# --------------------------------------------------------------------------- #
# Local scanner + engine_fit: multi-shard lazy_bytes and cache invalidation
# --------------------------------------------------------------------------- #


def test_scanner_sums_lazy_bytes_across_shards_and_rereads_stale_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from eugene_plexus_library.scanner import Scanner, cache_key

    # Lower the threshold in this test so we do not write a 4 GiB fixture on disk.
    monkeypatch.setattr(gguf, "LAZY_AUTO_MIN_BYTES", 1024)

    root = tmp_path / "root"
    exp_bytes = 256 * 256 * 8 // 256 * 144  # 294,912 B
    lazy_bytes = 256 * 256 // 256 * 144  # 36,864 B (> 1024)

    part1 = write_gguf(
        root / "qwen4-00001-of-00002.gguf",
        _qwen4_kv(shard_no=0, shard_count=2),
        tensor_count=1,
        payload=_tensor("blk.0.ffn_up_exps.weight", [256, 256, 8], Q4_K),
    )
    pad_gguf(part1, exp_bytes)

    part2 = write_gguf(
        root / "qwen4-00002-of-00002.gguf",
        _qwen4_kv(shard_no=1, shard_count=2),
        tensor_count=1,
        payload=_tensor("per_layer_token_embd.weight", [256, 256], Q4_K),
    )
    pad_gguf(part2, lazy_bytes)

    first = Scanner().scan([root])
    model = next(m for m in first.models if m.path == str(part1))
    assert model.gguf is not None
    assert model.gguf.shardCount == 2
    assert model.gguf.expertBytes == exp_bytes
    assert model.gguf.lazyBytes == lazy_bytes

    # Cached entry without lazyBytes triggers a single re-read.
    stale = model.model_copy(update={"gguf": model.gguf.model_copy(update={"lazyBytes": None})})
    key = cache_key(part1, part1.stat())
    second = Scanner(cache_lookup=lambda k: stale if k == key else None).scan([root])
    refreshed = next(m for m in second.models if m.path == str(part1))
    assert refreshed.gguf is not None and refreshed.gguf.lazyBytes == lazy_bytes

    # engine_fit passes lazy_bytes to spill (llama.cpp), not reserved_share (vLLM).
    sizing = engine_fit.sizing_of_model(model)
    assert sizing.lazy_bytes == lazy_bytes
    spill_engine = EligibilityEngine(
        engine="llama_cpp",
        available=True,
        accepts=[],
        fit=EngineFitModel(kind=FitModelKind.spill),
    )
    share_engine = EligibilityEngine(
        engine="vllm",
        available=True,
        accepts=[],
        fit=EngineFitModel(kind=FitModelKind.reserved_share, gpuMemoryUtilization=0.9),
    )
    question = engine_fit.Question(
        budget=engine_fit.budget_of(
            FitQuestion(
                vramFreeBytes=30 * GIB, vramTotalBytes=32 * GIB, ramAvailableBytes=64 * GIB
            ),
            None,
        ),
        context_length=4096,
    )
    spill_ans = engine_fit.engine_fit(sizing, spill_engine, question)
    share_ans = engine_fit.engine_fit(sizing, share_engine, question)
    assert spill_ans.requiredBytes is not None and share_ans.requiredBytes is not None
    assert share_ans.requiredBytes - spill_ans.requiredBytes == lazy_bytes


# --------------------------------------------------------------------------- #
# Multi-shard Hub preflight + catalogue.candidate_shards
# --------------------------------------------------------------------------- #


class _MultiShardClient(hub.HubClient):
    """Serves multiple in-memory GGUF headers over HTTP Range."""

    def __init__(
        self,
        files: dict[str, bytes],
        sizes: dict[str, int],
        *,
        fail_on: set[str] | None = None,
    ) -> None:
        self._files = files
        self._sizes = sizes
        self._fail_on = fail_on or set()

    async def head_file(self, *, repo: str, revision: str, path: str) -> hub.ResolvedFile:
        return hub.ResolvedFile(
            size=self._sizes[path], sha256=None, commit="deadbeef", accept_ranges=True
        )

    async def read_range(
        self, *, repo: str, revision: str, path: str, first: int, last: int
    ) -> bytes:
        if path in self._fail_on:
            raise hub.HubError(f"simulated failure reading {path}", status=502)
        return self._files[path][first : last + 1]


def test_candidate_shards_returns_sibling_shard_paths() -> None:
    files = [
        hub.FileMetadata(
            path="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf", size=23_660_000_000
        ),
        hub.FileMetadata(
            path="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf", size=11_520_000_000
        ),
        hub.FileMetadata(path="mmproj-F16.gguf", size=900_000_000),
    ]
    p1 = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    p2 = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
    assert catalogue.candidate_shards(files, p1) == [p2]
    assert catalogue.candidate_shards(files, "mmproj-F16.gguf") == []


async def test_preflight_reads_secondary_shards_and_fits_qwen4_on_5090(tmp_path: Path) -> None:
    p1 = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    p2 = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"

    # Shard 1: 20.7 GB of MoE experts + 2.95 GB dense
    # 2048 * 512 * 256 * 137 / 256 * 144 -> ~20.7 GB; keep exact dims clean:
    # 256 * 256 * 256 * 2196 // 256 * 144 = 20,702,085,120 B
    shard1_bytes = _header_bytes(
        _qwen4_kv(shard_no=0, shard_count=2),
        [
            ("blk.0.ffn_up_exps.weight", [256, 256, 256 * 2196], Q4_K),
            ("blk.0.attn_q.weight", [2048, 2048], Q4_K),
        ],
        tmp_path,
        "s1.gguf",
    )
    # Shard 2: 11.52 GB single tensor per_layer_token_embd.weight
    shard2_bytes = _header_bytes(
        _qwen4_kv(shard_no=1, shard_count=2),
        [("per_layer_token_embd.weight", [128, 160_000_000], Q4_K)],
        tmp_path,
        "s2.gguf",
    )

    client = _MultiShardClient(
        {p1: shard1_bytes, p2: shard2_bytes},
        {p1: 23_660_000_000, p2: 11_520_000_000},
    )
    result = await preflight.preflight(
        client,
        repo="unsloth/Qwen4-35B-A3B-GGUF",
        revision="main",
        path=p1,
        budget=_budget(30, 64, vram_total_gib=32),
        context_length=16384,
        kv_cache_type=KvCacheType.f16,
        candidate_size=35_180_000_000,
        shard_paths=[p2],
    )
    expected_experts = 256 * 256 * (256 * 2196) // 256 * 144
    expected_lazy = 128 * 160_000_000 // 256 * 144
    assert result.fit is not None
    assert result.fit.verdict is FitVerdict.fits
    assert result.fit.expertBytes == expected_experts
    assert result.fit.lazyBytes == expected_lazy
    assert result.fit.weightsBytes == 35_180_000_000 - expected_lazy
    assert result.bytesRead == len(shard1_bytes) + len(shard2_bytes)


async def test_preflight_without_shard_paths_or_on_shard_error_degrades_safely(
    tmp_path: Path,
) -> None:
    p1 = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
    p2 = "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
    shard1_bytes = _header_bytes(
        _qwen4_kv(shard_no=0, shard_count=2),
        [("blk.0.ffn_up_exps.weight", [256, 256, 8], Q4_K)],
        tmp_path,
        "s1.gguf",
    )
    shard2_bytes = _header_bytes(
        _qwen4_kv(shard_no=1, shard_count=2),
        [("per_layer_token_embd.weight", [128, 160_000_000], Q4_K)],
        tmp_path,
        "s2.gguf",
    )

    # Without shard_paths: never pretend shard 1 alone is the whole model.
    client_ok = _MultiShardClient(
        {p1: shard1_bytes, p2: shard2_bytes}, {p1: 23 * GIB, p2: 11 * GIB}
    )
    no_shards = await preflight.preflight(
        client_ok,
        repo="org/repo",
        revision="main",
        path=p1,
        budget=_budget(30, 64),
        context_length=16384,
        candidate_size=34 * GIB,
    )
    assert no_shards.fit is not None
    assert no_shards.fit.expertBytes is None
    assert no_shards.fit.lazyBytes is None

    # Secondary shard read error: degrade cleanly rather than failing preflight.
    client_fail = _MultiShardClient(
        {p1: shard1_bytes, p2: shard2_bytes},
        {p1: 23 * GIB, p2: 11 * GIB},
        fail_on={p2},
    )
    degraded = await preflight.preflight(
        client_fail,
        repo="org/repo",
        revision="main",
        path=p1,
        budget=_budget(30, 64),
        context_length=16384,
        candidate_size=34 * GIB,
        shard_paths=[p2],
    )
    assert degraded.fit is not None
    assert degraded.fit.expertBytes is None
    assert degraded.fit.lazyBytes is None


async def test_hub_tree_follows_next_cursor_pagination() -> None:
    """HF `/tree?recursive=1&expand=true` paginates at 50 items per page.

    Without following `Link: rel="next"`, every quant after page 1 (such as
    UD-Q4_K_M on unsloth/Qwen4-35B-A3B-GGUF) disappeared from both Discover
    and preflight.
    """
    import httpx

    seen_cursors: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        cursor = request.url.params.get("cursor")
        seen_cursors.append(cursor)
        if cursor is None:
            return httpx.Response(
                200,
                json=[
                    {
                        "type": "file",
                        "path": "BF16/model-00001-of-00002.gguf",
                        "size": 100,
                        "lfs": {"oid": "a" * 64, "size": 100},
                    }
                ],
                headers={
                    "Link": (
                        "<https://huggingface.co/api/models/org/repo/tree/main"
                        '?expand=true&recursive=true&limit=50&cursor=page2>; rel="next"'
                    )
                },
            )
        assert cursor == "page2"
        return httpx.Response(
            200,
            json=[
                {
                    "type": "file",
                    "path": "UD-Q4_K_M/model-00001-of-00002.gguf",
                    "size": 200,
                    "lfs": {"oid": "b" * 64, "size": 200},
                },
                {
                    "type": "file",
                    "path": "UD-Q4_K_M/model-00002-of-00002.gguf",
                    "size": 300,
                    "lfs": {"oid": "c" * 64, "size": 300},
                },
            ],
        )

    client = hub.HubClient(client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    try:
        files = await client.tree("org/repo")
    finally:
        await client.aclose()

    assert seen_cursors == [None, "page2"]
    assert [f.path for f in files] == [
        "BF16/model-00001-of-00002.gguf",
        "UD-Q4_K_M/model-00001-of-00002.gguf",
        "UD-Q4_K_M/model-00002-of-00002.gguf",
    ]
