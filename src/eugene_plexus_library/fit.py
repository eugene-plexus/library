"""Will this model run here, and at what context?

One computation with three callers — a catalogue candidate, a model
already on disk, and a preflight of a remote file — because it is one
question asked from three places.

## The arithmetic

    required = weights + kv_cache(ctx) + overhead
    kv_cache = ctx * attention_layers * head_count_kv
                   * (key_length + value_length) * bytes_per_element

Every term but `overhead` comes from the model's own metadata. Overhead
is a flat allowance for compute buffers, the graph and the accelerator
context, and it is the term that makes this an estimate rather than a
calculation.

## The trap that would have made this a liar

`attention_layers` is not the layer count. A current 27B declares
`block_count: 65` with `full_attention_interval: 4`, so 16 layers hold a
KV cache and the rest are state-space. Measured against the naive form:

    ctx  32768   hybrid  2.00 GiB   naive   8.12 GiB   x4.1 over
    ctx 262144   hybrid 16.00 GiB   naive  65.00 GiB   x4.1 over

At the model's own trained context that is the difference between
"fits on a 5090" and "no candidate in this repo is runnable". Hybrid
architectures are mainstream now, so the attention count is read from
the metadata where it exists — and where it does not, the layer count is
assumed and `notes` says so, which errs pessimistic.

## What it will not do

Rank quality. Bits per weight is arithmetic and is reported; which of
`IQ2_S` and `Q2_K` is *better* is upstream research, model-dependent,
and would have to be invented. See `quants.py`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from ._generated.models import (
    Basis,
    Fit,
    FitModelKind,
    FitOffload,
    FitVerdict,
    HostHardware,
    KvCacheType,
    MemoryBudget,
    Source,
)

GIB = 1024 * 1024 * 1024

DEFAULT_OVERHEAD_BYTES = 1 * GIB
"""Compute buffers, the CUDA/Metal context, and the graph. A flat
allowance because it varies with batch size, parallel slots and the
engine build, none of which are known here. Deliberately generous: an
estimate that is slightly pessimistic produces a `tight` where the truth
is `fits`, which costs the operator a second look. The opposite produces
a confident `fits` that OOMs, which costs them their trust."""

DEFAULT_CONTEXT_LENGTH = 8192
"""Fallback when neither the caller nor config says. Not the model's
trained context: current models declare 262144 and almost nobody can
hold that, so defaulting to it would report `no` for everything."""

ESTIMATED_KV_FRACTION = 0.15
"""The fallback KV term, as a fraction of the weights **per
`ESTIMATED_KV_BASELINE_CONTEXT` tokens** — not a flat fraction of the
weights.

Flat was a defect, and a quiet one. A KV cache is linear in context by
construction: one entry per token, per attention layer. A constant made
every estimated verdict identical at 4k and at 262144, so the discovery
screen's context control changed its own label, changed the column
header, changed the number echoed back on the badge — and could not
change a single verdict. Someone stepping it down from 128k looking for
something their card could hold was told nothing had moved, which is the
one failure mode this module is written to avoid: guidance that is
confidently wrong in the optimistic direction.

It is still an estimate and still says so. It is now an estimate of the
right *shape*: wrong by a factor, not by a factor that grows with the
number the operator is turning."""

ESTIMATED_KV_BASELINE_CONTEXT = 8192
"""What `ESTIMATED_KV_FRACTION` is a fraction *at*.

8192 because that is `DEFAULT_CONTEXT_LENGTH`, so an install that never
touches the control sees exactly the figure this fallback produced
before it learned to scale."""

KV_ELEMENT_BYTES: dict[KvCacheType, float] = {
    KvCacheType.f16: 2.0,
    KvCacheType.q8_0: 1.0625,
    KvCacheType.q4_0: 0.5625,
}
"""Bytes per KV element. `f16` is llama.cpp's default and exact; the
quantized types carry a per-block scale, so 32 four-bit weights plus one
f16 scale is 18 bytes for 32 elements, not 16."""


@dataclass(frozen=True)
class LayerKV:
    """One layer's KV cost, because layers stopped being alike.

    `window` is the sliding-attention window in tokens, or `None` for a
    full-attention layer. A sliding layer never caches more than its
    window however long the prompt is, which is the whole point of the
    design and the term the scalar arithmetic below cannot express.

    `head_count_kv` of 0 is a layer that reuses an earlier layer's cache
    and holds none of its own, and `value_length` of 0 is a cache of K
    alone (multi-head latent attention); see `preflight.per_layer_kv`.
    """

    head_count_kv: int
    key_length: int
    value_length: int
    window: int | None = None

    def elements(self, context_length: int) -> int:
        effective = min(context_length, self.window) if self.window else context_length
        return effective * self.head_count_kv * (self.key_length + self.value_length)


@dataclass(frozen=True)
class ModelShape:
    """What the KV-cache term needs from a model's metadata.

    A typed carrier rather than a dict so a renamed field fails at the
    call site instead of silently producing a zero-sized cache.

    ## Why there is a per-layer form as well as the scalars

    The scalars assume every layer caches the same thing, which stopped
    being true twice. First hybrids: some layers hold no KV at all, and
    `attention_layers` exists for that. Then per-layer attention:
    `attention.head_count_kv` is **an array** on a current mainstream
    12B -- eight heads on five layers of every six and one on the sixth
    -- and five of every six layers are sliding-window with their own
    shorter key and value lengths and a 1024-token window.

    Measured on that file at 16k context: the scalar arithmetic, falling
    back to `head_count` because the array is not an integer, says
    **24.0 GiB**. The per-layer truth is **0.56 GiB**. A factor of 43,
    and 83 at the model's own trained context -- which is the difference
    between "the starter card recommends this" and "the starter card
    says a 7 GB model will not fit a 32 GB card".

    So `layers` wins when the reader could build it, and the scalars
    remain for every file that declares the simple form -- which is most
    of them, and all of the older ones.
    """

    block_count: int | None = None
    attention_layers: int | None = None
    """Layers that actually hold KV. Differs from `block_count` on a
    hybrid attention/SSM model — see the module docstring."""

    head_count_kv: int | None = None
    key_length: int | None = None
    value_length: int | None = None
    embedding_length: int | None = None
    head_count: int | None = None
    context_length: int | None = None
    parameters: int | None = None

    layers: tuple[LayerKV, ...] | None = None
    """Per-layer KV, when the file declared enough to build it. Wins over
    every scalar below -- see the class docstring for the 43x."""

    per_layer_unavailable: bool = False
    """The file HAS per-layer terms and this reader could not get them.

    Different from "the file declares the simple form", which is most
    files and is answered correctly by the scalars. This says the array
    was there and was stepped over -- a scan keeps only arrays up to a
    length limit -- so the scalars below are the 43x over-estimate, in
    the direction that refuses a model which fits.

    It exists because `basis: metadata` is the word that tells a person
    the number is arithmetic rather than a guess, and saying it here
    would be a lie. `compute` degrades the basis and says why.
    """

    @property
    def complete(self) -> bool:
        """Is there enough here to compute a real KV cache size?"""
        if self.layers:
            return True
        return (
            self.effective_attention_layers is not None and self._per_token_elements() is not None
        )

    @property
    def effective_attention_layers(self) -> int | None:
        return self.attention_layers or self.block_count

    def _per_token_elements(self) -> int | None:
        """K and V elements cached per token, per attention layer.

        `key_length`/`value_length` are the per-head dimensions and are
        stated outright by modern files. Where they are absent, the
        classic identity `head_dim = embedding_length / head_count`
        recovers them, which is what a GGUF from before those keys
        existed requires.
        """
        heads_kv = self.head_count_kv
        key_len = self.key_length
        value_len = self.value_length

        if (key_len is None or value_len is None) and self.embedding_length and self.head_count:
            head_dim = self.embedding_length // self.head_count
            key_len = key_len or head_dim
            value_len = value_len or head_dim

        if heads_kv is None and self.head_count is not None:
            # No grouped-query metadata: assume every head has its own
            # KV, which is the pre-GQA layout and the pessimistic read.
            heads_kv = self.head_count

        if not heads_kv or not key_len or not value_len:
            return None
        return heads_kv * (key_len + value_len)

    def kv_bytes(self, context_length: int, kv_cache_type: KvCacheType) -> int | None:
        element = KV_ELEMENT_BYTES[kv_cache_type]
        if self.layers:
            return int(sum(layer.elements(context_length) for layer in self.layers) * element)
        layers = self.effective_attention_layers
        per_token = self._per_token_elements()
        if not layers or not per_token:
            return None
        return int(context_length * layers * per_token * element)

    def kv_terms(self, kv_cache_type: KvCacheType) -> tuple[float, int] | None:
        """`(bytes per token, fixed bytes)` -- the cache as a line in ctx.

        Sliding layers stop growing at their window, so the cache is
        affine in context rather than linear through the origin, and
        `max_context_that_fits` cannot divide by a single per-token
        figure any more. Above every window the slope is the
        full-attention layers alone and the sliding ones are the
        constant; at a context shorter than a window that over-charges
        the fixed term, which errs pessimistic and is the direction this
        module errs on purpose.
        """
        element = KV_ELEMENT_BYTES[kv_cache_type]
        if self.layers:
            slope = sum(
                layer.head_count_kv * (layer.key_length + layer.value_length)
                for layer in self.layers
                if layer.window is None
            )
            fixed = sum(layer.elements(layer.window or 0) for layer in self.layers if layer.window)
            return slope * element, int(fixed * element)
        per_token = self.kv_bytes(1, kv_cache_type)
        return (float(per_token), 0) if per_token else None


def encode_layers(layers: tuple[LayerKV, ...] | None) -> list[list[int | None]] | None:
    """Run-length: `[[count, heads, key, value, window|null], ...]`.

    For a file to be read by a person before they accept it. A 48-layer
    model with a five-in-six sliding pattern is sixteen runs rather than
    forty-eight rows, and the runs make the pattern visible, which is
    the point of a data file a human signs off on.
    """
    if not layers:
        return None
    runs: list[list[int | None]] = []
    for layer in layers:
        row = [1, layer.head_count_kv, layer.key_length, layer.value_length, layer.window]
        if runs and runs[-1][1:] == row[1:]:
            runs[-1][0] = (runs[-1][0] or 0) + 1
        else:
            runs.append(row)
    return runs


def decode_layers(runs: Any) -> tuple[LayerKV, ...] | None:
    """The inverse. Any malformed run means "use the scalars"."""
    if not isinstance(runs, list) or not runs:
        return None
    layers: list[LayerKV] = []
    for run in runs:
        if not isinstance(run, list | tuple) or len(run) != 5:
            return None
        count, heads, key, value, window = run
        if not all(isinstance(v, int) for v in (count, heads, key, value)):
            return None
        if window is not None and not isinstance(window, int):
            return None
        if count <= 0 or count > 1024:
            return None
        layers += [LayerKV(heads, key, value, window)] * count
    return tuple(layers)


def budget_from_hardware(
    hardware: HostHardware,
    *,
    vram_override: int | None = None,
    ram_override: int | None = None,
    unified_override: bool | None = None,
    gpu_count_override: int | None = None,
    vram_total_override: int | None = None,
) -> MemoryBudget:
    """Collapse detected hardware into the numbers a verdict needs.

    `largestGpuFreeBytes` is separate from the VRAM sum because
    llama.cpp splits layers across cards by default: "fits on one card"
    and "fits across all of them" are different questions with different
    performance, and two replicas on two cards — M5's case — needs the
    per-card number rather than the total.

    A card that reports no free memory falls back to its total, which
    makes the verdict optimistic for that card alone; Intel is the case
    that does this, and it is named in the hardware warnings.

    `unified_override` is the caller saying the device it measured shares
    host memory (`ComputeDevice.sharedMemory` on the agent). Without it
    an integrated GPU on another host, passed as `vram_override`, read as
    a card with memory of its own, and a model too big for it was scored
    as a partial offload into RAM that is the same RAM (2026-09-27).

    `vram_total_override` is the caller's cards' total memory (LS6): a
    share-taking engine's share is of the total, which an override of free
    memory alone cannot say. Without it the total is the free figure, as
    before.

    **A unified budget** (Apple silicon, an integrated GPU, a GB10) is one
    pool, so the free figure counts the memory other programs hold (row 16):
    `vramTotalBytes` is the most the GPU may use, and `vramFreeBytes` is the
    smaller of that and the RAM available. Without a RAM reading
    (`ramAvailableBytes` is None) it is the limit, and `compute` says so.
    """
    per_gpu_free = [
        (gpu.vramFreeBytes if gpu.vramFreeBytes is not None else gpu.vramTotalBytes)
        for gpu in hardware.gpus or []
    ]
    vram_free = sum(per_gpu_free)
    vram_total = sum(gpu.vramTotalBytes for gpu in hardware.gpus or [])
    largest = max(per_gpu_free, default=0)

    source = Source.detected
    gpu_count = len(hardware.gpus or [])
    if vram_override is not None:
        vram_free = vram_total = largest = vram_override
        source = Source.override
        # **The caller's cards, not this host's** (2026-09-27). The count
        # was left at this host's, so a console scoring a worker's 5090
        # from a library with no GPU (a container without passthrough,
        # the default) passed a budget of 30 GiB and a `gpuCount` of 0.
        # The starter set reads `gpuCount` to decide whether a machine has
        # a card at all, and inverted its recommendation to the smallest
        # model, "on a machine with no graphics card", about a 5090. A
        # library with its own card kept a count of one, which is right
        # for one card by coincidence and wrong for a node with two. A
        # positive override is at least one card; zero is the caller
        # saying there is none.
        if gpu_count_override is not None:
            gpu_count = gpu_count_override
        else:
            gpu_count = 1 if vram_override > 0 else 0
        if gpu_count > 1:
            # One number for several cards says nothing about the largest;
            # llama.cpp's default split follows free memory, so an even
            # share is the honest reading of an even budget.
            largest = vram_override // gpu_count
        if vram_total_override is not None:
            vram_total = max(vram_total_override, vram_free)

    ram_total = hardware.ramTotalBytes or 0
    ram_available: int | None = hardware.ramAvailableBytes or ram_total
    # What other programs hold is known from this host's own reading, or from
    # the caller's `ram_override`. A caller that overrode the GPU's memory but
    # not RAM is describing another machine, and this host's RAM says nothing
    # about it.
    in_use_known = ram_override is not None or (
        vram_override is None and bool(hardware.ramAvailableBytes)
    )
    if ram_override is not None:
        ram_total = ram_available = ram_override
        source = Source.override

    unified = bool(hardware.unifiedMemory)
    if unified_override is not None:
        unified = unified_override
        source = Source.override

    if unified:
        # One pool (row 16). `vram_total` is the most the GPU may use; what
        # it can use now is that or what other programs leave, whichever is
        # less. A card's own free reading stays when it is already lower.
        if in_use_known:
            vram_free = min(vram_free, ram_available or 0)
            largest = min(largest, vram_free)
        else:
            ram_available = None

    return MemoryBudget(
        vramFreeBytes=vram_free,
        vramTotalBytes=vram_total,
        largestGpuFreeBytes=largest,
        ramAvailableBytes=ram_available,
        ramTotalBytes=ram_total,
        gpuCount=gpu_count,
        unifiedMemory=unified,
        source=source,
    )


def overhead_for(budget: MemoryBudget, per_card: int = DEFAULT_OVERHEAD_BYTES) -> int:
    """The compute-buffer allowance, once per card the model spans.

    llama.cpp splits a model across every visible card by default, and
    each card holds its own compute buffers and driver context. Measured
    2026-09-27 on a 27B at 16k context: a 505 MiB compute buffer on one
    card, 226 + 609 MiB on two devices. One allowance for two cards was
    an under-count that would OOM the second card at load.
    """
    return per_card * max(1, budget.gpuCount or 0)


def card_of_unknown_size(budget: MemoryBudget) -> bool:
    """Is there a GPU here whose memory we could not read?

    **The distinction `_verdict` did not make** (review §6.2 #28). It
    branched on `vram_total == 0`, which is true of a machine with no
    GPU *and* of a machine with a GPU whose size no vendor tool would
    state — and sent the second down the CPU branch, where 30 GB of
    weights "fits" in 32 GB of host memory. The owner of a 16 GB Arc
    meets that as an out-of-memory error at load.

    `gpuCount` is the field that actually answers *is there a card*, and
    it was sitting in the same object, printed beside the wrong verdict.
    """
    return (budget.gpuCount or 0) > 0 and (budget.vramTotalBytes or 0) == 0


def unified_pool(budget: MemoryBudget) -> tuple[int, int]:
    """`(limit, free)` of a unified budget, in bytes (row 16).

    The limit is the most the GPU may use: Metal's working-set limit on
    Apple silicon, an integrated GPU's allowance, a GB10's share. Closing
    programs does not raise it. Free is what the GPU can use now, and the
    budget has already taken the memory other programs hold out of it.

    When the limit itself is not known there is only the machine's memory
    to score against: the RAM total is the ceiling and the RAM available
    is what is free. Both zero is a budget with nothing to compare against.
    """
    limit = budget.vramTotalBytes or 0
    free = budget.vramFreeBytes or 0
    if limit <= 0:
        limit = budget.ramTotalBytes or 0
        ram_available = budget.ramAvailableBytes
        free = ram_available if ram_available is not None else limit
    return limit, free


def _verdict(required: int, budget: MemoryBudget) -> FitVerdict:
    vram_free = budget.vramFreeBytes or 0
    vram_total = budget.vramTotalBytes or 0
    ram_available = budget.ramAvailableBytes or 0

    if card_of_unknown_size(budget) and not budget.unifiedMemory:
        # No comparison can be made, including a favourable one: a
        # `fits` computed against a number we do not have is right by
        # luck, and luck is not a verdict.
        return FitVerdict.unknown

    if budget.unifiedMemory:
        # One pool. `tight` is what "would fit if you closed something"
        # means here, and there is no partial-offload case to describe
        # because there is nothing to offload *to*. Past the GPU's limit it
        # is `no`: closing programs does not raise that (row 16).
        limit, free = unified_pool(budget)
        if limit <= 0:
            return FitVerdict.unknown
        if required <= free:
            return FitVerdict.fits
        if required <= limit:
            return FitVerdict.tight
        return FitVerdict.no

    if vram_total == 0:
        # No accelerator: everything runs on the CPU, so there is no
        # "fits in VRAM" to report and `split` would be a lie about a
        # split that is not happening.
        if required <= ram_available:
            return FitVerdict.fits
        if required <= (budget.ramTotalBytes or 0):
            return FitVerdict.tight
        return FitVerdict.no

    if required <= vram_free:
        return FitVerdict.fits
    if required <= vram_total:
        return FitVerdict.tight
    if required <= vram_free + ram_available:
        return FitVerdict.split
    return FitVerdict.no


def unified_limit_words(budget: MemoryBudget) -> str:
    """The GPU's limit in words, and the RAM it is a part of when that is known.

    The library cannot tell macOS from an integrated GPU's operating system
    or a GB10 from a budget, so the limit is the operating system's. A caller
    that sent one RAM figure gets it as both `ramTotalBytes` and
    `ramAvailableBytes`; naming that as the machine's memory would say a Mac
    has the memory that is free, so the total is named only when it is
    plainly a total (this host's own reading, or more than what is free; and
    at least the limit).
    """
    limit, _ = unified_pool(budget)
    if (budget.vramTotalBytes or 0) <= 0:
        return f"this machine's {format_bytes(limit)} of memory"
    ram_total = budget.ramTotalBytes or 0
    is_a_total = budget.source is Source.detected or ram_total != budget.ramAvailableBytes
    if ram_total >= limit and is_a_total:
        return (
            f"the operating system lets the GPU use {format_bytes(limit)} of this machine's "
            f"{format_bytes(ram_total)}"
        )
    return f"the operating system lets the GPU use {format_bytes(limit)}"


def _unified_notes(
    budget: MemoryBudget, required: int, context_length: int, verdict: FitVerdict
) -> list[str]:
    """What a person needs to read beside a unified-memory verdict (row 16)."""
    limit, free = unified_pool(budget)
    if verdict is FitVerdict.unknown:
        return [
            "this machine's memory could not be read, so there is nothing to compare against "
            "-- the verdict is unknown rather than a guess"
        ]
    need = f"about {format_bytes(required)} at {context_length:,} tokens"
    if (budget.vramTotalBytes or 0) > 0:
        notes = [unified_limit_words(budget)]
    else:
        notes = [
            "the GPU's memory limit was not known, so this is scored against "
            f"{unified_limit_words(budget)}"
        ]
    if budget.ramAvailableBytes is None:
        notes.append(
            "what other programs hold was not known, so this is scored against the whole "
            f"{format_bytes(limit)}"
        )
    if verdict is FitVerdict.tight:
        notes.append(
            f"fits once other programs close: {need}, {format_bytes(free)} of "
            f"{format_bytes(limit)} free now"
        )
    elif verdict is FitVerdict.no:
        notes.append(
            f"too large: {need}, more than the {format_bytes(limit)} "
            + (
                "the operating system lets the GPU use"
                if (budget.vramTotalBytes or 0) > 0
                else "this machine has"
            )
        )
    return notes


def compute(
    *,
    weights_bytes: int,
    budget: MemoryBudget,
    context_length: int,
    shape: ModelShape | None = None,
    kv_cache_type: KvCacheType = KvCacheType.f16,
    overhead_bytes: int = DEFAULT_OVERHEAD_BYTES,
    expert_bytes: int | None = None,
    lazy_bytes: int | None = None,
) -> Fit:
    """Score one candidate. Reports its own inputs, always.

    Guidance that does not state its assumptions cannot be argued with,
    and this one will sometimes be wrong — so `notes` carries the
    assumptions in words and `basis` says whether the KV term came from
    metadata or from a guess with a number on it.

    `expert_bytes` is the MoE expert tensors' share of the weights (0 for
    a dense model, None when unknown). It does not change the verdict,
    which is about whether the bytes fit anywhere; it decides `offload`,
    how a `tight` or `split` would run (moe-aware-fit §1.3).

    `lazy_bytes` is the share of `weights_bytes` that llama.cpp keeps
    lazily memory-mapped on disk (`per_layer_token_embd.weight` > 4 GiB
    in `LLAMA_LAZY_MODE_AUTO`) rather than loading into GPU VRAM. It is
    subtracted from `weightsBytes` for the `spill` model and stated in
    `notes`.
    """
    shape = shape or ModelShape()
    lazy_excluded = min(weights_bytes, lazy_bytes) if lazy_bytes and lazy_bytes > 0 else 0
    loaded_weights = weights_bytes - lazy_excluded
    kv_bytes, basis, notes = _kv_term(shape, loaded_weights, context_length, kv_cache_type)
    if lazy_excluded > 0:
        notes.append(
            f"excludes {format_bytes(lazy_excluded)} of lazy-read embedding weights "
            "(per_layer_token_embd.weight) that llama.cpp keeps memory-mapped on disk "
            "instead of loading into graphics memory (requires mmap)"
        )
    if basis is Basis.metadata and shape.attention_layers is None and shape.block_count:
        notes.append(
            f"assumed all {shape.block_count} layers hold a KV cache. A hybrid "
            "attention/SSM model has far fewer, so this over-estimates rather than "
            "under-estimates."
        )

    if card_of_unknown_size(budget) and not budget.unifiedMemory:
        notes.append(
            f"this machine has {budget.gpuCount} graphics card(s) and no vendor tool here "
            "would say how much memory they have, so there is nothing to compare against "
            "-- the verdict is unknown rather than a guess. Install the card's own tool "
            "(nvidia-smi, rocm-smi or xpu-smi), or score against a budget you supply."
        )
    notes.append(f"assumes full GPU offload and a {kv_cache_type.value} KV cache")
    cards = budget.gpuCount or 0
    overhead_total = overhead_for(budget, overhead_bytes)
    if cards > 1:
        notes.append(
            f"includes a {overhead_bytes / GIB:.1f} GiB allowance for compute buffers on each "
            f"of the {cards} cards the model is spread across, {overhead_total / GIB:.1f} GiB "
            "in all"
        )
    else:
        notes.append(
            f"includes a flat {overhead_bytes / GIB:.1f} GiB allowance for compute buffers"
        )
    if (budget.gpuCount or 0) > 1:
        notes.append(
            f"scored against {budget.gpuCount} GPUs summed; the largest single card has "
            f"{(budget.largestGpuFreeBytes or 0) / GIB:.1f} GiB free, which is the number "
            "that matters if you pin one card"
        )
    if budget.source == Source.override:
        notes.append("scored against a caller-supplied budget, not this host's detected memory")

    required = loaded_weights + kv_bytes + overhead_total
    verdict = _verdict(required, budget)
    if budget.unifiedMemory:
        notes += _unified_notes(budget, required, context_length, verdict)
    offload = offload_for(
        verdict,
        weights_bytes=loaded_weights,
        expert_bytes=expert_bytes,
        kv_bytes=kv_bytes,
        overhead_bytes=overhead_total,
        budget=budget,
    )
    if offload is FitOffload.experts:
        non_expert = max(0, loaded_weights - (expert_bytes or 0))
        notes.append(
            f"a mixture-of-experts model: its {format_bytes(non_expert)} "
            "of non-expert weights and the cache fit on the card, so llama.cpp can keep every "
            f"layer there and move expert weights ({format_bytes(expert_bytes)}) to system memory"
        )
    return Fit(
        verdict=verdict,
        model=FitModelKind.spill,
        requiredBytes=required,
        weightsBytes=loaded_weights,
        kvCacheBytes=kv_bytes,
        overheadBytes=overhead_total,
        contextLength=context_length,
        kvCacheType=kv_cache_type,
        attentionLayers=shape.effective_attention_layers,
        basis=basis,
        budget=budget,
        expertBytes=expert_bytes,
        lazyBytes=lazy_bytes,
        offload=offload,
        notes=notes,
    )


#: Row 67a, the `image` fit model (stable-diffusion.cpp):
#:
#:     required = files + IMAGE_OVERHEAD_BYTES per card
#:                + width x height x batch x IMAGE_COMPUTE_BYTES_PER_PIXEL
#:
#: Row 67a-4 set the two constants from the first GPU run (specs#149: RTX
#: 5090, CUDA 12 build master-1206-baf0da0, peak card memory over what was
#: in use before the engine started, one picture). The peak less the files:
#:
#:     SD 1.5 fp16 (2,132,696,762 B): 512 px 1350 MiB, 768 px 2387 MiB
#:     SDXL-turbo fp16 (6,938,081,905 B): 512 px 751 MiB, 768 px 2998 MiB,
#:                                        1024 px 4896 MiB
#:
#: 1 GiB plus 4 KiB a pixel covers every one (2048, 3328 and 5120 MiB at
#: 512, 768 and 1024 px); SDXL at 768 px (330 MiB to spare) and 1024 px
#: (224 MiB) bind. SD 1.5 at 1024 px (3813 MiB peak) decodes in tiles and
#: is over-counted; tiling is not modelled. Nor are LoRAs (library#28).
#: Other families (Flux, SD 3) are unmeasured. A low figure is slower, not
#: a failure: the agent starts the engine with `--max-vram` from it, and the
#: engine keeps what does not fit in system memory.
IMAGE_COMPUTE_BYTES_PER_PIXEL = 4096
#: The engine's buffers and the driver context, per card.
IMAGE_OVERHEAD_BYTES = GIB
IMAGE_DEFAULT_SIDE = 1024


def compute_image(
    *,
    weights_bytes: int,
    budget: MemoryBudget,
    width: int | None = None,
    height: int | None = None,
    batch: int | None = None,
) -> Fit:
    """The `image` fit (row 67a): the diffusion weights and every companion
    the model loads (`weights_bytes`), a compute term by width x height x
    batch, and an overhead allowance, against the cards' memory. No
    context: an image model has none."""
    width = width or IMAGE_DEFAULT_SIDE
    height = height or IMAGE_DEFAULT_SIDE
    batch = batch or 1
    compute_bytes = width * height * batch * IMAGE_COMPUTE_BYTES_PER_PIXEL
    overhead = overhead_for(budget, IMAGE_OVERHEAD_BYTES)
    required = weights_bytes + compute_bytes + overhead
    verdict = _verdict(required, budget)
    notes = [
        f"the model's files, its VAE and text encoders included: {format_bytes(weights_bytes)}",
        f"{format_bytes(compute_bytes)} to make {batch} image(s) of {width}x{height} "
        "(measured for SD 1.5 and SDXL; an estimate for other models)",
        f"a {format_bytes(overhead)} allowance for the engine's buffers",
        "stable-diffusion.cpp is started with a memory budget and moves what does not fit "
        "to system memory, so a low estimate is slower, not a failure",
    ]
    if budget.source == Source.override:
        notes.append("scored against a caller-supplied budget, not this host's detected memory")
    return Fit(
        verdict=verdict,
        model=FitModelKind.image,
        requiredBytes=required,
        weightsBytes=weights_bytes,
        overheadBytes=compute_bytes + overhead,
        basis=Basis.estimate,
        budget=budget,
        notes=notes,
    )


def _kv_term(
    shape: ModelShape, weights_bytes: int, context_length: int, kv_cache_type: KvCacheType
) -> tuple[int, Basis, list[str]]:
    """The KV cache at `context_length`, its basis, and what was assumed:
    the one reading every fit model that has a KV term uses (LS6)."""
    kv_bytes = shape.kv_bytes(context_length, kv_cache_type)
    if kv_bytes is None:
        # No usable shape. A fraction of the weights is a poor estimate
        # and an honest one; `basis: estimate` is what says not to trust
        # the breakdown. It scales with context because a KV cache does:
        # a constant here is what made the context control inert.
        kv_bytes = int(
            weights_bytes * ESTIMATED_KV_FRACTION * (context_length / ESTIMATED_KV_BASELINE_CONTEXT)
        )
        return (
            kv_bytes,
            Basis.estimate,
            [
                f"KV cache is a rough {ESTIMATED_KV_FRACTION:.0%} of the weights per "
                f"{ESTIMATED_KV_BASELINE_CONTEXT:,} tokens of context, so "
                f"{format_bytes(kv_bytes)} at {context_length:,}: this model's layer and "
                "attention metadata was not available. Preflight the file (or scan it, once "
                "it is on disk) for a real figure."
            ],
        )
    if shape.per_layer_unavailable:
        # The scalars answered, and this file said they are not the
        # whole story. Reporting that as `metadata` is the failure mode
        # this field exists for: the number is a scalar guess on a model
        # whose layers are not alike, and it over-estimates by up to 43x
        # -- which reads as "will not fit" about a model that fits.
        return (
            kv_bytes,
            Basis.estimate,
            [
                "this model declares per-layer attention and those terms were not stored "
                "with it, so the cache above is the same-every-layer arithmetic and "
                "over-estimates, possibly by a lot. Re-scan this directory for a real figure."
            ],
        )
    return kv_bytes, Basis.metadata, []


def share_cards(budget: MemoryBudget) -> int:
    """How many cards a share-taking engine spreads the model over: the
    budget's, at least one where there is memory to take a share of."""
    cards = budget.gpuCount or 0
    if cards <= 0 and ((budget.vramTotalBytes or 0) > 0 or budget.unifiedMemory):
        return 1
    return cards


def compute_reserved_share(
    *,
    weights_bytes: int,
    budget: MemoryBudget,
    context_length: int,
    utilization: float,
    shape: ModelShape | None = None,
    kv_cache_type: KvCacheType = KvCacheType.f16,
    overhead_bytes: int = DEFAULT_OVERHEAD_BYTES,
) -> Fit:
    """`reserved_share` (LS6): an engine that takes a share of each card.

    Read off vLLM's own `request_memory` (upstream main, 2026-10-09): it
    asks for `total memory x gpu_memory_utilization` on each card it uses
    and refuses to start when less than that is free; the weights and its
    own buffers come out of the share, and the KV cache must hold the whole
    context in what is left. Tensor parallel splits the model evenly across
    the cards, so each holds its share of the weights and cache and its own
    buffers. Nothing goes to system memory: there is no `split`.

    * `no`: the model and the context's cache do not fit the share.
    * `tight`: they fit, but less than the share is free on a card now.
    * `fits`: they fit, and the share is free.
    * `unknown`: a card whose memory could not be read, or no card.
    """
    shape = shape or ModelShape()
    kv_bytes, basis, notes = _kv_term(shape, weights_bytes, context_length, kv_cache_type)
    cards = share_cards(budget)
    total = budget.vramTotalBytes or 0
    free = budget.vramFreeBytes or 0
    per_card_overhead = overhead_bytes
    overhead_total = per_card_overhead * max(1, cards)
    required = weights_bytes + kv_bytes + overhead_total
    share = int(total * utilization)

    if cards <= 0 or total <= 0:
        verdict = FitVerdict.unknown
        notes.append(
            "no graphics card memory to take a share of here, so there is nothing to "
            "compare against"
        )
    else:
        need_per_card = required / cards
        share_per_card = share / cards
        if need_per_card > share_per_card:
            verdict = FitVerdict.no
        elif free / cards < share_per_card:
            verdict = FitVerdict.tight
        else:
            verdict = FitVerdict.fits
        notes.append(
            f"the engine takes {utilization:.0%} of each card's total memory when it starts "
            f"({format_bytes(share)} in all) and refuses to start with less free; nothing "
            "moves to system memory"
        )
        if cards > 1:
            notes.append(f"the model and its cache are split evenly across {cards} cards")
    notes.append(
        f"assumes a {kv_cache_type.value} KV cache and a flat "
        f"{per_card_overhead / GIB:.1f} GiB allowance per card for the engine's own buffers"
    )
    if budget.source == Source.override:
        notes.append("scored against a caller-supplied budget, not this host's detected memory")
    return Fit(
        verdict=verdict,
        model=FitModelKind.reserved_share,
        requiredBytes=required,
        weightsBytes=weights_bytes,
        kvCacheBytes=kv_bytes,
        overheadBytes=overhead_total,
        contextLength=context_length,
        kvCacheType=kv_cache_type,
        attentionLayers=shape.effective_attention_layers,
        basis=basis,
        budget=budget,
        notes=notes,
    )


def max_context_reserved_share(
    *,
    weights_bytes: int,
    budget: MemoryBudget,
    shape: ModelShape,
    utilization: float,
    kv_cache_type: KvCacheType = KvCacheType.f16,
    overhead_bytes: int = DEFAULT_OVERHEAD_BYTES,
    ceiling: int | None = None,
) -> int | None:
    """The longest context whose cache the share holds beside the weights:
    what the engine itself would report as its largest model length."""
    terms = shape.kv_terms(kv_cache_type)
    if terms is None or terms[0] <= 0:
        return None
    per_token, fixed = terms
    cards = share_cards(budget)
    total = budget.vramTotalBytes or 0
    if cards <= 0 or total <= 0:
        return None
    room = int(total * utilization) - overhead_bytes * cards - weights_bytes - fixed
    if room <= 0:
        return None
    context = int(room // per_token)
    limit = ceiling if ceiling is not None else shape.context_length
    if limit:
        context = min(context, limit)
    if context < 256:
        return context if context > 0 else None
    return (context // 256) * 256


def offload_for(
    verdict: FitVerdict,
    *,
    weights_bytes: int,
    expert_bytes: int | None,
    kv_bytes: int,
    overhead_bytes: int,
    budget: MemoryBudget,
) -> FitOffload | None:
    """How a `tight` or `split` would run: experts to system memory, or layers.

    `experts` when the model has expert tensors and everything else — the
    non-expert weights, the cache and the overhead — fits in free VRAM:
    then llama.cpp's fit keeps every layer on the card and moves only
    expert weights (profile-builder §0 M2), measured at 46.5 tok/s for a
    30B-A3B on 8 GB where the dense 27B, moved by whole layers, ran at 4.9.
    `layers` otherwise. None when the verdict involves no offload or the
    expert share is unknown: a description made without the number would
    be a guess.
    """
    if verdict not in (FitVerdict.tight, FitVerdict.split):
        return None
    if expert_bytes is None:
        return None
    if expert_bytes <= 0:
        return FitOffload.layers
    on_card = max(0, weights_bytes - expert_bytes) + kv_bytes + overhead_bytes
    return FitOffload.experts if on_card <= (budget.vramFreeBytes or 0) else FitOffload.layers


def max_context_experts_in_ram(
    *,
    weights_bytes: int,
    expert_bytes: int | None,
    budget: MemoryBudget,
    shape: ModelShape,
    kv_cache_type: KvCacheType = KvCacheType.f16,
    overhead_bytes: int = DEFAULT_OVERHEAD_BYTES,
    ceiling: int | None = None,
    lazy_bytes: int | None = None,
) -> int | None:
    """Longest context with every layer on the card and experts in system memory.

    The card holds the non-expert weights, the cache and the overhead;
    system memory must hold the experts. Solved like `max_context_that_fits`
    (the cache is affine in context), then capped by what VRAM and RAM hold
    together. None for a dense model, an unknown expert share, a budget
    with no card, or when even the non-expert part does not fit.
    """
    if not expert_bytes or expert_bytes <= 0:
        return None
    terms = shape.kv_terms(kv_cache_type)
    if terms is None or terms[0] <= 0:
        return None
    per_token, fixed = terms
    vram_free = budget.vramFreeBytes or 0
    ram_available = budget.ramAvailableBytes or 0
    if vram_free <= 0 or budget.unifiedMemory:
        return None
    loaded_weights = max(0, weights_bytes - (lazy_bytes if lazy_bytes and lazy_bytes > 0 else 0))
    overhead = overhead_for(budget, overhead_bytes)
    on_card = vram_free - overhead - max(0, loaded_weights - expert_bytes) - fixed
    if on_card <= 0:
        return None
    # Everything must also fit somewhere: weights + cache + overhead within
    # the card and system memory together.
    overall = vram_free + ram_available - overhead - loaded_weights - fixed
    context = int(min(on_card, overall) // per_token)
    limit = ceiling if ceiling is not None else shape.context_length
    if limit:
        context = min(context, limit)
    if context < 256:
        return context if context > 0 else None
    return (context // 256) * 256


def max_context_that_fits(
    *,
    weights_bytes: int,
    budget: MemoryBudget,
    shape: ModelShape,
    kv_cache_type: KvCacheType = KvCacheType.f16,
    overhead_bytes: int = DEFAULT_OVERHEAD_BYTES,
    ceiling: int | None = None,
    lazy_bytes: int | None = None,
) -> int | None:
    """Largest context whose weights + KV + overhead stay in free VRAM.

    Solved directly rather than searched: the KV term is linear in
    context, so this is one division. More useful than a yes/no at one
    context — it is the number that goes in a profile's `-c`, and it
    answers the question a launch actually asks.

    None when the shape is unusable (nothing to solve) or when the
    weights alone do not fit (no context makes that true). Rounded down
    to a multiple of 256, because a context of 31,847 is not a number
    anyone should be handed.
    """
    terms = shape.kv_terms(kv_cache_type)
    if terms is None or terms[0] <= 0:
        return None
    per_token, fixed = terms

    vram_free = budget.vramFreeBytes or 0
    available = (vram_free if vram_free else (budget.ramAvailableBytes or 0)) - overhead_for(
        budget, overhead_bytes
    )
    loaded_weights = max(0, weights_bytes - (lazy_bytes if lazy_bytes and lazy_bytes > 0 else 0))
    available -= loaded_weights + fixed
    if available <= 0:
        return None

    context = int(available // per_token)
    limit = ceiling if ceiling is not None else shape.context_length
    if limit:
        context = min(context, limit)
    if context < 256:
        return context if context > 0 else None
    return (context // 256) * 256


def bits_per_weight(weights_bytes: int, parameters: int | None) -> float | None:
    """`size x 8 / parameters`, the one honest ordering number.

    Across one real repo it ordered all 25 candidates monotonically from
    1.81 to exactly **16.00** for BF16 — that last value being the check
    that the parameter count is a parameter count. It is what makes
    `IQ2_S`, `Q2_K` and `UD-Q3_K_XL` comparable when their names come
    from three different upstream naming schemes.

    None without a parameter count, which is most GGUFs on disk: the
    format carries no numeric count at all. The hub reports one for a
    GGUF *repo*, which is why this is computable there and not here.
    """
    if not parameters or parameters <= 0 or weights_bytes <= 0:
        return None
    return round(weights_bytes * 8 / parameters, 2)


def format_bytes(count: int | None) -> str:
    """`16.5 GiB`. For the prose in a recommendation's `reason`, where a
    raw byte count is unreadable and the operator is being asked to
    trust the arithmetic."""
    if not count:
        return "0 B"
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    index = min(int(math.log(count, 1024)), len(units) - 1) if count > 0 else 0
    if index == 0:
        return f"{count} B"
    return f"{count / (1024**index):.2f} {units[index]}"
