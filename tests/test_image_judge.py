"""Row 67a: image models in the judge, the image fit, and what a delete keeps."""

from __future__ import annotations

from pathlib import Path

import pytest

from eugene_plexus_library import deletion, eligibility, engine_fit
from eugene_plexus_library import fit as fit_mod
from eugene_plexus_library._generated.models import (
    EligibilityCandidate,
    EligibilityEngine,
    EngineFitModel,
    EngineKind,
    EngineVerdictKind,
    FitModelKind,
    FitVerdict,
    LoraStackEntry,
    MemoryBudget,
    ModelFormat,
    ModelProfile,
    ModelRequirement,
    ModelRequirementAuthority,
    ModelTask,
    Source,
)
from eugene_plexus_library.scanner import Scanner

from .conftest import qwen_like_kv, write_gguf, write_safetensors
from .test_image_files import FLUX_ONLY, VAE, write_tensor_gguf

GIB = 2**30

LLAMA = EligibilityEngine(
    engine=EngineKind.llama_cpp,
    available=True,
    accepts=[ModelRequirement(format=ModelFormat.gguf, preference=10)],
)
VLLM = EligibilityEngine(
    engine=EngineKind.vllm,
    available=True,
    accepts=[
        ModelRequirement(format=ModelFormat.safetensors, authority=ModelRequirementAuthority.engine)
    ],
)
SD_CPP = EligibilityEngine(
    engine=EngineKind.sd_cpp,
    available=True,
    accepts=[
        ModelRequirement(format=ModelFormat.gguf, task=ModelTask.image_generation),
        ModelRequirement(
            format=ModelFormat.safetensors,
            task=ModelTask.image_generation,
            authority=ModelRequirementAuthority.engine,
        ),
    ],
    fit=EngineFitModel(kind=FitModelKind.image),
)


def _scan(root: Path):
    return {m.name: m for m in Scanner().scan([root]).models}


def test_a_task_mismatch_is_refused_both_ways(tmp_path: Path) -> None:
    write_tensor_gguf(tmp_path / "flux.gguf", {"general.architecture": "flux"}, list(FLUX_ONLY))
    write_safetensors(tmp_path / "flux-st.safetensors", FLUX_ONLY)
    write_gguf(tmp_path / "qwen.gguf", qwen_like_kv(architecture="qwen3"))
    models = _scan(tmp_path)

    image = eligibility.judge(models["flux"], [LLAMA, SD_CPP])
    verdicts = {v.engine: v for v in image.engines}
    assert verdicts[EngineKind.llama_cpp].verdict is EngineVerdictKind.no
    assert "runs language models" in verdicts[EngineKind.llama_cpp].reason
    assert verdicts[EngineKind.sd_cpp].verdict is EngineVerdictKind.runs

    # vLLM's requirement is engine-authority safetensors: before row 67a it
    # claimed any safetensors, a diffusion file included.
    st = {v.engine: v for v in eligibility.judge(models["flux-st"], [VLLM, SD_CPP]).engines}
    assert st[EngineKind.vllm].verdict is EngineVerdictKind.no
    assert st[EngineKind.sd_cpp].verdict is EngineVerdictKind.may_run

    text = {v.engine: v for v in eligibility.judge(models["qwen"], [LLAMA, SD_CPP]).engines}
    assert text[EngineKind.llama_cpp].verdict is EngineVerdictKind.runs
    assert text[EngineKind.sd_cpp].verdict is EngineVerdictKind.no
    assert "runs image models" in text[EngineKind.sd_cpp].reason


def test_a_candidate_with_a_task_is_judged_by_it() -> None:
    candidate = EligibilityCandidate(
        id="c", format=ModelFormat.gguf, task=ModelTask.image_generation
    )
    verdicts = {
        v.engine: v for v in eligibility.judge_candidate(candidate, [LLAMA, SD_CPP]).engines
    }
    assert verdicts[EngineKind.llama_cpp].verdict is EngineVerdictKind.no
    assert verdicts[EngineKind.sd_cpp].verdict is EngineVerdictKind.runs


def test_a_part_and_a_lora_run_on_no_engine(tmp_path: Path) -> None:
    write_safetensors(tmp_path / "ae.safetensors", VAE)
    write_safetensors(
        tmp_path / "style.safetensors",
        {
            "lora_unet_x.lora_down.weight": ("F16", [4, 8]),
            "lora_unet_x.lora_up.weight": ("F16", [8, 4]),
        },
    )
    models = _scan(tmp_path)
    for name in ("ae", "style"):
        [verdict] = eligibility.judge(models[name], [SD_CPP]).engines
        assert verdict.verdict is EngineVerdictKind.no
        assert "never run alone" in verdict.reason


def _budget(free_gib: float, total_gib: float, ram_gib: float = 64) -> MemoryBudget:
    return MemoryBudget(
        vramFreeBytes=int(free_gib * GIB),
        vramTotalBytes=int(total_gib * GIB),
        largestGpuFreeBytes=int(free_gib * GIB),
        ramAvailableBytes=int(ram_gib * GIB),
        ramTotalBytes=int(ram_gib * GIB),
        gpuCount=1,
        unifiedMemory=False,
        source=Source.override,
    )


@pytest.mark.parametrize(
    ("side", "verdict"),
    [(512, FitVerdict.fits), (1024, FitVerdict.fits), (1536, FitVerdict.tight)],
)
def test_the_image_fit_grows_with_the_picture(side: int, verdict: FitVerdict) -> None:
    """4 GiB of weights and parts on a 14 GiB card with 10 GiB free: 512 px
    and 1024 px fit, 1536 px (9 GiB of compute) only once memory is freed."""
    result = fit_mod.compute_image(
        weights_bytes=4 * GIB, budget=_budget(10, 14), width=side, height=side
    )
    assert result.model is FitModelKind.image
    assert result.contextLength is None
    assert result.verdict is verdict
    assert result.requiredBytes == 4 * GIB + side * side * 4096 + GIB


MIB = 2**20


@pytest.mark.parametrize(
    ("model", "file_bytes", "side", "peak_mib"),
    [
        # Row 67a-4 (specs#149): peak card memory over what was in use before
        # the engine started, stable-diffusion.cpp master-1206-baf0da0, CUDA 12,
        # RTX 5090, one picture. SD 1.5 at 1024 px decodes in tiles (3813 MiB,
        # below its 768 px peak), so its 768 px point is the one that binds.
        ("sd15", 2_132_696_762, 512, 3384),
        ("sd15", 2_132_696_762, 768, 4421),
        ("sd15", 2_132_696_762, 1024, 3813),
        ("sdxl-turbo", 6_938_081_905, 512, 7368),
        ("sdxl-turbo", 6_938_081_905, 768, 9615),
        ("sdxl-turbo", 6_938_081_905, 1024, 11513),
    ],
)
def test_the_image_fit_covers_every_peak_measured_on_the_5090(
    model: str, file_bytes: int, side: int, peak_mib: int
) -> None:
    result = fit_mod.compute_image(
        weights_bytes=file_bytes, budget=_budget(30, 32), width=side, height=side
    )
    assert result.requiredBytes >= peak_mib * MIB, (
        f"{model} at {side} px peaked at {peak_mib} MiB; the fit says "
        f"{result.requiredBytes / MIB:.0f} MiB"
    )
    # Covered, not padded past use: within 2.5 GiB of the measured peak. Not
    # asked of SD 1.5 at 1024 px: tiled decoding is not modelled (#149).
    if (model, side) != ("sd15", 1024):
        assert result.requiredBytes - peak_mib * MIB < 2.5 * GIB


def test_the_judge_answers_an_image_fit_without_context(tmp_path: Path) -> None:
    write_tensor_gguf(tmp_path / "flux.gguf", {"general.architecture": "flux"}, list(FLUX_ONLY))
    model = _scan(tmp_path)["flux"]
    question = engine_fit.Question(budget=_budget(0.001, 0.001, 0.001), context_length=4096)
    [verdict] = eligibility.judge(model, [SD_CPP], question).engines
    assert verdict.fit is not None and verdict.fit.model is FitModelKind.image
    assert verdict.fit.contextLength is None
    assert verdict.fit.verdict is FitVerdict.no


def _profile(name: str, **fields) -> ModelProfile:
    return ModelProfile(id=name, name=name, default=False, engine=EngineKind.sd_cpp, **fields)


def test_delete_keeps_a_vae_and_a_lora_a_profile_names(tmp_path: Path) -> None:
    folder = tmp_path / "parts"
    write_safetensors(folder / "my-vae.safetensors", VAE)
    write_safetensors(
        folder / "style.safetensors",
        {
            "lora_unet_x.lora_down.weight": ("F16", [4, 8]),
            "lora_unet_x.lora_up.weight": ("F16", [8, 4]),
        },
    )
    write_safetensors(tmp_path / "other" / "flux.safetensors", FLUX_ONLY)
    models = _scan(tmp_path)
    flux = models["flux"]
    profile = _profile(
        "mine",
        slots={"vae": str(folder / "my-vae.safetensors")},
        loras=[LoraStackEntry(path=str(folder / "style.safetensors"), weight=0.7)],
    )
    listed = list(models.values())
    for name in ("my-vae", "style"):
        plan = deletion.plan(models[name], listed, profiles=[(flux, profile)])
        assert plan.files == []
        [kept] = plan.kept
        assert kept.usedBy[0].id == flux.id
        assert "profile mine" in kept.usedBy[0].name
    # Without the profile nothing holds them.
    assert deletion.plan(models["style"], listed).files
