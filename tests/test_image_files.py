"""Row 67a: image models, their parts and LoRAs, recognised from their own tensors."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from eugene_plexus_library._generated.models import (
    ComponentRole,
    ImageModelLayout,
    ImageSlotSource,
    LibraryItemKind,
    LoraFamilySource,
    ModelFileRole,
    ModelTask,
)
from eugene_plexus_library.scanner import Scanner

from .conftest import pad_gguf, qwen_like_kv, write_gguf, write_safetensors

F32 = 0


def _tensor(name: str, offset: int) -> bytes:
    raw = name.encode()
    out = struct.pack("<Q", len(raw)) + raw + struct.pack("<I", 1) + struct.pack("<Q", 1)
    return out + struct.pack("<I", F32) + struct.pack("<Q", offset)


def write_tensor_gguf(path: Path, kv: dict[str, object], names: list[str]) -> Path:
    """A GGUF whose tensor table names `names`, each one F32 element."""
    payload = b"".join(_tensor(n, 32 * i) for i, n in enumerate(names))
    write_gguf(path, kv, tensor_count=len(names), payload=payload)
    return pad_gguf(path, 32 * len(names))


def _f16(*shape: int) -> tuple[str, list[int]]:
    return ("F16", list(shape))


CHECKPOINT = {
    "model.diffusion_model.input_blocks.0.0.weight": _f16(4, 4),
    "model.diffusion_model.time_embed.0.weight": _f16(4, 4),
    "first_stage_model.decoder.conv_in.weight": _f16(4, 4),
    "cond_stage_model.transformer.text_model.encoder.layers.0.mlp.fc1.weight": _f16(4, 4),
}
FLUX_ONLY = {
    "double_blocks.0.img_attn.proj.weight": _f16(4, 4),
    "single_blocks.0.linear1.weight": _f16(4, 4),
    "time_in.in_layer.weight": _f16(4, 4),
}
VAE = {
    "encoder.conv_in.weight": _f16(4, 4),
    "decoder.conv_in.weight": _f16(4, 4),
    "decoder.mid.block_1.conv1.weight": _f16(4, 4),
}
T5 = {
    "shared.weight": _f16(8, 4),
    "encoder.block.0.layer.0.SelfAttention.q.weight": _f16(4, 4),
    "encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight": _f16(4, 4),
}


def _clip(width: int) -> dict[str, tuple[str, list[int]]]:
    return {
        "text_model.embeddings.token_embedding.weight": _f16(49408, width),
        "text_model.encoder.layers.0.mlp.fc1.weight": _f16(4, 4),
    }


def _by_name(models):
    return {m.name: m for m in models}


def test_a_diffusion_gguf_is_an_image_model_not_a_chat_model(tmp_path: Path) -> None:
    write_tensor_gguf(
        tmp_path / "flux1-dev-Q4_0.gguf",
        {"general.architecture": "flux", "general.quantization_version": 2},
        list(FLUX_ONLY),
    )
    model = Scanner().scan([tmp_path]).models[0]
    assert model.task is ModelTask.image_generation
    assert model.kind is LibraryItemKind.model
    assert model.capabilities.chat is False
    assert model.capabilities.imageGeneration is True
    assert model.contextLength is None
    assert model.image.layout is ImageModelLayout.diffusion
    assert model.image.family == "flux"
    # Nothing beside it: both missing parts are named.
    assert model.image.missing == ["vae", "text_encoder"]
    needs = {s.id: s.need for s in model.image.slots if s.source is ImageSlotSource.none}
    assert "VAE" in needs["vae"]


def test_a_language_model_gguf_stays_a_chat_model(tmp_path: Path) -> None:
    write_gguf(tmp_path / "Qwen3-4B-Q4_K_M.gguf", qwen_like_kv(architecture="qwen3"))
    model = Scanner().scan([tmp_path]).models[0]
    assert model.kind is LibraryItemKind.model
    assert model.task is None
    assert model.capabilities.chat is True
    assert model.image is None


def test_a_single_file_checkpoint_needs_nothing_else(tmp_path: Path) -> None:
    write_safetensors(tmp_path / "v1-5-pruned.safetensors", CHECKPOINT)
    result = Scanner().scan([tmp_path])
    [model] = result.models
    assert model.path == str(tmp_path / "v1-5-pruned.safetensors")
    assert model.task is ModelTask.image_generation
    assert model.image.layout is ImageModelLayout.checkpoint
    assert model.image.family == "sd1"
    assert model.image.missing == []
    assert [s.id for s in model.image.slots] == ["model"]


def test_parts_beside_a_diffusion_model_fill_its_slots(tmp_path: Path) -> None:
    write_safetensors(tmp_path / "flux1-dev.safetensors", FLUX_ONLY)
    write_safetensors(tmp_path / "ae.safetensors", VAE)
    write_safetensors(tmp_path / "t5xxl_fp16.safetensors", T5)
    write_safetensors(tmp_path / "clip_l.safetensors", _clip(768))
    models = _by_name(Scanner().scan([tmp_path]).models)

    assert models["ae"].kind is LibraryItemKind.component
    assert models["ae"].component.role is ComponentRole.vae
    assert models["ae"].component.slot == "vae"
    assert models["t5xxl_fp16"].component.slot == "t5xxl"
    assert models["clip_l"].component.slot == "clip_l"

    flux = models["flux1-dev"]
    slots = {s.id: s for s in flux.image.slots}
    assert slots["vae"].path == str(tmp_path / "ae.safetensors")
    assert slots["vae"].source is ImageSlotSource.same_folder
    assert slots["t5xxl"].modelId == models["t5xxl_fp16"].id
    assert slots["clip_l"].path == str(tmp_path / "clip_l.safetensors")
    assert flux.image.missing == []
    roles = {(Path(f.path).name, f.role, f.slot) for f in flux.files}
    assert ("ae.safetensors", ModelFileRole.vae, "vae") in roles
    assert ("t5xxl_fp16.safetensors", ModelFileRole.text_encoder, "t5xxl") in roles
    # Its size counts the parts it loads.
    assert flux.sizeBytes == sum(f.sizeBytes for f in flux.files)


def test_a_wide_clip_is_clip_g(tmp_path: Path) -> None:
    write_safetensors(tmp_path / "clip_g.safetensors", _clip(1280))
    [model] = Scanner().scan([tmp_path]).models
    assert model.component.slot == "clip_g"


def test_a_lone_language_model_beside_a_diffusion_gguf_fills_llm(tmp_path: Path) -> None:
    write_tensor_gguf(
        tmp_path / "z_image_turbo-Q4_K.gguf", {"general.architecture": "z_image"}, list(FLUX_ONLY)
    )
    write_gguf(tmp_path / "Qwen3-4B-Q4_K_M.gguf", qwen_like_kv(architecture="qwen3"))
    write_safetensors(tmp_path / "ae.safetensors", VAE)
    models = _by_name(Scanner().scan([tmp_path]).models)
    qwen = models["Qwen3-4B-Q4_K_M"]
    assert qwen.capabilities.chat is True  # still a chat model too
    image = models["z_image_turbo-Q4_K"]
    slots = {s.id: s for s in image.image.slots}
    assert slots["llm"].modelId == qwen.id
    assert image.image.missing == []


def test_two_language_models_leave_the_text_encoder_to_the_person(tmp_path: Path) -> None:
    write_tensor_gguf(tmp_path / "z.gguf", {"general.architecture": "z_image"}, list(FLUX_ONLY))
    write_gguf(tmp_path / "a.gguf", qwen_like_kv(architecture="qwen3"))
    write_gguf(tmp_path / "b.gguf", qwen_like_kv(architecture="llama"))
    image = _by_name(Scanner().scan([tmp_path]).models)["z"]
    assert "text_encoder" in image.image.missing


def test_a_gguf_beside_loose_safetensors_is_still_listed(tmp_path: Path) -> None:
    """Before row 67a, a folder holding any `.safetensors` without a
    `config.json` was skipped whole, and a GGUF in it with it."""
    write_gguf(tmp_path / "Qwen3-4B-Q4_K_M.gguf", qwen_like_kv(architecture="qwen3"))
    write_safetensors(tmp_path / "ae.safetensors", VAE)
    names = {m.name for m in Scanner().scan([tmp_path]).models}
    assert names == {"Qwen3-4B-Q4_K_M", "ae"}


def test_a_diffusers_folder_is_one_model(tmp_path: Path) -> None:
    folder = tmp_path / "sdxs-512"
    (folder).mkdir()
    (folder / "model_index.json").write_text(
        json.dumps({"_class_name": "StableDiffusionPipeline"}), encoding="utf-8"
    )
    for part in ("unet", "vae", "text_encoder"):
        (folder / part).mkdir()
        (folder / part / "config.json").write_text("{}", encoding="utf-8")
    write_safetensors(folder / "unet" / "diffusion_pytorch_model.safetensors", FLUX_ONLY)
    write_safetensors(folder / "vae" / "diffusion_pytorch_model.safetensors", VAE)
    write_safetensors(folder / "text_encoder" / "model.safetensors", _clip(768))
    [model] = Scanner().scan([tmp_path]).models
    assert model.path == str(folder)
    assert model.task is ModelTask.image_generation
    assert model.image.layout is ImageModelLayout.diffusers
    assert model.architecture == "StableDiffusionPipeline"
    assert model.image.engineNote is None
    roles = {f.role for f in model.files}
    assert {ModelFileRole.weights, ModelFileRole.vae, ModelFileRole.text_encoder} <= roles


def test_a_transformer_diffusers_folder_says_no_engine_runs_it(tmp_path: Path) -> None:
    folder = tmp_path / "FLUX.1-dev"
    (folder / "transformer").mkdir(parents=True)
    (folder / "model_index.json").write_text(
        json.dumps({"_class_name": "FluxPipeline"}), encoding="utf-8"
    )
    write_safetensors(folder / "transformer" / "diffusion_pytorch_model.safetensors", FLUX_ONLY)
    [model] = Scanner().scan([tmp_path]).models
    assert model.image.engineNote and "UNet" in model.image.engineNote


def test_a_lora_is_a_lora_with_its_family_from_metadata(tmp_path: Path) -> None:
    write_safetensors(
        tmp_path / "pixel-art-xl.safetensors",
        {
            "lora_unet_input_blocks_4_1_proj_in.lora_down.weight": _f16(16, 640),
            "lora_unet_input_blocks_4_1_proj_in.lora_up.weight": _f16(640, 16),
            "lora_unet_input_blocks_4_1_proj_in.alpha": ("F32", []),
        },
        metadata={"ss_base_model_version": "sdxl_base_v1-0"},
    )
    [model] = Scanner().scan([tmp_path]).models
    assert model.kind is LibraryItemKind.lora
    assert model.lora.baseFamily == "sdxl"
    assert model.lora.familySource is LoraFamilySource.metadata
    assert model.lora.rank == 16
    assert model.lora.task is ModelTask.image_generation
    assert model.task is None
    assert model.capabilities.chat is False


def test_a_lora_family_from_tensors(tmp_path: Path) -> None:
    write_safetensors(
        tmp_path / "flux-style.safetensors",
        {
            "transformer.single_transformer_blocks.0.attn.to_q.lora_A.weight": _f16(8, 64),
            "transformer.single_transformer_blocks.0.attn.to_q.lora_B.weight": _f16(64, 8),
        },
    )
    [model] = Scanner().scan([tmp_path]).models
    assert model.lora.baseFamily == "flux"
    assert model.lora.familySource is LoraFamilySource.tensors
    assert model.lora.rank == 8


def test_a_safetensors_file_that_is_none_of_these_is_skipped_with_its_reason(
    tmp_path: Path,
) -> None:
    write_safetensors(tmp_path / "mystery.safetensors", {"foo.bar": _f16(2, 2)})
    result = Scanner().scan([tmp_path])
    assert result.models == []
    assert any("not an image model" in (s.detail or "") for s in result.skipped)
