"""Row 61: a profile's LoRA adapters, checked against its model when saved."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from .conftest import (
    llama_kv,
    wait_for_scan,
    write_gguf,
    write_gguf_adapter,
    write_safetensors,
)


def _stock(client: TestClient, models_dir: Path) -> dict[str, Any]:
    """A base, a model of another shape, an adapter of the base, an image LoRA."""
    write_gguf(models_dir / "tiny.gguf", llama_kv(blocks=6, width=64, name="Tiny"))
    write_gguf(models_dir / "other.gguf", llama_kv(blocks=8, width=64, name="Other"))
    write_gguf_adapter(
        models_dir / "shakespeare.gguf", blocks=6, width=64, rank=16, base="content/tiny"
    )
    write_safetensors(
        models_dir / "style.safetensors",
        {
            "lora_unet_down_blocks_0_attentions_0.lora_down.weight": ("F32", [4, 8]),
            "lora_unet_down_blocks_0_attentions_0.lora_up.weight": ("F32", [8, 4]),
        },
    )
    client.post("/v1/scan")
    wait_for_scan(client)
    return {m["name"]: m for m in client.get("/v1/models").json()["models"]}


def test_a_profile_holds_an_adapter_of_its_model(
    configured_client: TestClient, models_dir: Path
) -> None:
    items = _stock(configured_client, models_dir)
    adapter = items["shakespeare"]
    assert adapter["kind"] == "lora"
    assert adapter["lora"]["baseModelIds"] == [items["tiny"]["id"]]

    entry = {"name": "shakespeare", "path": adapter["path"], "rank": 16}
    made = configured_client.post(
        f"/v1/models/{items['tiny']['id']}/profiles",
        json={"name": "with adapter", "engine": "llama_cpp", "adapters": [entry]},
    )

    assert made.status_code == 201, made.text
    assert made.json()["adapters"] == [entry]
    profile = made.json()
    kept = configured_client.put(
        f"/v1/models/{items['tiny']['id']}/profiles/{profile['id']}",
        json={"name": "with adapter", "engine": "llama_cpp", "adapters": [entry]},
    )
    assert kept.status_code == 200, kept.text
    assert kept.json()["adapters"] == [entry]


def test_an_adapter_of_another_base_is_refused_naming_both(
    configured_client: TestClient, models_dir: Path
) -> None:
    items = _stock(configured_client, models_dir)
    refused = configured_client.post(
        f"/v1/models/{items['other']['id']}/profiles",
        json={
            "name": "wrong base",
            "engine": "llama_cpp",
            "adapters": [{"name": "shakespeare", "path": items["shakespeare"]["path"]}],
        },
    )

    assert refused.status_code == 400, refused.text
    detail = refused.json()["detail"]["detail"]
    assert "shakespeare" in detail and "other" in detail
    assert configured_client.get(f"/v1/models/{items['other']['id']}/profiles").json() == {
        "profiles": []
    }


def test_an_image_lora_is_never_a_language_models_adapter(
    configured_client: TestClient, models_dir: Path
) -> None:
    items = _stock(configured_client, models_dir)
    refused = configured_client.post(
        f"/v1/models/{items['tiny']['id']}/profiles",
        json={
            "name": "image lora",
            "engine": "llama_cpp",
            "adapters": [{"name": "style", "path": items["style"]["path"]}],
        },
    )

    assert refused.status_code == 400, refused.text
    assert "style" in refused.json()["detail"]["detail"]


def test_an_engine_that_loads_no_adapters_is_refused(
    configured_client: TestClient, models_dir: Path
) -> None:
    items = _stock(configured_client, models_dir)
    entry = {"name": "shakespeare", "path": items["shakespeare"]["path"]}
    refused = configured_client.post(
        f"/v1/models/{items['tiny']['id']}/profiles",
        json={"name": "mlx", "engine": "mlx", "adapters": [entry]},
    )
    assert refused.status_code == 400, refused.text
    assert "mlx" in refused.json()["detail"]["detail"]

    twice = configured_client.post(
        f"/v1/models/{items['tiny']['id']}/profiles",
        json={"name": "twice", "engine": "llama_cpp", "adapters": [entry, entry]},
    )
    assert twice.status_code == 400, twice.text
