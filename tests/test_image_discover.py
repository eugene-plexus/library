"""Row 67a-2: find image models and their parts on the hub, and download them.

* A search by task asks the hub for every repo of that task (its
  `pipeline_tag`), text-to-image and image-to-image alike, with no list of
  ours; `kind: lora` asks for LoRA repos.
* An image repo's files are diffusion candidates (one per quant) and
  companions (VAEs, text encoders), the way a language model's projectors
  are; a diffusers folder is one candidate that keeps its folders; a LoRA
  repo lists each LoRA.
* The companion plan offers each missing part in a fixed order: the Library,
  the same repo, the publisher's repo, a hub search; and one click downloads
  the set into one folder.
* A download keeps repo folders when asked, and refuses two files with one
  name otherwise.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from eugene_plexus_library import hardware

from .conftest import mock_hubs, wait_for_scan, write_safetensors
from .test_catalogue_routes import HOST

GIB = 1024**3


def st_bytes(tensors: dict[str, list[int]], metadata: dict[str, str] | None = None) -> bytes:
    """A safetensors header (and no data): all a Range read of one sees."""
    header: dict[str, Any] = {}
    offset = 0
    for name, shape in tensors.items():
        count = 1
        for dimension in shape:
            count *= dimension
        header[name] = {
            "dtype": "F16",
            "shape": shape,
            "data_offsets": [offset, offset + 2 * count],
        }
        offset += 2 * count
    if metadata:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw


VAE_TENSORS = {
    "decoder.conv_in.weight": [512, 16, 3, 3],
    "decoder.mid_block.resnets.0.conv1.weight": [512, 512, 3, 3],
    "encoder.conv_in.weight": [128, 3, 3, 3],
}
QWEN_TENSORS = {
    "model.embed_tokens.weight": [151936, 2560],
    "model.layers.0.self_attn.q_proj.weight": [4096, 2560],
}
T5_TENSORS = {"encoder.block.0.layer.0.SelfAttention.q.weight": [4096, 4096], "shared.weight": [8]}
FLUX_TENSORS = {"double_blocks.0.img_attn.qkv.weight": [9216, 3072], "time_in.in_layer.weight": [8]}
LORA_TENSORS = {
    "lora_unet_down_blocks_0.lora_down.weight": [16, 320],
    "lora_unet_down_blocks_0.lora_up.weight": [320, 16],
}


def lfs(path: str, size: int, digest: str = "a") -> dict[str, Any]:
    return {
        "type": "file",
        "path": path,
        "size": size,
        "oid": "0" * 40,
        "lfs": {"oid": (digest * 64)[:64], "size": size},
    }


def small(path: str, body: bytes) -> dict[str, Any]:
    from eugene_plexus_library.hub import git_blob_sha1

    return {"type": "file", "path": path, "size": len(body), "oid": git_blob_sha1(body)}


class ImageHub:
    """One hub: repos with their metadata, trees and file bytes, and a search
    that answers by `pipeline_tag`, `filter` and `search`."""

    def __init__(self) -> None:
        self.repos: dict[str, dict[str, Any]] = {}
        self.bodies: dict[tuple[str, str], bytes] = {}
        self.searches: list[list[tuple[str, str]]] = []
        self.rows: dict[tuple[str | None, str | None, str | None], list[dict[str, Any]]] = {}

    def add(self, repo: str, info: dict[str, Any], tree: list[dict[str, Any]]) -> None:
        self.repos[repo] = {"info": {"id": repo, "sha": "c0ffee", **info}, "tree": tree}

    def body(self, repo: str, path: str, data: bytes) -> None:
        self.bodies[(repo, path)] = data

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/models":
            params = list(request.url.params.multi_items())
            self.searches.append(params)
            got = dict(params)
            filters = [v for k, v in params if k == "filter"]
            key = (got.get("pipeline_tag"), ",".join(filters) or None, got.get("search"))
            return httpx.Response(200, json=self.rows.get(key, []))
        for repo, entry in self.repos.items():
            if path == f"/api/models/{repo}":
                return httpx.Response(200, json=entry["info"])
            if path.startswith(f"/api/models/{repo}/tree/"):
                return httpx.Response(200, json=entry["tree"])
            prefix = f"/{repo}/resolve/"
            if path.startswith(prefix):
                file_path = path[len(prefix) :].split("/", 1)[1]
                data = self.bodies.get((repo, file_path))
                if data is None:
                    return httpx.Response(404)
                rng = request.headers.get("Range")
                if rng:
                    first, _, last = rng.split("=")[1].partition("-")
                    end = int(last) + 1 if last else len(data)
                    return httpx.Response(206, content=data[int(first) : end])
                return httpx.Response(200, content=data)
        return httpx.Response(404, headers={"X-Error-Code": "RepoNotFound"})


@pytest.fixture
def image_hub(configured_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> ImageHub:
    hub = ImageHub()
    inner = httpx.AsyncClient(transport=httpx.MockTransport(hub), follow_redirects=False)
    mock_hubs(configured_client.app, inner)
    monkeypatch.setattr(hardware, "detect", lambda: HOST)
    return hub


def _search(client: TestClient, **body: Any) -> dict[str, Any]:
    response = client.post("/v1/catalogue/search", json={"sources": ["huggingface"], **body})
    assert response.status_code == 200, response.text
    return response.json()


# -- search -----------------------------------------------------------------------


def test_an_image_search_asks_the_hub_for_each_image_task(
    configured_client: TestClient, image_hub: ImageHub
) -> None:
    image_hub.rows[("text-to-image", None, "flux")] = [
        {"id": "a/Flux-GGUF", "pipeline_tag": "text-to-image", "downloads": 9, "tags": ["gguf"]},
        {"id": "b/Both", "pipeline_tag": "text-to-image", "downloads": 5},
    ]
    image_hub.rows[("image-to-image", None, "flux")] = [
        {"id": "c/Flux-Edit", "pipeline_tag": "image-to-image", "downloads": 7},
        {"id": "b/Both", "pipeline_tag": "image-to-image", "downloads": 5},
    ]
    page = _search(configured_client, q="flux", task="image_generation")
    tags = sorted(dict(p).get("pipeline_tag") or "" for p in image_hub.searches)
    assert tags == ["image-to-image", "text-to-image"]
    # Every repo the hub gave, most downloaded first, once each.
    assert [r["repo"] for r in page["results"]] == ["a/Flux-GGUF", "c/Flux-Edit", "b/Both"]
    assert {r["task"] for r in page["results"]} == {"image_generation"}
    assert {f["task"] for r in page["results"] for f in r["facts"]} == {"image_generation"}


def test_a_lora_search_asks_for_the_lora_tag(
    configured_client: TestClient, image_hub: ImageHub
) -> None:
    image_hub.rows[("text-to-image", "lora", None)] = [
        {"id": "d/Style-LoRA", "pipeline_tag": "text-to-image", "tags": ["lora"]},
    ]
    page = _search(configured_client, task="image_generation", kind="lora")
    assert any(("filter", "lora") in p for p in image_hub.searches)
    assert [(r["repo"], r["kind"]) for r in page["results"]] == [("d/Style-LoRA", "lora")]


def test_a_search_without_a_task_is_unchanged(
    configured_client: TestClient, image_hub: ImageHub
) -> None:
    _search(configured_client, q="qwen")
    assert all(dict(p).get("pipeline_tag") is None for p in image_hub.searches)
    assert len(image_hub.searches) == 1


# -- one repo -----------------------------------------------------------------------


def _detail(client: TestClient, repo: str) -> dict[str, Any]:
    response = client.get("/v1/catalogue/model", params={"repo": repo})
    assert response.status_code == 200, response.text
    return response.json()


def test_an_image_repo_has_a_candidate_per_quant_and_its_parts_as_companions(
    configured_client: TestClient, image_hub: ImageHub
) -> None:
    image_hub.add(
        "q/Z-GGUF",
        {
            "pipeline_tag": "text-to-image",
            "tags": ["gguf", "base_model:pub/Z"],
            "cardData": {"base_model": "pub/Z", "license": "other", "license_name": "z-nc"},
            "gguf": {"architecture": "lumina2", "total": 6_000_000_000},
        },
        [
            lfs("z-Q4_0.gguf", 3 * GIB),
            lfs("z-Q8_0.gguf", 6 * GIB),
            lfs("vae/z_vae.safetensors", 160_000_000),
            lfs("text_encoders/qwen3_4b.safetensors", 8 * GIB),
            lfs("loose/ae.safetensors", 300_000_000),
            small("README.md", b"# Z"),
        ],
    )
    image_hub.body("q/Z-GGUF", "text_encoders/qwen3_4b.safetensors", st_bytes(QWEN_TENSORS))
    image_hub.body("q/Z-GGUF", "loose/ae.safetensors", st_bytes(VAE_TENSORS))
    model = _detail(configured_client, "q/Z-GGUF")
    assert model["task"] == "image_generation"
    assert model["baseModels"] == ["pub/Z"]
    assert model["licenseName"] == "z-nc"
    assert [(c["label"], c["task"]) for c in model["candidates"]] == [
        ("Q4_0", "image_generation"),
        ("Q8_0", "image_generation"),
    ]
    assert {c["facts"]["task"] for c in model["candidates"]} == {"image_generation"}
    # Image fit: no context, no KV cache.
    assert {c["fit"]["model"] for c in model["candidates"]} == {"image"}
    parts = sorted((f["path"], f["role"], f["slot"]) for f in model["companions"])
    assert parts == [
        ("loose/ae.safetensors", "vae", "vae"),
        ("text_encoders/qwen3_4b.safetensors", "text_encoder", "llm"),
        ("vae/z_vae.safetensors", "vae", "vae"),
    ]


def test_a_diffusers_folder_is_one_candidate_that_keeps_its_folders(
    configured_client: TestClient, image_hub: ImageHub
) -> None:
    config = b'{"_class_name": "StableDiffusionPipeline"}'
    image_hub.add(
        "pub/SD",
        {"pipeline_tag": "text-to-image", "library_name": "diffusers"},
        [
            small("model_index.json", config),
            small("unet/config.json", b"{}"),
            lfs("unet/diffusion_pytorch_model.safetensors", 3 * GIB),
            small("vae/config.json", b"{ }"),
            lfs("vae/diffusion_pytorch_model.safetensors", 300_000_000),
            small("text_encoder/config.json", b"{  }"),
            lfs("text_encoder/model.safetensors", 400_000_000),
            small("README.md", b"# SD"),
        ],
    )
    model = _detail(configured_client, "pub/SD")
    assert len(model["candidates"]) == 1
    only = model["candidates"][0]
    assert only["keepFolders"] is True and only["task"] == "image_generation"
    assert {f["path"] for f in only["files"]} >= {
        "model_index.json",
        "unet/config.json",
        "vae/config.json",
        "text_encoder/model.safetensors",
    }


def test_a_lora_repo_lists_each_lora(configured_client: TestClient, image_hub: ImageHub) -> None:
    image_hub.add(
        "d/Style",
        {"pipeline_tag": "text-to-image", "tags": ["lora", "base_model:adapter:pub/SDXL"]},
        [lfs("style_v1.safetensors", 200_000_000), lfs("style_v2.safetensors", 220_000_000)],
    )
    model = _detail(configured_client, "d/Style")
    assert model["kind"] == "lora"
    assert [(c["label"], c["kind"]) for c in model["candidates"]] == [
        ("style_v1", "lora"),
        ("style_v2", "lora"),
    ]


# -- the companion plan ---------------------------------------------------------------

RECIPE = {
    "id": "z-test",
    "name": "Z Test",
    "repoId": "pub/Z",
    "modelUrl": "https://huggingface.co/pub/Z",
    "slots": [
        {"id": "diffusion_model", "required": True},
        {"id": "llm", "required": True, "label": "Qwen 3 Text Encoder"},
        {"id": "t5xxl", "required": True},
        {"id": "vae", "required": False},
        {"id": "tae", "required": False},
    ],
    "requiredAny": [["vae", "tae"]],
    "build": "master-1206-baf0da0",
}
ENGINES = [{"engine": "sd_cpp", "models": [], "recipes": [RECIPE]}]
QWEN_CONFIG = b'{"architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3"}'
VAE_SIZE = 160_000_123


def _image_repos(hub: ImageHub) -> None:
    hub.add(
        "q/Z-GGUF",
        {
            "pipeline_tag": "text-to-image",
            "tags": ["gguf"],
            "cardData": {"base_model": "pub/Z", "license": "apache-2.0"},
            "gguf": {"architecture": "lumina2"},
        },
        [lfs("z-Q4_0.gguf", 3 * GIB), lfs("vae/ae.safetensors", VAE_SIZE)],
    )
    hub.add(
        "pub/Z",
        {
            "pipeline_tag": "text-to-image",
            "library_name": "diffusers",
            "gated": "auto",
            "cardData": {"license": "other", "license_name": "z-community"},
        },
        [
            small("model_index.json", b'{"_class_name": "ZPipeline"}'),
            small("text_encoder/config.json", QWEN_CONFIG),
            lfs("text_encoder/model-00001-of-00002.safetensors", 4_000_000_000),
            lfs("text_encoder/model-00002-of-00002.safetensors", 4_044_000_000),
            lfs("vae/diffusion_pytorch_model.safetensors", 167_000_000),
            lfs("text_encoders/t5xxl_fp16.safetensors", 9 * GIB),
        ],
    )
    hub.body("pub/Z", "text_encoder/config.json", QWEN_CONFIG)
    hub.body("pub/Z", "text_encoders/t5xxl_fp16.safetensors", st_bytes(T5_TENSORS))
    hub.rows[(None, "gguf", "Qwen 3 4B")] = [
        {"id": "x/Qwen3.5-4B-GGUF", "gguf": {"architecture": "qwen35", "total": 4_200_000_000}},
        {"id": "u/Qwen3-4B-GGUF", "gguf": {"architecture": "qwen3", "total": 4_022_000_000}},
    ]
    hub.add(
        "u/Qwen3-4B-GGUF",
        {"tags": ["gguf"], "gguf": {"architecture": "qwen3", "total": 4_022_000_000}},
        [
            lfs("Qwen3-4B-Q8_0.gguf", 4_280_000_000),
            lfs("Qwen3-4B-Q2_K.gguf", 1_670_000_000),
            lfs("Qwen3-4B-Q4_K_M.gguf", 2_500_000_000),
        ],
    )


def _plan(client: TestClient, **body: Any) -> dict[str, Any]:
    response = client.post(
        "/v1/catalogue/companions",
        json={
            "repo": "q/Z-GGUF",
            "files": ["z-Q4_0.gguf"],
            "engines": ENGINES,
            "vramBytes": 32 * GIB,
            **body,
        },
    )
    assert response.status_code == 200, response.text
    return response.json()


def _slot(plan: dict[str, Any], slot: str) -> dict[str, Any]:
    return next(s for s in plan["slots"] if s["id"] == slot)


def _chosen(entry: dict[str, Any]) -> dict[str, Any]:
    return next(o for o in entry["offers"] if o["id"] == entry["chosen"])


def test_each_part_is_offered_library_then_same_repo_then_publisher_then_hub_search(
    configured_client: TestClient, image_hub: ImageHub, models_dir: Path
) -> None:
    _image_repos(image_hub)
    # The Library already holds the same VAE, in another folder.
    held = write_safetensors(
        models_dir / "parts" / "ae.safetensors",
        {name: ("F16", shape) for name, shape in VAE_TENSORS.items()},
    )
    with held.open("ab") as stream:
        stream.truncate(VAE_SIZE)
    configured_client.post("/v1/scan")
    wait_for_scan(configured_client)

    plan = _plan(configured_client)
    assert plan["recipe"]["id"] == "z-test" and plan["recipe"]["matchedBy"] == "base_model"

    vae = _slot(plan, "vae")
    assert [o["origin"] for o in vae["offers"]] == ["library", "same_repo", "publisher_repo"]
    assert _chosen(vae)["origin"] == "library"
    assert _chosen(vae)["path"] == str(held)
    assert vae["anyOf"] == ["tae"] and vae["required"] is True

    t5 = _slot(plan, "t5xxl")
    assert _chosen(t5)["origin"] == "publisher_repo"
    assert _chosen(t5)["file"]["path"] == "text_encoders/t5xxl_fp16.safetensors"

    llm = _slot(plan, "llm")
    assert llm["label"] == "Qwen 3 Text Encoder"
    # The publisher's own encoder is split: no single file to give. A hub
    # search for its words and size finds the one of its architecture,
    # smallest first, and takes the smallest of 4 bits or more.
    searched = [o for o in llm["offers"] if o["origin"] == "hub_search"]
    assert {o["repo"] for o in searched} == {"u/Qwen3-4B-GGUF"}
    assert [o["file"]["path"] for o in searched] == [
        "Qwen3-4B-Q2_K.gguf",
        "Qwen3-4B-Q4_K_M.gguf",
        "Qwen3-4B-Q8_0.gguf",
    ]
    assert _chosen(llm)["file"]["path"] == "Qwen3-4B-Q4_K_M.gguf"

    # One click: the model, then one download per other repo, all into the
    # model's folder, in the recipe's slot order; the Library's VAE is named
    # on a profile.
    first, *rest = plan["downloads"]
    assert first["repo"] == "q/Z-GGUF" and first["files"] == ["z-Q4_0.gguf"]
    assert first["profile"]["engine"] == "sd_cpp"
    assert first["profile"]["slots"] == {"vae": str(held)}
    assert [(d["repo"], d["files"]) for d in rest] == [
        ("u/Qwen3-4B-GGUF", ["Qwen3-4B-Q4_K_M.gguf"]),
        ("pub/Z", ["text_encoders/t5xxl_fp16.safetensors"]),
    ]
    assert {d["subdirectory"] for d in plan["downloads"]} == {"q/Z-GGUF"}
    licences = {lic["repo"]: lic for lic in plan["licenses"]}
    assert licences["pub/Z"]["licenseName"] == "z-community"
    assert licences["pub/Z"]["gated"] == "auto"
    assert licences["q/Z-GGUF"]["license"] == "apache-2.0"


def test_a_chosen_part_from_the_same_repo_rides_the_models_download(
    configured_client: TestClient, image_hub: ImageHub
) -> None:
    _image_repos(image_hub)
    plan = _plan(configured_client)
    vae = _slot(plan, "vae")
    # Nothing in the Library: the model's own repo is first.
    assert _chosen(vae)["origin"] == "same_repo"
    first = plan["downloads"][0]
    assert first["files"] == ["z-Q4_0.gguf", "vae/ae.safetensors"]
    assert "profile" not in first or first["profile"] is None

    publisher = next(o for o in vae["offers"] if o["origin"] == "publisher_repo")
    plan = _plan(configured_client, choose={"vae": publisher["id"]})
    assert _chosen(_slot(plan, "vae"))["origin"] == "publisher_repo"
    assert plan["downloads"][0]["files"] == ["z-Q4_0.gguf"]
    publisher_download = next(d for d in plan["downloads"] if d["repo"] == "pub/Z")
    assert "vae/diffusion_pytorch_model.safetensors" in publisher_download["files"]


def test_without_a_recipe_the_files_say_what_is_missing(
    configured_client: TestClient, image_hub: ImageHub
) -> None:
    _image_repos(image_hub)
    plan = _plan(configured_client, engines=[])
    assert plan.get("recipe") is None
    ids = {s["id"] for s in plan["slots"]}
    # The publisher's own folders say which encoder: its text_encoder is a
    # causal language model, so the part is `llm`.
    assert ids == {"vae", "llm"}
    # The same repo still offers its VAE.
    assert _chosen(_slot(plan, "vae"))["origin"] == "same_repo"


def test_a_required_part_with_no_offer_is_named(
    configured_client: TestClient, image_hub: ImageHub
) -> None:
    _image_repos(image_hub)
    del image_hub.rows[(None, "gguf", "Qwen 3 4B")]
    plan = _plan(configured_client)
    llm = _slot(plan, "llm")
    assert llm["offers"] == [] and llm.get("chosen") is None
    assert llm["need"] == "needs a Qwen 3 Text Encoder"


def test_a_whole_checkpoint_needs_no_parts(
    configured_client: TestClient, image_hub: ImageHub
) -> None:
    image_hub.add(
        "s/SD15",
        {"pipeline_tag": "text-to-image"},
        [lfs("sd15.safetensors", 2 * GIB)],
    )
    image_hub.body(
        "s/SD15",
        "sd15.safetensors",
        st_bytes(
            {
                "model.diffusion_model.input_blocks.0.0.weight": [320, 4, 3, 3],
                "first_stage_model.decoder.conv_in.weight": [512, 4, 3, 3],
                "cond_stage_model.transformer.text_model.embeddings.token_embedding.weight": [8],
            }
        ),
    )
    plan = _plan(configured_client, repo="s/SD15", files=["sd15.safetensors"], engines=[])
    assert plan["layout"] == "checkpoint"
    assert plan["slots"] == [] and plan["downloads"][0]["files"] == ["sd15.safetensors"]
