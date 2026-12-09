"""Offline contract tests for H2O-Lightning v1.4.2 and its acceptance harness."""

import asyncio
import base64
import builtins
import copy
import hashlib
import importlib.metadata
import importlib.util
import io
import json
import math
import re
import shutil
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import torch
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file, save_file

import vllm_jev
from scripts import h2o_lightning_reference as reference
from vllm_jev import checkpoint, cli, h2o_lightning_media
from vllm_jev import h2o_lightning as lightning
from vllm_jev import h2o_lightning_attention as attention
from vllm_jev import h2o_lightning_export as exporter
from vllm_jev import h2o_lightning_release as release
from vllm_jev import h2o_lightning_selector as selector
from vllm_jev.decision_template import ENVIRONMENT, current_template
from vllm_jev.h2o_lightning_prompt import H2OLightningCompiler
from vllm_jev.request_models import SystemOneRequest


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


@pytest.fixture(scope="module")
def pinned_synthetic_release(tmp_path_factory):
    """An independently pinned, data-only checkpoint; only the tensor sizes shrink."""
    from transformers import Qwen2Tokenizer

    base = tmp_path_factory.mktemp("h2o_release")
    src = base / "source"
    split = src / "tokenizer"
    split.mkdir(parents=True)
    labels = [f"L{i:03}" for i in range(255)]
    vocab = {chr(i): i - 33 for i in range(33, 127)}
    tokenizer = Qwen2Tokenizer(vocab=vocab)
    tokenizer.add_tokens([" " + label for label in labels])
    vision = {
        "vision_start_token_id": "<|vision_start|>",
        "vision_end_token_id": "<|vision_end|>",
        "image_token_id": "<|image_pad|>",
        "video_token_id": "<|video_pad|>",
    }
    tokenizer.add_tokens(list(vision.values()), special_tokens=True)
    vision_ids = {name: tokenizer.encode(text)[0] for name, text in vision.items()}
    tokenizer.chat_template = (
        "{% for m in messages %}{{ m.content }}{% endfor %}"
        "{{ '<think>\\n\\n</think>\\n\\n' }}"
    )
    tokenizer.save_pretrained(split)
    _write_json(split / "vocab.json", vocab)
    (split / "merges.txt").write_text("#version: 0.2\n")
    size = len(tokenizer)
    hidden = 4
    config = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "tie_word_embeddings": True,
        "head_dtype": "float32",
        "text_config": {
            "model_type": "qwen3_5_text",
            "tie_word_embeddings": True,
            "head_dtype": "float32",
            "dtype": "bfloat16",
            "hidden_size": hidden,
            "vocab_size": size,
            "max_position_embeddings": release.MAX_POSITION_EMBEDDINGS,
            "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 8,
        },
        "vision_config": {
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "out_hidden_size": hidden,
        },
        **vision_ids,
    }
    _write_json(src / "config.json", config)
    temperature = {"choice": 0.75, "noul": 0.8, "score": 0.65}
    _write_json(
        src / exporter.SERVE_CONFIG,
        {
            "model": release.MODEL_ID,
            "labels": labels,
            "temperature": temperature,
            "noul_floor": 0,
            "image": {"max_images": 4, "max_pixels": 1638400, "temperature": 1},
            "two_way": {
                "label_rows": release.LABEL_ROWS,
                "default": "bidirectional",
                "temperature": temperature,
                "image_temperature": 1,
                "noul_floor": 0,
                "probe_tolerance": 0.02,
            },
            "prompt": {
                "chat_template": True,
                "layout": "plain",
                "prefill": "Answer:",
                "enable_thinking": False,
                "state_compact": True,
                "system": "Decide.",
                "max_state_tokens": 64,
            },
        },
    )
    probes = [f"p{i:02}" for i in range(24)]
    _write_json(
        src / "tokenizer_contract.json",
        {"probes": [{"text": p, "token_ids": [vocab[c] for c in p]} for p in probes]},
    )
    _write_json(
        src / "preprocessor_config.json",
        {"image_processor_type": "Qwen2VLImageProcessor", "patch_size": 16},
    )
    _write_json(
        src / "video_preprocessor_config.json",
        {"video_processor_type": "Qwen3VLVideoProcessor"},
    )
    (src / "LICENSE").write_text("synthetic fixture\n")
    embeddings = (torch.arange(size * hidden).reshape(size, hidden) / 129).bfloat16()
    tensors = {exporter.EMBEDDING: embeddings, "mtp.weight": torch.tensor([17.5])}
    tensors.update({f"layer.{i:03}.weight": torch.tensor([i]) for i in range(736)})
    save_file(tensors, src / release.WEIGHTS)
    ids = torch.tensor(
        [tokenizer.convert_tokens_to_ids(" " + label) for label in labels]
    )
    rows = embeddings[ids].float()
    row_meta = dict(
        release.LABEL_METADATA,
        hidden=hidden,
        lm_head_sha256=hashlib.sha256(rows.numpy().astype("<f4").tobytes()).hexdigest(),
    )
    wire_meta = {key: str(value) for key, value in row_meta.items()}
    wire_meta["label_order"] = json.dumps(labels)
    wire_meta["groups"] = json.dumps(
        [[label, [i]] for label, i in zip(labels, ids.tolist())]
    )
    save_file(
        {"W": rows, "token_ids": ids}, src / release.LABEL_ROWS, metadata=wire_meta
    )
    inventory = {
        name: ((src / name).stat().st_size, checkpoint.sha256(src / name))
        for name in release.FILES
    }
    keys_hash = hashlib.sha256(
        "".join(key + "\n" for key in sorted(tensors)).encode()
    ).hexdigest()
    pins = {
        "FILES": inventory,
        "LABEL_METADATA": row_meta,
        "KEYS_SHA256": keys_hash,
        "VOCAB_SIZE": size,
        "VISION_TOKEN_IDS": vision_ids,
    }
    with pytest.MonkeyPatch.context() as mp:
        for name, value in pins.items():
            mp.setattr(exporter, name, value)
        ready = exporter.export_h2o_lightning(src, base / "export", link=False)
    return src, ready, pins


@pytest.fixture
def tiny_release(pinned_synthetic_release, monkeypatch):
    source, ready, pins = pinned_synthetic_release
    for name, value in pins.items():
        monkeypatch.setattr(exporter, name, value)
    return source, ready


def test_pinned_identity_matches_release_inventory():
    # Fingerprint of the independently reviewed release inventory. Keep this
    # test self-contained in a standalone source distribution.
    assert (release.MODEL_ID, release.REVISION, release.RELEASE_VERSION) == (
        "h2oai/h2o-lightning-4b",
        "708e93926a034195d908e033fcb796c55398a6f5",
        "v1.4.2",
    )
    inventory = {
        "files": {
            k: {"size": n, "sha256": digest} for k, (n, digest) in release.FILES.items()
        },
        "label_rows_metadata": release.LABEL_METADATA,
    }
    encoded = json.dumps(inventory, sort_keys=True, separators=(",", ":")).encode()
    assert (
        hashlib.sha256(encoded).hexdigest()
        == "096393639edbfb4fbf4ac14815c4d2cfc87033645319488a14351446f434f4ce"
    )
    assert release.LABEL_METADATA["model_sha256"] != release.FILES[release.WEIGHTS][1]


def test_validation_report_links_to_measured_h20_record():
    docs = Path(__file__).resolve().parents[1] / "docs"
    relative_path = "benchmarks/h2o-lightning-4b-h20-3e.json"
    assert f"]({relative_path})" in (docs / "h2o-lightning-validation.md").read_text()
    record = json.loads((docs / relative_path).read_text())
    assert record["model"] == release.MODEL_ID
    for backend in ("FLASH_ATTN", "TRITON_ATTN"):
        run = record[backend.lower()]
        assert run["backend"] == backend
        assert run["worker"]["revision"] == release.REVISION
        assert run["worker"]["device"] == "NVIDIA H20-3e"
        for gate in ("probes", "reference_parity", "serial_concurrent", "worker"):
            assert run[gate]["passed"]
        assert set(run["reference_parity"]["cases"]) == {
            f"{case}/{mode}" for case in ("text", "receipt") for mode in reference.MODES
        }


def test_single_file_export_and_verifier_report(tiny_release):
    source, root = tiny_release
    assert not (source / exporter.INDEX).exists()
    manifest = json.loads((root / release.MANIFEST).read_text())
    native = json.loads((root / "config.json").read_text())
    assert (root / exporter.RELEASE_CONFIG).read_bytes() == (
        source / "config.json"
    ).read_bytes()
    assert native == dict(
        json.loads((source / "config.json").read_text()),
        architectures=[exporter.ARCHITECTURE],
    )
    assert (manifest["source_repository"], manifest["prompt_protocol"]) == (
        release.MODEL_ID,
        release.PROTOCOL,
    )
    assert {p.name for p in (root / "tokenizer").iterdir()} == {
        "merges.txt",
        "vocab.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "chat_template.jinja",
    }
    with safe_open(root / release.WEIGHTS, framework="pt") as weights:
        assert json.loads((root / exporter.INDEX).read_text())[
            "weight_map"
        ] == dict.fromkeys(weights.keys(), release.WEIGHTS)
        assert "mtp.weight" in weights.keys()
    assert not (root / release.WEIGHTS).samefile(source / release.WEIGHTS)
    for full in (True, False):
        assert checkpoint.verify(root, full=full) == {
            "architecture": exporter.ARCHITECTURE,
            "format": release.FORMAT,
            "source_revision": release.REVISION,
            "checked_files": len(manifest["files"]) - int(not full),
            "full": full,
        }


def test_config_free_tokenizer_checks_last_probe_and_all_contextual_labels(
    tiny_release, monkeypatch
):
    _, root = tiny_release
    tok, processor = exporter.load_processor(root)
    assert Path(tok.name_or_path).resolve() == root / "tokenizer"
    assert processor.tokenizer is tok
    assert processor.image_processor.size == {
        "shortest_edge": 65536,
        "longest_edge": 1638400,
    }
    encode = tok.encode
    seen = []

    def traced(text, *, add_special_tokens):
        assert add_special_tokens is False
        seen.append(text)
        return encode(text, add_special_tokens=False)

    monkeypatch.setattr(tok, "encode", traced)
    exporter.verify_tokenizer(root, tok)
    probes = json.loads((root / "tokenizer_contract.json").read_text())["probes"]
    assert seen[:24] == [probe["text"] for probe in probes]
    prefix = seen[24]
    assert 'record: {"x":1}\nquestion: Which?\noptions:\nL000) o0: d0' in prefix
    assert "L254) o254: d254" in prefix and prefix.endswith("Answer:")
    assert seen[25:280] == [prefix + f" L{i:03}" for i in range(255)]
    for failure, error in (
        (seen[23], "tokenizer probe"),
        (seen[279], "label continuation"),
        ("<|image_pad|>", "multimodal token"),
    ):

        def corrupt(text, *, add_special_tokens):
            ids = encode(text, add_special_tokens=add_special_tokens)
            # Keep the final label ID and total length while changing the prefix.
            return [ids[0] + 1, *ids[1:]] if text == failure else ids

        monkeypatch.setattr(tok, "encode", corrupt)
        with pytest.raises(ValueError, match=error):
            exporter.verify_tokenizer(root, tok)


@pytest.mark.parametrize(
    "damage",
    [
        "raw-rehash",
        "native-rehash",
        "weight-rehash",
        "forged-settings",
        "escaped-index",
        "missing-physical-key",
        "duplicate-json",
        "missing-shard",
        "extra-shard",
        "competing-manifest",
        "python",
        "tokenizer-config",
        "symlink",
        "truncated",
    ],
)
def test_quick_and_full_reject_forged_or_unsafe_exports(tiny_release, tmp_path, damage):
    _, ready = tiny_release
    root = tmp_path / "export"
    shutil.copytree(ready, root)
    manifest_path = root / release.MANIFEST
    manifest = json.loads(manifest_path.read_text())
    if damage in ("raw-rehash", "native-rehash", "weight-rehash"):
        name = {
            "raw-rehash": exporter.RELEASE_CONFIG,
            "native-rehash": "config.json",
            "weight-rehash": release.WEIGHTS,
        }[damage]
        artifact = root / name
        data = bytearray(artifact.read_bytes())
        if damage == "weight-rehash":
            data[-1] ^= 1
        else:
            data = data.replace(b"bfloat16", b"float16 ", 1)
        artifact.write_bytes(data)
        manifest["files"][name] = checkpoint.sha256(artifact)
    elif damage == "forged-settings":
        manifest["settings"]["two_way"]["default"] = "causal"
    elif damage in ("escaped-index", "missing-physical-key"):
        artifact = root / exporter.INDEX
        index = json.loads(artifact.read_text())
        if damage == "escaped-index":
            index["weight_map"]["mtp.weight"] = "../model.safetensors"
        else:
            del index["weight_map"]["mtp.weight"]
        artifact.write_bytes(exporter._json_bytes(index))
        manifest["files"][exporter.INDEX] = checkpoint.sha256(artifact)
        manifest["sizes"][exporter.INDEX] = artifact.stat().st_size
    elif damage == "missing-shard":
        (root / release.WEIGHTS).unlink()
    elif damage == "truncated":
        with (root / release.WEIGHTS).open("rb+") as stream:
            stream.truncate(64)
    elif damage == "symlink":
        entry = root / "tokenizer/vocab.json"
        entry.unlink()
        entry.symlink_to(ready / "tokenizer/vocab.json")
    elif damage != "duplicate-json":
        extra = {
            "extra-shard": "model-00002.safetensors",
            "competing-manifest": "valen_manifest.json",
            "python": "processing_h2o.py",
            "tokenizer-config": "tokenizer/config.json",
        }
        (root / extra[damage]).touch()
    text = json.dumps(manifest)
    if damage == "duplicate-json":
        text = '{"version":"old",' + text[1:]
    manifest_path.write_text(text)
    for full in (False, True):
        with pytest.raises(ValueError):
            checkpoint.verify(root, full=full)


def test_same_size_weight_corruption_requires_full_verification(tiny_release, tmp_path):
    from vllm_jev.native_models import prepare

    _, ready = tiny_release
    root = shutil.copytree(ready, tmp_path / "checkpoint" / release.MODEL_ID)
    with (root / release.WEIGHTS).open("rb+") as stream:
        stream.seek(-1, 2)
        old = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([old[0] ^ 1]))
    assert checkpoint.verify(root, full=False)["full"] is False
    with pytest.raises(ValueError, match="checksum"):
        checkpoint.verify(root)
    with pytest.raises(ValueError, match="checksum"):
        prepare(str(root), tmp_path, protocol=release.PROTOCOL)
    with pytest.raises(ValueError, match="checksum"):
        exporter.prepare_h2o_lightning(release.MODEL_ID, tmp_path)


def test_full_export_requires_exact_widened_embedding_even_with_trusted_new_rows(
    tiny_release, tmp_path, monkeypatch
):
    src, _ = tiny_release
    source = shutil.copytree(src, tmp_path / "source")
    path = source / release.LABEL_ROWS
    with safe_open(path, framework="pt") as file:
        metadata = dict(file.metadata())
    tensors = load_file(path)
    rows = tensors["W"].clone()
    rows[-1, 0] = torch.nextafter(rows[-1, 0], torch.tensor(float("inf")))
    assert torch.equal(
        tensors["W"].bfloat16(), rows.bfloat16()
    )  # BF16 comparison would pass
    metadata["lm_head_sha256"] = hashlib.sha256(
        rows.numpy().astype("<f4").tobytes()
    ).hexdigest()
    save_file(dict(tensors, W=rows), path, metadata=metadata)
    monkeypatch.setitem(
        exporter.FILES,
        release.LABEL_ROWS,
        (path.stat().st_size, checkpoint.sha256(path)),
    )
    monkeypatch.setitem(
        exporter.LABEL_METADATA, "lm_head_sha256", metadata["lm_head_sha256"]
    )
    with pytest.raises(ValueError, match="tied embedding differ"):
        exporter.export_h2o_lightning(source, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    assert not list(tmp_path.glob(".h2o-*"))


def test_pinned_hub_preparation_serializes_and_atomically_publishes(
    tiny_release, tmp_path, monkeypatch
):
    import huggingface_hub

    source, _ = tiny_release
    output = tmp_path / "checkpoint" / release.MODEL_ID
    staged = Event()
    resume = Event()
    downloads = []
    verified = []

    def download(**kwargs):
        downloads.append(kwargs)
        return str(source)

    def verify(path, *, full):
        assert full
        verified.append(path)
        if path != output:
            staged.set()
            assert resume.wait(10)
        return original(path, full=full)

    original = exporter.verify_h2o_lightning
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    monkeypatch.setattr(exporter, "verify_h2o_lightning", verify)
    with ThreadPoolExecutor(max_workers=2) as workers:
        first = workers.submit(
            exporter.prepare_h2o_lightning, release.MODEL_ID, tmp_path
        )
        try:
            assert staged.wait(10)
            second = workers.submit(
                exporter.prepare_h2o_lightning, release.MODEL_ID, tmp_path
            )
            assert not output.exists()
        finally:
            resume.set()
        assert first.result(timeout=30) == second.result(timeout=30) == output
    assert len(verified) == 2 and verified[-1] == output
    assert downloads == [
        {
            "repo_id": release.MODEL_ID,
            "revision": release.REVISION,
            "token": False,
            "allow_patterns": sorted(release.FILES),
            "cache_dir": tmp_path / ".cache/hub",
        }
    ]
    assert (output / release.WEIGHTS).samefile(source / release.WEIGHTS)
    assert not list(output.parent.glob(".h2o-*"))
    with pytest.raises(ValueError, match="new directory"):
        exporter.export_h2o_lightning(source, output)
    with pytest.raises(ValueError, match="overlap"):
        exporter.export_h2o_lightning(source, source / "nested")


def _attention_layer(starts=(0, 2, 5), lengths=(2, 3)):
    return SimpleNamespace(
        num_actual_tokens=starts[-1],
        query_start_loc=torch.tensor(starts),
        seq_lens=torch.tensor(lengths),
        causal=True,
    )


class StockCore(torch.nn.Module):
    num_heads = 4
    num_kv_heads = 2
    head_size = 3

    def __init__(self, name):
        super().__init__()
        self.layer_name = name
        self.calls = 0

    def forward(self, q, k, v):
        self.calls += 1
        return q + 77


@pytest.mark.parametrize(
    "modes", [(True, False), (False, True), (True, True), (False, False), None]
)
def test_packed_attention_matches_dense_oracle_or_delegates(modes):
    # A sixth padded token never participates in the custom computation.
    generator = torch.Generator().manual_seed(104)
    q = torch.randn(6, 12, generator=generator)
    k, v = (torch.randn(6, 6, generator=generator) for _ in range(2))
    cores = [
        attention.LightningAttention(StockCore(f"layer.{i}"), 0.37) for i in (3, 7)
    ]
    metadata = {wrapper.core.layer_name: _attention_layer() for wrapper in cores}
    positions = torch.tensor(
        [[0, 1, 0, 1, 2, -1], [0, 1, 0, 1, 1, -1], [0, 1, 0, 1, 1, -1]]
    )
    flags = (
        None
        if modes is None
        else torch.tensor([int(modes[0])] * 2 + [int(modes[1])] * 3)
    )
    custom = modes and any(modes)
    with attention.attention_step(cores, metadata, positions, flags):
        result = cores[0](q, k, v)
        assert cores[0].spans is cores[1].spans
        if custom:
            for start, end, bidi in [(0, 2, modes[0]), (2, 5, modes[1])]:
                for head in range(4):
                    qs = q[start:end].view(-1, 4, 3)[:, head]
                    ks = k[start:end].view(-1, 2, 3)[:, head // 2]
                    vs = v[start:end].view(-1, 2, 3)[:, head // 2]
                    logits = qs @ ks.T * 0.37
                    if not bidi:
                        logits.masked_fill_(
                            torch.ones_like(logits, dtype=torch.bool).triu(1),
                            -torch.inf,
                        )
                    expected = logits.softmax(dim=-1) @ vs
                    torch.testing.assert_close(
                        result[start:end].view(-1, 4, 3)[:, head], expected
                    )
            assert not result[-1].any()
            assert cores[0].core.calls == 0
        else:
            torch.testing.assert_close(result, q + 77)
            assert cores[0].core.calls == 1
    assert all(core.spans is None for core in cores)


def test_attention_step_cleans_all_layers_on_exception_and_profile():
    wrappers = [
        attention.LightningAttention(StockCore(name), 0.1) for name in ("one", "two")
    ]
    metadata = dict.fromkeys(["one", "two"], _attention_layer())
    with (
        pytest.raises(RuntimeError, match="Q/K/V shape"),
        attention.attention_step(
            wrappers,
            metadata,
            torch.tensor([0, 1, 0, 1, 2]),
            torch.tensor([1, 1, 0, 0, 0]),
        ),
    ):
        assert all(wrapper.spans is not None for wrapper in wrappers)
        wrappers[-1](torch.zeros(4, 12), torch.zeros(4, 6), torch.zeros(4, 6))
    assert all(wrapper.spans is None for wrapper in wrappers)
    with attention.attention_step(wrappers, None, None, None):
        assert all(wrapper.spans is None for wrapper in wrappers)


@pytest.mark.parametrize(
    "violation",
    [
        "microbatch",
        "missing-layer",
        "no-metadata",
        "inconsistent-layers",
        "float-offset",
        "first-offset",
        "last-offset",
        "padded-prompt",
        "causal-cache-offset",
        "too-many-positions",
        "transposed-mrope",
        "axis-cache-offset",
        "flag-shape",
        "flag-type",
        "flag-length",
        "mixed-flag",
        "nonbinary",
        "noncausal-core",
    ],
)
def test_prompt_spans_reject_invalid_worker_metadata(violation):
    layer = _attention_layer()
    metadata = dict.fromkeys(["a", "b"], layer)
    pos = torch.tensor([[0, 1, 0, 1, 2]] * 3)
    flags = torch.tensor([1, 1, 0, 0, 0])
    if violation == "microbatch":
        metadata = [metadata]
    elif violation == "no-metadata":
        metadata = None
    elif violation == "missing-layer":
        del metadata["b"]
    elif violation == "inconsistent-layers":
        metadata["b"] = _attention_layer((0, 1, 5), (1, 4))
    elif violation == "float-offset":
        layer.query_start_loc = layer.query_start_loc.float()
    elif violation == "first-offset":
        layer.query_start_loc[0] = 1
    elif violation == "last-offset":
        layer.query_start_loc[-1] = 4
    elif violation == "padded-prompt":
        metadata["a"] = _attention_layer((0, 2, 5, 5), (2, 3, 0))
    elif violation == "causal-cache-offset":
        layer.seq_lens[-1] = 4
    elif violation == "too-many-positions":
        layer.num_actual_tokens = 6
    elif violation == "transposed-mrope":
        pos = pos.T
    elif violation == "axis-cache-offset":
        pos[2, 2] = 1
    elif violation == "flag-shape":
        flags = flags.unsqueeze(0)
    elif violation == "flag-type":
        flags = flags.float()
    elif violation == "flag-length":
        flags = flags[:-1]
    elif violation == "mixed-flag":
        flags[-1] = 1
    elif violation == "nonbinary":
        flags[:2] = 2
    elif violation == "noncausal-core":
        layer.causal = False
        flags = None
    with pytest.raises(RuntimeError):
        attention.prompt_spans(metadata, ["a", "b"], pos, flags)


def test_last_pooling_handles_mixed_readout_options_and_rejects_partial_prefill():
    hidden = torch.arange(20).reshape(5, 4).bfloat16()
    raw = SimpleNamespace(task="embed", use_activation=False, dimensions=None)
    embedding = SimpleNamespace(task="embed", use_activation=True, dimensions=2)
    cursor = SimpleNamespace(
        is_partial_prefill=lambda: False, last_token_indices_gpu=torch.tensor([1, 4])
    )
    metadata = SimpleNamespace(
        get_pooling_cursor=lambda: cursor, pooling_params=[raw, embedding]
    )
    assert torch.equal(attention.complete_last_rows(hidden, metadata), hidden[[1, 4]])
    embedding.task = "classify"
    with pytest.raises(RuntimeError, match="embed pooling task"):
        attention.complete_last_rows(hidden, metadata)
    embedding.task = "embed"
    cursor.is_partial_prefill = lambda: True
    with pytest.raises(RuntimeError, match="partial prefill"):
        attention.complete_last_rows(hidden, metadata)


@pytest.mark.parametrize("dtype", [torch.bool, torch.int32])
def test_backend_per_row_causal_metadata(dtype):
    layer = _attention_layer()
    layer.causal = torch.ones(2, dtype=dtype)
    args = {"a": layer}, ["a"], torch.tensor([0, 1, 0, 1, 2]), None
    assert attention.prompt_spans(*args) is None
    layer.causal[1] = False
    with pytest.raises(RuntimeError, match="decoder-causal"):
        attention.prompt_spans(*args)
    if dtype == torch.int32:
        layer.causal[1] = 2
        with pytest.raises(RuntimeError, match="decoder-causal"):
            attention.prompt_spans(*args)


def test_vllm_mrv1_mixed_forward_and_raw_last_pooler(monkeypatch):
    _require_pinned_vllm()
    from vllm import forward_context
    from vllm.pooling_params import PoolingParams
    from vllm.v1.pool.metadata import PoolingMetadata, PoolingStates
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    from vllm_jev.model import VllmH2OLightningQwen35ForEmbedding

    modes = [
        PoolingParams(
            task="embed",
            use_activation=False,
            extra_kwargs={"compressed_token_type_ids": 0},
        ),
        PoolingParams(task="embed", use_activation=False),
    ]
    lens = torch.tensor([2, 3])
    runner = SimpleNamespace(
        device="cpu",
        is_pooling_model=True,
        optimistic_seq_lens_cpu=lens,
        input_batch=SimpleNamespace(num_reqs=2, get_pooling_params=lambda: modes),
    )
    kwargs = GPUModelRunner._init_model_kwargs(runner)
    assert kwargs["token_type_ids"].tolist() == [1, 1, 0, 0, 0]
    model_cls = VllmH2OLightningQwen35ForEmbedding
    worker = model_cls.__new__(model_cls)
    torch.nn.Module.__init__(worker)
    worker._lightning_cores = [attention.LightningAttention(StockCore("a"), 0.37)]
    packed_hidden = torch.arange(20).reshape(5, 4).bfloat16()
    metadata = {"a": _attention_layer()}
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: SimpleNamespace(attn_metadata=metadata),
    )

    def backbone(self, ids, positions, intermediate, embeds, **extra):
        assert not extra and ids is None and intermediate is None
        assert self._lightning_cores[0].spans == [(0, 2, True), (2, 5, False)]
        return embeds

    monkeypatch.setattr(model_cls.__bases__[0], "forward", backbone)
    hidden = worker.forward(
        None, torch.tensor([[0, 1, 0, 1, 2]] * 3), inputs_embeds=packed_hidden, **kwargs
    )
    assert worker._lightning_cores[0].spans is None
    config = SimpleNamespace(model_config=SimpleNamespace(head_dtype=torch.float32))
    pooler = worker._init_pooler(config)
    pooling = PoolingMetadata(
        prompt_lens=lens,
        prompt_token_ids=None,
        prompt_token_ids_cpu=None,
        pooling_params=modes,
        pooling_states=[PoolingStates(), PoolingStates()],
    )
    pooling.build_pooling_cursor(lens.numpy(), lens, device=torch.device("cpu"))
    result = pooler(hidden, pooling)
    assert result.dtype == torch.float32
    assert torch.equal(result, packed_hidden[[1, 4]].float())

    # An ordinary embedding shares the worker step with the raw System One row.
    # Exercise both a full-width normalized row and a truncated normalized row.
    modes[1].use_activation = True
    for dimensions in (None, 2):
        modes[1].dimensions = dimensions
        raw, embedding = pooler(hidden, pooling)
        assert raw.dtype == embedding.dtype == torch.float32
        assert torch.equal(raw, packed_hidden[1].float())
        expected = packed_hidden[4, :dimensions].float()
        torch.testing.assert_close(embedding, expected / expected.norm())
    pooling.build_pooling_cursor(
        torch.tensor([1, 3]).numpy(), torch.tensor([1, 3]), device=torch.device("cpu")
    )
    with pytest.raises(RuntimeError, match="partial prefill"):
        pooler(hidden, pooling)


@pytest.mark.parametrize(
    "bad",
    [
        "model-hash",
        "softcap",
        "dtype",
        "width",
        "nan",
        "row-hash",
        "id-dtype",
        "negative",
        "outside",
        "empty",
        "overlap",
        "order",
        "id-mismatch",
    ],
)
def test_row_contract_rejects_malformed_readout(tiny_release, tmp_path, bad):
    source, _ = tiny_release
    path = tmp_path / release.LABEL_ROWS
    original = source / release.LABEL_ROWS
    with safe_open(original, framework="pt") as file:
        metadata = dict(file.metadata())
    tensors = load_file(original)
    weights = tensors["W"].clone()
    ids = tensors["token_ids"].clone()
    groups = json.loads(metadata["groups"])
    if bad == "model-hash":
        metadata["model_sha256"] = exporter.FILES[release.WEIGHTS][1]
    elif bad == "softcap":
        metadata["softcap"] = "10"
    elif bad == "dtype":
        weights = weights.bfloat16()
    elif bad == "width":
        weights = weights[:, :-1].contiguous()
    elif bad == "nan":
        weights[0, 0] = float("nan")
    elif bad == "row-hash":
        weights[0, 0] += 1
    elif bad == "id-dtype":
        ids = ids.int()
    elif bad == "negative":
        groups[-1][1] = [-1]
        ids[-1] = -1
    elif bad == "outside":
        groups[-1][1] = [exporter.VOCAB_SIZE]
        ids[-1] = exporter.VOCAB_SIZE
    elif bad == "empty":
        groups[-1][1] = []
    elif bad == "overlap":
        ids[-1] = ids[0]
        groups[-1][1] = groups[0][1]
    elif bad == "order":
        groups.reverse()
    elif bad == "id-mismatch":
        ids[[0, 1]] = ids[[1, 0]]
    metadata["groups"] = json.dumps(groups)
    save_file({"W": weights, "token_ids": ids}, path, metadata=metadata)
    shutil.copyfile(source / exporter.SERVE_CONFIG, tmp_path / exporter.SERVE_CONFIG)
    with pytest.raises(ValueError):
        exporter.load_label_rows(tmp_path)


def test_indexed_offline_import_requires_canonical_files_and_safe_paths(
    tiny_release, tmp_path
):
    from vllm_jev.h2o_lightning_launch import selects_h2o

    src, ready = tiny_release
    source = shutil.copytree(src, tmp_path / "flat")
    for path in (source / "tokenizer").iterdir():
        path.rename(source / path.name)
    (source / "tokenizer").rmdir()
    with pytest.raises(
        ValueError,
        match="python -m vllm_jev.h2o_lightning_export --source RAW --output NEW",
    ):
        selects_h2o(str(source), "auto")
    # Root contains extra upstream code. It must never reach a loader or export.
    (source / "modeling_h2o.py").write_text(
        "raise AssertionError('source script executed')"
    )
    destination = tmp_path / "export"
    index = json.loads((ready / exporter.INDEX).read_text())
    index["weight_map"]["mtp.weight"] = "other.safetensors"
    _write_json(source / exporter.INDEX, index)
    with pytest.raises(ValueError, match="source index"):
        exporter.export_h2o_lightning(source, destination)
    shutil.copyfile(ready / exporter.INDEX, source / exporter.INDEX)
    (source / "vocab.json").unlink()
    (source / "vocab.json").symlink_to(src / "tokenizer/vocab.json")
    with pytest.raises(ValueError, match="source link"):
        exporter.export_h2o_lightning(source, destination)
    (source / "vocab.json").unlink()
    shutil.copyfile(src / "tokenizer/vocab.json", source / "vocab.json")
    assert not destination.exists()
    assert not list(tmp_path.glob(".h2o-*"))
    assert exporter.export_h2o_lightning(source, destination) == destination
    assert not (destination / "modeling_h2o.py").exists()
    assert selects_h2o(str(destination), release.PROTOCOL)


class PromptTokenizer:
    """Reversible IDs with indivisible ChatML and vision delimiters."""

    controls = {
        token: i
        for i, token in enumerate(
            (
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<|vision_start|>",
                "<|image_pad|>",
                "<|vision_end|>",
            ),
            1,
        )
    }
    all_special_tokens = list(controls)
    all_special_ids = list(controls.values())
    added_tokens_decoder = {}
    pieces = re.compile("(" + "|".join(map(re.escape, controls)) + ")")

    def convert_tokens_to_ids(self, token):
        return self.controls[token]

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        ids = []
        for piece in self.pieces.split(text):
            if piece in self.controls:
                ids.append(self.controls[piece])
            else:
                ids.extend(1000 + ord(c) for c in piece)
        return ids

    def decode(self, ids, *, clean_up_tokenization_spaces=False):
        by_id = {i: s for s, i in self.controls.items()}
        return "".join(by_id[i] if i in by_id else chr(i - 1000) for i in ids)

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, enable_thinking
    ):
        assert not tokenize and not enable_thinking and add_generation_prompt
        assert [m["role"] for m in messages] == ["system", "user"]
        return (
            "".join(
                f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages
            )
            + "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )


VISION_SLOT = "<|vision_start|><|image_pad|><|vision_end|>"


class GridProcessor:
    """16px patches and 2x2 merges, with fixture images already at resize targets."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.image_processor = SimpleNamespace(merge_size=2)
        self.calls = 0

    def __call__(self, *, images, text, return_tensors, images_kwargs, text_kwargs):
        self.calls += 1
        assert return_tensors == "pt"
        assert text == [VISION_SLOT * len(images)]
        assert images_kwargs == {
            "size": {"shortest_edge": 65536, "longest_edge": 1638400}
        }
        assert text_kwargs == {"add_special_tokens": False}
        grids = []
        ids = []
        for image in images:
            w, h = image.size
            assert image.mode == "RGB" and w % 32 == h % 32 == 0
            grids.append([1, h // 16, w // 16])
            ids.extend(
                self.tokenizer.encode(
                    "<|vision_start|>"
                    + "<|image_pad|>" * (w * h // 1024)
                    + "<|vision_end|>"
                )
            )
        return {"image_grid_thw": torch.tensor(grids), "input_ids": torch.tensor([ids])}


def prompt_compiler(context=6000):
    tokenizer = PromptTokenizer()
    processor = GridProcessor(tokenizer)
    config = {"prompt": {"system": "SYS", "max_state_tokens": 80, "prefill": "Answer:"}}
    labels = ["A", "B", "C", *(f"L{i}" for i in range(3, 255))]
    return H2OLightningCompiler(tokenizer, processor, config, labels, context)


def prompt_image(format="PNG", size=(256, 256), color="red"):
    stream = io.BytesIO()
    Image.new("RGB", size, color).save(stream, format=format)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def prompt_record(compiler, question):
    text = compiler.tokenizer.decode(question.engine_prompt["prompt_token_ids"])
    return text.split("record: ", 1)[1].split("\nquestion:", 1)[0]


def test_plain_prompt_ids_unicode_order_and_structured_instructions():
    compiler = prompt_compiler()
    state = {
        "État": ["你好", {"z": 1, "a": False}],
        "message": " https://example.invalid/a ",
    }
    questions = {
        "判断": {
            "instructions": {"维": ["é", 2]},
            "criteria": {"组": {"说明": "✓"}, "B": None},
        },
        "n": {"type": "noul", "instructions": "  \t"},
        "s": {"type": "score", "instructions": "  assess   ", "criteria": ["弱", "强"]},
    }
    compiled = compiler.compile(state, questions)
    assert [q.question_id for q in compiled] == list(questions)
    # Plain v1.4.2 layout. Keep these literal goldens independent of the renderer.
    prefix = (
        "<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\n"
        'record: {"État":["你好",{"z":1,"a":false}],'
        '"message":" https://example.invalid/a "}\n'
        "question: "
    )
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nAnswer:"
    bodies = [
        '{\n "\\u7ef4": [\n  "\\u00e9",\n  2\n ]\n}\noptions:\n'
        'A) 组: {"说明": "✓"}\nB) B: B',
        "Answer the question below.\noptions:\n"
        "A) true: the statement holds\nB) false: it does not",
        "assess   \noptions:\nA) 0: 弱\nB) 1: 强",
    ]
    for q, body in zip(compiled, bodies):
        expected = compiler.tokenizer.encode(prefix + body + suffix)
        assert q.engine_prompt == {"prompt_token_ids": expected}
        assert q.expanded_ids == expected and not q.has_images
    assert compiler.processor.calls == 0
    raw = " \n    unchanged 記録\t  \n"
    (q,) = compiler.compile(
        raw, {"q": {"type": "noul", "criteria": {"yes": "y", "no": "n"}}}
    )
    assert prompt_record(compiler, q) == raw
    assert q.descriptions == ("y", "n")


@pytest.mark.parametrize("kind", ["choice", "score"])
def test_prompt_option_limits(kind):
    compiler = prompt_compiler(context=20000)
    entries = [str(i) for i in range(256)]

    def compile_count(n):
        criteria = dict.fromkeys(entries[:n]) if kind == "choice" else entries[:n]
        return compiler.compile("x", {"q": {"type": kind, "criteria": criteria}})

    (q,) = compile_count(255)
    assert q.names == tuple(entries[:255])
    assert "L254) 254: 254" in compiler.tokenizer.decode(q.expanded_ids)
    for count in (0, 256):
        with pytest.raises(ValueError, match="255"):
            compile_count(count)


def test_selector_bm25_per_question_prefers_cjk_and_exact_identifier():
    compiler = prompt_compiler(context=545)
    rows = [f"unrelated section {i:03} words and filler." for i in range(120)]
    rows[27] = "这里报告北京暴雨预警持续到夜晚。"
    rows[94] = "Depot account AB-4317 was restored after the outage."
    state = {"文档": {"entries": rows}}
    questions = {
        "weather": {"instructions": "明天北京暴雨吗", "criteria": {"y": "", "n": ""}},
        "depot": {"instructions": "Find AB-4317", "criteria": {"y": "", "n": ""}},
    }
    first = compiler.compile(state, questions)
    records = [prompt_record(compiler, q) for q in first]
    assert rows[27] in records[0] and rows[94] not in records[0]
    assert rows[94] in records[1] and rows[27] not in records[1]
    assert all("文档.entries" in record and "[…]" in record for record in records)
    assert all(len(q.expanded_ids) <= 545 - 16 for q in first)
    assert [q.expanded_ids for q in first] == [
        q.expanded_ids for q in compiler.compile(state, questions)
    ]


def test_selector_indexes_newlines_once_per_source(monkeypatch):
    # Split the same long physical line into many units, including its terminator.
    width = 16_384
    source = "a" * width + "\n\nbc"
    other = ("x" + source)[1:]  # Equal content, distinct source in a structured record.

    def unit(src, start, end):
        return selector._Unit(src[start:end], "", src, start, end)

    first_line = [unit(source, i, i + 64) for i in range(0, width, 64)]
    first_line.append(unit(source, width, width + 1))
    units = first_line + [
        unit(source, width + 1, width + 2),  # Blank line.
        unit(source, width + 2, width + 3),  # Final, unterminated line.
        unit(other, 0, 64),
        unit(source, width + 3, width + 4),
        unit(source, width - 1, width + 2),  # Multiline spans get their own group.
        unit(source, width - 1, width + 2),
        selector._Unit("structured", ""),
    ]
    newline = Mock(wraps=selector._NEWLINE)
    monkeypatch.setattr(selector, "_NEWLINE", newline)
    parents = list(selector._line_parents(units))
    split = len(first_line)
    assert len(set(parents[:split])) == 1
    blank, last, distinct, again, multi1, multi2, structured = parents[split:]
    assert last == again
    assert len({parents[0], blank, last, distinct, multi1, multi2, structured}) == 7
    assert [id(call.args[0]) for call in newline.finditer.call_args_list] == [
        id(source),
        id(other),
    ]


def test_selector_no_match_uses_remaining_question_budget():
    questions = {"q": {"instructions": "penguin", "criteria": {"x": ""}}}
    (empty,) = prompt_compiler().compile("", questions)
    compiler = prompt_compiler(context=len(empty.expanded_ids) + 16 + 200)
    state = "HEAD*" * 40 + "UNRELATED " * 400 + "TAIL*" * 40
    (q,) = compiler.compile(state, questions)
    # The five-token marker overflows the first cut. Retrying with the fitter's
    # eight-token cushion leaves a 187-token cut, well above max_state_tokens=80.
    assert prompt_record(compiler, q) == state[:93] + "\n...\n" + state[-93:]


@pytest.mark.parametrize("with_image", [False, True])
@pytest.mark.parametrize("budget", [63, 64])
def test_selector_minimum_state_budget_uses_actual_grid(budget, with_image):
    images = [prompt_image()] if with_image else None
    questions = {"q": {"instructions": "needle", "criteria": {"x": ""}}}
    (empty,) = prompt_compiler().compile("", questions, images)
    compiler = prompt_compiler(context=len(empty.expanded_ids) + 16 + budget)
    state = "needle one\n\n" + "some filler material.\n\n" * 30 + "end"
    (q,) = compiler.compile(state, questions, images)
    assert bool(prompt_record(compiler, q)) == (budget == 64)
    assert len(q.expanded_ids) <= compiler.limit


def test_selector_retry_below_minimum_state_budget():
    questions = {"q": {"instructions": "penguin", "criteria": {"x": ""}}}
    (empty,) = prompt_compiler().compile("", questions)
    compiler = prompt_compiler(context=len(empty.expanded_ids) + 16 + 76)
    # The head/tail marker and retry cushion reduce the next budget to 63.
    (q,) = compiler.compile("unrelated " * 100, questions)
    assert q.expanded_ids == empty.expanded_ids


@pytest.mark.parametrize("kind", ["choice", "score"])
def test_trimming_preserves_output_names_legends_and_label_count(kind):
    compiler = prompt_compiler(context=260)
    descs = ("first" * 75, "last" * 75)
    names = ("name X " * 55, "name Y " * 55) if kind == "choice" else ("0", "1")
    criteria = dict(zip(names, descs)) if kind == "choice" else list(descs)
    question = {
        "q": {"type": kind, "instructions": "evaluate" * 80, "criteria": criteria}
    }
    original = copy.deepcopy(question)
    (q,) = compiler.compile("record" * 512, question)
    assert len(q.expanded_ids) <= 260 - 16
    assert q.names == names and q.descriptions == descs and question == original
    text = compiler.tokenizer.decode(q.expanded_ids)
    assert text.count("\nA) ") == text.count("\nB) ") == 1
    assert all(v not in text for v in descs)
    assert text.endswith("<think>\n\n</think>\n\nAnswer:")


def test_irreducible_grid_overflow_reserves_margin_exactly_once():
    images = [prompt_image()]
    questions = {"q": {"type": "choice", "criteria": {"x": ""}}}
    compiler = prompt_compiler()
    (q,) = compiler.compile("", questions, images)
    exact = len(q.expanded_ids)
    (q,) = prompt_compiler(context=exact + 16).compile("", questions, images)
    assert len(q.expanded_ids) == exact
    # 64 image pads plus fixed chat/label/suffix exceed this budget even
    # after removing every user-controlled character in the question.
    with pytest.raises(ValueError, match="minimum.*context"):
        prompt_compiler(context=100).compile("", questions, images)


@pytest.mark.parametrize("count", [1, 2, 4])
def test_image_order_individual_expansion_and_shared_processing(count):
    compiler = prompt_compiler()
    sizes = [(256, 256), (320, 256), (256, 384), (256, 512)][:count]
    images = [
        prompt_image("JPEG" if i % 2 else "PNG", size) for i, size in enumerate(sizes)
    ]
    questions = {"a": {"type": "noul"}, "b": {"type": "score", "criteria": ["yes"]}}
    compiled = compiler.compile("record", questions, images)
    for q in compiled:
        pictures = q.engine_prompt["multi_modal_data"]["image"]
        assert [im.size for im in pictures] == sizes
        assert pictures is compiled[0].engine_prompt["multi_modal_data"]["image"]
        assert q.has_images
        text = compiler.tokenizer.decode(q.engine_prompt["prompt_token_ids"])
        assert "<|im_start|>user\n" + VISION_SLOT * count + "record: record" in text
        assert text.count("<|image_pad|>") == count
        expanded_slots = "".join(
            "<|vision_start|>" + "<|image_pad|>" * (w * h // 1024) + "<|vision_end|>"
            for w, h in sizes
        )
        assert q.expanded_ids == compiler.tokenizer.encode(
            text.replace(VISION_SLOT * count, expanded_slots)
        )
        assert compiler.tokenizer.decode(q.expanded_ids).endswith("Answer:")
    assert compiler.processor.calls == 1


def test_assets_bind_before_embedded_images_longest_literal_first_use():
    compiler = prompt_compiler()
    sizes = [(256, 256), (320, 256), (256, 384), (256, 512)]
    top, longer, shorter, lifted = [prompt_image(size=s) for s in sizes]
    state = [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + lifted}},
        {"$img": "review $img.a + $img.a"},
    ]
    questions = {
        "q": {"criteria": {"$img": "$img.a"}, "instructions": "confirm $img"},
        "s": {"type": "score", "criteria": ["trace $img.a"]},
    }
    # Deliberately declare the shorter reference first and visit an embedded
    # image before both assets. Neither order determines the slot numbers.
    assets = {
        "$img": {"type": "image", "data_base64": shorter, "format": "png"},
        "$img.a": {"type": "image", "data_base64": longer},
    }
    originals = copy.deepcopy((state, questions, assets))
    for q in compiler.compile(state, questions, [top], assets):
        assert (
            prompt_record(compiler, q)
            == '["[image 4]",{"$img":"review [image 2] + [image 2]"}]'
        )
        pictures = q.engine_prompt["multi_modal_data"]["image"]
        assert [im.size for im in pictures] == sizes
        text = compiler.tokenizer.decode(q.expanded_ids)
        if q.kind == "choice":
            assert "question: confirm [image 3]\noptions:\nA) $img: [image 2]" in text
            assert q.names == ("$img",)
        else:
            assert q.descriptions == ("trace $img.a",)
            assert "A) 0: trace [image 2]" in text
    assert (state, questions, assets) == originals


@pytest.mark.parametrize("shape", ["raw", "uri", "input_image", "base64"])
def test_inline_state_image_forms(shape):
    compiler = prompt_compiler()
    raw = prompt_image("JPEG")
    uri = "data:image/jpeg;base64," + raw
    value = {
        "raw": raw,
        "uri": uri,
        "input_image": {"type": "input_image", "image_url": uri},
        "base64": {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": raw},
        },
    }[shape]
    (q,) = compiler.compile({"embedded": value}, {"q": {"type": "noul"}})
    assert prompt_record(compiler, q) == '{"embedded":"[image 1]"}'
    assert len(q.engine_prompt["multi_modal_data"]["image"]) == 1


@pytest.mark.parametrize("where", ["images", "state", "assets"])
@pytest.mark.parametrize(
    "locator",
    [
        "https://example.invalid/image.png",
        "file:///image.jpg",
        "/local/path.png",
        "../image.jpg",
        "ftp://example.invalid/a",
    ],
)
def test_image_positions_reject_locators_without_io(where, locator, monkeypatch):
    compiler = prompt_compiler()
    state, images, assets = "use ITEM", None, None
    if where == "images":
        images = [locator]
    elif where == "assets":
        assets = {"ITEM": {"type": "image", "data_base64": locator}}
    else:
        state = {"part": {"type": "image_url", "image_url": {"url": locator}}}

    def forbidden_io(*args, **kwargs):
        pytest.fail("image locator reached an external resource loader")

    monkeypatch.setattr(socket, "getaddrinfo", forbidden_io)
    monkeypatch.setattr(socket, "socket", forbidden_io)
    monkeypatch.setattr(builtins, "open", forbidden_io)
    monkeypatch.setattr(Image, "open", forbidden_io)
    with pytest.raises(ValueError):
        compiler.compile(state, {"q": {"type": "noul"}}, images, assets)
    assert compiler.processor.calls == 0


def test_fifth_image_rejected_before_decode_and_unused_assets_fail(monkeypatch):
    compiler = prompt_compiler()
    image = prompt_image()
    assets = {"ITEM": {"type": "image", "data_base64": image}}
    monkeypatch.setattr(
        h2o_lightning_media, "_decode", lambda item: pytest.fail("premature decode")
    )
    cases = [
        ("", [image] * 5, None, "four"),
        (["ITEM", image], [image] * 3, assets, "four"),
        ("unused", None, assets, "referenced"),
        ("", None, {"": assets["ITEM"]}, "nonempty"),
        (
            "ITEM",
            None,
            {"ITEM": {**assets["ITEM"], "url": "http://example.invalid"}},
            "assets",
        ),
    ]
    for state, images, assets, diagnostic in cases:
        with pytest.raises(ValueError, match=diagnostic):
            compiler.compile(state, {"q": {"type": "noul"}}, images, assets)
    assert not compiler.processor.calls


def test_corruption_mismatch_and_malformed_parts_fail_before_processor():
    compiler = prompt_compiler()
    raw = prompt_image()
    truncated = base64.b64encode(base64.b64decode(raw)[:-10]).decode()
    invalid_parts = [
        {"type": "video", "data": raw},
        {"type": "audio_url", "audio_url": {"url": "https://example.invalid/sample"}},
        {"type": "input_file", "file_id": "receipt"},
        {"type": "image_file", "image_file": {"file_id": "remote"}},
        {"type": "image", "format": "jpg", "data": raw},
        {"type": "image", "format": "jpeg", "media_type": "image/png", "data": raw},
        {"type": "image", "format": "jpeg", "data": "data:image/png;base64," + raw},
        {"type": "image", "data": truncated},
        {"type": "image", "data": raw + "$"},
        {"type": "image", "data": "data:image/svg+xml;base64,PHN2Zz4="},
        {"type": "image", "data": raw, "image_url": raw},
        {"type": "input_image", "part": "photo"},
        {"type": "image_url", "image_url": {}},
        {"type": "image", "data": prompt_image("GIF")},
    ]
    for part in invalid_parts:
        with pytest.raises(ValueError):
            compiler.compile({"part": part}, {"q": {"type": "noul"}})
    assert compiler.processor.calls == 0


def test_byte_dimensions_and_frame_limits_before_rgb_conversion(monkeypatch):
    compiler = prompt_compiler()
    assert h2o_lightning_media._MAX_FILE == 16 * 1024 * 1024
    assert h2o_lightning_media._MAX_BASE64 == 4 * ((16 * 1024 * 1024 + 2) // 3)
    # Scale down the byte limit while preserving the last base64 quartet.
    with monkeypatch.context() as limits:
        limits.setattr(h2o_lightning_media, "_MAX_FILE", 16)
        limits.setattr(h2o_lightning_media, "_MAX_BASE64", 24)
        with pytest.raises(ValueError, match="16 MiB"):
            compiler.compile(
                "", {"q": {"type": "noul"}}, [base64.b64encode(bytes(17)).decode()]
            )
        limits.setattr(
            base64, "b64decode", lambda *a, **k: pytest.fail("unbounded decode")
        )
        with pytest.raises(ValueError, match="16 MiB"):
            compiler.compile("", {"q": {"type": "noul"}}, ["A" * 28])
    apng = io.BytesIO()
    a, b = [Image.new("RGB", (32, 32), color) for color in ("red", "blue")]
    a.save(apng, format="PNG", save_all=True, append_images=[b])
    invalid = [
        base64.b64encode(apng.getvalue()).decode(),
        prompt_image(size=(1, 201)),
        prompt_image(size=(512, 512)),
    ]
    monkeypatch.setattr(h2o_lightning_media, "_MAX_SOURCE_PIXELS", 256 * 256)
    monkeypatch.setattr(
        Image.Image, "convert", lambda *a, **k: pytest.fail("unsafe conversion")
    )
    for image in invalid:
        with pytest.raises(ValueError, match="frames or dimensions"):
            compiler.compile("", {"q": {"type": "noul"}}, [image])
    assert compiler.processor.calls == 0


@pytest.mark.parametrize("with_image", [False, True])
@pytest.mark.parametrize(
    "location,control",
    [
        ("key", "<|im_start|>"),
        ("nested", "<|vision_start|>"),
        ("instructions", "</think>"),
        ("name", "<think>"),
        ("description", "<|image_pad|>"),
        ("asset", "<|im_end|>"),
    ],
)
def test_reserved_controls_rejected_across_user_inputs(location, control, with_image):
    compiler = prompt_compiler()
    raw = prompt_image()
    state, assets = "ok", None
    question = {"criteria": {"yes": "safe"}}
    if location == "key":
        state = [{control: "value"}]
    elif location == "nested":
        state = {"a": [{"b": control}]}
    elif location == "name":
        question["criteria"] = {control: "yes"}
    elif location == "instructions":
        question["instructions"] = {"details": [control]}
    elif location == "description":
        question["criteria"] = {"yes": {"details": [control]}}
    else:
        assets = {control: {"type": "image", "data_base64": raw}}
    with pytest.raises(ValueError, match="reserved"):
        compiler.compile(state, {"q": question}, [raw] if with_image else None, assets)
    assert not compiler.processor.calls


def test_rendered_content_checked_for_special_ids(monkeypatch):
    compiler = prompt_compiler()
    encode = compiler.tokenizer.encode

    def normalized(text, **kwargs):
        # A tokenizer can recognize a control only after two pieces are joined.
        return encode(text.replace("record: alias", "<|im_start|>"), **kwargs)

    monkeypatch.setattr(compiler.tokenizer, "encode", normalized)
    with pytest.raises(ValueError, match="reserved"):
        compiler.compile("alias", {"q": {"type": "noul"}})


def test_long_image_request_uses_actual_grid_when_worst_case_leaves_no_record():
    compiler = prompt_compiler(context=700)
    rows = [f"Trip checkpoint {i}: arrived on time." for i in range(100)]
    rows[41] = "Checkpoint AB-120 was cancelled due to snow."
    (q,) = compiler.compile(
        rows,
        {
            "q": {
                "instructions": "What happened at AB-120?",
                "criteria": {"go": "", "stop": ""},
            }
        },
        [prompt_image()],
    )
    assert rows[41] in prompt_record(compiler, q)
    assert len(q.expanded_ids) <= 700 - 16


def _identity(fn):
    return fn


@pytest.fixture
def h2o_endpoint(monkeypatch):
    """Run the actual router. Substitute only vLLM's server glue on CPU hosts."""
    try:
        importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        monkeypatch.setitem(
            sys.modules, "vllm", SimpleNamespace(PoolingParams=SimpleNamespace)
        )
        api_utils = SimpleNamespace(
            load_aware_call=_identity, with_cancellation=_identity
        )
        monkeypatch.setitem(
            sys.modules, "vllm.entrypoints.serve.utils.api_utils", api_utils
        )
        spec = importlib.util.spec_from_file_location(
            "vllm_jev.endpoint", Path(vllm_jev.__file__).with_name("endpoint.py")
        )
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        monkeypatch.setattr(vllm_jev, "endpoint", module, raising=False)
        spec.loader.exec_module(module)
    else:
        from vllm_jev import endpoint as module

    monkeypatch.setattr(module, "load_aware_call", _identity)
    monkeypatch.setattr(module, "with_cancellation", _identity)
    monkeypatch.delenv(ENVIRONMENT, raising=False)
    current_template.cache_clear()
    yield module
    current_template.cache_clear()


def _system_client(endpoint, **services):
    app = FastAPI()
    for name, service in services.items():
        setattr(app.state, name, service)
    endpoint.JevEndpointPlugin().attach_router(app)
    return TestClient(app)


def _request(**fields):
    return {"state": "Ticket 17", "questions": {"ok": {"type": "noul"}}, **fields}


class _PoolingEngine:
    def __init__(self):
        self.calls = []
        self.aborted = []
        self.drop_mode = False
        self.normalized = False

    async def encode(self, prompt, pooling_params, request_id):
        self.calls.append((request_id, pooling_params, prompt))
        assert pooling_params.task == "embed" and pooling_params.use_activation is False
        two_way = pooling_params.extra_kwargs == {"compressed_token_type_ids": 0}
        assert two_way or not pooling_params.extra_kwargs
        hidden = torch.zeros(2560)
        if self.normalized:
            hidden[0] = 1
        elif two_way or self.drop_mode:
            hidden[0] = 2
        yield SimpleNamespace(
            prompt_token_ids=prompt["prompt_token_ids"],
            finished=True,
            outputs=SimpleNamespace(data=hidden),
        )

    async def abort(self, request_id):
        self.aborted.append(request_id)


@pytest.fixture
def h2o_service(h2o_endpoint, tmp_path, monkeypatch):
    # Synthetic weights make the two-way label masses [3, 1, 1, ...];
    # the causal vector assigns equal mass to every option.
    compiler = prompt_compiler()
    tokenizer, processor = compiler.tokenizer, compiler.processor
    groups = [[i] for i in range(255)]
    rows = torch.zeros(255, 2560)
    rows[0, 0] = math.log(3) / 2
    temperatures = {"choice": 0.75, "noul": 0.8, "score": 0.65}
    anchors = []
    for _, questions in lightning._PROBES:
        case = {}
        for qid, q in questions.items():
            keys = list(q["criteria"])
            if q["type"] == "score":
                keys = [str(i) for i in range(len(keys))]
            case[qid] = {
                k: (3 if i == 0 else 1) / (len(keys) + 2) for i, k in enumerate(keys)
            }
        anchors.append(case)
    config = {
        **compiler.config,
        "labels": compiler.labels,
        "temperature": temperatures,
        "noul_floor": 0,
        "image": {"temperature": 1.0},
        "two_way": {
            "temperature": temperatures,
            "noul_floor": 0,
            "image_temperature": 1.0,
            "probe_reference": anchors,
            "probe_tolerance": 0.05,
        },
    }
    (tmp_path / "serve_config.json").write_text(json.dumps(config))
    monkeypatch.setattr(lightning, "load_label_rows", lambda _: (rows, groups))
    monkeypatch.setattr(lightning, "load_processor", lambda _: (tokenizer, processor))
    return lightning.H2OLightningService(
        _PoolingEngine(),
        tmp_path,
        ["primary", "alias"],
        max_model_len=4096,
        max_inflight=2,
    )


@pytest.mark.parametrize(
    "mode", ["BiDirectional", " two-way ", "TWOWAY", "two_way", None]
)
@pytest.mark.parametrize("nested", [False, True])
def test_bidirectional_aliases(mode, nested):
    selector = {"attention_mode": mode}
    body = _request(**({"kwargs": selector} if nested else selector))
    assert SystemOneRequest(**body).h2o_mode() == "bidirectional"
    assert SystemOneRequest(**_request()).h2o_mode() == "bidirectional"


@pytest.mark.parametrize("mode", [" Causal ", "one-way", "One_Way", "ONEWAY"])
@pytest.mark.parametrize("nested", [False, True])
def test_causal_aliases(mode, nested):
    selector = {"attention_mode": mode}
    body = _request(**({"kwargs": selector} if nested else selector))
    assert SystemOneRequest(**body).h2o_mode() == "causal"


@pytest.mark.parametrize(
    "fields,diagnostic",
    [
        (
            {"attention_mode": "two_way", "kwargs": {"attention_mode": "two-way"}},
            "conflicting",
        ),
        (
            {"attention_mode": "causal", "kwargs": {"attention_mode": "bidirectional"}},
            "conflicting",
        ),
        ({"kwargs": {"attention_mode": []}}, "attention_mode"),
        ({"attention_mode": "unknown"}, "attention_mode"),
        ({"kwargs": None}, "kwargs"),
        ({"kwargs": "causal"}, "kwargs"),
        ({"kwargs": {"temperature": 1}}, "kwargs"),
        ({"videos": ["unused"]}, "videos"),
        ({"media": [{"type": "image"}]}, "supported only by JevAny"),
        ({"cache_salt": "namespace"}, "cache_salt"),
    ],
)
def test_h2o_extension_errors_precede_dispatch(h2o_endpoint, fields, diagnostic):
    service = SimpleNamespace(systemone=AsyncMock())
    client = _system_client(h2o_endpoint, vllm_h2o_lightning_service=service)
    result = client.post("/v1/systemone", json=_request(**fields))
    assert result.status_code == 422
    assert diagnostic in str(result.json()["detail"])
    service.systemone.assert_not_awaited()


@pytest.mark.parametrize(
    "bad,diagnostic",
    [
        ({"type": "box"}, "constrained generation"),
        ({"type": []}, "type"),
        ({"type": {}}, "type"),
        ({"type": None}, "type"),
        ({"type": "choice", "criteria": {}}, "criteria"),
        ({"type": "score", "criteria": {"a": "b"}}, "criteria"),
        ({"type": "noul", "threshold": 1.1}, "threshold"),
    ],
)
def test_invalid_question_prevents_entire_batch(
    h2o_endpoint, h2o_service, bad, diagnostic
):
    client = _system_client(h2o_endpoint, vllm_h2o_lightning_service=h2o_service)
    reply = client.post(
        "/v1/systemone",
        json=_request(questions={"valid": {"type": "noul"}, "bad": bad}),
    )
    assert reply.status_code == 422 and diagnostic in reply.json()["detail"]
    assert not h2o_service.engine.calls


def test_minimum_prompt_overflow_returns_422(h2o_endpoint, h2o_service):
    h2o_service.compiler.limit = 3
    client = _system_client(h2o_endpoint, vllm_h2o_lightning_service=h2o_service)
    reply = client.post("/v1/systemone", json=_request(images=[prompt_image()]))
    assert reply.status_code == 422 and "minimum" in reply.json()["detail"]
    assert not h2o_service.engine.calls


def test_route_question_and_state_boundaries(h2o_endpoint, h2o_service):
    client = _system_client(h2o_endpoint, vllm_h2o_lightning_service=h2o_service)
    questions = {str(i): {"type": "noul"} for i in range(64)}
    for invalid in (
        {"state": 5},
        {"state": None},
        {"state": {"nested": "<|im_end|>"}},
        {"questions": {}},
        {"questions": {" ": {"type": "noul"}}},
        {"questions": {**questions, "extra": {"type": "noul"}}},
        {"questions": {"q": []}},
    ):
        assert client.post("/v1/systemone", json=_request(**invalid)).status_code == 422
    assert not h2o_service.engine.calls
    reply = client.post(
        "/v1/systemone", json=_request(questions=questions, attention_mode="causal")
    )
    assert reply.status_code == 200 and list(reply.json()["answers"]) == list(questions)


@pytest.mark.parametrize("model", [None, "vllm-jev", "primary", "alias", "foreign"])
def test_h2o_model_selection_and_native_envelope(h2o_endpoint, h2o_service, model):
    client = _system_client(h2o_endpoint, vllm_h2o_lightning_service=h2o_service)
    selector = {"attention_mode": "one_way"}
    fields = {"model": model} if model is not None else {}
    questions = {
        "second": {"type": "noul", "threshold": 0.5, "noul_threshold": 0.8},
        "first": {"type": "score", "criteria": ["bad", "ok", "good"]},
        "tie": {"criteria": {"Z": "last", "A": "first"}},
    }
    body = _request(
        **fields, **selector, kwargs=selector, questions=questions, videos=[], media=[]
    )
    reply = client.post("/v1/systemone", json=body)
    if model == "foreign":
        assert reply.status_code == 422 and "model" in reply.json()["detail"]
        assert not h2o_service.engine.calls
        return
    assert reply.status_code == 200, reply.text
    result = reply.json()
    assert result["model"] == "primary" and result["attention_mode"] == "causal"
    answers = result["answers"]
    assert list(answers) == list(questions)
    assert answers["second"] == {
        "type": "noul",
        "noul": 0.5,
        "threshold": 0.5,
        "decision": True,
    }
    assert answers["first"] == {
        "type": "score",
        "score": 1.0,
        "legend": {"0": "bad", "1": "ok", "2": "good"},
        "confidence": pytest.approx(1 / 3),
        "probabilities": dict.fromkeys(("0", "1", "2"), pytest.approx(1 / 3)),
    }
    assert answers["tie"] == {
        "type": "choice",
        "choice": "Z",
        "probabilities": {"Z": 0.5, "A": 0.5},
        "confidence": 0,
    }
    calls = h2o_service.engine.calls
    assert len({i for i, _, _ in calls}) == len(questions)
    assert result["usage"] == {
        "input_tokens": sum(len(p["prompt_token_ids"]) for _, _, p in calls),
        "output_tokens": 0,
    }
    assert result["metadata"]["inference_seconds"] >= 0


@pytest.mark.parametrize(
    "backend,fields",
    [
        ("vllm_clef_service", {"images": ["inline"], "videos": ["clip"]}),
        (
            "vllm_jevany_pointer_service",
            {"media": [{"type": "image", "uri": "inline"}]},
        ),
        (
            "vllm_valen_decision_service",
            {"state": [{"type": "image", "data": "inline"}]},
        ),
        ("vllm_decision_service", {"images": None, "videos": []}),
    ],
)
def test_legacy_routes_preserve_media_and_reject_explicit_extensions(
    h2o_endpoint, backend, fields
):
    service = SimpleNamespace(systemone=AsyncMock(return_value={"answers": {}}))
    client = _system_client(h2o_endpoint, **{backend: service})
    assert client.post("/v1/systemone", json=_request(**fields)).status_code == 200
    received = service.systemone.await_args.args[0]
    for key, value in fields.items():
        assert getattr(received, key) == value
    for extension in ({"kwargs": {}}, {"assets": None}, {"attention_mode": None}):
        response = client.post("/v1/systemone", json=_request(**fields, **extension))
        assert response.status_code == 422
        assert "supported only by H2O-Lightning" in response.json()["detail"]
    assert service.systemone.await_count == 1


def test_legacy_media_diagnostics_and_unavailable_routes(h2o_endpoint):
    client = _system_client(h2o_endpoint)
    for field, message in [
        ("videos", "top-level images and videos"),
        ("images", "top-level images and videos"),
        ("media", "supported only by JevAny"),
    ]:
        reply = client.post("/v1/systemone", json=_request(**{field: ["unused"]}))
        assert reply.status_code == 422 and message in reply.json()["detail"]
    choices = {"state": "s", "question": "q", "options": ["a", "b"]}
    for path, body in [
        ("/v1/systemone", _request()),
        ("/plugins/vllm-jev/choice", choices),
        ("/plugins/vllm-jev/batch", {"requests": [choices]}),
    ]:
        assert client.post(path, json=body).status_code == 503


def test_windows_route_distinguishes_absent_and_explicit_extensions():
    from vllm_jev.windows_server import create_app

    app = create_app("win", "test", backend="cpu", load=lambda: None, prepare=_identity)
    service = SimpleNamespace(systemone=AsyncMock(return_value={"answers": {}}))
    app.state.cpu_service = service
    client = TestClient(app)
    for field, value in [("attention_mode", None), ("assets", {}), ("kwargs", {})]:
        reply = client.post("/v1/systemone", json=_request(**{field: value}))
        assert reply.status_code == 422 and field in reply.json()["detail"]
    service.systemone.assert_not_awaited()
    assert (
        client.post("/v1/systemone", json=_request(images=[], videos=None)).status_code
        == 200
    )
    service.systemone.assert_awaited_once()


def _require_pinned_vllm():
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        pytest.skip("requires installed vllm-jev CUDA extra")
    if version.split("+")[0] != "0.29.0":
        pytest.skip("requires stock vLLM 0.29.0")


def test_real_vllm_embed_only_plugin_discovery(monkeypatch):
    _require_pinned_vllm()
    from vllm.plugins.endpoint_plugins.interface import attach_endpoint_plugins

    monkeypatch.setenv("VLLM_PLUGINS", "vllm_jev_endpoint")
    for task in ("embed", "classify", "token_embed", "generate"):
        app = FastAPI()
        attach_endpoint_plugins(app, (task,))
        paths = [route.path for route in app.routes]
        assert ("/v1/systemone" in paths) == (task != "generate")


def test_endpoint_initializes_only_for_verified_h2o(
    h2o_endpoint, tmp_path, monkeypatch
):
    from vllm_jev import h2o_lightning_export as exporter
    from vllm_jev import h2o_lightning_runtime as runtime

    constructor = Mock()
    verify = Mock()
    tokenizer_check = Mock()
    config_check = Mock()
    monkeypatch.setattr(lightning, "H2OLightningService", constructor)
    monkeypatch.setattr(exporter, "verify_h2o_lightning", verify)
    monkeypatch.setattr(exporter, "verify_tokenizer", tokenizer_check)
    monkeypatch.setattr(runtime, "validate_runtime", config_check)
    monkeypatch.setenv("VLLM_JEV_MAX_INFLIGHT", "7")
    engine = SimpleNamespace(
        get_tokenizer=Mock(),
        vllm_config=object(),
        model_config=SimpleNamespace(max_model_len=40960),
    )
    state, args = (
        SimpleNamespace(),
        SimpleNamespace(model=str(tmp_path), served_model_name=["named"]),
    )
    init = h2o_endpoint.JevEndpointPlugin().init_state
    asyncio.run(init(engine, state, args))
    assert state.vllm_h2o_lightning_service is None
    (tmp_path / release.MANIFEST).touch()
    asyncio.run(init(None, state, args))
    verify.assert_not_called()
    verify.side_effect = ValueError("bad export")
    with pytest.raises(ValueError, match="bad export"):
        asyncio.run(init(engine, state, args))
    constructor.assert_not_called()
    verify.side_effect = None
    asyncio.run(init(engine, state, args))
    config_check.assert_called_with(engine.vllm_config)
    verify.assert_called_with(tmp_path, full=True)
    tokenizer_check.assert_called_once_with(tmp_path, engine.get_tokenizer.return_value)
    constructor.assert_called_once_with(engine, tmp_path, ["named"], 40960, 7)
    assert state.vllm_h2o_lightning_service is constructor.return_value


def test_readiness_checks_all_six_questions_once_for_simultaneous_requests(h2o_service):
    async def run():
        payload = SystemOneRequest(**_request())
        first, second = await asyncio.gather(
            *(h2o_service.systemone(payload) for _ in range(2))
        )
        return first, second

    a, b = asyncio.run(run())
    calls = h2o_service.engine.calls
    assert len(calls) == 6 * 2 + 2
    assert sum(bool(p.extra_kwargs) for _, p, _ in calls) == 8
    assert len({r for r, _, _ in calls}) == len(calls)
    assert a["answers"] == b["answers"]
    assert a["answers"]["ok"]["noul"] == pytest.approx(
        3 ** (1 / 0.8) / (1 + 3 ** (1 / 0.8))
    )
    assert a["attention_mode"] == "bidirectional"


@pytest.mark.parametrize("fault", ["drop_flag", "normalize", "anchor", "missing"])
def test_failed_real_readiness_probe_stays_unavailable(
    h2o_service, h2o_endpoint, fault
):
    if fault == "drop_flag":
        # Every request goes through the same mode, including the six anchors.
        h2o_service.engine.drop_mode = True
    elif fault == "normalize":
        h2o_service.engine.normalized = True
    else:
        anchors = h2o_service.config["two_way"]["probe_reference"]
        if fault == "anchor":
            anchors[2]["tone"]["0"] = 0.0
        else:
            del anchors[2]["issue"]

    client = _system_client(h2o_endpoint, vllm_h2o_lightning_service=h2o_service)
    response = client.post("/v1/systemone", json=_request())
    assert response.status_code == 503 and "readiness" in response.json()["detail"]
    if fault == "drop_flag":
        assert "mode separation 0.00000" in response.json()["detail"]
    count = len(h2o_service.engine.calls)
    assert (
        client.post("/v1/systemone", json=_request(attention_mode="causal")).status_code
        == 503
    )
    assert not h2o_service.ready and len(h2o_service.engine.calls) == count


def test_readout_groups_restricted_tokens_and_clamps_log_probabilities():
    # Asked label A has alternatives with masses 2 and 5. B has mass 3.
    # The huge unasked logit exposes normalization over the wrong token set.
    rows = torch.tensor(
        [[math.log(2)], [math.log(5)], [math.log(3)], [1000]], dtype=torch.float64
    )
    h = torch.ones(1, dtype=torch.float32)
    p = lightning._probabilities(rows, [2, 1, 1], h, 2, 0.5)
    assert p == pytest.approx([49 / 58, 9 / 58])
    extremes = torch.tensor([[1000], [-1000]], dtype=torch.float64)
    tiny = lightning._probabilities(extremes, [1, 1], h, 2, 2.0)[1]
    assert tiny == pytest.approx(1e-6 / (1 + 1e-6), rel=1e-10)


@pytest.mark.parametrize(
    "p,threshold,expected,decision",
    [
        (0.5, 0.8, 0.8, True),
        (0.49, 0.21, 0.2, False),
        (0.99, None, 0.99, None),
        (0.02, None, 0.02, None),
    ],
)
def test_sided_noul_floor_and_threshold(p, threshold, expected, decision):
    question = SimpleNamespace(
        kind="noul", names=("true", "false"), threshold=threshold
    )
    answer = lightning._answer(question, [p, 1 - p], floor=0.8)
    assert answer["noul"] == pytest.approx(expected)
    if threshold is None:
        assert answer.keys() == {"type", "noul"}
    else:
        assert answer["threshold"] == threshold and answer["decision"] is decision


@pytest.mark.parametrize("mode", ["causal", "bidirectional"])
@pytest.mark.parametrize("has_image", [False, True])
def test_service_selects_mode_type_and_image_calibration(h2o_service, mode, has_image):
    service = h2o_service
    service.ready = True
    # Distinct synthetic profile temperatures expose a cross-mode mixup.
    service.config["two_way"]["temperature"] = {
        "choice": 1.5,
        "score": 0.6,
        "noul": 0.5,
    }
    service.config["two_way"]["image_temperature"] = 1.25
    service.config["image"]["temperature"] = 2.0
    service.config["two_way"]["noul_floor"] = 0.99
    service.engine.drop_mode = True
    questions = {
        "c": {"criteria": {"one": "1", "two": "2"}},
        "s": {"type": "score", "criteria": ["low", "high"]},
        "n": {"type": "noul", "noul_threshold": 0.98},
        "only": {"criteria": {"single": ""}},
    }
    images = [prompt_image()] if has_image else []
    request = SystemOneRequest(
        **_request(questions=questions, images=images, attention_mode=mode)
    )
    original = service.engine.encode

    async def encode(prompt, pooling_params, request_id):
        async for result in original(prompt, pooling_params, request_id):
            if has_image:
                # 256x256 -> 8x8 merged patches. The engine sees one collapsed slot.
                pad = service.compiler.pad
                assert prompt["prompt_token_ids"].count(pad) == 1
                result.prompt_token_ids = [
                    piece
                    for token in prompt["prompt_token_ids"]
                    for piece in ([token] * (64 if token == pad else 1))
                ]
            yield result

    service.engine.encode = encode
    result = asyncio.run(service.systemone(request))
    answers = result["answers"]
    ts = (
        {"choice": 0.75, "score": 0.65, "noul": 0.8}
        if mode == "causal"
        else {"choice": 1.5, "score": 0.6, "noul": 0.5}
    )
    if has_image:
        ts = dict.fromkeys(ts, 2 if mode == "causal" else 1.25)
    expected = {k: 1 / (1 + 3 ** (-1 / t)) for k, t in ts.items()}
    p = expected["choice"]
    assert answers["c"]["probabilities"] == pytest.approx({"one": p, "two": 1 - p})
    assert answers["c"]["confidence"] == pytest.approx(2 * p - 1)
    assert answers["only"]["confidence"] == 1.0
    assert answers["s"]["score"] == pytest.approx(1 - expected["score"])
    assert answers["s"]["confidence"] == pytest.approx(expected["score"])
    assert answers["n"]["noul"] == pytest.approx(
        expected["noul"] if mode == "causal" else 0.99
    )
    assert answers["n"]["threshold"] == 0.98
    assert answers["n"]["decision"] is (mode == "bidirectional")
    assert result["usage"]["input_tokens"] == sum(
        len(p["prompt_token_ids"]) + (63 if has_image else 0)
        for _, _, p in service.engine.calls
    )


@pytest.mark.parametrize(
    "fault", ["no_result", "unfinished", "ids", "nan", "bf16", "tokenwise", "width"]
)
def test_engine_outputs_require_verified_ids_and_finite_fp32_last(h2o_service, fault):
    service = h2o_service
    original = service.engine.encode
    seen = []

    async def invalid(prompt, pooling_params, request_id):
        seen.append(request_id)
        if fault == "no_result":
            return
        async for out in original(prompt, pooling_params, request_id):
            if fault == "unfinished":
                out.finished = False
            elif fault == "ids":
                out.prompt_token_ids = [42]
            elif fault == "nan":
                out.outputs.data[0] = float("nan")
            elif fault == "bf16":
                out.outputs.data = out.outputs.data.bfloat16()
            elif fault == "tokenwise":
                out.outputs.data = out.outputs.data[None, :]
            else:
                out.outputs.data = out.outputs.data[:-1]
            yield out

    service.engine.encode = invalid
    payload = SystemOneRequest(**_request(attention_mode="causal"))

    async def run():
        with pytest.raises(RuntimeError, match="embedding|prompt IDs|FP32"):
            await service.systemone(payload)
        assert seen == service.engine.aborted and len(seen) == 1
        service.engine.encode = original
        assert (await service.systemone(payload))["answers"]["ok"]["noul"] == 0.5

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["sibling", "client"])
def test_inflight_engine_work_is_aborted_and_drained_before_reuse(h2o_service, failure):
    service = h2o_service
    payload = SystemOneRequest(
        **_request(
            attention_mode="causal",
            questions={str(i): {"type": "noul"} for i in range(4)},
        )
    )
    original = service.engine.encode

    async def run():
        active = set()
        admitted = []
        full, trigger, cleanup, release_cleanup = (asyncio.Event() for _ in range(4))

        async def pending(prompt, pooling_params, request_id):
            active.add(request_id)
            admitted.append(request_id)
            if len(active) == 2:
                full.set()
            try:
                if request_id == admitted[0] and failure == "sibling":
                    await trigger.wait()
                    raise ValueError("engine error")
                await asyncio.Future()
                yield None
            finally:
                active.remove(request_id)

        async def abort(request_id):
            service.engine.aborted.append(request_id)
            cleanup.set()
            await release_cleanup.wait()

        service.engine.encode, service.engine.abort = pending, abort
        request = asyncio.create_task(service.systemone(payload))
        await asyncio.wait_for(full.wait(), 3)
        assert len(admitted) == 2
        if failure == "client":
            request.cancel()
        else:
            trigger.set()
        await asyncio.wait_for(cleanup.wait(), 3)
        assert not request.done()
        release_cleanup.set()
        with pytest.raises(
            asyncio.CancelledError if failure == "client" else RuntimeError
        ):
            await asyncio.wait_for(request, 3)
        assert not active and sorted(service.engine.aborted) == sorted(admitted)
        assert len(set(admitted)) == len(admitted)
        service.engine.encode = original
        assert (
            len((await asyncio.wait_for(service.systemone(payload), 3))["answers"]) == 4
        )

    asyncio.run(run())


@pytest.mark.parametrize("phase", ["compile", "readout"])
def test_cancelled_cpu_work_keeps_admission_and_lock(h2o_service, monkeypatch, phase):
    service = h2o_service
    service.requests = asyncio.Semaphore(1)
    entered = threading.Event()
    release_worker = threading.Event()
    target, method = (
        (service.compiler, "compile")
        if phase == "compile"
        else (lightning, "_probabilities")
    )
    original = getattr(target, method)

    def delayed(*args):
        entered.set()
        assert release_worker.wait(5)
        return original(*args)

    monkeypatch.setattr(target, method, delayed)
    payload = SystemOneRequest(**_request(attention_mode="causal"))

    async def run():
        request = asyncio.create_task(service.systemone(payload))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            request.cancel()
            next_request = asyncio.create_task(service.systemone(payload))
            await asyncio.sleep(0)
            lock = (
                service.processor_lock if phase == "compile" else service.readout_lock
            )
            assert lock.locked() and service.requests.locked()
            assert not request.done() and not next_request.done()
            assert len(service.engine.calls) == (phase == "readout")
        finally:
            release_worker.set()
        with pytest.raises(asyncio.CancelledError):
            await request
        assert "ok" in (await asyncio.wait_for(next_request, 3))["answers"]

    asyncio.run(run())


@pytest.fixture
def captured_h2o_launch(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: True)
    for key in (
        ENVIRONMENT,
        "VLLM_JEV_RADIXFLOW_POLICY",
        "VLLM_JEV_BACKEND",
        "VLLM_JEV_ONLINE_PREFIX_CACHE",
    ):
        monkeypatch.delenv(key, raising=False)
    current_template.cache_clear()
    prepare, execute = Mock(), Mock()
    monkeypatch.setattr(cli.subprocess, "run", prepare)
    monkeypatch.setattr(cli.os, "execvpe", execute)

    def serve(model, *args):
        monkeypatch.setattr(sys, "argv", ["vllm-jev", "serve", str(model), *args])
        cli.main()

    yield serve, prepare, execute
    current_template.cache_clear()


@pytest.mark.parametrize("local,backend", [(False, None), (True, "TRITON_ATTN")])
def test_cli_runs_native_preparation_and_pins_mrv1(
    captured_h2o_launch, tmp_path, monkeypatch, local, backend
):
    serve, prepare, execute = captured_h2o_launch
    monkeypatch.setenv("VLLM_PLUGINS", "another_plugin")
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")
    if local:
        checkpoint = tmp_path / "export"
        checkpoint.mkdir()
        (checkpoint / release.MANIFEST).touch()
        model = checkpoint
    else:
        model = release.MODEL_ID
        checkpoint = tmp_path / "checkpoint" / model
    extra = ["--attention_backend=" + backend] if backend else []
    serve(
        model,
        "--workspace",
        str(tmp_path),
        "--protocol",
        release.PROTOCOL if local else "auto",
        "--port",
        "8112",
        "--host",
        "0.0.0.0",
        "--served-model-name",
        "a",
        "b",
        "--max-model-len=20480",
        *extra,
    )
    cmd = prepare.call_args.args[0]
    assert cmd == [
        sys.executable,
        "-m",
        "vllm_jev.native_models",
        str(model),
        "--workspace",
        str(tmp_path),
        "--protocol",
        release.PROTOCOL,
    ]
    assert prepare.call_args.kwargs["check"] is True
    executable, command, env = execute.call_args.args
    assert (
        env["VLLM_USE_V2_MODEL_RUNNER"]
        == prepare.call_args.kwargs["env"]["VLLM_USE_V2_MODEL_RUNNER"]
        == "0"
    )
    assert set(env["VLLM_PLUGINS"].split(",")) >= {
        "vllm_jev_endpoint",
        "vllm_jev_model",
    }
    assert command[:5] == [
        executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        str(checkpoint),
    ]
    assert command[-3:] == ["--served-model-name", "a", "b"]
    for key, value in {
        "--port": "8112",
        "--host": "0.0.0.0",
        "--attention-backend": backend or "FLASH_ATTN",
        "--tokenizer": str(checkpoint / "tokenizer"),
        "--max-model-len": "20480",
        "--max-num-batched-tokens": "20480",
        "--max-num-scheduled-tokens": "20480",
        "--runner": "pooling",
        "--convert": "none",
        "--dtype": "bfloat16",
        "--gdn-prefill-backend": "triton",
    }.items():
        assert command.count(key) == 1 and command[command.index(key) + 1] == value
    assert {
        "--enforce-eager",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--disable-chunked-mm-input",
        "--no-enable-chunked-prefill",
    } <= set(command)
    for key, value in {
        "--pooler-config": {
            "task": "embed",
            "seq_pooling_type": "LAST",
            "use_activation": False,
        },
        "--mm-processor-kwargs": {
            "size": {"shortest_edge": 65536, "longest_edge": 1638400}
        },
        "--limit-mm-per-prompt": {"image": 4, "video": 0},
    }.items():
        assert json.loads(command[command.index(key) + 1]) == value


@pytest.mark.parametrize(
    "flags",
    [
        ["--config=server.yaml"],
        ["--hf_overrides.architectures", "evil"],
        ["--hf-overrides={}"],
        ["--trust-remote-code"],
        ["--tokenizer=elsewhere"],
        ["--dtype", "float16"],
        ["--pooler-config.use_activation=true"],
        ["--convert", "embed"],
        ["--async-scheduling"],
        ["--enable-chunked-prefill"],
        ["--enable_prefix_caching"],
        ["--long-prefill-token-threshold=1"],
        ["--max-num-batched-tokens", "40959"],
        ["--max-num-scheduled-tokens", "40959"],
        ["--max-num-seqs", "7"],
        ["--enable-dbo"],
        ["--kv-transfer-config={}"],
        ["--attention-backend=FLASHINFER"],
        ["--gdn-prefill-backend=flashinfer"],
        ["--mm-processor-kwargs.size.longest-edge=8192"],
        ["--limit-mm-per-prompt.video=1"],
        ["--radixflow"],
        ["--protocol", "valen_decision_v1"],
        ["--decision-template", "instructions-first"],
    ],
)
def test_cli_forbidden_overrides_fail_before_preparation(captured_h2o_launch, flags):
    serve, prepare, execute = captured_h2o_launch
    with pytest.raises(SystemExit) as error:
        serve(release.MODEL_ID, *flags)
    assert error.value.code == 2
    prepare.assert_not_called()
    execute.assert_not_called()


def test_cli_minimum_probe_context_reserves_a_full_image(captured_h2o_launch):
    serve, prepare, execute = captured_h2o_launch
    # The longest two unmodified v1.4.2 probes are 110 tokens, plus 16 spare.
    serve(release.MODEL_ID, "--max-model-len=126")
    prepare.assert_called_once()
    command = execute.call_args.args[1]
    assert command[command.index("--max-num-batched-tokens") + 1] == "1600"
    assert command[command.index("--max-num-scheduled-tokens") + 1] == "1600"


@pytest.mark.parametrize("context,batch", [(125, 1600), (1024, 1599)])
def test_cli_short_budgets_fail_before_preparation(captured_h2o_launch, context, batch):
    serve, prepare, execute = captured_h2o_launch
    with pytest.raises(SystemExit) as error:
        serve(
            release.MODEL_ID,
            f"--max-model-len={context}",
            f"--max-num-batched-tokens={batch}",
        )
    assert error.value.code == 2
    prepare.assert_not_called()
    execute.assert_not_called()


@pytest.mark.parametrize(
    "condition",
    [
        "mac",
        "windows",
        "ascend",
        "no_cuda",
        "no_bf16",
        "online_cache",
        "radix_env",
        "template_env",
    ],
)
def test_cli_rejects_incompatible_environment(
    captured_h2o_launch, condition, monkeypatch
):
    serve, prepare, execute = captured_h2o_launch
    if condition in ("mac", "windows"):
        monkeypatch.setattr(
            sys, "platform", "darwin" if condition == "mac" else "win32"
        )
    elif condition == "ascend":
        monkeypatch.setenv("VLLM_JEV_BACKEND", "ascend")
    elif condition == "no_cuda":
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    elif condition == "no_bf16":
        monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda **kwargs: False)
    elif condition == "online_cache":
        monkeypatch.setenv("VLLM_JEV_ONLINE_PREFIX_CACHE", "1")
    elif condition == "radix_env":
        monkeypatch.setenv("VLLM_JEV_RADIXFLOW_POLICY", "radixflow")
    else:
        monkeypatch.setenv(ENVIRONMENT, '{"layout":"instructions-first"}')
    with pytest.raises(SystemExit) as error:
        serve(release.MODEL_ID)
    assert error.value.code == 2
    prepare.assert_not_called()
    execute.assert_not_called()


def test_cli_raw_directory_and_mismatched_protocol(
    captured_h2o_launch, tmp_path, capsys
):
    serve, prepare, execute = captured_h2o_launch
    (tmp_path / "serve_config.json").touch()
    (tmp_path / "label_rows.lightning").touch()
    with pytest.raises(SystemExit):
        serve(tmp_path)
    assert (
        "python -m vllm_jev.h2o_lightning_export --source RAW --output NEW"
        in capsys.readouterr().err
    )
    with pytest.raises(SystemExit):
        serve("other/model", "--protocol", release.PROTOCOL)
    (tmp_path / release.MANIFEST).touch()
    (tmp_path / "decision_manifest.json").touch()
    with pytest.raises(SystemExit):
        serve(tmp_path)
    assert "conflicting" in capsys.readouterr().err
    prepare.assert_not_called()
    execute.assert_not_called()


def test_resolved_engine_profile_guards(tmp_path, monkeypatch):
    from vllm_jev.h2o_lightning_runtime import H2O_IMAGE_SIZE, validate_runtime

    monkeypatch.setattr(torch.version, "cuda", "test")
    monkeypatch.delenv("VLLM_JEV_ONLINE_PREFIX_CACHE", raising=False)
    monkeypatch.delenv("VLLM_JEV_RADIXFLOW_POLICY", raising=False)
    arch = vllm_jev.H2O_LIGHTNING_QWEN35_ARCHITECTURE
    pooler = SimpleNamespace(
        task="embed",
        seq_pooling_type="LAST",
        use_activation=False,
        dimensions=None,
        enable_chunked_processing=False,
    )
    mm = SimpleNamespace(
        get_limit_per_prompt={"image": 4, "video": 0}.__getitem__,
        mm_processor_cache_gb=0,
        mm_processor_kwargs={"size": H2O_IMAGE_SIZE},
    )
    model = SimpleNamespace(
        architectures=[arch],
        architecture=arch,
        model_impl="vllm",
        hf_overrides={},
        model_class_overrides={},
        trust_remote_code=False,
        runner_type="pooling",
        convert_type="none",
        enforce_eager=True,
        dtype=torch.bfloat16,
        head_dtype=torch.float32,
        quantization=None,
        get_hidden_size=lambda: 2560,
        pooler_config=pooler,
        hf_config=SimpleNamespace(),
        hf_text_config=SimpleNamespace(max_position_embeddings=262144),
        model=str(tmp_path),
        tokenizer=str(tmp_path / "tokenizer"),
        max_model_len=40960,
        multimodal_config=mm,
    )
    scheduler = SimpleNamespace(
        enable_chunked_prefill=False,
        disable_chunked_mm_input=True,
        async_scheduling=False,
        long_prefill_token_threshold=0,
        max_num_batched_tokens=40960,
        max_num_scheduled_tokens=None,
        max_num_seqs=6,
        max_num_encoder_input_tokens=40960,
        encoder_cache_size=40960,
    )
    parallel = SimpleNamespace(
        use_ubatching=False,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        pipeline_parallel_size=1,
    )
    config = SimpleNamespace(
        model_config=model,
        scheduler_config=scheduler,
        parallel_config=parallel,
        device_config=SimpleNamespace(device_type="cuda"),
        use_v2_model_runner=False,
        attention_config=SimpleNamespace(backend="FLASH_ATTN"),
        additional_config={"gdn_prefill_backend": "triton"},
        cache_config=SimpleNamespace(
            enable_prefix_caching=False, mamba_cache_mode="none"
        ),
        kv_transfer_config=None,
        ec_transfer_config=None,
        speculative_config=None,
        lora_config=None,
    )
    for backend in ("FLASH_ATTN", "TRITON_ATTN"):
        config.attention_config.backend = backend
        assert validate_runtime(config) == backend
    for obj, field, value in [
        (config, "use_v2_model_runner", True),
        (config, "kv_transfer_config", {}),
        (config.cache_config, "enable_prefix_caching", True),
        (model, "head_dtype", torch.bfloat16),
        (model, "dtype", torch.float16),
        (model, "tokenizer", str(tmp_path)),
        (pooler, "dimensions", 768),
        (pooler, "use_activation", True),
        (pooler, "seq_pooling_type", "MEAN"),
        (model.hf_text_config, "is_causal", False),
        (config.attention_config, "backend", "FLASHINFER"),
        (config, "additional_config", {"gdn_prefill_backend": "flashinfer"}),
        (scheduler, "max_num_scheduled_tokens", 40000),
        (scheduler, "max_num_encoder_input_tokens", 38399),
        (scheduler, "encoder_cache_size", 38399),
        (scheduler, "enable_chunked_prefill", True),
        (scheduler, "async_scheduling", True),
        (parallel, "use_ubatching", True),
        (parallel, "prefill_context_parallel_size", 2),
        (mm, "mm_processor_kwargs", {}),
    ]:
        with monkeypatch.context() as broken:
            broken.setattr(obj, field, value, raising=False)
            with pytest.raises(ValueError):
                validate_runtime(config)

    model.max_model_len = 126
    scheduler.max_num_batched_tokens = 1600
    assert validate_runtime(config) == "TRITON_ATTN"
    for obj, field, value, message in [
        (model, "max_model_len", 125, "readiness probes"),
        (scheduler, "max_num_batched_tokens", 1599, "full image"),
    ]:
        with monkeypatch.context() as broken:
            broken.setattr(obj, field, value)
            with pytest.raises(ValueError, match=message):
                validate_runtime(config)


def test_question_encodes_share_one_limit_across_requests(h2o_service):
    service = h2o_service
    # Admit both clients, each with more questions than the entire encode budget.
    ready, resume = asyncio.Event(), asyncio.Event()
    peak = active = 0
    original = service.engine.encode

    async def encode(prompt, pooling_params, request_id):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if active == 2:
            ready.set()
        try:
            await resume.wait()
            async for out in original(prompt, pooling_params, request_id):
                yield out
        finally:
            active -= 1

    service.engine.encode = encode

    async def run():
        questions = {str(i): {"type": "noul"} for i in range(4)}
        tasks = [
            asyncio.create_task(
                service.systemone(
                    SystemOneRequest(
                        **_request(
                            state=record, questions=questions, attention_mode="causal"
                        )
                    )
                )
            )
            for record in ["a", "b"]
        ]
        try:
            await asyncio.wait_for(ready.wait(), 3)
            assert service.requests.locked() and service.encodes.locked()
        finally:
            resume.set()
        for result in await asyncio.wait_for(asyncio.gather(*tasks), 3):
            assert list(result["answers"]) == list(questions)

    asyncio.run(run())
    assert peak == 2 and active == 0
    assert len(set(r for r, _, _ in service.engine.calls)) == 8


def _reference_distribution(q, *, shifted=False):
    if q["type"] == "noul":
        names = ["true", "false"]
    elif q["type"] == "choice":
        names = list(q["criteria"])
    else:
        names = [str(i) for i in range(len(q["criteria"]))]
    masses = list(range(1, len(names) + 1))
    if shifted:
        masses.reverse()
    return {key: mass / sum(masses) for key, mass in zip(names, masses)}


def _reference_reply(req, *, dropped=False, calibrate=True):
    temperatures = {"choice": 0.75, "noul": 0.8, "score": 0.65}
    mode = req["attention_mode"]
    result = {}
    for key, q in req["questions"].items():
        raw = _reference_distribution(q, shifted=mode == "causal" and not dropped)
        powers = [
            p ** (1 / temperatures[q["type"]]) if calibrate else p for p in raw.values()
        ]
        ps = dict(zip(raw, (v / sum(powers) for v in powers)))
        best = max(ps.values())
        if q["type"] == "noul":
            answer = {"noul": ps["true"]}
            if "threshold" in q:
                answer.update(
                    threshold=q["threshold"], decision=ps["true"] >= q["threshold"]
                )
        elif q["type"] == "choice":
            n = len(ps)
            answer = {
                "probabilities": ps,
                "choice": max(ps, key=ps.get),
                "confidence": (best - 1 / n) / (1 - 1 / n),
            }
        else:
            answer = {
                "probabilities": ps,
                "score": sum(int(i) * p for i, p in ps.items()),
                "legend": dict(zip(ps, q["criteria"])),
                "confidence": best,
            }
        result[key] = dict(answer, type=q["type"])
    n = 100
    if isinstance(req["state"], str) and req["state"].startswith(" x"):
        n += req["state"].count(" x")
    return {
        "answers": result,
        "attention_mode": mode,
        "usage": {"input_tokens": n, "output_tokens": 0},
    }


def _reference_config():
    anchors = [
        {key: _reference_distribution(q) for key, q in probe["questions"].items()}
        for probe in reference.TWO_WAY_PROBES
    ]
    base = {
        "noul_floor": 0,
        "temperature": {"choice": 0.75, "noul": 0.8, "score": 0.65},
    }
    return dict(
        base,
        model="h2oai/h2o-lightning-4b",
        prompt={
            "layout": "plain",
            "prefill": "Answer:",
            "chat_template": True,
            "state_compact": True,
            "max_state_tokens": 32000,
        },
        image={"max_images": 4, "max_pixels": 1638400, "temperature": 1.0},
        two_way=dict(
            base,
            default="bidirectional",
            image_temperature=1.0,
            probe_reference=anchors,
            probe_tolerance=0.05,
        ),
    )


def _reference_health():
    # The release shim exposes its effective profile without a profile/revision tag.
    return {
        "ok": True,
        "shim": "h2o-lightning-shim",
        "model": "h2oai/h2o-lightning-4b",
        "layout": "plain",
        "prefill": "Answer:",
        "chat_template": True,
        "state_compact": True,
        "selector": "v2",
        "state_cap": None,
        "max_state_tokens": 32000,
        "noul_floor": {"value": 0.0, "source": "serve_config.json"},
        "temperature_by_type": {"choice": 0.75, "noul": 0.8, "score": 0.65},
        "attention_mode": "bidirectional",
        "modes": ["causal", "bidirectional"],
        "images": {
            "max_images": 4,
            "max_pixels": 1638400,
            "temperature": 1.0,
            "verified": True,
        },
    }


def _reference_http_json(body):
    response = io.BytesIO(json.dumps(body).encode())
    response.status = 200
    return response


@pytest.fixture
def reference_config_path(tmp_path, monkeypatch):
    path = tmp_path / "serve_config.json"
    _write_json(path, _reference_config())
    monkeypatch.setattr(
        reference, "SERVE_CONFIG_SHA256", hashlib.sha256(path.read_bytes()).hexdigest()
    )
    return path


def test_reference_probe_temperatures_and_mode_separation():
    cfg = _reference_config()

    def send(req):
        assert "temperature" not in req and "kwargs" not in req
        return 200, _reference_reply(req)

    measured = reference.probe_gate(send, cfg)
    assert measured["passed"] and len(measured["questions"]) == 6
    assert measured["max_raw_error"] < 1e-12 and measured["max_served_error"] < 1e-12
    assert measured["max_raw_separation"] > 0.05
    dropped = reference.probe_gate(
        lambda p: (200, _reference_reply(p, dropped=True)), cfg
    )
    assert not dropped["passed"] and dropped["max_raw_separation"] == 0
    # Serving the raw anchors at all temperatures should fail even with the right modes.
    raw = reference.probe_gate(
        lambda p: (200, _reference_reply(p, calibrate=False)), cfg
    )
    assert not raw["passed"] and raw["max_served_error"] > 0.05
    cfg["two_way"]["noul_floor"] = 0.1
    with pytest.raises(ValueError, match="zero noul floors"):
        reference.probe_gate(send, cfg)


@pytest.mark.parametrize(
    "problem",
    [
        "missing question",
        "swapped IDs",
        "wrong mode",
        "option keys",
        "missing option",
        "choice",
        "nonfinite",
        "normalization",
        "score",
        "confidence",
        "legend",
    ],
)
def test_reference_malformed_responses_fail(problem):
    req = dict(reference.fixed_cases(b"receipt")["text"], attention_mode="causal")
    body = _reference_reply(req)
    ans = body["answers"]
    if problem == "missing question":
        del ans["team"]
    elif problem == "swapped IDs":
        ans["team"], ans["outage"] = ans["outage"], ans["team"]
    elif problem == "wrong mode":
        body["attention_mode"] = "bidirectional"
    elif problem == "option keys":
        ps = ans["team"]["probabilities"]
        ps["sales"] = ps.pop("support")
    elif problem == "missing option":
        del ans["team"]["probabilities"]["support"]
    elif problem == "choice":
        ans["team"]["choice"] = "support"
    elif problem == "nonfinite":
        ans["outage"]["noul"] = float("nan")
    elif problem == "normalization":
        ans["team"]["probabilities"]["payments"] = 1.0
    elif problem == "score":
        ans["urgency"]["score"] += 0.1
    elif problem == "confidence":
        ans["team"]["confidence"] = True
    else:
        ans["urgency"]["legend"]["0"] = "Renamed"
    with pytest.raises(ValueError):
        reference.answers(body, req, native=True)


def test_reference_rejects_probability_drift_and_disagreement_independently():
    baseline = {"q": ({"yes": 0.501, "no": 0.499}, "yes")}
    for yes, winner, mismatch in [(0.499, "no", ["q"]), (0.53, "yes", [])]:
        result = reference.compare(
            {"q": ({"yes": yes, "no": 1 - yes}, winner)}, baseline
        )
        assert not result["passed"]
        assert result["answer_mismatches"] == mismatch


def test_reference_live_recording_and_saved_parity(
    tmp_path, monkeypatch, reference_config_path
):
    path = tmp_path / "ref.json"
    args = SimpleNamespace(
        reference_url="http://independent/prefix/v1/systemone/",
        url="http://native",
        timeout=1,
        reference_json=None,
        save_reference_json=path,
        serve_config=reference_config_path,
    )
    calls = []

    def shim(url, req, timeout):
        assert url == args.reference_url and timeout == 1
        calls.append(req)
        # The release shim reports output label reads and has extra top-level fields.
        body = _reference_reply(req)
        body.update(
            model="h2oai/h2o-lightning-4b",
            usage={"output_tokens": len(req["questions"])},
            probability_source="native",
        )
        return 200, body

    def health(request, timeout):
        assert request.full_url == "http://independent/prefix/health"
        assert request.get_method() == "GET" and not calls and timeout == 1
        return _reference_http_json(_reference_health())

    monkeypatch.setattr(reference.urllib.request, "urlopen", health)
    monkeypatch.setattr(reference, "post", shim)
    cases = reference.fixed_cases(b"receipt bytes")

    def native(req):
        return 200, _reference_reply(req)

    assert reference.parity_gate(native, cases, args)["passed"]
    provenance = json.loads(path.read_text())["provenance"]
    assert provenance["shim"] == "h2o-lightning-shim"
    assert provenance["images"]["max_pixels"] == 1638400
    assert provenance["serve_config_sha256"] == reference.SERVE_CONFIG_SHA256
    assert provenance["revision_source"] == "inferred_from_profile"
    assert len(calls) == 4 and {p["attention_mode"] for p in calls} == set(
        reference.MODES
    )
    args.reference_url = None
    args.reference_json = path
    assert reference.parity_gate(native, cases, args)["passed"] and len(calls) == 4
    with pytest.raises(ValueError, match="request hash"):
        reference.parity_gate(native, reference.fixed_cases(b"different pixels"), args)
    recording = json.loads(path.read_text())
    del recording["responses"]["receipt/causal"]
    path.write_text(json.dumps(recording))
    with pytest.raises(ValueError, match="reference cases"):
        reference.parity_gate(native, cases, args)
    args.reference_json = None
    with pytest.raises(ValueError, match="missing independent"):
        reference.parity_gate(native, cases, args)


@pytest.mark.parametrize("corrupt_hash", [None, "lm_head_sha256", "model_sha256"])
def test_reference_separate_pool_engine_checks_published_label_rows(
    reference_config_path, monkeypatch, corrupt_hash
):
    rows = {k: release.LABEL_METADATA[k] for k in ("lm_head_sha256", "model_sha256")}
    if corrupt_hash:
        rows[corrupt_hash] = "a" * 64
    health = _reference_health()
    health["revision"] = release.REVISION
    health["two_way"] = {
        "temperature_by_type": health["temperature_by_type"],
        "image_temperature": 1.0,
        "noul_floor": 0,
        "label_rows": rows,
    }
    monkeypatch.setattr(
        reference.urllib.request,
        "urlopen",
        lambda *_a, **_kw: _reference_http_json(health),
    )
    args = SimpleNamespace(
        reference_url="http://shim", serve_config=reference_config_path, timeout=1
    )
    if corrupt_hash:
        with pytest.raises(ValueError, match=corrupt_hash):
            reference.reference_provenance(args)
    else:
        provenance = reference.reference_provenance(args)
        assert provenance["two_way"]["label_rows"] == rows
        assert provenance["revision_source"] == "health"


@pytest.mark.parametrize(
    "change",
    [
        {"shim": "vllm-jev"},
        {"ok": False},
        {"model": "another-model"},
        {"profile": "di"},
        {"revision": "other-commit"},
        {"reread_below": 0.8},
        {"noul_floor": {"value": 0.801}},
        {"two_way": {"noul_floor": 0.801}},
        {"modes": ["causal"]},
        {"images": {}},
        None,
    ],
)
def test_reference_live_recording_rejects_unverified_alias(
    tmp_path, monkeypatch, reference_config_path, change
):
    path = tmp_path / "ref.json"
    args = SimpleNamespace(
        # These different URLs can still point at the same native process.
        reference_url="http://localhost:8000/v1",
        url="http://127.0.0.1:8000",
        timeout=1,
        save_reference_json=path,
        serve_config=reference_config_path,
    )
    health = {} if change is None else dict(_reference_health(), **change)
    monkeypatch.setattr(
        reference.urllib.request,
        "urlopen",
        lambda *_a, **_kw: _reference_http_json(health),
    )
    send = Mock(side_effect=AssertionError("unexpected decision request"))
    monkeypatch.setattr(reference, "post", send)
    with pytest.raises(ValueError, match="reference /health"):
        reference.parity_gate(send, reference.fixed_cases(b"receipt"), args)
    send.assert_not_called()
    assert not path.exists()


def test_reference_rejects_native_decisions_behind_shim_health(
    tmp_path, monkeypatch, reference_config_path
):
    path = tmp_path / "ref.json"
    args = SimpleNamespace(
        reference_url="http://alias",
        url="http://native",
        timeout=1,
        save_reference_json=path,
        serve_config=reference_config_path,
    )
    monkeypatch.setattr(
        reference.urllib.request,
        "urlopen",
        lambda *_a, **_kw: _reference_http_json(_reference_health()),
    )
    monkeypatch.setattr(
        reference, "post", lambda url, req, timeout: (200, _reference_reply(req))
    )
    with pytest.raises(ValueError, match="reference shim's readout metadata"):
        reference.parity_gate(Mock(), reference.fixed_cases(b"receipt"), args)
    assert not path.exists()


def test_reference_concurrent_round_and_second_step():
    from collections import Counter
    from threading import Lock, current_thread, main_thread

    calls = Counter()
    lock = Lock()

    def send(req):
        concurrent = current_thread() != main_thread()
        if req["questions"].get("where", {}).get("type") == "box":
            with lock:
                calls["box", concurrent] += 1
            return 422, {"detail": "box requires constrained generation"}
        images = len(req.get("images", [])) + int("receipt" in req["state"])
        with lock:
            calls[images, req["attention_mode"], concurrent] += 1
        return 200, _reference_reply(req)

    result = reference.mixed_gate(send, reference.fixed_cases(b"receipt"), 4096)
    assert result["passed"] and result["max_abs_error"] == 0
    assert result["cases"]["long/causal"]["input_tokens"] == 4080
    assert (
        result["box_status"] == 422 and calls["box", True] == calls["box", False] == 1
    )
    assert calls[0, "bidirectional", False] == 3 and calls[1, "causal", False] == 2
    for mode in reference.MODES:
        for n in (0, 1, 2, 4):
            assert calls[n, mode, True] >= 1


def _reference_worker_evidence():
    return dict(
        revision=reference.REVISION,
        reference_revision=reference.REVISION,
        reference_profile="default",
        device="NVIDIA H20-3e",
        vllm_version="0.29.0",
        torch_version="2.x",
        transformers_version="5.10.2",
        cuda_version="13",
        launch_command="vllm-jev serve",
        max_model_len=1024,
        model_runner="MRv1",
        head_dtype="float32",
        attention_backend="TRITON_ATTN",
        sdpa_backend="FLASH_ATTENTION",
        peak_gpu_memory_bytes=10000,
        expanded_id_hashes={
            k: {"native": "a" * 64, "reference": "a" * 64}
            for k in ("text", "receipt", "images2", "images4")
        },
    )


def test_reference_worker_evidence_must_match_current_run(tmp_path):
    path = tmp_path / "worker.json"
    args = SimpleNamespace(
        worker_evidence=path, backend="TRITON_ATTN", max_model_len=1024
    )
    mixed = {"concurrent_window_ns": [1000, 1010]}
    evidence = _reference_worker_evidence()
    for when, modes, lengths, passed in [
        (950, ["bidirectional", "causal"], [10, 15], False),
        (1005, ["causal", "causal"], [10, 15], False),
        (1005, ["bidirectional", "causal"], [10], False),
        (1005, ["bidirectional", "causal"], [10, 15], True),
    ]:
        evidence["worker_steps"] = [
            dict(unix_time_ns=when, modes=modes, prompt_lengths=lengths)
        ]
        path.write_text(json.dumps(evidence))
        if passed:
            assert reference.hardware_gate(args, mixed)["passed"]
        else:
            with pytest.raises(ValueError, match="mixed-mode"):
                reference.hardware_gate(args, mixed)
    evidence["expanded_id_hashes"]["images4"]["native"] = "b" * 64
    path.write_text(json.dumps(evidence))
    with pytest.raises(ValueError, match="token hash mismatch"):
        reference.hardware_gate(args, mixed)


@pytest.mark.parametrize("device", ["NVIDIA H200", "NVIDIA H20"])
def test_reference_worker_requires_h20_3e(tmp_path, device):
    path = tmp_path / "worker.json"
    args = SimpleNamespace(
        worker_evidence=path, backend="TRITON_ATTN", max_model_len=1024
    )
    step = dict(unix_time_ns=2, modes=list(reference.MODES), prompt_lengths=[1, 2])
    evidence = dict(_reference_worker_evidence(), device=device, worker_steps=[step])
    _write_json(path, evidence)
    with pytest.raises(ValueError, match="expected H20-3e"):
        reference.hardware_gate(args, {"concurrent_window_ns": [1, 3]})


def test_reference_missing_inputs_produce_failed_json_report(tmp_path, capsys):
    report = tmp_path / "report.json"
    status = reference.main(
        ["--receipt-image", str(tmp_path / "absent.png"), "--report", str(report)]
    )
    assert status != 0
    body = json.loads(report.read_text())
    assert body == json.loads(capsys.readouterr().out)
    assert not body["passed"] and set(body["gates"]) == {
        "probes",
        "reference_parity",
        "serial_concurrent",
        "worker",
    }
    assert all(g["passed"] is False and g["error"] for g in body["gates"].values())


@pytest.mark.parametrize("fault", ["box-200", "short-prefill", "mixed-drift"])
def test_reference_mixed_gate_failures(fault):
    from threading import current_thread, main_thread

    def send(req):
        if "where" in req["questions"]:
            return (
                200 if fault == "box-200" else 422
            ), "box requires constrained generation"
        body = _reference_reply(req)
        if (
            fault == "short-prefill"
            and isinstance(req["state"], str)
            and len(req["state"]) > 50
        ):
            body["usage"]["input_tokens"] -= 1
        if (
            fault == "mixed-drift"
            and current_thread() != main_thread()
            and "outage" in body["answers"]
        ):
            body["answers"]["outage"]["noul"] += 0.05
        return 200, body

    cases = reference.fixed_cases(b"receipt")
    if fault == "mixed-drift":
        summary = reference.mixed_gate(send, cases, 1024)
        assert not summary["passed"]
        assert summary["max_abs_error"] == pytest.approx(0.05)
    else:
        with pytest.raises(ValueError, match="constrained generation|expanded tokens"):
            reference.mixed_gate(send, cases, 1024)


@pytest.mark.parametrize("drop_mode", [False, True])
def test_reference_cli_reports_each_gate_and_propagates_failures(
    tmp_path, monkeypatch, capsys, drop_mode, reference_config_path
):
    import urllib.error
    import urllib.request

    receipt = tmp_path / "receipt.png"
    receipt.write_bytes(base64.b64decode(prompt_image()))
    worker = tmp_path / "evidence.json"
    evidence = _reference_worker_evidence()
    evidence["worker_steps"] = [
        {
            "unix_time_ns": 1005,
            "modes": ["causal", "bidirectional"],
            "prompt_lengths": [100, 1008],
        }
    ]
    _write_json(worker, evidence)
    ticks = iter([1000, 1010])
    monkeypatch.setattr(reference, "time", SimpleNamespace(time_ns=lambda: next(ticks)))

    def urlopen(request, timeout):
        if request.full_url == "http://independent/health":
            assert request.get_method() == "GET"
            return _reference_http_json(_reference_health())
        assert request.get_method() == "POST" and timeout > 0
        assert request.full_url in (
            "http://native/v1/systemone",
            "http://independent/v1/systemone",
        )
        body = json.loads(request.data)
        if body["questions"].get("where", {}).get("type") == "box":
            raise urllib.error.HTTPError(
                request.full_url,
                422,
                "Unprocessable Entity",
                {},
                io.BytesIO(b'{"detail":"box requires constrained generation"}'),
            )
        reply = _reference_reply(body, dropped=drop_mode and request.host == "native")
        if request.host == "independent":
            reply.update(model="h2oai/h2o-lightning-4b", probability_source="native")
            reply["usage"]["output_tokens"] = len(body["questions"])
        return _reference_http_json(reply)

    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    report = tmp_path / "report.json"
    status = reference.main(
        [
            "--url",
            "http://native/v1",
            "--reference-url",
            "http://independent",
            "--serve-config",
            str(reference_config_path),
            "--max-model-len",
            "1024",
            "--backend",
            "TRITON_ATTN",
            "--receipt-image",
            str(receipt),
            "--worker-evidence",
            str(worker),
            "--report",
            str(report),
        ]
    )
    result = json.loads(report.read_text())
    assert json.loads(capsys.readouterr().out) == result
    assert result["passed"] is (not drop_mode) and status == int(drop_mode)
    assert result["gates"]["probes"]["passed"] is (not drop_mode)
    assert result["gates"]["reference_parity"]["passed"] is (not drop_mode)
    assert (
        result["gates"]["worker"]["passed"]
        and result["gates"]["serial_concurrent"]["passed"]
    )
