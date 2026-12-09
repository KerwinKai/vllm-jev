"""Export and verify the pinned, data-only H2O-Lightning v1.4.2 checkpoint."""

import argparse
import errno
import hashlib
import json
import math
import os
import shutil
import struct
import tempfile
from pathlib import Path

import torch
from filelock import FileLock
from safetensors import safe_open

from . import H2O_LIGHTNING_QWEN35_ARCHITECTURE as ARCHITECTURE
from .checkpoint import sha256, verify_files
from .h2o_lightning_release import (
    FILES,
    FORMAT,
    KEYS_SHA256,
    LABEL_METADATA,
    LABEL_ROWS,
    MANIFEST,
    MAX_POSITION_EMBEDDINGS,
    MODEL_ID,
    PROTOCOL,
    RELEASE_VERSION,
    REVISION,
    WEIGHTS,
)
from .h2o_lightning_runtime import H2O_IMAGE_SIZE

RELEASE_CONFIG = "h2o_lightning_release_config.json"
INDEX = "model.safetensors.index.json"
TOKENIZER_FILES = tuple(name for name in FILES if name.startswith("tokenizer/"))
SERVE_CONFIG = "serve_config.json"
EMBEDDING = "model.language_model.embed_tokens.weight"
VOCAB_SIZE = 248320
VISION_TOKEN_IDS = {
    "vision_start_token_id": 248053,
    "vision_end_token_id": 248054,
    "image_token_id": 248056,
    "video_token_id": 248057,
}


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique)


def _json_bytes(value):
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode()


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _source_file(root, name):
    # A local snapshot may use Hub's standard relative links to its own blobs.
    item = root / name
    if item.parent.resolve() != item.parent:
        raise ValueError(f"unexpected source directory link: {name}")
    resolved = item.resolve(strict=True)
    if resolved != item:
        blobs = root.parent.parent / "blobs"
        if not (
            root.name == REVISION
            and root.parent.name == "snapshots"
            and root.parent.parent.name == "models--h2oai--h2o-lightning-4b"
            and resolved.parent == blobs
            and blobs.resolve() == blobs
        ):
            raise ValueError(f"source link outside pinned Hub snapshot: {name}")
    if not resolved.is_file():
        raise ValueError(f"expected a regular source file: {name}")
    return resolved


def _layout(root):
    # All names below are package-owned. Do not follow paths from the manifest.
    trusted = dict(FILES)
    trusted[RELEASE_CONFIG] = trusted.pop("config.json")
    for name in TOKENIZER_FILES:
        trusted[Path(name).name] = trusted[name]
    expected = {Path(name).parts[0] for name in trusted}
    expected.update((MANIFEST, "config.json", INDEX))
    if {p.name for p in root.iterdir()} != expected:
        raise ValueError("missing or unexpected H2O files or competing manifest")
    folder = root / "tokenizer"
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("expected a contained tokenizer directory")
    if {p.name for p in folder.iterdir()} != {Path(n).name for n in TOKENIZER_FILES}:
        raise ValueError("expected exactly five training tokenizer files")
    for name in (*trusted, MANIFEST, INDEX, "config.json"):
        item = root / name
        if item.is_symlink() or not item.is_file():
            raise ValueError(f"missing or unsafe H2O checkpoint file: {name}")
    return trusted


def _header(path):
    """Check raw JSON as well as safetensors. JSON decoders can hide duplicate keys."""
    with path.open("rb") as stream:
        length = stream.read(8)
        if len(length) != 8:
            raise ValueError(f"truncated safetensors file: {path.name}")
        size = struct.unpack("<Q", length)[0]
        if size > min(16 * 1024 * 1024, path.stat().st_size - 8):
            raise ValueError(f"invalid safetensors header size: {path.name}")
        header = json.loads(stream.read(size), object_pairs_hook=_unique)
    if not isinstance(header, dict):
        raise ValueError("invalid safetensors header")
    return header


def _index(root):
    keys = sorted(set(_header(root / WEIGHTS)) - {"__metadata__"})
    signature = _hash("".join(k + "\n" for k in keys).encode())
    if signature != KEYS_SHA256 or len(keys) != 738:
        raise ValueError("model tensor names differ from the pinned 738-key inventory")
    return {"weight_map": dict.fromkeys(keys, WEIGHTS)}


def _no_dynamic(value):
    if isinstance(value, dict):
        if "auto_map" in value:
            raise ValueError("dynamic model, processor or tokenizer class mapping")
        for child in value.values():
            _no_dynamic(child)
    elif isinstance(value, list):
        for child in value:
            _no_dynamic(child)


def _native_config(root):
    config = _json(root / RELEASE_CONFIG)
    text = config["text_config"]
    vision = config["vision_config"]
    if (
        config.get("architectures") != ["Qwen3_5ForConditionalGeneration"]
        or config.get("model_type") != "qwen3_5"
        or text.get("model_type") != "qwen3_5_text"
        or config.get("tie_word_embeddings") is not True
        or text.get("tie_word_embeddings") is not True
        or config.get("head_dtype") != "float32"
        or text.get("head_dtype") != "float32"
        or text.get("dtype") != "bfloat16"
        or text["hidden_size"] != LABEL_METADATA["hidden"]
        or text["vocab_size"] != VOCAB_SIZE
        or text["max_position_embeddings"] != MAX_POSITION_EMBEDDINGS
        or text["layer_types"] != (["linear_attention"] * 3 + ["full_attention"]) * 8
        or (vision["patch_size"], vision["spatial_merge_size"]) != (16, 2)
        or (vision["temporal_patch_size"], vision["out_hidden_size"])
        != (2, LABEL_METADATA["hidden"])
        or any(config.get(name) != value for name, value in VISION_TOKEN_IDS.items())
    ):
        raise ValueError("unsupported H2O-Lightning release configuration")
    _no_dynamic(config)
    return dict(config, architectures=[ARCHITECTURE])


def _settings(root):
    cfg = _json(root / SERVE_CONFIG)
    prompt, image, two = cfg["prompt"], cfg["image"], cfg["two_way"]
    labels = cfg["labels"]
    if (
        cfg["model"] != MODEL_ID
        or len(labels) != 255
        or any(not isinstance(label, str) or not label for label in labels)
        or len(set(labels)) != 255
        or prompt.get("prefill") != "Answer:"
        or prompt.get("layout") != "plain"
        or prompt.get("chat_template") is not True
        or prompt.get("enable_thinking") is not False
        or prompt.get("state_compact") is not True
        or not isinstance(prompt.get("system"), str)
        or type(prompt.get("max_state_tokens")) is not int
        or prompt["max_state_tokens"] <= 0
        or prompt.get("selector", "v2") not in ("v2", "selector_v2")
        or two["label_rows"] != LABEL_ROWS
        or two["default"] != "bidirectional"
        or (image["max_images"], image["max_pixels"]) != (4, 1638400)
    ):
        raise ValueError("unsupported H2O serving settings")
    for table in (cfg["temperature"], two["temperature"]):
        if set(table) != {"choice", "noul", "score"}:
            raise ValueError("invalid question temperature table")
        for temp in (*table.values(), image["temperature"], two["image_temperature"]):
            if type(temp) not in (int, float) or not math.isfinite(temp) or temp <= 0:
                raise ValueError("invalid readout temperature")
    for level in (cfg["noul_floor"], two["noul_floor"], two["probe_tolerance"]):
        if type(level) not in (int, float) or not 0 <= level <= 1:
            raise ValueError("invalid readout floor or probe tolerance")
    return {
        "prompt": prompt,
        "selector": prompt.get("selector", "v2"),
        "temperature": cfg["temperature"],
        "noul_floor": cfg["noul_floor"],
        "image": image,
        "two_way": two,
        "labels": labels,
    }


def _rows(root, *, compare_embedding=False):
    path = root / LABEL_ROWS
    _header(path)
    with safe_open(path, framework="pt", device="cpu") as file:
        meta = file.metadata() or {}
        order = json.loads(meta["label_order"], object_pairs_hook=_unique)
        # The wire format carries the complete label_order. Some writers also
        # record its length as a separate string-valued metadata field.
        num_labels = len(order)
        if (
            num_labels != LABEL_METADATA["num_labels"]
            or meta.get("num_labels", str(num_labels)) != str(num_labels)
            or set(file.keys()) != {"W", "token_ids"}
            or any(
                meta.get(key) != str(value)
                for key, value in LABEL_METADATA.items()
                if key != "num_labels"
            )
        ):
            raise ValueError("H2O label-row metadata or source identity mismatch")
        weights = file.get_tensor("W")
        ids = file.get_tensor("token_ids")
    if (
        ids.dtype != torch.int64
        or ids.ndim != 1
        or weights.dtype != torch.float32
        or weights.shape != (len(ids), LABEL_METADATA["hidden"])
        or not torch.isfinite(weights).all()
    ):
        raise ValueError("invalid H2O label-row tensors")
    labels = _json(root / SERVE_CONFIG)["labels"]
    groups = json.loads(meta["groups"], object_pairs_hook=_unique)
    if order != labels or [label for label, _ in groups] != labels:
        raise ValueError("H2O label groups differ from the release label order")
    token_ids = ids.tolist()
    flat = []
    indices = []
    for _, group in groups:
        if (
            not isinstance(group, list)
            or not group
            or any(type(i) is not int or not 0 <= i < VOCAB_SIZE for i in group)
        ):
            raise ValueError("invalid H2O label token group")
        indices.append(list(range(len(flat), len(flat) + len(group))))
        flat.extend(group)
    if flat != token_ids or len(set(flat)) != len(flat):
        raise ValueError("overlapping or misordered H2O label token groups")
    raw = weights.contiguous().numpy().astype("<f4", copy=False)
    if _hash(raw.tobytes()) != LABEL_METADATA["lm_head_sha256"]:
        raise ValueError("label row FP32 byte digest mismatch")
    if compare_embedding:
        with safe_open(root / WEIGHTS, framework="pt", device="cpu") as file:
            embedding = file.get_slice(EMBEDDING)
            if (
                embedding.get_shape() != [VOCAB_SIZE, LABEL_METADATA["hidden"]]
                or embedding.get_dtype() != "BF16"
            ):
                raise ValueError("invalid tied H2O input embedding")
            for i, token_id in enumerate(flat):
                row = embedding[token_id : token_id + 1][0].float()
                if not torch.equal(weights[i], row):
                    raise ValueError(f"label row and tied embedding differ: {token_id}")
    return weights, indices, groups


def load_label_rows(root):
    weights, indices, _ = _rows(Path(root))
    return weights, indices


def verify_tokenizer(root, tokenizer):
    from transformers import Qwen2Tokenizer

    from .h2o_lightning_prompt import render_prompt

    root = Path(root)
    if not isinstance(tokenizer, Qwen2Tokenizer):
        raise ValueError("H2O-Lightning requires the Qwen2Tokenizer training split")
    contract = _json(root / "tokenizer_contract.json")
    probes = contract["probes"]
    if len(probes) != 24:
        raise ValueError("expected 24 H2O training tokenizer probes")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    for probe in probes:
        if encode(probe["text"]) != probe["token_ids"]:
            raise ValueError("H2O training tokenizer probe failed")
    cfg = _json(root / SERVE_CONFIG)
    labels = cfg["labels"]
    names = [f"o{i}" for i in range(len(labels))]
    descriptions = [f"d{i}" for i in range(len(labels))]
    prompt = render_prompt(
        tokenizer, cfg, '{"x":1}', "Which?", names, descriptions, labels
    )
    if not prompt.endswith("Answer:"):
        raise ValueError("invalid assistant prefill in label probe")
    prefix = encode(prompt)
    _, _, groups = _rows(root)
    for label, expected in groups:
        continuation = encode(prompt + " " + label)
        if (
            len(continuation) != len(prefix) + 1
            or continuation[:-1] != prefix
            or (continuation[-1] not in expected)
        ):
            raise ValueError(f"H2O label continuation probe failed: {label}")
    config = _json(root / RELEASE_CONFIG)
    for symbol, field in (
        ("image_pad", "image_token_id"),
        ("video_pad", "video_token_id"),
        ("vision_start", "vision_start_token_id"),
        ("vision_end", "vision_end_token_id"),
    ):
        if encode("<|" + symbol + "|>") != [config[field]]:
            raise ValueError(f"invalid H2O multimodal token: {symbol}")


def load_processor(root):
    from transformers import (
        AutoImageProcessor,
        AutoTokenizer,
        AutoVideoProcessor,
        Qwen3VLProcessor,
    )

    root = Path(root)
    offline = {"local_files_only": True, "trust_remote_code": False}
    for filename in (
        "config.json",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
        "tokenizer/tokenizer_config.json",
    ):
        _no_dynamic(_json(root / filename))
    tokenizer = AutoTokenizer.from_pretrained(root / "tokenizer", **offline)
    processor = Qwen3VLProcessor(
        tokenizer=tokenizer,
        image_processor=AutoImageProcessor.from_pretrained(
            root, size=dict(H2O_IMAGE_SIZE), **offline
        ),
        video_processor=AutoVideoProcessor.from_pretrained(root, **offline),
        chat_template=tokenizer.chat_template,
    )
    if (
        processor.tokenizer is not tokenizer
        or processor.image_processor.size != H2O_IMAGE_SIZE
    ):
        raise ValueError("H2O processor training tokenizer or image size mismatch")
    verify_tokenizer(root, processor.tokenizer)
    return tokenizer, processor


def _manifest(root, trusted, native, index):
    files = dict(trusted)
    for name, data in (("config.json", native), (INDEX, index)):
        content = _json_bytes(data)
        files[name] = (len(content), _hash(content))
    return {
        "format": FORMAT,
        "version": RELEASE_VERSION,
        "architecture": ARCHITECTURE,
        "source_repository": MODEL_ID,
        "source_revision": REVISION,
        "prompt_protocol": PROTOCOL,
        "settings": _settings(root),
        "sizes": {name: size for name, (size, _) in files.items()},
        "files": {name: digest for name, (_, digest) in files.items()},
    }


def verify_h2o_lightning(root, *, full=True):
    root = Path(root).resolve(strict=True)
    trusted = _layout(root)
    # Authenticate immutable settings before deriving any loader configuration.
    for name, (size, digest) in trusted.items():
        path = root / name
        if path.stat().st_size != size:
            raise ValueError(f"H2O release size mismatch: {name}")
        if "/" in name or name in (SERVE_CONFIG, RELEASE_CONFIG):
            if sha256(path) != digest:
                raise ValueError(f"H2O release checksum mismatch: {name}")
    expected_index = _index(root)
    native_config = _native_config(root)
    expected = _manifest(root, trusted, native_config, expected_index)
    # Hash comparison uses canonical JSON bytes below. Reject duplicate keys even
    # when a malicious index or manifest supplies its own replacement checksums.
    for name in ("config.json", INDEX):
        if (root / name).stat().st_size != expected["sizes"][name]:
            raise ValueError(f"invalid derived file size: {name}")
    if (root / MANIFEST).stat().st_size > 1024 * 1024:
        raise ValueError("oversized H2O manifest")
    if (
        _json(root / INDEX) != expected_index
        or _json(root / "config.json") != native_config
    ):
        raise ValueError("H2O native config or weight index differs from the release")
    recorded = _json(root / MANIFEST)
    if json.dumps(recorded, sort_keys=True) != json.dumps(expected, sort_keys=True):
        raise ValueError("H2O manifest differs from the pinned identity or settings")
    flat = {k: v for k, v in expected["files"].items() if "/" not in k}
    checked = verify_files(
        root,
        {"files": flat},
        expected_index,
        tuple(k for k in flat if k != WEIGHTS),
        full=full,
    )
    _rows(root, compare_embedding=full)
    load_processor(root)
    return {
        "format": FORMAT,
        "architecture": ARCHITECTURE,
        "checked_files": checked + len(TOKENIZER_FILES),
        "full": full,
        "source_revision": REVISION,
    }


def _build(source, output, link):
    if os.path.lexists(output):
        raise ValueError(f"output must be a new directory: {output}")
    if not source.is_dir():
        raise ValueError("source must be a directory")
    if source.is_relative_to(output) or output.is_relative_to(source):
        raise ValueError("source and output paths overlap")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".h2o-") as temp:
        stage = Path(temp) / "checkpoint"
        (stage / "tokenizer").mkdir(parents=True)
        for name, (size, digest) in FILES.items():
            source_name = name
            if name in TOKENIZER_FILES and not os.path.lexists(source / "tokenizer"):
                source_name = Path(name).name
            src = _source_file(source, source_name)
            if src.stat().st_size != size:
                raise ValueError(f"H2O input size mismatch: {name}")
            target = stage / (RELEASE_CONFIG if name == "config.json" else name)
            if name == WEIGHTS and link:
                try:
                    os.link(src, target)
                except OSError as error:
                    if error.errno not in (errno.EXDEV, errno.EPERM, errno.EOPNOTSUPP):
                        raise
                    shutil.copyfile(src, target)
            else:
                shutil.copyfile(src, target)
            if name != WEIGHTS and sha256(target) != digest:
                raise ValueError(f"H2O input checksum mismatch: {name}")
            if name in TOKENIZER_FILES:
                shutil.copyfile(target, stage / Path(name).name)
        native = _native_config(stage)
        index = _index(stage)
        # Accept an index for the canonical single-file source only if every
        # assignment agrees with the physical, independently pinned key set.
        if os.path.lexists(source / INDEX):
            index_path = _source_file(source, INDEX)
            if index_path.stat().st_size > 2 * 1024 * 1024:
                raise ValueError("oversized H2O source index")
            source_index = _json(index_path)
            if source_index.get("weight_map") != index["weight_map"]:
                raise ValueError("source index differs from the pinned tensor map")
        (stage / "config.json").write_bytes(_json_bytes(native))
        (stage / INDEX).write_bytes(_json_bytes(index))
        (stage / MANIFEST).touch()
        manifest = _manifest(stage, _layout(stage), native, index)
        (stage / MANIFEST).write_bytes(_json_bytes(manifest))
        verify_h2o_lightning(stage, full=True)
        if os.path.lexists(output):
            raise ValueError(f"output destination is occupied: {output}")
        stage.rename(output)
    return output


def _output_lock(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    lock_path = output.with_name(output.name + ".lock")
    if lock_path.is_symlink():
        raise ValueError("unsafe H2O export lock path")
    return FileLock(str(lock_path))


def export_h2o_lightning(source, output, *, link=True):
    """Publish a new export. Linked weights share their inode with the source."""
    source = Path(source).resolve(strict=True)
    output = Path(output).absolute()
    output = output.parent.resolve() / output.name
    if output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("source and output paths overlap")
    with _output_lock(output):
        return _build(source, output, link)


def prepare_h2o_lightning(model_id, workspace, protocol="auto"):
    from huggingface_hub import snapshot_download

    if model_id != MODEL_ID or protocol not in ("auto", PROTOCOL):
        raise ValueError("H2O preparation requires the pinned repository and protocol")
    workspace = Path(workspace).resolve()
    output = workspace / "checkpoint" / MODEL_ID
    if output.parent.resolve() != output.parent or output.is_symlink():
        raise ValueError("unsafe cached H2O checkpoint path")
    with _output_lock(output):
        if output.exists():
            verify_h2o_lightning(output, full=True)
            return output
        source = snapshot_download(
            repo_id=MODEL_ID,
            revision=REVISION,
            allow_patterns=sorted(FILES),
            token=False,
            cache_dir=workspace / ".cache" / "hub",
        )
        return _build(Path(source).resolve(strict=True), output, True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--copy", action="store_true", help="Copy weights into a separate inode"
    )
    args = parser.parse_args()
    try:
        result = export_h2o_lightning(args.source, args.output, link=not args.copy)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print("JEV_CHECKPOINT_READY", result)


if __name__ == "__main__":
    main()
