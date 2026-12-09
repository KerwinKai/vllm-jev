"""Select and launch the v1.4.2 complete-prefill pooling profile."""

import argparse
import json
import math
import os
import sys
from pathlib import Path

from .h2o_lightning_release import MANIFEST, MAX_POSITION_EMBEDDINGS, MODEL_ID, PROTOCOL


def selects_h2o(model, protocol):
    path = Path(model)
    exported = os.path.lexists(path / MANIFEST)
    raw = (path / "serve_config.json").is_file() and (
        (path / "label_rows.lightning").is_file()
        or (path / "tokenizer_contract.json").is_file()
    )
    selected = str(model) == MODEL_ID or exported or raw
    if selected and protocol not in ("auto", PROTOCOL):
        raise ValueError(f"{model} uses {PROTOCOL}, not {protocol}")
    if not selected and protocol == PROTOCOL:
        raise ValueError(f"{PROTOCOL} requires {MODEL_ID} or its verified export")
    if exported and any(
        other.name != MANIFEST for other in path.glob("*_manifest.json")
    ):
        raise ValueError("conflicting H2O-Lightning and other checkpoint manifests")
    if raw and not exported:
        raise ValueError(
            "Raw H2O checkpoint. Export the pinned v1.4.2 release with "
            "python -m vllm_jev.h2o_lightning_export --source RAW --output NEW"
        )
    return selected


def validate_template(template):
    if template.config not in ({}, {"layout": "native"}):
        raise ValueError("H2O-Lightning requires the native decision template")


def check_environment(backend, radixflow):
    if sys.platform != "linux" or backend not in ("auto", "cuda"):
        raise ValueError("H2O-Lightning serving requires Linux and NVIDIA CUDA")
    env_policy = os.environ.get("VLLM_JEV_RADIXFLOW_POLICY", "off")
    if radixflow != "off" or env_policy != "off":
        raise ValueError("H2O-Lightning requires RadixFlow off")
    if os.environ.get("VLLM_JEV_ONLINE_PREFIX_CACHE", "0") != "0":
        raise ValueError("H2O-Lightning requires online prefix caching disabled")
    if int(os.environ.get("VLLM_JEV_MAX_INFLIGHT", "128")) < 1:
        raise ValueError("VLLM_JEV_MAX_INFLIGHT must be positive")
    try:
        import torch
    except ImportError as error:
        raise ValueError("H2O-Lightning requires CUDA PyTorch") from error
    if (
        not torch.version.cuda
        or not torch.cuda.is_available()
        or not torch.cuda.is_bf16_supported(including_emulation=False)
    ):
        raise ValueError("H2O-Lightning requires a usable BF16 NVIDIA CUDA device")


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(f"H2O-Lightning launch options: {message}")


def launch_options(checkpoint, forwarded):
    """Parse the effective profile once, before accessing the Hub or weights."""
    from .h2o_lightning_runtime import (
        H2O_ATTENTION_BACKENDS,
        H2O_IMAGE_SIZE,
        H2O_MAX_IMAGE_TOKENS,
        validate_token_budgets,
    )

    parser = _Parser(add_help=False, allow_abbrev=False)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8795)
    parser.add_argument("--served-model-name", nargs="+", default=[MODEL_ID])
    parser.add_argument("--max-model-len", type=int, default=40960)
    parser.add_argument("--max-num-batched-tokens", type=int)
    parser.add_argument("--max-num-scheduled-tokens", type=int)
    parser.add_argument("--max-num-seqs", type=int)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", "-tp", type=int, default=1)
    parser.add_argument(
        "--attention-backend", choices=H2O_ATTENTION_BACKENDS, default="FLASH_ATTN"
    )
    fixed = {
        "--runner": "pooling",
        "--convert": "none",
        "--dtype": "bfloat16",
        "--tokenizer": str(checkpoint / "tokenizer"),
        "--gdn-prefill-backend": "triton",
        "--long-prefill-token-threshold": 0,
        "--mm-processor-cache-gb": 0.0,
        "--limit-mm-per-prompt": {"image": 4, "video": 0},
        "--mm-processor-kwargs": {"size": H2O_IMAGE_SIZE},
        "--pooler-config": {
            "task": "embed",
            "seq_pooling_type": "LAST",
            "use_activation": False,
        },
    }
    switches = (
        "--enforce-eager",
        "--no-async-scheduling",
        "--no-enable-prefix-caching",
        "--no-enable-chunked-prefill",
        "--disable-chunked-mm-input",
    )
    for flag, value in fixed.items():
        kind = json.loads if isinstance(value, dict) else type(value)
        parser.add_argument(flag, type=kind, default=value)
    for flag in switches:
        parser.add_argument(flag, action="store_true")
    # vLLM accepts underscore spellings and --flag=value. Only normalize names.
    normalized = []
    for arg in forwarded:
        if arg.startswith("--"):
            key, separator, value = arg.partition("=")
            arg = key.replace("_", "-") + separator + value
        normalized.append(arg)
    args = parser.parse_args(normalized)
    context = args.max_model_len
    batch = args.max_num_batched_tokens
    if batch is None:
        batch = max(context, H2O_MAX_IMAGE_TOKENS)
    scheduled = args.max_num_scheduled_tokens
    scheduled = batch if scheduled is None else scheduled
    validate_token_budgets(context, MAX_POSITION_EMBEDDINGS, batch, scheduled)
    # MRv1 can split a prompt when an encoder allocation fails, even with
    # chunked prefill off. Reserve encoder tokens for every admitted sequence.
    image_budget = min(context, 4 * H2O_MAX_IMAGE_TOKENS)
    max_seqs = min(128, batch // image_budget)
    seqs = args.max_num_seqs if args.max_num_seqs is not None else max_seqs
    if not 1 <= seqs <= batch // image_budget:
        raise ValueError("--max-num-seqs exceeds the four-image encoder budget")
    if not 0 <= args.port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    if not 0 < args.gpu_memory_utilization <= 1 or not math.isfinite(
        args.gpu_memory_utilization
    ):
        raise ValueError("--gpu-memory-utilization must be in (0, 1]")
    if args.tensor_parallel_size not in (1, 2, 4, 8, 16):
        raise ValueError("--tensor-parallel-size must divide the 16 query heads")
    options = list(switches)
    for flag, expected in fixed.items():
        value = getattr(args, flag[2:].replace("-", "_"))
        if json.dumps(value, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"H2O-Lightning requires {flag} {expected}")
        argument = json.dumps(value) if isinstance(value, dict) else str(value)
        options.extend((flag, argument))
    for flag, value in (
        ("--host", args.host),
        ("--port", args.port),
        ("--max-model-len", context),
        ("--max-num-batched-tokens", batch),
        ("--max-num-scheduled-tokens", scheduled),
        ("--max-num-seqs", seqs),
        ("--attention-backend", args.attention_backend),
        ("--tensor-parallel-size", args.tensor_parallel_size),
        ("--gpu-memory-utilization", args.gpu_memory_utilization),
    ):
        options.extend((flag, str(value)))
    return [*options, "--served-model-name", *args.served_model_name]
