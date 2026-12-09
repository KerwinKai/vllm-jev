"""Resolved vLLM settings shared by the H2O worker and endpoint."""

import os
from pathlib import Path

from . import H2O_LIGHTNING_QWEN35_ARCHITECTURE

H2O_IMAGE_SIZE = {"shortest_edge": 65536, "longest_edge": 1638400}
H2O_MAX_IMAGE_TOKENS = H2O_IMAGE_SIZE["longest_edge"] // (32 * 32)
H2O_PROMPT_MARGIN = 16
# The six unmodified v1.4.2 readiness prompts encode to 98, 106, 94, 110,
# 106 and 110 tokens with the pinned Qwen2Tokenizer and training template.
H2O_MIN_MODEL_LEN = 110 + H2O_PROMPT_MARGIN
H2O_ATTENTION_BACKENDS = ("FLASH_ATTN", "TRITON_ATTN")


def validate_token_budgets(context, max_context, batch, scheduled):
    if not H2O_MIN_MODEL_LEN <= context <= max_context:
        raise ValueError(
            f"H2O-Lightning requires --max-model-len between {H2O_MIN_MODEL_LEN} "
            f"and {max_context} to fit the readiness probes and model position limit"
        )
    if batch < H2O_MAX_IMAGE_TOKENS:
        raise ValueError(
            f"H2O-Lightning requires at least {H2O_MAX_IMAGE_TOKENS} batched tokens "
            "for a full image"
        )
    if not context <= scheduled <= batch:
        raise ValueError("H2O-Lightning budgets must cover the full model context")


def validate_runtime(config):
    """Check effective settings after vLLM has resolved CLI and model defaults."""
    import torch

    model = config.model_config
    scheduler = config.scheduler_config
    parallel = config.parallel_config
    pooler = model.pooler_config
    mm = model.multimodal_config
    if config.device_config.device_type != "cuda" or not torch.version.cuda:
        raise ValueError("H2O-Lightning requires NVIDIA CUDA")
    if (
        model.architectures != [H2O_LIGHTNING_QWEN35_ARCHITECTURE]
        or model.architecture != H2O_LIGHTNING_QWEN35_ARCHITECTURE
        or model.model_impl not in ("auto", "vllm")
        or model.model_class_overrides
        or model.hf_overrides
        or model.trust_remote_code
        or model.runner_type != "pooling"
        or model.convert_type != "none"
        or config.use_v2_model_runner
        or not model.enforce_eager
    ):
        raise ValueError("H2O-Lightning requires its native eager MRv1 pooling model")
    if (
        model.dtype != torch.bfloat16
        or model.head_dtype != torch.float32
        or model.quantization is not None
        or model.get_hidden_size() != 2560
        or pooler is None
        or pooler.task != "embed"
        or pooler.seq_pooling_type != "LAST"
        or pooler.use_activation is not False
        or pooler.dimensions is not None
        or pooler.enable_chunked_processing
    ):
        raise ValueError("H2O-Lightning requires BF16 and raw FP32 LAST embeddings")
    if not all(
        getattr(hf, "is_causal", True) is True
        for hf in (model.hf_config, model.hf_text_config)
    ):
        raise ValueError("H2O-Lightning requires decoder-causal language attention")
    backend = config.attention_config.backend
    backend = getattr(backend, "name", backend)
    if backend not in H2O_ATTENTION_BACKENDS:
        raise ValueError("H2O-Lightning requires FLASH_ATTN or TRITON_ATTN")
    if config.additional_config.get("gdn_prefill_backend") != "triton":
        raise ValueError("H2O-Lightning requires the Triton GDN prefill backend")
    if (
        config.cache_config.enable_prefix_caching
        or config.cache_config.mamba_cache_mode != "none"
        or config.kv_transfer_config is not None
        or config.ec_transfer_config is not None
        or config.speculative_config is not None
        or config.lora_config is not None
        or os.environ.get("VLLM_JEV_ONLINE_PREFIX_CACHE") == "1"
        or os.environ.get("VLLM_JEV_RADIXFLOW_POLICY") not in (None, "", "off")
    ):
        raise ValueError("H2O-Lightning requires the pinned model and fresh KV state")
    if (
        scheduler.enable_chunked_prefill
        or not scheduler.disable_chunked_mm_input
        or scheduler.async_scheduling
        or scheduler.long_prefill_token_threshold
        or parallel.use_ubatching
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
    ):
        raise ValueError("H2O-Lightning requires complete, synchronous local prefills")
    context = model.max_model_len
    scheduled = scheduler.max_num_scheduled_tokens
    if scheduled is None:
        scheduled = scheduler.max_num_batched_tokens
    validate_token_budgets(
        context,
        model.hf_text_config.max_position_embeddings,
        scheduler.max_num_batched_tokens,
        scheduled,
    )
    # Each 32x32 patch group produces one language token. The MRv1 scheduler
    # must admit every image in an accepted prompt in the same step.
    image_budget = scheduler.max_num_seqs * min(context, 4 * H2O_MAX_IMAGE_TOKENS)
    if (
        scheduler.max_num_encoder_input_tokens < image_budget
        or scheduler.encoder_cache_size < image_budget
    ):
        raise ValueError("insufficient H2O-Lightning image encoder budget")
    if Path(model.tokenizer).resolve() != (Path(model.model) / "tokenizer").resolve():
        raise ValueError("H2O-Lightning requires the exported training tokenizer")
    if (
        mm is None
        or mm.get_limit_per_prompt("image") != 4
        or mm.get_limit_per_prompt("video") != 0
        or mm.mm_processor_cache_gb != 0
        or mm.mm_processor_kwargs != {"size": H2O_IMAGE_SIZE}
    ):
        raise ValueError("H2O-Lightning requires the pinned four-image processor")
    return backend
