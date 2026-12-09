"""Per-sequence full attention for complete H2O-Lightning MRv1 prefills."""

import logging
from contextlib import contextmanager, nullcontext

import torch
from torch.nn import functional as F

logger = logging.getLogger(__name__)
_INTEGER_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)


def _integer_vector(value):
    return (
        isinstance(value, torch.Tensor)
        and value.ndim == 1
        and value.dtype in _INTEGER_DTYPES
    )


def _query_boundaries(layer, num_positions):
    # Both supported decoder backends can also carry a per-request causal mask.
    # The stock delegation must still be causal for every real request.
    causal = getattr(layer, "causal", None)
    total = getattr(layer, "num_actual_tokens", None)
    starts = getattr(layer, "query_start_loc", None)
    lengths = getattr(layer, "seq_lens", None)
    if (
        type(total) is not int
        or not 0 < total <= num_positions
        or not _integer_vector(starts)
        or not _integer_vector(lengths)
    ):
        raise RuntimeError("invalid H2O-Lightning attention metadata")
    if causal is not True and not (
        isinstance(causal, torch.Tensor)
        # FlashAttention stores its per-sequence causal flags as int32.
        and causal.dtype in (torch.bool, torch.int32)
        and causal.shape == lengths.shape
        and (causal == 1).all().item()
    ):
        raise RuntimeError("expected decoder-causal H2O-Lightning attention metadata")
    starts = starts.tolist()
    lengths = lengths.tolist()
    if (
        len(starts) != len(lengths) + 1
        or starts[0] != 0
        or starts[-1] != total
        or any(
            end <= start or length != end - start
            for start, end, length in zip(starts, starts[1:], lengths)
        )
    ):
        raise RuntimeError("H2O-Lightning requires one complete prefill per sequence")
    return starts


def prompt_spans(metadata, layer_names, positions, token_type_ids):
    """Return (start, end, two_way) for each row, or None to use stock attention.

    MRv1 supplies no attention metadata for its eager memory profile. On a
    real step it supplies metadata keyed by each registered Attention layer.
    The packed flags cover only actual tokens, even if the kernel pads Q/K/V.
    """
    if metadata is None and token_type_ids is None:
        return None
    if not isinstance(metadata, dict):
        raise RuntimeError("H2O-Lightning requires MRv1 per-layer attention metadata")
    if (
        not isinstance(positions, torch.Tensor)
        or positions.dtype not in _INTEGER_DTYPES
    ):
        raise RuntimeError("invalid H2O-Lightning positions or MRoPE axes")
    if positions.ndim != 1 and not (positions.ndim == 2 and positions.shape[0] == 3):
        raise RuntimeError("invalid H2O-Lightning positions or MRoPE axes")

    # All eight cores normally share one metadata object. Validate distinct
    # objects independently before using a common plan for the whole forward.
    boundaries = None
    seen = set()
    for name in layer_names:
        layer = metadata.get(name)
        if layer is None:
            raise RuntimeError(f"missing H2O-Lightning attention metadata for {name}")
        if id(layer) not in seen:
            starts = _query_boundaries(layer, positions.shape[-1])
            if boundaries is not None and starts != boundaries:
                raise RuntimeError("inconsistent H2O-Lightning layer boundaries")
            boundaries = starts
            seen.add(id(layer))
    if boundaries is None or positions[..., boundaries[:-1]].any().item():
        raise RuntimeError("each H2O-Lightning prompt must start at position zero")
    if token_type_ids is None:
        return None
    if not _integer_vector(token_type_ids) or token_type_ids.numel() != boundaries[-1]:
        raise RuntimeError("H2O-Lightning mode flags must cover every real token")

    flags = token_type_ids.cpu()
    spans = []
    for start, end in zip(boundaries, boundaries[1:]):
        mode = int(flags[start])
        if mode not in (0, 1) or not (flags[start:end] == mode).all().item():
            raise RuntimeError("expected one binary H2O-Lightning mode per prompt")
        spans.append((start, end, bool(mode)))
    logger.debug("H2O-Lightning worker prefill spans (start, end, two_way): %s", spans)
    return spans if any(two_way for _, _, two_way in spans) else None


@contextmanager
def attention_step(cores, metadata, positions, token_type_ids):
    """Bind the packed modes only for this backbone forward, including on failures."""
    spans = prompt_spans(
        metadata,
        (wrapper.core.layer_name for wrapper in cores),
        positions,
        token_type_ids,
    )
    try:
        for wrapper in cores:
            wrapper.spans = spans
        yield
    finally:
        for wrapper in cores:
            wrapper.spans = None


def sequence_attention(query, key, value, scale, two_way):
    """Attend to one prompt with rank-local GQA. Tensors are [tokens, heads, dim]."""
    q_heads, kv_heads = query.shape[1], key.shape[1]
    if not kv_heads or q_heads % kv_heads:
        raise RuntimeError("incompatible H2O-Lightning query and KV head counts")
    q = query.transpose(0, 1).unsqueeze(0)
    k = key.transpose(0, 1).unsqueeze(0)
    v = value.transpose(0, 1).unsqueeze(0)
    if q_heads != kv_heads:
        k = k.repeat_interleave(q_heads // kv_heads, dim=1)
        v = v.repeat_interleave(q_heads // kv_heads, dim=1)

    kernels = nullcontext()
    if query.is_cuda:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        # A dense math fallback would allocate a 40960 x 40960 matrix per head.
        kernels = sdpa_kernel(
            [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
        )
    with kernels:
        result = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=not two_way, scale=scale
        )
    return result.squeeze(0).transpose(0, 1)


def complete_last_rows(hidden_states, pooling_metadata):
    """Select LAST using the native cursor after proving every prompt is complete."""
    cursor = pooling_metadata.get_pooling_cursor()
    if cursor.is_partial_prefill():
        raise RuntimeError("H2O-Lightning cannot pool a partial prefill")
    if any(params.task != "embed" for params in pooling_metadata.pooling_params):
        raise RuntimeError("H2O-Lightning requires the embed pooling task")
    return hidden_states[cursor.last_token_indices_gpu]


class LightningAttention(torch.nn.Module):
    """Replace only the attention kernel between rotary embedding and the gate."""

    def __init__(self, core, scale):
        super().__init__()
        self.core = core
        self.scale = scale
        self.spans = None

    def forward(self, query, key, value):
        if self.spans is None:
            return self.core(query, key, value)
        core = self.core
        if (
            query.ndim != 2
            or query.shape[1] != core.num_heads * core.head_size
            or query.shape[0] < self.spans[-1][1]
            or key.shape != (query.shape[0], core.num_kv_heads * core.head_size)
            or value.shape != key.shape
        ):
            raise RuntimeError("invalid packed H2O-Lightning Q/K/V shape")
        q = query.reshape(-1, core.num_heads, core.head_size)
        k = key.reshape(-1, core.num_kv_heads, core.head_size)
        v = value.reshape_as(k)
        output = q.new_zeros(q.shape)
        for start, end, two_way in self.spans:
            output[start:end] = sequence_attention(
                q[start:end], k[start:end], v[start:end], self.scale, two_way
            )
        return output.reshape_as(query)
