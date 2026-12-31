"""Decoupled K/V fake quantization and custom DynamicCache for HuggingFace models.

Core idea:
    In Transformer self-attention, Keys (K) determine *where* to attend (dot-product
    scores before softmax), whereas Values (V) determine *what* information is
    aggregated. By overriding `DynamicCache.update()`, we can apply independent
    quantization bit-widths (k_bits vs. v_bits) to K and V tensors right before
    attention is computed.
"""

from __future__ import annotations

from typing import Any

import torch
from transformers.cache_utils import DynamicCache


def fake_quantize_asymmetric(
    x: torch.Tensor,
    bits: int | None,
    group_size: int = 64,
    granularity: str = "per_token",
) -> torch.Tensor:
    """Simulate uniform asymmetric min-max quantization (quantize -> dequantize).

    Args:
        x: Tensor of shape [batch, num_kv_heads, seq_len, head_dim].
        bits: Bit-width (e.g. 8, 4, 3, 2). If None or >= 16, returns x unchanged.
        group_size: Number of elements sharing one (min, scale) pair when
            granularity == "per_token". Must divide head_dim if > 0; otherwise
            quantizes across the entire head_dim.
        granularity:
            - "per_token": quantize along head_dim (online-friendly, each token independent).
            - "per_channel": quantize along seq_len (each feature channel shares scale).
    """
    if bits is None or bits >= 16:
        return x

    orig_dtype = x.dtype
    orig_shape = x.shape
    x_fp32 = x.float()
    qmax = float((1 << bits) - 1)

    if granularity == "per_token":
        head_dim = orig_shape[-1]
        if group_size > 0 and head_dim % group_size == 0:
            x_grouped = x_fp32.reshape(*orig_shape[:-1], head_dim // group_size, group_size)
            dim = -1
        else:
            x_grouped = x_fp32
            dim = -1

        x_min = x_grouped.amin(dim=dim, keepdim=True)
        x_max = x_grouped.amax(dim=dim, keepdim=True)
        scale = ((x_max - x_min) / qmax).clamp(min=1e-8)
        q = torch.round((x_grouped - x_min) / scale).clamp(0.0, qmax)
        deq = (q * scale + x_min).reshape(orig_shape)
        return deq.to(orig_dtype)

    if granularity == "per_channel":
        # Quantize along seq_len dimension (dim=-2)
        x_min = x_fp32.amin(dim=-2, keepdim=True)
        x_max = x_fp32.amax(dim=-2, keepdim=True)
        scale = ((x_max - x_min) / qmax).clamp(min=1e-8)
        q = torch.round((x_fp32 - x_min) / scale).clamp(0.0, qmax)
        deq = q * scale + x_min
        return deq.to(orig_dtype)

    raise ValueError(f"Unsupported granularity: {granularity}")


def effective_kv_compression_ratio(k_bits: int | None, v_bits: int | None) -> float:
    """Theoretical memory reduction ratio relative to FP16 (ignoring tiny scale overhead)."""
    kb = 16 if (k_bits is None or k_bits >= 16) else k_bits
    vb = 16 if (v_bits is None or v_bits >= 16) else v_bits
    return 32.0 / float(kb + vb)


class DecoupledQuantCache(DynamicCache):
    """DynamicCache subclass applying independent fake quantization to Keys and Values.

    Supports decoupling BOTH bit-width (k_bits vs. v_bits) AND quantization axis
    (k_granularity vs. v_granularity, e.g., K per-channel + V per-token).
    """

    def __init__(
        self,
        k_bits: int | None = None,
        v_bits: int | None = None,
        group_size: int = 64,
        granularity: str = "per_token",
        k_granularity: str | None = None,
        v_granularity: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.k_bits = k_bits
        self.v_bits = v_bits
        self.group_size = group_size
        self.k_granularity = k_granularity or granularity
        self.v_granularity = v_granularity or granularity

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q_key = fake_quantize_asymmetric(
            key_states,
            bits=self.k_bits,
            group_size=self.group_size,
            granularity=self.k_granularity,
        )
        q_val = fake_quantize_asymmetric(
            value_states,
            bits=self.v_bits,
            group_size=self.group_size,
            granularity=self.v_granularity,
        )
        return super().update(q_key, q_val, layer_idx, *args, **kwargs)
