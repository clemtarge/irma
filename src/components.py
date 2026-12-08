"""Fourier/rotary features, SwiGLU and packed attention masks."""

from __future__ import annotations
import math
from typing import Tuple
import torch
from torch import nn
from torch.nn import functional as F
from torch.optim import lr_scheduler

F_MIN, F_MAX = 0.5, 256.0


class FourierFeatures(nn.Module):
    def __init__(self, cond_channels: int):
        super().__init__()
        assert cond_channels % 2 == 0
        freqs = torch.logspace(math.log10(F_MIN), math.log10(F_MAX), cond_channels // 2)
        self.register_buffer("weight", freqs.unsqueeze(0))

    def forward(
        self,
        input: torch.Tensor,  # shape: (T,), values in [0, 1]
    ) -> torch.Tensor:  # shape: (T, cond_channels)
        f = 2 * math.pi * input.unsqueeze(-1) @ self.weight
        return torch.cat([f.cos(), f.sin()], dim=-1)


def rotary_frequencies(dim: int, theta: float = 10000.0) -> torch.Tensor:
    """Angular frequencies for each pair of head features, shape (dim//2,)."""
    return 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))


def compute_freqs_cis(positions: torch.Tensor, inv_freq: torch.Tensor) -> torch.Tensor:
    """Continuous-time rotations, shape (*positions.shape, head_dim//2).

    Positions are timestamps, not lookup indices: fractional and negative values
    are supported without rounding or a table-length bound. Keep angles in FP32
    under mixed precision; the caller controls the timestamp units/scaling.
    """
    with torch.autocast(device_type=positions.device.type, enabled=False):
        angles = positions.float().unsqueeze(-1) * inv_freq.float()
        return torch.polar(torch.ones_like(angles), angles)


def apply_rotary_emb(
    xq: torch.Tensor,  # shape: (B, seqlen, nh, hd)
    xk: torch.Tensor,  # shape: (B, seqlen, nh, hd)
    freqs_cis: torch.Tensor,  # shape: (B, seqlen, hd//2) or (seqlen, hd//2)
) -> Tuple[torch.Tensor, torch.Tensor]:  # shape: (B, seqlen, nh, hd)
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = freqs_cis[..., None, :]
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


class FeedForward(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.hidden_dim = int(4 * params.d_model * 2 / 3)
        self.w1 = nn.Linear(params.d_model, self.hidden_dim, bias=False)
        self.w2 = nn.Linear(self.hidden_dim, params.d_model, bias=False)
        self.w3 = nn.Linear(params.d_model, self.hidden_dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,  # shape: (B, seqlen, d_model)
    ) -> torch.Tensor:  # shape: (B, seqlen, d_model)
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def channel_max_pool_observations(
    hidden, sequence_id, observed, n_records, channel_labels, channel_ids
):
    """Element-wise maxima per record/channel as [N, C, D].

    Exclude request tokens. Start at -inf so negative maxima are
    preserved, then replace absent channels with zeros. Pool in FP32.
    """
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        values = hidden[observed].float()
        channels = torch.searchsorted(channel_ids, channel_labels[observed].long().contiguous())
        n_channels = len(channel_ids)
        groups = sequence_id[observed].long() * n_channels + channels
        counts = torch.bincount(groups, minlength=n_records * n_channels)
        pooled = values.new_full((n_records * n_channels, hidden.shape[-1]), -torch.inf)
        pooled = pooled.scatter_reduce(
            0, groups[:, None].expand_as(values), values, reduce="amax", include_self=True
        )
        pooled = torch.where(counts[:, None] > 0, pooled, 0.0)
        return pooled.reshape(n_records, n_channels, -1).to(hidden.dtype)


def bidirectional_padding(sequence_id):
    """Allow all token pairs within each record; block other records.

    Classification observations are mutually visible, regardless of timestamp.
    """

    def mask_fn(b, h, q_idx, kv_idx):
        return sequence_id[q_idx] == sequence_id[kv_idx]

    return mask_fn


def one_token_causal(sequence_id, input_is_request_token, tokens_index):
    """Forecasting: causal observations and mutually isolated requests.

    Attention is always restricted to tokens from the same sequence. Within a sequence:

    - history query, history key: causal across timestamp groups; all history tokens at the
      same timestamp are mutually visible;
    - history query, request key: blocked;
    - request query, history key: visible only when the history key precedes the request;
    - request query, request key: self-attention only.

    Thus, requests use the history but cannot use one another. When a history token is a
    supervised target, its true value is replaced by the learned mask embedding before
    attention, so mutual visibility at one timestamp does not reveal that value.
    """

    def mask_fn(b, h, q_idx, kv_idx):
        same_sequence = sequence_id[q_idx] == sequence_id[kv_idx]
        same_group = tokens_index[q_idx] == tokens_index[kv_idx]
        is_query_request = input_is_request_token[q_idx]
        is_key_request = input_is_request_token[kv_idx]
        is_self = q_idx == kv_idx

        keys_mask = (q_idx >= kv_idx) | (same_group & ~is_query_request)
        keys_mask = torch.where(is_key_request, is_self, keys_mask)
        return keys_mask & same_sequence

    return mask_fn


class LinearWarmupInvSqrt(lr_scheduler.SequentialLR):
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int):
        w = max(warmup_steps, 1)
        warmup = lr_scheduler.LambdaLR(optimizer, lambda step: max(step, 1) / w)
        inv_sqrt = lr_scheduler.LambdaLR(optimizer, lambda step: (w / max((step + w), 1)) ** 0.5)
        super().__init__(optimizer, schedulers=[warmup, inv_sqrt], milestones=[w])
