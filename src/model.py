"""IRMA's shared token embedding and Transformer.

Forecasting: time | horizon | value | channel; causal, isolated requests.
Classification: time | value | channel; bidirectional channel-wise max readout.
Parameter names retain the research implementation's checkpoint layout.
"""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

from .components import (
    FourierFeatures,
    FeedForward,
    compute_freqs_cis,
    apply_rotary_emb,
    rotary_frequencies,
    channel_max_pool_observations,
    one_token_causal,
    bidirectional_padding,
)

compiled_attention = torch.compile(flex_attention)
BASE_WIDTH = 32


class ChannelHead(nn.Module):
    """Linear C*D -> 1 head with 1/C channel scaling."""

    def __init__(self, width, channels, reference):
        super().__init__()
        # muP: start the classification readout at zero, like the other output heads.
        self.weight = nn.Parameter(reference.new_zeros((1, width * channels)))
        self.channels = channels

    def forward(self, x):
        return F.linear(x, self.weight) / self.channels


class Attention(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.heads = params.n_head
        self.head_dim = params.d_model // params.n_head
        self.x_q = nn.Linear(params.d_model, params.d_model, bias=False)
        self.x_kv = nn.Linear(params.d_model, 2 * params.d_model, bias=False)
        self.xo = nn.Linear(params.d_model, params.d_model, bias=False)
        # muP: attention scores scale as 1/head_dim, with a constant base-width gain.
        self.scale = BASE_WIDTH**0.5 / self.head_dim

    def forward(self, x, rotations, mask, backend):
        batch, length, width = x.shape
        q = self.x_q(x).view(batch, length, self.heads, self.head_dim)
        k, v = self.x_kv(x).chunk(2, dim=-1)
        k = k.view_as(q)
        v = v.view_as(q)
        q, k = apply_rotary_emb(q, k, rotations)
        q, k, v = (a.transpose(1, 2).contiguous() for a in (q, k, v))
        if backend == "flex":
            out = compiled_attention(q, k, v, block_mask=mask, enable_gqa=True, scale=self.scale)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask, enable_gqa=True, scale=self.scale
            )
        return self.xo(out.transpose(1, 2).contiguous().view(batch, length, width))


class TransformerBlock(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.attention_norm = nn.RMSNorm(params.d_model)
        self.attention = Attention(params)
        self.ffn_norm = nn.RMSNorm(params.d_model)
        self.feed_forward = FeedForward(params)

    def forward(self, x, rotations, mask, backend):
        x = x + self.attention(self.attention_norm(x), rotations, mask, backend)
        return x + self.feed_forward(self.ffn_norm(x))


class Transformer(nn.Module):
    def __init__(self, params):
        super().__init__()
        self.params = params
        self.num_layers = nn.ModuleList(TransformerBlock(params) for _ in range(params.num_layers))
        self.final_norm = nn.RMSNorm(params.d_model)
        self.final_ffn = nn.Linear(params.d_model, params.vocab_size, bias=False)
        self.register_buffer(
            "rope_inv_freq", rotary_frequencies(params.d_model // params.n_head), persistent=False
        )
        self.rope_log_beta = nn.Parameter(torch.zeros_like(self.rope_inv_freq))

    def forward(self, tokens, times, sequence_id, requests, groups, classification, backend):
        mask_fn = (
            bidirectional_padding(sequence_id)
            if classification
            else one_token_causal(sequence_id, requests, groups)
        )
        length = len(tokens)
        if backend == "flex":
            mask = create_block_mask(
                mask_fn,
                B=None,
                H=None,
                Q_LEN=length,
                KV_LEN=length,
                device=str(tokens.device),
                _compile=not (classification and length <= 128),
            )
        else:
            indices = torch.arange(length, device=tokens.device)
            mask = mask_fn(None, None, indices[:, None], indices[None, :])
        with torch.autocast(tokens.device.type, enabled=False):
            frequencies = self.rope_inv_freq.float() * self.rope_log_beta.float().exp()
        rotations = compute_freqs_cis(times.float(), frequencies)
        x = tokens.unsqueeze(0)
        for layer in self.num_layers:
            x = layer(x, rotations, mask, backend)
        return x[0]


class IRMA(nn.Module):
    def __init__(self, config, vocabulary):
        super().__init__()
        self.config = config
        self.classification = config["task"] != "forecast"
        self.l_total = config["window"]
        width = config["width"]
        if self.classification:
            d_label = width // 3
            rest = width - d_label
            d_time = rest // 2 - (rest // 2) % 2
            d_value = rest - d_time
            if d_value % 2:
                d_value -= 1
                d_label += 1
        else:
            d_time = d_value = d_label = width // 4
        self.d_dynamic = d_value
        self.register_buffer(
            "discrete_labels",
            torch.tensor(
                [vocabulary["label"][name] for name in vocabulary["discrete_dynamic_labels"]]
            ),
            persistent=False,
        )
        self.embedding_value_time = FourierFeatures(d_time)
        self.embedding_value_value = FourierFeatures(d_value)
        self.embedding_value_value_discrete = nn.Embedding(
            len(vocabulary["discrete_dynamic_values"]), d_value
        )
        self.embedding_label = nn.Embedding(len(vocabulary["label"]), d_label)
        if not self.classification:
            self.embedding_value_horizon = FourierFeatures(d_time)
            self.embedding_no_horizon = nn.Parameter(torch.randn(d_time))
        self.embedding_value_mask = nn.Parameter(torch.zeros(d_value))
        nn.init.normal_(self.embedding_value_mask, std=0.02)
        params = SimpleNamespace(
            d_model=width,
            num_layers=config["layers"],
            n_head=config["heads"],
            vocab_size=1 if self.classification else config["bins"],
        )
        self.transformer_decoder = Transformer(params)
        if self.classification:
            channels = sorted(
                v for k, v in vocabulary["label"].items() if k not in vocabulary["static_labels"]
            )
            decoder = self.transformer_decoder
            decoder.register_buffer("pool_channel_ids", torch.tensor(channels))
            decoder.final_ffn = ChannelHead(width, len(channels), decoder.final_ffn.weight)

    def add_ssl_head(self, device):
        """Create the classification-only SSL head without advancing either RNG."""
        devices = [device.index] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            head = nn.Linear(self.config["width"], self.config["bins"], bias=False, device=device)
            # muP: initialize the auxiliary value readout at zero as well.
            nn.init.zeros_(head.weight)
        self.reconstruction_final_ffn = head

    def embed(self, dynamic, horizons, hidden, requests):
        channels = dynamic[:, 2]
        dtype = (
            torch.get_autocast_dtype("cuda")
            if torch.is_autocast_enabled()
            else self.embedding_value_value.weight.dtype
        )
        time = self.embedding_value_time(dynamic[:, 0] / self.l_total).to(dtype)
        hidden = hidden | requests
        discrete = torch.isin(channels, self.discrete_labels)
        continuous = ~discrete & ~hidden
        categories = discrete & ~hidden
        value = torch.empty(len(dynamic), self.d_dynamic, device=dynamic.device, dtype=dtype)
        value[continuous] = self.embedding_value_value(
            (dynamic[continuous, 1].clamp(-5, 5) + 5) / 10
        ).to(dtype)
        value[categories] = self.embedding_value_value_discrete(dynamic[categories, 1].int()).to(
            dtype
        )
        value[hidden] = self.embedding_value_mask.to(dtype)
        label = self.embedding_label(channels.int())
        if self.classification:
            return torch.cat([time, value, label], dim=1)
        horizon = torch.where(
            requests[:, None],
            self.embedding_value_horizon(horizons / self.l_total).to(dtype),
            self.embedding_no_horizon.to(dtype)[None, :],
        )
        return torch.cat([time, horizon, value, label], dim=1)

    def forward(self, dynamic, sequence_id, requests, horizons, groups, hidden, backend="flex"):
        tokens = self.embed(dynamic, horizons, hidden, requests)
        decoder = self.transformer_decoder
        states = decoder(
            tokens, dynamic[:, 0], sequence_id, requests, groups, self.classification, backend
        )
        # muP: divide every output head's logits by the model-to-base width ratio.
        divisor = self.config["width"] / BASE_WIDTH
        if not self.classification:
            return decoder.final_ffn(decoder.final_norm(states[hidden].contiguous())) / divisor
        count = len(torch.unique_consecutive(sequence_id))
        pooled = channel_max_pool_observations(
            states, sequence_id, ~requests, count, dynamic[:, 2], decoder.pool_channel_ids
        )
        logits = (
            decoder.final_ffn(decoder.final_norm(pooled).flatten(1)).squeeze(-1).float() / divisor
        )
        # During evaluation there are no hidden observations: no SSL work is needed.
        ssl = (
            self.reconstruction_final_ffn(decoder.final_norm(states[hidden].contiguous())) / divisor
        )
        return logits, ssl
