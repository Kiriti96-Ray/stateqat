"""3:1 Hybrid Gated DeltaNet + Full Softmax GQA Attention Language Model."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from stateqat.config import HybridModelConfig, StateQuantConfig
from stateqat.models.gated_deltanet import GatedDeltaNetLayer
from stateqat.quantization import RecurrentStateQuantizer, fake_quant_kv_cache


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 4096, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.cos_cached.shape[0]:
            self._build_cache(seq_len)
        cos = self.cos_cached[:seq_len].to(device=device, dtype=dtype)
        sin = self.sin_cached[:seq_len].to(device=device, dtype=dtype)
        return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotated = torch.cat((-x2, x1), dim=-1)
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    return (x * cos) + (rotated * sin)


class FullGQAAttention(nn.Module):
    """Causal Grouped-Query Softmax Attention with optional fake KV-cache quantization."""

    def __init__(self, config: HybridModelConfig, kv_bits: int = 16, kv_group_size: int = 32) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.kv_bits = kv_bits
        self.kv_group_size = kv_group_size

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.rope = RotaryEmbedding(
            head_dim=self.head_dim,
            max_seq_len=config.max_position_embeddings,
            theta=config.rope_theta,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(seq_len, dtype=q.dtype, device=q.device)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        # Simulate quantized KV cache inside hybrid serving
        if self.kv_bits < 16:
            k = fake_quant_kv_cache(k, bits=self.kv_bits, group_size=self.kv_group_size)
            v = fake_quant_kv_cache(v, bits=self.kv_bits, group_size=self.kv_group_size)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class HybridBlock(nn.Module):
    def __init__(
        self,
        config: HybridModelConfig,
        layer_type: str,
        state_quant_config: StateQuantConfig | None = None,
    ) -> None:
        super().__init__()
        self.layer_type = layer_type
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if layer_type == "linear_attention":
            self.token_mixer = GatedDeltaNetLayer(config, state_quant_config=state_quant_config)
        elif layer_type == "full_attention":
            kv_bits = state_quant_config.kv_bits if state_quant_config is not None else 16
            kv_grp = state_quant_config.kv_group_size if state_quant_config is not None else 32
            self.token_mixer = FullGQAAttention(config, kv_bits=kv_bits, kv_group_size=kv_grp)
        else:
            raise ValueError(f"Unknown layer_type: {layer_type!r}")

        self.mlp = SwiGLU(config.hidden_size, config.intermediate_size)

    def forward(
        self,
        x: torch.Tensor,
        record_steps: list[int] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        h = self.input_layernorm(x)
        if self.layer_type == "linear_attention":
            attn_out, snaps, _ = self.token_mixer(h, record_steps=record_steps)
        else:
            attn_out = self.token_mixer(h)
            snaps = []
        x = x + attn_out
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x, snaps


class HybridLanguageModel(nn.Module):
    """3:1 Hybrid Gated DeltaNet + Full Softmax Attention causal language model."""

    def __init__(
        self,
        config: HybridModelConfig,
        state_quant_config: StateQuantConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        if state_quant_config is None and config.state_quant_config is not None:
            state_quant_config = StateQuantConfig.from_dict(config.state_quant_config)
        self.state_quant_config = state_quant_config or StateQuantConfig(enabled=False, fmt="none", bits=16)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                HybridBlock(config, layer_type=lt, state_quant_config=self.state_quant_config)
                for lt in config.layer_types
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_linear_layers(self) -> list[GatedDeltaNetLayer]:
        return [blk.token_mixer for blk in self.layers if isinstance(blk.token_mixer, GatedDeltaNetLayer)]

    def get_state_quantizers(self) -> list[RecurrentStateQuantizer]:
        return [layer.state_quantizer for layer in self.get_linear_layers()]

    def set_state_quant_config(self, cfg: StateQuantConfig) -> None:
        self.state_quant_config = cfg
        self.config.state_quant_config = cfg.to_dict()
        for blk in self.layers:
            if isinstance(blk.token_mixer, GatedDeltaNetLayer):
                blk.token_mixer.set_state_quant_config(cfg)
            elif isinstance(blk.token_mixer, FullGQAAttention):
                blk.token_mixer.kv_bits = cfg.kv_bits
                blk.token_mixer.kv_group_size = cfg.kv_group_size

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        record_steps: list[int] | None = None,
        ignore_index: int = -100,
    ) -> dict[str, Any]:
        x = self.embed_tokens(input_ids)
        all_snapshots: list[torch.Tensor] = []

        for blk in self.layers:
            x, snaps = blk(x, record_steps=record_steps)
            all_snapshots.extend(snaps)

        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                labels.reshape(-1),
                ignore_index=ignore_index,
            )

        return {
            "logits": logits,
            "loss": loss,
            "state_snapshots": all_snapshots,
        }
