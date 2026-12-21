"""Gated DeltaNet linear-attention layer with differentiable recurrent-state quantization.

Implements the exact gated delta rule recurrence (matching Qwen3.5 / ``flash-linear-attention``):
    g_t    = -exp(A_log) * softplus(a_t + dt_bias)   (<= 0 log decay)
    beta_t = sigmoid(b_t)                            (in (0, 1) write rate)
    S_t    = exp(g_t) * S_{t-1}
    delta  = v_t - S_t^T k_t
    S_t    = S_t + beta_t * outer(k_t, delta)
    o_t    = S_t^T q_t

followed by per-head RMSNorm and SwiGLU-style output gating ``silu(z_t)``.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from stateqat.config import HybridModelConfig, StateQuantConfig
from stateqat.quantization import QuantCarryState, RecurrentStateQuantizer


class _HeadRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        return (x.float() * torch.rsqrt(var + self.eps)).to(x.dtype) * self.weight


class GatedDeltaNetLayer(nn.Module):
    """Gated DeltaNet layer with pluggable ``RecurrentStateQuantizer``."""

    def __init__(
        self,
        config: HybridModelConfig,
        state_quant_config: StateQuantConfig | None = None,
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.k_dim = config.linear_key_head_dim
        self.v_dim = config.linear_value_head_dim
        self.num_v_per_k = self.num_v_heads // self.num_k_heads
        self.chunk_size = config.chunk_size
        self.use_short_conv = config.use_short_conv
        self.conv_kernel_dim = config.linear_conv_kernel_dim
        self.q_scale = self.k_dim**-0.5

        k_total = self.num_k_heads * self.k_dim
        v_total = self.num_v_heads * self.v_dim

        # Input projections
        self.q_proj = nn.Linear(self.hidden_size, k_total, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, k_total, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, v_total, bias=False)
        self.z_proj = nn.Linear(self.hidden_size, v_total, bias=False)  # Output gate

        # Recurrence gate projections (primary StateQAT adaptation targets!)
        self.a_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)
        self.b_proj = nn.Linear(self.hidden_size, self.num_v_heads, bias=False)

        # Initialize A_log so initial decay spans useful short-to-long memory horizons
        init_a = torch.linspace(0.05, 1.5, self.num_v_heads)
        self.A_log = nn.Parameter(torch.log(init_a))
        # Negative dt_bias encourages gentle initial decay (~0.95-0.99 retention)
        self.dt_bias = nn.Parameter(torch.full((self.num_v_heads,), -2.5))

        if self.use_short_conv:
            conv_dim = k_total * 2 + v_total
            self.short_conv = nn.Conv1d(
                in_channels=conv_dim,
                out_channels=conv_dim,
                kernel_size=self.conv_kernel_dim,
                padding=self.conv_kernel_dim - 1,
                groups=conv_dim,
                bias=False,
            )
        else:
            self.short_conv = None

        self.out_norm = _HeadRMSNorm(self.v_dim, eps=config.rms_norm_eps)
        self.o_proj = nn.Linear(v_total, self.hidden_size, bias=False)

        qcfg = state_quant_config if state_quant_config is not None else StateQuantConfig(enabled=False, fmt="none", bits=16)
        self.state_quantizer = RecurrentStateQuantizer(qcfg, num_heads=self.num_v_heads)

    def set_state_quant_config(self, cfg: StateQuantConfig) -> None:
        device = self.A_log.device
        self.state_quantizer = RecurrentStateQuantizer(cfg, num_heads=self.num_v_heads).to(device)

    def _compute_qkv_gates(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        z = self.z_proj(x)

        if self.short_conv is not None:
            k_tot = self.num_k_heads * self.k_dim
            v_tot = self.num_v_heads * self.v_dim
            qkv = torch.cat([q, k, v], dim=-1).transpose(1, 2)  # [B, C, T]
            qkv = self.short_conv(qkv)[..., :seq_len]
            qkv = F.silu(qkv).transpose(1, 2)
            q, k, v = torch.split(qkv, [k_tot, k_tot, v_tot], dim=-1)

        q = q.view(bsz, seq_len, self.num_k_heads, self.k_dim)
        k = k.view(bsz, seq_len, self.num_k_heads, self.k_dim)
        v = v.view(bsz, seq_len, self.num_v_heads, self.v_dim)
        z = z.view(bsz, seq_len, self.num_v_heads, self.v_dim)

        # L2 normalize q and k for bounded delta-rule eigenvalues (matches FLA/Qwen3.5)
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6) * self.q_scale
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)

        if self.num_v_per_k > 1:
            q = q.repeat_interleave(self.num_v_per_k, dim=2)
            k = k.repeat_interleave(self.num_v_per_k, dim=2)

        # Recurrence gates (FP32 for stability)
        a = self.a_proj(x).float()
        b = self.b_proj(x).float()
        a_scale = torch.exp(self.A_log.float().clamp(-6.0, 4.0)).view(1, 1, self.num_v_heads)
        g = -a_scale * F.softplus(a + self.dt_bias.float().view(1, 1, self.num_v_heads))
        # Clamp extremely negative log-decay to avoid underflow NaNs
        g = g.clamp(min=-10.0, max=0.0)
        beta = torch.sigmoid(b)
        return q, k, v.float(), z, g, beta

    def forward(
        self,
        x: torch.Tensor,
        initial_state: torch.Tensor | None = None,
        record_steps: list[int] | None = None,
        return_final_state: bool = False,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor | None]:
        bsz, seq_len, _ = x.shape
        orig_dtype = x.dtype
        q, k, v, z, g, beta = self._compute_qkv_gates(x)

        if initial_state is None:
            state = torch.zeros(
                bsz,
                self.num_v_heads,
                self.k_dim,
                self.v_dim,
                device=x.device,
                dtype=torch.float32,
            )
        else:
            state = initial_state.float()

        carry = QuantCarryState()
        qcfg = self.state_quantizer.cfg
        quant_active = qcfg.active
        quant_every_step = quant_active and (qcfg.schedule == "every_step")
        quant_chunk_boundary = quant_active and (qcfg.schedule == "chunk_boundary")
        record_set = set(record_steps) if record_steps else set()

        decay_all = torch.exp(g).unsqueeze(-1).unsqueeze(-1)  # [B, T, H, 1, 1]
        beta_all = beta.unsqueeze(-1).unsqueeze(-1)  # [B, T, H, 1, 1]
        outputs: list[torch.Tensor] = []
        snapshots: list[torch.Tensor] = []

        for t in range(seq_len):
            q_t = q[:, t]  # [B, H, K]
            k_t = k[:, t]  # [B, H, K]
            v_t = v[:, t]  # [B, H, V]

            # Exact gated delta rule: S = exp(g) * S; delta = v - S^T k; S += beta * k delta^T
            state = state * decay_all[:, t]
            sk = torch.matmul(k_t.unsqueeze(-2), state).squeeze(-2)  # [B, H, V]
            delta = v_t - sk
            state = state + (beta_all[:, t] * k_t.unsqueeze(-1)) * delta.unsqueeze(-2)

            if quant_every_step:
                state, carry = self.state_quantizer(state, carry=carry)
            elif quant_chunk_boundary and ((t + 1) % self.chunk_size == 0 or t == seq_len - 1):
                state, carry = self.state_quantizer(state, carry=carry)

            o_t = torch.matmul(q_t.unsqueeze(-2), state).squeeze(-2)  # [B, H, V]
            outputs.append(o_t)

            if t in record_set:
                snapshots.append(state)

        out = torch.stack(outputs, dim=1)  # [B, T, H, V]
        out = self.out_norm(out.to(orig_dtype)) * F.silu(z)
        out = out.reshape(bsz, seq_len, self.num_v_heads * self.v_dim)
        out = self.o_proj(out)

        return out, snapshots, (state if return_final_state else None)

    def reset_gate_biases(self, dt_bias_value: float = -2.5) -> None:
        with torch.no_grad():
            self.dt_bias.fill_(dt_bias_value)
            init_a = torch.linspace(0.05, 1.5, self.num_v_heads, device=self.A_log.device)
            self.A_log.copy_(torch.log(init_a))

    def num_state_elements_per_token_batch(self) -> int:
        return self.num_v_heads * self.k_dim * self.v_dim

    def extra_repr(self) -> str:
        return (
            f"k_heads={self.num_k_heads}, v_heads={self.num_v_heads}, "
            f"k_dim={self.k_dim}, v_dim={self.v_dim}, conv={self.use_short_conv}, "
            f"quant={self.state_quantizer.cfg.tag()}"
        )
