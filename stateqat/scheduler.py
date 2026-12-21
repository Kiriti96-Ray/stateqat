"""Dual-memory budget scheduler for hybrid linear-attention + softmax-attention LLMs.

Jointly partitions a fixed inference memory budget (bytes) between:
1. Growing softmax KV cache across ``num_full_layers`` attention layers: O(batch * seq_len).
2. Fixed-size recurrent states across ``num_linear_layers`` Gated DeltaNet / SSM layers:
   O(batch * H_v * K * V), including quantization scales and optional error-feedback / LRB buffers.

Optionally accepts empirically measured excess-NLL distortion tables from StateQAT runs
to replace the default analytic prior.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelMemorySpec:
    """Memory-relevant architectural specification of a hybrid LLM."""

    name: str
    num_full_layers: int
    num_kv_heads: int
    kv_head_dim: int
    num_linear_layers: int
    linear_num_v_heads: int
    linear_k_dim: int
    linear_v_dim: int
    conv_kernel_dim: int = 4

    def kv_elements_per_batch_token(self) -> int:
        # Both K and V tensors per full-attention layer
        return self.num_full_layers * 2 * self.num_kv_heads * self.kv_head_dim

    def state_elements_per_batch(self) -> int:
        return self.num_linear_layers * self.linear_num_v_heads * self.linear_k_dim * self.linear_v_dim

    def state_scale_count_per_batch(self, granularity: str = "per_row", group_size: int = 32) -> int:
        if granularity == "per_head":
            return self.num_linear_layers * self.linear_num_v_heads
        if granularity == "per_row":
            return self.num_linear_layers * self.linear_num_v_heads * self.linear_k_dim
        if granularity == "per_group":
            groups = (self.linear_v_dim + group_size - 1) // group_size
            return self.num_linear_layers * self.linear_num_v_heads * self.linear_k_dim * groups
        raise ValueError(f"Unknown granularity: {granularity!r}")

    def conv_cache_bytes(self, batch_size: int, dtype_bytes: int = 2) -> int:
        # Tiny causal Conv1d rolling buffer per linear layer
        qkv_approx = self.linear_num_v_heads * (2 * self.linear_k_dim + self.linear_v_dim)
        return self.num_linear_layers * batch_size * qkv_approx * max(self.conv_kernel_dim - 1, 0) * dtype_bytes


# Presets grounded in standard 3:1 hybrid Gated DeltaNet layouts
MODEL_PRESETS: dict[str, ModelMemorySpec] = {
    "mini_hybrid_demo": ModelMemorySpec(
        name="MiniHybrid-Demo (4L 3:1)",
        num_full_layers=1,
        num_kv_heads=2,
        kv_head_dim=32,
        num_linear_layers=3,
        linear_num_v_heads=4,
        linear_k_dim=32,
        linear_v_dim=32,
    ),
    "qwen3_5_9b_like": ModelMemorySpec(
        name="Qwen3.5-9B-like (32L 3:1)",
        num_full_layers=8,
        num_kv_heads=4,
        kv_head_dim=256,
        num_linear_layers=24,
        linear_num_v_heads=32,
        linear_k_dim=128,
        linear_v_dim=128,
    ),
    "qwen3_5_27b_like": ModelMemorySpec(
        name="Qwen3.5-27B-like (64L 3:1)",
        num_full_layers=16,
        num_kv_heads=4,
        kv_head_dim=256,
        num_linear_layers=48,
        linear_num_v_heads=48,
        linear_k_dim=128,
        linear_v_dim=128,
    ),
}

# Prior excess-NLL (nats) estimates reflecting late-2026 hybrid quantization asymmetry:
# 4-bit KV cache is near-lossless while unadapted 4-bit recurrent state pays a larger penalty.
DEFAULT_KV_DISTORTION: dict[int, float] = {
    16: 0.0,
    8: 0.005,
    4: 0.035,
    3: 0.14,
    2: 0.65,
}

DEFAULT_STATE_DISTORTION: dict[tuple[int, str], float] = {
    (16, "none"): 0.0,
    (8, "rtn"): 0.012,
    (4, "rtn"): 0.95,
    (4, "error_feedback"): 0.18,
    (4, "stateqat"): 0.09,
    (3, "rtn"): 1.85,
    (3, "error_feedback"): 0.42,
    (3, "stateqat"): 0.24,
    (2, "rtn"): 3.40,
    (2, "error_feedback"): 1.10,
    (2, "stateqat"): 0.58,
}


@dataclass(frozen=True)
class BudgetAllocation:
    """Result returned by ``DualMemoryBudgetScheduler.solve``."""

    kv_bits: int
    state_bits: int
    state_mode: str
    kv_bytes: int
    state_bytes: int
    conv_bytes: int
    total_bytes: int
    budget_bytes: int
    predicted_excess_nll: float
    bf16_baseline_bytes: int
    savings_ratio: float
    decode_state_rw_bytes: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "kv_bits": self.kv_bits,
            "state_bits": self.state_bits,
            "state_mode": self.state_mode,
            "kv_mb": round(self.kv_bytes / (1024**2), 2),
            "state_mb": round(self.state_bytes / (1024**2), 2),
            "conv_mb": round(self.conv_bytes / (1024**2), 2),
            "total_mb": round(self.total_bytes / (1024**2), 2),
            "budget_mb": round(self.budget_bytes / (1024**2), 2),
            "predicted_excess_nll": round(self.predicted_excess_nll, 4),
            "bf16_baseline_mb": round(self.bf16_baseline_bytes / (1024**2), 2),
            "savings_ratio": round(self.savings_ratio, 2),
            "decode_state_rw_mb": round(self.decode_state_rw_bytes / (1024**2), 2),
        }


class DualMemoryBudgetScheduler:
    """Pareto solver allocating a fixed memory budget across KV cache and recurrent states."""

    def __init__(
        self,
        spec: ModelMemorySpec,
        kv_distortion: dict[int, float] | None = None,
        state_distortion: dict[tuple[int, str], float] | None = None,
        kv_group_size: int = 32,
        state_granularity: str = "per_row",
        state_group_size: int = 32,
        lrb_rank: int = 2,
    ) -> None:
        self.spec = spec
        self.kv_distortion = kv_distortion or dict(DEFAULT_KV_DISTORTION)
        self.state_distortion = state_distortion or dict(DEFAULT_STATE_DISTORTION)
        self.kv_group_size = kv_group_size
        self.state_granularity = state_granularity
        self.state_group_size = state_group_size
        self.lrb_rank = lrb_rank

    def compute_kv_bytes(self, batch_size: int, seq_len: int, kv_bits: int) -> int:
        n_elem = batch_size * seq_len * self.spec.kv_elements_per_batch_token()
        if kv_bits >= 16:
            return n_elem * 2
        data_bytes = (n_elem * kv_bits + 7) // 8
        # FP16 scale per group
        scale_bytes = ((n_elem + self.kv_group_size - 1) // self.kv_group_size) * 2
        return data_bytes + scale_bytes

    def compute_state_bytes(
        self,
        batch_size: int,
        state_bits: int,
        state_mode: str = "stateqat",
    ) -> int:
        n_elem = batch_size * self.spec.state_elements_per_batch()
        if state_bits >= 16 or state_mode == "none":
            # Full FP32 recurrent state (standard numerical-stability baseline)
            return n_elem * 4

        data_bytes = (n_elem * state_bits + 7) // 8
        scale_count = batch_size * self.spec.state_scale_count_per_batch(
            granularity=self.state_granularity,
            group_size=self.state_group_size,
        )
        scale_bytes = scale_count * (1 if state_mode == "mxfp4" else 2)
        extra_bytes = 0
        if state_mode == "error_feedback":
            extra_bytes = n_elem * 2  # FP16 residual carry matrix
        elif state_mode == "lrb":
            extra_bytes = (
                batch_size
                * self.spec.num_linear_layers
                * self.spec.linear_num_v_heads
                * (self.spec.linear_k_dim + self.spec.linear_v_dim)
                * self.lrb_rank
                * 2
            )
        return data_bytes + scale_bytes + extra_bytes

    def enumerate_candidates(
        self,
        batch_size: int,
        seq_len: int,
        allow_modes: tuple[str, ...] = ("none", "rtn", "error_feedback", "stateqat"),
        kv_bit_options: tuple[int, ...] = (16, 8, 4, 3, 2),
        state_bit_options: tuple[int, ...] = (16, 8, 4, 3, 2),
    ) -> list[dict[str, Any]]:
        conv_bytes = self.spec.conv_cache_bytes(batch_size)
        bf16_baseline = (
            self.compute_kv_bytes(batch_size, seq_len, 16)
            + self.compute_state_bytes(batch_size, 16, "none")
            + conv_bytes
        )
        rows: list[dict[str, Any]] = []
        for kb in kv_bit_options:
            kv_b = self.compute_kv_bytes(batch_size, seq_len, kb)
            kv_d = self.kv_distortion.get(kb, 0.0)
            for sb in state_bit_options:
                modes = ("none",) if sb >= 16 else tuple(m for m in allow_modes if m != "none")
                for mode in modes:
                    if (sb, mode) not in self.state_distortion:
                        continue
                    st_b = self.compute_state_bytes(batch_size, sb, mode)
                    total_b = kv_b + st_b + conv_bytes
                    st_d = self.state_distortion[(sb, mode)]
                    rows.append(
                        {
                            "kv_bits": kb,
                            "state_bits": sb,
                            "state_mode": mode,
                            "kv_bytes": kv_b,
                            "state_bytes": st_b,
                            "conv_bytes": conv_bytes,
                            "total_bytes": total_b,
                            "predicted_excess_nll": kv_d + st_d,
                            "bf16_baseline_bytes": bf16_baseline,
                            "savings_ratio": bf16_baseline / max(total_b, 1),
                            "decode_state_rw_bytes": 2 * st_b,
                        }
                    )
        return rows

    def solve(
        self,
        budget_bytes: int,
        batch_size: int,
        seq_len: int,
        allow_modes: tuple[str, ...] = ("none", "rtn", "error_feedback", "stateqat"),
    ) -> BudgetAllocation | None:
        """Select the allocation minimizing predicted excess NLL within ``budget_bytes``."""
        candidates = self.enumerate_candidates(batch_size, seq_len, allow_modes=allow_modes)
        feasible = [c for c in candidates if c["total_bytes"] <= budget_bytes]
        if not feasible:
            return None
        # Minimize distortion first, then break ties by lowest memory footprint
        best = min(feasible, key=lambda c: (c["predicted_excess_nll"], c["total_bytes"]))
        return BudgetAllocation(
            kv_bits=best["kv_bits"],
            state_bits=best["state_bits"],
            state_mode=best["state_mode"],
            kv_bytes=best["kv_bytes"],
            state_bytes=best["state_bytes"],
            conv_bytes=best["conv_bytes"],
            total_bytes=best["total_bytes"],
            budget_bytes=budget_bytes,
            predicted_excess_nll=best["predicted_excess_nll"],
            bf16_baseline_bytes=best["bf16_baseline_bytes"],
            savings_ratio=best["savings_ratio"],
            decode_state_rw_bytes=best["decode_state_rw_bytes"],
        )

    def max_context_length(
        self,
        budget_bytes: int,
        batch_size: int,
        kv_bits: int,
        state_bits: int,
        state_mode: str,
    ) -> int:
        """Compute the exact maximum sequence length fitting inside ``budget_bytes``."""
        fixed = self.compute_state_bytes(batch_size, state_bits, state_mode) + self.spec.conv_cache_bytes(
            batch_size
        )
        rem = budget_bytes - fixed
        if rem <= 0:
            return 0
        per_tok = self.compute_kv_bytes(batch_size, 1, kv_bits)
        if per_tok <= 0:
            return 0
        # Binary search to avoid rounding bias from group ceilings
        lo, hi = 0, max(1, rem // max(per_tok // 2, 1))
        while self.compute_kv_bytes(batch_size, hi, kv_bits) <= rem:
            hi *= 2
            if hi > 10_000_000:
                return hi
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.compute_kv_bytes(batch_size, mid, kv_bits) <= rem:
                lo = mid
            else:
                hi = mid - 1
        return lo
