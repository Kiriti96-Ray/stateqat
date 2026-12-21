"""Configuration dataclasses for StateQAT and hybrid linear-attention models.

The field naming in ``HybridModelConfig`` intentionally mirrors Hugging Face's
``qwen3_5`` / ``Qwen3_5TextConfig`` conventions so checkpoints and metadata map
cleanly between local research runs and production hybrid models.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any, Literal

QuantFormat = Literal["none", "int", "fp4_e2m1", "mxfp4", "nvfp4"]
RoundingMode = Literal["nearest", "stochastic", "bdr", "error_feedback", "lrb"]
Granularity = Literal["per_row", "per_group", "per_head"]
QuantSchedule = Literal["every_step", "chunk_boundary"]


@dataclass
class StateQuantConfig:
    """Configuration for recurrent-state quantization and StateQAT adaptation.

    Attributes:
        enabled: Whether recurrent-state quantization is active.
        bits: Nominal bit-width per state element (2, 3, 4, 8, or 16 for disabled).
        fmt: Numeric representation: ``"int"``, ``"fp4_e2m1"``, ``"mxfp4"``, ``"nvfp4"``.
        granularity: Scaling scope (``"per_row"`` along K, ``"per_group"`` along V, ``"per_head"``).
        group_size: Group size when ``granularity == "per_group"`` (32 for MXFP4, 16 for NVFP4).
        rounding: Rounding/mitigation policy (``nearest``, ``stochastic``, ``bdr``,
            ``error_feedback``, or ``lrb``).
        schedule: When states are quantized during chunkwise scan (``every_step`` matches
            token-by-token decode exactly; ``chunk_boundary`` quantizes between chunks).
        bdr_tau: Margin ratio (fraction of step size) for Bounded Directional Rounding.
        error_feedback_decay: Carry coefficient ``eta`` in [0, 1] for residual error feedback.
        lrb_rank: Rank ``r`` for the Low-Rank Bypass baseline accumulator.
        learnable_scale: If True, attach a learnable per-head log clipping factor ``gamma``.
            Defaults to False because unconstrained clipping (< 1.0) causes the *Recurrent
            Contraction Trap* (compounding peak erosion at every requantization step).
        allow_contractive_clip: If False (default), clamp learned ``clip_scale >= 1.0``
            to prevent compounding peak shrinkage across long sequences.
        learnable_ef_decay: If True and rounding == error_feedback, learn ``eta`` per head.
        kv_bits: Optional bit-width for softmax KV-cache quantization in hybrid models (16 = off).
        kv_group_size: Group size for KV-cache quantization.
        eps: Numerical floor for scales.
    """

    enabled: bool = True
    bits: int = 4
    fmt: QuantFormat = "int"
    granularity: Granularity = "per_row"
    group_size: int = 32
    rounding: RoundingMode = "nearest"
    schedule: QuantSchedule = "every_step"
    bdr_tau: float = 0.35
    error_feedback_decay: float = 0.85
    lrb_rank: int = 2
    learnable_scale: bool = False
    allow_contractive_clip: bool = False
    learnable_ef_decay: bool = False
    kv_bits: int = 16
    kv_group_size: int = 32
    eps: float = 1e-6

    def __post_init__(self) -> None:
        if self.fmt in ("mxfp4", "nvfp4", "fp4_e2m1"):
            if self.bits != 4:
                raise ValueError(f"Format {self.fmt!r} requires bits=4, got {self.bits}.")
            if self.fmt == "mxfp4":
                self.group_size = 32
                self.granularity = "per_group"
            elif self.fmt == "nvfp4":
                self.group_size = 16
                self.granularity = "per_group"
        elif self.fmt == "int":
            if self.bits not in (2, 3, 4, 8, 16):
                raise ValueError(f"INT format supports bits in (2, 3, 4, 8, 16), got {self.bits}.")
        elif self.fmt == "none":
            self.enabled = False
        else:
            raise ValueError(f"Unsupported format: {self.fmt!r}")

        if self.rounding not in ("nearest", "stochastic", "bdr", "error_feedback", "lrb"):
            raise ValueError(f"Unsupported rounding mode: {self.rounding!r}")
        if self.granularity not in ("per_row", "per_group", "per_head"):
            raise ValueError(f"Unsupported granularity: {self.granularity!r}")
        if self.schedule not in ("every_step", "chunk_boundary"):
            raise ValueError(f"Unsupported schedule: {self.schedule!r}")
        if self.group_size <= 0:
            raise ValueError(f"group_size must be positive, got {self.group_size}.")
        if self.bdr_tau < 0.0 or self.bdr_tau > 0.5:
            raise ValueError(f"bdr_tau must be in [0.0, 0.5], got {self.bdr_tau}.")
        if self.error_feedback_decay < 0.0 or self.error_feedback_decay > 1.0:
            raise ValueError(
                f"error_feedback_decay must be in [0.0, 1.0], got {self.error_feedback_decay}."
            )
        if self.lrb_rank < 0:
            raise ValueError(f"lrb_rank must be >= 0, got {self.lrb_rank}.")
        if self.kv_bits not in (2, 3, 4, 8, 16):
            raise ValueError(f"kv_bits must be in (2, 3, 4, 8, 16), got {self.kv_bits}.")

    @property
    def active(self) -> bool:
        return self.enabled and self.fmt != "none" and self.bits < 16

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateQuantConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    def tag(self) -> str:
        """Compact human-readable identifier for logs and tables."""
        if not self.active:
            return "fp32"
        base = f"{self.fmt}{self.bits}" if self.fmt == "int" else self.fmt
        return f"{base}_{self.granularity}_{self.rounding}"


@dataclass
class HybridModelConfig:
    """Configuration for a 3:1 Gated DeltaNet + Full Softmax Attention hybrid LLM.

    Uses Qwen3.5-compatible linear-attention field names so StateQAT tooling can
    inspect and adapt Hugging Face ``qwen3_5`` configs directly.
    """

    model_type: str = "stateqat_hybrid_deltanet"
    vocab_size: int = 256
    hidden_size: int = 128
    intermediate_size: int = 384
    num_hidden_layers: int = 4
    full_attention_interval: int = 4
    layer_types: list[str] = field(default_factory=list)
    # Full softmax attention (GQA)
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 32
    rope_theta: float = 10000.0
    max_position_embeddings: int = 4096
    # Gated DeltaNet linear attention
    linear_num_key_heads: int = 4
    linear_num_value_heads: int = 4
    linear_key_head_dim: int = 32
    linear_value_head_dim: int = 32
    linear_conv_kernel_dim: int = 4
    use_short_conv: bool = True
    chunk_size: int = 32
    mamba_ssm_dtype: str = "float32"
    # Norms / regularization
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = True
    state_quant_config: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = [
                "full_attention" if (i + 1) % self.full_attention_interval == 0 else "linear_attention"
                for i in range(self.num_hidden_layers)
            ]
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"len(layer_types)={len(self.layer_types)} != num_hidden_layers={self.num_hidden_layers}"
            )
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads.")
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads.")

    @property
    def num_linear_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "linear_attention")

    @property
    def num_full_layers(self) -> int:
        return sum(1 for t in self.layer_types if t == "full_attention")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HybridModelConfig:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    def save_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> HybridModelConfig:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
