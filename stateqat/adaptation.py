"""Targeted gate-only & LoRA adaptation utilities for StateQAT."""

from __future__ import annotations

import copy
import math
from collections.abc import Iterable

import torch
from torch import nn

from stateqat.config import StateQuantConfig
from stateqat.models.gated_deltanet import GatedDeltaNetLayer
from stateqat.models.hybrid import HybridLanguageModel


class LoRALinear(nn.Module):
    """Minimal, mergeable LoRA wrapper for ``nn.Linear`` (zero external deps)."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0) -> None:
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)

        self.rank = rank
        self.scaling = alpha / float(rank)
        device = base.weight.device
        dtype = base.weight.dtype

        self.lora_a = nn.Parameter(torch.empty((rank, base.in_features), device=device, dtype=dtype))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, rank), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        delta = (x @ self.lora_a.t()) @ self.lora_b.t()
        return base_out + self.scaling * delta

    def merge(self) -> nn.Linear:
        """Fold LoRA delta into the base ``nn.Linear`` weight with zero runtime overhead."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            delta = (self.lora_b @ self.lora_a) * self.scaling
            merged.weight.copy_(self.base.weight + delta)
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias)
        return merged


def clone_frozen_teacher(model: HybridLanguageModel) -> HybridLanguageModel:
    """Create a deep-copied FP32 teacher with recurrent-state quantization disabled."""
    teacher = copy.deepcopy(model)
    teacher.set_state_quant_config(StateQuantConfig(enabled=False, fmt="none", bits=16, kv_bits=16))
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def prepare_for_stateqat(
    model: nn.Module,
    quant_config: StateQuantConfig,
    adapt_gates: bool = True,
    adapt_scales: bool = True,
    use_lora: bool = False,
    lora_rank: int = 8,
    lora_alpha: float = 16.0,
    lora_targets: Iterable[str] = ("q_proj", "k_proj", "v_proj", "o_proj"),
) -> dict[str, int | float]:
    """Configure a hybrid model for StateQAT by freezing non-recurrent parameters.

    Enables gradients only on:
    - Recurrence gate projections (`a_proj`, `b_proj`, `A_log`, `dt_bias`) when ``adapt_gates=True``.
    - Quantizer clip scales (`log_clip_scale`, `ef_logit`) when ``adapt_scales=True``.
    - Optional LoRA adapters on linear-layer projections when ``use_lora=True``.
    """
    if isinstance(model, HybridLanguageModel):
        model.set_state_quant_config(quant_config)

    for p in model.parameters():
        p.requires_grad_(False)

    target_set = set(lora_targets)
    gate_names = ("a_proj", "b_proj", "A_log", "dt_bias")

    for module in model.modules():
        if isinstance(module, GatedDeltaNetLayer):
            if adapt_gates:
                for gname in gate_names:
                    attr = getattr(module, gname, None)
                    if isinstance(attr, nn.Parameter):
                        attr.requires_grad_(True)
                    elif isinstance(attr, nn.Module):
                        for p in attr.parameters():
                            p.requires_grad_(True)

            if adapt_scales:
                for p in module.state_quantizer.parameters():
                    p.requires_grad_(True)

            if use_lora:
                for tname in target_set:
                    child = getattr(module, tname, None)
                    if isinstance(child, nn.Linear):
                        setattr(module, tname, LoRALinear(child, rank=lora_rank, alpha=lora_alpha))

    return summarize_trainable_params(model)


def merge_lora_adapters(model: nn.Module) -> int:
    """Merge all ``LoRALinear`` wrappers back into standard ``nn.Linear`` layers."""
    count = 0
    for module in model.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, name, child.merge())
                count += 1
    return count


def summarize_trainable_params(model: nn.Module) -> dict[str, int | float]:
    total = 0
    trainable = 0
    gates = 0
    scales = 0
    lora = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
            if any(k in name for k in ("a_proj", "b_proj", "A_log", "dt_bias")):
                gates += n
            elif any(k in name for k in ("log_clip_scale", "ef_logit")):
                scales += n
            elif "lora_" in name:
                lora += n
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": round(100.0 * trainable / max(total, 1), 3),
        "gate_params": gates,
        "scale_params": scales,
        "lora_params": lora,
    }
