"""Reusable training loops for hybrid model pretraining and StateQAT adaptation."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from stateqat.adaptation import clone_frozen_teacher, prepare_for_stateqat
from stateqat.config import StateQuantConfig
from stateqat.losses import StateQATLoss, log_spaced_indices
from stateqat.models.hybrid import HybridLanguageModel


def _cosine_lr(step: int, total_steps: int, base_lr: float, min_ratio: float = 0.1) -> float:
    if total_steps <= 1:
        return base_lr
    progress = min(max(step / float(total_steps - 1), 0.0), 1.0)
    return base_lr * (min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def pretrain_hybrid(
    model: HybridLanguageModel,
    batch_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    steps: int = 300,
    batch_size: int = 16,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    log_every: int = 50,
) -> list[dict[str, float]]:
    """Train a clean FP32 hybrid Gated DeltaNet model on streaming sequence data."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict[str, float]] = []

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        input_ids, labels, _ = batch_fn(batch_size)
        opt.zero_grad(set_to_none=True)
        out = model(input_ids, labels=labels)
        loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        if step % log_every == 0 or step == steps - 1:
            rec = {"step": step, "loss": round(float(loss.item()), 4), "lr": round(cur_lr, 6)}
            history.append(rec)

    return history


def run_stateqat_adaptation(
    base_model: HybridLanguageModel,
    quant_config: StateQuantConfig,
    batch_fn: Callable[[int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    steps: int = 120,
    batch_size: int = 16,
    lr: float = 8e-3,
    grad_clip: float = 1.0,
    kl_weight: float = 1.0,
    state_weight: float = 2.5,
    cosine_weight: float = 0.5,
    ce_weight: float = 0.25,
    num_snapshot_steps: int = 6,
    adapt_gates: bool = True,
    adapt_scales: bool = True,
    use_lora: bool = False,
    lora_rank: int = 4,
    teacher: HybridLanguageModel | None = None,
) -> tuple[HybridLanguageModel, dict[str, Any]]:
    """Clone ``base_model``, attach StateQAT, and run gate-only distillation."""
    import copy

    teacher_model = teacher if teacher is not None else clone_frozen_teacher(base_model)
    student = copy.deepcopy(base_model)
    param_summary = prepare_for_stateqat(
        student,
        quant_config=quant_config,
        adapt_gates=adapt_gates,
        adapt_scales=adapt_scales,
        use_lora=use_lora,
        lora_rank=lora_rank,
    )

    trainable = [p for p in student.parameters() if p.requires_grad]
    if not trainable:
        raise ValueError("No trainable parameters selected for StateQAT.")

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
    criterion = StateQATLoss(
        kl_weight=kl_weight,
        state_weight=state_weight,
        cosine_weight=cosine_weight,
        ce_weight=ce_weight,
    )

    student.train()
    history: list[dict[str, float]] = []

    for step in range(steps):
        cur_lr = _cosine_lr(step, steps, lr)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        input_ids, labels, _ = batch_fn(batch_size)
        snap_steps = log_spaced_indices(input_ids.shape[1], num_points=num_snapshot_steps)

        with torch.no_grad():
            out_t = teacher_model(input_ids, record_steps=snap_steps)

        opt.zero_grad(set_to_none=True)
        out_s = student(input_ids, record_steps=snap_steps)
        loss, metrics = criterion(
            student_logits=out_s["logits"],
            teacher_logits=out_t["logits"],
            student_states=out_s["state_snapshots"],
            teacher_states=out_t["state_snapshots"],
            labels=labels,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        opt.step()

        if step % max(steps // 6, 1) == 0 or step == steps - 1:
            metrics["step"] = step
            metrics["lr"] = round(cur_lr, 6)
            history.append({k: round(v, 5) if isinstance(v, float) else v for k, v in metrics.items()})

    return student, {"param_summary": param_summary, "history": history}
