"""State-trajectory distillation and update-preservation losses for StateQAT."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn


def log_spaced_indices(seq_len: int, num_points: int = 8) -> list[int]:
    """Return sorted unique log-spaced timestep indices inside ``[0, seq_len - 1]``."""
    if seq_len <= 0:
        return []
    if seq_len <= num_points:
        return list(range(seq_len))
    pts = {0, seq_len - 1}
    for i in range(num_points):
        frac = i / max(num_points - 1, 1)
        idx = round(math.exp(frac * math.log(seq_len)) - 1.0)
        pts.add(min(max(idx, 0), seq_len - 1))
    return sorted(pts)


class StateQATLoss(nn.Module):
    """Combined objective for Quantization-Aware Gate Adaptation.

    Components:
        - ``kl_weight``: temperature-scaled KL divergence ``KL(p_teacher || p_student)``.
        - ``state_weight``: relative Frobenius drift across tracked linear-attention states:
          ``||S_q - S_fp||_F^2 / (||S_fp||_F^2 + eps)``.
        - ``cosine_weight``: directional mismatch ``1 - cos(S_q, S_fp)`` preserving
          key-value write directions even when magnitudes compress under low bits.
        - ``ce_weight``: optional supervised cross-entropy term on task tokens.
    """

    def __init__(
        self,
        kl_weight: float = 1.0,
        state_weight: float = 2.0,
        cosine_weight: float = 0.5,
        ce_weight: float = 0.2,
        temperature: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.kl_weight = kl_weight
        self.state_weight = state_weight
        self.cosine_weight = cosine_weight
        self.ce_weight = ce_weight
        self.temperature = temperature
        self.eps = eps

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
        student_states: Sequence[torch.Tensor] | None = None,
        teacher_states: Sequence[torch.Tensor] | None = None,
        labels: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        device = student_logits.device
        total = torch.zeros((), device=device, dtype=torch.float32)
        metrics: dict[str, float] = {}

        if teacher_logits is not None and self.kl_weight > 0.0:
            t = self.temperature
            log_p_s = F.log_softmax(student_logits.float() / t, dim=-1)
            p_t = F.softmax(teacher_logits.detach().float() / t, dim=-1)
            if labels is not None:
                valid = labels != ignore_index
                if valid.any():
                    kl = F.kl_div(log_p_s[valid], p_t[valid], reduction="batchmean") * (t * t)
                else:
                    kl = F.kl_div(log_p_s.reshape(-1, log_p_s.size(-1)), p_t.reshape(-1, p_t.size(-1)), reduction="batchmean") * (t * t)
            else:
                kl = F.kl_div(log_p_s.reshape(-1, log_p_s.size(-1)), p_t.reshape(-1, p_t.size(-1)), reduction="batchmean") * (t * t)
            total = total + self.kl_weight * kl
            metrics["kl"] = float(kl.detach().item())

        if student_states and teacher_states and (self.state_weight > 0.0 or self.cosine_weight > 0.0):
            if len(student_states) != len(teacher_states):
                raise ValueError(
                    f"State snapshot count mismatch: {len(student_states)} vs {len(teacher_states)}"
                )
            rel_terms: list[torch.Tensor] = []
            cos_terms: list[torch.Tensor] = []
            for s_q, s_fp in zip(student_states, teacher_states):
                sf = s_fp.detach().float()
                sq = s_q.float()
                # Flatten [K, V] per batch/head
                sf_flat = sf.reshape(-1, sf.shape[-2] * sf.shape[-1])
                sq_flat = sq.reshape(-1, sq.shape[-2] * sq.shape[-1])
                diff_sq = (sq_flat - sf_flat).pow(2).sum(dim=-1)
                ref_sq = sf_flat.pow(2).sum(dim=-1) + self.eps
                rel_terms.append((diff_sq / ref_sq).mean())
                if self.cosine_weight > 0.0:
                    cos = F.cosine_similarity(sq_flat, sf_flat, dim=-1, eps=self.eps)
                    cos_terms.append((1.0 - cos).mean())

            rel_loss = torch.stack(rel_terms).mean()
            total = total + self.state_weight * rel_loss
            metrics["state_rel_mse"] = float(rel_loss.detach().item())
            if cos_terms:
                cos_loss = torch.stack(cos_terms).mean()
                total = total + self.cosine_weight * cos_loss
                metrics["state_cos_loss"] = float(cos_loss.detach().item())

        if labels is not None and self.ce_weight > 0.0:
            ce = F.cross_entropy(
                student_logits.float().reshape(-1, student_logits.size(-1)),
                labels.reshape(-1),
                ignore_index=ignore_index,
            )
            total = total + self.ce_weight * ce
            metrics["ce"] = float(ce.detach().item())

        metrics["total"] = float(total.detach().item())
        return total, metrics
