"""Synthetic MQAR + Streaming Key-Overwrite benchmark for recurrent-state quantization.

Why this task?
Standard short-context perplexity hides recurrent-state quantization collapse.
In Multi-Query Associative Recall (MQAR) with long distractor gaps and *key overwrites*,
the Gated DeltaNet matrix state must:
1. Selectively erase stale associations (delta rule write gate ``beta``).
2. Preserve old keys across many subsequent quantization steps (decay gate ``alpha``).
3. Maintain directional separation between superposed key-value outer products.

Naive RTN quantization compounds rounding errors at every distractor token, eroding old
values and corrupting overwritten slots — exposing the exact failure mode StateQAT fixes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from stateqat.losses import log_spaced_indices
from stateqat.models.hybrid import HybridLanguageModel


@dataclass
class MQARConfig:
    """Configuration for Multi-Query Associative Recall + Streaming Overwrite sequences."""

    vocab_size: int = 128
    num_keys: int = 32
    num_values: int = 32
    pairs_per_seq: int = 6
    overwrite_pairs: int = 2
    seq_len: int = 96
    seed: int = 42

    def __post_init__(self) -> None:
        # Token layout:
        #   0: PAD
        #   1: SEP (between write phase and query phase)
        #   2: QUERY marker
        #   3 .. 3+num_keys-1: KEY tokens
        #   3+num_keys .. 3+num_keys+num_values-1: VALUE tokens
        #   remaining: DISTRACTOR tokens
        min_vocab = 3 + self.num_keys + self.num_values + 4
        if self.vocab_size < min_vocab:
            raise ValueError(f"vocab_size={self.vocab_size} < minimum {min_vocab}")
        self.key_offset = 3
        self.val_offset = 3 + self.num_keys
        self.distractor_offset = self.val_offset + self.num_values
        needed_len = 2 * (self.pairs_per_seq + self.overwrite_pairs) + 1 + 2 * self.pairs_per_seq
        if self.seq_len < needed_len:
            raise ValueError(f"seq_len={self.seq_len} < minimum {needed_len}")


def generate_mqar_batch(
    batch_size: int,
    cfg: MQARConfig,
    generator: torch.Generator | None = None,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate a batch of ``(input_ids, labels, is_overwrite_query)``.

    Labels are ``-100`` everywhere except immediately before each VALUE target in the
    query phase (causal next-token prediction).
    """
    inputs = torch.randint(
        cfg.distractor_offset,
        cfg.vocab_size,
        (batch_size, cfg.seq_len),
        generator=generator,
        dtype=torch.long,
    )
    labels = torch.full((batch_size, cfg.seq_len), -100, dtype=torch.long)
    overwrite_mask = torch.zeros((batch_size, cfg.seq_len), dtype=torch.bool)

    write_end = cfg.seq_len - (1 + 2 * cfg.pairs_per_seq)
    num_writes = cfg.pairs_per_seq + cfg.overwrite_pairs

    for b in range(batch_size):
        # Sample distinct keys and initial values
        keys = torch.randperm(cfg.num_keys, generator=generator)[: cfg.pairs_per_seq] + cfg.key_offset
        vals = (
            torch.randint(0, cfg.num_values, (cfg.pairs_per_seq,), generator=generator)
            + cfg.val_offset
        )
        mapping = {int(keys[i]): int(vals[i]) for i in range(cfg.pairs_per_seq)}

        # Choose which keys get overwritten later in the stream
        overwrite_idxs = torch.randperm(cfg.pairs_per_seq, generator=generator)[: cfg.overwrite_pairs]
        overwrite_keys = {int(keys[i]) for i in overwrite_idxs.tolist()}

        # Build chronological write events: all initial pairs first, then overwrites
        events: list[tuple[int, int]] = [(int(keys[i]), int(vals[i])) for i in range(cfg.pairs_per_seq)]
        for idx in overwrite_idxs.tolist():
            k_id = int(keys[idx])
            new_v = int(torch.randint(0, cfg.num_values, (1,), generator=generator).item()) + cfg.val_offset
            # Guarantee actual value change on overwrite so stale memory gives wrong answer!
            if new_v == mapping[k_id]:
                new_v = cfg.val_offset + ((new_v - cfg.val_offset + 1) % cfg.num_values)
            mapping[k_id] = new_v
            events.append((k_id, new_v))

        # Place write pairs at strictly increasing, spaced positions (with distractor gaps)
        slot_starts = torch.randperm(write_end // 2, generator=generator)[:num_writes]
        slot_starts, _ = torch.sort(slot_starts)
        for ev_idx, slot in enumerate(slot_starts.tolist()):
            pos = slot * 2
            k_id, v_id = events[ev_idx]
            inputs[b, pos] = k_id
            inputs[b, pos + 1] = v_id

        # Separator + shuffled queries at the end of the sequence
        q_pos = write_end
        inputs[b, q_pos] = 1  # SEP
        q_order = torch.randperm(cfg.pairs_per_seq, generator=generator)
        for qi, k_idx in enumerate(q_order.tolist()):
            pos = q_pos + 1 + 2 * qi
            k_id = int(keys[k_idx])
            inputs[b, pos] = k_id
            # Predict the current mapped value at position pos -> target sits at labels[b, pos]
            labels[b, pos] = mapping[k_id]
            # Place a neutral QUERY token at pos+1 so next key starts cleanly
            inputs[b, pos + 1] = 2
            if k_id in overwrite_keys:
                overwrite_mask[b, pos] = True

    return inputs.to(device), labels.to(device), overwrite_mask.to(device)


@torch.no_grad()
def evaluate_against_teacher(
    model: HybridLanguageModel,
    teacher: HybridLanguageModel,
    eval_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    num_drift_points: int = 8,
) -> dict[str, Any]:
    """Evaluate accuracy, NLL, excess NLL vs teacher, and position-wise state drift."""
    model.eval()
    teacher.eval()

    seq_len = eval_batches[0][0].shape[1]
    drift_steps = log_spaced_indices(seq_len, num_points=num_drift_points)
    num_lin = model.config.num_linear_layers

    correct = 0
    total = 0
    ow_correct = 0
    ow_total = 0
    nll_sum = 0.0
    t_nll_sum = 0.0
    # Accumulate relative Frobenius drift per tracked step across batches and linear layers
    drift_accum = [0.0 for _ in drift_steps]
    drift_count = 0

    for input_ids, labels, ow_mask in eval_batches:
        out_q = model(input_ids, labels=labels, record_steps=drift_steps)
        out_t = teacher(input_ids, labels=labels, record_steps=drift_steps)

        logits_q = out_q["logits"].float()
        logits_t = out_t["logits"].float()
        valid = labels != -100
        n_tok = int(valid.sum().item())
        if n_tok > 0:
            preds = logits_q.argmax(dim=-1)
            correct += int(((preds == labels) & valid).sum().item())
            total += n_tok
            ow_valid = valid & ow_mask
            ow_correct += int(((preds == labels) & ow_valid).sum().item())
            ow_total += int(ow_valid.sum().item())
            nll_sum += float(
                F.cross_entropy(logits_q[valid], labels[valid], reduction="sum").item()
            )
            t_nll_sum += float(
                F.cross_entropy(logits_t[valid], labels[valid], reduction="sum").item()
            )

        snaps_q = out_q["state_snapshots"]
        snaps_t = out_t["state_snapshots"]
        if snaps_q and snaps_t and len(snaps_q) == num_lin * len(drift_steps):
            for s_idx in range(len(drift_steps)):
                step_rel = 0.0
                for l_idx in range(num_lin):
                    flat_idx = l_idx * len(drift_steps) + s_idx
                    sq = snaps_q[flat_idx].float()
                    sf = snaps_t[flat_idx].float()
                    diff = (sq - sf).reshape(-1, sq.shape[-2] * sq.shape[-1]).pow(2).sum(dim=-1)
                    ref = sf.reshape(-1, sf.shape[-2] * sf.shape[-1]).pow(2).sum(dim=-1) + 1e-6
                    step_rel += float((diff / ref).mean().item())
                drift_accum[s_idx] += step_rel / num_lin
            drift_count += 1

    mean_nll = nll_sum / max(total, 1)
    mean_t_nll = t_nll_sum / max(total, 1)
    drift_curve = [round(v / max(drift_count, 1), 6) for v in drift_accum]

    return {
        "accuracy": round(correct / max(total, 1), 4),
        "overwrite_accuracy": round(ow_correct / max(ow_total, 1), 4),
        "nll": round(mean_nll, 4),
        "teacher_nll": round(mean_t_nll, 4),
        "excess_nll": round(mean_nll - mean_t_nll, 4),
        "drift_steps": drift_steps,
        "state_rel_mse_curve": drift_curve,
        "final_state_rel_mse": drift_curve[-1] if drift_curve else 0.0,
    }
