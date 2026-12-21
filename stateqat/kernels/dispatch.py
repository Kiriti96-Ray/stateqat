"""Kernel dispatcher, roofline HBM traffic estimator, and CUDA/PyTorch parity check."""

from __future__ import annotations

from typing import Literal

import torch

from stateqat.config import StateQuantConfig
from stateqat.kernels.triton_deltanet_quant import TRITON_AVAILABLE, launch_triton_packed_decode
from stateqat.quantization import QuantCarryState, RecurrentStateQuantizer, pack_state, unpack_state


def has_triton_cuda() -> bool:
    """Return True if Triton is importable and a CUDA device is available."""
    return bool(TRITON_AVAILABLE and torch.cuda.is_available())


def gated_delta_decode_step(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
    quantizer: RecurrentStateQuantizer | None = None,
    carry: QuantCarryState | None = None,
    backend: Literal["auto", "pytorch", "triton"] = "auto",
) -> tuple[torch.Tensor, torch.Tensor, QuantCarryState]:
    """Execute one token step of the Gated DeltaNet recurrence.

    Equation (FP32 accumulation):
        ``S = exp(g) * S``
        ``delta = v - S^T k``
        ``S = S + beta * outer(k, delta)``
        ``o = S^T q``
        ``S = Q(S)`` (if quantizer is active)

    Args:
        q, k: ``[B, H, K]`` (assumed L2-normalized by caller)
        v: ``[B, H, V]``
        g: ``[B, H]`` log decay gate (<= 0)
        beta: ``[B, H]`` write gate in (0, 1)
        state: ``[B, H, K, V]`` dense state matrix
    """
    use_triton = False
    if backend == "triton":
        use_triton = True
    elif backend == "auto" and quantizer is not None and quantizer.cfg.active:
        cfg = quantizer.cfg
        use_triton = (
            has_triton_cuda()
            and q.is_cuda
            and cfg.fmt == "int"
            and cfg.bits in (4, 8)
            and cfg.granularity == "per_row"
            and cfg.rounding in ("nearest", "bdr")
            and not torch.is_grad_enabled()
        )

    if use_triton and quantizer is not None:
        cfg = quantizer.cfg
        packed = pack_state(state, cfg)
        packed_mat = packed.packed_data.view(state.shape[0], state.shape[1], state.shape[2], -1)
        scales_mat = packed.scales.view(state.shape[0], state.shape[1], state.shape[2])
        tau = cfg.bdr_tau if cfg.rounding == "bdr" else 0.0
        out = launch_triton_packed_decode(
            q,
            k,
            v,
            g,
            beta,
            packed_mat,
            scales_mat,
            bits=cfg.bits,
            bdr_tau=tau,
            eps=cfg.eps,
        )
        new_state = unpack_state(packed, dtype=state.dtype)
        return out.to(v.dtype), new_state, QuantCarryState(prev_state=new_state.detach())

    # Exact PyTorch reference (autograd-friendly for StateQAT training)
    orig_dtype = v.dtype
    qf = q.float()
    kf = k.float()
    vf = v.float()
    decay = torch.exp(g.float()).unsqueeze(-1).unsqueeze(-1)
    betaf = beta.float().unsqueeze(-1).unsqueeze(-1)

    s = state.float() * decay
    sk = torch.matmul(kf.unsqueeze(-2), s).squeeze(-2)
    delta = vf - sk
    s = s + (betaf * kf.unsqueeze(-1)) * delta.unsqueeze(-2)
    out = torch.matmul(qf.unsqueeze(-2), s).squeeze(-2)

    next_carry = carry if carry is not None else QuantCarryState()
    if quantizer is not None and quantizer.cfg.active:
        s, next_carry = quantizer(s, carry=next_carry)

    return out.to(orig_dtype), s.to(state.dtype), next_carry


def estimate_decode_hbm_bytes(
    batch_size: int,
    num_heads: int,
    k_dim: int,
    v_dim: int,
    bits: int,
    group_size: int = 32,
    granularity: str = "per_row",
    has_error_feedback: bool = False,
    lrb_rank: int = 0,
    fmt: str = "int",
) -> dict[str, int]:
    """Estimate HBM read+write traffic (bytes) per decode token per linear layer."""
    n_state = batch_size * num_heads * k_dim * v_dim
    state_bytes = (n_state * bits + 7) // 8
    if granularity == "per_row":
        num_scales = batch_size * num_heads * k_dim
    elif granularity == "per_group":
        num_scales = batch_size * num_heads * k_dim * ((v_dim + group_size - 1) // group_size)
    else:
        num_scales = batch_size * num_heads
    scale_elem_bytes = 1 if fmt == "mxfp4" else 2
    scale_bytes = num_scales * scale_elem_bytes
    extra_bytes = 0
    if has_error_feedback:
        extra_bytes += n_state * 2  # FP16 residual buffer read+write
    if lrb_rank > 0:
        extra_bytes += batch_size * num_heads * (k_dim + v_dim) * lrb_rank * 2
    # Single-token decode reads and writes state + scales + extras once
    single_pass = state_bytes + scale_bytes + extra_bytes
    return {
        "state_bytes": state_bytes,
        "scale_bytes": scale_bytes,
        "extra_bytes": extra_bytes,
        "read_write_bytes": 2 * single_pass,
        "fp32_read_write_bytes": 2 * n_state * 4,
    }


def verify_kernel_parity(
    batch_size: int = 2,
    num_heads: int = 4,
    k_dim: int = 32,
    v_dim: int = 32,
    bits: int = 4,
    bdr_tau: float = 0.0,
) -> dict[str, float]:
    """Compare Triton packed decode kernel against PyTorch reference on CUDA."""
    if not has_triton_cuda():
        raise RuntimeError("verify_kernel_parity requires CUDA + Triton.")

    torch.manual_seed(0)
    device = torch.device("cuda")
    q = torch.nn.functional.normalize(torch.randn(batch_size, num_heads, k_dim, device=device), dim=-1)
    k = torch.nn.functional.normalize(torch.randn(batch_size, num_heads, k_dim, device=device), dim=-1)
    v = torch.randn(batch_size, num_heads, v_dim, device=device)
    g = -torch.rand(batch_size, num_heads, device=device) * 0.1
    beta = torch.sigmoid(torch.randn(batch_size, num_heads, device=device))
    state0 = torch.randn(batch_size, num_heads, k_dim, v_dim, device=device) * 0.2

    cfg = StateQuantConfig(
        bits=bits,
        fmt="int",
        granularity="per_row",
        rounding="bdr" if bdr_tau > 0 else "nearest",
        bdr_tau=bdr_tau,
        learnable_scale=False,
    )
    quantizer = RecurrentStateQuantizer(cfg, num_heads=num_heads).to(device)
    s0_q, _ = quantizer(state0)

    out_ref, s_ref, _ = gated_delta_decode_step(q, k, v, g, beta, s0_q, quantizer, backend="pytorch")
    out_tri, s_tri, _ = gated_delta_decode_step(q, k, v, g, beta, s0_q, quantizer, backend="triton")

    return {
        "out_max_abs_err": float((out_ref - out_tri).abs().max().item()),
        "state_max_abs_err": float((s_ref - s_tri).abs().max().item()),
    }
