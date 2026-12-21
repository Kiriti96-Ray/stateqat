"""Recurrent-state quantizers, STE rounding modes, and true bit-packing.

Supports:
- Uniform signed INT2 / INT3 / INT4 / INT8 quantization (per-row, per-group, per-head).
- Floating-point FP4 E2M1 (generic, MXFP4 with power-of-two E8M0 scales / block=32,
  and NVFP4 with fine FP16/E4M3-clamped scales / block=16).
- Mitigation / rounding policies for head-to-head ablations against 2026 PTQ baselines:
  - ``nearest`` (RTN)
  - ``stochastic`` (unbiased stochastic rounding)
  - ``bdr`` (Bounded Directional Rounding)
  - ``error_feedback`` (clamped sigma-delta residual carry)
  - ``lrb`` (Low-Rank Bypass residual buffer)
- True uint8 bit-packing / unpacking with exact ``nbytes`` accounting.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from stateqat.config import StateQuantConfig

# Exact IEEE / OCP FP4 E2M1 signed codebook (index 0..15):
# indices 0..7 are positive [0, 0.5, 1, 1.5, 2, 3, 4, 6]
# indices 8..15 are negative mirrors [-0, -0.5, -1, -1.5, -2, -3, -4, -6]
FP4_E2M1_POS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
FP4_E2M1_LEVELS = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)
FP4_E2M1_MAX = 6.0


def _round_ste(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def _stochastic_round_ste(x: torch.Tensor) -> torch.Tensor:
    fl = torch.floor(x)
    prob = (x - fl).clamp(0.0, 1.0)
    rand_bit = torch.bernoulli(prob)
    return x + ((fl + rand_bit) - x).detach()


def _bdr_round_ste(
    x_scaled: torch.Tensor,
    prev_scaled: torch.Tensor | None,
    tau: float,
) -> torch.Tensor:
    """Bounded Directional Rounding (BDR).

    When a state update is smaller than ``tau`` quantization steps and standard
    nearest rounding would eliminate or reverse the direction of the update
    relative to ``prev_state``, nudge the rounded code by up to 1 step along
    the update direction.
    """
    q_rtn = torch.round(x_scaled)
    if prev_scaled is None or tau <= 0.0:
        return x_scaled + (q_rtn - x_scaled).detach()

    delta = x_scaled - prev_scaled
    small_update = (delta.abs() > 1e-7) & (delta.abs() < tau)
    # Check whether RTN erased or flipped the intended update direction
    q_delta = q_rtn - prev_scaled
    erased_or_reversed = (q_delta * delta) <= 0.0
    nudge = small_update & erased_or_reversed

    q_dir = torch.where(delta > 0, torch.ceil(x_scaled), torch.floor(x_scaled))
    q_out = torch.where(nudge, q_dir, q_rtn)
    return x_scaled + (q_out - x_scaled).detach()


_FP4_CACHE: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _quantize_fp4_e2m1_codes(x_norm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Map normalized values in [-6, 6] to E2M1 float values and 4-bit indices (0..15)."""
    sign = torch.signbit(x_norm)
    mag = x_norm.abs().clamp(max=FP4_E2M1_MAX)
    key = (x_norm.device, x_norm.dtype)
    cached = _FP4_CACHE.get(key)
    if cached is None:
        pos = torch.tensor(FP4_E2M1_POS, device=x_norm.device, dtype=x_norm.dtype)
        mids = torch.tensor(
            [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0],
            device=x_norm.device,
            dtype=x_norm.dtype,
        )
        cached = (pos, mids)
        _FP4_CACHE[key] = cached
    pos, mids = cached
    # bucketize returns 0..7
    idx_pos = torch.bucketize(mag, mids, right=False)
    val_pos = pos[idx_pos]
    val = torch.where(sign, -val_pos, val_pos)
    code = torch.where(sign & (idx_pos > 0), idx_pos + 8, idx_pos).to(torch.uint8)
    return val, code


def _compute_scales(
    x: torch.Tensor,
    cfg: StateQuantConfig,
    clip_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Compute broadcastable scales and reshaped view for quantization.

    Returns:
        ``(x_reshaped, scale, pad_len)`` where ``x_reshaped`` has shape
        ``(..., num_groups, group_len)`` (or ``(..., 1, elem_len)`` for per-row/head).
    """
    orig_shape = x.shape
    if len(orig_shape) < 2:
        raise ValueError(f"Expected tensor with >= 2 dims [..., K, V], got shape {orig_shape}.")

    eps = cfg.eps
    if cfg.fmt == "int":
        denom = float((1 << (cfg.bits - 1)) - 1)
    else:
        denom = FP4_E2M1_MAX

    pad_len = 0
    if cfg.granularity == "per_group":
        v_dim = orig_shape[-1]
        g = cfg.group_size
        rem = v_dim % g
        if rem != 0:
            pad_len = g - rem
            x = torch.nn.functional.pad(x, (0, pad_len))
        new_shape = orig_shape[:-1] + (x.shape[-1] // g, g)
        x_grp = x.reshape(new_shape)
        amax = x_grp.abs().amax(dim=-1, keepdim=True)
    elif cfg.granularity == "per_row":
        x_grp = x.unsqueeze(-2)  # [..., K, 1, V]
        amax = x_grp.abs().amax(dim=-1, keepdim=True)
    elif cfg.granularity == "per_head":
        x_grp = x.unsqueeze(-2)  # [..., K, 1, V]
        # Reduce over both K and V (dims -3 and -1)
        amax = x_grp.abs().amax(dim=(-3, -1), keepdim=True)
    else:
        raise ValueError(f"Unknown granularity: {cfg.granularity!r}")

    if clip_scale is not None:
        if clip_scale.ndim == 1 and x_grp.ndim >= 4 and clip_scale.shape[0] == x_grp.shape[-4]:
            cs_shape = [1] * x_grp.ndim
            cs_shape[-4] = clip_scale.shape[0]
            cs = clip_scale.view(*cs_shape)
        else:
            cs = clip_scale
            while cs.ndim < x_grp.ndim:
                cs = cs.unsqueeze(-1)
        amax = amax * cs

    raw_scale = (amax / denom).clamp(min=eps)
    if cfg.fmt == "mxfp4":
        # Exact power-of-two E8M0 scale: scale = 2 ** ceil(log2(raw_scale))
        exp = torch.ceil(torch.log2(raw_scale)).clamp(-127.0, 127.0)
        scale = torch.pow(2.0, exp)
    elif cfg.fmt == "nvfp4":
        # E4M3-safe dynamic range clamping (subnormal floor ~ 2^-9, max = 448.0)
        scale = raw_scale.clamp(min=2.0**-9, max=448.0)
    else:
        scale = raw_scale

    return x_grp, scale, pad_len


def _restore_shape(x_grp: torch.Tensor, orig_shape: torch.Size, pad_len: int) -> torch.Tensor:
    if pad_len > 0:
        x_flat = x_grp.reshape(orig_shape[:-1] + (orig_shape[-1] + pad_len,))
        return x_flat[..., : orig_shape[-1]]
    return x_grp.reshape(orig_shape)


@dataclass
class QuantCarryState:
    """Auxiliary per-layer dynamic buffers required by some PTQ mitigation baselines."""

    prev_state: torch.Tensor | None = None
    residual: torch.Tensor | None = None
    lrb_u: torch.Tensor | None = None
    lrb_v: torch.Tensor | None = None

    def detach(self) -> QuantCarryState:
        return QuantCarryState(
            prev_state=None if self.prev_state is None else self.prev_state.detach(),
            residual=None if self.residual is None else self.residual.detach(),
            lrb_u=None if self.lrb_u is None else self.lrb_u.detach(),
            lrb_v=None if self.lrb_v is None else self.lrb_v.detach(),
        )

    def nbytes_extra(self) -> int:
        total = 0
        for t in (self.residual, self.lrb_u, self.lrb_v):
            if t is not None:
                total += t.numel() * t.element_size()
        return total


class RecurrentStateQuantizer(nn.Module):
    """Differentiable fake-quantizer (STE) for recurrent state matrices ``[B, H, K, V]``.

    Also exposes learnable per-head log clipping scale ``log_clip_scale`` and optional
    learnable error-feedback decay ``ef_logit`` for StateQAT adaptation.
    """

    def __init__(self, cfg: StateQuantConfig, num_heads: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_heads = num_heads

        if cfg.active and cfg.learnable_scale:
            self.log_clip_scale = nn.Parameter(torch.zeros(num_heads, dtype=torch.float32))
        else:
            self.register_parameter("log_clip_scale", None)

        if cfg.active and cfg.rounding == "error_feedback" and cfg.learnable_ef_decay:
            init_eta = min(max(cfg.error_feedback_decay, 1e-3), 1.0 - 1e-3)
            init_logit = float(torch.logit(torch.tensor(init_eta)).item())
            self.ef_logit = nn.Parameter(torch.full((num_heads,), init_logit, dtype=torch.float32))
        else:
            self.register_parameter("ef_logit", None)

    def get_clip_scale(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
        if self.log_clip_scale is None:
            return None
        # Prevent the Recurrent Contraction Trap: unless explicitly allowed,
        # keep clip_scale >= 1.0 so repeated step-wise requantization never erodes peaks.
        min_log = -1.386 if self.cfg.allow_contractive_clip else 0.0
        val = torch.exp(self.log_clip_scale.clamp(min_log, 0.916))
        return val.to(device=device, dtype=dtype)

    def get_ef_decay(self, dtype: torch.dtype, device: torch.device) -> torch.Tensor | float:
        if self.ef_logit is None:
            return self.cfg.error_feedback_decay
        val = torch.sigmoid(self.ef_logit).to(device=device, dtype=dtype)
        return val.view(1, self.num_heads, 1, 1)

    def forward(
        self,
        state: torch.Tensor,
        carry: QuantCarryState | None = None,
    ) -> tuple[torch.Tensor, QuantCarryState]:
        """Quantize ``state`` of shape ``[B, H, K, V]`` (or ``[..., K, V]``)."""
        if not self.cfg.active:
            return state, carry if carry is not None else QuantCarryState()

        orig_dtype = state.dtype
        work = state.float()
        cfg = self.cfg
        next_carry = carry if carry is not None else QuantCarryState()

        # Sigma-delta residual error feedback baseline (Nov 2026)
        if cfg.rounding == "error_feedback":
            if next_carry.residual is not None:
                eta = self.get_ef_decay(work.dtype, work.device)
                work_in = work + eta * next_carry.residual.to(work.dtype)
            else:
                work_in = work
        else:
            work_in = work

        # Optional per-head clip scale (broadcast safely if head dim exists)
        clip = None
        if self.log_clip_scale is not None and work_in.ndim == 4 and work_in.shape[1] == self.num_heads:
            clip = self.get_clip_scale(work_in.dtype, work_in.device)

        x_grp, scale, pad_len = _compute_scales(work_in, cfg, clip_scale=clip)
        x_scaled = x_grp / scale

        if cfg.fmt == "int":
            qmax = (1 << (cfg.bits - 1)) - 1
            qmin = -(1 << (cfg.bits - 1))
            if cfg.rounding == "stochastic":
                q = _stochastic_round_ste(x_scaled)
            elif cfg.rounding == "bdr":
                prev_scaled = None
                if next_carry.prev_state is not None:
                    prev_work = next_carry.prev_state.to(work.dtype)
                    if pad_len > 0:
                        prev_work = torch.nn.functional.pad(prev_work, (0, pad_len))
                    prev_scaled = prev_work.reshape(x_grp.shape) / scale
                q = _bdr_round_ste(x_scaled, prev_scaled, cfg.bdr_tau)
            else:
                q = _round_ste(x_scaled)
            q = q.clamp(qmin, qmax)
            deq_grp = q * scale
        else:
            # FP4 E2M1 / MXFP4 / NVFP4
            fp4_val, _ = _quantize_fp4_e2m1_codes(x_scaled)
            if cfg.rounding == "stochastic":
                # Stochastic noise around normalized value in FP4 range, STE
                noise = (torch.rand_like(x_scaled) - 0.5) * 0.25
                fp4_val, _ = _quantize_fp4_e2m1_codes(x_scaled + noise)
            deq_grp = x_scaled + (fp4_val - x_scaled).detach()
            deq_grp = deq_grp * scale

        q_state = _restore_shape(deq_grp, work.shape, pad_len)

        # Update dynamic carry state for baselines
        if cfg.rounding == "error_feedback":
            max_res = (2.0 * _restore_shape(scale.expand_as(x_grp), work.shape, pad_len)).detach()
            new_res = (work_in - q_state).detach().clamp(-max_res, max_res)
            next_carry = QuantCarryState(prev_state=q_state.detach(), residual=new_res)
        elif cfg.rounding == "bdr":
            next_carry = QuantCarryState(prev_state=q_state.detach())
        elif cfg.rounding == "lrb" and cfg.lrb_rank > 0:
            # Low-Rank Bypass: maintain a rank-r residual approximation (K, r) @ (r, V)
            res = (work - q_state).detach()
            # Keep only the top-r singular components of the residual (exact reference implementation)
            r = min(cfg.lrb_rank, res.shape[-2], res.shape[-1])
            u_mat, s_vals, vh_mat = torch.linalg.svd(res, full_matrices=False)
            sqrt_s = torch.sqrt(s_vals[..., :r].clamp(min=0.0))
            u_r = (u_mat[..., :, :r] * sqrt_s.unsqueeze(-2)).to(torch.float16)
            v_r = (sqrt_s.unsqueeze(-1) * vh_mat[..., :r, :]).to(torch.float16)
            bypass = torch.matmul(u_r.float(), v_r.float())
            q_state = q_state + bypass
            next_carry = QuantCarryState(prev_state=q_state.detach(), lrb_u=u_r, lrb_v=v_r)
        else:
            next_carry = QuantCarryState(prev_state=q_state.detach())

        return q_state.to(orig_dtype), next_carry

    def extra_repr(self) -> str:
        return f"tag={self.cfg.tag()!r}, num_heads={self.num_heads}"


@dataclass
class PackedRecurrentState:
    """Bit-packed recurrent state with exact runtime byte accounting.

    Stores quantized codes densely inside a ``uint8`` buffer:
    - ``int8``: 1 code per byte
    - ``int4`` / ``fp4_e2m1`` / ``mxfp4`` / ``nvfp4``: 2 codes per byte
    - ``int3``: 8 codes per 3 bytes (exact 3 bits/element)
    - ``int2``: 4 codes per byte
    """

    packed_data: torch.Tensor  # uint8 flat packed tensor
    scales: torch.Tensor  # float16 scales (or uint8 E8M0 exponents for mxfp4)
    orig_shape: tuple[int, ...]
    pad_len: int
    fmt: str
    bits: int
    granularity: str
    group_size: int
    residual: torch.Tensor | None = None
    lrb_u: torch.Tensor | None = None
    lrb_v: torch.Tensor | None = None

    @property
    def nbytes(self) -> int:
        total = self.packed_data.numel() * self.packed_data.element_size()
        total += self.scales.numel() * self.scales.element_size()
        for extra in (self.residual, self.lrb_u, self.lrb_v):
            if extra is not None:
                total += extra.numel() * extra.element_size()
        return total

    @property
    def dense_fp16_nbytes(self) -> int:
        n = 1
        for d in self.orig_shape:
            n *= d
        return n * 2

    @property
    def compression_ratio_vs_fp16(self) -> float:
        return self.dense_fp16_nbytes / max(self.nbytes, 1)

    @property
    def effective_bits_per_element(self) -> float:
        n = 1
        for d in self.orig_shape:
            n *= d
        return (self.nbytes * 8.0) / max(n, 1)

    def metadata(self) -> dict[str, Any]:
        return {
            "orig_shape": list(self.orig_shape),
            "pad_len": self.pad_len,
            "fmt": self.fmt,
            "bits": self.bits,
            "granularity": self.granularity,
            "group_size": self.group_size,
            "nbytes": self.nbytes,
            "effective_bits": round(self.effective_bits_per_element, 3),
        }


def _pack_codes(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack unsigned integer codes in ``[0, 2^bits - 1]`` into a 1D ``uint8`` tensor."""
    flat = codes.reshape(-1).to(torch.uint8)
    if bits == 8:
        return flat.contiguous()
    if bits == 4:
        if flat.numel() % 2 != 0:
            flat = torch.nn.functional.pad(flat, (0, 1))
        lo = flat[0::2] & 0x0F
        hi = (flat[1::2] & 0x0F) << 4
        return (lo | hi).contiguous()
    if bits == 2:
        rem = flat.numel() % 4
        if rem != 0:
            flat = torch.nn.functional.pad(flat, (0, 4 - rem))
        b0 = flat[0::4] & 0x03
        b1 = (flat[1::4] & 0x03) << 2
        b2 = (flat[2::4] & 0x03) << 4
        b3 = (flat[3::4] & 0x03) << 6
        return (b0 | b1 | b2 | b3).contiguous()
    if bits == 3:
        rem = flat.numel() % 8
        if rem != 0:
            flat = torch.nn.functional.pad(flat, (0, 8 - rem))
        g = flat.view(-1, 8).to(torch.int32)
        packed_24 = (
            g[:, 0]
            | (g[:, 1] << 3)
            | (g[:, 2] << 6)
            | (g[:, 3] << 9)
            | (g[:, 4] << 12)
            | (g[:, 5] << 15)
            | (g[:, 6] << 18)
            | (g[:, 7] << 21)
        )
        out = torch.empty((g.shape[0], 3), dtype=torch.uint8, device=codes.device)
        out[:, 0] = (packed_24 & 0xFF).to(torch.uint8)
        out[:, 1] = ((packed_24 >> 8) & 0xFF).to(torch.uint8)
        out[:, 2] = ((packed_24 >> 16) & 0xFF).to(torch.uint8)
        return out.reshape(-1).contiguous()
    raise ValueError(f"Unsupported packing bit-width: {bits}")


def _unpack_codes(packed: torch.Tensor, bits: int, num_elements: int) -> torch.Tensor:
    """Inverse of ``_pack_codes``."""
    p = packed.reshape(-1)
    if bits == 8:
        return p[:num_elements]
    if bits == 4:
        lo = p & 0x0F
        hi = (p >> 4) & 0x0F
        out = torch.stack((lo, hi), dim=-1).reshape(-1)
        return out[:num_elements]
    if bits == 2:
        b0 = p & 0x03
        b1 = (p >> 2) & 0x03
        b2 = (p >> 4) & 0x03
        b3 = (p >> 6) & 0x03
        out = torch.stack((b0, b1, b2, b3), dim=-1).reshape(-1)
        return out[:num_elements]
    if bits == 3:
        tri = p.view(-1, 3).to(torch.int32)
        val24 = tri[:, 0] | (tri[:, 1] << 8) | (tri[:, 2] << 16)
        cols = [(val24 >> (3 * i)) & 0x07 for i in range(8)]
        out = torch.stack(cols, dim=-1).reshape(-1).to(torch.uint8)
        return out[:num_elements]
    raise ValueError(f"Unsupported packing bit-width: {bits}")


def pack_state(
    state: torch.Tensor,
    cfg: StateQuantConfig,
    clip_scale: torch.Tensor | None = None,
    carry: QuantCarryState | None = None,
) -> PackedRecurrentState:
    """Quantize and bit-pack a recurrent state tensor into ``PackedRecurrentState``."""
    if not cfg.active:
        raise ValueError("Cannot bit-pack state when StateQuantConfig is inactive.")

    work = state.float()
    x_grp, scale, pad_len = _compute_scales(work, cfg, clip_scale=clip_scale)
    x_scaled = x_grp / scale

    if cfg.fmt == "int":
        offset = 1 << (cfg.bits - 1)
        qmax = offset - 1
        qmin = -offset
        q = torch.round(x_scaled).clamp(qmin, qmax)
        codes = (q + offset).to(torch.uint8)
        stored_scales = scale.to(torch.float16)
    else:
        _, codes = _quantize_fp4_e2m1_codes(x_scaled)
        if cfg.fmt == "mxfp4":
            # Exact E8M0 unsigned 8-bit biased exponent
            exp = torch.round(torch.log2(scale.clamp(min=2.0**-127))).clamp(-127.0, 127.0)
            stored_scales = (exp + 127.0).to(torch.uint8)
        else:
            stored_scales = scale.to(torch.float16)

    packed_data = _pack_codes(codes, cfg.bits)
    residual = None
    lrb_u = None
    lrb_v = None
    if carry is not None:
        if carry.residual is not None:
            residual = carry.residual.to(torch.float16)
        if carry.lrb_u is not None and carry.lrb_v is not None:
            lrb_u = carry.lrb_u.to(torch.float16)
            lrb_v = carry.lrb_v.to(torch.float16)

    return PackedRecurrentState(
        packed_data=packed_data,
        scales=stored_scales,
        orig_shape=tuple(state.shape),
        pad_len=pad_len,
        fmt=cfg.fmt,
        bits=cfg.bits,
        granularity=cfg.granularity,
        group_size=cfg.group_size,
        residual=residual,
        lrb_u=lrb_u,
        lrb_v=lrb_v,
    )


def unpack_state(
    packed: PackedRecurrentState,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Unpack and dequantize ``PackedRecurrentState`` back to dense tensor."""
    orig_shape = torch.Size(packed.orig_shape)
    if packed.granularity == "per_group":
        padded_v = orig_shape[-1] + packed.pad_len
        grp_shape = orig_shape[:-1] + (padded_v // packed.group_size, packed.group_size)
    else:
        grp_shape = orig_shape[:-1] + (1, orig_shape[-1])

    num_elements = 1
    for d in grp_shape:
        num_elements *= d

    codes = _unpack_codes(packed.packed_data, packed.bits, num_elements).view(grp_shape)
    if packed.fmt == "mxfp4":
        scales = torch.pow(2.0, packed.scales.float() - 127.0)
    else:
        scales = packed.scales.float()

    if packed.fmt == "int":
        offset = 1 << (packed.bits - 1)
        deq = (codes.float() - offset) * scales
    else:
        lut = torch.tensor(FP4_E2M1_LEVELS, device=codes.device, dtype=torch.float32)
        deq = lut[codes.long()] * scales

    out = _restore_shape(deq, orig_shape, packed.pad_len)
    if packed.lrb_u is not None and packed.lrb_v is not None:
        out = out + torch.matmul(packed.lrb_u.float(), packed.lrb_v.float())
    return out.to(dtype)


def fake_quant_kv_cache(
    tensor: torch.Tensor,
    bits: int,
    group_size: int = 32,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Uniform symmetric per-group fake quantization for softmax KV caches."""
    if bits >= 16:
        return tensor
    orig_shape = tensor.shape
    last = orig_shape[-1]
    rem = last % group_size
    pad = 0 if rem == 0 else (group_size - rem)
    x = tensor.float()
    if pad:
        x = torch.nn.functional.pad(x, (0, pad))
    grp = x.reshape(orig_shape[:-1] + (x.shape[-1] // group_size, group_size))
    offset = 1 << (bits - 1)
    qmax = offset - 1
    qmin = -offset
    scale = (grp.abs().amax(dim=-1, keepdim=True) / float(qmax)).clamp(min=eps)
    q = _round_ste(grp / scale).clamp(qmin, qmax)
    deq = q * scale
    return _restore_shape(deq, orig_shape, pad).to(tensor.dtype)
