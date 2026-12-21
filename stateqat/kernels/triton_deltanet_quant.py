"""OpenAI Triton kernels for packed low-bit recurrent-state Gated DeltaNet decode.

On CUDA devices with Triton >= 3.0 installed, these kernels fuse:
1. Unpacking the packed INT4/INT8 recurrent state tile ``S[K, V]`` from HBM into SRAM.
2. Applying the gated delta rule update ``S = exp(g) * S; delta = v - S^T k; S += beta * k delta^T``
   entirely in FP32 registers.
3. Re-quantizing ``S`` with per-row scaling (optionally applying stochastic/BDR rounding)
   and writing the packed bytes + updated FP16 scales back to HBM in a single kernel launch.

This eliminates the intermediate FP32 state materialization that dominates HBM traffic in
naive fake-quantized PyTorch loops during autoregressive decoding.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:

    @triton.jit
    def _quant_deltanet_int4_decode_kernel(
        q_ptr,          # [B, H, K] fp32/bf16/fp16
        k_ptr,          # [B, H, K]
        v_ptr,          # [B, H, V]
        g_ptr,          # [B, H] log decay (<= 0)
        beta_ptr,       # [B, H] write gate in (0, 1)
        state_ptr,      # [B, H, K, V // 2] uint8 packed INT4 (offset-binary +8)
        scale_ptr,      # [B, H, K] fp16 per-row scales
        out_ptr,        # [B, H, V] fp32
        H,
        K: tl.constexpr,
        V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        BDR_TAU: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Fused INT4 packed-state Gated DeltaNet single-token decode kernel.

        Grid: ``(B * H,)`` where each program processes one ``[K, V]`` head matrix
        (for ``K <= BLOCK_K`` and ``V <= BLOCK_V``, e.g., 64 or 128 on H100/B200).
        """
        pid = tl.program_id(0)

        offs_k = tl.arange(0, BLOCK_K)
        offs_vp = tl.arange(0, BLOCK_V // 2)
        mask_k = offs_k < K
        mask_vp = offs_vp < (V // 2)

        base_k = pid * K
        base_v = pid * V
        base_p = pid * K * (V // 2)

        q = tl.load(q_ptr + base_k + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        k = tl.load(k_ptr + base_k + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        g = tl.load(g_ptr + pid).to(tl.float32)
        beta = tl.load(beta_ptr + pid).to(tl.float32)
        decay = tl.exp(g)

        # Load per-row scale [K]
        scales = tl.load(scale_ptr + base_k + offs_k, mask=mask_k, other=1.0).to(tl.float32)

        # Load packed INT4 state bytes [K, V // 2] and unpack to FP32 [K, V]
        # Each byte holds even col in low nibble, odd col in high nibble.
        v_even = offs_vp * 2
        v_odd = offs_vp * 2 + 1
        p_ptrs = state_ptr + base_p + offs_k[:, None] * (V // 2) + offs_vp[None, :]
        packed_mask = mask_k[:, None] & mask_vp[None, :]
        packed = tl.load(p_ptrs, mask=packed_mask, other=0).to(tl.int32)

        lo = (packed & 0x0F) - 8
        hi = ((packed >> 4) & 0x0F) - 8
        # Compute dequantized matrices in even/odd column halves to avoid scatter
        s_even = lo.to(tl.float32) * scales[:, None]
        s_odd = hi.to(tl.float32) * scales[:, None]

        # Step 1: Decay previous state
        s_even_d = s_even * decay
        s_odd_d = s_odd * decay

        # Step 2: Delta rule residual v - S^T k (split across even/odd halves)
        sk_even = tl.sum(s_even_d * k[:, None], axis=0)
        sk_odd = tl.sum(s_odd_d * k[:, None], axis=0)

        v_e = tl.load(v_ptr + base_v + v_even, mask=v_even < V, other=0.0).to(tl.float32)
        v_o = tl.load(v_ptr + base_v + v_odd, mask=v_odd < V, other=0.0).to(tl.float32)
        delta_e = v_e - sk_even
        delta_o = v_o - sk_odd

        # Step 3: Rank-1 gated delta write
        s_even_new = s_even_d + (beta * k[:, None]) * delta_e[None, :]
        s_odd_new = s_odd_d + (beta * k[:, None]) * delta_o[None, :]

        # Step 4: Output readout o = S^T q
        o_e = tl.sum(s_even_new * q[:, None], axis=0)
        o_o = tl.sum(s_odd_new * q[:, None], axis=0)
        tl.store(out_ptr + base_v + v_even, o_e, mask=v_even < V)
        tl.store(out_ptr + base_v + v_odd, o_o, mask=v_odd < V)

        # Step 5: Per-row requantization to INT4 [-8, 7]
        row_max_e = tl.max(tl.abs(s_even_new), axis=1)
        row_max_o = tl.max(tl.abs(s_odd_new), axis=1)
        row_max = tl.maximum(row_max_e, row_max_o)
        new_scale = tl.maximum(row_max / 7.0, EPS)

        qe_scaled = s_even_new / new_scale[:, None]
        qo_scaled = s_odd_new / new_scale[:, None]
        qe_rtn = tl.extra.cuda.libdevice.rint(qe_scaled)
        qo_rtn = tl.extra.cuda.libdevice.rint(qo_scaled)

        if BDR_TAU > 0.0:
            de = qe_scaled - (s_even / new_scale[:, None])
            do = qo_scaled - (s_odd / new_scale[:, None])
            qe_prev = s_even / new_scale[:, None]
            qo_prev = s_odd / new_scale[:, None]
            nudge_e = (tl.abs(de) > 1e-7) & (tl.abs(de) < BDR_TAU) & (((qe_rtn - qe_prev) * de) <= 0.0)
            nudge_o = (tl.abs(do) > 1e-7) & (tl.abs(do) < BDR_TAU) & (((qo_rtn - qo_prev) * do) <= 0.0)
            qe_dir = tl.where(de > 0.0, tl.ceil(qe_scaled), tl.floor(qe_scaled))
            qo_dir = tl.where(do > 0.0, tl.ceil(qo_scaled), tl.floor(qo_scaled))
            qe_rtn = tl.where(nudge_e, qe_dir, qe_rtn)
            qo_rtn = tl.where(nudge_o, qo_dir, qo_rtn)

        qe = tl.minimum(tl.maximum(qe_rtn, -8.0), 7.0).to(tl.int32) + 8
        qo = tl.minimum(tl.maximum(qo_rtn, -8.0), 7.0).to(tl.int32) + 8
        repacked = ((qe & 0x0F) | ((qo & 0x0F) << 4)).to(tl.uint8)

        tl.store(p_ptrs, repacked, mask=packed_mask)
        tl.store(scale_ptr + base_k + offs_k, new_scale.to(tl.float16), mask=mask_k)


    @triton.jit
    def _quant_deltanet_int8_decode_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        state_ptr,      # [B, H, K, V] uint8 offset-binary (+128)
        scale_ptr,      # [B, H, K] fp16 per-row scales
        out_ptr,        # [B, H, V] fp32
        H,
        K: tl.constexpr,
        V: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
        EPS: tl.constexpr,
    ):
        """Fused INT8 packed-state Gated DeltaNet single-token decode kernel."""
        pid = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = tl.arange(0, BLOCK_V)
        mask_k = offs_k < K
        mask_v = offs_v < V
        mask_kv = mask_k[:, None] & mask_v[None, :]

        base_k = pid * K
        base_v = pid * V
        base_s = pid * K * V

        q = tl.load(q_ptr + base_k + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        k = tl.load(k_ptr + base_k + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        v = tl.load(v_ptr + base_v + offs_v, mask=mask_v, other=0.0).to(tl.float32)
        decay = tl.exp(tl.load(g_ptr + pid).to(tl.float32))
        beta = tl.load(beta_ptr + pid).to(tl.float32)
        scales = tl.load(scale_ptr + base_k + offs_k, mask=mask_k, other=1.0).to(tl.float32)

        s_ptrs = state_ptr + base_s + offs_k[:, None] * V + offs_v[None, :]
        q_u8 = tl.load(s_ptrs, mask=mask_kv, other=128).to(tl.int32)
        s = (q_u8 - 128).to(tl.float32) * scales[:, None]

        s = s * decay
        delta = v - tl.sum(s * k[:, None], axis=0)
        s_new = s + (beta * k[:, None]) * delta[None, :]
        out = tl.sum(s_new * q[:, None], axis=0)
        tl.store(out_ptr + base_v + offs_v, out, mask=mask_v)

        row_max = tl.max(tl.abs(s_new), axis=1)
        new_scale = tl.maximum(row_max / 127.0, EPS)
        q_new = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.rint(s_new / new_scale[:, None]), -128.0), 127.0)
        tl.store(s_ptrs, (q_new.to(tl.int32) + 128).to(tl.uint8), mask=mask_kv)
        tl.store(scale_ptr + base_k + offs_k, new_scale.to(tl.float16), mask=mask_k)


def launch_triton_packed_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    packed_state: torch.Tensor,
    scales: torch.Tensor,
    bits: int,
    bdr_tau: float = 0.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Launch the appropriate fused Triton packed-state decode kernel on CUDA."""
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton is not installed. Install with `pip install 'stateqat[triton]'`.")
    if not q.is_cuda:
        raise RuntimeError("Triton packed decode kernel requires CUDA tensors.")

    b, h, k_dim = q.shape
    v_dim = v.shape[-1]
    if bits == 4 and v_dim % 2 != 0:
        raise ValueError(f"INT4 packed Triton kernel requires even V, got V={v_dim}.")

    block_k = triton.next_power_of_2(k_dim)
    block_v = triton.next_power_of_2(v_dim)
    out = torch.empty((b, h, v_dim), device=q.device, dtype=torch.float32)
    grid = (b * h,)

    if bits == 4:
        _quant_deltanet_int4_decode_kernel[grid](
            q,
            k,
            v,
            g,
            beta,
            packed_state,
            scales,
            out,
            H=h,
            K=k_dim,
            V=v_dim,
            BLOCK_K=block_k,
            BLOCK_V=block_v,
            BDR_TAU=bdr_tau,
            EPS=eps,
        )
    elif bits == 8:
        _quant_deltanet_int8_decode_kernel[grid](
            q,
            k,
            v,
            g,
            beta,
            packed_state,
            scales,
            out,
            H=h,
            K=k_dim,
            V=v_dim,
            BLOCK_K=block_k,
            BLOCK_V=block_v,
            EPS=eps,
        )
    else:
        raise ValueError(f"Fused Triton decode supports bits in (4, 8), got {bits}.")

    return out
