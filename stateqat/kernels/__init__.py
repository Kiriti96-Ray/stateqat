"""Kernel dispatch layer with OpenAI Triton CUDA kernels and PyTorch fallback."""

from stateqat.kernels.dispatch import (
    estimate_decode_hbm_bytes,
    gated_delta_decode_step,
    has_triton_cuda,
    verify_kernel_parity,
)

__all__ = [
    "estimate_decode_hbm_bytes",
    "gated_delta_decode_step",
    "has_triton_cuda",
    "verify_kernel_parity",
]
