"""Unit tests for recurrent-state quantizers, rounding modes, and true bit-packing."""

import unittest

import torch

from stateqat.config import StateQuantConfig
from stateqat.quantization import (
    QuantCarryState,
    RecurrentStateQuantizer,
    fake_quant_kv_cache,
    pack_state,
    unpack_state,
)


class TestBitPackingAndQuantization(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(123)

    def test_pack_unpack_roundtrip_all_formats(self) -> None:
        state = torch.randn(2, 4, 16, 32) * 0.5
        configs = [
            StateQuantConfig(fmt="int", bits=8, granularity="per_row", learnable_scale=False),
            StateQuantConfig(fmt="int", bits=4, granularity="per_row", learnable_scale=False),
            StateQuantConfig(fmt="int", bits=3, granularity="per_row", learnable_scale=False),
            StateQuantConfig(fmt="int", bits=2, granularity="per_row", learnable_scale=False),
            StateQuantConfig(fmt="int", bits=4, granularity="per_group", group_size=16, learnable_scale=False),
            StateQuantConfig(fmt="int", bits=4, granularity="per_head", learnable_scale=False),
            StateQuantConfig(fmt="fp4_e2m1", bits=4, granularity="per_row", learnable_scale=False),
            StateQuantConfig(fmt="mxfp4", bits=4, learnable_scale=False),
            StateQuantConfig(fmt="nvfp4", bits=4, learnable_scale=False),
        ]
        for cfg in configs:
            with self.subTest(tag=cfg.tag()):
                q = RecurrentStateQuantizer(cfg, num_heads=4)
                fake_q, _ = q(state)
                packed = pack_state(state, cfg)
                unpacked = unpack_state(packed, dtype=state.dtype)
                self.assertEqual(unpacked.shape, state.shape)
                max_err = float((fake_q - unpacked).abs().max().item())
                # FP16 scale casting introduces tiny rounding (< 1e-2 on unit-normal states)
                self.assertLess(max_err, 2e-2, f"Mismatch for {cfg.tag()}: max_err={max_err}")
                self.assertGreater(packed.compression_ratio_vs_fp16, 1.5)

    def test_odd_dimensions_padding_roundtrip(self) -> None:
        # V=21 is not divisible by group_size=32, 16, 8, or 4
        state = torch.randn(1, 2, 7, 21) * 0.4
        for cfg in (
            StateQuantConfig(fmt="int", bits=3, granularity="per_row", learnable_scale=False),
            StateQuantConfig(fmt="mxfp4", bits=4, learnable_scale=False),
            StateQuantConfig(fmt="nvfp4", bits=4, learnable_scale=False),
        ):
            with self.subTest(tag=cfg.tag()):
                packed = pack_state(state, cfg)
                unpacked = unpack_state(packed)
                self.assertEqual(unpacked.shape, state.shape)
                self.assertTrue(torch.isfinite(unpacked).all())

    def test_mxfp4_scales_are_exact_powers_of_two(self) -> None:
        state = torch.randn(1, 2, 8, 64)
        cfg = StateQuantConfig(fmt="mxfp4", bits=4, learnable_scale=False)
        packed = pack_state(state, cfg)
        self.assertEqual(packed.scales.dtype, torch.uint8)
        exponents = packed.scales.float() - 127.0
        reconstructed = torch.pow(2.0, exponents)
        self.assertTrue(torch.allclose(torch.log2(reconstructed), exponents, atol=1e-5))

    def test_ste_gradients_and_learnable_scale(self) -> None:
        cfg = StateQuantConfig(
            fmt="int",
            bits=4,
            granularity="per_row",
            learnable_scale=True,
            allow_contractive_clip=True,
        )
        q = RecurrentStateQuantizer(cfg, num_heads=4)
        x = torch.randn(2, 4, 8, 16, requires_grad=True)
        y, _ = q(x)
        loss = y.pow(2).mean()
        loss.backward()
        self.assertIsNotNone(x.grad)
        self.assertGreater(float(x.grad.abs().sum().item()), 0.0)
        self.assertIsNotNone(q.log_clip_scale.grad)
        self.assertGreater(float(q.log_clip_scale.grad.abs().sum().item()), 0.0)

        # Default non-contractive guard keeps clip_scale >= 1.0 even for negative log_clip_scale
        cfg_nc = StateQuantConfig(fmt="int", bits=4, learnable_scale=True, allow_contractive_clip=False)
        q_nc = RecurrentStateQuantizer(cfg_nc, num_heads=4)
        with torch.no_grad():
            q_nc.log_clip_scale.fill_(-0.5)
        cs = q_nc.get_clip_scale(torch.float32, torch.device("cpu"))
        self.assertTrue(torch.all(cs >= 1.0))

    def test_mitigation_modes_carry_and_compression(self) -> None:
        s0 = torch.randn(1, 2, 8, 16) * 0.3
        s1 = s0 + torch.randn_like(s0) * 0.01

        for mode in ("stochastic", "bdr", "error_feedback", "lrb"):
            with self.subTest(mode=mode):
                cfg = StateQuantConfig(
                    fmt="int",
                    bits=4,
                    rounding=mode,
                    bdr_tau=0.4,
                    lrb_rank=2,
                    learnable_scale=False,
                )
                q = RecurrentStateQuantizer(cfg, num_heads=2)
                y0, c0 = q(s0)
                y1, c1 = q(s1, carry=c0)
                self.assertTrue(torch.isfinite(y0).all())
                self.assertTrue(torch.isfinite(y1).all())
                if mode == "error_feedback":
                    self.assertIsNotNone(c1.residual)
                    self.assertGreater(c1.nbytes_extra(), 0)
                elif mode == "lrb":
                    self.assertIsNotNone(c1.lrb_u)
                    self.assertIsNotNone(c1.lrb_v)
                    packed = pack_state(s1, cfg, carry=c1)
                    self.assertGreater(packed.nbytes, pack_state(s1, cfg).nbytes)

    def test_bdr_preserves_small_directional_update(self) -> None:
        # Step size is ~1/7; apply a tiny positive delta (< 0.4 step) that RTN erases
        s0 = torch.zeros(1, 1, 1, 8)
        s0[..., 0] = 1.0
        s0[..., 1] = -1.0
        delta = torch.zeros_like(s0)
        delta[..., 2] = 0.03  # 0.03 / (1/7) = 0.21 < tau=0.45
        s1 = s0 + delta

        cfg_rtn = StateQuantConfig(fmt="int", bits=4, rounding="nearest", learnable_scale=False)
        cfg_bdr = StateQuantConfig(fmt="int", bits=4, rounding="bdr", bdr_tau=0.45, learnable_scale=False)

        q_rtn = RecurrentStateQuantizer(cfg_rtn, num_heads=1)
        q_bdr = RecurrentStateQuantizer(cfg_bdr, num_heads=1)
        y0, c0 = q_bdr(s0)
        y1_rtn, _ = q_rtn(s1, carry=QuantCarryState(prev_state=y0))
        y1_bdr, _ = q_bdr(s1, carry=c0)
        # RTN collapses index 2 back to 0.0 while BDR nudges it strictly positive
        self.assertEqual(float(y1_rtn[0, 0, 0, 2].item()), 0.0)
        self.assertGreater(float(y1_bdr[0, 0, 0, 2].item()), 0.0)

    def test_fake_quant_kv_cache_preserves_shape(self) -> None:
        x = torch.randn(2, 4, 16, 48)
        y = fake_quant_kv_cache(x, bits=4, group_size=32)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(torch.isfinite(y).all())


if __name__ == "__main__":
    unittest.main()
