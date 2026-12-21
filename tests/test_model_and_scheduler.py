"""Unit tests for Gated DeltaNet math, hybrid model, StateQAT adapter, scheduler, and HF export."""

import ast
import json
import tempfile
import unittest
from pathlib import Path

import torch

from stateqat.adaptation import (
    LoRALinear,
    clone_frozen_teacher,
    merge_lora_adapters,
    prepare_for_stateqat,
)
from stateqat.benchmarks import MQARConfig, generate_mqar_batch
from stateqat.config import HybridModelConfig, StateQuantConfig
from stateqat.hf_integration import inspect_qwen35_config, save_stateqat_checkpoint
from stateqat.kernels.dispatch import estimate_decode_hbm_bytes, gated_delta_decode_step
from stateqat.losses import StateQATLoss, log_spaced_indices
from stateqat.models.hybrid import HybridLanguageModel
from stateqat.scheduler import MODEL_PRESETS, DualMemoryBudgetScheduler


class TestModelsAndSystems(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)

    def test_gated_delta_rule_matches_matrix_form(self) -> None:
        b, h, k_dim, v_dim = 2, 3, 16, 20
        q = torch.nn.functional.normalize(torch.randn(b, h, k_dim), dim=-1)
        k = torch.nn.functional.normalize(torch.randn(b, h, k_dim), dim=-1)
        v = torch.randn(b, h, v_dim)
        g = -torch.rand(b, h) * 0.2
        beta = torch.sigmoid(torch.randn(b, h))
        s0 = torch.randn(b, h, k_dim, v_dim) * 0.1

        out_step, s_step, _ = gated_delta_decode_step(q, k, v, g, beta, s0, backend="pytorch")

        # Direct matrix identity: S_1 = exp(g) * (I - beta * k k^T) S_0 + beta * k v^T
        eye = torch.eye(k_dim).view(1, 1, k_dim, k_dim)
        decay = torch.exp(g).view(b, h, 1, 1)
        beta_m = beta.view(b, h, 1, 1)
        kkt = torch.einsum("bhk,bhj->bhkj", k, k)
        kvt = torch.einsum("bhk,bhv->bhkv", k, v)
        s_mat = decay * torch.matmul(eye - beta_m * kkt, s0) + beta_m * kvt
        out_mat = torch.einsum("bhkv,bhk->bhv", s_mat, q)

        self.assertTrue(torch.allclose(s_step, s_mat, atol=1e-5))
        self.assertTrue(torch.allclose(out_step, out_mat, atol=1e-5))

    def test_hybrid_forward_backward_and_gate_only_freeze(self) -> None:
        cfg = HybridModelConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=4,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
        )
        model = HybridLanguageModel(cfg)
        teacher = clone_frozen_teacher(model)

        qcfg = StateQuantConfig(fmt="int", bits=4, rounding="nearest", learnable_scale=True)
        summary = prepare_for_stateqat(model, qcfg, adapt_gates=True, adapt_scales=True, use_lora=False)
        self.assertGreater(summary["trainable_params"], 0)
        self.assertLess(summary["trainable_pct"], 10.0)

        x = torch.randint(0, 128, (2, 24))
        labels = torch.full((2, 24), -100, dtype=torch.long)
        labels[:, -4:] = torch.randint(0, 128, (2, 4))
        snaps = log_spaced_indices(24, num_points=4)

        with torch.no_grad():
            t_out = teacher(x, record_steps=snaps)
        s_out = model(x, record_steps=snaps)

        crit = StateQATLoss()
        loss, metrics = crit(
            s_out["logits"],
            t_out["logits"],
            s_out["state_snapshots"],
            t_out["state_snapshots"],
            labels=labels,
        )
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("state_rel_mse", metrics)
        loss.backward()

        # Verify MLP weights stay completely frozen
        for name, p in model.named_parameters():
            if "mlp." in name:
                self.assertFalse(p.requires_grad)
                self.assertIsNone(p.grad)

    def test_lora_merge_exact_equivalence(self) -> None:
        cfg = HybridModelConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            full_attention_interval=2,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
        )
        model = HybridLanguageModel(cfg)
        qcfg = StateQuantConfig(fmt="int", bits=4, learnable_scale=False)
        prepare_for_stateqat(model, qcfg, use_lora=True, lora_rank=4)
        for m in model.modules():
            if isinstance(m, LoRALinear):
                with torch.no_grad():
                    m.lora_b.normal_(0.0, 0.05)

        x = torch.randint(0, 64, (2, 12))
        y_before = model(x)["logits"].detach()
        merged_count = merge_lora_adapters(model)
        self.assertEqual(merged_count, 4)  # q,k,v,o on the single linear layer
        y_after = model(x)["logits"].detach()
        self.assertTrue(torch.allclose(y_before, y_after, atol=1e-4))

    def test_mqar_overwrite_changes_value(self) -> None:
        mqar = MQARConfig(vocab_size=128, num_keys=16, num_values=16, pairs_per_seq=4, overwrite_pairs=2, seq_len=48)
        gen = torch.Generator().manual_seed(0)
        x, y, ow = generate_mqar_batch(4, mqar, generator=gen)
        self.assertEqual(x.shape, (4, 48))
        self.assertEqual(int((y != -100).sum().item()), 4 * 4)
        self.assertEqual(int(ow.sum().item()), 4 * 2)

    def test_scheduler_respects_budget_and_scaling(self) -> None:
        sched = DualMemoryBudgetScheduler(MODEL_PRESETS["qwen3_5_9b_like"])
        budget = 4 * 1024**3  # 4 GiB
        alloc = sched.solve(budget_bytes=budget, batch_size=8, seq_len=32768)
        self.assertIsNotNone(alloc)
        assert alloc is not None
        self.assertLessEqual(alloc.total_bytes, budget)
        self.assertGreater(alloc.savings_ratio, 1.0)

        max_fp = sched.max_context_length(budget, batch_size=8, kv_bits=16, state_bits=16, state_mode="none")
        max_q = sched.max_context_length(budget, batch_size=8, kv_bits=4, state_bits=4, state_mode="stateqat")
        self.assertGreater(max_q, max_fp * 2)

        hbm = estimate_decode_hbm_bytes(1, 32, 128, 128, bits=4, has_error_feedback=False)
        hbm_ef = estimate_decode_hbm_bytes(1, 32, 128, 128, bits=4, has_error_feedback=True)
        self.assertLess(hbm["read_write_bytes"], hbm_ef["read_write_bytes"])

    def test_hf_checkpoint_save_and_qwen35_inspect(self) -> None:
        cfg = HybridModelConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=4,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
        )
        model = HybridLanguageModel(cfg, state_quant_config=StateQuantConfig(fmt="int", bits=4))
        with tempfile.TemporaryDirectory() as tmp:
            out = save_stateqat_checkpoint(
                model,
                tmp,
                eval_results={"accuracy": 0.91, "excess_nll": 0.08},
                repo_id="demo/stateqat-test",
            )
            self.assertTrue((out / "config.json").exists())
            self.assertTrue((out / "README.md").exists())
            saved_cfg = json.loads((out / "config.json").read_text())
            self.assertEqual(saved_cfg["state_quant_config"]["bits"], 4)

        summary = inspect_qwen35_config(
            {
                "model_type": "qwen3_5",
                "layer_types": ["linear_attention"] * 24 + ["full_attention"] * 8,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
            }
        )
        self.assertEqual(summary["num_linear_layers"], 24)
        self.assertGreater(summary["state_compression_ratio"], 6.0)

    def test_triton_kernel_module_parses_cleanly(self) -> None:
        path = Path(__file__).resolve().parents[1] / "stateqat" / "kernels" / "triton_deltanet_quant.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        self.assertIsNotNone(tree)


if __name__ == "__main__":
    unittest.main()
