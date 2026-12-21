"""End-to-end StateQAT experiment, ablation suite, and plot generator.

Runs entirely on CPU/MPS/CUDA using a compact 3:1 hybrid Gated DeltaNet + Full GQA
language model trained on Multi-Query Associative Recall with streaming key overwrites.

Produces:
- outputs/experiment_results.json   (all raw metrics + drift curves + memory stats)
- outputs/hf_checkpoint/            (best adapted checkpoint + config.json + Model Card)
- docs/assets/retrieval_ablation.png
- docs/assets/state_drift_curves.png
- docs/assets/memory_budget_scaling.png
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

# Ensure matplotlib has a writable config dir in sandboxed environments
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_stateqat")

import torch

from stateqat.adaptation import clone_frozen_teacher, merge_lora_adapters
from stateqat.benchmarks import MQARConfig, evaluate_against_teacher, generate_mqar_batch
from stateqat.config import HybridModelConfig, StateQuantConfig
from stateqat.hf_integration import save_stateqat_checkpoint
from stateqat.models.hybrid import HybridLanguageModel
from stateqat.quantization import pack_state
from stateqat.scheduler import DualMemoryBudgetScheduler, MODEL_PRESETS
from stateqat.trainer import run_stateqat_adaptation


def _pretrain_constant_lr(
    model: HybridLanguageModel,
    batch_fn,
    steps: int = 460,
    batch_size: int = 32,
    lr: float = 8e-3,
    weight_decay: float = 0.01,
    grad_clip: float = 1.0,
    log_every: int = 100,
) -> list[dict[str, float]]:
    """Constant-LR AdamW pretraining to cleanly cross the MQAR induction-head plateau."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    history: list[dict[str, float]] = []
    for step in range(steps):
        input_ids, labels, _ = batch_fn(batch_size)
        opt.zero_grad(set_to_none=True)
        loss = model(input_ids, labels=labels)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        if step % log_every == 0 or step == steps - 1:
            history.append({"step": step, "loss": round(float(loss.item()), 4), "lr": lr})
    return history


def _measure_packed_bytes(model: HybridLanguageModel, cfg: StateQuantConfig) -> dict[str, float]:
    lin = model.get_linear_layers()
    if not cfg.active:
        n_elem = sum(l.num_state_elements_per_token_batch() for l in lin)
        fp32_b = n_elem * 4
        return {"bytes_per_seq": fp32_b, "compression_vs_fp32": 1.0, "effective_bits": 32.0}

    total_b = 0
    total_elem = 0
    for layer in lin:
        dummy = torch.randn(1, layer.num_v_heads, layer.k_dim, layer.v_dim)
        packed = pack_state(dummy, cfg)
        total_b += packed.nbytes
        if cfg.rounding == "error_feedback":
            total_b += dummy.numel() * 2  # FP16 residual carry
        elif cfg.rounding == "lrb" and cfg.lrb_rank > 0:
            total_b += layer.num_v_heads * (layer.k_dim + layer.v_dim) * cfg.lrb_rank * 2
        total_elem += dummy.numel()

    fp32_b = total_elem * 4
    return {
        "bytes_per_seq": total_b,
        "compression_vs_fp32": round(fp32_b / max(total_b, 1), 2),
        "effective_bits": round((total_b * 8.0) / max(total_elem, 1), 2),
    }


def _generate_plots(results: dict, assets_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    assets_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "text.color": "#f8fafc",
            "grid.color": "#334155",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
            "font.size": 10,
        }
    )

    # 1. L=64 Extrapolation Recall & Excess NLL comparison across methods
    rows = results["comparisons"]
    labels = [r["label"] for r in rows]
    accs_28 = [r["accuracy"] * 100.0 for r in rows]
    accs_64 = [r["extrap_l64"]["accuracy"] * 100.0 for r in rows]
    excess_64 = [r["extrap_l64"]["excess_nll"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.4), dpi=160)
    x = list(range(len(labels)))
    w = 0.38
    ax1.bar([i - w / 2 for i in x], accs_28, width=w, color="#38bdf8", label="In-Dist (L=28)")
    bars64 = ax1.bar([i + w / 2 for i in x], accs_64, width=w, color="#34d399", label="Extrap (L=64, 2.3x)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.8)
    ax1.set_ylabel("MQAR + Overwrite Accuracy (%)")
    ax1.set_ylim(65, 104)
    ax1.set_title("Recall Accuracy: In-Distribution vs. 2.3x Length Extrapolation")
    ax1.grid(axis="y")
    ax1.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    for b in bars64:
        h = b.get_height()
        if h >= 66:
            ax1.text(b.get_x() + b.get_width() / 2, min(h + 0.5, 102), f"{h:.1f}", ha="center", fontsize=6.0, color="#e2e8f0")

    colors = [
        "#34d399" if "StateQAT" in lbl
        else ("#f59e0b" if "Contractive" in lbl
              else ("#94a3b8" if "FP32" in lbl
                    else ("#a78bfa" if ("ErrorFB" in lbl or "LRB" in lbl) else "#fb7185")))
        for lbl in labels
    ]
    ax2.bar(x, excess_64, color=colors, width=0.62)
    ax2.axhline(0.0, color="#cbd5e1", linewidth=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.8)
    ax2.set_ylabel("Excess NLL vs FP32 Teacher at L=64 (nats)")
    ax2.set_title("L=64 Excess Cross-Entropy Loss (Lower = Better)")
    ax2.grid(axis="y")

    fig.suptitle(
        f"StateQAT vs. 2026 PTQ Baselines ({results.get('arch_label', 'Gated DeltaNet')})",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout()
    fig.savefig(assets_dir / "retrieval_ablation.png", bbox_inches="tight")
    plt.close(fig)

    # 2. Position-wise L=64 recurrent state Frobenius drift curves
    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=160)
    palette = {
        "INT4 RTN": ("#f87171", "--"),
        "INT4 ErrorFB": ("#facc15", ":"),
        "INT4 LRB(r=2)": ("#a78bfa", ":"),
        "INT4 StateQAT(g+L)": ("#34d399", "-"),
        "INT3 RTN": ("#e879f9", "--"),
        "INT3 StateQAT(g+L)": ("#38bdf8", "-"),
        "INT2 RTN": ("#f43f5e", "--"),
        "INT2 StateQAT(g+L)": ("#a3e635", "-"),
        "MXFP4 RTN": ("#fb923c", "--"),
        "MXFP4 StateQAT(g+L)": ("#2dd4bf", "-"),
    }
    for r in rows:
        lbl = r["label"]
        if lbl in palette:
            col, ls = palette[lbl]
            ax.plot(
                r["extrap_l64"]["drift_steps"],
                r["extrap_l64"]["state_rel_mse_curve"],
                linestyle=ls,
                marker="o",
                markersize=4,
                linewidth=2.2,
                color=col,
                label=lbl,
            )
    ax.set_xlabel("Sequence Position t (L=64 Extrapolation)")
    ax.set_ylabel("Relative State Drift  ||S_q - S_fp||_F^2 / ||S_fp||_F^2")
    ax.set_title("Long-Horizon Recurrent State Drift (L=64, 2.3x Train Length)")
    ax.grid(True)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", ncol=2, fontsize=8.2)
    plt.tight_layout()
    fig.savefig(assets_dir / "state_drift_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 2b. Effective Bits vs. L=64 Retrieval Accuracy Pareto frontier
    fig, ax = plt.subplots(figsize=(9.2, 4.9), dpi=160)
    for r in rows:
        lbl = r["label"]
        eff_b = r["memory"]["effective_bits"]
        acc_pct = r["extrap_l64"]["accuracy"] * 100.0
        if "StateQAT" in lbl:
            color, marker, size = "#34d399", "D", 100
        elif "Contractive" in lbl or "BDR" in lbl:
            color, marker, size = "#f59e0b", "X", 95
        elif "FP32" in lbl:
            color, marker, size = "#cbd5e1", "*", 155
        elif "ErrorFB" in lbl or "LRB" in lbl:
            color, marker, size = "#a78bfa", "^", 95
        else:
            color, marker, size = "#fb7185", "o", 70
        ax.scatter(eff_b, acc_pct, c=color, marker=marker, s=size, zorder=4, edgecolors="#0f172a", linewidths=0.7)
        ax.annotate(lbl, (eff_b, acc_pct), textcoords="offset points", xytext=(5, 4), fontsize=6.9, color="#e2e8f0")
    ax.set_xlabel("Effective State Bits / Element (incl. scales & carry/LRB buffers)")
    ax.set_ylabel("L=64 Extrapolation Recall Accuracy (%)")
    ax.set_ylim(74, 102)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("State Memory vs. L=64 Accuracy Pareto Frontier (Top-Left = Best)")
    ax.grid(True)
    plt.tight_layout()
    fig.savefig(assets_dir / "memory_accuracy_pareto.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Dual-memory scaling chart for Qwen3.5-9B-like 3:1 hybrid
    sched = DualMemoryBudgetScheduler(MODEL_PRESETS["qwen3_5_9b_like"])
    ctx_lens = [4096, 8192, 16384, 32768, 65536, 131072, 262144]
    batch = 8
    bf16_gb = [
        (sched.compute_kv_bytes(batch, l, 16) + sched.compute_state_bytes(batch, 16, "none")) / (1024**3)
        for l in ctx_lens
    ]
    kv4_st32_gb = [
        (sched.compute_kv_bytes(batch, l, 4) + sched.compute_state_bytes(batch, 16, "none")) / (1024**3)
        for l in ctx_lens
    ]
    kv4_ef4_gb = [
        (sched.compute_kv_bytes(batch, l, 4) + sched.compute_state_bytes(batch, 4, "error_feedback")) / (1024**3)
        for l in ctx_lens
    ]
    kv4_sq4_gb = [
        (sched.compute_kv_bytes(batch, l, 4) + sched.compute_state_bytes(batch, 4, "stateqat")) / (1024**3)
        for l in ctx_lens
    ]

    fig, ax = plt.subplots(figsize=(8.8, 4.8), dpi=160)
    x_labels = [f"{c // 1024}K" for c in ctx_lens]
    ax.plot(x_labels, bf16_gb, marker="o", linewidth=2.2, color="#94a3b8", label="BF16 KV + FP32 State")
    ax.plot(x_labels, kv4_st32_gb, marker="s", linewidth=2.2, color="#f87171", label="INT4 KV + FP32 State")
    ax.plot(x_labels, kv4_ef4_gb, marker="^", linewidth=2.2, color="#facc15", label="INT4 KV + INT4 State + FP16 ErrorFB")
    ax.plot(x_labels, kv4_sq4_gb, marker="D", linewidth=2.4, color="#34d399", label="INT4 KV + INT4 StateQAT (no buffer)")
    ax.set_xlabel("Context Length (batch=8, Qwen3.5-9B-like 32L 3:1 Hybrid)")
    ax.set_ylabel("Total KV + Recurrent-State Memory (GiB)")
    ax.set_title("Serving Memory Scaling: Quantized KV vs. Quantized Recurrent State")
    ax.grid(True)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(assets_dir / "memory_budget_scaling.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run StateQAT research benchmark & ablations.")
    parser.add_argument("--pretrain-steps", type=int, default=460)
    parser.add_argument("--qat-steps", type=int, default=140)
    parser.add_argument("--qat-lr", type=float, default=2e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batches", type=int, default=10)
    parser.add_argument("--threads", type=int, default=1, help="CPU torch threads (1 avoids tiny-matmul barrier overhead).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", type=str, default="outputs")
    parser.add_argument("--assets-dir", type=str, default="docs/assets")
    parser.add_argument("--reuse-teacher", action="store_true", help="Load outputs/teacher_base.pt if present.")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--pure-linear", action="store_true", help="Disable full-attention layer to isolate pure recurrent state dynamics.")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and args.threads > 0:
        torch.set_num_threads(args.threads)
    print(f"[StateQAT] Running experiment on device={device} (threads={args.threads}) ...", flush=True)

    # v_dim=32 ensures exact alignment with MXFP4 (group=32) and NVFP4 (group=16) with zero padding.
    mqar_cfg = MQARConfig(
        vocab_size=32,
        num_keys=8,
        num_values=8,
        pairs_per_seq=4,
        overwrite_pairs=1,
        seq_len=28,
        seed=args.seed,
    )
    mqar_long = MQARConfig(
        vocab_size=32,
        num_keys=8,
        num_values=8,
        pairs_per_seq=4,
        overwrite_pairs=1,
        seq_len=64,
        seed=args.seed,
    )
    layer_types = (
        ["linear_attention"] * 4
        if args.pure_linear
        else ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
    )
    model_cfg = HybridModelConfig(
        vocab_size=mqar_cfg.vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        full_attention_interval=4,
        layer_types=layer_types,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=32,
        linear_conv_kernel_dim=4,
        chunk_size=14,
        tie_word_embeddings=False,
    )

    train_gen = torch.Generator().manual_seed(123)
    pretrain_gen = torch.Generator().manual_seed(args.seed)
    eval_gen = torch.Generator().manual_seed(args.seed + 999)
    long_gen = torch.Generator().manual_seed(2026)

    def pretrain_batch_fn(bsz: int):
        return generate_mqar_batch(bsz, mqar_cfg, generator=pretrain_gen, device=device)

    def qat_batch_fn(bsz: int):
        return generate_mqar_batch(bsz, mqar_cfg, generator=train_gen, device=device)

    eval_batches = [
        generate_mqar_batch(args.batch_size, mqar_cfg, generator=eval_gen, device=device)
        for _ in range(args.eval_batches)
    ]
    eval_long = [
        generate_mqar_batch(args.batch_size, mqar_long, generator=long_gen, device=device)
        for _ in range(8)
    ]

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    teacher_path = out_dir / "teacher_base.pt"
    base_model = HybridLanguageModel(model_cfg).to(device)
    arch_desc = "4L pure Gated DeltaNet" if args.pure_linear else "3:1 hybrid Gated DeltaNet"

    if args.reuse_teacher and teacher_path.exists():
        print(f"[1/4] Loading cached FP32 teacher from {teacher_path} ...", flush=True)
        base_model.load_state_dict(torch.load(teacher_path, map_location=device, weights_only=True))
        pretrain_hist = [{"step": args.pretrain_steps - 1, "note": "loaded_from_cache"}]
    else:
        print(f"[1/4] Pretraining {arch_desc} ({sum(p.numel() for p in base_model.parameters()):,} params)...", flush=True)
        pretrain_hist = _pretrain_constant_lr(
            base_model,
            batch_fn=pretrain_batch_fn,
            steps=args.pretrain_steps,
            batch_size=args.batch_size,
            lr=8e-3,
            log_every=100,
        )
        for rec in pretrain_hist:
            print(f"      step {rec['step']:3d}: loss={rec['loss']:.4f}", flush=True)
        torch.save(base_model.state_dict(), teacher_path)
        print(f"      Pretrain done ({time.perf_counter() - t0:.1f}s) -> {teacher_path}", flush=True)

    teacher = clone_frozen_teacher(base_model)
    comparisons: list[dict] = []

    def record_eval(label: str, model: HybridLanguageModel, cfg: StateQuantConfig, extra: dict | None = None) -> dict:
        ev = evaluate_against_teacher(model, teacher, eval_batches, num_drift_points=8)
        ev64 = evaluate_against_teacher(model, teacher, eval_long, num_drift_points=8)
        mem = _measure_packed_bytes(model, cfg)
        row = {"label": label, "config": cfg.to_dict(), "memory": mem, "extrap_l64": ev64, **ev}
        if extra:
            row.update(extra)
        comparisons.append(row)
        print(
            f"  - {label:<20s} | L28 acc={ev['accuracy']*100:5.1f}% ow={ev['overwrite_accuracy']*100:5.1f}% "
            f"ex={ev['excess_nll']:+.3f} d={ev['final_state_rel_mse']:.4f} "
            f"| L64 acc={ev64['accuracy']*100:5.1f}% ex={ev64['excess_nll']:+.3f} d={ev64['final_state_rel_mse']:.4f} "
            f"| {mem['effective_bits']:4.2f}b",
            flush=True,
        )
        return row

    print("[2/4] Evaluating FP32 teacher & 2026 PTQ baselines ...", flush=True)
    fp_cfg = StateQuantConfig(enabled=False, fmt="none", bits=16)
    record_eval("FP32 Teacher", teacher, fp_cfg)

    ptq_specs = [
        ("INT8 RTN", StateQuantConfig(fmt="int", bits=8, rounding="nearest")),
        ("NVFP4 RTN", StateQuantConfig(fmt="nvfp4", bits=4, rounding="nearest")),
        ("MXFP4 RTN", StateQuantConfig(fmt="mxfp4", bits=4, rounding="nearest")),
        ("INT4 RTN", StateQuantConfig(fmt="int", bits=4, rounding="nearest")),
        ("INT4 BDR", StateQuantConfig(fmt="int", bits=4, rounding="bdr", bdr_tau=0.35)),
        ("INT4 ErrorFB", StateQuantConfig(fmt="int", bits=4, rounding="error_feedback", error_feedback_decay=0.85)),
        ("INT4 LRB(r=2)", StateQuantConfig(fmt="int", bits=4, rounding="lrb", lrb_rank=2)),
        ("INT3 RTN", StateQuantConfig(fmt="int", bits=3, rounding="nearest")),
        ("INT2 RTN", StateQuantConfig(fmt="int", bits=2, rounding="nearest")),
    ]
    for label, cfg in ptq_specs:
        base_model.set_state_quant_config(cfg)
        record_eval(label, base_model, cfg)

    base_model.set_state_quant_config(fp_cfg)

    print("[3/4] Running StateQAT (non-contractive exact-max scaling) & ablations ...", flush=True)
    qat_specs = [
        # Negative ablation: proves learned clipping < 1.0 causes the Recurrent Contraction Trap!
        ("INT4 Contractive", StateQuantConfig(fmt="int", bits=4, learnable_scale=True, allow_contractive_clip=True), False, True, False, 5e-3, 120),
        # Non-contractive StateQAT variants (zero runtime residual/LRB buffer!)
        ("INT4 StateQAT(g)", StateQuantConfig(fmt="int", bits=4, learnable_scale=False), True, False, False, 1e-3, args.qat_steps),
        ("INT4 StateQAT(g+L)", StateQuantConfig(fmt="int", bits=4, learnable_scale=False), True, False, True, args.qat_lr, args.qat_steps),
        ("MXFP4 StateQAT(g+L)", StateQuantConfig(fmt="mxfp4", bits=4, learnable_scale=False), True, False, True, args.qat_lr, args.qat_steps),
        ("INT3 StateQAT(g)", StateQuantConfig(fmt="int", bits=3, learnable_scale=False), True, False, False, 1e-3, args.qat_steps),
        ("INT3 StateQAT(g+L)", StateQuantConfig(fmt="int", bits=3, learnable_scale=False), True, False, True, args.qat_lr, args.qat_steps),
        ("INT2 StateQAT(g)", StateQuantConfig(fmt="int", bits=2, learnable_scale=False), True, False, False, 1e-3, args.qat_steps),
        ("INT2 StateQAT(g+L)", StateQuantConfig(fmt="int", bits=2, learnable_scale=False), True, False, True, args.qat_lr, args.qat_steps),
    ]
    best_model = None
    best_row = None
    for label, cfg, ag, asc, use_lora, lr, steps in qat_specs:
        adapted, info = run_stateqat_adaptation(
            base_model,
            quant_config=cfg,
            batch_fn=qat_batch_fn,
            steps=steps,
            batch_size=args.batch_size,
            lr=lr,
            kl_weight=1.0,
            state_weight=1.0,
            cosine_weight=0.5,
            ce_weight=0.1,
            adapt_gates=ag,
            adapt_scales=asc,
            use_lora=use_lora,
            lora_rank=4,
            teacher=teacher,
        )
        if use_lora:
            merge_lora_adapters(adapted)
        row = record_eval(label, adapted, cfg, extra={"param_summary": info["param_summary"]})
        if label == "INT4 StateQAT(g+L)":
            best_model = adapted
            best_row = row

    elapsed = round(time.perf_counter() - t0, 2)
    results = {
        "device": str(device),
        "arch_label": arch_desc,
        "elapsed_seconds": elapsed,
        "model_config": model_cfg.to_dict(),
        "mqar_config": mqar_cfg.__dict__,
        "mqar_extrap_config": mqar_long.__dict__,
        "pretrain_history": pretrain_hist,
        "comparisons": comparisons,
    }
    res_path = out_dir / "experiment_results.json"
    res_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    if best_model is not None and best_row is not None:
        save_stateqat_checkpoint(
            best_model,
            out_dir / "hf_checkpoint",
            eval_results=best_row,
            repo_id="Kiriti96-Ray/stateqat-minihybrid-int4",
        )

    if not args.skip_plots:
        print("[4/4] Generating 4 plots in docs/assets/ ...", flush=True)
        _generate_plots(results, Path(args.assets_dir))

    print(f"[StateQAT] Complete in {elapsed:.1f}s -> {res_path}", flush=True)


if __name__ == "__main__":
    main()
