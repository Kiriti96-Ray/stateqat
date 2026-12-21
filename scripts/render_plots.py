"""Render publication-quality dark-mode plots directly from outputs/experiment_results.json."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_stateqat")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from stateqat.scheduler import MODEL_PRESETS, DualMemoryBudgetScheduler


def render_all(results_path: Path, assets_dir: Path) -> None:
    results = json.loads(results_path.read_text(encoding="utf-8"))
    rows = results["comparisons"]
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
            "grid.alpha": 0.55,
            "font.size": 10,
        }
    )

    # 1. Retrieval Accuracy (L=28 & L=64) + Excess NLL (L=64)
    labels = [r["label"] for r in rows]
    accs_28 = [r["accuracy"] * 100.0 for r in rows]
    accs_64 = [r["extrap_l64"]["accuracy"] * 100.0 for r in rows]
    excess_64 = [r["extrap_l64"]["excess_nll"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=160)
    x = list(range(len(labels)))
    w = 0.38
    ax1.bar([i - w / 2 for i in x], accs_28, width=w, color="#38bdf8", label="In-Dist (L=28)")
    bars64 = ax1.bar([i + w / 2 for i in x], accs_64, width=w, color="#34d399", label="Extrap (L=64, 2.3x)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=38, ha="right", fontsize=7.8)
    ax1.set_ylabel("MQAR + Overwrite Accuracy (%)")
    ax1.set_ylim(55, 105)
    ax1.set_title("Recall Accuracy: In-Distribution vs. 2.3x Length Extrapolation")
    ax1.grid(axis="y")
    ax1.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5, loc="lower left")
    for b in bars64:
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 0.6, f"{h:.1f}", ha="center", fontsize=5.8, color="#f1f5f9")

    colors = [
        "#34d399" if "StateQAT" in lbl
        else ("#f59e0b" if "Contractive" in lbl
              else ("#94a3b8" if "FP32" in lbl
                    else ("#a78bfa" if ("ErrorFB" in lbl or "LRB" in lbl) else "#fb7185")))
        for lbl in labels
    ]
    ax2.bar(x, excess_64, color=colors, width=0.62)
    ax2.axhline(0.0, color="#cbd5e1", linewidth=0.9)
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

    # 2. Log-scale L=64 State Frobenius Drift Curves
    fig, ax = plt.subplots(figsize=(9.6, 5.0), dpi=160)
    palette = {
        "INT2 RTN": ("#f43f5e", "--", "o"),
        "INT2 StateQAT(g+L)": ("#a3e635", "-", "D"),
        "INT3 RTN": ("#e879f9", "--", "o"),
        "INT3 StateQAT(g+L)": ("#38bdf8", "-", "D"),
        "MXFP4 RTN": ("#fb923c", "--", "o"),
        "MXFP4 StateQAT(g+L)": ("#2dd4bf", "-", "D"),
        "INT4 RTN": ("#f87171", "--", "o"),
        "INT4 StateQAT(g+L)": ("#34d399", "-", "D"),
        "INT4 ErrorFB": ("#facc15", ":", "^"),
        "INT4 LRB(r=2)": ("#a78bfa", ":", "^"),
    }
    for r in rows:
        lbl = r["label"]
        if lbl in palette:
            col, ls, mk = palette[lbl]
            curve = [max(v, 1e-4) for v in r["extrap_l64"]["state_rel_mse_curve"]]
            ax.plot(
                r["extrap_l64"]["drift_steps"],
                curve,
                linestyle=ls,
                marker=mk,
                markersize=4.5,
                linewidth=2.1,
                color=col,
                label=lbl,
            )
    ax.set_yscale("log")
    ax.set_xlabel("Sequence Position t (L=64 Extrapolation)")
    ax.set_ylabel("Relative State Drift (log scale)  ||S_q - S_fp||_F^2 / ||S_fp||_F^2")
    ax.set_title("Long-Horizon Recurrent State Drift (L=64, 2.3x Train Length)")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", ncol=2, fontsize=8.0, loc="upper right")
    plt.tight_layout()
    fig.savefig(assets_dir / "state_drift_curves.png", bbox_inches="tight")
    plt.close(fig)

    # 3. Clean Zero-Overlap Memory vs. L=64 Accuracy Pareto Frontier
    offsets = {
        "INT2 RTN": (8, -11),
        "INT2 StateQAT(g)": (8, -2),
        "INT2 StateQAT(g+L)": (8, 9),
        "INT3 RTN": (8, -12),
        "INT3 StateQAT(g)": (-82, -10),
        "INT3 StateQAT(g+L)": (-95, 10),
        "MXFP4 RTN": (-6, -24),
        "MXFP4 StateQAT(g+L)": (-104, 15),
        "INT4 RTN": (8, -22),
        "INT4 StateQAT(g)": (12, -8),
        "INT4 StateQAT(g+L)": (-46, 30),
        "INT4 Contractive": (9, -3),
        "NVFP4 RTN": (20, 8),
        "INT4 LRB(r=2)": (-16, -28),
        "INT8 RTN": (8, 8),
        "INT4 ErrorFB": (-34, -18),
        "FP32 Teacher": (-40, -18),
    }
    fig, ax = plt.subplots(figsize=(10.2, 5.4), dpi=160)
    for r in rows:
        lbl = r["label"]
        if lbl == "INT4 BDR":
            continue  # annotated in inset note (63.8%) to preserve tight Pareto zoom
        eff_b = r["memory"]["effective_bits"]
        acc_pct = r["extrap_l64"]["accuracy"] * 100.0
        if "StateQAT" in lbl:
            color, marker, size = "#34d399", "D", 100
        elif "Contractive" in lbl:
            color, marker, size = "#f59e0b", "X", 105
        elif "FP32" in lbl:
            color, marker, size = "#cbd5e1", "*", 165
        elif "ErrorFB" in lbl or "LRB" in lbl:
            color, marker, size = "#a78bfa", "^", 100
        else:
            color, marker, size = "#fb7185", "o", 72
        ax.scatter(eff_b, acc_pct, c=color, marker=marker, s=size, zorder=4, edgecolors="#0f172a", linewidths=0.8)
        dx, dy = offsets.get(lbl, (7, 4))
        ax.annotate(
            lbl,
            (eff_b, acc_pct),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=7.3,
            color="#f1f5f9",
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.6} if abs(dx) > 15 or abs(dy) > 9 else None,
        )
    ax.text(
        0.02,
        0.05,
        "Note: INT4 BDR (4.50b, 63.8% at L=64) falls below axis limit\n"
        "due to systematic decay over-erasure (see bar chart).",
        transform=ax.transAxes,
        fontsize=7.5,
        color="#fcd34d",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#0f172a", "edgecolor": "#475569", "alpha": 0.9},
    )
    ax.set_xlabel("Effective State Bits / Element (incl. scales & carry/LRB buffers)")
    ax.set_ylabel("L=64 Extrapolation Recall Accuracy (%)")
    ax.set_xlim(2.15, 37.0)
    ax.set_ylim(79.5, 101.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks([2, 4, 8, 16, 32])
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("State Memory vs. L=64 Accuracy Pareto Frontier (Top-Left = Best)")
    ax.grid(True)
    plt.tight_layout()
    fig.savefig(assets_dir / "memory_accuracy_pareto.png", bbox_inches="tight")
    plt.close(fig)

    # 4. Dual-Panel Serving Memory Scaling (Qwen3.5-9B-like 32L 3:1 Hybrid)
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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), dpi=160)
    x_labels = [f"{c // 1024}K" for c in ctx_lens]
    ax1.plot(x_labels, bf16_gb, marker="o", linewidth=2.2, color="#94a3b8", label="BF16 KV + FP32 State")
    ax1.plot(x_labels, kv4_st32_gb, marker="s", linewidth=2.2, color="#f87171", label="INT4 KV + FP32 State")
    ax1.plot(x_labels, kv4_ef4_gb, marker="^", linewidth=2.2, color="#facc15", label="INT4 KV + INT4 ErrorFB")
    ax1.plot(x_labels, kv4_sq4_gb, marker="D", linewidth=2.4, color="#34d399", label="INT4 KV + INT4 StateQAT")
    ax1.set_xlabel("Context Length (batch=8)")
    ax1.set_ylabel("Total KV + Recurrent-State Memory (GiB)")
    ax1.set_title("End-to-End KV + State Scaling (4K -> 256K)")
    ax1.grid(True)
    ax1.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.0)

    # Panel 2: Fixed recurrent-state memory only (batch=8, Qwen3.5-9B-like)
    state_labels = ["FP32\nState", "INT4 +\nErrorFB", "INT4 +\nLRB(r=2)", "INT4\nStateQAT", "MXFP4\nStateQAT", "INT3\nStateQAT", "INT2\nStateQAT"]
    state_mb = [
        sched.compute_state_bytes(batch, 16, "none") / (1024**2),
        sched.compute_state_bytes(batch, 4, "error_feedback") / (1024**2),
        sched.compute_state_bytes(batch, 4, "lrb") / (1024**2),
        sched.compute_state_bytes(batch, 4, "stateqat") / (1024**2),
        sched.compute_state_bytes(batch, 4, "mxfp4") / (1024**2),
        sched.compute_state_bytes(batch, 3, "stateqat") / (1024**2),
        sched.compute_state_bytes(batch, 2, "stateqat") / (1024**2),
    ]
    bar_cols = ["#94a3b8", "#facc15", "#a78bfa", "#34d399", "#2dd4bf", "#38bdf8", "#a3e635"]
    sb = ax2.bar(state_labels, state_mb, color=bar_cols, width=0.62)
    ax2.set_ylabel("Recurrent-State VRAM (MiB, batch=8)")
    ax2.set_title("Recurrent-State Footprint Only (Zero Extra Buffer Wins)")
    ax2.grid(axis="y")
    for bar, val in zip(sb, state_mb):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 12, f"{val:.0f} MiB", ha="center", fontsize=7.6, color="#f1f5f9")

    fig.suptitle("Serving Memory Analysis — Qwen3.5-9B-like 32L 3:1 Hybrid (batch=8)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    fig.savefig(assets_dir / "memory_budget_scaling.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Render polished plots from experiment JSON.")
    parser.add_argument("--results", type=str, default="outputs/experiment_results.json")
    parser.add_argument("--assets-dir", type=str, default="docs/assets")
    args = parser.parse_args()
    render_all(Path(args.results), Path(args.assets_dir))
    print(f"Rendered 4 plots -> {args.assets_dir}")


if __name__ == "__main__":
    main()
