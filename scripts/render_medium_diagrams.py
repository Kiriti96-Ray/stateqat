"""Render crisp Medium-ready editorial diagrams and a results table PNG.

Medium's editor strips SVG, Mermaid, and HTML tables on paste, so generating
high-DPI PNG diagrams ensures clean, publication-grade visuals when dragged
or uploaded directly into a Medium story.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_stateqat_medium")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt

BG = "#0b1220"
PANEL = "#152033"
PANEL2 = "#0f172a"
EDGE = "#334155"
TEXT = "#f8fafc"
MUTED = "#94a3b8"
GREEN = "#34d399"
BLUE = "#38bdf8"
PURPLE = "#a78bfa"
AMBER = "#f59e0b"
RED = "#fb7185"


def _box(ax, x, y, w, h, title, body, edge=EDGE, fill=PANEL, title_col=TEXT, body_col="#cbd5e1", tsize=10.5, bsize=8.4, rad=0.6):
    p = mpatches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.12,rounding_size={rad}",
        facecolor=fill, edgecolor=edge, linewidth=1.6,
    )
    ax.add_patch(p)
    if body:
        ax.text(x + w / 2, y + h * 0.68, title, color=title_col, fontsize=tsize, fontweight="bold", ha="center", va="center")
        ax.text(x + w / 2, y + h * 0.30, body, color=body_col, fontsize=bsize, ha="center", va="center", linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, color=title_col, fontsize=tsize, fontweight="bold", ha="center", va="center")


def _arrow(ax, x1, y1, x2, y2, col=BLUE, lw=2.0, label="", lx=0, ly=0):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops={"arrowstyle": "-|>,head_width=0.35,head_length=0.5", "color": col, "lw": lw},
    )
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, color=col, fontsize=7.6, fontweight="bold", ha="center", va="center")


def render_dual_bottleneck(out_path: Path) -> None:
    fig = plt.figure(figsize=(11.5, 5.2), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 48)
    ax.axis("off")

    ax.text(50, 44.3, "The Dual Memory Bottleneck in 3:1 Hybrid LLMs", color=TEXT, fontsize=16.5, fontweight="bold", ha="center")
    ax.text(50, 41.0, "Qwen3.5-class stacks pair 3 Gated DeltaNet layers with 1 Full Softmax Attention layer", color=MUTED, fontsize=9.8, ha="center")

    # Left: Hybrid layer stack
    stack_x, stack_w = 5.5, 22.0
    _box(ax, stack_x, 6.0, stack_w, 31.0, "", "", edge=EDGE, fill=PANEL2, rad=0.9)
    ax.text(stack_x + stack_w / 2, 34.5, "4-Layer Repeating Block", color="#e2e8f0", fontsize=10.0, fontweight="bold", ha="center")
    layer_specs = [
        (26.5, "Layer 4N+1: Gated DeltaNet", "Linear Attention", GREEN, "#064e3b"),
        (19.8, "Layer 4N+2: Gated DeltaNet", "Linear Attention", GREEN, "#064e3b"),
        (13.1, "Layer 4N+3: Gated DeltaNet", "Linear Attention", GREEN, "#064e3b"),
        (6.8,  "Layer 4N+4: Full GQA", "Softmax Attention", BLUE, "#0c4a6e"),
    ]
    for ly, lt, ls, ec, fc in layer_specs:
        _box(ax, stack_x + 1.4, ly, stack_w - 2.8, 5.1, lt, ls, edge=ec, fill=fc, title_col=TEXT, body_col="#e2e8f0", tsize=8.2, bsize=7.0, rad=0.4)

    # Top right: Softmax KV cache
    _box(
        ax, 34.5, 22.5, 60.0, 14.5,
        "Memory #1: Softmax KV Cache   (25% of layers)",
        "Grows linearly with sequence length:  O(B × L × H_kv × D)\n"
        "Quantizing KV cache to 4-bit is nearly lossless in late-2026 benchmarks.\n"
        "Example (Qwen3.5-9B-like, batch=8, L=128K):  32.0 GiB (BF16)  →  ~9.0 GiB (INT4)",
        edge=BLUE, fill=PANEL, title_col=BLUE, bsize=8.6, tsize=11.0, rad=0.7
    )

    # Bottom right: Recurrent state
    _box(
        ax, 34.5, 5.8, 60.0, 14.2,
        "Memory #2: Recurrent State Matrix S_t   (75% of layers)",
        "Fixed-size per sequence:  O(B × H_v × K × V)  — re-quantized EVERY token step!\n"
        "Naive 4-bit RTN compounds rounding error; often left in FP32 (384 MiB @ batch=8).\n"
        "ErrorFB cuts drift at 20.5b (242 MiB)  •  StateQAT needs 2.5–4.5b (26–50 MiB, 0 buffer)!",
        edge=GREEN, fill=PANEL, title_col=GREEN, bsize=8.6, tsize=11.0, rad=0.7
    )

    _arrow(ax, 27.6, 23.0, 34.3, 14.0, col=GREEN, lw=2.3)
    _arrow(ax, 27.6, 9.4, 34.3, 29.0, col=BLUE, lw=2.3)

    fig.savefig(out_path, dpi=150, facecolor=BG)
    plt.close(fig)


def render_stateqat_pipeline(out_path: Path) -> None:
    fig = plt.figure(figsize=(11.8, 5.8), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    ax.text(50, 48.2, "How StateQAT Works: Offline Gate Adaptation → Zero-Buffer Serving", color=TEXT, fontsize=15.5, fontweight="bold", ha="center")

    # Stage 1 band: Training (generous headroom above curved teacher arc)
    _box(ax, 3.0, 26.0, 94.0, 20.6, "", "", edge="#1e3a5f", fill=PANEL2, rad=0.8)
    ax.text(5.2, 45.0, "STAGE 1  •  OFFLINE STATEQAT DISTILLATION  (Backbone, MLPs, Norms & Embeddings Frozen)", color=BLUE, fontsize=8.8, fontweight="bold", va="center")

    _box(ax, 5.5, 32.8, 22.0, 7.2, "Frozen FP32 Teacher", "Full-precision states S_fp\n& clean teacher logits p_fp", edge="#94a3b8", fill=PANEL, title_col=TEXT, tsize=9.5, bsize=7.8)
    _box(ax, 5.5, 28.0, 22.0, 3.6, "Same Input Sequence", "", edge=EDGE, fill="#1e293b", title_col=MUTED, tsize=8.0)

    _box(ax, 34.5, 29.6, 27.5, 10.4, "Quantized Student\n(Gates + Optional LoRA)", "Only ~0.9%–4.9% trainable:\n• a_proj, b_proj, A_log, dt_bias\n• Optional rank-4 LoRA (q,k,v,o)\n• Non-contractive clip = 1.0", edge=GREEN, fill="#064e3b", title_col=GREEN, tsize=9.3, bsize=7.6)

    _box(ax, 69.0, 29.6, 25.5, 10.4, "StateQAT Loss", "λ1 · KL(p_fp || p_q)\n+ λ2 · Rel-MSE(S_q, S_fp)\n+ λ3 · (1 - cos(S_q, S_fp))\n+ λ4 · CE  @ log-spaced t", edge=PURPLE, fill="#2e1065", title_col=PURPLE, tsize=9.6, bsize=7.7)

    # Route teacher arrow cleanly between header and Quantized Student box
    ax.annotate(
        "", xy=(81.5, 40.2), xytext=(16.5, 40.2),
        arrowprops={"arrowstyle": "-|>,head_width=0.34,head_length=0.48", "color": "#cbd5e1", "lw": 1.8, "connectionstyle": "arc3,rad=-0.06"},
    )
    ax.text(49.0, 42.1, "S_fp, p_fp  (detached teacher targets)", color="#cbd5e1", fontsize=7.6, fontweight="bold", ha="center",
            bbox={"boxstyle": "round,pad=0.16", "facecolor": PANEL2, "edgecolor": "none"})
    _arrow(ax, 27.6, 29.8, 34.3, 32.8, col=BLUE, lw=1.8)
    _arrow(ax, 62.1, 34.8, 68.8, 34.8, col=GREEN, lw=2.0, label="S_q, p_q", ly=-1.55)
    # Backward arc cleanly below boxes
    ax.annotate("", xy=(48.2, 29.4), xytext=(81.5, 29.4), arrowprops={"arrowstyle": "-|>,head_width=0.32,head_length=0.45", "color": AMBER, "lw": 1.6, "linestyle": "--", "connectionstyle": "arc3,rad=-0.12"})
    ax.text(64.8, 26.85, "STE gradients → adapt gates only", color=AMBER, fontsize=7.6, fontweight="bold", ha="center",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": PANEL2, "edgecolor": "none"})

    # Stage 2 band: Zero-buffer serving
    _box(ax, 3.0, 4.0, 94.0, 18.8, "", "", edge="#065f46", fill=PANEL2, rad=0.8)
    ax.text(5.2, 20.4, "STAGE 2  •  ZERO-BUFFER DEPLOYMENT  (Merge LoRA → Pure Packed State in Fused Triton CUDA Kernel)", color=GREEN, fontsize=9.0, fontweight="bold", va="center")

    _box(ax, 5.5, 7.6, 19.5, 10.2, "HBM In", "Packed UINT8\nINT4 / INT8 State\n+ FP16 Scales", edge=BLUE, fill=PANEL, title_col=BLUE, tsize=9.8, bsize=7.9)
    _box(ax, 29.5, 7.6, 19.0, 10.2, "SRAM Unpack", "On-the-fly nibble\nunpack to FP32\nregisters", edge=GREEN, fill=PANEL, title_col=GREEN, tsize=9.5, bsize=7.9)
    _box(ax, 52.8, 7.6, 20.5, 10.2, "Gated Delta Rule", "S = e^g · S\nδ = v - Sᵀk\nS += β · k δᵀ", edge=PURPLE, fill=PANEL, title_col=PURPLE, tsize=9.5, bsize=7.8)
    _box(ax, 77.5, 7.6, 17.0, 10.2, "HBM Out", "o_t = Sᵀq\nRequant + Repack\n(0 sidecar bytes!)", edge=GREEN, fill="#064e3b", title_col=GREEN, tsize=9.5, bsize=7.8)

    _arrow(ax, 25.1, 12.7, 29.3, 12.7, col=BLUE)
    _arrow(ax, 48.6, 12.7, 52.6, 12.7, col=GREEN)
    _arrow(ax, 73.4, 12.7, 77.3, 12.7, col=PURPLE)

    # Connect Stage 1 -> Stage 2
    _arrow(ax, 48.2, 26.2, 48.2, 22.9, col=GREEN, lw=2.3, label="Export Merged Checkpoint", lx=11.5)

    fig.savefig(out_path, dpi=150, facecolor=BG)
    plt.close(fig)


def render_failure_modes(out_path: Path) -> None:
    fig = plt.figure(figsize=(11.5, 4.9), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    ax.text(50, 40.5, "Two Hidden Failure Modes in Recurrent-State Quantization", color=TEXT, fontsize=15.5, fontweight="bold", ha="center")
    ax.text(50, 37.3, "Why techniques that work on static LLM weights break when applied step-by-step inside a recurrence", color=MUTED, fontsize=9.2, ha="center")

    # Left card: Contraction Trap
    _box(ax, 4.0, 5.0, 43.5, 29.5, "", "", edge=AMBER, fill=PANEL, rad=0.8)
    ax.text(25.75, 31.3, "1. The Recurrent Contraction Trap", color=AMBER, fontsize=12.0, fontweight="bold", ha="center")
    ax.text(25.75, 27.6, "Standard LSQ learned clipping  (clip_scale < 1.0)", color="#cbd5e1", fontsize=8.8, ha="center")
    _box(ax, 7.0, 19.6, 37.5, 5.6, "Every head shrinks clip_scale  1.00  →  ~0.933", "Harmless on static weights; fatal when repeated every token!", edge=AMBER, fill=PANEL2, title_col=TEXT, tsize=8.6, bsize=7.4)
    _arrow(ax, 25.75, 19.4, 25.75, 16.5, col=AMBER, lw=2.0)
    _box(ax, 7.0, 10.6, 37.5, 5.6, "Compounded Peak Loss:  0.933^64  ≈  1.3%", "Measured INT4 L=64:  97.7% → 82.1%  (+0.774 nats!)", edge=RED, fill="#3f1220", title_col=RED, tsize=8.7, bsize=7.5)
    ax.text(25.75, 7.4, "Fix:  Enforce non-contractive exact-max scaling  (clip ≥ 1.0)", color=GREEN, fontsize=8.8, fontweight="bold", ha="center")

    # Right card: Naive Post-Decay BDR
    _box(ax, 52.5, 5.0, 43.5, 29.5, "", "", edge=RED, fill=PANEL, rad=0.8)
    ax.text(74.25, 31.3, "2. Naive Post-Decay BDR Over-Erasure", color=RED, fontsize=12.0, fontweight="bold", ha="center")
    ax.text(74.25, 27.6, "Bounded Directional Rounding placed AFTER decay", color="#cbd5e1", fontsize=8.8, ha="center")
    _box(ax, 55.5, 19.6, 37.5, 5.6, "Decay creates tiny negative deltas:  δ = S·e^g - S < 0", "BDR sees a sub-LSB update & nudges down via floor()", edge=RED, fill=PANEL2, title_col=TEXT, tsize=8.4, bsize=7.4)
    _arrow(ax, 74.25, 19.4, 74.25, 16.5, col=RED, lw=2.0)
    _box(ax, 55.5, 10.6, 37.5, 5.6, "Systematic Downward Bias Every Distractor Step", "Measured INT4:  98.0% → 77.9% (L=28)  |  63.8% (L=64)!", edge=RED, fill="#3f1220", title_col=RED, tsize=8.5, bsize=7.5)
    ax.text(74.25, 7.4, "Fix:  Guard content writes only — never exponential decay", color=GREEN, fontsize=8.8, fontweight="bold", ha="center")

    fig.savefig(out_path, dpi=150, facecolor=BG)
    plt.close(fig)


def render_results_table(results: dict, out_path: Path) -> None:
    rows = results["comparisons"]
    col_labels = ["Method", "Eff. Bits", "vs FP32", "L=28 Recall", "L=28 OW", "L=64 Extrap", "L=64 ExNLL", "L=64 Drift"]
    table_data = []
    highlight = []
    bad = []
    for r in rows:
        eff = r["memory"]["effective_bits"]
        comp = f"{32.0 / eff:.1f}x"
        table_data.append([
            r["label"],
            f"{eff:.2f}",
            comp,
            f"{r['accuracy']*100:.1f}%",
            f"{r['overwrite_accuracy']*100:.1f}%",
            f"{r['extrap_l64']['accuracy']*100:.1f}%",
            f"{r['extrap_l64']['excess_nll']:+.3f}",
            f"{r['extrap_l64']['final_state_rel_mse']:.4f}",
        ])
        highlight.append("StateQAT" in r["label"])
        bad.append("BDR" in r["label"] or "Contractive" in r["label"])

    fig, ax = plt.subplots(figsize=(11.5, 6.8), facecolor=BG)
    ax.set_facecolor(BG)
    ax.axis("off")
    ax.set_title(
        "Complete Measured Benchmark — 4L Gated DeltaNet (MQAR + Key Overwrites)",
        color=TEXT, fontsize=13.5, fontweight="bold", pad=16,
    )

    tbl = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        cellLoc="center",
        loc="center",
        colWidths=[0.25, 0.095, 0.09, 0.115, 0.10, 0.115, 0.115, 0.11],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.0)
    tbl.scale(1.0, 1.62)

    for (r_idx, c_idx), cell in tbl.get_celld().items():
        cell.set_edgecolor("#273449")
        if r_idx == 0:
            cell.set_facecolor("#0f172a")
            cell.set_text_props(color=BLUE, fontweight="bold")
        else:
            if highlight[r_idx - 1]:
                cell.set_facecolor("#063329")
                cell.set_text_props(color="#ecfdf5", fontweight="bold" if c_idx in (0, 1, 5, 7) else "normal")
            elif bad[r_idx - 1]:
                cell.set_facecolor("#3a1521")
                cell.set_text_props(color="#fecdd3")
            elif r_idx % 2 == 0:
                cell.set_facecolor("#152033")
                cell.set_text_props(color="#e2e8f0")
            else:
                cell.set_facecolor("#10192b")
                cell.set_text_props(color="#e2e8f0")
            if c_idx == 0:
                cell.get_text().set_ha("left")

    fig.text(
        0.5, 0.025,
        "Effective bits measured directly via uint8 pack_state() incl. scales & sidecar buffers.  LoRA rank-4 merged before eval (0 inference overhead).",
        color=MUTED, fontsize=8.0, ha="center",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    fig.savefig(out_path, dpi=150, facecolor=BG)
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out_dir = root / "docs" / "medium" / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads((root / "docs" / "assets" / "experiment_results.json").read_text(encoding="utf-8"))

    render_dual_bottleneck(out_dir / "diagram_dual_bottleneck.png")
    render_stateqat_pipeline(out_dir / "diagram_stateqat_pipeline.png")
    render_failure_modes(out_dir / "diagram_failure_modes.png")
    render_results_table(results, out_dir / "table_results_medium.png")
    print(f"Rendered 4 Medium diagrams -> {out_dir}")


if __name__ == "__main__":
    main()
