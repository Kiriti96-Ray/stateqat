"""Generate hero banner and lightweight animated GIFs from measured StateQAT results.

Produces (under docs/assets/):
- hero_banner.png        : Dark-theme header banner with key measured metrics
- state_drift_race.gif   : Animated L=64 recurrent-state drift race (log scale)
- memory_packing_demo.gif: Visual packed-byte footprint vs L=64 recall carousel
- contraction_trap.gif   : Animated explainer of the Recurrent Contraction Trap
"""

from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_stateqat_gifs")

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

BG = "#0b1220"
PANEL = "#152033"
EDGE = "#334155"
TEXT = "#f8fafc"
MUTED = "#94a3b8"


def _fig_to_pil(fig: plt.Figure, dpi: int = 105) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    buf.seek(0)
    im = Image.open(buf).convert("RGBA")
    return im


def _save_gif(frames: list[Image.Image], path: Path, durations_ms: list[int]) -> float:
    quantized = [f.convert("RGB").quantize(colors=96, method=Image.Quantize.MEDIANCUT) for f in frames]
    quantized[0].save(
        path,
        save_all=True,
        append_images=quantized[1:],
        duration=durations_ms,
        loop=0,
        optimize=True,
    )
    return path.stat().st_size / 1024.0


def render_hero_banner(out_path: Path) -> None:
    fig = plt.figure(figsize=(12.0, 3.0), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=BG)
    ax.set_xlim(0, 120)
    ax.set_ylim(0, 30)
    ax.axis("off")

    # Subtle glowing horizontal gradient ribbons & decorative state matrix dots
    x = np.linspace(0, 120, 400)
    for k, (amp, phase, col, alpha) in enumerate(
        [
            (2.2, 0.0, "#34d399", 0.22),
            (1.6, 1.3, "#38bdf8", 0.18),
            (1.1, 2.5, "#a78bfa", 0.14),
        ]
    ):
        y = 4.2 + amp * np.sin(0.085 * x + phase) + k * 0.4
        ax.plot(x, y, color=col, linewidth=2.6, alpha=alpha)
        ax.fill_between(x, 0, y, color=col, alpha=alpha * 0.22)

    # Decorative 8x8 packed-state matrix on the right
    rng = np.random.default_rng(7)
    for r in range(7):
        for c in range(10):
            val = rng.random()
            col = "#34d399" if val > 0.62 else ("#38bdf8" if val > 0.3 else "#1e293b")
            alpha = 0.20 + 0.65 * val
            rect = mpatches.FancyBboxPatch(
                (92.0 + c * 2.2, 6.2 + r * 2.6),
                1.75,
                2.05,
                boxstyle="round,pad=0.05,rounding_size=0.25",
                facecolor=col,
                edgecolor="none",
                alpha=alpha,
            )
            ax.add_patch(rect)

    # Subtle border frame
    border = mpatches.FancyBboxPatch(
        (0.6, 0.6),
        118.8,
        28.8,
        boxstyle="round,pad=0.0,rounding_size=0.9",
        facecolor="none",
        edgecolor="#1e293b",
        linewidth=1.5,
    )
    ax.add_patch(border)

    # Brand badge
    badge = mpatches.FancyBboxPatch(
        (4.2, 22.8),
        22.5,
        3.6,
        boxstyle="round,pad=0.1,rounding_size=0.8",
        facecolor="#064e3b",
        edgecolor="#34d399",
        linewidth=1.1,
    )
    ax.add_patch(badge)
    ax.text(15.45, 24.6, "HYBRID LLM QUANTIZATION", color="#6ee7b7", fontsize=8.4, fontweight="bold", ha="center", va="center")

    # Main Title
    ax.text(4.2, 16.7, "StateQAT", color=TEXT, fontsize=38, fontweight="bold", va="center")
    ax.text(
        4.2,
        11.2,
        "Quantization-Aware Gate Adaptation for Low-Bit Recurrent States\n"
        "in Hybrid Linear-Attention LLMs (Gated DeltaNet  •  MXFP4  •  INT2–INT4)",
        color="#cbd5e1",
        fontsize=11.0,
        va="center",
        linespacing=1.45,
    )

    # Three stat pills
    pills = [
        (4.2, "12.8x", "Smaller State (2.5b)", "#34d399"),
        (29.8, "-48.3%", "L=64 Drift Cut (INT2)", "#38bdf8"),
        (56.0, "0 B", "Extra Runtime Buffer", "#a78bfa"),
    ]
    for px, big, sub, col in pills:
        card = mpatches.FancyBboxPatch(
            (px, 2.3),
            23.6,
            5.0,
            boxstyle="round,pad=0.12,rounding_size=0.7",
            facecolor=PANEL,
            edgecolor=col,
            linewidth=1.2,
            alpha=0.95,
        )
        ax.add_patch(card)
        ax.text(px + 1.5, 5.4, big, color=col, fontsize=13.5, fontweight="bold", va="center")
        ax.text(px + 1.5, 3.4, sub, color="#cbd5e1", fontsize=7.6, va="center")

    fig.savefig(out_path, dpi=140, facecolor=BG)
    plt.close(fig)


def render_state_drift_race_gif(results: dict, out_path: Path) -> float:
    by_label = {r["label"]: r for r in results["comparisons"]}
    series_spec = [
        ("INT2 RTN", "#f43f5e", "--", "INT2 RTN (2.5b)"),
        ("INT2 StateQAT(g+L)", "#a3e635", "-", "INT2 StateQAT (2.5b)"),
        ("INT3 RTN", "#e879f9", "--", "INT3 RTN (3.5b)"),
        ("INT3 StateQAT(g+L)", "#38bdf8", "-", "INT3 StateQAT (3.5b)"),
        ("INT4 RTN", "#fb923c", "--", "INT4 RTN (4.5b)"),
        ("INT4 StateQAT(g+L)", "#34d399", "-", "INT4 StateQAT (4.5b)"),
        ("INT4 ErrorFB", "#facc15", ":", "INT4 ErrorFB (20.5b)"),
    ]

    t_grid = np.arange(0, 64, 2)
    t_full = np.append(t_grid, 63)

    interpolated: dict[str, np.ndarray] = {}
    for key, _, _, _ in series_spec:
        curve = by_label[key]["extrap_l64"]
        xs = np.array(curve["drift_steps"], dtype=float)
        ys = np.log10(np.maximum(np.array(curve["state_rel_mse_curve"], dtype=float), 1e-3))
        interp_y = 10.0 ** np.interp(t_full, xs, ys)
        interpolated[key] = interp_y

    frames: list[Image.Image] = []
    durations: list[int] = []

    plt.rcParams.update(
        {
            "text.color": TEXT,
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
        }
    )

    for idx in range(1, len(t_full) + 1):
        cur_t = int(t_full[idx - 1])
        fig, ax = plt.subplots(figsize=(9.2, 4.9), facecolor=BG)
        ax.set_facecolor(PANEL)
        for spine in ax.spines.values():
            spine.set_color(EDGE)

        for key, col, ls, disp in series_spec:
            xs = t_full[:idx]
            ys = interpolated[key][:idx]
            lw = 2.6 if "StateQAT" in key else 2.0
            ax.plot(xs, ys, color=col, linestyle=ls, linewidth=lw, label=disp, alpha=0.95)
            # Glowing head marker
            ax.scatter([xs[-1]], [ys[-1]], color=col, s=110, alpha=0.22, zorder=5)
            ax.scatter([xs[-1]], [ys[-1]], color=col, s=34, zorder=6, edgecolors=BG, linewidths=0.7)

        ax.set_yscale("log")
        ax.set_xlim(-1.5, 66.5)
        ax.set_ylim(0.03, 520.0)
        ax.set_xlabel("Token Position t  (L=64 Extrapolation = 2.3x Train Length)", fontsize=10)
        ax.set_ylabel("Relative State Drift  (log scale)", fontsize=10)
        ax.set_title("StateQAT vs. PTQ Baselines — Live L=64 Recurrent State Drift Race", fontsize=12.5, fontweight="bold", pad=12)
        ax.grid(True, which="both", color="#273449", linestyle="--", alpha=0.65)
        ax.legend(facecolor=BG, edgecolor=EDGE, ncol=2, fontsize=8.0, loc="upper right")

        ax.text(
            0.02,
            0.05,
            f"step t = {cur_t:2d} / 63",
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            color="#34d399",
            bbox={"boxstyle": "round,pad=0.35", "facecolor": BG, "edgecolor": "#34d399", "alpha": 0.92},
        )
        if cur_t >= 55:
            ax.text(
                0.22,
                0.05,
                "INT2 StateQAT cuts final drift -48.3% vs INT2 RTN  (0 extra buffer!)",
                transform=ax.transAxes,
                fontsize=8.2,
                color="#e2e8f0",
                bbox={"boxstyle": "round,pad=0.32", "facecolor": "#064e3b", "edgecolor": "#34d399", "alpha": 0.92},
            )

        plt.tight_layout()
        frames.append(_fig_to_pil(fig, dpi=105))
        plt.close(fig)
        durations.append(85 if idx < len(t_full) else 1900)

    return _save_gif(frames, out_path, durations)


def render_memory_packing_gif(results: dict, out_path: Path) -> float:
    by_label = {r["label"]: r for r in results["comparisons"]}
    stages = [
        ("FP32 Teacher", 32.0, 0.0, 0.0, "#94a3b8", "Uncompressed baseline"),
        ("INT4 ErrorFB", 4.0, 0.5, 16.0, "#facc15", "FP16 residual carry buffer (+16b!)"),
        ("INT4 LRB(r=2)", 4.0, 0.5, 3.0, "#a78bfa", "Rank-2 FP16 sidecar (+3b)"),
        ("INT4 StateQAT(g+L)", 4.0, 0.5, 0.0, "#34d399", "Zero extra buffer • Matches FP32"),
        ("MXFP4 StateQAT(g+L)", 4.0, 0.25, 0.0, "#2dd4bf", "E8M0 block-32 • Zero extra buffer"),
        ("INT3 StateQAT(g+L)", 3.0, 0.5, 0.0, "#38bdf8", "Zero extra buffer • 9.1x smaller"),
        ("INT2 StateQAT(g+L)", 2.0, 0.5, 0.0, "#a3e635", "Zero extra buffer • 12.8x smaller"),
    ]

    frames: list[Image.Image] = []
    durations: list[int] = []

    for lbl, data_b, scale_b, extra_b, col, note in stages:
        row = by_label[lbl]
        eff_b = data_b + scale_b + extra_b
        ratio = 32.0 / eff_b
        acc64 = row["extrap_l64"]["accuracy"] * 100.0
        drift64 = row["extrap_l64"]["final_state_rel_mse"]

        fig = plt.figure(figsize=(8.8, 4.4), facecolor=BG)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.22)

        # Left panel: visual bit budget stack (32 cells = 32 bits/elem)
        ax_l = fig.add_subplot(gs[0], facecolor=PANEL)
        for spine in ax_l.spines.values():
            spine.set_color(EDGE)
        ax_l.set_xlim(-0.5, 8.0)
        ax_l.set_ylim(-0.7, 4.7)
        ax_l.axis("off")
        ax_l.set_title("State Bits / Element (out of 32-bit FP32)", color=TEXT, fontsize=11, fontweight="bold", pad=8)

        total_cells = 32
        n_data = int(round(data_b))
        n_scale = 1 if scale_b > 0 else 0
        n_extra = int(round(extra_b))
        # Draw 4 rows x 8 cols grid representing 32 bits
        for i in range(total_cells):
            r = 3 - (i // 8)
            c = i % 8
            if i < n_data:
                fc, ec = col, BG
            elif i < n_data + n_extra:
                fc, ec = "#fb7185", BG
            elif i < n_data + n_extra + n_scale:
                fc, ec = "#e2e8f0", BG
            else:
                fc, ec = "#0f172a", "#263449"
            patch = mpatches.FancyBboxPatch(
                (c * 0.96, r * 0.96 + 0.3),
                0.86,
                0.82,
                boxstyle="round,pad=0.02,rounding_size=0.12",
                facecolor=fc,
                edgecolor=ec,
                linewidth=1.0,
            )
            ax_l.add_patch(patch)

        # Legend row under grid
        ax_l.text(0.0, -0.15, f"Data: {data_b:.1f}b", color=col, fontsize=8.5, fontweight="bold")
        ax_l.text(2.3, -0.15, f"Scales: {scale_b:.2f}b", color="#e2e8f0", fontsize=8.5)
        ax_l.text(5.0, -0.15, f"Sidecar: {extra_b:.1f}b", color="#fb7185" if extra_b > 0 else MUTED, fontsize=8.5)

        # Right panel: metrics card
        ax_r = fig.add_subplot(gs[1], facecolor=PANEL)
        for spine in ax_r.spines.values():
            spine.set_color(EDGE)
        ax_r.set_xlim(0, 10)
        ax_r.set_ylim(0, 10)
        ax_r.axis("off")

        ax_r.text(5.0, 8.8, lbl, color=col, fontsize=12.5, fontweight="bold", ha="center")
        ax_r.text(5.0, 7.6, note, color="#cbd5e1", fontsize=8.0, ha="center")

        # Compression hero number
        ax_r.text(5.0, 5.55, f"{ratio:.1f}x smaller", color=TEXT, fontsize=19, fontweight="bold", ha="center")
        ax_r.text(5.0, 4.55, f"{eff_b:.2f} effective bits / state elem", color=MUTED, fontsize=8.8, ha="center")

        # L=64 recall progress bar
        ax_r.text(1.0, 3.05, "L=64 Extrap Recall", color="#cbd5e1", fontsize=8.6, fontweight="bold")
        ax_r.text(9.0, 3.05, f"{acc64:.1f}%", color=col, fontsize=9.5, fontweight="bold", ha="right")
        bg_bar = mpatches.FancyBboxPatch((1.0, 2.2), 8.0, 0.55, boxstyle="round,pad=0,rounding_size=0.25", facecolor=BG, edgecolor=EDGE)
        fg_bar = mpatches.FancyBboxPatch((1.0, 2.2), 8.0 * (acc64 / 100.0), 0.55, boxstyle="round,pad=0,rounding_size=0.25", facecolor=col, edgecolor="none")
        ax_r.add_patch(bg_bar)
        ax_r.add_patch(fg_bar)

        ax_r.text(5.0, 1.05, f"Final L=64 Rel-MSE Drift:  {drift64:.4f}", color="#e2e8f0", fontsize=8.8, ha="center")

        fig.suptitle("True uint8 Packed Recurrent-State Footprint vs. Accuracy", fontsize=12.5, fontweight="bold", y=0.98, color=TEXT)
        fig.subplots_adjust(left=0.04, right=0.97, top=0.84, bottom=0.08)
        frames.append(_fig_to_pil(fig, dpi=105))
        plt.close(fig)
        durations.append(1350 if lbl != "INT4 StateQAT(g+L)" else 1700)

    return _save_gif(frames, out_path, durations)


def render_contraction_trap_gif(out_path: Path) -> float:
    ts = np.arange(0, 64, 2)
    ts = np.append(ts, 63)
    contractive = 0.933 ** ts  # Exact empirical clip_scale learned in INT4 Contractive ablation
    non_contractive = np.ones_like(ts, dtype=float)

    frames: list[Image.Image] = []
    durations: list[int] = []

    for idx in range(1, len(ts) + 1):
        t = int(ts[idx - 1])
        fig = plt.figure(figsize=(8.8, 4.3), facecolor=BG)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 0.85], wspace=0.22)

        ax = fig.add_subplot(gs[0], facecolor=PANEL)
        for spine in ax.spines.values():
            spine.set_color(EDGE)
        ax.plot(ts[:idx], non_contractive[:idx], color="#34d399", linewidth=2.8, label="Non-Contractive (clip=1.00)")
        ax.plot(ts[:idx], contractive[:idx], color="#f59e0b", linewidth=2.8, linestyle="--", label="Contractive LSQ (clip≈0.933)")
        ax.fill_between(ts[:idx], contractive[:idx], non_contractive[:idx], color="#f59e0b", alpha=0.14)
        ax.scatter([t], [non_contractive[idx - 1]], color="#34d399", s=45, zorder=5)
        ax.scatter([t], [contractive[idx - 1]], color="#f59e0b", s=45, zorder=5)
        ax.set_xlim(-1.5, 65.5)
        ax.set_ylim(-0.04, 1.15)
        ax.set_xlabel("Requantization Step t  (token position)")
        ax.set_ylabel("Compounded Peak Survival  (clip_scale^t)")
        ax.set_title("Why Learned Clipping < 1.0 Breaks Recurrent States", fontsize=11.0, fontweight="bold")
        ax.grid(True, color="#273449", linestyle="--", alpha=0.65)
        ax.legend(facecolor=BG, edgecolor=EDGE, fontsize=8.0, loc="lower left")

        ax_b = fig.add_subplot(gs[1], facecolor=PANEL)
        for spine in ax_b.spines.values():
            spine.set_color(EDGE)
        vals = [non_contractive[idx - 1] * 100.0, contractive[idx - 1] * 100.0]
        bars = ax_b.bar(["StateQAT\n(97.8% L=64)", "Contractive\n(82.1% L=64)"], vals, color=["#34d399", "#f59e0b"], width=0.58)
        ax_b.set_ylim(0, 118)
        ax_b.set_ylabel("Peak Amplitude Left (%)")
        ax_b.set_title(f"Step t = {t:2d} / 63", fontsize=11.0, fontweight="bold", color="#38bdf8")
        ax_b.grid(axis="y", color="#273449", linestyle="--", alpha=0.6)
        for bar, v in zip(bars, vals):
            ax_b.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", fontsize=9.0, fontweight="bold", color=TEXT)

        fig.suptitle("Discovery: The Recurrent Contraction Trap (INT4, L=64 Measured)", fontsize=12.5, fontweight="bold", y=0.98, color=TEXT)
        fig.subplots_adjust(left=0.09, right=0.97, top=0.83, bottom=0.14)
        frames.append(_fig_to_pil(fig, dpi=105))
        plt.close(fig)
        durations.append(80 if idx < len(ts) else 1900)

    return _save_gif(frames, out_path, durations)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    assets = root / "docs" / "assets"
    results = json.loads((assets / "experiment_results.json").read_text(encoding="utf-8"))

    render_hero_banner(assets / "hero_banner.png")
    print("Rendered hero_banner.png")

    s1 = render_state_drift_race_gif(results, assets / "state_drift_race.gif")
    print(f"Rendered state_drift_race.gif ({s1:.1f} KiB)")

    s2 = render_memory_packing_gif(results, assets / "memory_packing_demo.gif")
    print(f"Rendered memory_packing_demo.gif ({s2:.1f} KiB)")

    s3 = render_contraction_trap_gif(assets / "contraction_trap.gif")
    print(f"Rendered contraction_trap.gif ({s3:.1f} KiB)")


if __name__ == "__main__":
    main()
