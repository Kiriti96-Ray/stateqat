"""Interactive Hugging Face Space for StateQAT.

Three interactive tabs:
1. Dual-Memory Budget Explorer  - jointly optimize KV-cache & recurrent-state bits.
2. Experiment Results & Drift   - inspect measured MQAR + Key-Overwrite ablation curves.
3. Live Bit-Packing Inspector   - pack/unpack recurrent state tensors and verify bytes/error.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_stateqat_app")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from stateqat.config import StateQuantConfig
from stateqat.quantization import RecurrentStateQuantizer, pack_state, unpack_state
from stateqat.scheduler import DualMemoryBudgetScheduler, MODEL_PRESETS

_HERE = Path(__file__).resolve().parent
_CANDIDATE_RESULTS = (
    _HERE / "docs" / "assets" / "experiment_results.json",
    _HERE.parent / "outputs" / "experiment_results.json",
    _HERE.parent / "docs" / "assets" / "experiment_results.json",
)


def _load_results() -> tuple[dict | None, str]:
    for path in _CANDIDATE_RESULTS:
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8")), path.name
    return None, "experiment_results.json"


def _dark_style() -> None:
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
        }
    )


def explore_budget(preset_key: str, budget_gb: float, batch_size: int, ctx_k: int):
    _dark_style()
    spec = MODEL_PRESETS[preset_key]
    sched = DualMemoryBudgetScheduler(spec)
    budget_bytes = int(budget_gb * (1024**3))
    seq_len = int(ctx_k * 1024)

    alloc = sched.solve(budget_bytes=budget_bytes, batch_size=int(batch_size), seq_len=seq_len)
    if alloc is None:
        summary = (
            f"### Budget too tight\n"
            f"No configuration for **{spec.name}** at `batch={batch_size}`, `ctx={ctx_k}K` fits in "
            f"**{budget_gb:.1f} GiB**. Increase the budget or lower batch/context."
        )
    else:
        max_fp = sched.max_context_length(budget_bytes, int(batch_size), 16, 16, "none")
        max_opt = sched.max_context_length(
            budget_bytes, int(batch_size), alloc.kv_bits, alloc.state_bits, alloc.state_mode
        )
        d = alloc.to_dict()
        summary = (
            f"### Optimal Allocation for {spec.name}\n"
            f"- **KV Cache:** `INT{alloc.kv_bits}` ({d['kv_mb']:.1f} MiB)\n"
            f"- **Recurrent State:** `INT{alloc.state_bits}` / `{alloc.state_mode}` ({d['state_mb']:.1f} MiB)\n"
            f"- **Total Used:** **{d['total_mb']:.1f} MiB** / {d['budget_mb']:.1f} MiB (**{d['savings_ratio']:.2f}×** smaller than BF16 KV + FP32 State)\n"
            f"- **Predicted Excess NLL:** `{d['predicted_excess_nll']:.4f} nats`\n"
            f"- **Max Context @ Budget:** `{max_fp:,}` tokens (BF16/FP32) → **`{max_opt:,}` tokens** (allocated)"
        )

    lens = [4, 8, 16, 32, 64, 128, 256]
    bf16 = [
        (sched.compute_kv_bytes(int(batch_size), c * 1024, 16) + sched.compute_state_bytes(int(batch_size), 16, "none"))
        / (1024**3)
        for c in lens
    ]
    ef4 = [
        (
            sched.compute_kv_bytes(int(batch_size), c * 1024, 4)
            + sched.compute_state_bytes(int(batch_size), 4, "error_feedback")
        )
        / (1024**3)
        for c in lens
    ]
    sq4 = [
        (
            sched.compute_kv_bytes(int(batch_size), c * 1024, 4)
            + sched.compute_state_bytes(int(batch_size), 4, "stateqat")
        )
        / (1024**3)
        for c in lens
    ]

    fig, ax = plt.subplots(figsize=(8.2, 4.2), dpi=130)
    xl = [f"{c}K" for c in lens]
    ax.plot(xl, bf16, marker="o", color="#94a3b8", linewidth=2.2, label="BF16 KV + FP32 State")
    ax.plot(xl, ef4, marker="^", color="#facc15", linewidth=2.2, label="INT4 KV + INT4 State (ErrorFB)")
    ax.plot(xl, sq4, marker="D", color="#34d399", linewidth=2.4, label="INT4 KV + INT4 StateQAT (No Buffer)")
    ax.axhline(budget_gb, color="#fb7185", linestyle=":", linewidth=1.8, label=f"Budget ({budget_gb:.1f} GiB)")
    ax.set_xlabel("Context Length")
    ax.set_ylabel("KV + State Memory (GiB)")
    ax.set_title(f"{spec.name} — Memory Scaling (batch={batch_size})")
    ax.grid(True)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", fontsize=8.5)
    plt.tight_layout()
    return summary, fig


def render_experiment_panel():
    _dark_style()
    data, results_name = _load_results()
    if data is None:
        return "Run `python scripts/run_experiment.py` to generate `outputs/experiment_results.json`.", None, []

    rows = data["comparisons"]
    table = [
        [
            r["label"],
            f"{r['accuracy'] * 100:.1f}%",
            f"{r.get('extrap_l64', {}).get('accuracy', r['accuracy']) * 100:.1f}%",
            f"{r.get('extrap_l64', r)['excess_nll']:+.4f}",
            f"{r.get('extrap_l64', r)['final_state_rel_mse']:.4f}",
            f"{r['memory']['effective_bits']:.2f}",
            f"{r['memory']['compression_vs_fp32']:.2f}x",
        ]
        for r in rows
    ]

    fig, ax = plt.subplots(figsize=(8.6, 4.2), dpi=130)
    show = {
        "INT4 RTN",
        "INT4 ErrorFB",
        "INT4 LRB(r=2)",
        "INT4 StateQAT(g+L)",
        "MXFP4 RTN",
        "MXFP4 StateQAT(g+L)",
        "INT3 RTN",
        "INT3 StateQAT(g+L)",
        "INT2 RTN",
        "INT2 StateQAT(g+L)",
    }
    for r in rows:
        if r["label"] in show:
            curve = r.get("extrap_l64", r)
            ax.plot(curve["drift_steps"], curve["state_rel_mse_curve"], marker="o", linewidth=2.0, label=r["label"])
    ax.set_xlabel("Sequence Position t (L=64 Extrapolation)")
    ax.set_ylabel("Relative Frobenius State Drift")
    ax.set_title("Measured Recurrent State Drift (L=64, 2.3x Train Length)")
    ax.grid(True)
    ax.legend(facecolor="#0f172a", edgecolor="#475569", ncol=2, fontsize=8)
    plt.tight_layout()
    summary = (
        f"Loaded measured run from `{results_name}` "
        f"(device=`{data['device']}`, elapsed=`{data['elapsed_seconds']}s`)."
    )
    return summary, fig, table


def inspect_packing(fmt: str, bits: int, granularity: str, seed: int, outlier_scale: float):
    torch.manual_seed(int(seed))
    state = torch.randn(1, 4, 32, 64) * 0.25
    if outlier_scale > 1.0:
        state[:, :, :2, :] *= float(outlier_scale)

    effective_bits = 4 if fmt in ("mxfp4", "nvfp4", "fp4_e2m1") else int(bits)
    cfg = StateQuantConfig(
        fmt=fmt,  # type: ignore[arg-type]
        bits=effective_bits,
        granularity=granularity,  # type: ignore[arg-type]
        learnable_scale=False,
    )
    packed = pack_state(state, cfg)
    unpacked = unpack_state(packed)
    diff = state - unpacked
    rel_mse = float(diff.pow(2).sum().item() / (state.pow(2).sum().item() + 1e-8))
    cos = float(
        torch.nn.functional.cosine_similarity(state.reshape(1, -1), unpacked.reshape(1, -1), dim=-1).item()
    )
    fp32_bytes = state.numel() * 4
    md = (
        f"### Packing Summary — `{cfg.tag()}`\n"
        f"- **State Tensor:** `{tuple(state.shape)}` ({state.numel():,} elements)\n"
        f"- **FP32 Size:** `{fp32_bytes:,}` bytes\n"
        f"- **FP16 Size:** `{packed.dense_fp16_nbytes:,}` bytes\n"
        f"- **Packed Size (data + scales):** **`{packed.nbytes:,}` bytes** (`{packed.effective_bits_per_element:.2f}` eff. bits/elem)\n"
        f"- **Compression vs FP32:** **`{fp32_bytes / max(packed.nbytes, 1):.2f}×`** | vs FP16: **`{packed.compression_ratio_vs_fp16:.2f}×`**\n"
        f"- **Relative MSE:** `{rel_mse:.5f}` | **Cosine Similarity:** `{cos:.5f}`"
    )
    _dark_style()
    fig, ax = plt.subplots(figsize=(7.6, 3.6), dpi=130)
    err = diff.abs().numpy().ravel()
    ax.hist(err, bins=40, color="#38bdf8", edgecolor="#0f172a", alpha=0.88)
    ax.set_xlabel("|S_fp - S_unpacked|")
    ax.set_ylabel("Count")
    ax.set_title(f"Absolute Quantization Error Distribution ({cfg.tag()})")
    ax.grid(axis="y")
    plt.tight_layout()
    return md, fig


def build_app():
    import gradio as gr

    with gr.Blocks(title="StateQAT — Low-Bit Recurrent State Lab", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            "# StateQAT: Quantization-Aware Gate Adaptation for Low-Bit Recurrent States\n"
            "Explore KV-cache vs. recurrent-state memory budgets, measured MQAR drift curves, "
            "and real uint8 bit-packing distortion."
        )

        with gr.Tab("Dual-Memory Budget Explorer"):
            with gr.Row():
                preset = gr.Dropdown(choices=list(MODEL_PRESETS.keys()), value="qwen3_5_9b_like", label="Model Preset")
                budget_gb = gr.Slider(0.5, 32.0, value=4.0, step=0.5, label="Total KV+State Budget (GiB)")
                batch = gr.Slider(1, 64, value=8, step=1, label="Batch Size")
                ctx_k = gr.Slider(4, 256, value=32, step=4, label="Target Context (K tokens)")
            btn = gr.Button("Solve Optimal Allocation", variant="primary")
            out_md = gr.Markdown()
            out_plot = gr.Plot()
            btn.click(explore_budget, [preset, budget_gb, batch, ctx_k], [out_md, out_plot])
            demo.load(explore_budget, [preset, budget_gb, batch, ctx_k], [out_md, out_plot])

        with gr.Tab("Experiment Results & Drift Lab"):
            exp_md = gr.Markdown()
            exp_plot = gr.Plot()
            exp_table = gr.Dataframe(
                headers=["Method", "L=28 Recall", "L=64 Extrap", "L=64 ExNLL", "L=64 Drift", "Eff. Bits", "vs FP32"],
                interactive=False,
            )
            demo.load(render_experiment_panel, [], [exp_md, exp_plot, exp_table])

        with gr.Tab("Live Bit-Packing Inspector"):
            with gr.Row():
                fmt = gr.Dropdown(["int", "fp4_e2m1", "mxfp4", "nvfp4"], value="int", label="Format")
                bits = gr.Dropdown([2, 3, 4, 8], value=4, label="Bits (for INT)")
                gran = gr.Dropdown(["per_row", "per_group", "per_head"], value="per_row", label="Granularity")
                seed = gr.Number(value=42, precision=0, label="Seed")
                outlier = gr.Slider(1.0, 12.0, value=1.0, step=0.5, label="Outlier Row Multiplier")
            pbtn = gr.Button("Pack & Inspect", variant="primary")
            pmd = gr.Markdown()
            pplot = gr.Plot()
            pbtn.click(inspect_packing, [fmt, bits, gran, seed, outlier], [pmd, pplot])
            demo.load(inspect_packing, [fmt, bits, gran, seed, outlier], [pmd, pplot])

    return demo


if __name__ == "__main__":
    build_app().launch()
