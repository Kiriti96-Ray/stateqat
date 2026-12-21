<p align="center">
  <img src="docs/assets/hero_banner.png" alt="StateQAT — Quantization-Aware Gate Adaptation for Low-Bit Recurrent States" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/Kiriti96-Ray/stateqat/actions/workflows/ci.yml"><img src="https://github.com/Kiriti96-Ray/stateqat/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache 2.0" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-38bdf8.svg" alt="Python 3.10+" /></a>
  <a href="https://huggingface.co/Kiriti-Ray/stateqat-minihybrid-int4"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-stateqat--minihybrid--int4-f59e0b.svg" alt="HF Model" /></a>
  <a href="https://huggingface.co/spaces/Kiriti-Ray/stateqat-lab"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Space-stateqat--lab-34d399.svg" alt="HF Space" /></a>
</p>

<p align="center">
  <b>Stop keeping recurrent states in FP32.</b> StateQAT adapts only the recurrence gates (and optional mergeable LoRA) under long-horizon state-trajectory distillation — compressing Gated DeltaNet states down to <b>2.5–4.5 effective bits/element</b> with <b>zero extra runtime buffers</b>.
</p>

---

## Live Visual Overview

<p align="center">
  <img src="docs/assets/state_drift_race.gif" alt="Animated L=64 Recurrent State Drift Race" width="94%" />
</p>

<p align="center">
  <sub><b>Above:</b> Real measured L=64 extrapolation drift race (log scale). Naive <code>INT2 RTN</code> spikes past <code>300×</code> relative error before ending at <code>1.84</code>; <b><code>INT2 StateQAT(g+L)</code></b> cuts final drift by <b>-48.3%</b> with zero extra residual buffer.</sub>
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/assets/memory_packing_demo.gif" alt="Bit-Packing Footprint vs L=64 Accuracy" width="100%" />
      <br /><sub><b>True <code>uint8</code> Bit-Packing:</b> State memory drops from <code>32b</code> (FP32) and <code>20.5b</code> (ErrorFB) down to <code>2.5–4.5b</code> while maintaining <code>92.2–97.8%</code> L=64 recall.</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/assets/contraction_trap.gif" alt="The Recurrent Contraction Trap" width="100%" />
      <br /><sub><b>The Recurrent Contraction Trap:</b> Learned clipping <code>&lt; 1.0</code> (~<code>0.933</code>) compounds peak shrinkage across tokens, crashing INT4 L=64 recall from <code>97.8% → 82.1%</code>.</sub>
    </td>
  </tr>
</table>

---

## Why StateQAT?

Hybrid architectures combining sparse softmax attention with recurrent linear-attention layers (such as 3:1 **Gated DeltaNet** stacks like Qwen3.5) face a dual inference memory bottleneck:
1. A growing **KV cache** on full-attention layers.
2. A fixed-size **recurrent state matrix** `S_t ∈ R^{K×V}` per head on linear-attention layers — typically kept in **FP32** because repeated step-wise requantization compounds rounding errors over long contexts.

Late-2026 PTQ mitigations either attach runtime sidecar buffers (**Error Feedback**, **Low-Rank Bypass**) or apply heuristic rounding (**BDR**). **StateQAT** fixes the issue inside the recurrence dynamics themselves:

```mermaid
flowchart LR
    subgraph Train["StateQAT Adaptation (Offline)"]
        direction LR
        T["Frozen FP32 Teacher"] -->|"Log-spaced S_fp + logits"| L["StateQAT Loss\nKL + Rel-MSE + Cosine + CE"]
        S["Quantized Gated DeltaNet\n(Gates + Optional LoRA)"] -->|"Stepped Q(S_t) + logits"| L
    end

    subgraph Deploy["Zero-Buffer Deployment (Triton CUDA)"]
        direction LR
        H1["HBM: Packed INT4/INT8\n+ FP16 Scales"] --> U["SRAM: Unpack\nto FP32 Registers"]
        U --> D["Fused Gated\nDelta Rule"]
        D --> R["Readout o_t\n+ Requantize"]
        R --> H2["HBM: Packed State\n(0 Sidecar Buffer)"]
    end

    S -->|"Merge LoRA & Pack"| H1
```

### Three Measured Takeaways
1. **Zero-buffer wins across every bit-width.** At **2.50 eff. bits** (`12.8×` smaller than FP32), `INT2 StateQAT(g+L)` improves L=28 recall `+2.6 pts`, L=64 extrapolation `+1.9 pts`, and slashes L=64 Frobenius drift **-48.3%** (`1.844 → 0.953`). At **4.50 eff. bits** (`4.56×` smaller than `ErrorFB`), `INT4 StateQAT(g+L)` matches the FP32 teacher (`98.4%` L=28, `97.8%` L=64, `-0.002` excess NLL).
2. **The Recurrent Contraction Trap (`clip_scale < 1.0`).** Unconstrained LSQ-style learned clipping shrinks every head's scale to `~0.933`. Inside a recurrent loop that re-quantizes every token, peak shrinkage compounds exponentially — collapsing L=64 recall from `97.7% → 82.1%` (`+0.774` nats). StateQAT defaults to **non-contractive exact-max scaling** (`allow_contractive_clip=False`).
3. **Naive Post-Decay BDR Over-Erases Gated States.** Applying Bounded Directional Rounding directly after exponential decay nudges small negative decay deltas downward by a full quantization step, crashing INT4 from `98.0% → 77.9%` at L=28 (`63.8%` at L=64).

---

## Full Benchmark Results

Controlled **4-layer Gated DeltaNet** (`k_dim=16, v_dim=32`, exact alignment with MXFP4 block-32 and NVFP4 block-16) trained on **Multi-Query Associative Recall (MQAR) with streaming key overwrites** (`L=28` in-distribution, `L=64` **2.3× length extrapolation**):

| Method | Eff. Bits / Elem\* | vs. FP32 | L=28 Recall | L=28 Overwrite | L=28 ExNLL | L=64 Extrap | L=64 ExNLL | L=64 Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 Teacher | 32.00 | 1.0× | 98.4% | 97.2% | +0.000 | 98.0% | +0.000 | 0.0000 |
| INT8 RTN | 8.50 | 3.8× | 98.3% | 97.2% | -0.000 | 98.0% | -0.001 | 0.0018 |
| NVFP4 RTN (block-16) | 5.00 | 6.4× | 98.5% | 96.9% | +0.004 | 98.1% | -0.003 | 0.0774 |
| MXFP4 RTN (E8M0, block-32) | 4.25 | 7.5× | 97.1% | 95.3% | +0.033 | 97.0% | +0.042 | 0.2166 |
| INT4 RTN | 4.50 | 7.1× | 98.0% | 96.6% | +0.009 | 97.7% | +0.018 | 0.1274 |
| INT4 BDR (naive post-decay) | 4.50 | 7.1× | 77.9% | 83.1% | +0.831 | 63.8% | +1.589 | 2.9728 |
| INT4 ErrorFB (FP16 carry) | 20.50 | 1.6× | 97.9% | 96.9% | +0.006 | 98.0% | +0.009 | 0.0709 |
| INT4 LRB (rank-2 sidecar) | 7.50 | 4.3× | 98.3% | 96.9% | +0.004 | 98.0% | -0.001 | 0.0715 |
| INT3 RTN | 3.50 | 9.1× | 96.9% | 95.6% | +0.071 | 95.2% | +0.095 | 0.3298 |
| INT2 RTN | 2.50 | 12.8× | 92.6% | 89.4% | +0.232 | 90.3% | +0.281 | 1.8444 |
| INT4 Contractive Clip (ablation) | 4.50 | 7.1× | 97.1% | 99.1% | +0.052 | 82.1% | +0.774 | 0.4613 |
| **INT4 StateQAT (gates)** | **4.50** | **7.1×** | **98.3%** | **97.2%** | **+0.003** | **97.4%** | **+0.007** | **0.1192** |
| **INT4 StateQAT (gates+LoRA†)** | **4.50** | **7.1×** | **98.4%** | **97.5%** | **-0.001** | **97.8%** | **-0.002** | **0.1184** |
| **MXFP4 StateQAT (gates+LoRA†)** | **4.25** | **7.5×** | **97.7%** | **96.9%** | **+0.019** | **97.5%** | **+0.014** | **0.1953** |
| **INT3 StateQAT (gates)** | **3.50** | **9.1×** | **97.2%** | **96.6%** | **+0.044** | **96.2%** | **+0.070** | **0.2808** |
| **INT3 StateQAT (gates+LoRA†)** | **3.50** | **9.1×** | **97.1%** | **96.9%** | **+0.037** | **96.5%** | **+0.036** | **0.2904** |
| **INT2 StateQAT (gates)** | **2.50** | **12.8×** | **93.0%** | **90.0%** | **+0.219** | **91.8%** | **+0.260** | **1.2656** |
| **INT2 StateQAT (gates+LoRA†)** | **2.50** | **12.8×** | **95.2%** | **93.1%** | **+0.137** | **92.2%** | **+0.211** | **0.9529** |

<sub>\*Measured directly via <code>pack_state()</code> in <code>uint8</code> including scales and any ErrorFB/LRB buffers. †Rank-4 LoRA is merged into <code>q,k,v,o</code> via <code>merge_lora_adapters()</code> before evaluation — zero inference overhead. Raw JSON: <a href="docs/assets/experiment_results.json"><code>docs/assets/experiment_results.json</code></a>.</sub>

---

## High-Resolution Figures

<p align="center">
  <img src="docs/assets/retrieval_ablation.png" alt="Retrieval Accuracy and Excess NLL Ablation" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/memory_accuracy_pareto.png" alt="State Memory vs L=64 Accuracy Pareto Frontier" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/state_drift_curves.png" alt="Log-Scale Recurrent State Drift Curves" width="96%" />
</p>

<p align="center">
  <img src="docs/assets/memory_budget_scaling.png" alt="Serving Memory Scaling — Qwen3.5-9B-like 32L 3:1 Hybrid" width="100%" />
</p>

---

## Quickstart

```bash
git clone https://github.com/Kiriti96-Ray/stateqat.git
cd stateqat
pip install -e ".[dev,plots]"

# Run unit tests (bit-packing round-trips, Gated DeltaNet equivalence, scheduler, HF export)
pytest -v

# Reproduce the full ablation & regenerate all static plots + animated GIFs
python scripts/run_experiment.py --pure-linear --threads 1
python scripts/render_plots.py
python scripts/render_gifs.py

# Run the interactive Gradio Space locally
pip install -e ".[app]"
python app/app.py
```

<details>
<summary><b>Repository Structure & Scaling to Real <code>Qwen3.5</code> Hybrid Models</b></summary>

```text
stateqat/
├── config.py                     # StateQuantConfig + Qwen3.5-compatible HybridModelConfig
├── quantization.py               # INT2/3/4/8, FP4 E2M1, MXFP4 (E8M0), NVFP4, STE, uint8 packing
├── losses.py                     # KL + log-spaced Frobenius state trajectory + cosine direction loss
├── adaptation.py                 # Gate-only freezing, mergeable LoRA, frozen teacher cloning
├── scheduler.py                  # DualMemoryBudgetScheduler (joint KV-cache + state Pareto solver)
├── benchmarks.py                 # MQAR + streaming key-overwrite generator & drift evaluator
├── trainer.py                    # Reusable pretraining & StateQAT adaptation loops
├── hf_integration.py             # Checkpoint export, Model Card generator, Qwen3.5 hooks
├── models/
│   ├── gated_deltanet.py         # Exact Gated DeltaNet with pluggable RecurrentStateQuantizer
│   └── hybrid.py                 # 3:1 Gated DeltaNet + Full GQA RoPE Attention (with KV quant)
└── kernels/
    ├── triton_deltanet_quant.py  # Fused SRAM INT4/INT8 packed-state decode Triton kernels
    └── dispatch.py               # Auto CUDA/Triton vs PyTorch dispatch & parity verifier
```

```bash
pip install -e ".[hf,triton]"

# Inspect recurrent-state geometry & theoretical INT4 savings on real Qwen3.5 models
python scripts/run_hf_qwen35.py --model-id Qwen/Qwen3.5-0.8B --inspect-only

# Validate and push an exported StateQAT checkpoint to Hugging Face Hub
python scripts/export_hf.py --checkpoint-dir outputs/hf_checkpoint --repo-id Kiriti-Ray/stateqat-minihybrid-int4
```

</details>

<details>
<summary><b>Honest Scope & Roadmap</b></summary>

- **Verified locally (CPU, PyTorch 2.13):** 14/14 unit tests, exact `uint8` bit-packing round-trips (`INT2`/`INT3`/`INT4`/`INT8`/`FP4_E2M1`/`MXFP4`/`NVFP4`), MQAR + L=64 extrapolation ablations, all plots & GIFs, and HF Hub model/Space uploads.
- **Next steps on CUDA GPUs:** The fused Triton INT4/INT8 packed-state decode kernels (`stateqat/kernels/triton_deltanet_quant.py`) and `Qwen3.5` hook integration (`scripts/run_hf_qwen35.py`) are syntax-checked and parity-harnessed via `verify_kernel_parity()`. Benchmarking them on A100/H100/B200 with RULER/LongBench (32K–128K), WikiText-2 perplexity, and per-head mixed precision (4-bit retrieval heads + 2-bit fast-decay heads) is detailed in [docs/RESEARCH_DESIGN.md](docs/RESEARCH_DESIGN.md).

</details>

## Citation

```bibtex
@misc{stateqat2026,
  title  = {StateQAT: Quantization-Aware Gate Adaptation for Low-Bit Recurrent States in Hybrid Linear-Attention LLMs},
  author = {Kiriti96-Ray},
  year   = {2026},
  url    = {https://github.com/Kiriti96-Ray/stateqat}
}
```
