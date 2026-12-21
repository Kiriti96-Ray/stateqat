# StateQAT

**Quantization-Aware Gate Adaptation for Low-Bit Recurrent States in Hybrid Linear-Attention LLMs**

[![CI](https://github.com/Kiriti96-Ray/stateqat/actions/workflows/ci.yml/badge.svg)](https://github.com/Kiriti96-Ray/stateqat/actions)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

Hybrid LLMs combining sparse softmax attention with recurrent linear-attention layers (such as 3:1 **Gated DeltaNet** stacks like Qwen3.5) face a dual inference memory bottleneck: a growing KV cache plus fixed-size recurrent matrix states that are typically kept in **FP32** because repeated step-wise requantization compounds rounding errors over long contexts.

Recent late-2026 PTQ work addresses this with runtime sidecar buffers (**Error Feedback**, **Low-Rank Bypass**) or heuristic rounding (**Bounded Directional Rounding**). **StateQAT** closes the loop from the modeling side: it freezes the backbone and adapts only the recurrence gates (`a_proj`, `b_proj`, `A_log`, `dt_bias`) — and optionally mergeable rank-4 LoRA on `q,k,v,o` — under **long-horizon state-trajectory distillation**, requiring **zero extra runtime residual buffers**.

---

## Key Research Findings (Measured & Reproducible)

Evaluated on a controlled **4-layer Gated DeltaNet** (`k_dim=16, v_dim=32`, exact alignment with MXFP4 block-32 and NVFP4 block-16) trained on **Multi-Query Associative Recall (MQAR) with streaming key overwrites** (`L=28` in-distribution and `L=64` **2.3× length extrapolation**):

| Method | Eff. Bits / Elem* | L=28 Recall | L=28 Overwrite | L=28 ExNLL | L=28 Drift | L=64 Extrap | L=64 ExNLL | L=64 Drift |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| FP32 Teacher | 32.00 | 98.4% | 97.2% | +0.000 | 0.0000 | 98.0% | +0.000 | 0.0000 |
| INT8 RTN | 8.50 | 98.3% | 97.2% | -0.000 | 0.0011 | 98.0% | -0.001 | 0.0018 |
| NVFP4 RTN (block-16) | 5.00 | 98.5% | 96.9% | +0.004 | 0.0493 | 98.1% | -0.003 | 0.0774 |
| MXFP4 RTN (E8M0, block-32) | 4.25 | 97.1% | 95.3% | +0.033 | 0.1510 | 97.0% | +0.042 | 0.2166 |
| INT4 RTN | 4.50 | 98.0% | 96.6% | +0.009 | 0.1184 | 97.7% | +0.018 | 0.1274 |
| INT4 BDR (naive post-decay) | 4.50 | 77.9% | 83.1% | +0.831 | 1.8697 | 63.8% | +1.589 | 2.9728 |
| INT4 ErrorFB (FP16 carry) | 20.50 | 97.9% | 96.9% | +0.006 | 0.0738 | 98.0% | +0.009 | 0.0709 |
| INT4 LRB (rank-2 sidecar) | 7.50 | 98.3% | 96.9% | +0.004 | 0.0466 | 98.0% | -0.001 | 0.0715 |
| INT3 RTN | 3.50 | 96.9% | 95.6% | +0.071 | 0.2466 | 95.2% | +0.095 | 0.3298 |
| INT2 RTN | 2.50 | 92.6% | 89.4% | +0.232 | 0.9373 | 90.3% | +0.281 | 1.8444 |
| INT4 Contractive Clip (ablation) | 4.50 | 97.1% | 99.1% | +0.052 | 0.2109 | 82.1% | +0.774 | 0.4613 |
| **INT4 StateQAT (gates)** | **4.50** | **98.3%** | **97.2%** | **+0.003** | **0.0992** | 97.4% | **+0.007** | **0.1192** |
| **INT4 StateQAT (gates+LoRA†)** | **4.50** | **98.4%** | **97.5%** | **-0.001** | **0.1051** | **97.8%** | **-0.002** | **0.1184** |
| **MXFP4 StateQAT (gates+LoRA†)** | **4.25** | **97.7%** | **96.9%** | **+0.019** | 0.1542 | **97.5%** | **+0.014** | **0.1953** |
| **INT3 StateQAT (gates)** | **3.50** | **97.2%** | **96.6%** | **+0.044** | **0.2115** | **96.2%** | **+0.070** | **0.2808** |
| **INT3 StateQAT (gates+LoRA†)** | **3.50** | **97.1%** | **96.9%** | **+0.037** | **0.2250** | **96.5%** | **+0.036** | **0.2904** |
| **INT2 StateQAT (gates)** | **2.50** | **93.0%** | **90.0%** | **+0.219** | **0.6879** | **91.8%** | **+0.260** | **1.2656** |
| **INT2 StateQAT (gates+LoRA†)** | **2.50** | **95.2%** | **93.1%** | **+0.137** | **0.5671** | **92.2%** | **+0.211** | **0.9529** |

*\*Measured directly via `pack_state()` in `uint8` including scales and any ErrorFB/LRB buffers.*
*†Rank-4 LoRA is merged into `q,k,v,o` via `merge_lora_adapters()` before evaluation — zero inference overhead.*

### Three Concrete Insights
1. **StateQAT recovers accuracy & cuts drift without extra runtime buffers.** At **2.50 eff. bits** (`12.8×` smaller than FP32), `INT2 StateQAT(g+L)` boosts L=28 recall `+2.6 pts`, L=64 extrapolation `+1.9 pts`, and slashes L=64 Frobenius drift **-48.3%** (`1.844 → 0.953`). At **4.50 eff. bits** (`4.56×` smaller than `ErrorFB`), `INT4 StateQAT(g+L)` matches the FP32 teacher (`98.4%` L=28, `97.8%` L=64, `-0.002` excess NLL).
2. **The Recurrent Contraction Trap (`clip_scale < 1.0`).** Standard LSQ-style learned clipping shrinks every head's `clip_scale` to `~0.93`. Unlike static weight quantization, step-wise requantization *compounds peak shrinkage* across time, crashing L=64 extrapolation from `97.7% → 82.1%` (`+0.774` nats). Enforcing **non-contractive exact-max scaling** (`allow_contractive_clip=False`, now the default) eliminates this collapse.
3. **Naive Post-Decay BDR Over-Erases Gated States.** Applying Bounded Directional Rounding directly after exponential decay nudges tiny negative decay deltas downward by a full quantization step, crashing INT4 from `98.0% → 77.9%` at L=28 (`63.8%` at L=64). Update-direction rounding in gated recurrences must guard *writes* rather than *decays*.

---

## Visual Results

![StateQAT vs 2026 PTQ Baselines](docs/assets/retrieval_ablation.png)

![State Memory vs L=64 Accuracy Pareto Frontier](docs/assets/memory_accuracy_pareto.png)

![Long-Horizon Recurrent State Drift](docs/assets/state_drift_curves.png)

![Serving Memory Scaling](docs/assets/memory_budget_scaling.png)

---

## System Architecture

```text
stateqat/
├── config.py                  # StateQuantConfig + Qwen3.5-compatible HybridModelConfig
├── quantization.py            # INT2/3/4/8, FP4 E2M1, MXFP4 (E8M0), NVFP4, STE, uint8 bit-packing
├── losses.py                  # KL + log-spaced Frobenius state trajectory + cosine direction loss
├── adaptation.py              # Gate-only freezing, mergeable LoRA, teacher cloning
├── scheduler.py               # DualMemoryBudgetScheduler (joint KV-cache + state Pareto solver)
├── benchmarks.py              # MQAR + streaming key-overwrite generator & drift evaluator
├── trainer.py                 # Reusable pretraining & StateQAT adaptation loops
├── hf_integration.py          # Checkpoint/safetensors export, Model Card generator, Qwen3.5 hooks
├── models/
│   ├── gated_deltanet.py      # Exact Gated DeltaNet with pluggable RecurrentStateQuantizer
│   └── hybrid.py              # 3:1 Gated DeltaNet + Full GQA RoPE Attention (with KV quant)
└── kernels/
    ├── triton_deltanet_quant.py  # Fused SRAM INT4/INT8 packed-state decode Triton kernels
    └── dispatch.py               # Auto CUDA/Triton vs PyTorch dispatch & parity verifier
```

### Quickstart

```bash
# Install editable (core requires only torch + numpy)
pip install -e ".[dev,plots]"

# Run unit tests (bit-packing round-trips, Gated DeltaNet equivalence, scheduler, HF export)
pytest -v

# Reproduce the full ablation & regenerate all 4 figures (~5 min on CPU, faster on GPU)
python scripts/run_experiment.py --pure-linear --threads 1

# Re-render plots from saved metrics
python scripts/render_plots.py

# Launch the interactive Gradio Space locally
pip install -e ".[app]"
python app/app.py
```

### Scaling to Real Hugging Face Hybrid Models (`Qwen3.5`)

```bash
pip install -e ".[hf,triton]"

# Inspect recurrent-state geometry and theoretical INT4 savings
python scripts/run_hf_qwen35.py --model-id Qwen/Qwen3.5-0.8B --inspect-only

# Validate and push an exported StateQAT checkpoint to Hugging Face Hub
python scripts/export_hf.py --checkpoint-dir outputs/hf_checkpoint --repo-id <you>/stateqat-checkpoint
```

---

## Honest Scope & Next Steps

- **Verified on this machine (Apple M5 Max, CPU PyTorch 2.13):** All 14 unit tests, exact `uint8` bit-packing round-trips (`INT2`/`INT3`/`INT4`/`INT8`/`FP4_E2M1`/`MXFP4`/`NVFP4`), MQAR + streaming overwrite training, L=64 extrapolation ablations, and `DualMemoryBudgetScheduler` memory calculations.
- **Provided for CUDA GPUs (not yet runtime-benchmarked without CUDA):** The fused Triton INT4/INT8 packed-state decode kernels (`stateqat/kernels/triton_deltanet_quant.py`) and `Qwen3.5` hook integration (`scripts/run_hf_qwen35.py`) are syntax-checked and parity-harnessed via `verify_kernel_parity()`; running them on A100/H100/B200 with RULER/LongBench (32K–128K) and WikiText-2 perplexity is the next step toward a full arXiv submission. See [docs/RESEARCH_DESIGN.md](docs/RESEARCH_DESIGN.md) for the full methodology and roadmap.

## Citation

```bibtex
@misc{stateqat2026,
  title  = {StateQAT: Quantization-Aware Gate Adaptation for Low-Bit Recurrent States in Hybrid Linear-Attention LLMs},
  author = {Kiriti96-Ray},
  year   = {2026},
  url    = {https://github.com/Kiriti96-Ray/stateqat}
}
```
