# Research Design: StateQAT

**Title:** *StateQAT: Quantization-Aware Gate Adaptation for Low-Bit Recurrent States in Hybrid Linear-Attention LLMs*

---

## 1. Motivation & 2026 Literature Gap

Hybrid architectures combining sparse full softmax attention with sub-quadratic linear-attention / state-space layers (e.g., 3:1 **Gated DeltaNet** + Gated Attention stacks such as Qwen3.5) create a **dual inference memory bottleneck**:

1. Softmax layers maintain a growing KV cache scaling as $O(B \cdot L \cdot H_{\text{kv}} \cdot D)$.
2. Recurrent layers maintain a fixed-size matrix state $S_t \in \mathbb{R}^{K \times V}$ per head, scaling as $O(B \cdot H_v \cdot K \cdot V)$ — often left in **FP32** because repeated step-wise requantization compounds rounding errors over long contexts.

Recent late-2026 papers established the core asymmetry of quantizing both memories:
- *Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs* (Nov 2026) showed that aggressive 4-bit KV caching incurs minimal excess loss, whereas naive 4-bit recurrent-state quantization incurs severe degradation (~1 nat excess error) unless mitigated by runtime residual buffers such as error feedback.
- *Preserving Updates in Low-Bit Recurrent State Quantization* (Oct 2026) introduced training-free update-preservation mechanisms including **Bounded Directional Rounding (BDR)** and **Low-Rank Bypass (LRB)**.
- *Why Gated DeltaNet Survives 4-Bit Quantization* (Sep 2026) explored block-scaled NVFP4 weight/activation quantization for Gated DeltaNet layers.

**The Open Gap:** Prior low-bit *recurrent-state* mitigations either (a) add runtime FP16 memory/bandwidth overhead (error-feedback residual matrix or rank-$r$ bypass buffers) or (b) treat the recurrence gates as fixed. **StateQAT** closes the loop with *quantization-aware gate adaptation*: instead of storing an extra residual tensor at decode time, we teach the recurrence gates and tiny per-head clip scales to keep the quantized state trajectory aligned with the FP32 teacher.

---

## 2. Method

### 2.1 Gated DeltaNet Recurrence with Step-Wise Quantization
For each linear-attention head with L2-normalized $q_t, k_t \in \mathbb{R}^K$ and value $v_t \in \mathbb{R}^V$:

$$g_t = -\exp(A_{\log}) \cdot \mathrm{softplus}(a_t + \text{dt\_bias}) \le 0, \qquad \beta_t = \sigma(b_t) \in (0, 1)$$

$$S_t = Q\!\left(\exp(g_t)\, S_{t-1} + \beta_t\, k_t \left(v_t - \exp(g_t)\, S_{t-1}^\top k_t\right)^\top\right), \qquad o_t = S_t^\top q_t$$

### 2.2 Parameter Selection (Zero-Overhead Deployment)
StateQAT freezes embeddings, MLPs, RMSNorms, short convolutions, and full-attention layers, adapting only:
- Decay & write gate projections (`a_proj`, `b_proj`, `A_log`, `dt_bias`)
- Per-head learnable log clipping scale `log_clip_scale` ($\gamma_h \in [0.25, 2.5]$)
- Optional mergeable LoRA on `q_proj`, `k_proj`, `v_proj`, `o_proj` (zero inference overhead once merged!)

Crucially, at inference time StateQAT requires **no residual carry matrix** (`error_feedback`) and **no low-rank sidecar** (`lrb`), preserving pure packed state memory and minimum decode HBM traffic.

### 2.3 Long-Horizon State-Trajectory Distillation Objective
Naive next-token CE-only QAT often overfits end-of-sequence retrieval shortcuts without stabilizing intermediate state trajectories. StateQAT optimizes:

$$\mathcal{L} = \lambda_{\text{KL}} \, \mathrm{KL}\!\left(p_{\text{fp}} \,\|\, p_q\right) + \lambda_{\text{state}} \frac{1}{|\mathcal{L}_{\text{lin}}|\,|\mathcal{T}_{\log}|} \sum_{\ell, t \in \mathcal{T}_{\log}} \frac{\|S^{(q)}_{\ell,t} - S^{(\text{fp})}_{\ell,t}\|_F^2}{\|S^{(\text{fp})}_{\ell,t}\|_F^2 + \epsilon} + \lambda_{\text{cos}} \left(1 - \cos(S^{(q)}, S^{(\text{fp})})\right) + \lambda_{\text{CE}}\, \mathcal{L}_{\text{CE}}$$

where $\mathcal{T}_{\log}$ samples logarithmically spaced sequence positions to balance early write accuracy and late retention fidelity.

---

## 3. Systems Design

```mermaid
flowchart LR
    HBM_In["HBM: Packed State S[K,V] (INT4/INT8/FP4) + Scales"] --> Unpack["SRAM: On-the-fly Unpack to FP32 Registers"]
    Unpack --> Delta["Fused Gated Delta Rule Update (decay + residual + outer)"]
    Delta --> Readout["Output Readout o_t = S^T q_t"]
    Delta --> Requant["Per-Row / Per-Group Requantize (RTN or BDR)"]
    Requant --> HBM_Out["HBM: Packed State + Updated Scales"]
```

- **Bit-exact packing** (`stateqat/quantization.py`): `uint8` packing for INT2 (4/byte), INT3 (8 per 3 bytes), INT4 (2/byte), INT8 (1/byte), and FP4 E2M1 / MXFP4 (E8M0 uint8 exponents, block 32) / NVFP4 (block 16).
- **Fused Triton decode kernels** (`stateqat/kernels/triton_deltanet_quant.py`): keep `[K, V]` head tiles in SRAM, fusing unpack → delta rule → readout → requant → repack into one CUDA launch.
- **Dual-memory budget scheduler** (`stateqat/scheduler.py`): Pareto-solves `(kv_bits, state_bits, mode)` subject to `kv_bytes + state_bytes + conv_bytes <= B_max` using real packed byte formulas.

---

## 4. Planned Full-Scale Evaluation (GPU Next Steps)

To turn this codebase into a full arXiv / workshop submission:
1. Run `scripts/run_hf_qwen35.py` against `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, and `Qwen/Qwen3.5-9B` on 1× A100/H100 (80 GB) with chunkwise state-quant hooks inside `flash-linear-attention` / `transformers`.
2. Benchmark **RULER / LongBench / Needle-in-a-Haystack (32K–128K)** and **WikiText-2 / FineWeb NLL** alongside MQAR.
3. Run `verify_kernel_parity()` and wall-clock HBM bandwidth / tokens-per-second microbenchmarks for the Triton INT4/INT8 decode kernels on H100/B200.
4. Add learned asymmetric / mixed-precision per-head bit assignment (allocating 4-bit to slow-decay "retrieval" heads and 2-bit to fast-decay "local" heads!).
