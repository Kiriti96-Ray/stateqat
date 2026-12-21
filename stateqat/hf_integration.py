"""Hugging Face Hub export, Model Card generation, and Qwen3.5 integration hooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from stateqat.config import StateQuantConfig
from stateqat.models.hybrid import HybridLanguageModel
from stateqat.quantization import QuantCarryState, RecurrentStateQuantizer


def save_stateqat_checkpoint(
    model: HybridLanguageModel,
    output_dir: str | Path,
    eval_results: dict[str, Any] | None = None,
    repo_id: str | None = None,
) -> Path:
    """Save model weights, ``config.json`` with ``state_quant_config``, and an HF Model Card."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model.config.state_quant_config = model.state_quant_config.to_dict()
    model.config.save_json(out / "config.json")

    state_dict = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    try:
        from safetensors.torch import save_file

        # Handle tied weights cleanly for safetensors
        if model.config.tie_word_embeddings and "lm_head.weight" in state_dict:
            state_dict.pop("lm_head.weight")
        save_file(state_dict, str(out / "model.safetensors"))
        weights_file = "model.safetensors"
    except ImportError:
        torch.save(state_dict, out / "pytorch_model.bin")
        weights_file = "pytorch_model.bin"

    if eval_results is not None:
        (out / "eval_results.json").write_text(
            json.dumps(eval_results, indent=2) + "\n", encoding="utf-8"
        )

    card = generate_model_card(
        model_name=repo_id or out.name,
        quant_cfg=model.state_quant_config,
        model_cfg=model.config.to_dict(),
        weights_file=weights_file,
        eval_results=eval_results,
    )
    (out / "README.md").write_text(card, encoding="utf-8")
    return out


def generate_model_card(
    model_name: str,
    quant_cfg: StateQuantConfig,
    model_cfg: dict[str, Any],
    weights_file: str = "model.safetensors",
    eval_results: dict[str, Any] | None = None,
) -> str:
    """Generate a Hugging Face Hub compatible Model Card with YAML metadata."""
    metrics_block = ""
    if eval_results:
        acc = eval_results.get("accuracy", "N/A")
        ow_acc = eval_results.get("overwrite_accuracy", "N/A")
        excess = eval_results.get("excess_nll", "N/A")
        drift = eval_results.get("final_state_rel_mse", "N/A")
        metrics_block = f"""
## Evaluation Results (MQAR + Streaming Key Overwrites)

| Metric | Value |
| :--- | :---: |
| Retrieval Accuracy | `{acc}` |
| Overwrite Accuracy | `{ow_acc}` |
| Excess NLL vs FP32 (nats) | `{excess}` |
| Final State Rel-MSE Drift | `{drift}` |
"""

    return f"""---
library_name: stateqat
license: apache-2.0
tags:
  - quantization
  - qat
  - gated-deltanet
  - linear-attention
  - hybrid-llm
  - recurrent-state
---

# {model_name}

Recurrent-state quantized hybrid Gated DeltaNet model adapted with **StateQAT**
(Quantization-Aware Gate Adaptation for Low-Bit Recurrent States).

## Quantization Configuration

- **Format:** `{quant_cfg.fmt}` ({quant_cfg.bits}-bit)
- **Granularity:** `{quant_cfg.granularity}` (group size `{quant_cfg.group_size}`)
- **Rounding / Policy:** `{quant_cfg.rounding}`
- **Schedule:** `{quant_cfg.schedule}`
- **Weights file:** `{weights_file}`
- **Architecture:** {model_cfg.get("num_hidden_layers")} layers ({sum(1 for t in model_cfg.get("layer_types", []) if t == "linear_attention")} Gated DeltaNet + {sum(1 for t in model_cfg.get("layer_types", []) if t == "full_attention")} Full GQA)
{metrics_block}
## Usage

```python
import json
from pathlib import Path
from stateqat import HybridModelConfig, StateQuantConfig
from stateqat.models import HybridLanguageModel

cfg = HybridModelConfig.load_json(Path("config.json"))
model = HybridLanguageModel(cfg)
```

For CUDA Triton packed-state decoding, install `pip install "stateqat[triton]"`.
"""


def inspect_qwen35_config(config_dict: dict[str, Any]) -> dict[str, Any]:
    """Summarize recurrent-state geometry from a Hugging Face ``qwen3_5`` config dict."""
    layer_types = config_dict.get("layer_types", [])
    n_lin = sum(1 for t in layer_types if t == "linear_attention")
    n_full = sum(1 for t in layer_types if t == "full_attention")
    v_heads = config_dict.get("linear_num_value_heads", 0)
    k_dim = config_dict.get("linear_key_head_dim", 0)
    v_dim = config_dict.get("linear_value_head_dim", 0)
    fp32_state_mb = (n_lin * v_heads * k_dim * v_dim * 4) / (1024**2)
    int4_state_mb = (n_lin * v_heads * k_dim * (v_dim // 2 + 2)) / (1024**2)
    return {
        "model_type": config_dict.get("model_type"),
        "num_linear_layers": n_lin,
        "num_full_layers": n_full,
        "linear_num_key_heads": config_dict.get("linear_num_key_heads"),
        "linear_num_value_heads": v_heads,
        "linear_key_head_dim": k_dim,
        "linear_value_head_dim": v_dim,
        "fp32_state_mb_per_seq": round(fp32_state_mb, 2),
        "int4_packed_state_mb_per_seq": round(int4_state_mb, 2),
        "state_compression_ratio": round(fp32_state_mb / max(int4_state_mb, 1e-6), 2),
    }


def attach_stateqat_quantizers_to_hf_model(
    hf_model: nn.Module,
    quant_cfg: StateQuantConfig,
    target_module_substr: str = "linear_attn",
) -> list[RecurrentStateQuantizer]:
    """Attach StateQAT quantizers and freeze non-gate params on a HF hybrid model.

    Targets modules whose name contains ``target_module_substr`` (e.g., ``linear_attn``
    in Qwen3.5 / Gated DeltaNet Hugging Face implementations). Returns the list of
    installed quantizer modules so callers can invoke them inside custom recurrent hooks
    or forward patches.
    """
    for p in hf_model.parameters():
        p.requires_grad_(False)

    installed: list[RecurrentStateQuantizer] = []
    for name, module in hf_model.named_modules():
        if name.endswith(target_module_substr):
            num_heads = getattr(module, "num_v_heads", None) or getattr(module, "num_heads", 16)
            quantizer = RecurrentStateQuantizer(quant_cfg, num_heads=int(num_heads))
            module.add_module("stateqat_quantizer", quantizer)
            installed.append(quantizer)
            # Unfreeze recurrence gate projections matching Qwen3.5 / FLA conventions
            for gname in ("a_proj", "b_proj", "in_proj_a", "in_proj_b", "A_log", "dt_bias"):
                attr = getattr(module, gname, None)
                if isinstance(attr, nn.Parameter):
                    attr.requires_grad_(True)
                elif isinstance(attr, nn.Module):
                    for p in attr.parameters():
                        p.requires_grad_(True)
            for p in quantizer.parameters():
                p.requires_grad_(True)

    return installed


def push_directory_to_hub(
    local_dir: str | Path,
    repo_id: str,
    private: bool = False,
    commit_message: str = "Upload StateQAT checkpoint",
) -> str:
    """Upload a saved StateQAT checkpoint directory to Hugging Face Hub."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError("Install huggingface_hub via `pip install 'stateqat[hf]'`.") from exc

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    url = api.upload_folder(
        folder_path=str(local_dir),
        repo_id=repo_id,
        repo_type="model",
        commit_message=commit_message,
    )
    return str(url)
