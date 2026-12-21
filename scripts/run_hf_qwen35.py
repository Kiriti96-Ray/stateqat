"""Inspect and prepare a real Hugging Face Qwen3.5 / Gated DeltaNet model for StateQAT.

Requires ``pip install "stateqat[hf]"`` and a 24-80 GB GPU for actual adaptation.
Example:
    python scripts/run_hf_qwen35.py --model-id Qwen/Qwen3.5-0.8B --bits 4 --fmt int --inspect-only
"""

from __future__ import annotations

import argparse
import json

from stateqat.config import StateQuantConfig
from stateqat.hf_integration import attach_stateqat_quantizers_to_hf_model, inspect_qwen35_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or attach StateQAT to a HF hybrid model.")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen3.5-0.8B")
    parser.add_argument("--bits", type=int, default=4)
    parser.add_argument("--fmt", type=str, default="int", choices=["int", "mxfp4", "nvfp4", "fp4_e2m1"])
    parser.add_argument("--inspect-only", action="store_true")
    args = parser.parse_args()

    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as exc:
        raise SystemExit("Install HF extras first: pip install 'stateqat[hf]'") from exc

    cfg = AutoConfig.from_pretrained(args.model_id)
    text_cfg = getattr(cfg, "text_config", cfg).to_dict()
    print("=== Recurrent-State Geometry ===")
    print(json.dumps(inspect_qwen35_config(text_cfg), indent=2))

    if args.inspect_only:
        return

    import torch

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.bfloat16, device_map="auto")
    qcfg = StateQuantConfig(fmt=args.fmt, bits=args.bits, learnable_scale=True)
    quantizers = attach_stateqat_quantizers_to_hf_model(model, qcfg, target_module_substr="linear_attn")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(
        f"Attached {len(quantizers)} RecurrentStateQuantizer modules "
        f"({trainable:,} / {total:,} trainable params = {100.0 * trainable / max(total, 1):.3f}%)."
    )
    print(
        "Next step: invoke `module.stateqat_quantizer(last_recurrent_state)` inside your chunked "
        "recurrence forward hook and optimize with `StateQATLoss`."
    )


if __name__ == "__main__":
    main()
