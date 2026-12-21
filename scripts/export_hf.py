"""CLI to export and optionally push a StateQAT checkpoint to Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from stateqat.hf_integration import push_directory_to_hub


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and optionally push a StateQAT checkpoint to HF Hub.")
    parser.add_argument("--checkpoint-dir", type=str, default="outputs/hf_checkpoint")
    parser.add_argument("--repo-id", type=str, required=True, help="e.g. username/stateqat-qwen3.5-9b-int4")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint_dir)
    if not (ckpt / "config.json").exists():
        raise FileNotFoundError(f"Missing config.json in {ckpt}")
    if not (ckpt / "README.md").exists():
        raise FileNotFoundError(f"Missing README.md model card in {ckpt}")

    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    print(f"Validated checkpoint at {ckpt}")
    print(f"  state_quant_config: {cfg.get('state_quant_config')}")

    if args.dry_run:
        print(f"Dry run complete; would upload {ckpt} -> https://huggingface.co/{args.repo_id}")
        return

    url = push_directory_to_hub(ckpt, repo_id=args.repo_id, private=args.private)
    print(f"Uploaded to Hugging Face Hub: {url}")


if __name__ == "__main__":
    main()
