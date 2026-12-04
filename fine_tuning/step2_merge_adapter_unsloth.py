"""Merge an Unsloth-trained LoRA adapter into its base, using Unsloth.

Use this instead of step2_merge_adapter.py when the base is an `unsloth/...` model (its
custom layers, e.g. Gemma4ClippableLinear, aren't mergeable by vanilla PEFT).
Unsloth created those layers, so it can fold the adapter back into them.

Usage (on the pod, GPU available):
    pip install -U unsloth
    python fine_tuning/step2_merge_adapter_unsloth.py \
        --adapter /workspace/checkpoint-5547 \
        --out     /workspace/models/gemma4-e4b-merged
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge an Unsloth LoRA adapter into a standalone model.")
    parser.add_argument("--adapter", required=True, help="Path to the checkpoint folder (has adapter_config.json)")
    parser.add_argument("--out", required=True, help="Output dir for the merged model")
    parser.add_argument("--max-seq", type=int, default=2048)
    args = parser.parse_args()

    from unsloth import FastModel  # FastModel handles Gemma 3n/4 (multimodal-capable)

    # Preferred: load the adapter folder directly — Unsloth reads adapter_config.json,
    # pulls the matching base, and applies the adapter in one step.
    try:
        model, tokenizer = FastModel.from_pretrained(
            model_name=args.adapter,
            max_seq_length=args.max_seq,
            load_in_4bit=False,   # full-precision base => clean merge
            dtype=None,
        )
    except Exception as exc:  # noqa: BLE001 - fall back to explicit base + adapter
        print(f"Direct adapter load failed ({exc}); loading base then adapter ...")
        base_id = json.loads((Path(args.adapter) / "adapter_config.json").read_text())["base_model_name_or_path"]
        model, tokenizer = FastModel.from_pretrained(
            model_name=base_id,
            max_seq_length=args.max_seq,
            load_in_4bit=False,
            dtype=None,
        )
        model.load_adapter(args.adapter)

    model.save_pretrained_merged(args.out, tokenizer, save_method="merged_16bit")
    print(f"\nMerged model saved -> {args.out}")
    print(f"Point the backend at it:  DEPLOY_LLM_MODEL={args.out}   (or build a GGUF for Ollama)")


if __name__ == "__main__":
    main()
