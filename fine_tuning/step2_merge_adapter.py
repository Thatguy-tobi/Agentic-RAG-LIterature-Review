"""Merge a LoRA/PEFT adapter into its base model to produce a standalone model.

This is the step that kept crashing on Colab: merging needs the FULL base model
weights resident in memory at once, which overflows a small Colab CPU RAM. On a
RunPod A6000 (48GB VRAM + 62GB RAM) it fits comfortably when loaded onto the GPU.

You only need the adapter + tokenizer files from your checkpoint folder:
    adapter_config.json, adapter_model.safetensors,
    tokenizer.json, tokenizer_config.json, special_tokens_map.json (if present),
    chat_template.jinja, processor_config.json
You do NOT need optimizer.pt / scheduler.pt / rng_state.pth / scaler.pt /
trainer_state.json / training_args.bin (those are training-resume state).

Usage (on the pod, from /workspace):
    python fine_tuning/step2_merge_adapter.py \
        --adapter /workspace/checkpoint-5547 \
        --out     /workspace/models/gemma4-e4b-merged \
        --dtype   bfloat16
        # --base is usually unnecessary: the exact Gemma 4 E4B base you trained on
        # is recorded in adapter_config.json and read automatically. Only pass
        # --base <your-gemma4-e4b-base-id> if that field is missing/relocated.

Notes
- Accept the Gemma license on Hugging Face and run `huggingface-cli login` first
  (the base model is gated). Set HF_TOKEN in the environment as an alternative.
- Merge into the fp16/bf16 base, NOT a 4-bit/quantized base, or the merged
  weights will be degraded. If you trained with Unsloth, see the note at the
  bottom — Unsloth's save_pretrained_merged is the most reliable path for it.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge a LoRA adapter into its base model.")
    parser.add_argument("--adapter", required=True, help="Path to the checkpoint folder holding adapter_config.json")
    parser.add_argument("--out", required=True, help="Output directory for the merged model")
    parser.add_argument("--base", default="", help="Base model id/path (defaults to adapter_config.json value)")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    args = parser.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer

    adapter_dir = Path(args.adapter)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    base_id = args.base or cfg.get("base_model_name_or_path")
    if not base_id:
        raise SystemExit("Could not determine the base model; pass --base explicitly.")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    print(f"[1/5] Base model      : {base_id}")
    print(f"[2/5] Adapter         : {adapter_dir}")
    print(f"      Loading base onto GPU in {args.dtype} (this is what OOM'd on Colab) ...")
    base = AutoModelForCausalLM.from_pretrained(
        base_id,
        torch_dtype=dtype,
        device_map="cuda",          # load straight onto the A6000
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        token=os.getenv("HF_TOKEN"),
    )

    print("[3/5] Applying adapter and merging weights ...")
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model = model.merge_and_unload()    # folds LoRA deltas into the base weights

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[4/5] Saving merged model to {out_dir} ...")
    model.save_pretrained(str(out_dir), safe_serialization=True)

    print("[5/5] Saving tokenizer / processor ...")
    # Prefer the tokenizer that shipped with your checkpoint (it has your chat template).
    try:
        AutoTokenizer.from_pretrained(str(adapter_dir)).save_pretrained(str(out_dir))
    except Exception:
        AutoTokenizer.from_pretrained(base_id, token=os.getenv("HF_TOKEN")).save_pretrained(str(out_dir))
    # Gemma 3n is multimodal-capable, so save the processor too if one exists.
    try:
        AutoProcessor.from_pretrained(str(adapter_dir)).save_pretrained(str(out_dir))
    except Exception:
        pass

    print(f"\nDone. Point the backend at it:  DEPLOY_LLM_MODEL={out_dir}")


if __name__ == "__main__":
    main()


# -----------------------------------------------------------------------------
# If you trained with UNSLOTH (very common for Gemma on Colab), skip the script
# above and merge with Unsloth instead — it knows the exact base + dtype. Use the
# SAME base id you trained with (see "base_model_name_or_path" in
# adapter_config.json), e.g. the Gemma 4 E4B base:
#
#   pip install unsloth
#   python - <<'PY'
#   from unsloth import FastModel
#   model, tok = FastModel.from_pretrained("<your-gemma4-e4b-base>", load_in_4bit=False)
#   model.load_adapter("/workspace/checkpoint-5547")
#   model.save_pretrained_merged("/workspace/models/gemma4-e4b-merged", tok,
#                                save_method="merged_16bit")
#   PY
# -----------------------------------------------------------------------------
