from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fusiona un adaptador LoRA con el modelo base en CPU/FP16")
    parser.add_argument("--adapter_dir", required=True, help="Carpeta del adaptador LoRA")
    parser.add_argument("--base_model", default=None, help="Modelo base; si se omite, se lee de adapter_config.json")
    parser.add_argument("--output_dir", required=True, help="Carpeta de salida del modelo fusionado")
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--max_shard_size", default="4GB")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adapter_dir = Path(args.adapter_dir)
    output_dir = Path(args.output_dir)
    if not adapter_dir.exists():
        raise FileNotFoundError(f"No existe adapter_dir: {adapter_dir}")

    peft_cfg = PeftConfig.from_pretrained(adapter_dir)
    base_model = args.base_model or peft_cfg.base_model_name_or_path
    if not base_model:
        raise ValueError("No pude inferir base_model. Pásalo con --base_model.")

    print("Cargando base en CPU FP16. Con 64 GB RAM debería caber para 7B/8B.")
    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    merged = model.merge_and_unload()
    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(output_dir, safe_serialization=True, max_shard_size=args.max_shard_size)

    tokenizer = AutoTokenizer.from_pretrained(
        adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else base_model,
        use_fast=True,
        trust_remote_code=args.trust_remote_code,
    )
    tokenizer.save_pretrained(output_dir)
    print(f"Modelo fusionado guardado en: {output_dir}")


if __name__ == "__main__":
    main()
