from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from qlora_laptop.data import (
    encode_generation_prompt,
    render_chat,
    resolve_system_prompt,
    stop_token_ids,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inferencia con modelo base 4-bit + adaptador LoRA")
    parser.add_argument("--adapter_dir", default="outputs/llama3_2_3b_qlora/adapter", help="Carpeta del adaptador")
    parser.add_argument("--base_model", default=None, help="Modelo base; si se omite, se lee de adapter_config.json")
    parser.add_argument("--prompt", default=None, help="Prompt de usuario. Si se omite, se lee stdin o modo interactivo.")
    parser.add_argument(
        "--system",
        default=None,
        help="System prompt. Por defecto, el default_system_prompt con el que se entrenó el adaptador; '' para ninguno.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--repetition_penalty", type=float, default=1.05)
    parser.add_argument("--interactive", action="store_true", help="Chat simple en consola")
    parser.add_argument("--trust_remote_code", action="store_true")
    return parser.parse_args()


def choose_dtype() -> torch.dtype:
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def render_prompt(tokenizer: Any, system: str | None, prompt: str) -> str:
    # El mismo render que en el entrenamiento (qlora_laptop.data.render_chat).
    # La versión propia que había aquí escribía un bloque <<SYS>> vacío cuando
    # se pasaba --system "" en modelos sin chat_template, un prefijo que el
    # entrenamiento nunca produce.
    messages: list[dict[str, str]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    return render_chat(tokenizer, messages, add_generation_prompt=True)


def infer_once(model: Any, tokenizer: Any, prompt: str, args: argparse.Namespace) -> str:
    text = render_prompt(tokenizer, args.system, prompt)
    # Los mismos tokens con los que empieza el ejemplo de entrenamiento: sin un segundo BOS
    # cuando la plantilla ya lo escribe, y sin el EOS que un tokenizador con
    # add_eos_token=True pone al final del prompt (ver encode_generation_prompt).
    encoded = {
        key: torch.tensor([ids], device=model.device)
        for key, ids in encode_generation_prompt(tokenizer, text).items()
    }
    do_sample = args.temperature > 0
    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
        "repetition_penalty": args.repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id,
        # Los EOS del modelo y el del tokenizador, no solo este último (ver stop_token_ids).
        "eos_token_id": stop_token_ids(getattr(model, "generation_config", None), tokenizer),
    }
    if do_sample:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"] = args.top_p
    with torch.inference_mode():
        output_ids = model.generate(**encoded, **gen_kwargs)
    new_tokens = output_ids[0, encoded["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def load_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any]:
    adapter_dir = Path(args.adapter_dir)
    if not adapter_dir.exists():
        raise FileNotFoundError(f"No existe adapter_dir: {adapter_dir}")

    peft_cfg = PeftConfig.from_pretrained(adapter_dir)
    base_model = args.base_model or peft_cfg.base_model_name_or_path
    if not base_model:
        raise ValueError("No pude inferir base_model. Pásalo con --base_model.")

    dtype = choose_dtype()
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=dtype,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_dir if (adapter_dir / "tokenizer_config.json").exists() else base_model,
        use_fast=True,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        trust_remote_code=args.trust_remote_code,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(model, adapter_dir)
    model.eval()
    return model, tokenizer


def main() -> None:
    args = parse_args()
    args.system = resolve_system_prompt(args.system, args.adapter_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible. La inferencia 4-bit está pensada para GPU NVIDIA.")
    model, tokenizer = load_model_and_tokenizer(args)

    if args.interactive:
        print("Chat interactivo. Escribe 'salir' para terminar.")
        while True:
            try:
                prompt = input("\nUsuario> ").strip()
            except EOFError:
                break
            if prompt.lower() in {"salir", "exit", "quit"}:
                break
            if not prompt:
                continue
            print("Asistente>", infer_once(model, tokenizer, prompt, args))
        return

    prompt = args.prompt
    if prompt is None:
        prompt = sys.stdin.read().strip()
    if not prompt:
        raise ValueError("Pasa --prompt, usa --interactive o envía texto por stdin.")
    print(infer_once(model, tokenizer, prompt, args))


if __name__ == "__main__":
    main()
