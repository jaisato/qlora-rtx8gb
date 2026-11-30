from __future__ import annotations

import argparse
import copy
import inspect
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qlora_laptop.data import (
    DEFAULT_SYSTEM_PROMPT,
    TRAINING_PROMPT_FILE,
    clean_messages,
    grouped_split_indices,
    indices_not_in,
    read_jsonl,
    record_fingerprint,
    render_chat,
)

# Reduce fragmentación y ruido en portátiles con 8 GB VRAM.
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")

import torch
import yaml
from datasets import Dataset, DatasetDict
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    set_seed,
)

DEFAULT_CONFIG: dict[str, Any] = {
    "model": {
        "model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "trust_remote_code": False,
        "use_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
        "attn_implementation": "sdpa",
        "gradient_checkpointing": True,
        "torch_dtype": "auto",
    },
    "data": {
        "train_file": "data/sample.jsonl",
        "eval_file": None,
        "validation_split": 0.0,
        "max_seq_length": 1024,
        "preprocessing_num_proc": 4,
        "train_on_inputs": False,
        "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
    },
    "lora": {
        "r": 8,
        "alpha": 16,
        "dropout": 0.05,
        "target_modules": "auto_slim",
        "bias": "none",
    },
    "training": {
        "output_dir": "outputs/qlora_adapter",
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 8,
        "learning_rate": 2e-4,
        "max_steps": 800,
        "num_train_epochs": 1.0,
        "warmup_ratio": 0.03,
        "lr_scheduler_type": "cosine",
        "logging_steps": 10,
        "save_steps": 100,
        "eval_steps": 100,
        "save_total_limit": 3,
        "dataloader_num_workers": 4,
        "optim": "paged_adamw_8bit",
        "group_by_length": True,
        "report_to": "none",
        "seed": 42,
    },
}

SLIM_TARGETS = ["q_proj", "v_proj"]
FULL_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
COMMON_FALLBACK_TARGETS = [
    "query_key_value",
    "W_pack",
    "c_attn",
    "attn.c_attn",
    "c_proj",
    "wq",
    "wk",
    "wv",
    "wo",
]


def deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: str) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    with open(path, "r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    deep_update(cfg, loaded)
    return cfg


def apply_cli_overrides(cfg: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    mapping = {
        "model_id": ("model", "model_id"),
        "train_file": ("data", "train_file"),
        "eval_file": ("data", "eval_file"),
        "output_dir": ("training", "output_dir"),
        "max_seq_length": ("data", "max_seq_length"),
        "max_steps": ("training", "max_steps"),
        "micro_batch_size": ("training", "micro_batch_size"),
        "gradient_accumulation_steps": ("training", "gradient_accumulation_steps"),
        "learning_rate": ("training", "learning_rate"),
        "lora_r": ("lora", "r"),
        "seed": ("training", "seed"),
    }
    for arg_name, (section, key) in mapping.items():
        value = getattr(args, arg_name, None)
        if value is not None:
            cfg[section][key] = value
    if args.trust_remote_code:
        cfg["model"]["trust_remote_code"] = True
    if args.train_on_inputs:
        cfg["data"]["train_on_inputs"] = True
    return cfg


def resolve_resume(value: str | None) -> str | bool | None:
    """`--resume_from_checkpoint`: una ruta, `true`/`latest` para el último checkpoint o `false`/`no` para no reanudar.

    `Trainer.train` busca el último checkpoint de `output_dir` sólo con `True`;
    la cadena "true" la trataba como una carpeta llamada así y fallaba (y
    "false" también: una carpeta llamada así).
    """
    if value is None or not value.strip():
        return None
    lowered = value.strip().lower()
    if lowered in {"true", "latest", "last", "1", "yes"}:
        return True
    if lowered in {"false", "0", "no", "none", "off"}:
        return None
    return value


def latest_checkpoint(output_dir: str) -> Path | None:
    """Último `checkpoint-N` de `output_dir` (el mismo que elige `Trainer.train` con `True`), o None."""
    out = Path(output_dir)
    if not out.is_dir():
        return None
    found = [p for p in out.iterdir() if p.is_dir() and re.fullmatch(r"checkpoint-[0-9]+", p.name)]
    if not found:
        return None
    return max(found, key=lambda p: int(p.name.split("-", 1)[1]))


def check_resume_target(resume: str | bool | None, output_dir: str) -> None:
    """Falla pronto, antes de cargar tokenizer, datos y modelo, si no hay desde dónde reanudar.

    Con `True` y sin ningún `checkpoint-N` en `output_dir`, `Trainer.train` lanzaba
    ValueError tras varios minutos de carga (FileNotFoundError si el directorio
    no existía); con una ruta inexistente, lo mismo.
    """
    if resume is True:
        latest = latest_checkpoint(output_dir)
        if latest is None:
            raise SystemExit(f"--resume_from_checkpoint latest: no hay ningún checkpoint-N en {output_dir}")
        print(f"Reanudando desde {latest}")
    elif isinstance(resume, str) and not Path(resume).is_dir():
        raise SystemExit(f"--resume_from_checkpoint: no existe la carpeta {resume}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QLoRA SFT para una GPU NVIDIA laptop de 8 GB VRAM")
    parser.add_argument("--config", default="configs/rtx8gb_llama3_2_3b.yaml", help="Ruta YAML de configuración")
    parser.add_argument("--model_id", "--model", dest="model_id", default=None, help="Modelo base de Hugging Face")
    parser.add_argument("--train_file", default=None, help="JSONL de entrenamiento")
    parser.add_argument("--eval_file", default=None, help="JSONL de validación")
    parser.add_argument("--output_dir", default=None, help="Carpeta de salida")
    parser.add_argument("--max_seq_length", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--micro_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--lora_r", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--resume_from_checkpoint",
        default=None,
        help="Carpeta checkpoint-N, 'latest' para reanudar desde el último de output_dir o 'false' para no reanudar",
    )
    parser.add_argument("--trust_remote_code", action="store_true")
    parser.add_argument("--train_on_inputs", action="store_true")
    return parser.parse_args()


def choose_compute_dtype(name: str) -> torch.dtype:
    name = (name or "auto").lower()
    if name in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if name in {"fp16", "float16", "half"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def dtype_to_flags(dtype: torch.dtype) -> dict[str, bool]:
    return {
        "bf16": bool(torch.cuda.is_available() and dtype is torch.bfloat16),
        "fp16": bool(torch.cuda.is_available() and dtype is torch.float16),
    }


def tf32_supported() -> bool:
    """TF32 solo existe desde Ampere (capacidad de cómputo 8.x).

    Hay portátiles de 8 GB anteriores (RTX 2070/2080 Turing, 7.5) y con ellos
    `TrainingArguments(tf32=True)` lanza ValueError antes de entrenar nada.
    """
    return bool(torch.cuda.is_available() and torch.cuda.get_device_capability(0)[0] >= 8)


def print_hardware_banner() -> None:
    print("\n=== Hardware detectado ===")
    if not torch.cuda.is_available():
        print("CUDA no está disponible. Este proyecto está pensado para una GPU NVIDIA con CUDA.")
        return
    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / 1024**3
    print(f"GPU: {props.name}")
    print(f"VRAM: {total_gb:.2f} GB")
    print(f"CUDA runtime de PyTorch: {torch.version.cuda}")
    print(f"BF16 soportado por PyTorch: {torch.cuda.is_bf16_supported()}")
    if total_gb < 7.5:
        print("Aviso: se detectan menos de 7.5 GB útiles; reduce max_seq_length a 512 si aparece OOM.")
    print("==========================\n")


def uses_chat_template(tokenizer: Any) -> bool:
    return bool(getattr(tokenizer, "chat_template", None))




def encode_text(
    tokenizer: Any,
    text: str,
    max_seq_length: int,
    templated: bool,
    ensure_eos: bool,
) -> dict[str, list[int]]:
    """Tokeniza `text`; sin plantilla y con `ensure_eos`, garantiza un solo EOS final.

    Algunos tokenizadores (p. ej. Llama con `add_eos_token=True`) ya añaden el
    EOS al tokenizar; concatenar `eos_token` al texto producía entonces un EOS
    doble. Aquí solo se añade el id de EOS si la secuencia no termina ya en él.
    """
    encoded = tokenizer(
        text,
        truncation=True,
        max_length=max_seq_length,
        padding=False,
        add_special_tokens=not templated,
    )
    input_ids = list(encoded["input_ids"])
    attention_mask = list(encoded["attention_mask"])
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if (
        ensure_eos
        and not templated
        and eos_id is not None
        and input_ids
        and input_ids[-1] != eos_id
        and len(input_ids) < max_seq_length
    ):
        input_ids.append(eos_id)
        attention_mask.append(1)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def tokenize_text_pair(
    tokenizer: Any,
    prompt_text: str,
    full_text: str,
    max_seq_length: int,
    train_on_inputs: bool,
) -> dict[str, list[int]] | None:
    # Las plantillas de chat ya escriben sus tokens especiales (Llama 3 empieza
    # por `{{ bos_token }}`); con add_special_tokens=True el tokenizador añadía
    # otro BOS delante y cada ejemplo se entrenaba con un BOS duplicado que el
    # modelo nunca ve al generar. Sin plantilla, el texto plano no lleva ni BOS
    # ni EOS: se deja que el tokenizador ponga el BOS (y el EOS si está
    # configurado con add_eos_token) y se garantiza un único EOS al final.
    templated = uses_chat_template(tokenizer)
    full = encode_text(tokenizer, full_text, max_seq_length, templated, ensure_eos=True)
    prompt = encode_text(tokenizer, prompt_text, max_seq_length, templated, ensure_eos=False)

    input_ids = list(full["input_ids"])
    attention_mask = list(full["attention_mask"])
    labels = input_ids.copy()
    if not train_on_inputs:
        prompt_ids = list(prompt["input_ids"])
        # Si el tokenizador añade EOS por su cuenta, el prompt suelto también
        # termina en EOS, que no forma parte del prefijo real del ejemplo completo.
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if not templated and eos_id is not None and prompt_ids and prompt_ids[-1] == eos_id:
            prompt_ids = prompt_ids[:-1]
        prefix_len = min(len(prompt_ids), len(labels))
        labels[:prefix_len] = [-100] * prefix_len

    if not input_ids or all(x == -100 for x in labels):
        return None
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def tokenize_prompt_response(record: dict[str, Any], tokenizer: Any, data_cfg: dict[str, Any]) -> dict[str, list[int]] | None:
    prompt = record.get("prompt") or record.get("instruction") or record.get("question")
    response = record.get("response") or record.get("output") or record.get("answer") or record.get("completion")
    if prompt is None or response is None:
        return None
    if isinstance(prompt, (list, dict)) or isinstance(response, (list, dict)):
        # El prompt/completion conversacional de TRL trae listas de mensajes. Con
        # `str()` se entrenaba su repr («[{'role': 'user', 'content': ...}]») como
        # pregunta y como respuesta, sin ningún aviso. Si los dos son listas, es una
        # conversación: se entrena como `messages` (solo la última respuesta del
        # assistant). Cualquier otra estructura no es un ejemplo de texto.
        if isinstance(prompt, list) and isinstance(response, list):
            return tokenize_messages_record({**record, "messages": [*prompt, *response]}, tokenizer, data_cfg)
        return None

    prompt = str(prompt).strip()
    response = str(response).strip()
    if record.get("input"):
        if isinstance(record["input"], (list, dict)):
            return None  # el contexto tampoco se entrena como su repr
        prompt = f"{prompt}\n\nContexto:\n{str(record['input']).strip()}"
    if not prompt or not response:
        return None

    system = record.get("system") or data_cfg.get("default_system_prompt")
    prompt_messages: list[dict[str, str]] = []
    if system:
        prompt_messages.append({"role": "system", "content": str(system).strip()})
    prompt_messages.append({"role": "user", "content": prompt})
    full_messages = prompt_messages + [{"role": "assistant", "content": response}]

    prompt_text = render_chat(tokenizer, prompt_messages, add_generation_prompt=True)
    full_text = render_chat(tokenizer, full_messages, add_generation_prompt=False)
    return tokenize_text_pair(
        tokenizer,
        prompt_text,
        full_text,
        int(data_cfg["max_seq_length"]),
        bool(data_cfg.get("train_on_inputs", False)),
    )


def tokenize_messages_record(record: dict[str, Any], tokenizer: Any, data_cfg: dict[str, Any]) -> dict[str, list[int]] | None:
    messages = clean_messages(record.get("messages") or [])
    if not messages:
        return None
    # El mismo system por defecto que los registros prompt/response: infer.py
    # siempre manda uno (--system), así que entrenar estas conversaciones sin
    # él era otro prompt distinto del que el adaptador recibe al generar.
    system = record.get("system") or data_cfg.get("default_system_prompt")
    if system and messages[0]["role"] != "system" and str(system).strip():
        messages = [{"role": "system", "content": str(system).strip()}, *messages]

    train_on_inputs = bool(data_cfg.get("train_on_inputs", False))
    max_seq_length = int(data_cfg["max_seq_length"])

    if train_on_inputs:
        full_text = render_chat(tokenizer, messages, add_generation_prompt=False)
        templated = uses_chat_template(tokenizer)
        encoded = encode_text(tokenizer, full_text, max_seq_length, templated, ensure_eos=True)
        ids = list(encoded["input_ids"])
        if not ids:
            return None
        return {"input_ids": ids, "attention_mask": list(encoded["attention_mask"]), "labels": ids.copy()}

    # Entrena solo la última respuesta del assistant. Las respuestas previas quedan como contexto.
    last_assistant = -1
    for idx, msg in enumerate(messages):
        if msg["role"] == "assistant":
            last_assistant = idx
    if last_assistant <= 0:
        return None

    prompt_messages = messages[:last_assistant]
    # Sin ningún turno user antes de la respuesta (p. ej. [system, assistant]) no hay
    # pregunta: el ejemplo enseñaba a contestar a nada. Se descarta como los vacíos.
    if not any(msg["role"] == "user" for msg in prompt_messages):
        return None
    full_messages = messages[: last_assistant + 1]
    prompt_text = render_chat(tokenizer, prompt_messages, add_generation_prompt=True)
    full_text = render_chat(tokenizer, full_messages, add_generation_prompt=False)
    return tokenize_text_pair(tokenizer, prompt_text, full_text, max_seq_length, train_on_inputs=False)


def tokenize_record(record: dict[str, Any], tokenizer: Any, data_cfg: dict[str, Any]) -> dict[str, list[int]] | None:
    if record.get("system") and isinstance(record["system"], (list, dict)):
        # `system` es texto en los dos esquemas; con `str()` se entrenaba su repr
        # como prompt de sistema. Vacío ([] o {}) sigue contando como ausente.
        return None
    if record.get("messages") is not None:
        encoded = tokenize_messages_record(record, tokenizer, data_cfg)
        if encoded is not None:
            return encoded
    return tokenize_prompt_response(record, tokenizer, data_cfg)


def separate_validation(
    raw: dict[str, list[dict[str, Any]]], validation_split: float, seed: int
) -> dict[str, list[dict[str, Any]]]:
    """Train y validación sin el mismo registro a los dos lados.

    - Con `eval_file`, se quitan de la validación los registros que también están, tal
      cual, en `train_file`: medir la `eval_loss` sobre ejemplos de entrenamiento la
      vuelve optimista sin que nada lo diga.
    - Con `validation_split`, las copias exactas de un registro van juntas (ver
      `grouped_split_indices`); `train_test_split` las repartía por filas.
    """
    train_prints = [record_fingerprint(record) for record in raw["train"]]
    if "validation" in raw:
        eval_prints = [record_fingerprint(record) for record in raw["validation"]]
        keep = indices_not_in(eval_prints, train_prints)
        dropped = len(eval_prints) - len(keep)
        if eval_prints and not keep:
            # P. ej. el mismo fichero en las dos claves. El split vacío llegaba a
            # prepare_datasets, que culpaba al formato del JSONL y a max_seq_length.
            raise ValueError(
                f"Los {dropped} registros de eval_file están también en train_file: no queda nada que validar. "
                "Usa un eval_file con ejemplos que no estén en train_file o quita data.eval_file."
            )
        if dropped:
            print(f"Aviso: {dropped} registros de eval_file también están en train_file; se quitan de la validación.")
            raw = {"train": raw["train"], "validation": [raw["validation"][i] for i in keep]}
        return raw
    if validation_split <= 0:
        return raw
    train_idx, eval_idx = grouped_split_indices(train_prints, validation_split, seed)
    return {
        "train": [raw["train"][i] for i in train_idx],
        "validation": [raw["train"][i] for i in eval_idx],
    }


RECORD_COLUMN = "record"


def records_dataset(records: list[dict[str, Any]]) -> Dataset:
    """Dataset de una sola columna de texto con el JSON de cada registro.

    Un esquema fijo, el mismo para train y validación, que no depende de qué claves trae
    cada registro: `tokenize_record` lo interpreta después con `json.loads`.
    """
    return Dataset.from_dict({RECORD_COLUMN: [json.dumps(record, ensure_ascii=False) for record in records]})


def prepare_datasets(tokenizer: Any, cfg: dict[str, Any]) -> DatasetDict:
    data_cfg = cfg["data"]
    train_file = Path(data_cfg["train_file"])
    eval_file = Path(data_cfg["eval_file"]) if data_cfg.get("eval_file") else None
    if not train_file.exists():
        raise FileNotFoundError(f"No existe train_file: {train_file}")
    if eval_file and not eval_file.exists():
        raise FileNotFoundError(f"No existe eval_file: {eval_file}")

    records = {"train": read_jsonl(train_file)}
    if eval_file:
        records["validation"] = read_jsonl(eval_file)
    records = separate_validation(
        records, float(data_cfg.get("validation_split") or 0.0), int(cfg["training"].get("seed", 42))
    )
    raw = DatasetDict({split_name: records_dataset(split_records) for split_name, split_records in records.items()})

    num_proc = int(data_cfg.get("preprocessing_num_proc") or 1)
    cpu_count = os.cpu_count() or 1
    num_proc = max(1, min(num_proc, cpu_count))
    # En Windows nativo, multiproceso + tokenizers puede ser frágil; WSL/Linux no suele tener problema.
    if os.name == "nt" and num_proc > 1:
        print("Windows nativo detectado: preprocessing_num_proc se reduce a 1 para evitar errores de spawn.")
        num_proc = 1

    def batch_tokenize(batch: dict[str, list[Any]]) -> dict[str, list[list[int]]]:
        out = {"input_ids": [], "attention_mask": [], "labels": []}
        for line in batch[RECORD_COLUMN]:
            encoded = tokenize_record(json.loads(line), tokenizer, data_cfg)
            if encoded is None:
                continue
            out["input_ids"].append(encoded["input_ids"])
            out["attention_mask"].append(encoded["attention_mask"])
            out["labels"].append(encoded["labels"])
        return out

    tokenized = DatasetDict()
    for split_name, ds in raw.items():
        tokenized[split_name] = ds.map(
            batch_tokenize,
            batched=True,
            remove_columns=ds.column_names,
            num_proc=None if num_proc <= 1 else num_proc,
            desc=f"Tokenizando {split_name}",
        )
        if len(tokenized[split_name]) == 0:
            raise ValueError(
                f"El split {split_name} quedó vacío. Revisa el formato JSONL y max_seq_length."
            )
        lengths = [len(x) for x in tokenized[split_name]["input_ids"][: min(20, len(tokenized[split_name]))]]
        print(f"Split {split_name}: {len(tokenized[split_name])} ejemplos; longitud media inicial: {sum(lengths)/len(lengths):.1f} tokens")
    return tokenized


@dataclass
class CausalLMCollator:
    tokenizer: Any
    pad_to_multiple_of: int = 8
    label_pad_token_id: int = -100

    def __call__(self, features: list[dict[str, list[int]]]) -> dict[str, torch.Tensor]:
        labels = [feature["labels"] for feature in features]
        model_inputs = [
            {"input_ids": feature["input_ids"], "attention_mask": feature["attention_mask"]}
            for feature in features
        ]
        batch = self.tokenizer.pad(
            model_inputs,
            padding=True,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
        )
        max_len = batch["input_ids"].shape[1]
        padded_labels: list[list[int]] = []
        for label in labels:
            pad_len = max_len - len(label)
            if self.tokenizer.padding_side == "left":
                padded = [self.label_pad_token_id] * pad_len + label
            else:
                padded = label + [self.label_pad_token_id] * pad_len
            padded_labels.append(padded)
        batch["labels"] = torch.tensor(padded_labels, dtype=torch.long)
        return batch


def resolve_lora_targets(model: torch.nn.Module, spec: Any) -> list[str]:
    if isinstance(spec, list):
        return [str(x) for x in spec]
    spec = str(spec or "auto_slim")
    if spec == "auto_full":
        candidates = FULL_TARGETS
    elif spec == "auto_slim":
        candidates = SLIM_TARGETS
    else:
        return [x.strip() for x in spec.split(",") if x.strip()]

    present = {name.split(".")[-1] for name, _ in model.named_modules()}
    chosen = [name for name in candidates if name in present]
    if chosen:
        return chosen
    fallback = [name for name in COMMON_FALLBACK_TARGETS if name in present]
    if fallback:
        return fallback[:2]
    raise ValueError(
        "No pude resolver target_modules para LoRA. Pasa una lista explícita, por ejemplo: "
        "target_modules: ['q_proj', 'v_proj']"
    )


def load_tokenizer(cfg: dict[str, Any]) -> Any:
    model_cfg = cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(
        model_cfg["model_id"],
        use_fast=True,
        trust_remote_code=bool(model_cfg.get("trust_remote_code", False)),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.unk_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_model(cfg: dict[str, Any], compute_dtype: torch.dtype) -> torch.nn.Module:
    model_cfg = cfg["model"]
    quant_config = None
    if bool(model_cfg.get("use_4bit", True)):
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=str(model_cfg.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=bool(model_cfg.get("bnb_4bit_use_double_quant", True)),
        )

    kwargs: dict[str, Any] = {
        "trust_remote_code": bool(model_cfg.get("trust_remote_code", False)),
        "low_cpu_mem_usage": True,
    }
    if quant_config is not None:
        kwargs["quantization_config"] = quant_config
        kwargs["device_map"] = {"": 0}
    else:
        kwargs["dtype"] = compute_dtype
        kwargs["device_map"] = "auto"

    attn_impl = model_cfg.get("attn_implementation")
    if attn_impl and str(attn_impl).lower() != "auto":
        kwargs["attn_implementation"] = attn_impl

    model = AutoModelForCausalLM.from_pretrained(model_cfg["model_id"], **kwargs)
    model.config.use_cache = False
    if hasattr(model.config, "pretraining_tp"):
        model.config.pretraining_tp = 1

    grad_ckpt = bool(model_cfg.get("gradient_checkpointing", True))
    prep_sig = inspect.signature(prepare_model_for_kbit_training).parameters
    prep_kwargs: dict[str, Any] = {"use_gradient_checkpointing": grad_ckpt}
    if "gradient_checkpointing_kwargs" in prep_sig:
        prep_kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if quant_config is not None:
        model = prepare_model_for_kbit_training(model, **prep_kwargs)
    elif grad_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    target_modules = resolve_lora_targets(model, cfg["lora"].get("target_modules", "auto_slim"))
    print(f"LoRA target_modules: {target_modules}")
    lora_cfg = LoraConfig(
        r=int(cfg["lora"].get("r", 8)),
        lora_alpha=int(cfg["lora"].get("alpha", 16)),
        target_modules=target_modules,
        lora_dropout=float(cfg["lora"].get("dropout", 0.05)),
        bias=str(cfg["lora"].get("bias", "none")),
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()
    return model


def make_training_args(cfg: dict[str, Any], has_eval: bool, compute_dtype: torch.dtype) -> TrainingArguments:
    train_cfg = cfg["training"]
    flags = dtype_to_flags(compute_dtype)
    report_to = train_cfg.get("report_to", "none")
    if report_to in {None, "", "none", "None", "NONE"}:
        report_to = []

    kwargs: dict[str, Any] = {
        "output_dir": str(train_cfg["output_dir"]),
        "per_device_train_batch_size": int(train_cfg.get("micro_batch_size", 1)),
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(train_cfg.get("gradient_accumulation_steps", 8)),
        "learning_rate": float(train_cfg.get("learning_rate", 2e-4)),
        "max_steps": int(train_cfg.get("max_steps", 800)),
        "num_train_epochs": float(train_cfg.get("num_train_epochs", 1.0)),
        "warmup_ratio": float(train_cfg.get("warmup_ratio", 0.03)),
        "lr_scheduler_type": str(train_cfg.get("lr_scheduler_type", "cosine")),
        "logging_steps": int(train_cfg.get("logging_steps", 10)),
        "save_steps": int(train_cfg.get("save_steps", 100)),
        "eval_steps": int(train_cfg.get("eval_steps", 100)),
        "save_total_limit": int(train_cfg.get("save_total_limit", 3)),
        "dataloader_num_workers": int(train_cfg.get("dataloader_num_workers", 4)),
        "optim": str(train_cfg.get("optim", "paged_adamw_8bit")),
        "group_by_length": bool(train_cfg.get("group_by_length", True)),
        "report_to": report_to,
        "seed": int(train_cfg.get("seed", 42)),
        "bf16": flags["bf16"],
        "fp16": flags["fp16"],
        "tf32": tf32_supported(),
        "gradient_checkpointing": bool(cfg["model"].get("gradient_checkpointing", True)),
        "remove_unused_columns": False,
        "logging_strategy": "steps",
        "save_strategy": "steps",
        "max_grad_norm": 0.3,
        "weight_decay": 0.0,
    }

    params = inspect.signature(TrainingArguments).parameters
    strategy_key = "eval_strategy" if "eval_strategy" in params else "evaluation_strategy"
    kwargs[strategy_key] = "steps" if has_eval else "no"
    if "gradient_checkpointing_kwargs" in params:
        kwargs["gradient_checkpointing_kwargs"] = {"use_reentrant": False}

    # transformers 5 sustituyó `group_by_length` por `train_sampling_strategy`;
    # sin esta traducción el filtro de abajo lo descartaba en silencio y el
    # agrupado por longitud (que ahorra padding y VRAM) quedaba desactivado.
    if (
        "group_by_length" not in params
        and "train_sampling_strategy" in params
        and kwargs.pop("group_by_length", False)
    ):
        kwargs["train_sampling_strategy"] = "group_by_length"
    # `warmup_ratio` está obsoleto en la 5.x: `warmup_steps` acepta un float
    # < 1 como proporción. Si desaparece, se traduce en vez de perder el warmup.
    if "warmup_ratio" not in params and "warmup_steps" in params and "warmup_ratio" in kwargs:
        kwargs["warmup_steps"] = kwargs.pop("warmup_ratio")

    # Elimina argumentos no soportados por versiones futuras/anteriores, pero
    # avisa: un ajuste del YAML que no llega al Trainer no debe pasar inadvertido.
    dropped = sorted(k for k in kwargs if k not in params)
    if dropped:
        print(f"Aviso: TrainingArguments de esta versión de transformers no admite {dropped}; se ignoran.")
    kwargs = {k: v for k, v in kwargs.items() if k in params}
    return TrainingArguments(**kwargs)


def save_training_prompt(cfg: dict[str, Any], adapter_dir: str | Path) -> None:
    """Guarda junto al adaptador el system por defecto del entrenamiento (ver resolve_system_prompt)."""
    payload = {"default_system_prompt": cfg["data"].get("default_system_prompt")}
    (Path(adapter_dir) / TRAINING_PROMPT_FILE).write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")


def save_effective_config(cfg: dict[str, Any], output_dir: str) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "effective_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)


def main() -> None:
    args = parse_args()
    cfg = apply_cli_overrides(load_config(args.config), args)
    output_dir = str(cfg["training"]["output_dir"])
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    save_effective_config(cfg, output_dir)
    resume = resolve_resume(args.resume_from_checkpoint)
    check_resume_target(resume, output_dir)

    print_hardware_banner()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA no está disponible. Instala PyTorch con CUDA y revisa el driver NVIDIA.")

    if tf32_supported():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    set_seed(int(cfg["training"].get("seed", 42)))

    compute_dtype = choose_compute_dtype(str(cfg["model"].get("torch_dtype", "auto")))
    print(f"Compute dtype seleccionado: {compute_dtype}")
    print(f"Modelo base: {cfg['model']['model_id']}")
    print(f"Salida: {output_dir}")

    tokenizer = load_tokenizer(cfg)
    tokenized = prepare_datasets(tokenizer, cfg)
    train_dataset = tokenized["train"]
    eval_dataset = tokenized.get("validation")

    model = load_model(cfg, compute_dtype)
    collator = CausalLMCollator(tokenizer=tokenizer)
    training_args = make_training_args(cfg, has_eval=eval_dataset is not None, compute_dtype=compute_dtype)

    trainer_kwargs: dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": collator,
    }
    trainer_params = inspect.signature(Trainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    trainer.train(resume_from_checkpoint=resume)

    # Guarda adaptador PEFT y tokenizer. Es lo que debes versionar/compartir.
    adapter_dir = Path(output_dir) / "adapter"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(adapter_dir, safe_serialization=True)
    tokenizer.save_pretrained(adapter_dir)
    save_training_prompt(cfg, adapter_dir)
    trainer.save_state()
    print(f"\nEntrenamiento terminado. Adaptador guardado en: {adapter_dir}")


if __name__ == "__main__":
    main()
