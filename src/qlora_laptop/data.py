from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

DEFAULT_SYSTEM_PROMPT = "Eres un asistente útil, preciso y conciso."
# Junto al adaptador: el system por defecto con el que se entrenó, para que infer.py lo repita.
TRAINING_PROMPT_FILE = "training_prompt.json"


def resolve_system_prompt(cli_system: str | None, adapter_dir: str | Path) -> str | None:
    """System prompt para inferir: el de `--system` o, si no se pasa, el del entrenamiento.

    `--system` tenía por defecto un texto fijo, el `default_system_prompt` de los configs. Con
    otro valor en el YAML, o con `default_system_prompt: null` (lo que propone el README para
    entrenar sin system), la inferencia mandaba un system que el adaptador nunca vio. train.py
    guarda el valor usado en `TRAINING_PROMPT_FILE`; para adaptadores anteriores se lee el
    `effective_config.yaml` de su output_dir. Se recorta como al entrenar; vacío es sin system.
    """
    if cli_system is not None:
        return cli_system.strip() or None
    adapter = Path(adapter_dir)
    saved = adapter / TRAINING_PROMPT_FILE
    if saved.is_file():
        stored = json.loads(saved.read_text(encoding="utf-8"))
        if isinstance(stored, dict) and "default_system_prompt" in stored:
            return str(stored["default_system_prompt"] or "").strip() or None
    effective = adapter.parent / "effective_config.yaml"
    if effective.is_file():
        import yaml

        cfg = yaml.safe_load(effective.read_text(encoding="utf-8")) or {}
        data_cfg = cfg.get("data") if isinstance(cfg, dict) else None
        if isinstance(data_cfg, dict) and "default_system_prompt" in data_cfg:
            return str(data_cfg["default_system_prompt"] or "").strip() or None
    return DEFAULT_SYSTEM_PROMPT


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Registros de un JSONL tal cual, cada uno con sus propias claves.

    `load_dataset("json")` infería un único esquema con el primer bloque (~10 MB) del primer
    fichero y obligaba al resto a seguirlo: un registro posterior con una clave que ese bloque
    no tenía (un `system` opcional, el esquema `messages` en un JSONL de `prompt`/`response`) o
    un eval_file con otras claves que train_file abortaban la carga con
    `CastError: column names don't match`. Aquí no se impone esquema: cada registro se
    interpreta al tokenizar. Las líneas en blanco se ignoran y el BOM de UTF-8 que añaden
    algunos editores de Windows también.
    """
    records: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}, línea {lineno}: no es JSON válido ({exc.msg})") from exc
            if not isinstance(record, dict):
                raise TypeError(f"{path}, línea {lineno}: se esperaba un objeto JSON y hay {type(record).__name__}")
            records.append(record)
    return records


def clean_messages(messages: Iterable[dict[str, Any]]) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role", "user")).strip().lower()
        content = msg.get("content", "")
        if content is None:
            continue
        if isinstance(content, list):
            # Soporte mínimo para mensajes multimodales: conserva solo trozos de texto.
            text_parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "text":
                    text_parts.append(str(part.get("text", "")))
                elif isinstance(part, str):
                    text_parts.append(part)
            content = "\n".join(text_parts)
        content = str(content).strip()
        if role not in {"system", "user", "assistant"}:
            role = "user"
        if content:
            cleaned.append({"role": role, "content": content})
    return cleaned


def render_chat(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    """Texto del prompt tal y como lo ve el modelo, en entrenamiento y en inferencia.

    Vive aquí, sin dependencias pesadas, para que train.py e infer.py usen la
    misma función: si el formato de inferencia difiere del de entrenamiento, el
    adaptador recibe un prompt que nunca vio.
    """
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )

    # Fallback simple para modelos base sin chat_template.
    parts: list[str] = []
    for msg in messages:
        role = (msg.get("role") or "user").lower()
        content = (msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            parts.append(f"<<SYS>>\n{content}\n<</SYS>>\n")
        elif role == "assistant":
            parts.append(f"### Asistente:\n{content}\n")
        else:
            parts.append(f"### Usuario:\n{content}\n")
    if add_generation_prompt:
        parts.append("### Asistente:\n")
    return "\n".join(parts)


def encode_generation_prompt(tokenizer: Any, text: str) -> dict[str, list[int]]:
    """Tokens del prompt de inferencia, iguales al principio del ejemplo con el que se entrenó.

    Con plantilla de chat, la plantilla ya escribe sus tokens especiales (el BOS incluido) y no
    se añade ninguno. Sin plantilla, el tokenizador pone el BOS, y uno configurado con
    `add_eos_token=True` (algunos Llama) pone además un EOS al final del texto. En el
    entrenamiento ese EOS sólo cierra la respuesta (ver `tokenize_text_pair` en train.py); al
    generar quedaba detrás de "### Asistente:" y el modelo tenía que continuar a partir de un fin
    de secuencia que nunca vio en esa posición.
    """
    templated = bool(getattr(tokenizer, "chat_template", None))
    encoded = tokenizer(text, add_special_tokens=not templated)
    input_ids = list(encoded["input_ids"])
    attention_mask = list(encoded.get("attention_mask") or [1] * len(input_ids))
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if not templated and eos_id is not None and input_ids and input_ids[-1] == eos_id:
        input_ids, attention_mask = input_ids[:-1], attention_mask[:-1]
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def stop_token_ids(generation_config: Any, tokenizer: Any) -> list[int] | None:
    """Ids que terminan la generación: los de `generation_config` más el EOS del tokenizador.

    `generate(eos_token_id=tokenizer.eos_token_id)` **sustituye** la lista que trae el
    `generation_config.json` del modelo: Llama 3.x Instruct declara [128001, 128008,
    128009] (<|end_of_text|>, <|eom_id|>, <|eot_id|>) y Qwen2.5 Instruct [151645, 151643].
    Con solo el EOS del tokenizador, un modelo que cierra con otro de ellos seguía
    generando hasta `max_new_tokens`, y `skip_special_tokens` escondía el token de cierre
    en medio del texto sobrante.
    """
    configured = getattr(generation_config, "eos_token_id", None)
    candidates = [configured] if isinstance(configured, int) else list(configured or [])
    candidates.append(getattr(tokenizer, "eos_token_id", None))
    ids: list[int] = []
    for value in candidates:
        if isinstance(value, int) and not isinstance(value, bool) and value not in ids:
            ids.append(value)
    return ids or None


def _without_nulls(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_without_nulls(item) for item in value]
    return value


def record_fingerprint(record: dict[str, Any]) -> str:
    """Huella del registro completo (claves ordenadas): dos copias exactas dan la misma.

    Una clave a null cuenta como ausente, igual que al tokenizar (`record.get(...)`):
    `{"prompt": "a", "response": "b", "system": null}` es el mismo ejemplo que sin `system`.
    """
    canonical = json.dumps(_without_nulls(record), sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def grouped_split_indices(fingerprints: Sequence[str], test_size: float, seed: int) -> tuple[list[int], list[int]]:
    """Índices de train y de validación con las copias exactas de un registro juntas.

    `train_test_split` reparte filas: un JSONL con registros repetidos (exportaciones
    concatenadas, ejemplos duplicados a mano) dejaba copias a los dos lados y la
    `eval_loss` medía en parte ejemplos de entrenamiento. Aquí se reparten los
    registros distintos, barajados con `seed`; `test_size` es la fracción de ellos que
    va a validación.
    """
    # `train_test_split` rechazaba un float fuera de (0, 1); sin esta comprobación, un
    # `validation_split: 20` dejaba un solo registro para entrenar sin decir nada.
    if not 0 < test_size < 1:
        raise ValueError(f"validation_split={test_size} debe ser una fracción entre 0 y 1 (sin incluirlos)")
    distinct = sorted(set(fingerprints))
    if len(distinct) < 2:
        raise ValueError("validation_split necesita al menos dos registros distintos")
    random.Random(seed).shuffle(distinct)
    n_eval = min(max(1, round(test_size * len(distinct))), len(distinct) - 1)
    held_out = set(distinct[:n_eval])
    train_idx = [i for i, fp in enumerate(fingerprints) if fp not in held_out]
    eval_idx = [i for i, fp in enumerate(fingerprints) if fp in held_out]
    return train_idx, eval_idx


def indices_not_in(fingerprints: Sequence[str], excluded: Iterable[str]) -> list[int]:
    """Índices de los registros cuya huella no está en `excluded`."""
    excluded_set = set(excluded)
    return [i for i, fp in enumerate(fingerprints) if fp not in excluded_set]
