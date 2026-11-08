from __future__ import annotations

from collections.abc import Iterable
from typing import Any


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

