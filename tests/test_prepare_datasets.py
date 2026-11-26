"""prepare_datasets con la librería `datasets` real.

El resto de pruebas sustituye la pila de ML por dobles; esta necesita datasets, torch,
transformers y peft instalados (el CI los instala) y se salta si falta alguno.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

for _name in ("datasets", "torch", "transformers", "peft", "yaml"):
    pytest.importorskip(_name)

from qlora_laptop import train


class CharTokenizer:
    """Un id por carácter, BOS=1, EOS=2 y sin plantilla de chat."""

    bos_token_id = 1
    eos_token_id = 2
    chat_template = None

    def __call__(self, text: str, truncation: bool = False, max_length: int | None = None, **_: Any) -> dict[str, list[int]]:
        ids = [self.bos_token_id] + [ord(c) for c in text]
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def test_eval_file_with_keys_that_train_file_lacks_loads(tmp_path: Path) -> None:
    # Con load_dataset("json") esto abortaba: el eval_file se forzaba al esquema de train_file
    # ({prompt, response}) y fallaba con CastError: column names don't match.
    train_rows = [{"prompt": f"p{i}", "response": f"r{i}"} for i in range(4)]
    eval_rows = [
        {"system": "s", "question": "q", "answer": "a"},
        {"messages": [{"role": "user", "content": "u"}, {"role": "assistant", "content": "v", "name": "bot"}]},
        {"prompt": "p0", "response": "r0", "system": None},  # copia de train: se quita
    ]
    cfg = {
        "data": {
            "train_file": _write_jsonl(tmp_path / "train.jsonl", train_rows),
            "eval_file": _write_jsonl(tmp_path / "eval.jsonl", eval_rows),
            "validation_split": 0.0,
            "max_seq_length": 512,
            "preprocessing_num_proc": 1,
            "train_on_inputs": False,
            "default_system_prompt": None,
        },
        "training": {"seed": 42},
    }

    tokenized = train.prepare_datasets(CharTokenizer(), cfg)

    assert len(tokenized["train"]) == 4
    assert len(tokenized["validation"]) == 2
    texts = ["".join(chr(i) for i in ids if i > 2) for ids in tokenized["validation"]["input_ids"]]
    assert "q" in texts[0] and "s" in texts[0]
    assert "### Asistente:\nv" in texts[1]
