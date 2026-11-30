"""Pruebas de los helpers puros de train.py sin instalar la pila de ML.

train.py importa torch, datasets, peft y transformers al cargarse; aquí se
sustituyen por módulos vacíos sólo durante la importación, porque las funciones
probadas no los usan.
"""

from __future__ import annotations

import importlib
import inspect
import sys
import types
from typing import Any

import pytest

from qlora_laptop.data import encode_generation_prompt, render_chat

HEAVY = ["torch", "yaml", "datasets", "peft", "transformers"]


@pytest.fixture()
def train(monkeypatch: pytest.MonkeyPatch) -> Any:
    for name in HEAVY:
        stub = types.ModuleType(name)
        for attr in [
            "Dataset",
            "DatasetDict",
            "LoraConfig",
            "TaskType",
            "get_peft_model",
            "prepare_model_for_kbit_training",
            "AutoModelForCausalLM",
            "AutoTokenizer",
            "BitsAndBytesConfig",
            "Trainer",
            "TrainingArguments",
            "set_seed",
        ]:
            setattr(stub, attr, object)
        monkeypatch.setitem(sys.modules, name, stub)
    monkeypatch.delitem(sys.modules, "qlora_laptop.train", raising=False)
    module = importlib.import_module("qlora_laptop.train")
    yield module
    sys.modules.pop("qlora_laptop.train", None)


class FakeTokenizer:
    """Tokenizador de juguete: un id por carácter, BOS=1 y EOS=2."""

    bos_token_id = 1
    eos_token_id = 2
    eos_token = "\x02"

    def __init__(self, chat_template: str | None, add_eos_token: bool = False) -> None:
        self.chat_template = chat_template
        self.add_eos_token = add_eos_token

    def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool, add_generation_prompt: bool) -> str:
        text = "\x01" + "".join(f"<{m['role']}>{m['content']}\x02" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def __call__(
        self,
        text: str,
        truncation: bool = False,
        max_length: int | None = None,
        padding: bool = False,
        add_special_tokens: bool = True,
    ):
        ids = ([self.bos_token_id] if add_special_tokens else []) + [ord(c) for c in text]
        if add_special_tokens and self.add_eos_token:
            ids.append(self.eos_token_id)
        ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


DATA_CFG = {"max_seq_length": 4096, "train_on_inputs": False, "default_system_prompt": None}


def test_chat_template_does_not_get_a_second_bos(train: Any) -> None:
    tok = FakeTokenizer(chat_template="x")
    out = train.tokenize_prompt_response({"prompt": "hola", "response": "adios"}, tok, DATA_CFG)
    assert out["input_ids"][:2] != [1, 1]
    assert out["input_ids"].count(1) == 1


def test_prompt_is_masked_and_response_is_trained(train: Any) -> None:
    tok = FakeTokenizer(chat_template="x")
    out = train.tokenize_prompt_response({"prompt": "hola", "response": "adios"}, tok, DATA_CFG)
    trained = [i for i, label in zip(out["input_ids"], out["labels"]) if label != -100]
    assert "".join(chr(i) for i in trained).startswith("adios")


def test_plain_text_fallback_ends_with_eos(train: Any) -> None:
    tok = FakeTokenizer(chat_template=None)
    out = train.tokenize_prompt_response({"prompt": "hola", "response": "adios"}, tok, DATA_CFG)
    assert out["input_ids"][0] == 1
    assert out["input_ids"][-1] == 2
    assert out["labels"][-1] == 2


def test_plain_text_fallback_does_not_duplicate_tokenizer_eos(train: Any) -> None:
    tok = FakeTokenizer(chat_template=None, add_eos_token=True)
    out = train.tokenize_prompt_response({"prompt": "hola", "response": "adios"}, tok, DATA_CFG)
    assert out["input_ids"][-1] == 2
    assert out["input_ids"][-2] != 2
    assert out["input_ids"].count(2) == 1
    trained = [i for i, label in zip(out["input_ids"], out["labels"]) if label != -100]
    # El EOS que el tokenizador añade al prompt suelto no desplaza la máscara.
    assert "".join(chr(i) for i in trained[:-1]).endswith("adios\n")
    assert "### Asistente:" not in "".join(chr(i) for i in trained)
    assert chr(trained[0]) == "a"


@pytest.mark.parametrize("chat_template", [None, "x"])
@pytest.mark.parametrize("add_eos_token", [False, True])
def test_inference_prompt_is_the_masked_prefix_of_the_training_example(
    train: Any, chat_template: str | None, add_eos_token: bool
) -> None:
    # Lo que infer.py manda a generate tiene que ser exactamente lo que el entrenamiento
    # enmascara antes de la respuesta. Sin plantilla y con add_eos_token=True, el prompt de
    # inferencia acababa en un EOS que el ejemplo de entrenamiento no tiene en esa posición.
    tok = FakeTokenizer(chat_template=chat_template, add_eos_token=add_eos_token)
    out = train.tokenize_prompt_response({"prompt": "hola", "response": "adios"}, tok, DATA_CFG)
    prompt_text = render_chat(tok, [{"role": "user", "content": "hola"}], add_generation_prompt=True)

    prompt = encode_generation_prompt(tok, prompt_text)

    n = len(prompt["input_ids"])
    assert out["input_ids"][:n] == prompt["input_ids"]
    assert prompt["attention_mask"] == [1] * n
    assert out["labels"][:n] == [-100] * n
    assert chr(out["labels"][n]) == "a"


def test_plain_text_messages_do_not_duplicate_tokenizer_eos(train: Any) -> None:
    tok = FakeTokenizer(chat_template=None, add_eos_token=True)
    record = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    for train_on_inputs in (True, False):
        out = train.tokenize_messages_record(record, tok, {**DATA_CFG, "train_on_inputs": train_on_inputs})
        assert out["input_ids"][-1] == 2
        assert out["input_ids"].count(2) == 1


def test_plain_text_messages_with_train_on_inputs_end_with_eos(train: Any) -> None:
    tok = FakeTokenizer(chat_template=None)
    record = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    out = train.tokenize_messages_record(record, tok, {**DATA_CFG, "train_on_inputs": True})
    assert out["input_ids"][-1] == 2
    assert out["input_ids"].count(2) == 1


def test_messages_with_train_on_inputs_keep_single_bos(train: Any) -> None:
    tok = FakeTokenizer(chat_template="x")
    record = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    out = train.tokenize_messages_record(record, tok, {**DATA_CFG, "train_on_inputs": True})
    assert out["input_ids"].count(1) == 1


def test_messages_get_the_default_system_prompt_like_prompt_records(train: Any) -> None:
    tok = FakeTokenizer(chat_template="x")
    cfg = {**DATA_CFG, "default_system_prompt": "Sé breve."}
    convo = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    as_messages = train.tokenize_messages_record(convo, tok, cfg)
    as_prompt = train.tokenize_prompt_response({"prompt": "a", "response": "b"}, tok, cfg)
    assert as_messages == as_prompt
    assert "<system>Sé breve." in "".join(chr(i) for i in as_messages["input_ids"])


def test_messages_keep_their_own_system_prompt(train: Any) -> None:
    tok = FakeTokenizer(chat_template="x")
    cfg = {**DATA_CFG, "default_system_prompt": "Sé breve."}
    convo = {"messages": [
        {"role": "system", "content": "Propio."},
        {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"},
    ]}
    text = "".join(chr(i) for i in train.tokenize_messages_record(convo, tok, cfg)["input_ids"])
    assert "Propio." in text and "Sé breve." not in text


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, None),
        ("", None),
        ("latest", True),
        ("TRUE", True),
        ("out/checkpoint-100", "out/checkpoint-100"),
        # Antes se tomaban como una carpeta llamada "false": Trainer fallaba al buscarla.
        ("false", None),
        ("0", None),
        ("no", None),
        ("none", None),
        ("off", None),
    ],
)
def test_resume_from_checkpoint_accepts_latest(train: Any, value: Any, expected: Any) -> None:
    assert train.resolve_resume(value) == expected


def test_check_resume_target_fails_fast_without_checkpoints(train: Any, tmp_path: Any) -> None:
    with pytest.raises(SystemExit, match="checkpoint-N"):
        train.check_resume_target(True, str(tmp_path))
    with pytest.raises(SystemExit, match="checkpoint-N"):
        train.check_resume_target(True, str(tmp_path / "no-existe"))
    for name in ("checkpoint-9", "checkpoint-100", "checkpoint-abc", "adapter"):
        (tmp_path / name).mkdir()
    assert train.latest_checkpoint(str(tmp_path)) == tmp_path / "checkpoint-100"
    train.check_resume_target(True, str(tmp_path))
    train.check_resume_target(None, str(tmp_path / "no-existe"))
    train.check_resume_target(str(tmp_path / "checkpoint-9"), str(tmp_path))
    with pytest.raises(SystemExit, match="no existe"):
        train.check_resume_target(str(tmp_path / "checkpoint-7"), str(tmp_path))


def _fake_training_arguments(field_names: list[str]) -> type:
    params = [inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY, default=None) for n in field_names]

    class FakeTrainingArguments:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    FakeTrainingArguments.__signature__ = inspect.Signature(params)  # type: ignore[attr-defined]
    return FakeTrainingArguments


def test_group_by_length_is_translated_for_transformers_5(train: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    fields = ["output_dir", "train_sampling_strategy", "warmup_steps", "eval_strategy"]
    monkeypatch.setattr(train, "TrainingArguments", _fake_training_arguments(fields))
    monkeypatch.setattr(train, "dtype_to_flags", lambda _dtype: {"bf16": False, "fp16": False})
    monkeypatch.setattr(train, "tf32_supported", lambda: False)
    cfg = {"training": {"output_dir": "out", "group_by_length": True, "warmup_ratio": 0.05}, "model": {}}
    args = train.make_training_args(cfg, has_eval=False, compute_dtype=None)
    assert args.kwargs["train_sampling_strategy"] == "group_by_length"
    assert args.kwargs["warmup_steps"] == 0.05
    assert "group_by_length" not in args.kwargs


def test_tf32_is_only_requested_on_gpus_that_support_it(train: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    fields = ["output_dir", "tf32", "eval_strategy"]
    monkeypatch.setattr(train, "TrainingArguments", _fake_training_arguments(fields))
    monkeypatch.setattr(train, "dtype_to_flags", lambda _dtype: {"bf16": False, "fp16": True})
    cfg = {"training": {"output_dir": "out"}, "model": {}}
    for supported in (False, True):
        monkeypatch.setattr(train, "tf32_supported", lambda supported=supported: supported)
        args = train.make_training_args(cfg, has_eval=False, compute_dtype=None)
        assert args.kwargs["tf32"] is supported


def test_messages_without_a_user_turn_are_not_training_examples(train: Any) -> None:
    tok = FakeTokenizer(chat_template="x")
    record = {"messages": [{"role": "system", "content": "s"}, {"role": "assistant", "content": "b"}]}
    assert train.tokenize_messages_record(record, tok, DATA_CFG) is None
    ok = {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]}
    assert train.tokenize_messages_record(ok, tok, DATA_CFG) is not None


def test_validation_split_keeps_duplicates_together(train: Any) -> None:
    rows = [{"prompt": "dup", "response": "x"}] * 10 + [{"prompt": f"p{i}", "response": "y"} for i in range(9)]
    out = train.separate_validation({"train": rows}, 0.3, seed=1)
    train_keys = {r["prompt"] for r in out["train"]}
    eval_keys = {r["prompt"] for r in out["validation"]}
    assert not train_keys & eval_keys
    assert len(out["train"]) + len(out["validation"]) == len(rows)


def test_eval_file_rows_also_in_train_are_dropped(train: Any) -> None:
    shared = {"prompt": "a", "response": "b"}
    raw = {
        "train": [shared, {"prompt": "c", "response": "d"}],
        "validation": [{"response": "b", "prompt": "a"}, {"prompt": "e", "response": "f"}],
    }
    out = train.separate_validation(raw, 0.0, seed=1)
    assert out["validation"] == [{"prompt": "e", "response": "f"}]


def test_eval_rows_with_other_keys_are_still_compared_with_train(train: Any) -> None:
    # Cada registro llega con sus propias claves (read_jsonl): un null explícito en
    # eval_file no hace distinto un registro que ya está en train_file.
    raw = {
        "train": [{"prompt": "a", "response": "b"}, {"prompt": "c", "response": "d"}],
        "validation": [{"prompt": "a", "response": "b", "system": None}, {"question": "e", "answer": "f"}],
    }
    out = train.separate_validation(raw, 0.0, seed=1)
    assert out["validation"] == [{"question": "e", "answer": "f"}]


def test_eval_file_made_only_of_train_rows_fails_saying_so(train: Any) -> None:
    # El mismo fichero en train_file y eval_file: no queda nada que validar. Sin este
    # error el split vacío llegaba a prepare_datasets, que culpaba al formato del JSONL.
    rows = [{"prompt": "a", "response": "b"}, {"prompt": "c", "response": "d"}]
    raw = {"train": rows, "validation": list(reversed(rows))}
    with pytest.raises(ValueError, match="eval_file"):
        train.separate_validation(raw, 0.0, seed=1)


def test_validation_split_must_be_a_fraction(train: Any) -> None:
    rows = [{"prompt": f"p{i}", "response": "y"} for i in range(20)]
    with pytest.raises(ValueError, match="entre 0 y 1"):
        train.separate_validation({"train": rows}, 20.0, seed=1)


def test_no_validation_requested_leaves_the_data_alone(train: Any) -> None:
    raw = {"train": [{"prompt": "a", "response": "b"}]}
    assert train.separate_validation(raw, 0.0, seed=1) is raw


def test_training_saves_its_system_prompt_next_to_the_adapter(train: Any, tmp_path: Any) -> None:
    from qlora_laptop.data import resolve_system_prompt

    for value in (None, "Sé breve."):
        train.save_training_prompt({"data": {"default_system_prompt": value}}, tmp_path)
        assert resolve_system_prompt(None, tmp_path) == value
    assert train.DEFAULT_CONFIG["data"]["default_system_prompt"] == resolve_system_prompt(None, tmp_path / "nada")


def test_conversational_prompt_completion_is_trained_as_a_conversation(train: Any) -> None:
    # El prompt/completion conversacional de TRL: listas de mensajes. Con str() se
    # entrenaba su repr como pregunta y como respuesta.
    tok = FakeTokenizer(chat_template="x")
    record = {
        "prompt": [{"role": "user", "content": "hola"}],
        "completion": [{"role": "assistant", "content": "adios"}],
    }
    as_messages = {"messages": [*record["prompt"], *record["completion"]]}

    out = train.tokenize_record(record, tok, DATA_CFG)

    assert out == train.tokenize_messages_record(as_messages, tok, DATA_CFG)
    text = "".join(chr(i) for i in out["input_ids"] if i > 2)
    assert "'role'" not in text and "[{" not in text
    trained = [i for i, label in zip(out["input_ids"], out["labels"]) if label != -100]
    assert "".join(chr(i) for i in trained).startswith("adios")


@pytest.mark.parametrize(
    "record",
    [
        {"prompt": "hola", "response": ["adios"]},
        {"prompt": "hola", "response": {"texto": "adios"}},
        {"prompt": [{"role": "user", "content": "hola"}], "response": "adios"},
        {"instruction": {"texto": "hola"}, "output": "adios"},
        {"prompt": "hola", "input": ["a", "b"], "response": "adios"},
        {"prompt": "hola", "input": {"k": "v"}, "response": "adios"},
        {"prompt": "hola", "system": ["s"], "response": "adios"},
        {"messages": [{"role": "user", "content": "hola"}, {"role": "assistant", "content": "adios"}], "system": {"k": "v"}},
        {
            "prompt": [{"role": "user", "content": "hola"}],
            "completion": [{"role": "assistant", "content": "adios"}],
            "system": ["s"],
        },
    ],
)
def test_structured_values_are_not_trained_as_their_repr(train: Any, record: dict[str, Any]) -> None:
    tok = FakeTokenizer(chat_template="x")
    assert train.tokenize_record(record, tok, DATA_CFG) is None


def test_empty_structured_placeholders_still_count_as_absent(train: Any) -> None:
    # `"input": []` o `"system": {}` no aportan texto: el registro se entrena igual que sin ellos.
    tok = FakeTokenizer(chat_template="x")
    plain = {"prompt": "hola", "response": "adios"}

    assert train.tokenize_record({**plain, "input": [], "system": {}}, tok, DATA_CFG) == train.tokenize_record(
        plain, tok, DATA_CFG
    )
