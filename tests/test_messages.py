from types import SimpleNamespace

import pytest

from qlora_laptop.data import (
    DEFAULT_SYSTEM_PROMPT,
    TRAINING_PROMPT_FILE,
    clean_messages,
    grouped_split_indices,
    indices_not_in,
    read_jsonl,
    record_fingerprint,
    render_chat,
    resolve_system_prompt,
    stop_token_ids,
)


def test_null_content_is_not_a_training_target_named_none():
    assert clean_messages([{"role": "assistant", "content": None}]) == []


def test_text_parts_and_valid_roles_are_preserved():
    assert clean_messages([{"role": " USER ", "content": [
        {"type": "text", "text": "question"}, {"type": "image_url", "url": "ignored"}
    ]}, {"role": "assistant", "content": "answer"}]) == [
        {"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}
    ]


class _PlainTokenizer:
    chat_template = None


def test_plain_text_prompt_is_a_prefix_of_the_training_example():
    # Inferencia y entrenamiento comparten render_chat: el prompt de inferencia
    # debe ser exactamente el prefijo enmascarado del ejemplo de entrenamiento.
    prompt = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hola"}]
    full = prompt + [{"role": "assistant", "content": "adios"}]
    prompt_text = render_chat(_PlainTokenizer(), prompt, add_generation_prompt=True)
    full_text = render_chat(_PlainTokenizer(), full, add_generation_prompt=False)
    assert full_text.startswith(prompt_text)
    assert full_text[len(prompt_text):] == "adios\n"


def test_plain_text_without_system_has_no_empty_sys_block():
    text = render_chat(_PlainTokenizer(), [{"role": "user", "content": "hola"}], add_generation_prompt=True)
    assert "<<SYS>>" not in text
    assert text == "### Usuario:\nhola\n\n### Asistente:\n"


def test_generation_stops_on_every_model_eos_and_the_tokenizer_one():
    llama = SimpleNamespace(eos_token_id=[128001, 128008, 128009])
    assert stop_token_ids(llama, SimpleNamespace(eos_token_id=128009)) == [128001, 128008, 128009]
    qwen = SimpleNamespace(eos_token_id=151645)
    assert stop_token_ids(qwen, SimpleNamespace(eos_token_id=151643)) == [151645, 151643]
    # Sin generation_config (o sin EOS en él) queda el del tokenizador, como antes.
    assert stop_token_ids(None, SimpleNamespace(eos_token_id=2)) == [2]
    assert stop_token_ids(SimpleNamespace(eos_token_id=None), SimpleNamespace(eos_token_id=None)) is None


def test_record_fingerprint_ignores_key_order():
    assert record_fingerprint({"prompt": "a", "response": "b"}) == record_fingerprint({"response": "b", "prompt": "a"})
    assert record_fingerprint({"prompt": "a", "response": "b"}) != record_fingerprint({"prompt": "a", "response": "c"})


def test_record_fingerprint_treats_a_null_key_as_missing():
    # Tokenizar con record.get(...) no distingue un null de una clave ausente: es el mismo ejemplo.
    assert record_fingerprint({"prompt": "a", "response": "b", "system": None}) == record_fingerprint(
        {"prompt": "a", "response": "b"}
    )
    with_null = {"messages": [{"role": "user", "content": "q", "name": None}]}
    assert record_fingerprint(with_null) == record_fingerprint({"messages": [{"role": "user", "content": "q"}]})
    assert record_fingerprint({"prompt": "a", "system": ""}) != record_fingerprint({"prompt": "a"})


def test_read_jsonl_keeps_each_record_with_its_own_keys(tmp_path):
    # load_dataset("json") imponía el esquema del primer bloque y abortaba con CastError
    # cuando un registro posterior (o el eval_file) traía otras claves.
    path = tmp_path / "train.jsonl"
    path.write_text(
        '\ufeff{"prompt": "a", "response": "b"}\n'
        "\n"
        '{"system": "s", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "r"}]}\n'
        '{"instruction": "i", "output": "o"}',
        encoding="utf-8",
    )
    assert read_jsonl(path) == [
        {"prompt": "a", "response": "b"},
        {"system": "s", "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "r"}]},
        {"instruction": "i", "output": "o"},
    ]


def test_read_jsonl_says_which_line_is_wrong(tmp_path):
    path = tmp_path / "train.jsonl"
    path.write_text('{"prompt": "a", "response": "b"}\n\n{"prompt": "c",\n', encoding="utf-8")
    with pytest.raises(ValueError, match="línea 3: no es JSON válido"):
        read_jsonl(path)
    path.write_text('["prompt", "response"]\n', encoding="utf-8")
    with pytest.raises(TypeError, match="línea 1: se esperaba un objeto JSON"):
        read_jsonl(path)


def test_grouped_split_keeps_exact_copies_on_one_side():
    prints = ["dup"] * 30 + [f"r{i}" for i in range(20)]
    for seed in range(10):
        train_idx, eval_idx = grouped_split_indices(prints, 0.2, seed)
        assert sorted(train_idx + eval_idx) == list(range(len(prints)))
        assert not {prints[i] for i in train_idx} & {prints[i] for i in eval_idx}
        assert len({prints[i] for i in eval_idx}) == round(0.2 * 21)
    assert grouped_split_indices(prints, 0.2, 3) == grouped_split_indices(prints, 0.2, 3)


def test_grouped_split_needs_two_distinct_records():
    with pytest.raises(ValueError, match="dos registros distintos"):
        grouped_split_indices(["dup"] * 5, 0.2, 0)


def test_grouped_split_rejects_a_fraction_outside_zero_and_one():
    # `train_test_split` rechazaba un float fuera de (0, 1). Un `validation_split: 20`
    # escrito por "20 %" no puede dejar un solo registro para entrenar sin decir nada.
    prints = [f"r{i}" for i in range(20)]
    for bad in (1.0, 20.0, 0.0, -0.1, float("nan")):
        with pytest.raises(ValueError, match="entre 0 y 1"):
            grouped_split_indices(prints, bad, 0)


def test_indices_not_in_drops_records_present_in_train():
    assert indices_not_in(["a", "b", "c", "b"], {"b"}) == [0, 2]


def test_inference_system_prompt_is_the_one_used_in_training(tmp_path):
    out = tmp_path / "out"
    adapter = out / "adapter"
    adapter.mkdir(parents=True)
    # Adaptador sin nada guardado ni effective_config.yaml: el texto por defecto de siempre.
    assert resolve_system_prompt(None, adapter) == DEFAULT_SYSTEM_PROMPT
    # Adaptador anterior a training_prompt.json: el effective_config.yaml de su output_dir.
    (out / "effective_config.yaml").write_text("data:\n  default_system_prompt: null\n", encoding="utf-8")
    assert resolve_system_prompt(None, adapter) is None
    (out / "effective_config.yaml").write_text("data:\n  default_system_prompt: |\n    Sé breve.\n", encoding="utf-8")
    assert resolve_system_prompt(None, adapter) == "Sé breve."
    # Lo que train.py guarda junto al adaptador manda sobre el effective_config.yaml.
    (adapter / TRAINING_PROMPT_FILE).write_text('{"default_system_prompt": null}', encoding="utf-8")
    assert resolve_system_prompt(None, adapter) is None
    (adapter / TRAINING_PROMPT_FILE).write_text('{"default_system_prompt": " Responde en inglés. "}', encoding="utf-8")
    assert resolve_system_prompt(None, adapter) == "Responde en inglés."
    # --system explícito gana siempre; "" es sin system.
    assert resolve_system_prompt("Otro.", adapter) == "Otro."
    assert resolve_system_prompt("", adapter) is None
