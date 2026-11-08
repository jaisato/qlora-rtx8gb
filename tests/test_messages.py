from types import SimpleNamespace

from qlora_laptop.data import clean_messages, render_chat, stop_token_ids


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

