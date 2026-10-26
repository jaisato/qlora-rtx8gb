from qlora_laptop.data import clean_messages, render_chat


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
