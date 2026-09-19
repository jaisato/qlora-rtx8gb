from qlora_laptop.data import clean_messages


def test_null_content_is_not_a_training_target_named_none():
    assert clean_messages([{"role": "assistant", "content": None}]) == []


def test_text_parts_and_valid_roles_are_preserved():
    assert clean_messages([{"role": " USER ", "content": [
        {"type": "text", "text": "question"}, {"type": "image_url", "url": "ignored"}
    ]}, {"role": "assistant", "content": "answer"}]) == [
        {"role": "user", "content": "question"}, {"role": "assistant", "content": "answer"}
    ]
