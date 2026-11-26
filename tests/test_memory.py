"""Tests for conversation memory."""
from app.services.memory import (
    add_turn,
    build_history_prompt,
    clear_session,
    get_history,
)


def test_add_and_get():
    add_turn("sess1", "user", "Hello")
    add_turn("sess1", "assistant", "Hi there!")
    history = get_history("sess1")
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["content"] == "Hi there!"


def test_last_n():
    for i in range(10):
        add_turn("sess2", "user", f"msg {i}")
    history = get_history("sess2", last_n=3)
    assert len(history) == 3


def test_build_prompt_format():
    add_turn("sess3", "user", "What is RAG?")
    add_turn("sess3", "assistant", "RAG stands for Retrieval-Augmented Generation.")
    prompt = build_history_prompt("sess3")
    assert "User:" in prompt
    assert "Assistant:" in prompt


def test_clear_session():
    add_turn("sess4", "user", "test")
    clear_session("sess4")
    assert get_history("sess4") == []
