from types import SimpleNamespace
from unittest.mock import Mock, call, patch

import pytest

from src.chat_session import ChatSession
from src.config import ChatConfig
from src.guardrails import validate_chat_input
from src.llm_client import (
    LLMRateLimitError,
    LLMTransientError,
    TokenUsage,
)


def chat_config(**overrides):
    values = {
        "max_history_messages": 12,
        "max_output_tokens": 64,
        "max_input_chars": 50,
        "max_retries": 2,
        "retry_backoff_seconds": 0.01,
        "input_cost_per_1k": 2.0,
        "output_cost_per_1k": 4.0,
    }
    values.update(overrides)
    return ChatConfig(**values)


def result(reply="answer", prompt=100, completion=50):
    return SimpleNamespace(
        content=reply,
        model="test-model",
        usage=TokenUsage(prompt, completion, prompt + completion),
    )


def test_sends_prior_turns_in_order():
    client = Mock()
    client.complete_messages.side_effect = [result("first"), result("second")]
    session = ChatSession(client=client, config=chat_config())

    session.send("first question")
    session.send("second question")

    sent = client.complete_messages.call_args_list[1].args[0]
    assert sent == [
        {
            "role": "system",
            "content": "You are a helpful, clear, and concise assistant.",
        },
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "second question"},
    ]
    assert client.complete_messages.call_args_list[1].kwargs["max_tokens"] == 64


def test_history_trimming_keeps_system_and_recent_messages():
    client = Mock()
    client.complete_messages.side_effect = [
        result("one"),
        result("two"),
        result("three"),
    ]
    session = ChatSession(client=client, config=chat_config(max_history_messages=2))

    session.send("question one")
    session.send("question two")
    session.send("question three")

    sent = client.complete_messages.call_args_list[2].args[0]
    assert sent == [
        {
            "role": "system",
            "content": "You are a helpful, clear, and concise assistant.",
        },
        {"role": "assistant", "content": "two"},
        {"role": "user", "content": "question three"},
    ]
    assert session.history == [
        {
            "role": "system",
            "content": "You are a helpful, clear, and concise assistant.",
        },
        {"role": "user", "content": "question three"},
        {"role": "assistant", "content": "three"},
    ]


def test_cumulative_usage_and_cost():
    client = Mock()
    client.complete_messages.side_effect = [
        result(prompt=100, completion=50),
        result(prompt=200, completion=25),
    ]
    session = ChatSession(client=client, config=chat_config())

    first = session.send("first")
    second = session.send("second")

    assert first.estimated_cost == pytest.approx(0.4)
    assert second.cumulative_usage == TokenUsage(300, 75, 375)
    assert second.estimated_cost == pytest.approx(0.9)


@pytest.mark.parametrize(
    ("text", "max_chars", "message"),
    [
        (" \n ", 10, "must not be empty"),
        ("12345", 4, "4 characters or fewer"),
    ],
)
def test_chat_input_validation(text, max_chars, message):
    with pytest.raises(ValueError, match=message):
        validate_chat_input(text, max_chars)


def test_retries_rate_limit_then_transient_error_then_success():
    client = Mock()
    client.complete_messages.side_effect = [
        LLMRateLimitError("rate limited"),
        LLMTransientError("temporarily unavailable"),
        result(),
    ]
    session = ChatSession(client=client, config=chat_config())

    with patch("src.guardrails.time.sleep") as sleep:
        response = session.send("hello")

    assert response.reply == "answer"
    assert client.complete_messages.call_count == 3
    assert sleep.call_args_list == [call(0.01), call(0.02)]


def test_retry_failure_after_configured_retries_does_not_store_failed_turn():
    client = Mock()
    client.complete_messages.side_effect = LLMRateLimitError("rate limited")
    session = ChatSession(client=client, config=chat_config())

    with patch("src.guardrails.time.sleep"):
        with pytest.raises(LLMRateLimitError):
            session.send("hello")

    assert client.complete_messages.call_count == 3
    assert len(session.history) == 1
