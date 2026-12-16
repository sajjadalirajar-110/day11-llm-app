"""Environment-backed configuration for chat limits and cost estimates."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _integer(name: str, default: int, minimum: int) -> int:
    value = os.getenv(name, str(default))
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if parsed < minimum:
        raise ValueError(f"{name} must be at least {minimum}.")
    return parsed


def _rate(name: str) -> float:
    value = os.getenv(name, "0.0")
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a non-negative number.") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be a non-negative number.")
    return parsed


@dataclass(frozen=True)
class ChatConfig:
    max_history_messages: int
    max_output_tokens: int
    max_input_chars: int
    max_retries: int
    retry_backoff_seconds: float
    input_cost_per_1k: float
    output_cost_per_1k: float

    @classmethod
    def from_env(cls) -> ChatConfig:
        backoff_value = os.getenv("CHAT_RETRY_BACKOFF_SECONDS", "0.1")
        try:
            backoff = float(backoff_value)
        except ValueError as exc:
            raise ValueError(
                "CHAT_RETRY_BACKOFF_SECONDS must be a non-negative number."
            ) from exc
        if backoff < 0:
            raise ValueError(
                "CHAT_RETRY_BACKOFF_SECONDS must be a non-negative number."
            )

        return cls(
            max_history_messages=_integer(
                "CHAT_MAX_HISTORY_MESSAGES", default=12, minimum=1
            ),
            max_output_tokens=_integer(
                "CHAT_MAX_OUTPUT_TOKENS", default=256, minimum=1
            ),
            max_input_chars=_integer("CHAT_MAX_INPUT_CHARS", default=4000, minimum=1),
            max_retries=_integer("CHAT_MAX_RETRIES", default=2, minimum=0),
            retry_backoff_seconds=backoff,
            input_cost_per_1k=_rate("LLM_INPUT_COST_PER_1K"),
            output_cost_per_1k=_rate("LLM_OUTPUT_COST_PER_1K"),
        )
