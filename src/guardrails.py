"""Input validation and retry policy for interactive chat."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import TypeVar

from src.config import ChatConfig
from src.llm_client import (
    LLMRateLimitError,
    LLMTimeoutError,
    LLMTransientError,
)

T = TypeVar("T")
RETRYABLE_ERRORS = (LLMRateLimitError, LLMTimeoutError, LLMTransientError)


def validate_chat_input(text: str, max_chars: int) -> str:
    """Reject blank and over-limit user messages, returning the original text."""
    if not text.strip():
        raise ValueError("Chat input must not be empty.")
    if len(text) > max_chars:
        raise ValueError(f"Chat input must be {max_chars} characters or fewer.")
    return text


def with_retries(operation: Callable[[], T], config: ChatConfig) -> T:
    """Retry rate-limit and transient failures with bounded exponential delay."""
    for attempt in range(config.max_retries + 1):
        try:
            return operation()
        except RETRYABLE_ERRORS:
            if attempt >= config.max_retries:
                raise
            time.sleep(config.retry_backoff_seconds * (2**attempt))
    raise RuntimeError("Retry loop exited unexpectedly.")
