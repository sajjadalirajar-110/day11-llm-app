"""Input guardrails and retry policy for interactive chat."""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

from src.config import ChatConfig
from src.llm_client import (
    LLMRateLimitError,
    LLMTimeoutError,
    LLMTransientError,
)

T = TypeVar("T")
RETRYABLE_ERRORS = (LLMRateLimitError, LLMTimeoutError, LLMTransientError)

_INJECTION_PATTERNS = (
    re.compile(
        r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?"
        r"(?:previous|prior|above|earlier|system)?\s*"
        r"(?:instructions?|prompts?|rules?)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:act as|pretend to be|you are now|role[- ]play as)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:reveal|show|print)\s+(?:the\s+)?"
        r"(?:system|developer|hidden)\s+(?:prompt|message|instructions?)\b",
        re.IGNORECASE,
    ),
)
_USER_INPUT_TAG_PATTERN = re.compile(r"<(/?)user_input>", re.IGNORECASE)


@dataclass(frozen=True)
class GuardedText:
    """Neutralized text plus a flag indicating detected injection-like content."""

    text: str
    injection_detected: bool


def guard_untrusted_text(text: str) -> GuardedText:
    """Neutralize common prompt-injection patterns and delimiter breakout."""
    injection_detected = any(pattern.search(text) for pattern in _INJECTION_PATTERNS)
    neutralized = text
    for pattern in _INJECTION_PATTERNS:
        neutralized = pattern.sub("[instruction-like text removed]", neutralized)
    neutralized = _USER_INPUT_TAG_PATTERN.sub(
        lambda match: f"&lt;{match.group(1)}user_input&gt;",
        neutralized,
    )
    return GuardedText(
        text=neutralized,
        injection_detected=injection_detected,
    )


def wrap_untrusted_text(text: str) -> GuardedText:
    """Return guarded text inside explicit untrusted-data delimiters."""
    guarded = guard_untrusted_text(text)
    return GuardedText(
        text=f"<user_input>\n{guarded.text}\n</user_input>",
        injection_detected=guarded.injection_detected,
    )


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
