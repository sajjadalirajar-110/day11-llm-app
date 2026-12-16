"""OpenAI-compatible chat-completions client and safe error mapping."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    OpenAI,
)
from openai import AuthenticationError as OpenAIAuthenticationError
from openai import RateLimitError as OpenAIRateLimitError

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base class for expected LLM client failures."""


class MissingAPIKeyError(LLMError):
    """Raised when LLM_API_KEY is not configured."""


class LLMAuthenticationError(LLMError):
    """Raised when the provider rejects the configured credentials."""


class LLMRateLimitError(LLMError):
    """Raised when the provider rate-limits a request."""


class LLMTimeoutError(LLMError):
    """Raised when the provider request times out."""


class LLMAPIError(LLMError):
    """Raised for other provider API failures."""


class LLMTransientError(LLMError):
    """Raised for provider connection and server-side failures that may recover."""


class LLMConfigurationError(LLMError):
    """Raised when an LLM configuration value is invalid."""


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class LLMResult:
    content: str
    model: str
    usage: TokenUsage


class LLMClient:
    """Small wrapper around the official OpenAI-compatible Python SDK."""

    def __init__(self) -> None:
        load_dotenv()
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise MissingAPIKeyError(
                "LLM_API_KEY is required. Set it in your environment or .env file."
            )

        model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        base_url = os.getenv("LLM_BASE_URL") or None
        try:
            timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
        except ValueError as exc:
            raise LLMConfigurationError(
                "LLM_TIMEOUT_SECONDS must be a positive number."
            ) from exc
        if timeout <= 0:
            raise LLMConfigurationError(
                "LLM_TIMEOUT_SECONDS must be a positive number."
            )

        self._model = model
        self._client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
        )

    def complete(
        self,
        system_message: str,
        user_message: str,
        temperature: float = 0.2,
        response_format: dict[str, str] | None = None,
    ) -> LLMResult:
        """Send a chat-completions request and return its text and token usage."""
        request = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            "temperature": temperature,
        }
        if response_format is not None:
            request["response_format"] = response_format

        return self._send(request)

    def complete_messages(
        self,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float = 0.2,
    ) -> LLMResult:
        """Send a multi-message chat-completions request."""
        return self._send(
            {
                "model": self._model,
                "messages": [message.copy() for message in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )

    def _send(self, request: dict) -> LLMResult:
        try:
            response = self._client.chat.completions.create(**request)
        except OpenAIAuthenticationError as exc:
            raise LLMAuthenticationError(
                "The provider rejected the API credentials. Check LLM_API_KEY."
            ) from exc
        except OpenAIRateLimitError as exc:
            raise LLMRateLimitError(
                "The provider rate limit was reached. Try again later."
            ) from exc
        except APITimeoutError as exc:
            raise LLMTimeoutError(
                "The provider request timed out. Try again."
            ) from exc
        except APIConnectionError as exc:
            raise LLMTransientError(
                "Could not connect to the provider. Try again."
            ) from exc
        except APIStatusError as exc:
            if exc.status_code >= 500:
                raise LLMTransientError(
                    "The provider is temporarily unavailable. Try again."
                ) from exc
            raise LLMAPIError("The provider returned an API error.") from exc
        except APIError as exc:
            raise LLMAPIError("The provider returned an API error.") from exc

        message = response.choices[0].message
        if message.content is None:
            raise LLMAPIError("The provider returned an empty response.")

        response_usage = response.usage
        usage = TokenUsage(
            prompt_tokens=response_usage.prompt_tokens if response_usage else 0,
            completion_tokens=(
                response_usage.completion_tokens if response_usage else 0
            ),
            total_tokens=response_usage.total_tokens if response_usage else 0,
        )
        return LLMResult(
            content=message.content,
            model=response.model or self._model,
            usage=usage,
        )
