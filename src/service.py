"""Application service for extracting and validating task summaries."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Protocol

from pydantic import ValidationError

from src.llm_client import LLMClient, LLMResult, TokenUsage
from src.prompts import PROMPT_VERSION, SYSTEM_PROMPT, build_user_prompt
from src.schemas import TaskSummary

logger = logging.getLogger(__name__)
RESPONSE_FORMAT = {"type": "json_object"}


class LLMCompletionClient(Protocol):
    def complete(
        self,
        system_message: str,
        user_message: str,
        response_format: dict[str, str] | None = None,
    ) -> LLMResult: ...


class StructuredOutputError(Exception):
    """Raised when the LLM cannot provide a schema-valid JSON response."""


@dataclass(frozen=True)
class TaskSummaryResult:
    summary: TaskSummary
    model: str
    usage: TokenUsage


class TaskSummaryService:
    def __init__(self, client: LLMCompletionClient | None = None) -> None:
        self._client = client or LLMClient()

    def summarize(self, text: str) -> TaskSummaryResult:
        if not text.strip():
            raise ValueError("Input text must not be empty.")

        user_prompt = build_user_prompt(text)
        first_response = self._request(user_prompt)
        try:
            summary = self._parse(first_response.content)
            result = TaskSummaryResult(
                summary=summary,
                model=first_response.model,
                usage=first_response.usage,
            )
        except (json.JSONDecodeError, ValidationError) as first_error:
            repair_prompt = (
                f"{user_prompt}\n\n"
                "Your previous response did not meet the required JSON schema. "
                "Correct it and return only a valid JSON object. "
                f"Validation issue: {first_error}"
            )
            repair_response = self._request(repair_prompt)
            try:
                summary = self._parse(repair_response.content)
            except (json.JSONDecodeError, ValidationError) as repair_error:
                raise StructuredOutputError(
                    "The provider returned invalid structured output after one "
                    "repair attempt."
                ) from repair_error

            result = TaskSummaryResult(
                summary=summary,
                model=repair_response.model,
                usage=TokenUsage(
                    prompt_tokens=(
                        first_response.usage.prompt_tokens
                        + repair_response.usage.prompt_tokens
                    ),
                    completion_tokens=(
                        first_response.usage.completion_tokens
                        + repair_response.usage.completion_tokens
                    ),
                    total_tokens=(
                        first_response.usage.total_tokens
                        + repair_response.usage.total_tokens
                    ),
                ),
            )

        logger.info(
            "LLM usage: prompt_version=%s prompt_tokens=%d "
            "completion_tokens=%d total_tokens=%d",
            PROMPT_VERSION,
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            result.usage.total_tokens,
        )
        return result

    def _request(self, user_message: str):
        return self._client.complete(
            system_message=SYSTEM_PROMPT,
            user_message=user_message,
            response_format=RESPONSE_FORMAT,
        )

    @staticmethod
    def _parse(content: str) -> TaskSummary:
        return TaskSummary.model_validate(json.loads(content))
