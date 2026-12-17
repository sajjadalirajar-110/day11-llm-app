"""Orchestration for schema-validated structured generation."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from src.llm_client import LLMClient, LLMResult, TokenUsage
from src.prompts import (
    STUDY_PLAN_PROMPT,
    TASK_SUMMARY_PROMPT,
    StructuredPrompt,
)
from src.schemas import StudyPlan, TaskSummary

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


TModel = TypeVar("TModel", bound=BaseModel)


@dataclass(frozen=True)
class StructuredOutputResult(Generic[TModel]):
    value: TModel
    model: str
    usage: TokenUsage


@dataclass(frozen=True)
class TaskSummaryResult:
    summary: TaskSummary
    model: str
    usage: TokenUsage


@dataclass(frozen=True)
class StudyPlanResult:
    plan: StudyPlan
    model: str
    usage: TokenUsage


class StructuredOutputService:
    """Parse, validate, and repair one structured LLM response."""

    def __init__(self, client: LLMCompletionClient | None = None) -> None:
        self._client = client or LLMClient()

    def extract(
        self,
        text: str,
        model_type: type[TModel],
        prompt: StructuredPrompt,
    ) -> StructuredOutputResult[TModel]:
        if not text.strip():
            raise ValueError("Input text must not be empty.")

        user_prompt = prompt.build_user_prompt(text)
        first_response = self._request(user_prompt, prompt.system_prompt)
        try:
            value = self._parse(first_response.content, model_type)
            result = StructuredOutputResult(
                value=value,
                model=first_response.model,
                usage=first_response.usage,
            )
        except (json.JSONDecodeError, ValidationError) as first_error:
            feedback = self._validation_feedback(first_error)
            repair_prompt = (
                f"{user_prompt}\n\n"
                "Your previous response did not meet the required JSON schema. "
                "Correct it and return only a valid JSON object. "
                f"Validation issue: {feedback}"
            )
            repair_response = self._request(repair_prompt, prompt.system_prompt)
            try:
                value = self._parse(repair_response.content, model_type)
            except (json.JSONDecodeError, ValidationError) as repair_error:
                repair_feedback = self._validation_feedback(repair_error)
                raise StructuredOutputError(
                    "The provider returned invalid structured output after one "
                    f"repair attempt. Validation issue: {repair_feedback}"
                ) from repair_error

            result = StructuredOutputResult(
                value=value,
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
            prompt.version,
            result.usage.prompt_tokens,
            result.usage.completion_tokens,
            result.usage.total_tokens,
        )
        return result

    def _request(self, user_message: str, system_message: str) -> LLMResult:
        return self._client.complete(
            system_message=system_message,
            user_message=user_message,
            response_format=RESPONSE_FORMAT,
        )

    @staticmethod
    def _parse(content: str, model_type: type[TModel]) -> TModel:
        return model_type.model_validate(json.loads(content))

    @staticmethod
    def _validation_feedback(error: json.JSONDecodeError | ValidationError) -> str:
        if isinstance(error, json.JSONDecodeError):
            return (
                f"Invalid JSON at line {error.lineno}, column {error.colno}: "
                f"{error.msg}"
            )

        details = error.errors(
            include_url=False,
            include_context=False,
            include_input=False,
        )
        return "; ".join(
            f"{'.'.join(str(part) for part in detail['loc'])}: "
            f"{detail['msg']} ({detail['type']})"
            for detail in details
        )


class TaskSummaryService:
    """Extract task summaries using the reusable structured service."""

    def __init__(self, client: LLMCompletionClient | None = None) -> None:
        self._service = StructuredOutputService(client=client)

    def summarize(self, text: str) -> TaskSummaryResult:
        result = self._service.extract(text, TaskSummary, TASK_SUMMARY_PROMPT)
        return TaskSummaryResult(
            summary=result.value,
            model=result.model,
            usage=result.usage,
        )


class StudyPlanService:
    """Create study plans using the reusable structured service."""

    def __init__(self, client: LLMCompletionClient | None = None) -> None:
        self._service = StructuredOutputService(client=client)

    def create_plan(self, text: str) -> StudyPlanResult:
        result = self._service.extract(text, StudyPlan, STUDY_PLAN_PROMPT)
        return StudyPlanResult(
            plan=result.value,
            model=result.model,
            usage=result.usage,
        )
