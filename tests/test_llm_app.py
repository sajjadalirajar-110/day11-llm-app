import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from httpx2 import Request, Response
from openai import APITimeoutError, RateLimitError

from src.llm_client import (
    LLMClient,
    LLMRateLimitError,
    LLMTimeoutError,
    MissingAPIKeyError,
    TokenUsage,
)
from src.schemas import StudyPlan, TaskSummary
from src.service import (
    StructuredOutputError,
    StudyPlanService,
    TaskSummaryService,
)

VALID_SUMMARY = {
    "title": "Create a notes CLI",
    "summary": "Build a local command-line app for managing notes.",
    "key_points": ["Create notes", "List and search notes", "Store JSON locally"],
    "difficulty": "medium",
}

VALID_STUDY_PLAN = {
    "topic": "Python",
    "goal": "Build a small web application",
    "level": "beginner",
    "weeks": 4,
    "sessions": [
        {
            "title": "Python basics",
            "focus": "Syntax, functions, and data structures",
            "duration_minutes": 60,
            "priority": "must",
        }
    ],
}


@pytest.fixture
def configured_environment(monkeypatch):
    monkeypatch.setattr("src.llm_client.load_dotenv", lambda: None)
    monkeypatch.setenv("LLM_API_KEY", "test-key-not-a-real-secret")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "30")


def completion(content, model="test-model", prompt=12, completion_tokens=8):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(message=SimpleNamespace(content=content)),
        ],
        model=model,
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion_tokens,
            total_tokens=prompt + completion_tokens,
        ),
    )


def test_successful_extraction_and_token_usage_logging(
    configured_environment, caplog
):
    response_text = json.dumps(VALID_SUMMARY)
    with patch("src.llm_client.OpenAI") as openai_class:
        openai_class.return_value.chat.completions.create.return_value = completion(
            response_text
        )
        service = TaskSummaryService()

        with caplog.at_level(logging.INFO, logger="src.service"):
            result = service.summarize("Build a local note-taking tool.")

    assert result.summary == TaskSummary(**VALID_SUMMARY)
    assert result.model == "test-model"
    assert result.usage == TokenUsage(12, 8, 20)
    assert "prompt_tokens=12 completion_tokens=8 total_tokens=20" in caplog.text
    request = openai_class.return_value.chat.completions.create.call_args.kwargs
    assert request["response_format"] == {"type": "json_object"}


def test_successful_study_plan_extraction(configured_environment):
    with patch("src.llm_client.OpenAI") as openai_class:
        openai_class.return_value.chat.completions.create.return_value = completion(
            json.dumps(VALID_STUDY_PLAN)
        )

        result = StudyPlanService().create_plan(
            "Teach me Python for a small web app."
        )

    assert result.plan == StudyPlan(**VALID_STUDY_PLAN)
    assert result.model == "test-model"
    assert result.usage == TokenUsage(12, 8, 20)


def test_invalid_json_is_repaired_once(configured_environment):
    with patch("src.llm_client.OpenAI") as openai_class:
        openai_class.return_value.chat.completions.create.side_effect = [
            completion("{not json"),
            completion(json.dumps(VALID_SUMMARY), prompt=5, completion_tokens=4),
        ]

        result = TaskSummaryService().summarize("Build a note-taking tool.")

    assert result.summary == TaskSummary(**VALID_SUMMARY)
    assert result.usage == TokenUsage(17, 12, 29)
    calls = openai_class.return_value.chat.completions.create.call_args_list
    assert len(calls) == 2
    assert "previous response" in calls[1].kwargs["messages"][1]["content"]
    assert "Invalid JSON at line 1" in calls[1].kwargs["messages"][1]["content"]


def test_invalid_output_after_repair_raises_validation_error(configured_environment):
    with patch("src.llm_client.OpenAI") as openai_class:
        openai_class.return_value.chat.completions.create.side_effect = [
            completion("{not json"),
            completion('{"title": "Missing required fields"}'),
        ]

        with pytest.raises(StructuredOutputError, match="after one repair"):
            TaskSummaryService().summarize("Build a note-taking tool.")

    assert openai_class.return_value.chat.completions.create.call_count == 2


def test_missing_api_key_is_reported(monkeypatch):
    monkeypatch.setattr("src.llm_client.load_dotenv", lambda: None)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError, match="LLM_API_KEY is required"):
        LLMClient()


def test_rate_limit_is_mapped_to_clear_error(configured_environment):
    request = Request("POST", "https://provider.test/v1/chat/completions")
    response = Response(429, request=request)
    error = RateLimitError("rate limited", response=response, body=None)
    with patch("src.llm_client.OpenAI") as openai_class:
        openai_class.return_value.chat.completions.create.side_effect = error
        client = LLMClient()

        with pytest.raises(LLMRateLimitError, match="rate limit"):
            client.complete("system", "user")


def test_timeout_is_mapped_to_clear_error(configured_environment):
    request = Request("POST", "https://provider.test/v1/chat/completions")
    error = APITimeoutError(request=request)
    with patch("src.llm_client.OpenAI") as openai_class:
        openai_class.return_value.chat.completions.create.side_effect = error
        client = LLMClient()

        with pytest.raises(LLMTimeoutError, match="timed out"):
            client.complete("system", "user")


def test_multi_message_request_passes_history_and_output_limit(
    configured_environment,
):
    with patch("src.llm_client.OpenAI") as openai_class:
        openai_class.return_value.chat.completions.create.return_value = completion(
            "response"
        )
        client = LLMClient()

        result = client.complete_messages(
            [
                {"role": "system", "content": "system"},
                {"role": "user", "content": "earlier"},
                {"role": "assistant", "content": "reply"},
                {"role": "user", "content": "latest"},
            ],
            max_tokens=123,
        )

    assert result.content == "response"
    request = openai_class.return_value.chat.completions.create.call_args.kwargs
    assert request["messages"] == [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": "reply"},
        {"role": "user", "content": "latest"},
    ]
    assert request["max_tokens"] == 123
