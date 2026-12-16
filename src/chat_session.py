"""Stateful conversation history layered over stateless LLM requests."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import ChatConfig
from src.guardrails import validate_chat_input, with_retries
from src.llm_client import LLMClient, TokenUsage

DEFAULT_SYSTEM_MESSAGE = "You are a helpful, clear, and concise assistant."


@dataclass(frozen=True)
class ChatTurnResult:
    reply: str
    usage: TokenUsage
    cumulative_usage: TokenUsage
    estimated_cost: float
    model: str


class ChatSession:
    """Manage bounded local history and cumulative usage for one chat session."""

    def __init__(
        self,
        client: LLMClient | None = None,
        system_message: str = DEFAULT_SYSTEM_MESSAGE,
        config: ChatConfig | None = None,
    ) -> None:
        self._client = client or LLMClient()
        self._config = config or ChatConfig.from_env()
        self._system_message = system_message
        self._messages: list[dict[str, str]] = [
            {"role": "system", "content": system_message}
        ]
        self._prompt_tokens = 0
        self._completion_tokens = 0
        self._total_tokens = 0
        self._estimated_cost = 0.0

    @property
    def history(self) -> list[dict[str, str]]:
        """Return a copy of the active conversation history."""
        return [message.copy() for message in self._messages]

    @property
    def cumulative_usage(self) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self._prompt_tokens,
            completion_tokens=self._completion_tokens,
            total_tokens=self._total_tokens,
        )

    @property
    def estimated_cost(self) -> float:
        return self._estimated_cost

    def reset(self) -> None:
        """Clear conversational context without resetting lifetime session usage."""
        self._messages = [{"role": "system", "content": self._system_message}]

    def send(self, text: str) -> ChatTurnResult:
        """Validate, send the bounded history, and store a successful turn."""
        user_message = validate_chat_input(text, self._config.max_input_chars)
        messages = [
            *self._messages,
            {"role": "user", "content": user_message},
        ]
        messages = self._trim_history(messages)
        response = with_retries(
            lambda: self._client.complete_messages(
                [message.copy() for message in messages],
                max_tokens=self._config.max_output_tokens,
            ),
            self._config,
        )

        messages.append({"role": "assistant", "content": response.content})
        self._messages = self._trim_history(messages)
        usage = response.usage
        self._prompt_tokens += usage.prompt_tokens
        self._completion_tokens += usage.completion_tokens
        self._total_tokens += usage.total_tokens
        self._estimated_cost += (
            usage.prompt_tokens * self._config.input_cost_per_1k
            + usage.completion_tokens * self._config.output_cost_per_1k
        ) / 1000
        return ChatTurnResult(
            reply=response.content,
            usage=usage,
            cumulative_usage=self.cumulative_usage,
            estimated_cost=self._estimated_cost,
            model=response.model,
        )

    def _trim_history(
        self, messages: list[dict[str, str]]
    ) -> list[dict[str, str]]:
        recent_limit = self._config.max_history_messages
        recent = messages[1:]
        if recent_limit == 0:
            recent = []
        else:
            recent = recent[-recent_limit:]
        return [messages[0].copy(), *(message.copy() for message in recent)]
