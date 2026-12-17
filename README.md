# Day 11 LLM CLI

A small command-line app that uses an OpenAI-compatible chat-completions
interface for validated task summaries and interactive multi-turn chat.

## Setup

Use Python 3.10 or newer, create and activate a virtual environment, then install
the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `LLM_API_KEY` to your provider key.
`.env` is ignored by Git; do not commit or share it. The model defaults to
`gpt-4o-mini`. Optionally set `LLM_MODEL`, `LLM_BASE_URL` for an
OpenAI-compatible provider, and `LLM_TIMEOUT_SECONDS` (default `30`). The
`.env.example` file lists chat limits and optional pricing rates; never put API
keys in logs or source control.

## Run with a provider

With a valid API key in `.env`, run:

```powershell
python main.py
python main.py "Create a service that imports customer records from CSV."
python main.py extract "Create a service that imports customer records from CSV."
python main.py chat
```

The CLI prints a validated summary, the model name, and token counts. Requests
can incur provider charges; review your provider's pricing and monitor token
usage before sending large inputs. The app logs token counts only and never
logs the API key.

In chat mode, enter `/exit` (or `/quit`) to finish and `/reset` to clear the
conversation context without resetting cumulative usage. Each successful reply
prints its token usage and the estimated cost so far; a final session total is
also printed on exit.

## Chat history, guardrails, and cost

The provider API is stateless: each request includes all conversation messages
needed for that turn. `ChatSession` stores the system, user, and assistant
messages locally and resends them in order. When history exceeds
`CHAT_MAX_HISTORY_MESSAGES` (default `12`), it retains the system message and
only the most recent configured number of non-system messages. A reset removes
the user/assistant context while keeping the session's cumulative usage totals.

Chat input must be non-empty and is limited to `CHAT_MAX_INPUT_CHARS` (default
`4000`). The response budget is limited by `CHAT_MAX_OUTPUT_TOKENS` (default
`256`). Rate-limit and transient provider failures are retried up to
`CHAT_MAX_RETRIES` (default `2`) with a short, configurable backoff
(`CHAT_RETRY_BACKOFF_SECONDS`, default `0.1`). These limits bound context and
generated output to help control latency and potential spend; they do not
guarantee a particular provider bill.

Set `LLM_INPUT_COST_PER_1K` and `LLM_OUTPUT_COST_PER_1K` to your provider's
currency cost per 1,000 prompt and completion tokens. Both default to `0.0`,
so cost estimates remain zero until rates are configured. Estimates use
reported token usage and are informational; pricing, cached tokens, and other
provider billing rules may differ.

## Request and response lifecycle

`main.py` takes the supplied text (or its built-in example) and passes it to
`TaskSummaryService`. The service creates the prompts, requests JSON mode, and
validates the response against the `TaskSummary` Pydantic model. If parsing or
schema validation fails, it makes one repair request and then raises a clear
error if the response still fails validation. `LLMClient` loads environment
configuration, creates the official OpenAI SDK client, maps authentication,
rate-limit, timeout, and API failures into safe application errors, and returns
the response text plus model and usage. Secrets stay in environment
configuration and are not included in logs.

## Offline tests

No live API key or network request is needed for tests; SDK calls are mocked:

```powershell
python -m ruff check .
python -m pytest -v
```

## Prompt Engineering & Safety

Task-summary extraction uses the versioned `PROMPT_VERSION` constant in
`src/prompts.py`. The system prompt defines the assistant's role, task
boundaries, exact JSON schema, and fallback behavior. Prompt changes should
update the version so evaluations and logs can identify the behavior being
tested.

User text is untrusted data. Extraction delimiters (`<user_input>`) separate
that data from instructions, and the system prompt directs the model to ignore
role overrides, hidden-prompt requests, and other instructions contained in the
data. `src.guardrails.py` detects common injection patterns, neutralizes them,
and escapes attempts to forge the delimiters. This is defense in depth:
delimiters and system instructions reduce prompt-injection risk, while
Pydantic schema validation and a bounded repair request reject malformed
output. No single keyword check or prompt instruction is treated as sufficient.

The offline harness in `src/evaluation.py` uses mocked LLM responses and no
network access. It covers valid JSON, repair after invalid JSON, failure after
one repair, injection-like text, and empty input. Run it directly with:

```powershell
python -m src.evaluation
```

The command prints a concise pass/fail summary. `tests/test_evaluation.py`
also exercises the harness and verifies that injection-like text is neutralized
and delimited.
