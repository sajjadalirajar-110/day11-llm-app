# Day 11 LLM CLI

A small command-line app that uses one OpenAI-compatible chat-completions
interface to turn task text into a validated summary.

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
OpenAI-compatible provider, and `LLM_TIMEOUT_SECONDS` (default `30`).

## Run with a provider

With a valid API key in `.env`, run:

```powershell
python main.py
python main.py "Create a service that imports customer records from CSV."
```

The CLI prints a validated summary, the model name, and token counts. Requests
can incur provider charges; review your provider's pricing and monitor token
usage before sending large inputs. The app logs token counts only and never
logs the API key.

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
