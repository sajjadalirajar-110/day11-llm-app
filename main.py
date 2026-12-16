"""Command-line entry point for task-summary extraction."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence

from src.chat_session import ChatSession
from src.llm_client import LLMError
from src.service import StructuredOutputError, TaskSummaryService

logger = logging.getLogger(__name__)
SAMPLE_TEXT = (
    "Build a command-line note-taking tool that lets users create, list, and "
    "search notes stored locally as JSON."
)


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv) if argv is not None else sys.argv[1:]
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if arguments and arguments[0] == "chat":
        return _run_chat()
    if arguments and arguments[0] == "extract":
        arguments = arguments[1:]

    parser = argparse.ArgumentParser(
        description="Summarize task text into a validated JSON structure."
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=SAMPLE_TEXT,
        help="Text to summarize (defaults to a built-in sample).",
    )
    args = parser.parse_args(arguments)

    try:
        result = TaskSummaryService().summarize(args.text)
    except (LLMError, StructuredOutputError, ValueError) as exc:
        logger.error("%s", exc)
        return 1
    except Exception:
        logger.error("Unexpected application error; details omitted.")
        return 1

    print(
        json.dumps(
            {
                "result": result.summary.model_dump(),
                "model": result.model,
                "usage": {
                    "prompt_tokens": result.usage.prompt_tokens,
                    "completion_tokens": result.usage.completion_tokens,
                    "total_tokens": result.usage.total_tokens,
                },
            },
            indent=2,
        )
    )
    return 0


def _run_chat() -> int:
    try:
        session = ChatSession()
    except (LLMError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    print("Chat mode. Enter /reset to clear history or /exit to finish.")
    try:
        while True:
            try:
                text = input("You: ")
            except EOFError:
                break

            command = text.strip().lower()
            if command in {"/exit", "/quit"}:
                break
            if command == "/reset":
                session.reset()
                print("Conversation history cleared.")
                continue

            try:
                result = session.send(text)
            except ValueError as exc:
                print(f"Input error: {exc}")
                continue
            except LLMError as exc:
                print(f"Chat request failed: {exc}")
                continue
            except Exception:
                logger.error("Unexpected chat error; details omitted.")
                print("Chat request failed unexpectedly.")
                continue

            print(f"Assistant: {result.reply}")
            print(
                "Usage: "
                f"prompt={result.usage.prompt_tokens} "
                f"completion={result.usage.completion_tokens} "
                f"total={result.usage.total_tokens}; "
                f"session total={result.cumulative_usage.total_tokens}; "
                f"estimated cost=${result.estimated_cost:.6f}"
            )
    except KeyboardInterrupt:
        print()

    usage = session.cumulative_usage
    print(
        "Session total: "
        f"prompt={usage.prompt_tokens} completion={usage.completion_tokens} "
        f"total={usage.total_tokens}; estimated cost=${session.estimated_cost:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
