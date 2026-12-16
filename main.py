"""Command-line entry point for task-summary extraction."""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence

from src.llm_client import LLMError
from src.service import StructuredOutputError, TaskSummaryService

logger = logging.getLogger(__name__)
SAMPLE_TEXT = (
    "Build a command-line note-taking tool that lets users create, list, and "
    "search notes stored locally as JSON."
)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize task text into a validated JSON structure."
    )
    parser.add_argument(
        "text",
        nargs="?",
        default=SAMPLE_TEXT,
        help="Text to summarize (defaults to a built-in sample).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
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


if __name__ == "__main__":
    raise SystemExit(main())
