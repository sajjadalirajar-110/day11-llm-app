"""Pydantic models for validated LLM output."""

from typing import Literal

from pydantic import BaseModel


class TaskSummary(BaseModel):
    title: str
    summary: str
    key_points: list[str]
    difficulty: Literal["easy", "medium", "hard"]
