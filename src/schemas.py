"""Pydantic models for validated LLM output."""

from typing import Literal

from pydantic import BaseModel, Field


class TaskSummary(BaseModel):
    title: str
    summary: str
    key_points: list[str]
    difficulty: Literal["easy", "medium", "hard"]


class StudySession(BaseModel):
    title: str
    focus: str
    duration_minutes: int = Field(gt=0)
    priority: Literal["must", "should", "nice-to-have"]


class StudyPlan(BaseModel):
    topic: str
    goal: str
    level: Literal["beginner", "intermediate", "advanced"]
    weeks: int = Field(gt=0)
    sessions: list[StudySession] = Field(min_length=1)
