"""Prompt templates for task-summary extraction."""

SYSTEM_PROMPT = """\
You summarize task descriptions accurately and concisely.
Return a JSON object matching this schema exactly:
{
  "title": "short task title",
  "summary": "one or two sentence summary",
  "key_points": ["important point"],
  "difficulty": "easy, medium, or hard"
}
Return only the JSON object. Do not invent details absent from the input.
"""

USER_PROMPT_TEMPLATE = """\
Create a structured summary of the following task description.

<task_text>
{text}
</task_text>
"""


def build_user_prompt(text: str) -> str:
    """Insert user text into the extraction prompt."""
    return USER_PROMPT_TEMPLATE.format(text=text)
