from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class NavigationExample:
    context: str
    question: str
    answer: str
    example_id: str
    choices: list[str] = field(default_factory=list)

    def scenario(self, fields: list[str]) -> str:
        values = {"context": self.context, "question": self.question,
                  "choices": "\n".join(self.choices)}
        if len(fields) == 1:
            return values[fields[0]]
        return "\n".join(f"{key.title()}: {values[key]}" for key in fields if values[key])


@dataclass
class NavigationTemplate:
    template_id: str
    task_category: str
    task_scenario: dict[str, Any]
    task_guidance: str
    source: dict[str, Any] = field(default_factory=dict)

    def scenario(self, fields: list[str]) -> str:
        values = {"context": str(self.task_scenario.get("context", "")),
                  "question": str(self.task_scenario.get("question", "")),
                  "choices": "\n".join(self.task_scenario.get("choices", []))}
        if len(fields) == 1:
            return values[fields[0]]
        return "\n".join(f"{key.title()}: {values[key]}" for key in fields if values[key])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "NavigationTemplate":
        scenario = raw.get("task_scenario") or {
            "context": raw.get("context", ""), "question": raw.get("question", "")}
        return cls(template_id=str(raw.get("template_id", raw.get("id", ""))),
                   task_category=raw.get("task_category", "Uncategorized"),
                   task_scenario=scenario,
                   task_guidance=raw.get("task_guidance", raw.get("prompt", "")),
                   source=raw.get("source", {}))


@dataclass
class MatchResult:
    matched: bool
    score: float
    threshold: float
    template: NavigationTemplate | None = None
