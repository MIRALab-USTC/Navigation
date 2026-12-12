from __future__ import annotations

import json
import os
from pathlib import Path
from .schemas import NavigationTemplate


class TemplateRepository:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.templates: list[NavigationTemplate] = []
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as handle:
                raw = json.load(handle)
            entries = raw.get("templates", []) if isinstance(raw, dict) else raw
            self.templates = [NavigationTemplate.from_dict(item) for item in entries]

    def add(self, template: NavigationTemplate) -> None:
        if any(item.template_id == template.template_id for item in self.templates):
            raise ValueError(f"Duplicate template id: {template.template_id}")
        self.templates.append(template)
        self.save()

    def next_id(self) -> str:
        numbers = []
        for item in self.templates:
            try:
                numbers.append(int(item.template_id.rsplit("_", 1)[1]))
            except (IndexError, ValueError):
                continue
        return f"nav_{max(numbers, default=0) + 1:06d}"

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "templates": [item.to_dict() for item in self.templates]}
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, self.path)

    def snapshot(self, destination: str | Path) -> None:
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema_version": 1, "templates": [item.to_dict() for item in self.templates]}
        destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

