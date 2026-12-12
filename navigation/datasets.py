from __future__ import annotations

import json
from pathlib import Path
from .schemas import NavigationExample


def load_strategyqa(path: str | Path, max_examples: int | None = None) -> list[NavigationExample]:
    if max_examples == 0:
        return []
    examples = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if not line.strip():
                continue
            raw = json.loads(line)
            examples.append(NavigationExample(
                example_id=str(raw.get("id", index)), context=str(raw.get("context", "")),
                question=str(raw["question"]), answer=str(raw["answer"]).lower(),
                choices=raw.get("choices", []),
            ))
            if max_examples is not None and len(examples) >= max_examples:
                break
    return examples


def load_examples(config, max_examples=None):
    if config.dataset == "strategyqa":
        return load_strategyqa(config.data_path, max_examples)
    raise ValueError(f"Unsupported dataset: {config.dataset}")


def prepare_examples(config, max_examples=None) -> list[NavigationExample]:
    """Load examples in their original file order and apply the optional limit."""
    return load_examples(config, max_examples)
