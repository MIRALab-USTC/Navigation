from __future__ import annotations

import re
from .schemas import NavigationTemplate


_CATEGORY_PATTERN = re.compile(
    r"Task\s+Category\s*(?:\*\*|__)?\s*:\s*(.+)", re.IGNORECASE)
_GUIDANCE_PATTERN = re.compile(
    r"Task\s+Guidance\s*(?:\*\*|__)?\s*:\s*(.*)", re.IGNORECASE | re.DOTALL)


def clean_category(value: str) -> str:
    """Store a category as plain text rather than Markdown decoration."""
    return value.replace("**", "").replace("__", "").strip(" \t\r\n*_`#")


def clean_guidance(value: str) -> str:
    """Remove orphan Markdown markers and known generation meta-comment footers."""
    lines = value.strip().splitlines()
    while lines and lines[0].strip() in {"**", "__"}:
        lines.pop(0)
    cut_at = len(lines)
    for index, line in enumerate(lines):
        normalized = line.strip().lower().strip("*_` ()")
        if normalized.startswith(("previous response analysis:", "response analysis:")):
            cut_at = index
            break
        if "task names were considered" in normalized or "finalized name as per" in normalized:
            cut_at = index
            break
    lines = lines[:cut_at]
    while lines and (not lines[-1].strip() or lines[-1].strip() in {"---", "***", "___"}):
        lines.pop()
    return "\n".join(lines).strip()


def parse_turn2(text: str) -> tuple[str, str]:
    """Parse plain or Markdown-bold Task Category/Task Guidance labels."""
    category_match = _CATEGORY_PATTERN.search(text)
    guidance_match = _GUIDANCE_PATTERN.search(text)
    if not category_match:
        raise ValueError("Generated response is missing a parseable Task Category")
    if not guidance_match:
        raise ValueError("Generated response is missing a parseable Task Guidance")
    category = clean_category(category_match.group(1))
    guidance = clean_guidance(guidance_match.group(1))
    if not category:
        raise ValueError("Generated Task Category is empty")
    if not guidance:
        raise ValueError("Generated Task Guidance is empty")
    return category, guidance


def normalize_template(template: NavigationTemplate) -> NavigationTemplate:
    """Apply the same deterministic cleanup to a previously stored template."""
    category = clean_category(template.task_category)
    guidance = template.task_guidance.strip()
    if _CATEGORY_PATTERN.search(guidance) and _GUIDANCE_PATTERN.search(guidance):
        parsed_category, guidance = parse_turn2(guidance)
        if template.task_category == "StrategyQA" or not category:
            category = parsed_category
    else:
        guidance = clean_guidance(guidance)
    return NavigationTemplate(
        template_id=template.template_id,
        task_category=category,
        task_scenario=dict(template.task_scenario),
        task_guidance=guidance,
        source=dict(template.source),
    )
