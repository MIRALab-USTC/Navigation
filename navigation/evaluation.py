from __future__ import annotations

import json
import re
from pathlib import Path


def extract_strategyqa_answer(text: str) -> str | None:
    answer_blocks = re.findall(r"ANSWER\s*:\s*(true|false)", text, flags=re.IGNORECASE)
    if answer_blocks:
        return answer_blocks[-1].lower()
    stripped = text.strip()
    single_bracketed = re.fullmatch(r"\[?\s*(true|false)\s*\]?", stripped,
                                    flags=re.IGNORECASE)
    if single_bracketed:
        return single_bracketed.group(1).lower()
    if re.fullmatch(r"\[[^\]]*,[^\]]*\]", stripped):
        return None
    return None


def evaluate_predictions(predictions, eligible_ids=None):
    eligible = set(map(str, eligible_ids)) if eligible_ids is not None else None
    tp = tn = fp = fn = correct = total = invalid = 0
    for item in predictions:
        if eligible is not None and str(item.get("example_id")) not in eligible:
            continue
        gold = str(item["answer"]).strip().lower()
        generations = item.get("model_generation", [])
        pred = extract_strategyqa_answer(generations[0] if generations else "")
        total += 1
        if pred not in {"true", "false"}:
            invalid += 1
            continue
        correct += int(pred == gold)
        if pred == "true" and gold == "true": tp += 1
        elif pred == "false" and gold == "false": tn += 1
        elif pred == "true": fp += 1
        else: fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"accuracy": correct / total if total else 0.0, "evaluated_samples": total,
        "invalid_predictions": invalid, "true_positive": tp, "true_negative": tn,
        "false_positive": fp, "false_negative": fn, "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}


def evaluate_file(path: str | Path, eligible_ids=None):
    with Path(path).open("r", encoding="utf-8") as handle:
        predictions = [json.loads(line) for line in handle if line.strip()]
    return evaluate_predictions(predictions, eligible_ids)
