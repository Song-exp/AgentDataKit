"""Exact tool-call comparison, grouped by assistant message and user turn."""
from collections import Counter
import json
from .validation import validate


def _calls(record):
    result = Counter()
    turn = 0
    step = 0
    for msg in record["messages"]:
        if msg["role"] == "user":
            turn += 1
            step = 0
        elif msg["role"] == "assistant":
            calls = msg.get("tool_calls", [])
            if calls:
                step += 1
                for call in calls:
                    args = json.dumps(call["arguments"], sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                    result[(turn, step, call["name"], args)] += 1
    return result


def compare(reference, prediction):
    """Return micro precision/recall/F1 for exact calls; not semantic correctness."""
    for label, item in (("reference", reference), ("prediction", prediction)):
        issues = validate(item)
        if issues:
            raise ValueError(f"Invalid {label}: {issues[0].path}: {issues[0].message}")
    if reference["id"] != prediction["id"]:
        raise ValueError("Record IDs must match")
    expected, actual = _calls(reference), _calls(prediction)
    matched = sum((expected & actual).values())
    n_expected, n_actual = sum(expected.values()), sum(actual.values())
    precision = matched / n_actual if n_actual else 0.0
    recall = matched / n_expected if n_expected else 0.0
    return {"matched": matched, "expected": n_expected, "predicted": n_actual,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "exact_match": expected == actual}
