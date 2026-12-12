"""Exact tool-call comparison, grouped by assistant message and user turn."""
from collections import Counter
import json
from .validation import validate


def _normalize_args(value, normalize):
    if normalize is None:
        return value
    from .korean import normalize_ko
    if isinstance(value, dict):
        return {k: _normalize_args(v, normalize) for k, v in value.items()}
    if isinstance(value, list):
        return [_normalize_args(v, normalize) for v in value]
    return normalize_ko(value) if isinstance(value, str) else value


def _calls(record, normalize=None):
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
                    args = json.dumps(_normalize_args(call["arguments"], normalize),
                                      sort_keys=True, ensure_ascii=False, separators=(",", ":"))
                    result[(turn, step, call["name"], args)] += 1
    return result


def compare(reference, prediction, *, normalize=None):
    """Return micro precision/recall/F1 for exact calls; not semantic correctness.

    normalize="ko" compares string arguments after removing spacing and punctuation,
    so "제주 국제공항" matches "제주국제공항". Report it next to the strict score.
    """
    if normalize not in (None, "ko"):
        raise ValueError("normalize must be None or 'ko'")
    for label, item in (("reference", reference), ("prediction", prediction)):
        issues = validate(item)
        if issues:
            raise ValueError(f"Invalid {label}: {issues[0].path}: {issues[0].message}")
    if reference["id"] != prediction["id"]:
        raise ValueError("Record IDs must match")
    expected, actual = _calls(reference, normalize), _calls(prediction, normalize)
    matched = sum((expected & actual).values())
    n_expected, n_actual = sum(expected.values()), sum(actual.values())
    precision = matched / n_actual if n_actual else 0.0
    recall = matched / n_expected if n_expected else 0.0
    return {"matched": matched, "expected": n_expected, "predicted": n_actual,
            "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "exact_match": expected == actual}
