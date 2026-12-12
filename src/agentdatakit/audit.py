"""Offline dataset-level checks; counts, not semantic quality scores."""
from collections import Counter
import unicodedata
from .validation import validate

NORMALIZERS = (None, "ko")


def _norm(text, normalize):
    if normalize == "ko":
        from .korean import normalize_ko
        return normalize_ko(text)
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _signature(record, normalize=None):
    if normalize not in NORMALIZERS:
        raise ValueError("normalize must be None or 'ko'")
    return tuple(_norm(m["content"], normalize) for m in record["messages"] if m["role"] == "user")


def audit(records, *, rules=None, korean=False, normalize=None):
    """Dataset report. rules: grounding rules counted as issues; korean: add Korean signals.

    normalize="ko" ignores spacing and punctuation when counting duplicate dialogues.
    """
    rows = list(records)
    ids, signatures, declared, used, issues, modes, languages = (Counter() for _ in range(7))
    valid_rows = []
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            ids[row["id"]] += 1
        errors = validate(row, rules=rules)
        if errors:
            issues.update(e.code for e in errors)
            continue
        valid_rows.append(row)
        signatures[_signature(row, normalize)] += 1
        modes[row["mode"]] += 1
        languages[row["language"]] += 1
        declared.update(t["name"] for t in row["tools"])
        used.update(c["name"] for m in row["messages"] if m["role"] == "assistant"
                    for c in m.get("tool_calls", []))
    report = {"records": len(rows), "valid": len(valid_rows), "invalid": len(rows) - len(valid_rows),
              "duplicate_ids": sorted(k for k, v in ids.items() if v > 1),
              "duplicate_dialogue_records": sum(v-1 for v in signatures.values()),
              "issue_counts": dict(sorted(issues.items())), "modes": dict(modes),
              "languages": dict(languages), "declared_tool_counts": dict(declared),
              "tool_call_counts": dict(used), "unused_tools": sorted(declared.keys()-used.keys())}
    if korean:
        from .korean import korean_report
        report["korean"] = korean_report(valid_rows)
    return report


def split_overlap(reference, candidate, *, normalize=None):
    """Count exact normalized user-dialogue overlap across two valid datasets.

    normalize="ko" also ignores spacing and punctuation differences.
    """
    left, right = list(reference), list(candidate)
    for row in left + right:
        if validate(row):
            raise ValueError("Overlap requires structurally valid records")
    keys = {_signature(r, normalize) for r in left}
    hits = sum(_signature(r, normalize) in keys for r in right)
    return {"reference_records": len(left), "candidate_records": len(right),
            "overlapping_candidate_records": hits,
            "overlap_rate": hits / len(right) if right else 0.0}
