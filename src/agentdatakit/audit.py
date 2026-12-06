"""Offline dataset-level checks; counts, not semantic quality scores."""
from collections import Counter
import unicodedata
from .validation import validate


def _signature(record):
    return tuple(" ".join(unicodedata.normalize("NFKC", m["content"]).casefold().split())
                 for m in record["messages"] if m["role"] == "user")


def audit(records):
    rows = list(records)
    ids, signatures, declared, used, issues, modes, languages = (Counter() for _ in range(7))
    valid = 0
    for row in rows:
        if isinstance(row, dict) and isinstance(row.get("id"), str):
            ids[row["id"]] += 1
        errors = validate(row)
        if errors:
            issues.update(e.code for e in errors)
            continue
        valid += 1
        signatures[_signature(row)] += 1
        modes[row["mode"]] += 1
        languages[row["language"]] += 1
        declared.update(t["name"] for t in row["tools"])
        used.update(c["name"] for m in row["messages"] if m["role"] == "assistant"
                    for c in m.get("tool_calls", []))
    return {"records": len(rows), "valid": valid, "invalid": len(rows)-valid,
            "duplicate_ids": sorted(k for k, v in ids.items() if v > 1),
            "duplicate_dialogue_records": sum(v-1 for v in signatures.values()),
            "issue_counts": dict(sorted(issues.items())), "modes": dict(modes),
            "languages": dict(languages), "declared_tool_counts": dict(declared),
            "tool_call_counts": dict(used), "unused_tools": sorted(declared.keys()-used.keys())}


def split_overlap(reference, candidate):
    """Count exact normalized user-dialogue overlap across two valid datasets."""
    left, right = list(reference), list(candidate)
    for row in left + right:
        if validate(row):
            raise ValueError("Overlap requires structurally valid records")
    keys = {_signature(r) for r in left}
    hits = sum(_signature(r) in keys for r in right)
    return {"reference_records": len(left), "candidate_records": len(right),
            "overlapping_candidate_records": hits,
            "overlap_rate": hits / len(right) if right else 0.0}
