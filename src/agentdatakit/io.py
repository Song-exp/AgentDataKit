"""UTF-8 JSON and JSONL input/output."""
import json
from pathlib import Path


def load(path):
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        if path.suffix.lower() == ".jsonl":
            records = []
            for i, line in enumerate(f, 1):
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"{path}:{i}: invalid JSON") from exc
            return records
        if path.suffix.lower() != ".json":
            raise ValueError("Expected a .json or .jsonl file")
        value = json.load(f)
        return value if isinstance(value, list) else [value]


def export(records, path):
    path = Path(path)
    if path.suffix.lower() not in (".json", ".jsonl"):
        raise ValueError("Expected a .json or .jsonl file")
    rows = list(records)
    if path.suffix.lower() == ".jsonl":
        output = "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows)
    else:
        output = json.dumps(rows, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path.write_text(output, encoding="utf-8")
