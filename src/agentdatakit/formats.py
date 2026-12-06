"""Export canonical records to provider message shapes without API calls."""
import json
from copy import deepcopy
from .validation import validate


def _check(record):
    errors = validate(record)
    if errors:
        raise ValueError(f"{errors[0].path}: {errors[0].message}")


def _result(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)


def to_openai(record):
    """Chat-completions-style tools/messages; not a guarantee of fine-tuning acceptance."""
    _check(record)
    tools = [{"type": "function", "function": {"name": t["name"],
              "description": t.get("description", ""), "parameters": deepcopy(t["parameters"])}}
             for t in record["tools"]]
    messages = []
    for m in record["messages"]:
        role = m["role"]
        if role == "tool":
            messages.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": _result(m["content"])})
        elif role == "assistant" and m.get("tool_calls"):
            messages.append({"role": role, "content": m.get("content"), "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"],
                 "arguments": json.dumps(c["arguments"], ensure_ascii=False, allow_nan=False)}}
                for c in m["tool_calls"]]})
        else:
            messages.append({"role": role, "content": m["content"]})
    return {"tools": tools, "messages": messages}


def to_anthropic(record):
    """Messages API-style blocks; omit model and max_tokens (caller chooses)."""
    _check(record)
    tools = [{"name": t["name"], "description": t.get("description", ""),
              "input_schema": deepcopy(t["parameters"])} for t in record["tools"]]
    messages = []
    for m in record["messages"]:
        role = m["role"]
        if role == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": _result(m["content"])}
            if messages and messages[-1]["role"] == "user":
                messages[-1]["content"].append(block)
            else:
                messages.append({"role": "user", "content": [block]})
        else:
            blocks = []
            if m.get("content"):
                blocks.append({"type": "text", "text": m["content"]})
            if role == "assistant":
                blocks.extend({"type": "tool_use", "id": c["id"], "name": c["name"], "input": deepcopy(c["arguments"])}
                              for c in m.get("tool_calls", []))
            messages.append({"role": role, "content": blocks})
    return {"tools": tools, "messages": messages}


def to_huggingface(records):
    """Return an in-memory datasets.Dataset with lossless canonical JSON strings."""
    from datasets import Dataset
    rows = list(records)
    for row in rows:
        _check(row)
    return Dataset.from_dict({"id": [r["id"] for r in rows], "language": [r["language"] for r in rows],
                              "mode": [r["mode"] for r in rows],
                              "record_json": [json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rows]})
