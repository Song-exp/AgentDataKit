"""Optional grounding rules: where tool-call arguments must come from.

Structural validation checks that a call is well formed. A grounding rule adds one
more question: did the value of this argument actually appear in the result of an
earlier tool call? Example: a directions tool that takes coordinates should only
receive coordinates returned by an earlier place search, not invented ones.

Rules compare exact values (strings after trimming; numbers by numeric equality).
A rounded or truncated coordinate therefore fails on purpose.
"""
from dataclasses import dataclass

from .validation import Issue


@dataclass(frozen=True)
class GroundingRule:
    tool: str
    args: tuple
    sources: tuple

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Rule must be an object")
        tool, args, sources = data.get("tool"), data.get("args"), data.get("from")
        if not isinstance(tool, str) or not tool.strip():
            raise ValueError("Rule needs a tool name")
        for label, value in (("args", args), ("from", sources)):
            if not isinstance(value, list) or not value or not all(isinstance(v, str) and v for v in value):
                raise ValueError(f"Rule {label} must be a nonempty list of names")
        return cls(tool, tuple(args), tuple(sources))

    def to_dict(self):
        return {"tool": self.tool, "args": list(self.args), "from": list(self.sources)}


def load_rules(data):
    """Build rules from a list of {"tool", "args", "from"} objects or GroundingRule instances."""
    if not isinstance(data, list):
        raise ValueError("Rules must be a list")
    return [item if isinstance(item, GroundingRule) else GroundingRule.from_dict(item) for item in data]


def _scalar_key(value):
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return ("num", float(value))
    if isinstance(value, str):
        text = value.strip()
        try:
            return ("num", float(text)) if text else None
        except ValueError:
            return ("str", text)
    return None


def _leaves(value, out):
    if isinstance(value, dict):
        for item in value.values():
            _leaves(item, out)
    elif isinstance(value, list):
        for item in value:
            _leaves(item, out)
    else:
        key = _scalar_key(value)
        if key is not None:
            out.add(key)
    return out


def check_rules(record, rules):
    """Return grounding issues for one record; tolerant of malformed input."""
    rules = load_rules(rules)
    messages = record.get("messages") if isinstance(record, dict) else None
    if not rules or not isinstance(messages, list):
        return []
    by_tool = {}
    for rule in rules:
        by_tool.setdefault(rule.tool, []).append(rule)
    call_tool = {}
    seen_values = {}
    issues = []
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            for j, call in enumerate(msg["tool_calls"]):
                if not isinstance(call, dict):
                    continue
                name, args = call.get("name"), call.get("arguments")
                if isinstance(call.get("id"), str):
                    call_tool[call["id"]] = name
                if name not in by_tool or not isinstance(args, dict):
                    continue
                for rule in by_tool[name]:
                    available = set()
                    for source in rule.sources:
                        available |= seen_values.get(source, set())
                    for arg in rule.args:
                        if arg not in args:
                            continue
                        path = f"messages[{i}].tool_calls[{j}].arguments.{arg}"
                        if not any(source in seen_values for source in rule.sources):
                            issues.append(Issue(path, "missing_prerequisite",
                                                f"{name}.{arg} needs an earlier result from {', '.join(rule.sources)}"))
                            continue
                        key = _scalar_key(args[arg])
                        if key is None or key not in available:
                            issues.append(Issue(path, "ungrounded_argument",
                                                f"{name}.{arg} does not match any value returned by {', '.join(rule.sources)}"))
        elif msg.get("role") == "tool":
            name = call_tool.get(msg.get("tool_call_id"))
            if name is not None and "content" in msg:
                _leaves(msg["content"], seen_values.setdefault(name, set()))
    return issues
