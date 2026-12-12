"""Structural validation; never invokes tools or fetches remote schemas."""
from dataclasses import dataclass
import json
from jsonschema import Draft202012Validator, SchemaError
from referencing import Registry
from referencing.exceptions import Unresolvable


@dataclass(frozen=True)
class Issue:
    path: str
    code: str
    message: str


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def _schema_safe(value):
    if isinstance(value, dict):
        for k, v in value.items():
            if k in ("$ref", "$dynamicRef") and (not isinstance(v, str) or not v.startswith("#")):
                return False
            if not _schema_safe(v):
                return False
    elif isinstance(value, list):
        return all(_schema_safe(v) for v in value)
    return True


def validate(record, *, rules=None, korean=False):
    """Return every detectable structural issue in one canonical record.

    Optional checks: ``rules`` (grounding rules, see agentdatakit.rules) and
    ``korean`` (Hangul-ratio check on user messages of Korean records).
    """
    issues = _validate_structure(record)
    if rules:
        from .rules import check_rules
        issues.extend(check_rules(record, rules))
    if korean:
        from .korean import validate_korean
        issues.extend(validate_korean(record))
    return issues


def _validate_structure(record):
    issues = []
    def add(path, code, message):
        issues.append(Issue(path, code, message))
    if not isinstance(record, dict):
        return [Issue("$", "record_type", "Expected a JSON object")]
    try:
        json.dumps(record, allow_nan=False)
    except (TypeError, ValueError):
        add("$", "not_json", "Record must contain finite JSON values")
    for field in ("id", "language"):
        if not _name(record.get(field)):
            add(field, "missing_field", "Expected a nonempty string")
    tools = record.get("tools")
    schemas = {}
    seen = set()
    if not isinstance(tools, list) or not tools:
        add("tools", "tools_type", "Expected a nonempty list of tool definitions")
        tools = []
    for i, tool in enumerate(tools):
        path = f"tools[{i}]"
        if not isinstance(tool, dict) or not _name(tool.get("name")):
            add(path, "tool_name", "Tool must have a nonempty name")
            continue
        name = tool["name"]
        if name in seen:
            add(path, "duplicate_tool", "Tool name must be unique")
            continue
        seen.add(name)
        schema = tool.get("parameters")
        if not isinstance(schema, dict) or not _schema_safe(schema):
            add(path, "invalid_schema", "Expected an object schema with only local references")
            continue
        try:
            Draft202012Validator.check_schema(schema)
            schemas[name] = Draft202012Validator(schema, registry=Registry())
        except SchemaError as exc:
            add(path, "invalid_schema", exc.message)
    messages = record.get("messages")
    if not isinstance(messages, list) or not messages:
        add("messages", "messages_type", "Expected a nonempty message list")
        return issues
    pending = set()
    seen_ids = set()
    user_turns = 0
    used_tools = set()
    previous = None
    for i, msg in enumerate(messages):
        path = f"messages[{i}]"
        if not isinstance(msg, dict):
            add(path, "message_type", "Expected an object")
            continue
        role = msg.get("role")
        if role not in ("user", "assistant", "tool"):
            add(path, "role", "Expected user, assistant, or tool")
            continue
        if i == 0 and role != "user":
            add(path, "first_role", "Conversation must begin with a user")
        if pending and role != "tool":
            add(path, "missing_result", "Tool results must precede another message")
        if role == "user":
            user_turns += 1
            if previous not in (None, "assistant"):
                add(path, "turn_order", "User turn must follow a completed assistant turn")
            if not _name(msg.get("content")):
                add(path, "content", "User content must be nonempty text")
        elif role == "assistant":
            if previous not in ("user", "tool"):
                add(path, "turn_order", "Assistant must follow a user or tool result")
            calls = msg.get("tool_calls", [])
            if not isinstance(calls, list):
                add(path, "calls_type", "Expected a list of calls")
                calls = []
            if not calls and not _name(msg.get("content")):
                add(path, "content", "Assistant needs text or tool calls")
            if "content" in msg and msg["content"] is not None and not isinstance(msg["content"], str):
                add(path, "content", "Assistant content must be text or null")
            for j, call in enumerate(calls):
                cp = f"{path}.tool_calls[{j}]"
                if not isinstance(call, dict):
                    add(cp, "call_type", "Expected an object")
                    continue
                cid, name, args = call.get("id"), call.get("name"), call.get("arguments")
                if not _name(cid) or cid in seen_ids:
                    add(cp, "call_id", "Call ID must be nonempty and globally unique")
                else:
                    seen_ids.add(cid)
                    pending.add(cid)
                if not _name(name) or name not in seen:
                    add(cp, "unknown_tool", "Tool is not declared")
                else:
                    used_tools.add(name)
                if not isinstance(args, dict):
                    add(cp, "arguments_type", "Arguments must be a JSON object")
                elif _name(name) and name in schemas:
                    try:
                        for err in schemas[name].iter_errors(args):
                            suffix = ".".join(str(p) for p in err.absolute_path)
                            add(cp + ".arguments" + ("." + suffix if suffix else ""), "schema_violation", err.message)
                    except (Unresolvable, RecursionError, ValueError, KeyError, TypeError) as exc:
                        add(cp, "schema_resolution", type(exc).__name__)
        else:
            cid = msg.get("tool_call_id")
            if not _name(cid) or cid not in pending:
                add(path, "orphan_result", "Result must reference an unresolved call ID")
            else:
                pending.remove(cid)
            if "content" not in msg:
                add(path, "content", "Tool result needs content (any JSON value)")
        if role != "assistant" and "tool_calls" in msg and msg["tool_calls"] != []:
            add(path, "unexpected_calls", "Only assistant messages may contain tool calls")
        previous = role
    if pending:
        add("messages", "missing_result", "Conversation has unresolved tool calls")
    if previous != "assistant" or (isinstance(messages[-1], dict) and messages[-1].get("tool_calls")):
        add("messages", "incomplete_dialogue", "Conversation must end with an assistant answer")
    mode = record.get("mode")
    if mode not in ("single_turn", "multi_turn"):
        add("mode", "mode", "Expected single_turn or multi_turn")
    elif (mode == "single_turn" and user_turns != 1) or (mode == "multi_turn" and user_turns < 2):
        add("messages", "turn_count", "User turn count does not match mode")
    if not used_tools:
        add("messages", "no_calls", "At least one declared tool must be called")
    return issues
