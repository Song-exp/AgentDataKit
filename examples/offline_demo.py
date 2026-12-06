"""Fully offline demonstration with original fictional data."""
import json
from pathlib import Path
from agentdatakit import DatasetBuilder, validate, compare, export

TOOLS = [
    {"name": "check_inventory", "description": "Check fictional library inventory", "parameters": {
        "type": "object", "properties": {"title": {"type": "string"}},
        "required": ["title"], "additionalProperties": False}},
    {"name": "find_branch", "description": "Find a fictional library branch", "parameters": {
        "type": "object", "properties": {"district": {"type": "string"}},
        "required": ["district"], "additionalProperties": False}},
]

MESSAGES = [
    {"role": "user", "content": "Is Atlas of Clouds available, and where is the North branch?"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "name": "check_inventory", "arguments": {"title": "Atlas of Clouds"}},
        {"id": "c2", "name": "find_branch", "arguments": {"district": "North"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": {"available": True}},
    {"role": "tool", "tool_call_id": "c2", "content": {"location": "12 Fiction Lane"}},
    {"role": "assistant", "content": "The fictional book is available; the North branch is at 12 Fiction Lane."},
]

class DemoProvider:
    def complete(self, prompt):
        return json.dumps({"messages": MESSAGES})


def main():
    builder = DatasetBuilder(DemoProvider())
    records = builder.generate(tools=TOOLS, brief="Fictional library assistance", min_distinct_tools=2)
    assert not validate(records[0])
    print(json.dumps(compare(records[0], records[0]), indent=2))
    export(records, Path("demo.jsonl"))
    print("Wrote demo.jsonl")

if __name__ == "__main__":
    main()
