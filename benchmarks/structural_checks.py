"""Reproducible fault-injection smoke benchmark; not model performance."""
from copy import deepcopy
import json
from agentdatakit import validate


def run():
    good = {"id": "fixture", "language": "en", "mode": "single_turn",
            "tools": [{"name": "lookup", "parameters": {"type": "object",
                       "properties": {"q": {"type": "string"}}, "required": ["q"]}}],
            "messages": [{"role": "user", "content": "Find fictional book."},
                         {"role": "assistant", "tool_calls": [{"id": "a", "name": "lookup", "arguments": {"q": "Cloud"}}]},
                         {"role": "tool", "tool_call_id": "a", "content": {"found": True}},
                         {"role": "assistant", "content": "Found."}]}
    mutations = {
        "unknown_tool": lambda r: r["messages"][1]["tool_calls"][0].update(name="unknown"),
        "schema_violation": lambda r: r["messages"][1]["tool_calls"][0].update(arguments={}),
        "orphan_result": lambda r: r["messages"][2].update(tool_call_id="unknown"),
        "incomplete_dialogue": lambda r: r["messages"].pop(),
        "turn_count": lambda r: r.update(mode="multi_turn"),
    }
    results = []
    for expected, mutate in mutations.items():
        r = deepcopy(good)
        mutate(r)
        actual = sorted({i.code for i in validate(r)})
        results.append({"expected": expected, "actual": actual, "detected": expected in actual})
    report = {"valid_control_passed": not validate(good), "faults": results}
    print(json.dumps(report, indent=2))
    return report["valid_control_passed"] and all(x["detected"] for x in results)


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
