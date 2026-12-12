"""Reproducible fault-injection smoke benchmark; not model performance."""
from copy import deepcopy
import json
from pathlib import Path
from agentdatakit import get_pack, load, validate

KAKAO_GOLD = Path(__file__).resolve().parents[1] / "examples" / "kakao" / "gold.jsonl"


def _directions(record):
    return next(c for m in record["messages"] for c in (m.get("tool_calls") or [])
                if c["name"] == "kakao_map_directions")


def _directions_first(record):
    call = deepcopy(_directions(record))
    record["messages"] = [record["messages"][0],
                          {"role": "assistant", "content": None, "tool_calls": [call]},
                          {"role": "tool", "tool_call_id": call["id"], "content": {"fictional": True}},
                          {"role": "assistant", "content": "완료"}]


def _check(good, mutations, **checks):
    results = []
    for expected, mutate in mutations.items():
        r = deepcopy(good)
        mutate(r)
        actual = sorted({i.code for i in validate(r, **checks)})
        results.append({"expected": expected, "actual": actual, "detected": expected in actual})
    return {"valid_control_passed": not validate(good, **checks), "faults": results}


def run():
    good = {"id": "fixture", "language": "en", "mode": "single_turn",
            "tools": [{"name": "lookup", "parameters": {"type": "object",
                       "properties": {"q": {"type": "string"}}, "required": ["q"]}}],
            "messages": [{"role": "user", "content": "Find fictional book."},
                         {"role": "assistant", "tool_calls": [{"id": "a", "name": "lookup", "arguments": {"q": "Cloud"}}]},
                         {"role": "tool", "tool_call_id": "a", "content": {"found": True}},
                         {"role": "assistant", "content": "Found."}]}
    structural = _check(good, {
        "unknown_tool": lambda r: r["messages"][1]["tool_calls"][0].update(name="unknown"),
        "schema_violation": lambda r: r["messages"][1]["tool_calls"][0].update(arguments={}),
        "orphan_result": lambda r: r["messages"][2].update(tool_call_id="unknown"),
        "incomplete_dialogue": lambda r: r["messages"].pop(),
        "turn_count": lambda r: r.update(mode="multi_turn"),
    })
    _, rules = get_pack("kakao")
    korean = _check(load(KAKAO_GOLD)[0], {
        "ungrounded_argument": lambda r: _directions(r)["arguments"].update(destination_x="126.50000"),
        "missing_prerequisite": _directions_first,
        "schema_violation": lambda r: _directions(r)["arguments"].update(origin_x="동경 126도"),
        "low_hangul_ratio": lambda r: r["messages"][0].update(content="Find a fictional restaurant and taxi fare."),
    }, rules=rules, korean=True)
    report = {"structural": structural, "korean_kakao": korean}
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return all(part["valid_control_passed"] and all(x["detected"] for x in part["faults"])
               for part in report.values())


if __name__ == "__main__":
    raise SystemExit(0 if run() else 1)
