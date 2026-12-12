"""Offline Korean demo: Kakao pack, grounding rules, Korean checks. No API key, no network.

Run from the repository root:  python examples/kakao/run_offline.py
"""
from copy import deepcopy
import json
from pathlib import Path

from agentdatakit import DatasetBuilder, audit, compare, get_pack, load, validate

HERE = Path(__file__).parent
TOOLS, RULES = get_pack("kakao")


def show(title, value):
    print(f"\n## {title}")
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    gold = load(HERE / "gold.jsonl")

    # 1) Gold records pass structure, grounding rules and the Hangul check.
    show("gold validation", {r["id"]: [i.code for i in validate(r, rules=RULES, korean=True)] for r in gold})

    # 2) Invent a coordinate: structure still passes, the grounding rule does not.
    fake = deepcopy(gold[0])
    for m in fake["messages"]:
        for c in m.get("tool_calls") or []:
            if c["name"] == "kakao_map_directions":
                c["arguments"]["destination_x"] = "126.50000"
    show("fabricated coordinate", {"structure_only": [i.code for i in validate(fake)],
                                   "with_rules": [i.code for i in validate(fake, rules=RULES)]})

    # 3) Same call with different spacing: strict comparison misses it, Korean normalization does not.
    spaced = deepcopy(gold[0])
    for m in spaced["messages"]:
        for c in m.get("tool_calls") or []:
            if c["arguments"].get("query") == "제주국제공항":
                c["arguments"]["query"] = "제주 국제공항"
    show("spacing variant", {"strict_f1": compare(gold[0], spaced)["f1"],
                             "normalized_ko_f1": compare(gold[0], spaced, normalize="ko")["f1"]})

    # 4) Scenario-driven generation with a replaying provider (stands in for a model).
    class Replay:
        def __init__(self, records):
            self.outputs = iter(json.dumps({"messages": r["messages"]}, ensure_ascii=False) for r in records)

        def complete(self, prompt):
            return next(self.outputs)

    scenarios = json.loads((HERE / "scenarios.json").read_text(encoding="utf-8"))
    rows = DatasetBuilder(Replay(gold), language="ko").generate_from_scenarios(
        tools=TOOLS, scenarios=scenarios, rules=RULES, korean=True, min_distinct_tools=3)
    show("scenario generation", {"generated": len(rows), "ids": [r["id"] for r in rows]})

    # 5) Korean dataset signals.
    show("audit (korean)", audit(gold, rules=RULES, korean=True, normalize="ko")["korean"])


if __name__ == "__main__":
    main()
