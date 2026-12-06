import argparse
from collections import Counter
from dataclasses import asdict
import json
import sys
from . import DatasetBuilder, validate, compare, load, export, audit, split_overlap, to_openai, to_anthropic


def main(argv=None):
    p = argparse.ArgumentParser(prog="agentdatakit")
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="Validate JSON/JSONL records")
    v.add_argument("input")
    e = sub.add_parser("evaluate", help="Compare exact tool calls by matching record IDs")
    e.add_argument("reference")
    e.add_argument("prediction")
    au = sub.add_parser("audit", help="Dataset-level quality report")
    au.add_argument("input")
    ov = sub.add_parser("overlap", help="Exact normalized train/eval dialogue overlap")
    ov.add_argument("reference")
    ov.add_argument("candidate")
    cv = sub.add_parser("convert", help="Export provider-shaped JSON/JSONL")
    cv.add_argument("input")
    cv.add_argument("output")
    cv.add_argument("--format", choices=["openai", "anthropic"], required=True)
    g = sub.add_parser("generate", help="Generate synthetic data (paid API may be used)")
    g.add_argument("--tools", required=True, help="JSON array of tool definitions")
    g.add_argument("--brief", required=True)
    g.add_argument("--provider", choices=["openai", "anthropic"], required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--base-url")
    g.add_argument("--language", default="en")
    g.add_argument("--mode", choices=["single_turn", "multi_turn"], default="single_turn")
    g.add_argument("--num-samples", type=int, default=1)
    g.add_argument("--min-distinct-tools", type=int, default=1)
    g.add_argument("--attempts", type=int, default=3)
    g.add_argument("--output", required=True)
    a = p.parse_args(argv)
    try:
        if a.command == "audit":
            report = audit(load(a.input))
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["records"] and not report["invalid"] and not report["duplicate_ids"] else 1
        if a.command == "overlap":
            print(json.dumps(split_overlap(load(a.reference), load(a.candidate)), indent=2))
            return 0
        if a.command == "convert":
            convert = to_openai if a.format == "openai" else to_anthropic
            export([convert(r) for r in load(a.input)], a.output)
            return 0
        if a.command == "validate":
            records = load(a.input)
            report = [{"index": i, "issues": [asdict(x) for x in validate(r)]} for i, r in enumerate(records)]
            ids = [r.get("id") for r in records if isinstance(r, dict) and isinstance(r.get("id"), str)]
            duplicate_ids = sorted(x for x, n in Counter(ids).items() if n > 1)
            valid = sum(not x["issues"] for x in report)
            ok = bool(records) and valid == len(records) and not duplicate_ids
            print(json.dumps({"records": len(records), "structurally_valid": valid, "duplicate_ids": duplicate_ids,
                              "ok": ok, "invalid": [x for x in report if x["issues"]]}, ensure_ascii=False, indent=2))
            return 0 if ok else 1
        if a.command == "evaluate":
            def index(path):
                result = {}
                for record in load(path):
                    issues = validate(record)
                    if issues:
                        raise ValueError(f"{path}: {issues[0].path}: {issues[0].message}")
                    if record["id"] in result:
                        raise ValueError(f"Duplicate record ID in {path}")
                    result[record["id"]] = record
                return result
            ref, pred = index(a.reference), index(a.prediction)
            if not ref or ref.keys() != pred.keys():
                raise ValueError("Both nonempty files must contain the same unique record IDs")
            rows = [{"id": key, **compare(ref[key], pred[key])} for key in ref]
            m, exp, act = (sum(r[k] for r in rows) for k in ("matched", "expected", "predicted"))
            print(json.dumps({"records": rows, "micro_precision": m / act, "micro_recall": m / exp,
                              "micro_f1": 2*m/(exp+act), "exact_match_rate": sum(r["exact_match"] for r in rows)/len(rows)}, indent=2))
            return 0
        with open(a.tools, encoding="utf-8") as f:
            tools = json.load(f)
        builder = DatasetBuilder(a.provider, model=a.model, language=a.language, base_url=a.base_url)
        rows = builder.generate(tools=tools, brief=a.brief, mode=a.mode, num_samples=a.num_samples,
                                min_distinct_tools=a.min_distinct_tools, attempts=a.attempts)
        export(rows, a.output)
        print(f"Exported {len(rows)} validated synthetic records to {a.output}")
        return 0
    except Exception as exc:
        # Provider errors may include sensitive request details: don't print their body.
        message = str(exc) if isinstance(exc, (ValueError, OSError, ImportError)) else type(exc).__name__
        print(f"Error: {message}", file=sys.stderr)
        return 2

if __name__ == "__main__":
    raise SystemExit(main())
