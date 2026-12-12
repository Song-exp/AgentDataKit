import argparse
from collections import Counter
from dataclasses import asdict
import json
import sys
from . import DatasetBuilder, validate, compare, load, export, audit, split_overlap, to_openai, to_anthropic
from .packs import PACKS, get_pack
from .rules import load_rules


def _add_checks(parser, korean_help):
    parser.add_argument("--pack", choices=sorted(PACKS), help="Apply a tool pack's grounding rules")
    parser.add_argument("--rules", help="JSON file: list of {tool, args, from} grounding rules")
    parser.add_argument("--korean", action="store_true", help=korean_help)


def _rules(a):
    rules = []
    if getattr(a, "pack", None):
        rules += get_pack(a.pack)[1]
    if getattr(a, "rules", None):
        with open(a.rules, encoding="utf-8") as f:
            rules += load_rules(json.load(f))
    return rules


def _micro(rows):
    m, exp, act = (sum(r[k] for r in rows) for k in ("matched", "expected", "predicted"))
    return {"micro_precision": m / act if act else 0.0, "micro_recall": m / exp if exp else 0.0,
            "micro_f1": 2*m/(exp+act) if exp + act else 0.0,
            "exact_match_rate": sum(r["exact_match"] for r in rows)/len(rows)}


def main(argv=None):
    p = argparse.ArgumentParser(prog="agentdatakit")
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help="Validate JSON/JSONL records")
    v.add_argument("input")
    _add_checks(v, "Also flag Korean records whose user messages are mostly not Hangul")
    e = sub.add_parser("evaluate", help="Compare exact tool calls by matching record IDs")
    e.add_argument("reference")
    e.add_argument("prediction")
    e.add_argument("--normalize", choices=["ko"], help="Also report scores with Korean spacing/punctuation normalization")
    au = sub.add_parser("audit", help="Dataset-level quality report")
    au.add_argument("input")
    _add_checks(au, "Add Korean signals and ignore spacing/punctuation for duplicate dialogues")
    ov = sub.add_parser("overlap", help="Exact normalized train/eval dialogue overlap")
    ov.add_argument("reference")
    ov.add_argument("candidate")
    ov.add_argument("--normalize", choices=["ko"], help="Ignore Korean spacing and punctuation differences")
    cv = sub.add_parser("convert", help="Export provider-shaped JSON/JSONL")
    cv.add_argument("input")
    cv.add_argument("output")
    cv.add_argument("--format", choices=["openai", "anthropic"], required=True)
    g = sub.add_parser("generate", help="Generate synthetic data (paid API may be used)")
    g.add_argument("--tools", help="JSON array of tool definitions (optional with --pack)")
    g.add_argument("--brief", help="Scenario brief (optional with --scenarios or --pack)")
    g.add_argument("--scenarios", help="JSON list of scenarios with user_query/follow_up_queries; user turns stay fixed")
    g.add_argument("--provider", choices=["openai", "anthropic", "upstage"], required=True)
    g.add_argument("--model", required=True)
    g.add_argument("--base-url")
    g.add_argument("--language", default="en")
    g.add_argument("--mode", choices=["single_turn", "multi_turn"], default="single_turn")
    g.add_argument("--num-samples", type=int, default=1)
    g.add_argument("--min-distinct-tools", type=int, default=1)
    g.add_argument("--attempts", type=int, default=3)
    g.add_argument("--output", required=True)
    _add_checks(g, "Reject generated Korean records whose user messages are mostly not Hangul")
    a = p.parse_args(argv)
    try:
        if a.command == "audit":
            report = audit(load(a.input), rules=_rules(a), korean=a.korean, normalize="ko" if a.korean else None)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["records"] and not report["invalid"] and not report["duplicate_ids"] else 1
        if a.command == "overlap":
            print(json.dumps(split_overlap(load(a.reference), load(a.candidate), normalize=a.normalize), indent=2))
            return 0
        if a.command == "convert":
            convert = to_openai if a.format == "openai" else to_anthropic
            export([convert(r) for r in load(a.input)], a.output)
            return 0
        if a.command == "validate":
            records, rules = load(a.input), _rules(a)
            report = [{"index": i, "issues": [asdict(x) for x in validate(r, rules=rules, korean=a.korean)]}
                      for i, r in enumerate(records)]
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
            out = {"records": rows, **_micro(rows)}
            if a.normalize:
                normalized = [{"id": key, **compare(ref[key], pred[key], normalize=a.normalize)} for key in ref]
                out["normalized_" + a.normalize] = _micro(normalized)
            print(json.dumps(out, indent=2))
            return 0
        tools, rules = None, _rules(a)
        if a.tools:
            with open(a.tools, encoding="utf-8") as f:
                tools = json.load(f)
        elif a.pack:
            tools = get_pack(a.pack)[0]
        else:
            raise ValueError("Give --tools or --pack")
        builder = DatasetBuilder(a.provider, model=a.model, language=a.language, base_url=a.base_url)
        if a.scenarios:
            with open(a.scenarios, encoding="utf-8") as f:
                scenarios = json.load(f)
            rows = builder.generate_from_scenarios(tools=tools, scenarios=scenarios, rules=rules, korean=a.korean,
                                                   min_distinct_tools=a.min_distinct_tools, attempts=a.attempts)
        else:
            brief = a.brief or (PACKS[a.pack].BRIEF if a.pack else None)
            if not brief:
                raise ValueError("Give --brief, --scenarios or --pack")
            rows = builder.generate(tools=tools, brief=brief, mode=a.mode, num_samples=a.num_samples,
                                    min_distinct_tools=a.min_distinct_tools, attempts=a.attempts,
                                    rules=rules, korean=a.korean)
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
