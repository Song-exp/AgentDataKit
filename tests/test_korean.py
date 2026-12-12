from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace as NS
import pytest
from agentdatakit import (DatasetBuilder, GenerationError, GroundingRule, audit, check_rules, compare,
                          detect_tags, get_pack, hangul_ratio, korean_report, load, load_rules,
                          normalize_ko, speech_level, split_overlap, validate, validate_korean)
from agentdatakit.cli import main
from agentdatakit.providers import UpstageProvider

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "kakao"
TOOLS, RULES = get_pack("kakao")


@pytest.fixture
def gold():
    return load(EXAMPLES / "gold.jsonl")


def _directions(record):
    for m in record["messages"]:
        for c in m.get("tool_calls") or []:
            if c["name"] == "kakao_map_directions":
                return c
    raise AssertionError("no directions call")


class Replay:
    def __init__(self, outputs):
        self.outputs, self.prompts = iter(outputs), []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return next(self.outputs)


def raw(record):
    return json.dumps({"messages": record["messages"]}, ensure_ascii=False)


# --- Korean text helpers -------------------------------------------------------

def test_hangul_ratio():
    assert hangul_ratio("제주국제공항") == 1.0
    assert hangul_ratio("abc") == 0.0
    assert hangul_ratio("123 !!") == 0.0
    assert hangul_ratio("강남 station") == pytest.approx(2 / 9)


def test_normalize_ko():
    assert normalize_ko("제주 국제공항!") == normalize_ko("제주국제공항") == "제주국제공항"
    assert normalize_ko(3) == 3


@pytest.mark.parametrize("sentence,level", [
    ("알려주세요", "polite"), ("확인했습니다.", "polite"), ("얼마예요?", "polite"),
    ("알려줘", "plain"), ("그 식당 맞아?", "plain"), ("OK", "unknown"), ("", "unknown"),
])
def test_speech_level(sentence, level):
    assert speech_level(sentence) == level


def test_detect_tags(gold):
    tags = detect_tags(gold[2])
    assert {"deixis", "landmark", "cost_or_distance"} <= set(tags)
    assert "relative_time" in detect_tags({"messages": [{"role": "user", "content": "내일 오후 3시에 갈래"}]})


def test_validate_korean(gold):
    row = deepcopy(gold[0])
    assert validate_korean(row) == []
    row["messages"][0]["content"] = "Find a restaurant please"
    assert [i.code for i in validate_korean(row)] == ["low_hangul_ratio"]
    assert "low_hangul_ratio" in {i.code for i in validate(row, korean=True)}
    row["language"] = "en"
    assert validate_korean(row) == []


def test_korean_report_mixed_levels(gold):
    row = deepcopy(gold[2])
    row["messages"][4]["content"] = "그 식당 좌표를 알려주세요."
    report = korean_report([row])
    assert report["speech_level_mixed_records_estimate"] == 1
    assert report["korean_records"] == 1


# --- Grounding rules -----------------------------------------------------------

def test_gold_passes_pack_rules(gold):
    assert len(gold) == 4
    for row in gold:
        assert validate(row, rules=RULES, korean=True) == []


def test_fabricated_coordinate(gold):
    row = deepcopy(gold[0])
    _directions(row)["arguments"]["destination_x"] = "126.50000"
    assert validate(row) == []
    assert [i.code for i in check_rules(row, RULES)] == ["ungrounded_argument"]


def test_missing_prerequisite(gold):
    row = deepcopy(gold[1])
    directions = _directions(row)
    row["messages"] = [row["messages"][0],
                       {"role": "assistant", "content": None, "tool_calls": [directions]},
                       {"role": "tool", "tool_call_id": directions["id"], "content": {"fictional": True}},
                       {"role": "assistant", "content": "끝"}]
    codes = [i.code for i in validate(row, rules=RULES)]
    assert codes.count("missing_prerequisite") == 4


def test_numeric_grounding():
    tools = [{"name": "find", "parameters": {"type": "object", "properties": {}}},
             {"name": "use", "parameters": {"type": "object", "properties": {"v": {"type": "string"}}}}]
    row = {"id": "n", "language": "ko", "mode": "single_turn", "tools": tools, "messages": [
        {"role": "user", "content": "찾아서 써줘"},
        {"role": "assistant", "tool_calls": [{"id": "a", "name": "find", "arguments": {}}]},
        {"role": "tool", "tool_call_id": "a", "content": {"value": 12.5}},
        {"role": "assistant", "tool_calls": [{"id": "b", "name": "use", "arguments": {"v": "12.50"}}]},
        {"role": "tool", "tool_call_id": "b", "content": "ok"},
        {"role": "assistant", "content": "완료"}]}
    rules = [{"tool": "use", "args": ["v"], "from": ["find"]}]
    assert validate(row, rules=rules) == []


@pytest.mark.parametrize("bad", [{"tool": "", "args": ["a"], "from": ["b"]},
                                 {"tool": "x", "args": [], "from": ["b"]},
                                 {"tool": "x", "args": ["a"]}, "nope"])
def test_bad_rules(bad):
    with pytest.raises(ValueError):
        load_rules([bad])


def test_rule_roundtrip():
    rule = GroundingRule("t", ("a",), ("s",))
    assert load_rules([rule.to_dict()]) == [rule]


def test_unknown_pack():
    with pytest.raises(ValueError):
        get_pack("missing")


# --- Normalized comparison and overlap ----------------------------------------

def test_compare_normalize(gold):
    spaced = deepcopy(gold[0])
    spaced["messages"][3]["tool_calls"][1]["arguments"]["query"] = "제주 국제공항"
    assert compare(gold[0], spaced)["f1"] < 1
    assert compare(gold[0], spaced, normalize="ko")["f1"] == 1
    with pytest.raises(ValueError):
        compare(gold[0], spaced, normalize="xx")


def test_overlap_and_audit_normalize(gold):
    copy_ = deepcopy(gold[0])
    copy_["id"] = "copy"
    copy_["messages"][0]["content"] = copy_["messages"][0]["content"].replace("제주국제공항", "제주 국제공항")
    assert split_overlap([gold[0]], [copy_])["overlap_rate"] == 0
    assert split_overlap([gold[0]], [copy_], normalize="ko")["overlap_rate"] == 1
    report = audit([gold[0], copy_], korean=True, normalize="ko")
    assert report["duplicate_dialogue_records"] == 1 and "korean" in report
    assert audit([gold[0], copy_])["duplicate_dialogue_records"] == 0


# --- Generation ----------------------------------------------------------------

def test_generate_from_scenarios(gold):
    scenarios = json.loads((EXAMPLES / "scenarios.json").read_text(encoding="utf-8"))
    provider = Replay([raw(r) for r in gold])
    rows = DatasetBuilder(provider, language="ko").generate_from_scenarios(
        tools=TOOLS, scenarios=scenarios, rules=RULES, korean=True, min_distinct_tools=3)
    assert [r["id"] for r in rows] == ["kakao-s1", "kakao-s2", "kakao-m1", "kakao-m2"]
    assert rows[2]["mode"] == "multi_turn" and rows[2]["metadata"]["scenario_id"] == "kakao-m1"
    assert "grounding_rules" in provider.prompts[0] and "user_messages_in_order" in provider.prompts[0]


def test_scenario_user_mismatch(gold):
    scenarios = [{"type": "single_turn", "user_query": "다른 질문이야", "follow_up_queries": []}]
    with pytest.raises(GenerationError):
        DatasetBuilder(Replay([raw(gold[0])]), language="ko").generate_from_scenarios(
            tools=TOOLS, scenarios=scenarios, attempts=1)


@pytest.mark.parametrize("scenario", [
    {"type": "single_turn", "user_query": "질문", "follow_up_queries": ["후속"]},
    {"type": "multi_turn", "user_query": "질문", "follow_up_queries": []},
    {"type": "other", "user_query": "질문"},
    {"type": "single_turn", "user_query": " "},
])
def test_bad_scenarios(scenario):
    with pytest.raises(ValueError):
        DatasetBuilder(Replay([]), language="ko").generate_from_scenarios(tools=TOOLS, scenarios=[scenario])


def test_generate_retries_on_ungrounded(gold):
    bad = deepcopy(gold[0])
    _directions(bad)["arguments"]["origin_y"] = "33.00000"
    provider = Replay([raw(bad), raw(gold[0])])
    rows = DatasetBuilder(provider, language="ko").generate(tools=TOOLS, brief="가상 맛집 길찾기", rules=RULES)
    assert len(rows) == 1 and "ungrounded_argument" in provider.prompts[1]


# --- Upstage provider ----------------------------------------------------------

def test_upstage_provider_mock():
    client = NS(chat=NS(completions=NS(create=lambda **kw: NS(choices=[NS(message=NS(content="{}"))]))))
    assert UpstageProvider("solar-model", client=client).complete("hi") == "{}"


def test_upstage_requires_key(monkeypatch):
    monkeypatch.delenv("UPSTAGE_API_KEY", raising=False)
    with pytest.raises(ValueError):
        UpstageProvider("solar-model")


# --- CLI -----------------------------------------------------------------------

def test_cli_korean(gold, tmp_path, capsys):
    path = str(EXAMPLES / "gold.jsonl")
    assert main(["validate", path, "--pack", "kakao", "--korean"]) == 0
    capsys.readouterr()
    bad = deepcopy(gold)
    _directions(bad[0])["arguments"]["destination_y"] = "33.40000"
    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in bad), encoding="utf-8")
    assert main(["validate", str(bad_path)]) == 0
    assert main(["validate", str(bad_path), "--pack", "kakao"]) == 1
    capsys.readouterr()
    assert main(["audit", path, "--pack", "kakao", "--korean"]) == 0
    assert json.loads(capsys.readouterr().out)["korean"]["korean_records"] == 4
    assert main(["evaluate", path, path, "--normalize", "ko"]) == 0
    assert json.loads(capsys.readouterr().out)["normalized_ko"]["micro_f1"] == 1
    assert main(["overlap", path, path, "--normalize", "ko"]) == 0
    capsys.readouterr()
    rules_file = tmp_path / "rules.json"
    rules_file.write_text(json.dumps([r.to_dict() for r in RULES]), encoding="utf-8")
    assert main(["validate", str(bad_path), "--rules", str(rules_file)]) == 1
    capsys.readouterr()
    assert main(["generate", "--provider", "openai", "--model", "m", "--output", str(tmp_path / "o.jsonl")]) == 2
