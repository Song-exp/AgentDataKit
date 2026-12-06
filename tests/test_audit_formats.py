from copy import deepcopy
import json
import pytest
from agentdatakit import audit, split_overlap, to_openai, to_anthropic, to_huggingface
from test_core import row


def test_audit(row):
    other = deepcopy(row)
    other["id"] = "r2"
    other["messages"][0]["content"] += " "
    bad = deepcopy(row)
    bad["messages"][1]["tool_calls"][0]["name"] = "missing"
    report = audit([row, other, bad])
    assert report["valid"] == 2 and report["invalid"] == 1
    assert report["duplicate_ids"] == ["r1"]
    assert report["duplicate_dialogue_records"] == 1
    assert report["issue_counts"]["unknown_tool"] == 1
    assert report["tool_call_counts"] == {"lookup": 2, "count": 2}


def test_empty():
    assert audit([])["records"] == 0
    assert split_overlap([], [])["overlap_rate"] == 0


def test_overlap(row):
    second = deepcopy(row)
    second["messages"][0]["content"] += "   "
    third = deepcopy(row)
    third["messages"][0]["content"] = "different"
    assert split_overlap([row], [second, third])["overlap_rate"] == 0.5


def test_openai(row):
    converted = to_openai(row)
    assert converted["tools"][0]["function"]["name"] == "lookup"
    assert json.loads(converted["messages"][1]["tool_calls"][0]["function"]["arguments"]) == {"q": "책"}
    assert converted["messages"][2]["tool_call_id"] == "a"


def test_anthropic(row):
    converted = to_anthropic(row)
    assert converted["messages"][1]["content"][0]["type"] == "tool_use"
    assert [x["tool_use_id"] for x in converted["messages"][2]["content"]] == ["a", "b"]
    assert converted["messages"][3]["role"] == "assistant"


@pytest.mark.parametrize("convert", [to_openai, to_anthropic])
def test_invalid_conversion(row, convert):
    row["messages"].pop()
    with pytest.raises(ValueError):
        convert(row)


def test_hf(row):
    pytest.importorskip("datasets")
    ds = to_huggingface([row])
    assert json.loads(ds[0]["record_json"]) == row
