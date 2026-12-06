import copy
import json
from types import SimpleNamespace as NS
import pytest
from agentdatakit import DatasetBuilder, GenerationError, validate, compare, load, export
from agentdatakit.cli import main
from agentdatakit.providers import OpenAIProvider, AnthropicProvider


@pytest.fixture
def row():
    return {"id":"r1", "language":"ko", "mode":"single_turn", "tools":[
        {"name":"lookup", "parameters":{"type":"object", "properties":{"q":{"type":"string"}},"required":["q"],"additionalProperties":False}},
        {"name":"count", "parameters":{"type":"object", "properties":{"n":{"type":"integer"}},"required":["n"],"additionalProperties":False}}],
        "messages":[{"role":"user","content":"검색하고 세어줘"},
            {"role":"assistant","tool_calls":[{"id":"a","name":"lookup","arguments":{"q":"책"}},{"id":"b","name":"count","arguments":{"n":2}}]},
            {"role":"tool","tool_call_id":"a","content":{"found":True}},
            {"role":"tool","tool_call_id":"b","content":2},
            {"role":"assistant","content":"완료"}]}


def codes(r):
    return {i.code for i in validate(r)}


def test_valid(row):
    assert validate(row) == []

@pytest.mark.parametrize("change,code", [
    (lambda r:r["messages"][1]["tool_calls"][0].update(name="nope"), "unknown_tool"),
    (lambda r:r["messages"][1]["tool_calls"][0].update(arguments={}), "schema_violation"),
    (lambda r:r["messages"][1]["tool_calls"][1].update(arguments={"n":True}), "schema_violation"),
    (lambda r:r["messages"][1]["tool_calls"][1].update(arguments={"n":2,"x":1}), "schema_violation"),
    (lambda r:r["messages"][1]["tool_calls"][1].update(arguments="{}"), "arguments_type"),
    (lambda r:r["messages"][1]["tool_calls"][1].update(id="a"), "call_id"),
    (lambda r:r["messages"].pop(2), "missing_result"),
    (lambda r:r["messages"][2].update(tool_call_id="bad"), "orphan_result"),
    (lambda r:r.update(mode="multi_turn"), "turn_count"),
    (lambda r:r["tools"][0].update(parameters={"$ref":"https://example.com/schema"}), "invalid_schema"),
    (lambda r:r["tools"][0].update(parameters={"$ref":"#/$defs/missing"}), "schema_resolution"),
    (lambda r:r["tools"][0].update(parameters={"type":"wrong"}), "invalid_schema"),
    (lambda r:r["messages"].pop(), "incomplete_dialogue"),
    (lambda r:r["messages"][0].update(content=""), "content"),
    (lambda r:r["tools"].append(r["tools"][0]), "duplicate_tool"),
])
def test_invalid(row, change, code):
    change(row)
    assert code in codes(row)


def test_multi(row):
    row["mode"]="multi_turn"
    row["messages"] += [{"role":"user","content":"감사합니다"},{"role":"assistant","content":"천만에요"}]
    assert validate(row)==[]


def test_evaluate(row):
    pred=copy.deepcopy(row)
    pred["messages"][1]["tool_calls"].reverse()
    assert compare(row,pred)["f1"]==1
    pred["messages"][1]["tool_calls"][0]["arguments"]["n"]=3
    assert compare(row,pred)["f1"]==0.5


def test_mismatched_id(row):
    pred=copy.deepcopy(row);pred["id"]="other"
    with pytest.raises(ValueError): compare(row,pred)

@pytest.mark.parametrize("ext",["json","jsonl"])
def test_io(row,tmp_path,ext):
    p=tmp_path/f"x.{ext}";export([row],p);assert load(p)==[row]
    assert "검색" in p.read_text(encoding="utf-8")

class Fake:
    def __init__(self, outputs): self.outputs=iter(outputs)
    def complete(self,prompt): return next(self.outputs)


def test_builder_retry(row):
    raw=json.dumps({"messages":row["messages"]})
    b=DatasetBuilder(Fake(["not json",raw]),language="ko")
    data=b.generate(tools=row["tools"],brief="fiction",min_distinct_tools=2)
    assert not validate(data[0]); assert data[0]["metadata"]["synthetic"]


def test_builder_reject_duplicate(row):
    raw=json.dumps({"messages":row["messages"]})
    b=DatasetBuilder(Fake([raw,raw]),language="ko")
    with pytest.raises(GenerationError): b.generate(tools=row["tools"],brief="fiction",num_samples=2,attempts=1)


def test_builder_reject_invalid(row):
    b=DatasetBuilder(Fake(["{}"]));
    with pytest.raises(GenerationError): b.generate(tools=row["tools"],brief="fiction",attempts=1)


def test_cli(row,tmp_path,capsys):
    p=tmp_path/"rows.jsonl";export([row],p)
    assert main(["validate",str(p)])==0
    assert json.loads(capsys.readouterr().out)["ok"]
    assert main(["evaluate",str(p),str(p)])==0
    assert json.loads(capsys.readouterr().out)["micro_f1"]==1
    export([row,row],p); assert main(["validate",str(p)])==1


def test_provider_openai_mock():
    client=NS(chat=NS(completions=NS(create=lambda **kw:NS(choices=[NS(message=NS(content="{}"))]))))
    assert OpenAIProvider("fake",client=client).complete("hi")=="{}"


def test_provider_anthropic_mock():
    client=NS(messages=NS(create=lambda **kw:NS(content=[NS(type="text",text="{}")])) )
    assert AnthropicProvider("fake",client=client).complete("hi")=="{}"
