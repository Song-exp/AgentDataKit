# AgentDataKit

Generate, validate, and compare synthetic tool-call datasets for AI agents, with Korean tool packs and argument grounding checks. Your data stays in one provider-neutral format.

**Status:** 0.3.1 alpha on PyPI. Live-provider generation has not been verified yet.

한국어 문서: [README.ko.md](README.ko.md)

## Why

Tool-call training examples can look valid while calling unknown functions, passing invalid or invented arguments, breaking result IDs, or skipping turns. AgentDataKit is a quality gate for synthetic dialogues: it checks structure, checks where arguments come from, adds Korean-language checks, and compares tool calls exactly. It never executes the tools described in your dataset.

## Install

Python 3.10+.

```bash
pip install agentdatakit                 # validation, audit, evaluation, Korean checks
pip install "agentdatakit[openai]"       # + OpenAI and Upstage Solar generation
pip install "agentdatakit[anthropic]"    # + Anthropic generation
pip install "agentdatakit[huggingface]"  # + local Hugging Face Dataset export
```

## Quick start (offline, no API key)

The example files live in the repository:

```bash
git clone https://github.com/Song-exp/AgentDataKit.git
cd AgentDataKit
pip install .
python examples/kakao/run_offline.py
agentdatakit validate examples/kakao/gold.jsonl --pack kakao --korean
agentdatakit audit examples/kakao/gold.jsonl --pack kakao --korean
```

The demo shows four Korean Kakao records passing all checks, an invented coordinate caught by a grounding rule, a spacing variant that fails strict comparison but matches with Korean normalization, scenario-driven generation with a replaying stand-in model, and a Korean dataset report. `python examples/offline_demo.py` runs a smaller English example.

## Record format

Every record has a unique `id`, `language`, `mode` (`single_turn` or `multi_turn`), a list of tool definitions and a message list. User and assistant text is visible conversational content, not private reasoning. Tool results may be any JSON value and must answer exactly one earlier unresolved call.

```json
{
  "id": "example-1", "language": "en", "mode": "single_turn",
  "tools": [{"name":"lookup","parameters":{"type":"object","properties":{"q":{"type":"string"}},"required":["q"]}}],
  "messages": [
    {"role":"user","content":"Find a fictional book."},
    {"role":"assistant","tool_calls":[{"id":"c1","name":"lookup","arguments":{"q":"Clouds"}}]},
    {"role":"tool","tool_call_id":"c1","content":{"found":true}},
    {"role":"assistant","content":"Found it."}
  ]
}
```

## Features

### Structural validation

- JSON Schema Draft 2020-12 argument validation, including required fields and nested types; remote references are disallowed.
- Declared tool names, unique call IDs, matching results, conversation order, a complete final response and user-turn counts per mode.
- Duplicate record IDs are reported; the CLI exits nonzero on invalid input.

### Grounding rules

A grounding rule says that an argument must copy a value returned earlier by a source tool. Directions that take coordinates, for example, should only receive coordinates returned by a place search.

```python
from agentdatakit import validate, get_pack
tools, rules = get_pack("kakao")
issues = validate(record, rules=rules)
```

| Code | Meaning |
|---|---|
| `ungrounded_argument` | The value does not appear in any earlier result of the source tools |
| `missing_prerequisite` | The tool was called before any source tool returned a result |

Matching is exact (numbers by value), so rounded or truncated values fail on purpose. Custom rules use JSON: `[{"tool": "...", "args": ["..."], "from": ["..."]}]`, passed with `--rules FILE`.

### Kakao tool pack

`--pack kakao` provides three tool definitions with strict schemas and a coordinate grounding rule: blog search, place search (name to coordinates) and car directions (coordinates only). The pack contains definitions only and never calls Kakao APIs. Example records use fictional places and results.

### Korean checks

- Hangul ratio: Korean records whose user messages are mostly not Hangul get `low_hangul_ratio` (`--korean`).
- Normalization: comparison that ignores spacing and punctuation ("제주 국제공항" equals "제주국제공항"), used for evaluation, duplicates and overlap.
- Speech level: polite/plain endings per user sentence and records that mix them (an estimate).
- Expression tags: deixis ("그 식당"), relative time ("내일 오후"), landmarks ("강남역 11번 출구"), cost or distance questions.

These are heuristics for review, not linguistic guarantees.

### Evaluation

Exact-call micro precision, recall and F1, matching call names and canonical JSON arguments by user turn and assistant call step. Calls in one parallel batch are unordered; repeated calls are counted. `--normalize ko` adds a score computed after Korean normalization next to the strict score.

### Audit, overlap and export

- `audit`: invalid records, duplicate IDs, duplicate dialogues, language and mode distribution, declared versus used tools, and Korean signals with `--korean`.
- `overlap`: exact normalized user-dialogue matches between two datasets (train/eval leakage). Paraphrases are not detected.
- `convert`: OpenAI or Anthropic message shapes. These are message-shape conversions, not verified fine-tuning jobs.
- `to_huggingface(records)`: a local Dataset with records stored as JSON strings. Nothing is uploaded.

### Generation

```python
import os
from agentdatakit import DatasetBuilder, get_pack, export

tools, rules = get_pack("kakao")
builder = DatasetBuilder("upstage", model=os.environ["MODEL_ID"], language="ko")
rows = builder.generate(tools=tools, brief="Fictional restaurant and taxi questions",
                        mode="multi_turn", num_samples=5, rules=rules, korean=True)
export(rows, "train.jsonl")
```

- `generate_from_scenarios(tools=..., scenarios=...)` keeps user turns fixed to your scenario text (`type`, `user_query`, `follow_up_queries`, `task_description`) and lets the model fill assistant and tool turns.
- Outputs that fail validation, grounding rules or Korean checks are retried with the failure reasons added to the prompt. Duplicate user dialogues in a batch are rejected.
- Providers: `"openai"` (chat completions, including compatible endpoints via `base_url`), `"upstage"` (Solar through its OpenAI-compatible endpoint, `UPSTAGE_API_KEY`), `"anthropic"`, or any object with `complete(prompt: str) -> str`. Model IDs are always explicit. Requests may incur charges; the test suite makes no paid calls.

## CLI

```bash
agentdatakit validate data.jsonl [--pack kakao] [--rules rules.json] [--korean]
agentdatakit audit data.jsonl [--pack kakao] [--korean]
agentdatakit evaluate gold.jsonl prediction.jsonl [--normalize ko]
agentdatakit overlap train.jsonl eval.jsonl [--normalize ko]
agentdatakit convert data.jsonl out.jsonl --format openai|anthropic
agentdatakit generate --provider upstage --model "$MODEL_ID" --pack kakao \
  --scenarios examples/kakao/scenarios.json --language ko --korean --output kakao.jsonl
```

## Limitations

Structural and grounding checks do not establish factual truth, tool-result correctness, semantic relevance, safe behavior, training effectiveness or benchmark performance. Model outputs are synthetic, not execution traces; review them before use. Grounding rules accept exact copies only and do not handle unit conversions or computed values. The evaluator is an independent implementation and is not BFCL. Provider adapters are mock-tested; live compatibility and rate limits need user testing. JSON Schema input should be trusted, because adversarial schemas can consume resources. Never send secrets or restricted data to an external model.

## Development

```bash
pip install -e ".[dev]"
python -m pytest -q
python benchmarks/structural_checks.py
python -m build && python -m twine check dist/*
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [ROADMAP.md](ROADMAP.md), [SECURITY.md](SECURITY.md), [scope comparison](docs/COMPARISON.md) and [release steps](docs/RELEASING.md). This independent implementation contains no copied competition baseline code or sample data. The MIT license covers this package only; dependencies keep their own licenses.
