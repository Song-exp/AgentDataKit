# Changelog

## 0.3.0 — alpha (Korean kit)
- Grounding rules (`rules.py`): flag tool arguments that were not returned by an earlier source tool (`ungrounded_argument`) or that come before any source result (`missing_prerequisite`).
- Kakao tool pack (`packs/kakao.py`): blog search, place search and directions definitions with stricter schemas and a coordinate grounding rule. Definitions only; no API calls.
- Korean helpers (`korean.py`): Hangul ratio check, spacing/punctuation normalization, heuristic speech-level and expression-tag signals, `korean_report`.
- Korean normalization options for `compare`, `split_overlap` and `audit`.
- Scenario-driven generation (`generate_from_scenarios`) that keeps user turns fixed; grounding rules and Korean checks during generation.
- Upstage Solar provider through the OpenAI-compatible endpoint (`UPSTAGE_API_KEY`).
- CLI flags `--pack`, `--rules`, `--korean`, `--normalize`, `--scenarios`, `--provider upstage`.
- Fictional Kakao examples from four Korean scenarios, offline demo, Korean benchmark faults, tests, `README.ko.md`.

## 0.2.0 — alpha (published to PyPI on 2026-12-07)
- Dataset audit, tool coverage and exact normalized dialogue overlap.
- OpenAI and Anthropic message-shape exporters and optional Hugging Face local adapter.
- Fault-injection smoke benchmark, additional tests, manual Trusted Publishing workflow.

## 0.1.0 — alpha (not published to PyPI)
- Initial independent implementation of generation, validation, exact-call comparison and JSON/JSONL I/O.
- Offline example, provider mocks, CLI, tests and release-preparation metadata.
