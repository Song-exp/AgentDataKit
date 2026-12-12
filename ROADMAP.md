# Roadmap

## v0.1.0 — alpha
- Provider-neutral conversation schema, structural validation and JSONL export
- Optional model adapters and custom provider protocol
- Exact-call comparison, offline example, tests and CI configuration

## Before first public release
- Confirm project/package name availability, maintainership and licensing provenance
- Run GitHub Actions and live smoke tests against authorized provider accounts
- Build and inspect distribution; verify on TestPyPI and publish only after owner approval

## Next milestones (not implemented)
- OpenAI/Anthropic transcript import and export, pluggable validation rules
- Reproducible benchmark with original synthetic reference data and human review
- Better generation diversity and provenance, Hugging Face export, provider failure handling
- Gather real user feedback and maintain public issues, changelogs and contributor reviews

Adoption goals are aspirational, not current metrics. Do not fabricate dependents, stars, downloads or contributors.

## v0.2.0 alpha
- Added offline audit, exact split overlap, provider exports and local Hugging Face adapter.
- Added a manual release workflow; registration and release verification still pending.
- Next: provider imports, semantic leakage checks, multilingual evaluation and independent user feedback.

## v0.3.0 alpha — Korean kit
- Added grounding rules, a Kakao tool pack, Korean text checks and normalization, scenario-driven generation and an Upstage provider.
- Not yet done: live generation runs with Solar or other models and published pass/retry statistics; more Korean packs (Naver search, public data portal); human review of Korean speech-level heuristics.
