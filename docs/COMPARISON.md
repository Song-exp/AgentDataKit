# Scope and positioning

AgentDataKit targets a small, offline, provider-neutral structural quality gate for tool-call records. It complements, rather than replaces, larger synthesis frameworks.

- ToolACE: research pipeline and dataset for tool-learning data (https://arxiv.org/abs/2409.00920).
- NeMo Data Designer: orchestration framework for scalable synthetic data, including tool use and MCP (https://docs.nvidia.com/nemo/datadesigner/).
- distilabel: synthetic data and AI-feedback pipeline framework (https://docs.argilla.io/latest/getting_started/faq/).

AgentDataKit focuses on schema checks, call/result integrity, exact normalized dialogue overlap, tool coverage and provider-shaped exports. This is a design choice, not a claim that alternatives lack these features or that AgentDataKit outperforms them. Structural validation and fault injection do not establish factual correctness, training effectiveness or model performance.
