# Releasing

PyPI Trusted Publishing is set up for project `agentdatakit`, repository Song-exp/AgentDataKit, workflow `release.yml`, environment `pypi`. No API key is stored.

1. Set the new version in `pyproject.toml` and `src/agentdatakit/__init__.py`, and update `CHANGELOG.md` and the README status line. PyPI never accepts the same version twice.
2. Merge to `main` and confirm CI passes.
3. In Actions > Publish to PyPI, run the workflow on `main` with input `PUBLISH`. It tests, builds and checks the package before publishing.
4. Install the published version in a clean environment and run an example.
5. Optionally create a GitHub release with the same notes.

Do not publish credentials or private data. A release is confirmed only when PyPI lists the version.

Guide: https://docs.pypi.org/trusted-publishers/
