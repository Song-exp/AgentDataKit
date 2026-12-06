# Release checklist

1. Confirm ownership/availability of the normalized PyPI name agentdatakit. Do not upload to a project belonging to someone else.
2. Log into https://pypi.org/manage/account/publishing/ and create a pending publisher: project agentdatakit, owner Song-exp, repository AgentDataKit, workflow release.yml, environment pypi.
3. In GitHub Settings > Environments create pypi, restrict deployment to main, and require maintainer approval if available. No API key is required.
4. Check CI, review source and build outputs, and confirm the version has not already been published.
5. In Actions > Publish to PyPI, run workflow on main with input PUBLISH. Verify the publish job succeeded and the package is listed on PyPI.
6. Install the published version in a clean environment and verify the example. Create a GitHub release with accurate changelog.

Do not publish credentials or private data. A failed registration or a taken package name requires resolution before release. No release is claimed until the registry confirms it.

Official guide: https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/
