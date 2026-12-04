# Contributing to Kerneloom

Contributions are welcome through issues and pull requests. The current focus is a reliable,
measurable offline optimization workflow, with honest boundaries around demonstrated results.
Discuss broad API changes, new dependencies and pretrained-model adapters in an issue first.

## Local development

```sh
git clone https://github.com/lab-ambient/kerneloom.git
cd kerneloom
uv sync --locked --group dev --python 3.12
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv build
```

Use a fresh output directory when exercising examples. CI also installs the built wheel into
a clean environment and runs the demo workflow. Add behavioral tests for regressions, failure
paths and contract changes; avoid tests that only restate the implementation.

## What makes a useful pull request

Explain the concrete problem, resulting behavior and how you verified it. Update the relevant
CLI or data-contract documentation. Include the failure mode for a fix, and preserve existing
reports and caller data. Keep changes focused enough to review without unrelated formatting.

New recipes must preserve a fair baseline, log failures and explain which operators/backend
profiles they support. A new adapter needs preprocessing semantics, asset licenses and
provenance, numerical reference cases, an independent data split and a bounded example.
Do not add pretrained weights, recordings, credentials or private identifiers to Git.

## Evidence and communication

Use synthetic fixtures for deterministic software tests. Label them as synthetic in prose and
figures. Real performance claims need the environment, baseline, split policy, graph hashes
and reproducible measurement procedure. Numerical fidelity is not task accuracy.

Be respectful and specific in reviews: discuss behavior and evidence, keep feedback actionable,
and welcome reproducible disagreement. Maintainers may close abusive or irrelevant threads.
Contributions are licensed under the repository's Apache-2.0 license; no separate CLA is required.
For vulnerabilities, follow [SECURITY.md](SECURITY.md) instead of a public issue.
