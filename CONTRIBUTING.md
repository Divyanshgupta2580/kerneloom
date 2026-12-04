# Contributing

Use Python 3.12+, `uv sync --locked --group dev`, `uv run pytest`, and `uv run ruff check src tests`.
Add behavioral tests for new transforms, failure paths and contract changes. Keep baseline
settings fair and disclose data exposure, environment and unsupported cases in reports.

Do not add pretrained weights or participant recordings to Git. Do not call synthetic fixture
results real-world benchmarks. New adapters need input semantics, asset licenses, numerical
reference cases and a bounded integration example. Discuss public API changes in an issue
once the project repository is published. No contribution agreement beyond the project license.
