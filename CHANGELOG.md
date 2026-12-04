# Changelog

## Unreleased

- Add optional native Ambit verification before committing an exported package.
- Reproduce the UCI HAR protocol on Ubuntu x86_64 and preserve platform-dependent selection outcomes.

- Add a reproducible UCI HAR feature-classifier experiment with direct ORT baselines and negative results.
- Add explicit labeled classification evaluation with accuracy, F1 and confusion matrices.
- Extend synthetic architecture fixtures to residual temporal convolution, LSTM and attention.
- Add runtime diagnostics and a single-command synthetic optimization/evaluation workflow.
- Harden model/archive boundaries, batch-row quality checks and CLI failure handling.

- Add installation, CLI, benchmarking, troubleshooting and Ambit integration guides.
- Add issue templates, a pull request checklist and clean-wheel smoke testing in CI.
- Build the Kerneloom project website and machine-readable project information.

## 0.1.0a1 — initial repository implementation

The version identifies an alpha source tree; it does not imply a PyPI release.

- Inspect bounded fixed-shape ONNX model and dataset contracts.
- Run ORT dynamic INT8 and static QDQ recipes with bounded node exclusions.
- Select candidates under fidelity and resource constraints and retain failed-candidate evidence.
- Produce HTML/JSON experiment reports and evaluate independent examples.
- Export compatible model packages for Ambit native validation.
- Include seeded, untrained MLP/Conv fixtures and behavioral tests.

### Deployment budget follow-up

- Add explicit classification selection gates, latency/size budgets and repeated timing.
- Add optional FP16 weight storage with FP32 compute restoration; no new kernel claim.
- Publish all six DSADS baseline and storage-follow-up runs, including one held-out latency-budget miss.
