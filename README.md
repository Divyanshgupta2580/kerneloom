# Kerneloom

**Measured ONNX optimization for sensor models.**

[![Checks](https://github.com/lab-ambient/kerneloom/actions/workflows/ci.yml/badge.svg)](https://github.com/lab-ambient/kerneloom/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-46694f.svg)](LICENSE)

Kerneloom is an open-source toolkit from **Lab Ambient** for running bounded INT8 quantization
experiments on existing ONNX sensor encoders. It compares each candidate with an optimized
FP32 baseline, checks output fidelity, and selects a smaller or faster model only when your
quality constraints pass. No model training or GPU is required for the included workflow.

[Website](https://lab-ambient.github.io/kerneloom/) · [Documentation](docs/README.md) ·
[Quick start](#quick-start) · [FAQ](docs/faq.md) · [Roadmap](docs/roadmap.md)

**Status: experimental alpha.** The quick-start models are synthetic, untrained fixtures.
A separate [UCI HAR case study](experiments/uci-har/README.md) trains a small feature classifier
on real data and reports accuracy, size and latency. Default numerical gates reject its INT8
candidates; their smaller files do not deliver a speedup on the tested CPU. Pretrained sensor
encoder validation and production support remain future work. See the [validation record](docs/validation.md).

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. The locked source
workflow uses Python 3.12; `uv` can provision it. Commands run locally, without accounts or API keys.

```sh
git clone https://github.com/lab-ambient/kerneloom.git
cd kerneloom
uv sync --locked --python 3.12
uv run kerneloom doctor
uv run kerneloom demo --run --out artifacts/first-run
```

Open **`artifacts/first-run/run/report.html`** in a browser. The command generates a seeded
synthetic model and separate data splits, runs real quantization experiments, and evaluates
the selected graph on held-out examples when selection succeeds. Use a fresh output directory
each time; existing experiments are never overwritten.

There is no published PyPI release yet. For a standard virtual environment, see
[installation](docs/getting-started.md#install-with-pip-from-source).

## What you get

| Stage | Behavior | Artifact |
|---|---|---|
| Inspect | Validate fixed shapes, tensor types and supported graph structure | JSON model summary |
| Optimize | Try dynamic INT8, static QDQ and bounded node exclusions | Candidate ONNX graphs |
| Compare | Measure numerical fidelity, graph bytes and warmed CPU latency | JSON and HTML report |
| Select | Require exact discrete outputs, numeric thresholds and objective improvement | `selected.onnx`, when feasible |
| Evaluate | Compare against FP32 on independent examples; optionally supply class labels | JSON fidelity and classification metrics |
| Export | Package compatible graphs for Ambit Runtime | Model package with conformance cases |

If nothing meets the constraints, the result is `no_feasible_candidate`. Kerneloom preserves
the reference and reports the failed experiments; it does not silently weaken thresholds.

## Optimize your own encoder

Prepare a self-contained ONNX graph and separate calibration, validation and test manifests.
The [dataset contract](docs/data-contract.md) defines exact tensor shapes, dtypes and group IDs.
Preprocessing must already match your model: Kerneloom does not infer physical units,
resample streams or align clocks.

```sh
uv run kerneloom inspect encoder.onnx
uv run kerneloom optimize \
  --model encoder.onnx \
  --calibration data/calibration.json \
  --validation data/validation.json \
  --out artifacts/encoder-run
```

The input graph stays unchanged. On a successful selection, evaluate independently:

```sh
uv run kerneloom evaluate \
  --reference encoder.onnx \
  --model artifacts/encoder-run/selected.onnx \
  --data data/test.json --run artifacts/encoder-run
```

Use `--run` to check model identity and detect reused development groups, sample IDs and
identical input records. The [CLI reference](docs/cli.md) covers settings and exit behavior.

## Where it fits

```text
Your trained encoder + representative windows
                    │
                    ▼
            Kerneloom experiments
    quantization · quality gates · reports
                    │
                    ▼
             Optimized ONNX graph
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
  Your ONNX Runtime app    Optional Ambit package
```

Kerneloom uses [ONNX Runtime's quantization tools](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
Its contribution is the bounded experiment workflow, calibration selection, quality gates,
provenance and reports. It is not a new quantization algorithm or an inference runtime.

[Ambit](https://github.com/lab-ambient/ambit) handles model packages and inference.
Kerneloom handles offline optimization. The Python toolchain does not become a deployment
dependency: use the resulting graph in a compatible runtime. Read the
[Ambit integration guide](docs/ambit.md) before exporting.

## Supported today

- Fixed-shape, self-contained ONNX graphs using stock operators; float32, bool and int64 bindings.
- CPUExecutionProvider; dynamic INT8 MatMul/Gemm and static QDQ INT8 MatMul/Gemm/Conv recipes.
- Random and amplitude/boolean-coverage-stratified calibration, plus single-node exclusions.
- Per-condition fidelity, exact discrete-output comparison, graph size and warmed p50/p95 timing.
- Optional labeled classification evaluation with explicit score bindings and per-class metrics.
- Split contamination checks, failed-candidate records and reproducible settings/hashes.

The [model coverage guide](docs/models.md) and [compatibility table](docs/getting-started.md#compatibility) list limits. Fidelity is not task
accuracy. Latency is local, order-sensitive and excludes preprocessing/loading; model size is
not peak memory. No broad speedup claim is made. Keep a labeled, independent evaluation for
your actual use case.

## Contribute

```sh
uv sync --locked --group dev
uv run pytest
uv run ruff check src tests
uv run ruff format --check src tests
uv build
```

Start with [CONTRIBUTING.md](CONTRIBUTING.md). For help, see [SUPPORT.md](SUPPORT.md);
report security issues privately through [SECURITY.md](SECURITY.md).
Code is [Apache-2.0](LICENSE). Third-party models and datasets retain their own licenses.
