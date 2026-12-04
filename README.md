# Kerneloom

**Measured optimization for sensor models. By Lab Ambient.**

Kerneloom runs bounded ONNX quantization experiments, checks representation fidelity and
selects a smaller or faster candidate only when it meets explicit quality constraints.
It is independent of Ambit, with a conservative optional model-package bridge.

**Experimental alpha.** The included examples are random, untrained synthetic graphs.
They demonstrate functioning software, not pretrained sensor understanding, task accuracy,
clinical validity or general performance gains. No pretrained third-party weights are bundled.

## Quick start

Python 3.12+ and [uv](https://docs.astral.sh/uv/) are required for this source workflow.

```sh
uv sync --locked
uv run kerneloom demo --out artifacts/demo
uv run kerneloom inspect artifacts/demo/model.onnx
uv run kerneloom optimize \
  --model artifacts/demo/model.onnx \
  --calibration artifacts/demo/calibration.json \
  --validation artifacts/demo/validation.json \
  --out artifacts/run
```

Open `artifacts/run/report.html`. `report.json` contains full per-condition metrics,
calibration sample IDs, graph hashes, failed candidates, settings and environment.
Existing outputs are never overwritten. Use a new output directory for each run.

If a candidate passes and improves the chosen resource objective, `selected.onnx` is created.
Otherwise the result is `no_feasible_candidate`; the original reference is preserved.

```sh
uv run kerneloom evaluate \
  --reference artifacts/demo/model.onnx --model artifacts/run/selected.onnx \
  --data artifacts/demo/test.json --run artifacts/run
```

Only execute that command if selection succeeded. Evaluation does not modify or reselect the model.
For another graph family, run `demo --architecture conv` in a new directory.

## What works

- Local, self-contained ONNX graphs with bounded fixed-shape inputs/outputs.
- float32, bool and int64 bindings; CPUExecutionProvider execution.
- Dynamic INT8 MatMul/Gemm and static QDQ INT8 MatMul/Gemm/Conv candidates.
- Random and deterministic amplitude/boolean-coverage-stratified calibration.
- Bounded single-node precision exclusions: a simple search baseline, not a novel optimizer.
- Per-condition output fidelity, exact discrete/validity comparison, warmed p50/p95 timing.
- Strict group/ID/duplicate-input separation between calibration and validation.
- Standalone JSON/HTML reports and an optional Ambit 0.2 package export.

All candidates, including FP32, use ORT's standard runtime graph optimizations.
Latency is measured locally, in fixed candidate order; it excludes preprocessing and loading.
Small differences may be noise. No energy/RSS measurements or task-specific heads are implemented.

## Use your own model

See [data contract](docs/data-contract.md) and [architecture](docs/architecture.md).
Export your existing encoder to the supported ONNX profile using its verified preprocessing.
Kerneloom does not automatically adapt units, resample sensors, align clocks or download weights.
Use only checkpoints you are entitled to use. ONNX execution is not a sandbox.

Provide `--settings settings.json` to optimize:

```json
{
  "calibration_count": 32,
  "seed": 0,
  "max_candidates": 6,
  "max_relative_l2": 0.1,
  "min_cosine": 0.99,
  "objective": "size",
  "repeats": 100,
  "warmup": 10,
  "threads": 1
}
```

Objective is `size` or `latency`. Quality checks use the worst example and float output,
plus exact agreement for all non-floating outputs. Cosine similarity is not calibrated
confidence or downstream accuracy. The defaults are illustrative, not universal safe thresholds.
Validation is used for selection; keep a genuinely independent test set.

## Ambit integration

```sh
uv run kerneloom export-ambit \
  --model artifacts/run/selected.onnx --cases artifacts/demo/test.json \
  --out artifacts/package
ambit validate artifacts/package
```

The bridge requires standard ONNX opset 18, float32 `values` and bool `valid` outputs,
float32/bool inputs, and <=64 explicit conformance cases. It preserves the optimized graph,
creates artifact hashes and generates expected values from **that graph**. It does not
compare quantized outputs to FP32 using artificially relaxed conformance tolerances.
Task-quality evidence remains in the separate optimization report.

Runtime compatibility must be checked with the actual Ambit backend version. Custom-domain
operators, external tensor data and graphs with control-flow subgraphs are unsupported.
The bridge exports prealigned feature inputs; it does not claim raw-stream preprocessing.
Kerneloom never becomes a dependency of Ambit Runtime.

## Development

```sh
uv sync --locked --group dev
uv run pytest
uv run ruff check src tests
uv build
```

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md) and
[roadmap](docs/roadmap.md) and [local validation](docs/validation.md). Code: Apache-2.0; third-party model/data licenses remain separate.
