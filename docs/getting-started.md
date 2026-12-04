# Getting started with Kerneloom

Kerneloom runs locally on a CPU. You need Git, a supported Python interpreter and dependencies;
you do not need a GPU, cloud account, API key or pretrained-model download to run the demo.

## Install the locked source environment

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
git clone https://github.com/lab-ambient/kerneloom.git
cd kerneloom
uv sync --locked --python 3.12
uv run kerneloom doctor
uv run kerneloom demo --run --out artifacts/first-run
```

Open `artifacts/first-run/run/report.html`. Inspect `report.json` for the full experiment record.
If selection succeeded, `run/selected.onnx` and the top-level `evaluation.json` contain the
selected graph and held-out evaluation result. Fixtures live in `data/`.
The generated model is random and untrained; these results establish software behavior only.

`uv sync --locked` uses the checked-in dependency resolution. For an immutable source checkout,
use a reviewed commit rather than assuming that the moving `main` branch is a release.

## Install with pip from source

Python 3.12 is the recommended starting point. Create and activate a virtual environment using
your platform's normal procedure, then run these commands from the cloned repository:

```sh
python -m pip install .
kerneloom doctor
kerneloom demo --run --out artifacts/first-run
```

This resolves dependencies within `pyproject.toml` ranges, rather than using `uv.lock`.
To build a redistributable wheel, run `uv build` and install the resulting `.whl` file with pip.
Kerneloom has not published a package to PyPI; do not rely on `pip install kerneloom`.

## Run the stages separately

```sh
uv run kerneloom demo --out artifacts/manual-demo --architecture conv
uv run kerneloom inspect artifacts/manual-demo/model.onnx
uv run kerneloom optimize \
  --model artifacts/manual-demo/model.onnx \
  --calibration artifacts/manual-demo/calibration.json \
  --validation artifacts/manual-demo/validation.json \
  --out artifacts/manual-run
```

Only after `status` is `selected`:

```sh
uv run kerneloom evaluate \
  --reference artifacts/manual-demo/model.onnx \
  --model artifacts/manual-run/selected.onnx \
  --data artifacts/manual-demo/test.json --run artifacts/manual-run
```

Existing output directories are rejected. Choose a new directory for the next experiment.
`no_feasible_candidate` is a completed experiment, not a broken installation.

## Compatibility

| Area | Current contract |
|---|---|
| Python | Package declares 3.12–3.14; 3.12 is the reference environment |
| Backend | ONNX Runtime CPUExecutionProvider |
| Model | Self-contained ONNX, fixed bounded non-scalar input/output shapes |
| Bindings | float32, bool and int64; optimization requires a float output |
| Graph limits | 512 MiB model; no custom domains, external tensor files, local functions or control-flow subgraphs |
| Dataset | JSON manifest and NPZ, at most 10,000 invocations and 512 MiB uncompressed per manifest |
| Packaging | Source distribution and pure-Python wheel; native dependency wheels still depend on your platform |
| Ambit export | Opset 18; float32/bool inputs; `values` float32 and `valid` bool outputs; up to 64 cases |

Graph acceptance does not guarantee that every quantization recipe is supported by your
backend. Candidate failures remain visible in the report. See [troubleshooting](troubleshooting.md).

## Bring your first real encoder

1. Verify the checkpoint license and its preprocessing, feature order, units and missing-data semantics.
2. Export a bounded fixed-shape ONNX graph and run `inspect`.
3. Build manifests following the [dataset contract](data-contract.md). Split by person/source before windowing where possible.
4. Select development quality thresholds before the optimization experiment.
5. Run optimization, then compare the chosen graph on independent test data and your labeled task.
6. Revalidate the graph with the exact runtime and hardware you intend to deploy.
