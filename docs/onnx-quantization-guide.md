# ONNX quantization with quality and latency budgets

An INT8 file can be smaller and still run slower. Kerneloom is an open-source, offline
experiment toolkit from Lab Ambient that helps decide whether a quantized ONNX sensor
model is worth deploying on your CPU. It uses ONNX Runtime's existing transforms and
execution provider, with explicit selection rules and reproducible evidence around them.

## What does Kerneloom add to ONNX Runtime?

ONNX Runtime supplies the quantization recipes and inference kernels. Kerneloom supplies
a bounded comparison workflow: inspect the graph, choose calibration examples, generate
candidates, compare with optimized FP32, check declared budgets, and record the selection.
You can reproduce equivalent transforms directly in ORT. The advantage is a consistent
experiment and deployment decision, not a claim that wrapping ORT makes its kernels faster.

A useful result includes the rejected candidates. If every candidate violates a budget,
Kerneloom reports `no_feasible_candidate` instead of quietly accepting a weaker threshold.
If a selection passes validation but fails independent evaluation, that failure also belongs
in the deployment decision.

## Try it locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git, then run:

```sh
git clone https://github.com/lab-ambient/kerneloom.git
cd kerneloom
uv sync --locked --python 3.12
uv run kerneloom doctor
uv run kerneloom demo --run --out artifacts/first-run
```

Open `artifacts/first-run/run/report.html`. This runs actual transformations and local CPU
measurements on an untrained synthetic fixture. It is a workflow demonstration, not a
sensor accuracy benchmark. No account, GPU, API key or training job is required.
Use a fresh output directory for each run.

For a real model, supply separate calibration, validation and independent test manifests
with matching preprocessing, shapes and dtypes. See the [data contract](data-contract.md),
[CLI reference](cli.md) and [model coverage](models.md). Kerneloom does not resample sensor
streams, align clocks or infer physical units.

## What improved in the published sensor study?

The DSADS case study trained six small feature classifiers: two MLP sizes, each with three
seeds. It used 19 activity classes and subject-disjoint development and test splits, with
2,280 test windows from two held-out subjects. The same protocol ran on macOS ARM and Linux
x86_64; models were separately trained on each platform.

| Setting                         | Selected representation           | Measured result                                                  |
| :------------------------------ | :-------------------------------- | :--------------------------------------------------------------- |
| Linux x86_64, three larger MLPs | Dynamic INT8                      | 74.5% smaller files; 9.5–21.4% lower p50 than optimized ORT FP32 |
| macOS ARM, six MLPs             | FP16 weight storage, FP32 compute | 49.3–49.8% smaller files; test accuracy unchanged in all six     |

All three larger Linux models passed the declared independent task and resource budgets.
Five of six ARM models passed the latency budget; one was 5.2% slower against a maximum
5% allowed regression. One smaller Linux model had no feasible candidate. Those outcomes
remain in the published data.

The budgets included at most one percentage point of accuracy and macro-F1 loss, five
percentage points of per-class recall loss, at least 10% file reduction, and at most 5%
p50 regression. Default numerical fidelity checks also applied during validation.

**These gains compare with optimized FP32, not equivalent direct ORT recipes.** Matched
direct recipes produce identical graphs. The storage-inclusive protocol followed inspection
of INT8-only validation failures and reused the already reported test subjects; it is not a
new unseen external test. The study is evidence for these models and environments, not a
universal ranking of optimization frameworks.

[Read every result and baseline](deployment-results.md) or
[inspect the protocols, scripts and raw records](../experiments/dsads/README.md).
The separate [UCI HAR study](../experiments/uci-har/README.md) includes negative results.

## Does FP16 storage mean FP16 inference or half the RAM?

No. The storage candidate stores weights in FP16 and explicitly casts them to FP32 for
computation. A runtime may fold those constant conversions when loading the graph. A
smaller deployment file therefore does not imply less resident memory or FP16 arithmetic.
The study did not establish consistent RAM savings; startup and energy were not measured.

## How should I evaluate my deployment?

1. Freeze preprocessing and subject/session splits before searching candidates.
2. Choose validation budgets before inspecting results. Use labeled task metrics when they
   matter; numerical similarity alone does not establish task quality.
3. Measure on the actual target CPU with a matched optimized FP32 baseline and repeated
   timing. Keep preprocessing and load-time costs separate and measure them if relevant.
4. Independently evaluate the selected graph on untouched examples. Kerneloom's `--run`
   evaluation option checks model identity and detects reused development inputs and groups.
5. Keep the reference and failed results. Deploy only after the measured quality, resource
   and runtime-conformance requirements of your application pass.

Kerneloom is an experimental alpha for fixed-shape, self-contained ONNX graphs on ORT CPU.
Pretrained sensor checkpoints and broader hardware validation remain on the
[roadmap](roadmap.md). [Ambit](https://github.com/lab-ambient/ambit) is the optional package
and inference runtime; Kerneloom performs the offline experiments.

[Try Kerneloom on GitHub](https://github.com/lab-ambient/kerneloom) ·
[Report a reproducible result](https://github.com/lab-ambient/kerneloom/issues/new/choose)
