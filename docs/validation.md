# Local validation — 2026-12-03

This is evidence for the initial alpha implementation, not a sensor-model benchmark.

## Initial implementation checks

- 36 pytest cases passed, including actual INT8 transformations for synthetic MLP and Conv
  graphs, split contamination, malformed datasets, numerical checks, candidate backend
  failures, report escaping and no-overwrite behavior.
- Ruff checks passed.
- Both source distribution and wheel built successfully.
- Installed the wheel into a new Python 3.12 environment with no editable source install.
  The installed CLI created fixtures, optimized a model and exported an Ambit package.
- The existing local Ambit native binary (`ambit/build/ambit`, ONNX Runtime CPU backend)
  validated all 24 exported conformance cases. These compare the optimized graph across
  backends; they do not establish fidelity to the original graph or task accuracy.
- GitHub CI configuration is included but has not run remotely.

## One reproducible synthetic example

The seeded untrained MLP fixture selected dynamic INT8 under the default size objective.
The original graph was 410,234 bytes; the candidate was 104,363 bytes (about 74.6% smaller).
On the 24 development validation examples, worst relative L2 was 0.02159 and minimum cosine
similarity was 0.999774. Discrete validity outputs matched exactly.

Environment: macOS ARM64, Python 3.12.13, NumPy 2.5.5, ONNX 1.23.2,
ONNX Runtime 1.32.0, CPUExecutionProvider. Versions are captured by each report and uv.lock.
Graph sizes may vary across tool versions. No speedup claim is made from this small local test.

Reproduce from the README quick start. Use fresh output directories. The test suite also
exercises held-out evaluation; development quality figures above are selection metrics.
This initial synthetic run used no real sensor dataset, pretrained encoder, retrieval
benchmark, frozen task head, memory benchmark or clinical evaluation. The real-data follow-up
below is a separate experiment.


## Repository hardening follow-up

- The expanded suite passed 51 cases, adding batch-row fidelity regression coverage,
  bounded NPY header inspection, external tensor-attribute rejection, clean CLI error paths,
  runtime self-test and the complete one-command example.
- `kerneloom doctor` executes a small CPU backend self-test and reports dependency versions.
- `kerneloom demo --run` generates fixtures in `data/`, experiments in `run/`, and a separate
  `evaluation.json` when a candidate is selected.
- CI now covers Python 3.12/3.13 on Linux/macOS and installs a built wheel into a clean
  environment before running the example. Configuration is not a claim that every remote
  job has passed; check the repository's current Actions results.


## Real-data follow-up

The [UCI HAR case study](../experiments/uci-har/README.md) uses a small trained classifier over
561 supplied features and subject-disjoint training, calibration, validation and test splits.
It reports labeled test accuracy, serialized size and local latency for FP32, direct ORT recipes
and Kerneloom candidates. It is neither a pretrained sensor encoder nor a new SOTA result.

The default Kerneloom gates reject all attempted candidates in that case. Quantized graphs
are smaller, but slower on the measured local CPU; the report retains these negative results
instead of weakening thresholds or claiming a universal optimization benefit. Reproduction
instructions, provenance and machine-readable measurements are in the experiment directory.

## Model and task evaluation follow-up

The integrated local suite now contains 71 passing tests, including five architecture fixtures,
classification confusion matrices and batch behavior, label alignment, bounded metric memory,
compatibility CLI execution, and readable malformed-input failures. This count is a dated local
result, not a promise that remote CI or all platforms have passed.

The real-data [UCI HAR experiment](../experiments/uci-har/README.md) trains a modest feature-based
classifier and evaluates 2,947 held-out examples. It includes direct ORT and scikit-learn baselines,
repeated timings, and classification-metric parity checks. All six optimization candidates were
rejected by the predeclared default quality constraints; the result is intentionally preserved.

## Native deployment gate and Linux reproduction

The final local integrated suite passes **93 tests**. Optional `export-ambit --verify-with`
executes native validation before committing a package; real TCN export passed, while the
attention mismatch rejected the export and left no destination directory. Investigation found
native ORT 1.23.2 versus Python ORT 1.32.0: disabling Python graph optimization brought a sampled
output close to native, while extended/all optimizations diverged. This suggests differing
optimization paths, but a specific fusion/kernel root cause is not established.

The same real-data protocol completed on a clean Ubuntu x86_64 runner; its separate result
file records an accepted single-node exclusion under unchanged thresholds. See the experiment
README for the environmental and retraining differences. Do not merge results across devices.

## Two-platform sensor deployment study

The [DSADS results](deployment-results.md) include six trained models per platform, all
candidate decisions, matched direct ORT/storage baselines and fresh-process measurements.
Linux larger MLPs: 74.5% smaller files, 9.5–21.4% lower p50 than ORT FP32, all task budgets
pass. ARM storage: 49.3–49.8% smaller, accuracy unchanged, five of six independent resource
checks pass (one 5.2% latency regression). One smaller Linux model was not selected.
These are bounded deployment findings, not a claim of a new kernel or universal superiority.
