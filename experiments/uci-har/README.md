# UCI HAR: smaller does not necessarily mean faster

Kerneloom's first real-data case study uses a trained, feature-based activity classifier.
It compares scikit-learn inference, ONNX Runtime FP32, directly configured ONNX Runtime INT8,
and Kerneloom's constrained selection. **Kerneloom rejected all six quantized candidates
under the declared default fidelity limits.** No threshold was relaxed to obtain a winner.

This is an engineering case study, not a foundation-model benchmark, pretrained encoder
adapter, state-of-the-art HAR result or claim that Kerneloom beats another quantization engine.
Kerneloom uses ONNX Runtime's quantizers; the matched dynamic and random-static graphs were
byte-for-byte identical to the directly configured ORT graphs in this run.

## Reproduce

From the repository root, with Python 3.12 and uv:

```sh
uv sync --locked
uv run --with-requirements experiments/uci-har/requirements.txt \
  python experiments/uci-har/run.py --out artifacts/uci-har-run
```

Use a fresh `--out` directory. The first run downloads approximately 58 MB from UCI and
checks the archive's pinned SHA-256 before reading it. Only exact named members are read;
the archive is never extracted to arbitrary filesystem paths. `--cache` selects a reusable
cache (default: `artifacts/uci-har-cache`). Data, ONNX models and full run reports stay in
`artifacts/`; they are not committed. Optional experiment dependencies are pinned in
[requirements.txt](requirements.txt); the toolkit environment is pinned in `../../uv.lock`.

The command trains the reference model, writes calibrated manifests, runs optimization,
evaluates all direct baselines on the official test set, checks the ONNX conversion against
scikit-learn, checks Kerneloom's task metrics against scikit-learn, and writes `results.json`.
No GPU or paid compute is used. The script fails if conversion or metric parity checks fail.

## Dataset and protocol

Source: [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones),
[DOI 10.24432/C54S4K](https://doi.org/10.24432/C54S4K), licensed **CC BY 4.0** on the current
UCI record. Credit: Reyes-Ortiz, Anguita, Ghio, Oneto and Parra (2013).
This experiment uses the published 561 time/frequency features, not raw IMU windows.
The six classes are the dataset's activity labels, in its published 1–6 order; label manifests
use zero-based indices. Preprocessing and feature extraction cost is excluded from every timing.

| Split | Examples | Subjects | Purpose |
|---|---:|---|---|
| Training | 5,066 | 1, 3, 5, 6, 7, 8, 11, 14, 15, 16, 17, 19, 21, 22, 23 | Fit reference weights |
| Calibration | 1,177 | 25, 26, 27 | Quantization range estimation; select 64 examples |
| Validation | 1,109 | 28, 29, 30 | Candidate fidelity and size selection |
| Official test | 2,947 | 2, 4, 9, 10, 12, 13, 18, 20, 24 | Report held-out task metrics after selection |

Subject sets are pairwise disjoint and asserted by the script. Calibration and validation
manifests additionally pass Kerneloom's ID/group/duplicate-input checks. The official test
subjects are not used to train, calibrate, tune thresholds or select candidates.

Model: float32 MLP **561 → 64 → 32 → 6**, ReLU hidden layers, Softmax output. Fixed ONNX input
`features: float32[1,561]`, outputs `values: float32[1,6]` and `valid: bool[1]`. Training uses
Adam, seed 42, batch size 128, 40 epochs, no early stopping and no hyperparameter search.
The bounded run reached its iteration limit with a convergence warning, recorded in JSON.
It is intentionally a modest baseline, not a fully tuned classifier. All weights come from
this training run; no external pretrained weights are implied.

## Observed results

Run recorded on 2026-12-03. Full provenance, confusion matrices, per-class F1, fidelity by
activity, candidate decisions and timing rounds: [results.json](results.json).

| Execution path | Test accuracy | Macro F1 | ONNX bytes | Median p50, ms | Median p95, ms |
|---|---:|---:|---:|---:|---:|
| scikit-learn float32 | 91.822% | 0.917485 | n/a | 0.021167 | 0.023709 |
| ORT FP32 | 91.822% | 0.917485 | 153,496 | 0.004333 | 0.004542 |
| Direct ORT dynamic INT8 | 91.856% | 0.917767 | 40,963 | 0.005042 | 0.005292 |
| Direct ORT static INT8, random calibration | 91.924% | 0.918523 | 42,344 | 0.004875 | 0.005334 |
| Kerneloom decision | Retain FP32 | No candidate accepted | — | — | — |

scikit-learn stores an estimator rather than an ONNX file; the report gives parameter bytes
separately, not a misleading cross-format file-size comparison. FP32 probabilities after
ONNX conversion differed from scikit-learn by at most **2.563 × 10⁻⁶** on the test set.
Kerneloom's independently implemented accuracy and macro-F1 agree with scikit-learn to 1e-12.

These INT8 graphs are roughly 72–73% smaller, but both were **slower than ORT FP32** on this
small CPU workload. Their tiny accuracy increases are not evidence of improved generalization:
this is one training seed, one device and no statistical significance test.

## Why Kerneloom declined to select a model

Selection was declared before test evaluation: minimize graph bytes while requiring worst
validation relative L2 ≤ 0.10 and minimum cosine similarity ≥ 0.99 for the probability vector.
Exact discrete-output matching is also required. All six recipes executed successfully:

| Candidate | Worst validation relative L2 | Minimum cosine | Accepted |
|---|---:|---:|---|
| Dynamic INT8 | 0.159406 | 0.987218 | No |
| Static INT8, random | 0.140398 | 0.990100 | No |
| Static INT8, stratified | 0.205265 | 0.979044 | No |
| Static INT8, exclude first linear | 0.125774 | 0.992397 | No |
| Static INT8, exclude second linear | 0.153612 | 0.988421 | No |
| Static INT8, exclude final linear | 0.130266 | 0.992205 | No |

Average classification accuracy can stay similar while individual probability vectors drift.
These default representation thresholds may be unnecessarily strict for a particular
classification application; that is a task-specific policy decision. The test result must
not be used to retroactively loosen a threshold and present the same test set as independent.
The next experiment should predeclare a task-based selection policy with fresh validation
and preserve the test boundary.

## Timing and limitations

macOS ARM64; Python 3.12.13; NumPy 2.5.5; ONNX 1.23.2; ONNX Runtime 1.32.0;
scikit-learn 1.8.0. ORT uses CPUExecutionProvider, one intra-op thread, one inter-op thread,
sequential execution and all standard graph optimizations. `threadpoolctl` limits sklearn's
BLAS work to one thread. Sessions are created before timing.

Five rounds shuffle backend order with seed 42. Each round warms 100 calls and measures 1,000
single-example calls on the same ordered examples. The table takes the median of five round
p50/p95 values. Both APIs return probability arrays; their Python wrapper overhead remains
included. This is local API latency, not isolated kernel latency, model load time, streaming
end-to-end time, energy or memory. CPU frequency and competing machine load are uncontrolled.
Do not extrapolate microsecond-scale differences to another device or larger encoder.

The comparison covers **scikit-learn and ONNX Runtime**, plus Kerneloom's workflow around ORT.
It does not benchmark OpenVINO, TensorRT, TFLite, ExecuTorch or proprietary optimization tools.
Those require separate comparable targets and methodology; no superiority is inferred.

## Independent Linux reproduction

The same script was subsequently run on a clean GitHub-hosted Ubuntu x86_64 runner:
[workflow run](https://github.com/lab-ambient/kerneloom/actions/runs/47236541567),
[full Linux results](results-linux-x86_64.json). It downloaded and verified the same data,
retrained with the same seed/protocol and passed conversion/metric parity checks. Floating-point
training is not bitwise reproducible across these platforms; the trained reference hashes and
accuracy differ slightly. This is a reproduction of the protocol, not a timing comparison of
identical model bytes between computers.

| Linux execution path | Test accuracy | ONNX bytes | Median p50, ms |
|---|---:|---:|---:|
| scikit-learn FP32 | 91.788% | n/a | 0.037907 |
| ORT FP32 | 91.788% | 153,496 | 0.006650 |
| Direct ORT dynamic INT8 | 91.924% | 40,963 | 0.007662 |
| Direct ORT static INT8 | 91.754% | 42,344 | 0.009665 |
| Kerneloom selected `static_exclude_0` | 91.958% | 148,897 | 0.009184 |

On this run, the single-node exclusion candidate passed the unchanged fidelity constraints
and reduced graph size by approximately 3%. Selection optimized **size**, not latency; the
selected graph was slower locally. The stronger full-quantization size reductions failed the
quality gate. Neither platform establishes a general speedup. Keep environment, reference
hash, objective and complete candidate results alongside every claimed improvement.
