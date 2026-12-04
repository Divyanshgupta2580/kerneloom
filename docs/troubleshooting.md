# Troubleshooting

Run `kerneloom doctor` first and include its output with a reproducible issue. Remove private
paths and identifiers before posting reports.

| Symptom | Explanation and next step |
|---|---|
| `kerneloom` is not found | From the source checkout, use `uv run kerneloom`; with pip, activate the environment where you installed it. |
| Dependency install fails | Start with Python 3.12 on a platform with ONNX Runtime wheels. Check the dependency's reported wheel/platform error; Kerneloom does not bundle a native runtime. |
| Output already exists | Choose a fresh `--out` directory. Existing experiments are intentionally preserved. |
| Fixed-shape contract error | Export explicit positive shapes for every input/output. Dynamic dimensions and scalar bindings are outside the current profile. |
| Input names, shapes or dtypes differ | Match NPZ keys exactly. The archive adds one invocation axis: model `[1,128,6]` becomes NPZ `[N,1,128,6]`. |
| Non-finite input/output | Correct preprocessing/model behavior. Use the model's mask contract for missing values; do not replace finite checks with silent coercion. |
| Split overlap | Build genuinely separate source/person groups. Renaming records does not make repeated inputs independent. |
| No quantizable operators transformed | The configured recipes did not transform a supported operator. Inspect graph operators and use a supported exported architecture. |
| Candidate failed | Read its `error` in `report.json`. Backend support can differ by operator, version and quantization representation. Other candidates still run. |
| `no_feasible_candidate` | Read numerical checks and resource measurements. The run completed, but no candidate met both quality and improvement requirements. |
| Smaller candidate is slower | Size and latency are different objectives. Review both metrics and remeasure on the target hardware. |
| `selected.onnx` is missing | It is created only when `status` is `selected`. Do not run evaluation/export unconditionally. |
| Ambit rejects the package | Check its native backend version and the export profile. Successful export alone is not native conformance validation. |

If the issue remains, open a [bug report](https://github.com/lab-ambient/kerneloom/issues/new?template=bug_report.yml)
with the command, environment, redacted error and a small permitted reproduction. Do not attach
private participant recordings or third-party weights without permission.
