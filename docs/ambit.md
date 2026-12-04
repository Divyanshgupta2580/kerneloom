# Deploy an optimized graph with Ambit

Kerneloom performs offline experiments. [Ambit](https://github.com/lab-ambient/ambit) provides
model-package validation and inference. The optional export command preserves a supported
optimized graph and writes the package metadata and conformance cases Ambit expects.

## Export and validate

After selecting and independently evaluating a candidate:

```sh
uv run kerneloom export-ambit \
  --model artifacts/encoder-run/selected.onnx \
  --cases data/public-conformance.json \
  --out artifacts/ambit-package --name my-encoder
ambit validate artifacts/ambit-package
```

Install/build the native `ambit` CLI separately according to its repository. It is not included
in Kerneloom's dependencies. Use the backend version and target architecture intended for deployment.

## Export profile

- Standard ONNX opset 18 and stock operators.
- float32 or bool inputs representing already aligned, preprocessed tensors.
- Exactly two outputs: float32 `values` with batch dimension B, and bool `valid` shaped `[B]`.
- Up to 64 explicit, non-sensitive conformance examples.
- A package name beginning with a lowercase letter, followed by lowercase letters, digits or hyphens, up to 64 characters.

The package includes `pipeline.onnx`, a manifest, artifact hashes, model-card notes, requests
and expected outputs. Conformance targets are generated from the optimized graph itself.
This tests runtime compatibility; it does not replace comparison with FP32 or labeled test data.

Exported requests contain the supplied input values. Use cases you may redistribute. Confirm
the original model's license/provenance before publishing a package; export does not grant
additional rights or automatically recover checkpoint metadata.

`export-ambit` does not install Ambit. Without `--verify-with`, a successful export must
still be followed by `ambit validate` on the actual deployment backend.

## Validate before committing an export

Use `--verify-with /absolute/path/to/ambit` to execute the intended native runtime against the
staged package before publishing the output directory. A nonzero validation result, missing
executable or timeout aborts the export; no finished package is left at `--out`. Without this
option, exporting only creates a package and you must validate it separately.

Local native checks of the new synthetic architecture examples passed all 24 cases for TCN
and LSTM. The attention candidate failed with a numerical mismatch on the installed native
backend. Its successful Python/ORT optimization does **not** establish Ambit compatibility.
The discrepancy has not been attributed to a specific kernel or runtime version; no tolerance
was relaxed to hide it. Revalidate on your actual deployment environment.
