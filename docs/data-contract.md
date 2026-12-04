# Dataset contract v1

A JSON manifest references one local NPZ archive. Loading disables NumPy pickle support.
No automatic downloads, code callbacks or arbitrary executable adapters.

```json
{
  "version": 1,
  "arrays": "windows.npz",
  "samples": [
    {"id": "window-001", "group": "person-001", "condition": "normal"},
    {"id": "window-002", "group": "person-002", "condition": "missing-gyro"}
  ]
}
```

NPZ keys must match graph input names exactly. For input `signal` shaped `[1,128,6]`,
store an array shaped `[N,1,128,6]`, with exactly the model's dtype. The leading N indexes
model invocations, not the model's batch axis. Bool masks remain bool. Floats must be finite;
represent missing values through the model's explicit mask semantics, not NaN.

`group` must be a stable person/source identifier across all partitions and datasets where
identities overlap. Kerneloom can check supplied identifiers, but cannot detect dishonest or
incorrect provenance, fuzzy duplicates or unknown exposure in a pretrained model.

Calibration versus validation overlap in groups, IDs or identical whole-input records is
rejected. Selection uses validation, never claim it is final held-out testing. `evaluate --run`
checks model identity and reused groups. Declare all conditions explicitly; they are for
reporting, not used as labels by the calibration sampler.

The current sampler bins total float-input RMS and aggregate bool-input coverage. It does not
understand physical units or know which bool input means availability. Models with unrelated
boolean fields need a future model-specific adapter; do not overstate this heuristic.

Maximum 10,000 invocations and 512 MiB uncompressed NPZ per manifest. Values and exact paths
are not embedded in the optimization report; group and sample identifiers are. Use public or
non-sensitive identifiers. Ambit conformance export intentionally embeds the provided inputs;
only provide examples suitable for redistribution.
