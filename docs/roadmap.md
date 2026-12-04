# Roadmap

Implemented alpha: fixed-shape ONNX inspection, runtime compatibility checks, split checks,
actual ORT INT8 candidates, coverage sampling, one-node exclusion candidates, per-batch-row
fidelity, latency/size measurement, constraint-based selection and reports. Includes runtime
diagnostics, one-command synthetic examples across five graph families, explicit labeled
classification evaluation and an optional Ambit package bridge.

A separate [UCI HAR case study](../experiments/uci-har/README.md) provides one real-data feature
classifier example. Its negative selection and latency results are part of the evidence.

Next: vetted pretrained sensor encoder adapters and checkpoint provenance; frozen-head
training protocols and retrieval metrics; stronger held-out contamination audit;
process-isolated timing/RSS; independent reproduction on additional hardware and a second
real encoder. Classification score evaluation is implemented; head training and retrieval
are distinct future capabilities.

Later, only with evidence: structure compression, bounded recovery training, vector codecs,
measured native frontend/kernels and additional backends. No large pretraining by default.

Names in design documents such as Ambit Forge or Sensor Efficiency refer to earlier plans;
this implementation is Kerneloom. It is not a fork of Google SensorLM.
