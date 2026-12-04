# Roadmap

Implemented alpha: fixed-shape ONNX inspection, split checks, actual ORT INT8 candidates,
coverage sampling, one-node exclusion candidates, fidelity/latency/size measurement,
constraint-based selection, reports, synthetic MLP/Conv examples and Ambit package bridge.

Next: vetted pretrained sensor encoder adapters and checkpoint provenance; labeled frozen-head
and retrieval metrics; stronger held-out contamination audit; process-isolated timing/RSS;
independently reproduced real-data optimization case study. Then add a second real encoder.

Later, only with evidence: structure compression, bounded recovery training, vector codecs,
measured native frontend/kernels and additional backends. No large pretraining by default.

Names in design documents such as Ambit Forge or Sensor Efficiency refer to earlier plans;
this implementation is Kerneloom. It is not a fork of Google SensorLM.
