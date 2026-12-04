# Local validation — 2026-12-03

This is evidence for the initial alpha implementation, not a sensor-model benchmark.

## Executed checks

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
No real sensor dataset, pretrained encoder, retrieval benchmark, frozen task head, memory
benchmark or clinical evaluation was used. Those are explicit follow-up work.
