# Battery Capacity Plot Extractor CLI

Run the Python scripts from this directory. The [project README](../README.md) covers installation, extraction and tests.

- [CLI flags, extraction pipeline and calibration profiles](../docs/methodology.md)
- [Private research benchmark and required inputs](../docs/benchmarks.md)
- [Source publications and SHA-256 manifest](../docs/references.md)
- [Research checkpoint and limitations](CHECKPOINT.md)

Both default profile files contain empty JSON objects. Use `--extract-auto` for OCR exports and `--profiles FILE` for your own calibrations. The evaluator requires a [local benchmark reference](../docs/benchmarks.md#local-references). The [public demonstration](../examples/synthetic/README.md) uses its own CSV comparison and needs no research inputs.
