# Private research checkpoint, 30 December 2026

The baseline came from a 138-test working tree with uncommitted changes. Its `extract.py` SHA-256 was `6d2c5039de6e5aebfb77d880bf7f4d9eff1656ad2d557aa25b3d3f014040fa38`. The archived reproduction used the later implementation with the reporting fix and `extract.py` SHA-256 `9ba046b052da11a78331f6a43e0102e392cb2adcd07bee87846aff3c666f7e85`.

## Results

| Mode | Points / 168 | Development / 152 | Holdout / 16 | Direct markers / 154 | Assigned / 20 | Eligible / 20 | Exact labels / assigned |
|---|---:|---:|---:|---:|---:|---:|---:|
| Combined baseline | 121 | 105 | 16 | 115 | 19 | 15 | 16/19 |
| Combined final | 157 | 141 | 16 | 145 | 20 | 20 | 20/20 |
| Pure OCR baseline | 134 | 120 | 14 | 128 | 19 | 18 | 14/19 |
| Pure OCR final | 155 | 141 | 14 | 143 | 20 | 20 | 18/20 |

The final rows were reproduced separately against private inputs. Earlier baseline counts come from the development record. See the [reproduced results](../docs/benchmarks.md#reproduced-results) and [required private inputs](../docs/benchmarks.md#reproducing-the-evaluation). The [public demo](../examples/synthetic/README.md) checks an independent synthetic plot.

## Changes since the baseline

The extractor cross-checks repeated OCR digits against shared and local fits, separates inset frames from text margins and uses vector and raster evidence for symbol identity. Trace processing checks repeating colours and broken strokes. A private manual calibration also changed, so combined-mode gains cannot be attributed solely to code changes.

## Review priorities

- Three panels in paper 42 remained unresolved in each mode. Native attempts and render retries account for six pending attempts. Conflicting axes and ambiguous experimental versus simulated symbols require review.
- Shared colours and overlapping markers can limit attribution even when a group is assigned. Keep flagged identities provisional.
- Neither the known holdouts nor a partial visual inventory establishes performance on unseen papers. Independent validation needs blind papers, complete inventories and measurements from the authors.
