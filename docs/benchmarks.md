# Private research benchmark

The [public synthetic demo](../examples/synthetic/README.md) checks two generated curves against 20 known vertices. It runs from this repository alone with the listed dependencies. The research scores below require separate private inputs. A successful demo or unit test run cannot establish these scores.

## Reproduced results

A separate local run from the archived research code on 31 December 2026 reproduced the checkpoint in both modes. The original suite passed 148 tests with warnings treated as errors. The eight runtime modules match the archived code byte for byte. See the [extractor checksum](../battery_plot_extractor/CHECKPOINT.md). The public suite substitutes synthetic fixtures and adds a profile-loading check. This was a computational reproduction on the same corpus, without independent human validation of the readings.

Both modes processed all 18 papers with zero paper errors, exported 84 CSVs each and reported six pending attempts. Combined mode produced 72,859 rows across 14 profile-based and 70 OCR-calibrated exports. Pure OCR produced 66,684 rows across 84 OCR-calibrated exports.

| Mode | Points / 168 | Development / 152 | Holdout / 16 | Direct markers / 154 | Assigned / 20 | Eligible / 20 | Exact labels / assigned |
|---|---:|---:|---:|---:|---:|---:|---:|
| Combined | 157 | 141 | 16 | 145 | 20 | 20 | 20/20 |
| Pure OCR | 155 | 141 | 14 | 143 | 20 | 20 | 18/20 |

The point-match rates were **93.5% combined** and **92.3% pure OCR**. In each mode, 12 matches were within-segment interpolations out of 14 continuous references. The rest were direct marker matches. All 20 series met the minimum coverage criteria. Four combined and five pure OCR identities remained flagged. Thirteen reference series need human review.

## Structural audit

The reproduction checked every exported row against pixel bounds, calibration arithmetic, overlay positions, group counts and review flags. It reconciled the actual CSV inventory with the extraction and evaluator summaries and verified seven flagged zero-cycle snaps in combined mode and ten in pure OCR mode. These checks establish internal consistency. Numerical error is assessed separately against the manual reference.

In each mode the six pending attempts came from three physical panels and their render retries. See the [review limitations](../battery_plot_extractor/CHECKPOINT.md#review-priorities). The independent row audit used a separate private script. The scoring commands below reproduce the evaluation step only after extraction.

## Reference and scoring protocol

The private `benchmark.json` contains 168 manually read points for 20 target series
in nine panels. The readings were frozen before changing the extractor.
Each record gives the PDF hash and filename, one-based page, figure,
panel, source index, frame, two printed tick anchors per axis, units,
estimated x/y reading uncertainty, pixel centres and converted points.
The estimates describe visual placement, without statistical confidence
intervals. They are independent of extractor CSVs but come from the
same printed figures used for calibration. Author measurements were
unavailable. The two holdouts were withheld from numerical development
scoring. They are part of the known corpus, and one has a manual profile.
Earlier discovery work examined both holdouts. The checkpoint reported aggregate holdout scores. Treat both as known cases in subsequent studies.

The separate manifest records a model's visual inspection of the original
figures, legends and captions. It has no independent human verification.
Thirteen of the 20 series carry explicit review flags. Panel-level axes,
units and provenance apply to each series. The evaluator checks the
benchmark hash and joins on the PDF hash, page, figure, panel and label.
Only the frozen benchmark supplies coordinates. Explicit conflicting
axes, symbol shapes and stroke styles disqualify a match.

* Candidates count all detected frames across sources, including rejected
  frames and profile replacements. Selections include reviewed regions
  and can count distinct calibrations of one physical frame. Exports
  require nonempty CSVs. Groups count populated CSV identities per panel.
  Neither groups nor segments establish the number of physical cells.
* Matching requires PDF hash, page, source, frame intersection-over-union
  of at least 0.70 and compatible units. One-to-one assignment uses
  normalized labels or RGB proximity with a limited correction for
  antialiasing against white. Required marker and dash evidence must be
  present. Near-ties for a target, an export or the total cost of a
  one-to-one assignment are withheld. Curve errors never
  determine the assignment. A match is a proxy for identity, subject to
  review. Label accuracy counts normalized exact names among assigned
  targets, including profile names and treating absent labels as misses.
* Unmatched groups on benchmark panels may describe valid unlisted
  curves. Possible duplicates are extra matches with the same label or
  nearly identical colour. The partial inventory cannot establish precision
  or recall across the full corpus.
* Observed markers are scored directly. Each reference must have a unique
  observation within the panel's fixed x uncertainty, and vice versa.
  Ambiguous observations are withheld. No y error is used to choose a
  marker. The denominator includes 154 points in 18 series, including
  missing groups. A fitted line or a line connecting symbols cannot
  satisfy a marker target. This rule also applies to connected markers.
* Each prediction records its `method`. The three counts
  `all_marker_matches`, `sampled_curve_points` and `interpolated_curve_points`
  sum to `matched_points`. A curve prediction counts as sampled only
  when every contributing segment has a sample at exactly that x.
  `curve_point_fraction` counts curve predictions over the 14 references
  in two continuous series. Treat interpolated values as
  curve estimates, never as recovered experimental observations.
* `by_confidence` groups the existing matches after assignment. The high
  group contains seven series. All 13 requiring human review stay
  provisional. `marker_precision` is defined only for assigned marker
  series with a complete inventory explicitly declared by
  `complete_marker_inventory: true` in a custom reference. The private
  inventory is partial. Exact repeated x and capacity pairs within an
  assigned marker group contribute to `duplicate_observations`.
* Geometric span is the clipped envelope between the extreme observed
  x coordinates. Continuous support counts only within-segment intervals,
  splitting at gaps above max_gap_pixels (default 16) and multivalued
  columns. Overlapping interpolants must agree within two vertical pixels.
  All 20 targets enter both means. Isolated markers have zero continuous
  length, even at 100% recall. Missing targets contribute zero to both.
  The JSON also lists continuous trace pieces, gaps between their
  projected x intervals and conflicting within-segment columns. Overlap
  disagreement can reduce support even when there is no empty x interval.
* MAE, RMSE and maximum absolute deviation retain the printed y unit.
  Percentage differences use percentage points. Eligible curves need
  three matches, 50% point coverage and 60% continuous support. Marker
  groups need three matches and 60% observed recall. Partial errors are
  reported separately. JSON records predicted values, missed points and
  reasons. All reference points stay in the denominator.

## Interpreting the results

| Measure | What the number means |
|---|---|
| Benchmark point-match rate | Matched references divided by all 168 selected points. The numerator combines direct markers and supported curve predictions. A match has no required y-error cutoff. |
| Direct-marker recall | Unique observed markers within the specified x window divided by 154 annotated marker references. The final rates are 145/154 (94.2%) combined and 143/154 (92.9%) pure OCR. |
| Numeric error | MAE, RMSE and maximum absolute error measure y differences on matched points in each printed unit. A low error on a subset cannot establish coverage or correct identification. |
| Extraction precision | The fraction of predictions that are correct. Neither benchmark file declares a complete marker inventory. The evaluator returns `null` for marker precision. Extra groups and unannotated symbols cannot automatically count as false positives. |
| Structural checks | CSV counts, pixel bounds, calibration arithmetic, review flags and overlay coordinates must agree. Agreement cannot establish that a dot represents the correct measurement. |

To measure precision, have independent reviewers annotate the source figures
without extractor output. Freeze the panel boundaries, axes, units, labels,
styles, calibration anchors and **every visible marker** for each included
series. Record centre uncertainty, overlap and unreadable regions, and
identify fits, simulations, error bars, keys and other distractors. Adjudicate
disagreements before scoring. Predefine coordinate tolerances, one-to-one
matching, duplicate handling and the treatment of genuinely unscorable areas.
Use a separate versioned reference. Only mark a series
`complete_marker_inventory: true` when exhaustive. The evaluator then
reports x-matched markers per exported marker row for those assigned groups.
Whole-pipeline precision also needs exhaustive panel and series inventories,
including negatives and unmatched predictions, and a rule for y agreement.

## Local references

Use `evaluate.py` with your own extraction directory and a matching reference. The default `benchmark.json` and its sidecar are absent. Running the evaluator without `--reference` will look for that private file beside the script. For custom inputs, specify the sidecar explicitly or choose `--no-annotations` for inline marker flags alone.

```bash
.venv/bin/python evaluate.py /path/to/run --reference /path/to/reference.json \
  --annotations /path/to/annotations.json
```

The [synthetic test generator](../battery_plot_extractor/synthetic_reference.py) illustrates both JSON structures. Its invented source IDs are only for tests. Real references must use the actual PDF digest, panel geometry and printed units. A version 1 sidecar binds to the SHA-256 of the exact reference file. Use `--compare EARLIER_RUN` to score two runs against the same coordinates. The default output is `evaluation/evaluation.json` and `evaluation/evaluation.txt` under the run directory. Keep these private because they can contain reference coordinates.

## Reproducing the evaluation

Obtain authorised access to these private inputs before attempting the research runs.

1. **Both extraction modes** need the 18 byte-identical PDFs listed in the [corpus manifest](references.md). Check all 18 hashes. Keep only those PDFs under `Reference Papers/` in an external private directory.
2. **Combined extraction** also needs the two original calibration maps. They contain two and seven disjoint PDF keys respectively. The tracked empty defaults cannot reproduce combined mode. Pure OCR skips both maps.
3. **Scoring either run** requires the frozen coordinates and splits in `benchmark.json` and the corresponding `benchmark_annotations.json`. Inline flags alone describe a different protocol.
4. **Additional audit evidence** includes the archived structural audit script, logs and `discovery_validation.json`. The diagnostic JSON is historical evidence. Neither extraction nor scoring reads it.

Use the [recorded environment](environment.md#benchmark-reproduction-environment) from `battery_plot_extractor/`. Place the four required JSON files alongside the private `Reference Papers/` directory. Set `private` to its absolute parent path. The following Bash commands verify the JSON files and merge the two maps in a fresh temporary directory without modifying the defaults. Keep the output directory private.

```bash
set -eu
umask 077
private=/absolute/path/to/private-inputs
export OMP_THREAD_LIMIT=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
echo "$work"
(cd "$private" && sha256sum -c - <<'HASHES'
e48afdb266f048fe95e6f5d8c90a34fe44ad070dacfb8cadca82dcfec092db74  example_profiles.json
519971326537b6ea864c990c50daf6f23fe28a712d825318403937ee6ba0c74c  reference_profiles.json
5b0cbebe8af3755179da0bbf1726a40cc9eb351419a92b8fc5f602419735b0b1  benchmark.json
b7e8c8e60604c474181d28a60a231e4c6100bf3e7bf2c4b57828957f3b5bfe58  benchmark_annotations.json
HASHES
)
.venv/bin/python - "$private" "$work/profiles.json" <<'MERGE'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
a = json.loads((root / "example_profiles.json").read_bytes())
b = json.loads((root / "reference_profiles.json").read_bytes())
if len(a) != 2 or len(b) != 7 or a.keys() & b.keys():
    raise SystemExit("Unexpected calibration maps")
Path(sys.argv[2]).write_text(json.dumps(a | b), encoding="utf-8")
MERGE
.venv/bin/python extract.py "$private/Reference Papers" -o "$work/combined" \
  --jobs 3 --extract-auto --profiles "$work/profiles.json"
.venv/bin/python extract.py "$private/Reference Papers" -o "$work/ocr" \
  --jobs 3 --extract-auto --ignore-profiles
for mode in combined ocr; do
  for split in all development holdout; do
    .venv/bin/python evaluate.py "$work/$mode" --split "$split" \
      --reference "$private/benchmark.json" --annotations "$private/benchmark_annotations.json" \
      -o "$work/$mode/$split"
  done
done
```

Both modes can use PDF text, rendered ink and vector geometry. The archived diagnostic file has SHA-256 `9919a0652c5e3b21c8e1a7be53ef3fc340e6d237d974bf7d8386d89592f2e575`. See the [development history](benchmark-history.md) for earlier scoring conventions.
