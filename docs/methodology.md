# Methodology

The extractor digitises visible plots locally. The two extraction modes share the same discovery and curve-processing code. Combined mode can also use a reviewed profile when the input PDF matches its SHA-256 fingerprint.

| Module | Responsibility |
|---|---|
| [extract.py](../battery_plot_extractor/extract.py) | Batch entry point, PDF ingestion, calibration, sample assembly and exports |
| [panel_evidence.py](../battery_plot_extractor/panel_evidence.py) and [printed_ticks.py](../battery_plot_extractor/printed_ticks.py) | Panel, axis and legend evidence, plus tick geometry for calibration |
| [traces.py](../battery_plot_extractor/traces.py), [symbols.py](../battery_plot_extractor/symbols.py) and [measurements.py](../battery_plot_extractor/measurements.py) | Raster stroke and marker evidence, with vector geometry where available |
| [calibrate.py](../battery_plot_extractor/calibrate.py) | Interactive editor for reviewed calibration profiles |
| [evaluate.py](../battery_plot_extractor/evaluate.py) | Independent scoring of saved exports against a locally supplied reference |

## Command-line usage

Use the [installation and quick start](../README.md#install-and-run) first. Run commands from `battery_plot_extractor/` and use a fresh output directory outside the input folder. Individual PDF errors are recorded so the remainder of the batch can continue. With `--extract-auto`, reviewed panels use their matching profile and discovery can export additional panels. Without this flag, profiled papers use profile-only mode and unfamiliar papers can produce discovery diagnostics.

| Argument | Behaviour |
|---|---|
| `input` | Single PDF or directory searched recursively |
| `-o DIR`, `--output DIR` | Run directory, default `results`. Choose an empty one to avoid stale candidates or overwrites. |
| `--jobs N` | Positive worker count, default 1. Duplicate basenames force sequential processing. |
| `--profiles FILE` | Replace the two empty default maps with this one file |
| `--ignore-profiles` | Never open any calibration file, including an explicitly supplied one |
| `--extract-auto` | Export OCR-calibrated panels and discover additional panels in profiled papers |
| `-h`, `--help` | Print command help |

Open `summary.json` for the per-paper export counts, OCR/profile breakdown,
sample counts and selected regions awaiting calibration or review. Each completed
paper folder also contains its own `paper_report.json`. In
`report.json`, each exported plot records its directory within the paper folder.

## Extraction pipeline

1. `extract.py` gates pages by PDF text, also admitting scans. It reads large
   embedded images at native resolution. It renders pages at 216 dpi when
   needed for tiled figures, vector rules or an unsuccessful embedded
   extraction. This includes stroked lines and thin filled rules on mixed
   pages. In automatic extraction, only successful embedded exports
   suppress corresponding regions of the page render.
2. Frame detection uses opposing horizontal rules and vertical support.
   A partially obscured top can be recovered when a legend interrupts it.
   A bottom rule with outward ticks and a long left spine can also
   identify a frame with an open top. Confirmed boxed legends inside
   a faint frame no longer displace that frame.
   OCR looks for axis titles and explicit units near the frame. Local titles
   and ticks take precedence over shared labels where detected.
3. OCR calibration compares native, enlarged and padded reads before
   accepting a scale, including on the right axis. One band must supply
   at least three distinct, monotonic ticks spanning at least 30 pixels
   and 42% of the frame. Centres within six source pixels count at most
   once per fit. The maximum residual is 2.5% of the supported value range.
   Crops stop above the next frame. Side-by-side panels use the tick
   centre's position relative to both frames. Local ticks can veto a
   shared scale. A repeated digit at two distinct x ticks can be rejected
   as a single OCR error only if independently fitted local and shared
   scales agree, both have at least four ticks and the local fit resolves
   the disputed position. Two incomplete bands sharing an anchor can expose a
   conflicting scale but cannot establish one.

   The extractor compares all equally supported fits. A slope difference
   above 5%, a difference above 2.5% of the frame range at either end or
   three conflicting co-located labels triggers review. Repeated crops
   supply no extra votes. A weaker fit can be explained by one outlier.
   Rejecting a competing decimal scale requires at least two extra ticks,
   two corroborating labels in the competing read and at least two
   co-located readings consistent with the same lost decimal factor.
   Unresolved scales block export and appear in `calibration_failure`.
   Repeated partial right-axis evidence can also block export. A verified
   second scale still needs evidence associating capacity with the trace.
   A calendar/cyclic dual x axis needs separate tick fits, a declared
   axis convention and distinguishable legend colours for each key.
   SOH alone is insufficient. Automatic selection needs an explicit
   capacity definition on the page or a document definition corroborated
   by a local capacity description. A reversed secondary scale still
   needs consistent ticks. Only symbols with an identifiable key and
   matching ink can be exported as SOH observations.
   After scale checks, `printed_ticks.py` can move systematically displaced
   OCR label centres onto a regular run of mirrored inward ticks. This
   requires agreeing subdivisions and values, including at least three
   labels over half the frame. Shared, secondary and failed axes are excluded.
   Reviewed profile coordinates never move automatically.
4. Reviewed profiles may specify calibrated boxes, masks, colours and
   marker templates. Automatic processing looks for OCR rows aligned
   with line or symbol samples and for framed keys with repeated
   swatches. Confident standalone words and repeated neutral gridlines
   are suppressed. Where suitable, shape matching recovers experimental
   markers separately from continuous fits. On rendered pages,
   `measurements.py` checks repeated PDF glyphs against a same-colour
   connector and visible ink. A vertex alone supplies no observation.
   For experimental markers alongside fits, a unique matching legend path,
   repeated raster detections and visible ink can independently confirm
   filled squares, filled circles or paired diagonal strokes. A fitted
   curve need not pass through each centre. For raster symbol keys, a
   partial match needs a thick visible core and limited ink spilling
   beyond the template.
   `symbols.py` uses raster legend samples, local shape and colour,
   including hollow centres. It can read keys outside a plot and boxed
   two-row keys. In the latter case, several colours must support the
   column. Empty positions stay empty.
5. `traces.py` tests recurring colour peaks for support away from darker
   strokes, rejects isolated arrow shapes and checks dash spacing and
   duty cycle. The extractor links ridges by distance and recent motion.
   Short merges of converging ridges can retain their incoming directions.
   Repeated black dash fragments need consistent spacing and visible gaps.
   Solid and dashed symbols sharing an ink require intervening stroke
   evidence for identification. Short dashes can extend a verified train
   only in an unbranched sequence that repeats its spacing and stroke
   lengths. For a boxed stack of thin line samples, the extractor reads
   full rows including broken strokes, and checks that each colour recurs
   across the panel. Repeated inks can remain pooled. Check
   `identity_ambiguous` and `unresolved_centres` in the group
   metadata. Some observed symbols are deliberately left unlabelled.
   Row-wise sampling supplements steep strokes. Masks exclude detected
   insets and legends. Explicit `x_bounds` and `y_bounds` in axis units can
   restrict a profile independently of its internal tick anchors. A
   cycle sample just below a verified zero tick (within two pixels) can
   snap to zero with an ambiguity flag. Negative or increasing values
   are otherwise allowed.
6. Each nonempty export includes a cyan overlay, pixel and calibrated
   samples, and metadata. Ambiguous axis assignments can stop export.
   OCR, traces and manual profile results all need review.

Automatic discovery uses heuristics. `no_confirmed_candidate_review_required`
means that no candidate was confirmed by those heuristics; it does NOT establish
that the paper has no relevant graph. Review the candidate images.

## Reviewed profiles

The default `example_profiles.json` and `reference_profiles.json` each contain `{}`. These are JSON objects mapping full PDF SHA-256 hashes to lists of plot specifications. By default the extractor reads both and finds no calibrated panels. Keep the tracked defaults empty. Store your own map separately and pass `--profiles FILE`. A renamed PDF still matches. A file with different bytes needs its own review.

Use `--extract-auto` for automatic exports. Adding `--ignore-profiles` skips all profile reads. See [private benchmark inputs](benchmarks.md#reproducing-the-evaluation) for the historical two-map configuration.

For reviewed marker profiles, `marker_template` specifies the source marker
centre and crop radius in native pixels. When the figure shows regularly spaced
measurements, `measurement_grid` gives the first, last and step values in axis
units. The grid restricts the search to expected columns. A candidate still
needs both marker-shaped ink and sufficient colour support. The CSV reports
the detected pixel centre. For pure OCR discovery use `--ignore-profiles`.

Colour groups can contain fragments of several traces. Segment numbers are local to a group. The extractor preserves normalised capacity and cycle units. Converting to Ah or elapsed time requires independent physical information.

## Outputs and review

`report.json` records paper hashes, selections, errors and status. Each extracted
plot has:

- `data.csv` contains `curve_group`, `segment`, `x`, `capacity`, `pixel_x`,
  `pixel_y`, `multiple_ridges_at_x`, `ambiguous_link` and `status`.
- `plot.json`: calibration, units, bounding box, exclusions, colour palette,
  expected curve count if known, extracted segment counts and pixel resolution.
  For a detected capacity-loss title, `y_quantity` distinguishes loss
  from remaining capacity. In particular, linearized loss traces are
  derived trends. Always check the printed units before interpreting
  the CSV column named `capacity`.
- `overlay.png` marks exported samples with cyan dots. A cyan frame shows the plot bounds.

A group can be a marker set, a style-specific trace or an unresolved colour
family. Join `curve_group` to `extracted_groups[].group` in the adjacent
`plot.json`. Check `marker`, `marker_shape` and `identity` for evidence of
observations. A segment number alone cannot establish marker status.
Interpolation belongs to evaluation and never fills the extraction CSV.
Optional `line_style`, `series_hint`, `series_label`, `label_ocr` and
`identity_ambiguous` fields describe the available evidence. Review labels
visually, especially signs and temperature units. Group names may acquire
a style suffix. The CSV columns and the existing profile format are unchanged.

Each paper also has extracted source images. For unfamiliar papers,
`*.candidates.json` and `*_candidates.png` list and illustrate all detected frames.
Red rectangles indicate selected candidates; orange rectangles indicate other
frames. Internal candidate IDs are frame IDs, not publication panel labels.
Source-level `discovery_status` distinguishes `no_frames` from `frames_found`.
Per-candidate statuses include `classification_rejected`, `classified`,
`calibration_failed`, `tracing_failed`, `duplicate_embedded_panel`,
`replaced_by_profile` and `exported`. The report retains failed extraction
attempts with their stage and reason. The pending count can include both
the embedded attempt and the page retry for the same physical panel.

All CSV rows remain `needs_review`, including rows with ambiguous_link=False.
That flag only describes local linking ambiguity; False is not a correctness
certificate. Several ridges can arise from two same-colour curves, open markers,
antialiasing, overlapping curves or annotations. Do not treat rows as independent
experimental replicates or combine segments into a cell without checking them.
At complete occlusions the original values cannot be recovered from the image.

## Correcting / adding calibration

On a desktop, use the click-based editor with a PNG produced by the scanner:

```bash
.venv/bin/python calibrate.py results/PAPER_HASH/p4_image0.png \
  --pdf /path/to/paper.pdf --page 4 --image-index 0 \
  --id capacity_main --x-kind cycles \
  --x-unit 'equivalent full cycles' --y-unit percent \
  --profiles my_profiles.json
.venv/bin/python extract.py /path/to/papers -o reviewed --profiles my_profiles.json
```

The editor asks you to click two plot corners, two labelled x ticks and two
labelled y ticks. Enter the tick values in the terminal. Then optionally sample
legend swatches and exclude inset/legend/annotation rectangles. Repeat with a new
`--id` for the inset itself. Every coordinate refers to the native source PNG,
not a screenshot or resized preview. `--page` is one-based; `--image-index` is
zero-based, as recorded in the candidates JSON. The editor supports embedded
images only. Hand-authored profiles may use `image_index: -1` for the
extractor's 216 dpi page render. Its GUI requires a working matplotlib desktop backend.

Profiles may also be edited as JSON. A profile is keyed by the full PDF SHA-256
and contains a list of plot specifications. Here is one invented specification for a hypothetical panel, to put inside that list.

```json
{
  "id": "practice", "page": 1, "image_index": 0,
  "box": [40,30,540,330],
  "x_calibration": [[40,0],[540,100]],
  "y_calibration": [[30,1],[330,0.5]],
  "x_kind": "time", "x_unit": "days", "y_unit": "fraction",
  "curves": [{"id":"practice_blue","rgb":[30,85,185]}],
  "exclude": []
}
```

`x_scale` / `y_scale` may be `linear` or `log` for manual profiles. Automatic OCR
calibration assumes linear axes. Set RGB explicitly or use `swatch: [x,y]`.
Optional parameters include colour_tolerance (RGB distance), step_pixels,
max_gap_pixels, max_jump_pixels, min_segment_points and min_segment_span.
Do not increase these simply to force a desired curve count.
