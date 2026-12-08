# Battery capacity plot extractor — research prototype

This Python package scans a folder of PDFs, proposes capacity-versus-time/cycle
plots, and digitises coloured curve traces. It runs locally, without an API key.
**It is a review-assisted prototype, not a validated universal extractor.**

## Quick start

Python 3.10 or later recommended. Install Tesseract OCR separately:

```bash
# Ubuntu / Debian
sudo apt-get install tesseract-ocr
python -m pip install -r requirements.txt
python extract.py /path/to/papers -o results --extract-auto
```

On Windows install Tesseract and add its executable directory to PATH.
On macOS install it with `brew install tesseract`.

Place all your research PDFs in the papers folder; subfolders are scanned.
The output directory should be outside the input folder.
The script continues after an individual PDF error and records the error.
Without `--extract-auto`, unfamiliar papers are scanned but not digitised.

## What the program does

1. Uses PDF text to select potentially relevant pages. Pages with no text are
   included for OCR. Extracts sufficiently large embedded images at native
   resolution; renders a page at 216 dpi when no such image is found.
2. Detects rectangular plot frames, including nested inset frames. OCR reads
   rotated y labels and x labels, with shared-axis handling for aligned panels.
3. Selects capacity plots whose x labels mention cycles or time/days/hours.
   Resistance panels are rejected by their y labels, rather than by figure caption.
4. Calibrates axes only when at least three OCR tick labels agree with a linear
   mapping. Automatic calibration is provisional. If it cannot establish a scale,
   it leaves a candidate for manual calibration; it does not invent values.
5. Separates configured legend colours, or coarse colour families for unfamiliar
   plots, and samples vertical ridges at pixel columns. Short pieces are removed.
   Nearby observations are linked into segments; large gaps are left unfilled.
6. Exports numerical samples, pixel coordinates, ambiguity flags, metadata and a
   cyan overlay. An inset is calibrated independently and excluded from its parent.

Automatic discovery uses heuristics. `no_confirmed_candidate_review_required`
means that no candidate was confirmed by those heuristics; it does NOT establish
that the paper has no relevant graph. Review the candidate images.

## The supplied examples

`example_profiles.json` contains manually checked regions, tick calibrations and
legend colours for the exact uploaded PDFs. SHA-256 hashes identify the PDFs;
renaming a PDF does not break its profile. An altered PDF requires a new profile.
These profiles are explicitly recorded as manual calibration, not automatic
recognition. The uploaded PDFs themselves are not included in this package.

| Paper | PDF page | Separate output | x quantity | capacity unit |
|---|---:|---|---|---|
| 36.pdf | 5 | Fig1a | days | fraction of initial |
| 36.pdf | 5 | Fig1b | equivalent full cycles | fraction of initial |
| 36.pdf | 5 | Fig1c | equivalent full cycles | fraction of initial |
| 44.pdf | 4 | Fig2a_main | equivalent full cycles | percent |
| 44.pdf | 4 | Fig2a_inset | days | percent |

The six resistance panels in 36.pdf and Fig. 2(b) in 44.pdf are not extracted.
For 36.pdf, 6 + 14 + 3 legend-colour groups are configured. Each group may contain
several fragments and contamination from its coloured text annotation.
For 44.pdf, 4 charging-rate colour groups are configured. Two cells share each
colour. **The program does not yet reliably distinguish the eight individual
cell curves by solid/dashed style. A segment number is not a cell number.**

`example_results/` contains the actual provisional numerical outputs from these
profiles. They are pixel-based samples, not the original experimental observations.
Normalised capacity is NOT converted to Ah, and cycle counts are NOT converted to
time; these transformations require independent physical information.

To test discovery independently of the manually prepared profiles:

```bash
python extract.py /path/to/papers -o discovery --ignore-profiles --extract-auto
```

Independent discovery on the two embedded example figures selected the three
capacity panels in 36.pdf and the main graph plus inset in 44.pdf, while rejecting
the resistance panels. This is a narrow fixture check, not a general accuracy claim.

## Outputs and review

`report.json` records paper hashes, selections, errors and status. Each extracted
plot has:

- `data.csv`: curve_group, segment, x, capacity, pixel coordinates,
  multiple_ridges_at_x, ambiguous_link and status.
- `plot.json`: calibration, units, bounding box, exclusions, colour palette,
  expected curve count if known, extracted segment counts and pixel resolution.
- `overlay.png`: cyan dots on the source figure for visual checking.

Each paper also has extracted source images. For unfamiliar papers,
`*.candidates.json` and `*_candidates.png` list and illustrate all detected frames.
Red rectangles indicate selected candidates; orange rectangles indicate other
frames. Internal candidate IDs are frame IDs, not publication panel labels.

All CSV rows remain `needs_review`, including rows with ambiguous_link=False.
That flag only describes local linking ambiguity; False is not a correctness
certificate. Several ridges can arise from two same-colour curves, open markers,
antialiasing, overlapping curves or annotations. Do not treat rows as independent
experimental replicates or combine segments into a cell without checking them.
At complete occlusions the original values cannot be recovered from the image.

## Correcting / adding calibration

On a desktop, use the click-based editor with a PNG produced by the scanner:

```bash
python calibrate.py results/PAPER_HASH/p4_image0.png \
  --pdf /path/to/paper.pdf --page 4 --image-index 0 \
  --id capacity_main --x-kind cycles \
  --x-unit 'equivalent full cycles' --y-unit percent \
  --profiles my_profiles.json
python extract.py /path/to/papers -o reviewed --profiles my_profiles.json
```

The editor asks you to click two plot corners, two labelled x ticks and two
labelled y ticks. Enter the tick values in the terminal. Then optionally sample
legend swatches and exclude inset/legend/annotation rectangles. Repeat with a new
`--id` for the inset itself. Every coordinate refers to the native source PNG,
not a screenshot or resized preview. `--page` is one-based; `--image-index` is
zero-based, as recorded in the candidates JSON. The editor supports embedded
images only. Its GUI requires a working matplotlib desktop backend.

Profiles may also be edited as JSON. A profile is keyed by the full PDF SHA-256
and contains a list of plot specifications. Required fields:

```json
{
  "id": "capacity_time", "page": 5, "image_index": 0,
  "box": [105,354,758,872],
  "x_calibration": [[107,0],[709,600]],
  "y_calibration": [[354,1.05],[872,0.65]],
  "x_kind": "time", "x_unit": "days", "y_unit": "fraction",
  "curves": [{"id":"cell_01","rgb":[158,216,153]}],
  "exclude": []
}
```

`x_scale` / `y_scale` may be `linear` or `log` for manual profiles. Automatic OCR
calibration assumes linear axes. Set RGB explicitly or use `swatch: [x,y]`.
Optional parameters include colour_tolerance (RGB distance), step_pixels,
max_gap_pixels, max_jump_pixels, min_segment_points and min_segment_span.
Do not increase these simply to force a desired curve count.

## Validation and remaining work

Run `python -m unittest discover -s . -p 'test_*.py' -v`.
Tests cover linear/logarithmic calibration, rejection of insufficient OCR ticks,
and two synthetic coloured curves with known coordinates and an excluded region.
On that synthetic fixture, capacity deviations must remain below 0.4 percentage
points. This does not estimate error on the research PDFs.

Real-paper results have been overlaid and visually inspected. They have NOT been
validated against author data or an independently digitised reference dataset.
One-pixel coordinate resolution is reported separately from scientific accuracy.

Current weaknesses: borderless graphs, raster text too small for OCR, log axes
without manual settings, partial-text scans, monochrome or grey curves, legends
inside plots, unconventional multi-panel layouts, coloured annotations, curves
with very steep or vertical portions, overlapping colours, and line-style identity.
Embedded-image pages with other vector-only plots can be missed because the
render fallback is used only when no large embedded image exists. Candidate
inspection and manual profiles provide the current correction route.

For a dependable eight-cell extraction from 44.pdf, the next development task is
solid/dashed line and marker classification with an explicit identity model and
manual reference points, followed by comparison with independently digitised
curves. This package does not claim that task is already solved.
