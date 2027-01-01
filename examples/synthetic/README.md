# Synthetic capacity-versus-cycle demo

Two deterministic quadratic capacity-fade series illustrate the workflow. The PDF joins ten vertices per series from cycle 50 to 950 at 100-cycle intervals. The values are synthetic and carry no experimental interpretation.

| File | Contents |
|---|---|
| `capacity_cycles.pdf` and `preview.png` | Original one-page plot and a full-page preview |
| `ground_truth.csv` | Cycles and capacity in Ah used at the plotted vertices |
| `data.csv`, `overlay.png` and `plot.json` | Unmodified extractor CSV, cropped overlay and calibration metadata |
| `generate.py` and `compare.py` | Deterministic input generator and comparison utility |

The PDF embeds subsets of DejaVu Sans and DejaVu Sans Bold. Keep the [font copyright and license notice](LICENSE_DEJAVU) with the PDF, including regenerated copies.

## Reproduce

Use the [project installation instructions](../../README.md#install-and-run). From the repository root, run the following Bash commands in a fresh temporary directory. You can use the bundled PDF in place of the regenerated one to rerun extraction alone.

```bash
work=$(mktemp -d)
python=battery_plot_extractor/.venv/bin/python
"$python" examples/synthetic/generate.py "$work/input"
"$python" battery_plot_extractor/extract.py "$work/input/capacity_cycles.pdf" \
  -o "$work/run" --ignore-profiles --extract-auto
"$python" examples/synthetic/compare.py "$work/input/ground_truth.csv" "$work"/run/*/*/data.csv --strict
```

The recorded run used Python 3.14.4, Matplotlib 3.11.2, PyMuPDF 2.2 and Tesseract 5.5.0 with English data. Font rendering, OCR and dependency versions can affect the extracted coordinates. The generator uses the project dependencies and a fixed PDF timestamp. The strict check exits nonzero if the expected references are missing or exceed either tolerance.

## Recorded result

The extractor exported one panel and 976 rows in pure OCR mode, with no manual calibration. The comparison script uses the generator’s colours to associate the blue group with Series A and the rust-coloured group named `red` with Series B. The extractor reports colour families. The comparison takes the nearest extracted sample in that group within ±4 cycles and checks its absolute capacity error against 0.01 Ah. The thresholds correspond to roughly four pixels on each calibrated axis. Matching uses the x coordinate alone and the windows around the reference cycles do not overlap.

| Series | Exported rows | Within both tolerances | Capacity MAE | Maximum absolute capacity error |
|---|---:|---:|---:|---:|
| A | 488 | 10/10 | 0.001687 Ah | 0.002474 Ah |
| B | 488 | 10/10 | 0.002007 Ah | 0.002812 Ah |

The maximum cycle error was 0.923 cycles in each group. The 976 rows are dense line samples, while the comparison checks 20 known vertices. All exported rows carry `needs_review`. This fixture exercises linear OCR calibration and well-separated traces in a clean plot. It provides no estimate of extraction precision, marker recovery or performance on published figures.
