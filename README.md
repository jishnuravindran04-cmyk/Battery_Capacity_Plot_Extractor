# Battery Capacity Plot Extractor

A local Python tool for digitising capacity-versus-cycle and capacity-versus-time plots in lithium-ion battery ageing studies. When a publication shows a curve without providing the underlying measurements, the tool converts visible plot marks into coordinates and supplies an overlay for review.

## Public synthetic demonstration

| Original synthetic plot | Actual OCR extraction overlay |
|---|---|
| ![Two synthetic capacity fade curves in ampere-hours](examples/synthetic/preview.png) | ![Extractor overlay with cyan samples tracing both curves](examples/synthetic/overlay.png) |

The OCR-only run matched all 20 reference coordinates within four cycles and 0.01 Ah. The overlay shows the exported samples in cyan. See the [example files, comparison and reproduction instructions](examples/synthetic/README.md).

## How it works

1. **Find panels.** `extract.py` uses PDF text, embedded images and page renders to locate candidate plots.
2. **Calibrate the axes.** You can supply a calibration profile keyed by the exact PDF hash. Both default profile maps are empty. For other panels, Tesseract OCR reads tick labels and the extractor checks whether they support a consistent scale. `calibrate.py` provides a desktop tool for reviewing or creating a profile.
3. **Digitise and export.** Colour, stroke and marker evidence support curve grouping and coordinate extraction. The tool writes CSVs, plot metadata and review overlays. `evaluate.py` scores an extraction run against a fixed reference.

The pipeline uses Python, PyMuPDF, Tesseract via pytesseract, OpenCV, NumPy and Pillow. SciPy supports benchmark assignment, and Matplotlib provides the calibration editor. See the [pipeline and module guide](docs/methodology.md).

## Install and run

Use Python 3.10 or newer and Tesseract with English language data. The [CI workflow](.github/workflows/ci.yml) targets Python 3.10 and 3.14. The benchmark reproduction used Python 3.14.4 and Tesseract 5.5.0. The following commands use Bash from the repository root. On macOS, install Tesseract with `brew install tesseract`. On Windows, make Tesseract available on `PATH` and use `.venv\Scripts\python.exe` for the virtual environment commands.

```bash
# Ubuntu / Debian
sudo apt-get install tesseract-ocr tesseract-ocr-eng
cd battery_plot_extractor
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
tesseract --list-langs
```

From `battery_plot_extractor/`, try the bundled synthetic PDF.

```bash
work=$(mktemp -d)
.venv/bin/python extract.py ../examples/synthetic/capacity_cycles.pdf \
  -o "$work/extraction" --ignore-profiles --extract-auto
echo "$work/extraction"
```

For your own PDFs, replace the input path with a PDF or directory. Keep `--extract-auto` for OCR exports. To include local calibrations, replace `--ignore-profiles` with `--profiles my_profiles.json`. For scoring your own run, [supply a reference](docs/benchmarks.md#local-references). Use `--jobs 3` for concurrent batch work. Run the test suite from `battery_plot_extractor/`.

```bash
.venv/bin/python -W error -m unittest discover -s . -p 'test_*.py' -v
```

## Private research benchmark

A separate local reproduction from the archived research revision processed **18 papers** with zero paper errors in each mode. The PDFs, reviewed calibrations, reference coordinates, series annotations and discovery diagnostics remain private. The [input manifest](docs/benchmarks.md#reproducing-the-evaluation) identifies the files needed to repeat the study. The public demo and tests run without those files and cannot reproduce the table below.

| Mode | Selected benchmark points matched | CSV exports | CSV rows |
|---|---:|---:|---:|
| Combined profiles and OCR | 157/168 (93.5%) | 84 | 72,859 |
| Pure OCR | 155/168 (92.3%) | 84 | 66,684 |

Combined mode produced 14 profile-based and 70 OCR-calibrated exports. Pure OCR produced 84 OCR-calibrated exports. Point matching measures coverage of selected visual readings on a known corpus. Numerical error is assessed separately on matched points. Extraction precision and performance on unseen publications remain unmeasured. See the [benchmark protocol, splits and results](docs/benchmarks.md).

## Review the outputs

| Output | Use |
|---|---|
| `summary.json` and `report.json` | Check coverage, extraction mode, errors and pending attempts, then locate panel exports. |
| `data.csv` | Read calibrated coordinates and their source pixel positions, with group, segment and review flags. |
| `plot.json` | Check calibration, the printed units, exclusions and evidence for curve or marker identity. |
| `overlay.png` | Compare marked samples with the source panel. |

All rows are marked `needs_review`. A CSV can mix marker centres and dense curve samples across groups. Review the overlay and metadata before interpreting samples as experimental measurements. Overlapping marks, ambiguous legends, incomplete tick labels and multiple axes can cause missed or uncertain outputs. In the private study, three physical panels on paper 42 remained pending in both modes.

## Documentation

- [Verified installation environments and CI](docs/environment.md)
- [Methodology, command options and manual calibration](docs/methodology.md)
- [Benchmark protocol, structural audit and reproduction commands](docs/benchmarks.md)
- [Source publications and verified PDF hashes](docs/references.md)
- [Third-party notices and embedded font license](THIRD_PARTY_NOTICES.md)

## License

The project-owned software is licensed under the GNU Affero General Public License, version 3 only (`AGPL-3.0-only`). See the [full license text](LICENSE).

Third-party materials and dependencies retain their own license terms. See the [third-party notices](THIRD_PARTY_NOTICES.md) and the [DejaVu font notice](examples/synthetic/LICENSE_DEJAVU) for the fonts embedded in the synthetic PDF.

## Academic attribution

MSc Computer Science mini-project with specialisation in Data Analytics at Kerala University of Digital Sciences, Innovation and Technology (Digital University Kerala).

**Project authors** — Anusree S, Jishnu Ravindran and Keerthana V K

**Supervisor** — K Satheesh Kumar
