# Battery Capacity Plot Extractor

Digitising capacity-versus-cycle and capacity-versus-time curves from published lithium-ion battery ageing studies.

MSc CSDA mini-project at **Kerala University of Digital Sciences, Innovation and Technology (Digital University Kerala)**, supervised by **K Satheesh Kumar**.

- **Authors:** Anusree S, Jishnu Ravindran, Keerthana V K

## Repository structure

- [`battery_plot_extractor/`](battery_plot_extractor/) — Core Python package, calibration tool, tests, example profiles, reference papers, and batch run results:
  - [`extract.py`](battery_plot_extractor/extract.py) — PDF scanning, panel discovery, OCR axis calibration, curve/marker extraction, and overlay generation
  - [`calibrate.py`](battery_plot_extractor/calibrate.py) — Interactive click-based manual calibration utility
  - [`test_extraction.py`](battery_plot_extractor/test_extraction.py) — Unit tests (`python -m unittest discover -s . -p 'test_*.py' -v`)
  - [`README.md`](battery_plot_extractor/README.md) — Detailed installation, usage, and methodology notes
  - [`example_profiles.json`](battery_plot_extractor/example_profiles.json) & [`example_results/`](battery_plot_extractor/example_results/) — Manually calibrated reference examples
  - [`Reference Papers/`](battery_plot_extractor/Reference%20Papers/) — 18 battery ageing PDFs used for evaluation
  - [`results/`](battery_plot_extractor/results/) — Batch evaluation outputs (`01_latest_run` and `02_baseline`)
- [`output/pdf/`](output/pdf/) — Mini-project report PDF ([`Battery_Capacity_Plot_Extractor_Report.pdf`](output/pdf/Battery_Capacity_Plot_Extractor_Report.pdf)), Overleaf archive, and LaTeX source ([`overleaf/`](output/pdf/overleaf/))

## Quick start

```bash
cd battery_plot_extractor
# Install Tesseract OCR (Ubuntu / Debian)
sudo apt-get install tesseract-ocr

python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python extract.py "Reference Papers" -o results/custom_run --extract-auto
```

Run the test suite:

```bash
cd battery_plot_extractor
python -m unittest discover -s . -p 'test_*.py' -v
```
