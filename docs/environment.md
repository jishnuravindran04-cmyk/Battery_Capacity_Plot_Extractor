# Installation and environment

## Normal installation

Use the [installation commands](../README.md#install-and-run) with a fresh Python virtual environment. Python 3.10 is the tested minimum. Linux x86-64 was verified on Ubuntu 26.04.1 with Tesseract 5.5.0 and the English language package. The two Python endpoints below describe earlier local installation checks before the private fixtures were replaced. Other Python versions and operating systems were outside this check.

| Dependency | Role | Python 3.10.19 | Python 3.14.4 |
|---|---|---|---|
| PyMuPDF | PDF rendering, text and vector geometry | 1.28.2 | 2.3 |
| NumPy | Pixel arrays and numerical processing | 2.2.6 | 2.6.0 |
| Pillow | Image operations and overlays | 12.3.0 | 13.0.0 |
| OpenCV headless | Image processing and morphology | 5.1.0.95 | 5.1.0.95 |
| pytesseract | Bridge to the system Tesseract executable | 0.3.13 | 0.3.13 |
| SciPy | Assignment and spatial indexing | 1.15.3 | 1.18.1 |
| Matplotlib | Calibration editor and synthetic input generation | 3.10.9 | 3.11.2 |

All seven direct Python dependencies are used by the project. The test runner is Python's standard-library unittest. Install the native Tesseract executable and its English language data separately. The requirements specify PyMuPDF 1.24.3 or newer and the code imports `pymupdf`.

The normal requirements use lower bounds and let pip resolve compatible wheels for the selected interpreter. Earlier local checks reported 148 tests and the 20-coordinate demo passing on both interpreters. The current 149-test suite and strict demo were checked locally on Python 3.14.4 with the benchmark dependencies. The new suite uses synthetic reference data.

## Benchmark reproduction environment

The reproduced benchmark used Python 3.14.4 on Linux x86-64, Tesseract 5.5.0 with Leptonica 1.86.0, and English OCR data. The English trained-data SHA-256 was `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`. Each mode used three workers, with `OMP_THREAD_LIMIT=1` and `OPENBLAS_NUM_THREADS=1`.

The [benchmark constraints](../battery_plot_extractor/constraints-benchmark.txt) record the Python distributions present during that run. Constraints fix the versions of packages selected by the normal requirements. Only those packages and their dependencies are installed. The file records the reproduction environment separately from normal installation and CI.

From `battery_plot_extractor/`, use a clean Python 3.14.4 virtual environment for the [private benchmark reproduction commands](benchmarks.md#reproducing-the-evaluation). These versions alone cannot reproduce the study without its private inputs.

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -c constraints-benchmark.txt
.venv/bin/python -m pip check
```

## Continuous integration

The [workflow](../.github/workflows/ci.yml) targets Ubuntu 26.04 with Python 3.10 and 3.14. On pushes to main and pull requests, it installs Tesseract and the normal Python requirements, runs the warnings-as-errors suite and extracts the bundled synthetic PDF in OCR-only mode. The strict comparison checks for all 20 reference coordinates within four cycles and 0.01 Ah. It checks the numerical outputs directly across environments.

Local verification used the bundled synthetic input and repository test fixtures. These results are local. Hosted CI remains unverified.
