# docextract

Documents → JSON. Input: digital PDF, scanned PDF, DOCX, PPTX, XLSX.
Output: **tables** (caption = key, header + rows, footnotes, multipage joined), **figures** (caption = key, PNG + SVG string, axis/legend text),
**text sections** (heading = key). Offline, CPU only, no LLM. Vision models give layout only; every character comes from the PDF text layer or OCR.

## Install
```bash
pip install -e .            # from this folder (uses your venv; needs pymupdf, torch, transformers, rapidocr-onnxruntime, scikit-learn)
export DOCEXTRACT_MODELS=/path/to/models      # folder that holds tatr-tfl-v2/ and tatr-detection/ (and tfl-rec/ for scanned PDFs)
# DOCX/PPTX/XLSX input also needs LibreOffice (soffice) on PATH
```
Existing environment without install: `PYTHONPATH=/path/to/docextract python -m docextract file.pdf`.

## Use
```python
import docextract
docextract.configure(models_dir="/path/to/models")        # or env DOCEXTRACT_MODELS
r = docextract.extract("report.pdf", pages="1-40", figdir="figs")
for t in r.tables:   print(t["key"], t["pages"], len(t["rows"]))
for f in r.figures:  print(f["key"], f["labels"]["x_label"])
r.to_json("out.json")
```
CLI: `docextract report.pdf -o out.json --pages 1-40 --figdir figs`

## Docs
- [docs/OUTPUT.md](docs/OUTPUT.md) – exact JSON fields
- [docs/INTEGRATION.md](docs/INTEGRATION.md) – put it into your project (models, rules, your own parts)
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) – stages and modules, one job per module
- [docs/RULES.md](docs/RULES.md) – the rules and their thresholds (`docextract.tune`)
- [docs/MODELS.md](docs/MODELS.md) – which models are used for what
- [docs/QUALITY.md](docs/QUALITY.md) – measured results and known limits

## Rules of the design
vision = layout only · digits and text from the PDF/OCR · offline · no LLM · clean files only (very poor old scans are out of scope) · CPU only (GPU not used) · one module = one job.
