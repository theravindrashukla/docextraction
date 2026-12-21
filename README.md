# docextract – clinical document extraction

Turns **PDF, scanned PDF, DOCX, PPTX and XLSX** into JSON:
- **tables** – caption = key, header + rows, footnotes, multipage tables joined
- **figures** – caption = key, PNG + SVG string, axis/legend text
- **text sections** – heading = key

Offline, CPU only, no LLM. Vision models give layout only; every character comes from the PDF text layer or OCR.

## What is in this repo
| Folder / file | What it is |
|---|---|
| `docextract/` | **The library** (pip-installable). Start here: `docextract/README.md`, docs in `docextract/docs/` |
| `tfl_generator/` | Development code (the modules are copied into the library by `docextract/scripts/sync_from_dev.py`), test scripts (`test_doc.py`, `scan_test.py`, `corpus_run.py`) |
| `STATUS.md`, `PLAN.md`, `CHECKPOINT.md`, `HANDOFF.md` | Project status, plan and notes |

Not in this repo: the models (large) and the test PDFs. Models are on Hugging Face.

## Quick start
```bash
git clone <this repo>
cd <repo>/docextract
pip install -e .
# models (private Hugging Face repo): tatr-tfl-v2, tatr-detection, tfl-rec
hf auth login
hf download YOUR_HF_NAME/docextract-models --local-dir ~/docextract-models
export DOCEXTRACT_MODELS=~/docextract-models

docextract report.pdf -o out.json --pages 1-40
```
```python
import docextract
r = docextract.extract("report.pdf", pages="1-40", figdir="figs")
print(len(r.tables), len(r.figures), len(r.sections))
```
DOCX / PPTX / XLSX input needs LibreOffice (`soffice`) on PATH.

## Models
| Model | Job | Needed |
|---|---|---|
| `tatr-tfl-v2` | table structure | always |
| `tatr-detection` | find tables on a page | always |
| `tfl-rec/best.pt` | text reader for scanned pages | scanned PDFs only |

Upload them with `docextract/scripts/upload_models_to_hf.py` (about 260 MB).

## Results (6 real clinical reports, 40–52 pages)
Tables found exactly: 96.7–100 % (five of six at 99.6–100 %). Headings: 94–100 %. Office files: DOCX 71/71, PPTX 6/6, XLSX 66/66 tables.
Scope: clean digital files and reasonably clean scans. Very old or poor scans are out of scope (they run, but are not tuned).

## Documentation
`docextract/docs/`: OUTPUT (JSON fields), INTEGRATION (use in your project), ARCHITECTURE (pipeline stages), RULES (thresholds), MODELS, QUALITY.
