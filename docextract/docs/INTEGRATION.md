# Integrating into your project

## 1. Python library (recommended)
```bash
pip install -e /path/to/docextract
```
```python
import docextract
docextract.configure(models_dir="/data/models")
result = docextract.extract(path, pages="1-60", figdir="out/figs")
my_pipeline(result.tables, result.figures, result.sections)
```
All modules live inside the package (`docextract._core`) with relative imports, so names like `running`, `junk`, `columns` cannot clash with your code.
Nothing is read from the current folder; nothing is written except `figdir` and a temp folder (Office → PDF conversion).

## 2. Your own models
The code looks for models by folder name under `models_dir`:

| folder | used for | replace with |
|---|---|---|
| `tatr-tfl-v2` | table cell structure (Table Transformer, fine-tuned) | any HF `TableTransformerForObjectDetection` folder with the same labels |
| `tatr-detection` | find tables on a page | same |
| `tfl-rec/best.pt` | text recogniser for scanned pages (scan route only) | your recogniser (same input/output as `rec_infer.Reader`) |
Small models ship inside the package (`_core/*.pkl`: `digital_model.pkl` is used; `gap_model*.pkl` are unused by default); override the folder with env `DOCEXTRACT_DATA`.
To use a different table model without moving files: `docextract.configure(models_dir="/my/models")` and put `tatr-tfl-v2/` there.

## 3. Your own rules
Table thresholds: `docextract.tune(header_sim=0.6, footnote_max_len=500)` (names in docs/RULES.md; a typo raises `KeyError`).
Rules that are code (header/footer, watermark, headings, captions) are one small function each in `_core/`:
`running.py` repeated lines · `junk.py` watermarks/stamps · `leftovers.py` dotted contents lines · `columns.py` two-column order ·
`despace.py` letter-spaced text · `numlabel.py` split section numbers · `table_post.py` multipage/footnotes/duplicates · `figure_text.py` axis/legend.
Edit the module, or post-process `result.items` in your own code (items are plain dicts).

## 4. Command line / other languages
`docextract file.pdf -o out.json` prints the same JSON; call it as a subprocess from any language. Exit code is non-zero on error.

## 5. Keep in sync with development folder
`python scripts/sync_from_dev.py ../tfl_generator` copies the working modules again and fixes imports/paths (the development folder stays the place where you change code).

## Requirements and limits
CPU only; ~1–6 s/page digital, ~5 s/page scan. Office input needs LibreOffice. Very poor old scans are out of scope. One extraction at a time per process (module-level caches).
