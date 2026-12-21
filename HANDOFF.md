# TFL PDF -> JSON/Markdown model: project handoff

Paste or point Claude at this file when you resume on Linux. It is the full context of the work so far.

## Goal
Train a model that converts clinical-trial TFL PDFs (Tables / Figures / Listings) into JSON:
`{ "<table caption>": "<table in markdown + footnotes>" }`
- A table spanning several pages (more than 2 is common, up to 20+) becomes ONE key/value.
- Repeated column headers, repeated footnotes and "(continued)" markers are NOT repeated in the value.
  Footnotes are appended ONCE at the end of the value.
- Must identify and ignore page headers, footers, watermarks and signatures.
- Real TFLs usually have no grid lines (whitespace columns, optional top/bottom/header rules).
- Must run on CPU at inference time.
- Real input mix: ~80% digital PDFs (text layer present), ~20% scanned.

## Decisions made
1. **Hybrid, two paths + router**
   - Digital path (CPU, no GPU needed): PyMuPDF words+coordinates -> small classifier labels each word
     (header/footer/watermark/signature/caption/table/footnote) -> rule-based column/row reconstruction -> markdown.
   - Scanned path: fine-tune **Granite-Docling-258M** (fallback: SmolDocling-256M) per page image with LoRA,
     then quantize (INT8/ONNX) for CPU. Qwen2.5-VL-3B/7B only as an optional teacher/fallback (too slow on CPU).
   - Router: if the PDF has a usable text layer -> digital path, else -> model.
2. **The model works per PAGE.** Multipage merging is done in post-processing code: group pages by caption +
   "(continued)" marker, drop repeated column headers, append footnotes once. Do not ask the model to read 24 pages at once.
3. Training hardware: AMD Radeon RX 7800 XT, 16 GB (gfx1101), Windows 11. NO CUDA.
   User chose Option A: get ROCm PyTorch working on Linux (switching to Linux is acceptable).
   Fallback Option B: rent an NVIDIA GPU for a few hours of LoRA training (258M model, cheap), run inference on CPU.
   Time-box the ROCm attempt (~1 hour); if `check_gpu.py` doesn't PASS, take option B.

## What exists (folder: tfl_generator/)
- `generate_tfl.py` - synthetic TFL PDF generator + ground truth (reportlab; optional PyMuPDF for PNGs).
- `augment_scans.py` - turns ~20% of docs into scan-looking JPEGs (skew, blur, noise, shadow, JPEG).
- `check_gpu.py` - run on Linux after installing ROCm PyTorch; prints PASS/FAIL.
- `requirements.txt`

### Generator details
- Table types: demographics, disposition, AE by SOC/PT (optional events columns, optional severity breakdown),
  efficacy by visit (1-4 parameters), lab shift (2-level headers), AE listing (up to 170 subjects, wrapped cells,
  subject ID shown only on first row of a subject).
- Page furniture: sponsor/protocol header, "Page X of Y" (global or per-table), program-path/run-time footer,
  diagonal watermarks, signature blocks with scribbled signature (last page of last output).
- Style randomised per doc: font family/size, Letter/A4, landscape/portrait, rule style, title style,
  continued marker text, footnotes repeated on every page vs last page only, pinned vs flowing footnotes.
- Output dirs under `--out`:
  - `pdfs/`, `images/` (PNG, `--render --dpi 150`), `images_scan/` (after augment_scans.py)
  - `labels/<id>.json`: doc-level target `{caption: markdown+footnotes}`
  - `layout/<id>.json`: per-page element boxes (role, bbox in PDF points, origin top-left), plus per-page
    caption / continued / page_in_table / n_pages / markdown
  - `dataset.jsonl` (per doc), `dataset_pages.jsonl` (per page: image, caption, continued, target_markdown, scanned)
- Markdown conventions: spanning headers flattened to "Group / Sub" in ONE header row; hierarchy indentation kept
  as NBSP (U+00A0) x2 per level (`--md-no-indent` to drop, `--md-bold` to bold row labels); layout-only spacer rows omitted.
- Caption key = printed title lines joined by a space, without the "(continued)" marker.
- Last generated set: 500 docs, 4173 pages, 991 tables, 474 tables span >= 3 pages (max 24 pages),
  100 docs / 870 pages converted to scan style. Seed 1.

### Regenerate on Linux (deterministic per seed; the 795 MB data folder need not be copied)
```
pip install -r requirements.txt
python generate_tfl.py --out ../tfl_data --num-docs 500 --render --dpi 150
python augment_scans.py --data ../tfl_data --frac 0.2
```

## Known limitations / ideas
- Numbers are random: Total column is not the sum of arms, values not clinically consistent (irrelevant for layout training).
- No figures, rotated pages, decimal alignment, by-subgroup page breaks yet. Add those if the real TFLs have them.
- Only standard PDF fonts (no >= / plus-minus glyph coverage); text uses ">=" instead.
- Real TFL samples (CDISC pilot study, PHUSE TFL examples) are not used yet. `--from-json` renders custom specs
  (see `load_json_tables` docstring); convert a few real tables to that format for realism.
- Skewed scan images shift boxes in `layout/`; use the unskewed images for detection-box training.
- Validate on REAL PDFs before trusting synthetic-only results; hold out some real files as a test set.

## Next steps (in order)
1. Linux: install ROCm PyTorch for the RX 7800 XT, run `python check_gpu.py`
   (if it fails, retry with `HSA_OVERRIDE_GFX_VERSION=11.0.0`; if still failing -> Option B).
2. Digital path (no GPU): word extraction with PyMuPDF; label words from `layout/` boxes; train classifier
   (gradient boosting or small LayoutLM-style model); column/row reconstruction -> markdown; multipage stitcher;
   score against `labels/` (exact-match and cell-level F1).
3. Scanned path: LoRA fine-tune Granite-Docling-258M on `dataset_pages.jsonl` (image -> target_markdown),
   evaluate per page, then quantize for CPU and time it (dense pages = thousands of tokens; expect tens of seconds/page).
4. Router + end-to-end evaluation on real PDFs.

## Environment notes
- Original machine: Windows 11, Python 3.14, reportlab + PyMuPDF installed, no torch. GPU AMD RX 7800 XT 16 GB.
- WSL2 was present with only the docker-desktop distro; Ubuntu not installed. Native Linux is the other route.
- Pitfall seen: editing the generator with multi-line string replaces failed silently because the file had CRLF line
  endings on Windows. On Linux use LF.
