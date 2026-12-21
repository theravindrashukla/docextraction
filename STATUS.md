# TFL extraction: where things stand (updated 2026-12-21)

## Whole-document extraction (new, 2026-12-21)
Goal: PDF / scanned PDF / DOCX / PPTX / XLSX -> JSON of tables (caption = key), figures (SVG text), text sections (heading = key). Offline, CPU, no LLM.
- Code: `tfl_generator/doc_extract.py` (page helpers) + `pipeline.py` (stages: open_source, ocr_layer, read_lines, mark_running, analyse_pages, assemble, post, result) + one module per job (running, junk, leftovers, columns, despace, numlabel, table_post, office_post, figure_vector, figure_text, layout_check, scan_layer).
- **Library for your own project: `docextract/`** (pip install -e; `docextract.extract(path)`, CLI `docextract file.pdf -o out.json`; models via env DOCEXTRACT_MODELS). Docs in `docextract/docs/`. Re-copy after code changes: `python docextract/scripts/sync_from_dev.py tfl_generator`.
- Test: `cd tfl_generator; ../venv_rocm64/bin/python test_doc.py <213172|201097|cdisc|sas10014|sam40008|205021>`; scans: `scan_test.py name first last`; corpus: `corpus_run.py ../real_test/corpus --out DIR --pages 40`.

### Results (six real reports, 40-52 pages)
| report | tables (value lines) | headings (bookmarks) |
|---|---|---|
| 213172 | 99.6 | - |
| 201097 | 100 | 98.9 |
| cdisc | 100 | 100 |
| sas10014 | 100 (12 figures, all captioned) | 100 |
| sam40008 | 96.7 (1 reference artefact) | 96.8 |
| 205021 | 100 | 94.0 (not heading faults) |
Office files: DOCX 71/71, PPTX 6/6, XLSX 66/66. Scan route: tables 99-100 % on scan copies; multipage scan tables join when only a 'Population:' subtitle lies between pages.

### Done 2026-12-21
- Headings: bold heading inside a block of plain lines (only if its text lies below it); dotted contents lines are not bold text; appendix numbers 'A.3.1.'; two headings on different pages are never joined as one wrapped heading (old bug). UAB consent 12.5 -> 93.8 %, ICH E9R1 43.8 -> 100 %, NCT03471065 no misses.
- Figures: `labels` field (ticks, x_label, y_label, legend, other), rule based, vector figures only.
- pipeline.py refactor: identical output.
- Corpus (45 files, 40 pages; EPAR 130 pages): no crashes; EPAR/product-information numbers match the old run once the page cap is the same. FDA label 215904 80 % and plosmed value lines are the same with the old code (metric change, not a regression).

### Open
- Riltrava EPAR: 5 tables, 0 % value lines (probably text-only tables).
- Three fully scanned corpus files are skipped by corpus_run.py (no text layer); image-only pages inside digital PDFs.
- statr_213498 bookmark score is a bookmark artefact. Product-information files have few bookmarks (score not meaningful).
- Figures: hand-checked figure test; ticks only for vector figures.
- Vision stays layout only; GPU never used for this work.

---- older table-only status (2026-12-14) below ----

## Scope (user, 2026-12-14)
Very poor old scans (such as the FDA 1997 review, skewed, speckled, torn margins) are out of scope. Do not tune for them. Target: clean PDFs and reasonably clean scans such as GSK 3065A1-117. The FDA scan stays only as a stress test and a warning not to over-tune on one report.

## Rule
Vision models give layout only (table area, header, rows, borders). All characters come from the PDF text layer or our OCR reader; rules assign them to cells. No LLM/VLM reads digits. Fully offline.

## Run it (from tfl_generator/)
    ../venv_rocm64/bin/python tatr_extract.py real --pdf report.pdf --out out.json      # add --ocr for scans
Also writes `out.json.layout.txt` (monospace grid, with a list of words that straddle two columns).

## What is in use
- Table model: models/tatr-tfl-v2 (rows from text lines; columns by hand-written rules over word gaps; learned splitters gap_model*.pkl do not beat them).
- Table area: pretrained models/tatr-detection (not trained by us), hybrid with the rules' area on text pages; a crop is split at short "TABLE 22b" caption lines.
- Scan text reader: models/tfl-rec/best.pt (CRNN) via tfl_generator/rec_infer.py with RapidOCR's box detector. Cells that hold ink but no detected word are re-read by the same CRNN with drawn rules masked (`rescue_cells`).
- Switches (env): NO_RESCUE, NO_OVERLAP, NO_CORE, NO_CAPSPLIT = off; CORE_THR (default 0.5), GAP_CW (default 1.8).

## Current results (value cells in the right row and column)
| Set | text PDF | scan |
|---|---|---|
| CDISC 21 pages (degraded copies) | 100 | 99.9 |
| GSK 24 pages | 100 | 96.5-100 |
| SAS 6 pages | 100 | 100 |
| GSK 201097 / 205021 unseen text reports | 100 / 100 | - |
| TRUE scan GSK 3065A1-117, 24 pages (guided the fixes, not blind) | - | 97.0 (581/599 lines) |
| FDA 1997 Seroquel review: very poor scan, out of scope (stress test only), 40 pages | - | 58.9 strict, 64.3 fragment-tolerant |

The 97% on the first true scan does NOT transfer to an unseen old scan. Untrained MinerU (see below) is a separate comparison.

## Open items (in order of value)
1. Page headers/titles can end up inside a scan crop.
2. Remaining 18 missed lines on GSK 3065A1-117: pages 112 and 290 (3 each), 109, 80, 257 (2 each).
3. Not re-run since the latest changes: 104-page CDISC scan test (was 94.5% strict, 96.4% values only).
4. A cleaner second unseen scan, to check the 97% is not tuned to one report (the FDA scan is too poor to judge that).
5. Shelved with the FDA scan: "n | mean" pair tables on bad scans. A stronger setting (CORE_THR=0.85 GAP_CW=0) gets 76-82% there but drops CDISC scans to 92-93% and GSK tuned text to 97.1%, so the safe default stays. Skewed rows and OCR slips on such scans are also out of scope.
6. MinerU: fine-tuning not recommended; possible second reader on scans to flag disagreements.

## How to test
- 102 one-page sets: `DETECTOR=hybrid ../venv_rocm64/bin/python mineru_eval.py ours ../real_test/mineru rules <name>` (about 3 min, CPU)
- Text reports: `test_detect.py` on pages listed in real_test/hyb_201097.json and hyb_205021.json, then `../real_test/score_values.py`
- True scans: `test_true_scan.py src.pdf p1,p2,... out.json`, then `score_values.py src.pdf out.json`
  - GSK 3065A1-117 pages: 100,103,106,109,112,115,118,121,124,127,130,66,67,75,80,85,88,96,163,254,257,260,288,290
  - FDA pages: 1-40. The hidden OCR splits rows into fragments, so also score fragment-tolerantly (a reference fragment counts when its values appear consecutively in one of our rows).
- Never run two GPU jobs at once; GPU runs hot (junction 95-110 C): keep the guards (rec_train.py, rec_watch.sh).

## Scripts
- tfl_generator/retrain_splitter_chain.sh: regenerate scan records, review, retrain splitter, evaluate (about 1 hour).
- tfl_generator/mineru_run.sh, mineru_eval.py: MinerU comparison (offline, venv_mineru).

## History of what changed and why
- 2026-12-11: pretrained TATR table detector added as hybrid default (GSK 201097 text 62.5 -> 100%). MinerU untrained: text CDISC 81.8 (spaced glyphs), scans 97.8-100; our text route 100 on the same files.
- 2026-12-12 (true scan 48.7 -> 88.3%; backups *.before_split, *.before_margin): rec_infer `split_stacked` cuts stacked short entries into lines; gap_ocr_data stamp strip only in the outer 8% margin; whole page used when detector boxes cover <30% of the ink.
- 2026-12-14 (true scan 88.3 -> 97.0%; backups *.before_xrange, *.before_group, *.before_numrow, *.before_rescue, rec_infer.py.before_rowguide):
  1. tatr_extract: overlap-based column assignment, straddle list, layout grid; CLI fixed.
  2. split_stacked: margin stamps stay whole (fixed a regression on GSK one-page scans), tall boxes up to 25 lines are cut, cuts follow neighbouring columns' rows.
  3. Rules: lines of 3 or more bare numbers are never header; dotted leaders stripped from row labels; a label printed left of the row above starts a new group.
  4. rescue_cells (above). Dropped digits were detector misses, not OCR reading errors.
- 2026-12-14 (later; backups .before_split, .before_core): caption split, bare-number lines are data in gap_columns, and "full rows set the columns" so a centred p-value cannot join "n" and "mean". FDA scan 52.7 -> 58.9% strict at the safe default; one-page sets, both text reports and the first true scan unchanged.

## 2026-12-14 (later): whole-document extractor (digital PDFs) = tfl_generator/doc_extract.py
User goal: from a scientific PDF (TFL, CSR, PPT/Excel exported to PDF) get key/value items: heading = key, text until next heading = value; table caption = key, cells = value; figure caption = key, figure saved. Headers, footers, stamps, watermarks removed even when they change per page. Vision gives layout only; characters come from the PDF.
Run (from tfl_generator/): `../venv_rocm64/bin/python doc_extract.py file.pdf out.json [--pages 1-40] [--figdir figs]`. Output items: section / table / figure, plus `removed` (what was dropped and why). Tests: `test_doc.py [213172 201097 cdisc sas10014 sam40008 205021]` (results in real_test/doc_test_all5.txt); synthetic office-style PDFs in real_test/synthetic_office (sheet.pdf from CSV via Calc, report2.pdf).
How it works: (1) lines with font/bold/size/box from PyMuPDF, boxes converted to visual coordinates (rotated pages); (2) running header/footer: same line repeated across pages (digits masked only for page/date-like text), changing text at the same band, page numbers alone on their row, rotated margin text, big diagonal or light text, repeated logos, program stamps ("Source: C:\...\x.sas"); table-like rows are exempt; (3) tables: pretrained detector + tatr_extract grid (drawn-rule grid used only when its row count matches the model's within 1), caption above (Table N. ..., or bold, or capitalised title), footnotes kept as notes; (4) figures: images and vector-drawing clusters (thin rules alone are not figures; clusters of number rows are not figures), axis labels inside the box, caption below/above (a "Table ..." title counts on TFL chart pages), PNG + SVG export, caption carried across a page break; (5) text: headings from size/bold/numbering, wrapped headings joined, text after a table keeps its heading as key with continued=true.
Results (50-page slices): table value lines 96.7-100% (213172 99.2, 201097 98.3, cdisc 100, sas10014 100, sam40008 96.7 (reference artefact), 205021 97.4); bookmarks found as heading/caption 86-100% (cdisc 100, sas 100, sam 92.6, 201097 93.1, 205021 86.0); text lines that are table rows leaked into text 0-2; spreadsheet printout: 140/140 rows, header/footer removed; report PDF: ruled table exact, chart exported with caption. Several fixes were found by these tests (rotated pages, small documents, spreadsheet rows mistaken for headers, ruled route reverted to a row-count guard).
NOT covered: scans (need OCR lines + a layout model for blocks; MinerU2.5 layout stage is a candidate); multi-column page reading order; figure meaning (saved as PNG/SVG + words for a later AI step); tables inside figures only partly (tables win over figure boxes); unnamed graphics (some real charts without a caption, some decorations); leftover repeated composite footers ("CONFIDENTIAL JM2003/..") in SAS/SAM reports; TFL "Population: ..." lines stay in text.

## 2026-12-15: scan route for the whole-document extractor (scan_layer.py + scan mode in doc_extract.py)
`doc_extract.py` now detects image-only PDFs (no text layer on most of the first 5 pages) and runs scan mode: `scan_layer.make_searchable` straightens each page, reads it with OCR and writes a searchable copy (invisible text over the picture). The normal pipeline then runs on it. Prose pages: the engine's own recogniser (keeps spaces; `respace` repairs glued words with the system word list). Monospace pages (SAS tables; test = character width spread < 0.07): our CRNN (size from character pitch). Tables: crop re-read with our CRNN. Figures: ink blobs away from text (side file `.blobs.json`), saved as PNG (no SVG). No bold information in scans; headings come from numbering, size (x1.3) and caption words.
Tests (image-only copies of digital pages, compared with the digital route): `scan_test.py name first last`, `scan_compare.py`. Results: CDISC pp45-58: table cell words 100%, 14/14 table keys with title, body text 96.4%, Protocol/page/date header removed (13 of 14 pages); 213172 pp38-50: tables 99.4%, text 94.0%, 6/6 figures. Digital suite unchanged (doc_test_all8.txt). Speed about 3-6 s per page on CPU.
Other fixes: running-line rules count lines one step apart as the same (OCR jitter); lines of the form "Label: value" whose value changes between pages (Population) are kept; footnotes and column headings are no longer stamps.
Open: pages with several text columns; bold headings in scans; real old scans were not tested here (only clean image copies); small glued-word leftovers; the one missed Protocol line.

### Real scan test (2026-12-15): GSK 3065A1-117 retigabine scan, pages 167-181, scan mode (`tfl_generator/scan_real.py`)
No exact reference exists (the file's own hidden OCR layer is poor: 67.5% dictionary words; ours 79.3%). Against dictionary words of that layer we find 88.0%. Structure: numbered headings, all-capital headings, 1 real figure with caption (chemical structure), 5 ruled tables read; forms with big ink blocks and black redaction bars are no longer called figures (tight ink box, fill ratio, text-heavy test). Fixed on the way: lines of dropped small figures return to the text; header lines for forms. Regression: CDISC scan tables 100%, text 96.4%; 213172 scan tables 99.4%, text 95.7%; digital suite unchanged (doc_test_all9.txt).
Not done / weak: no ground truth for real scans; hand writing and signatures are read as noise words; OCR glue/typos remain in prose ("tit ration"); two-column pages.

## 2026-12-15: figures stored as SVG text (figure_vector.py)
A figure item now holds `svg` (one SVG string: vector paths, real `<text>`, small pictures as base64 PNG) and `svg_kind` ("vector" = copied from the PDF, "traced" = raster outlined into colour shapes with OCR text; used for scans), plus `image` (PNG file) and `svg_file`. The `words` list is gone. Panels of one chart (close side by side or stacked, no caption between) are merged into one figure. Tests unchanged for tables (doc_test_all10.txt); figure items fewer because panels merge (sas10014 35 -> 17, captions same 15). JSON size: 331 KB-2.9 MB for 50 pages. Limits: gradient bars drawn as pictures stay pictures; traced scans lose thin small ticks; the MuPDF viewer does not draw embedded pictures in SVG (browsers do).

## 2026-12-16 checkpoint
See CHECKPOINT.md 'RESUME HERE'. Tables 100% on 5 of 6 real reports (213172 99.6, sam40008 96.7 artefact); heading recall 94-100; figures on 201097 fixed; corpus (45 clinical/regulatory files) analysis pending; scan multipage join and pipeline.py refactor open.
