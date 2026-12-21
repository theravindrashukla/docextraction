# CHECKPOINT (short; update after every milestone)  — last update 2026-12-15 (lead)

## Where we are
Goal: PDF / DOCX / PPTX / XLSX -> JSON of tables (caption=key), figures (SVG text), texts (heading=key). Offline, no LLM, vision = layout only. Details: PLAN.md. Status of old work: STATUS.md.

## Done (working, tested)
- doc_extract.py: digital PDF pipeline (running header/footer removal, headings, ruled/unruled tables, figures as SVG string, captions). Six reports: tables 96.7-100%.
- Scan mode (scan_layer.py): clean scans; tables 99-100% on scan copies; real scan 3065A1 reads better than its own OCR layer.
- Figures: svg inline (figure_vector.py), panels merged; false figure captions from body sentences fixed; black redaction boxes ignored.

## Thread results so far
- FORMATS done: convert_input.py + office_post.py; DOCX tables 66/71 rows, PPTX 6/6, XLSX 66/66 + wide sheet 40/40; headings all found. Open (to TABLES): unruled table continuing without caption, nested table, one lost row in 52-row table.
- TABLES built table_post.py (multipage join: 213172 65->50 tables, CDISC 37->35; orphan captions; footnotes with cell links; merged-cell checks; duplicates). Hooked in run(); NO_TABLE_POST=1 switches off. Full six-report numbers pending (machine load ~50, runs slow).
- LEAD figures: SAS10014 now 12 figures, all captioned, 0 unnamed (black redaction polygons ignored, body-text 'Figure N.' sentences no longer captions); tables still 100%.
- TABLES fixed the 3 DOCX failures: office tables DOCX 71/71, PPTX 6/6, XLSX 66/66 (leaked continuation rows, nested table stored under `nested`, split-word repair from page vocab, cut header folded). Real-report rerun with new code pending; 201097 98.3% and sam40008 96.7% still below 99%.
- TEXT: all 7 synthetic junk cases pass (diagonal/light/picture watermark, signature, stamp, dirt, barcode); six-report regression pending.

## Running now (threads; each logs to real_test/plan_runs/<name>.md)
FORMATS (office->PDF, convert_input.py) | TABLES (table_post.py) | TEXT (formatting, headers, watermarks, 2-column) | LAYOUT (layout_check.py) | CORPUS (clinical/regulatory test files in real_test/corpus/) | lead: figures + integration.

## Rules that stay true
vision = layout only; digits/text from PDF text layer or our OCR; offline; no LLM; clean files only; CPU only (GPU hangs: never without telling the user); everything modular (one module = one job, doc_extract.py only wires); no commit unless asked; simple English for the user.

## Next (lead)
1. collect thread results; run full suite (test_doc.py 6 reports, scan_test.py, corpus_run.py) and compare with gates in PLAN.md
2. refactor doc_extract.py into stage pipeline (pipeline.py) once threads are idle
3. update STATUS.md; final report to user

## How to resume after a crash
cd tfl_generator; ../venv_rocm64/bin/python test_doc.py <names> ; read real_test/plan_runs/*.md and the .v* / .lead* backups of doc_extract.py if a file is broken (python -c "import ast;ast.parse(open('doc_extract.py').read())").

## Event log
- 2026-12-15 ~04:30 IST: usage limit hit; TEXT, TABLES, LAYOUT, CORPUS threads stopped (work saved in their logs). Resumed after reset via SendMessage.
- 2026-12-15 later: TEXT added despace.py (letter-spaced text), leftovers.py (dotted contents lines, link/(continued) stamps), columns.py (two-column order; FDA label highlights), numbered-heading fix; synthetic: 7/7 junk kinds pass, 2-column 4/4, footers 12/12 headings. Six-report regression pending.
- LEAD: false figures from coloured boxes behind text fixed (_covers/backdrop in find_figures; NCI consent 12 pages: 38+ -> 2 figures). scan_layer respace: 'Randomiz at ion' regression fixed.
- CORPUS: 45 clinical/regulatory files in real_test/corpus/ (fda_label, fda_review, ema, ich, protocol_sap, icf, journal, office_origin); runner corpus_run.py --resume; analysis paused until the regression finishes.
- OPEN: sas10014 table score reported 89.8% by LAYOUT (my run said 100%): verifying.
- 2026-12-15 night: SAS10014 drop 89.8% -> 100% fixed (regex in extract_tables matched "0.66" as 2 values and discarded drawn grids; plus _same_words guard). LAYOUT done: layout_check.py lifts 205021 97.4->99.3. TEXT: cdisc header leftover fixed (find_running local_run). Figure backdrop/long-rule fixes in find_figures (FDA label false figures). Next: full six-report run, corpus rerun, pipeline refactor.
- 2026-12-15 night (lead full run, final code): 213172 tables 99.6%; cdisc 100%; sam40008 96.7% (1 reference artefact); sas10014 100%; 201097/205021 100% per TABLES thread. Figures 213172 unchanged vs before (32 items, 5 unnamed). Open: heading recall <97% on 205021/sam40008/201097/cdisc (TEXT working), corpus re-score (EPAR 100+ pages), scan re-test, pipeline refactor.
- 2026-12-15 night: TEXT round 2: heading recall 205021 94.0, sam40008 92.6, 201097 98.9, cdisc 95.7, sas10014 100 (numlabel.py joins split section numbers; journal stamps ok). sam40008 misses = bullet lists read as false tables (TABLES to fix); cdisc p45 table 14-1.03 not found. SAS10014 figures now 23 (pp69-79 each have 2 plots: linear + 'Semi-logarithmic Plot'; second one unnamed) - decide: name second plot from the label line.
- 2026-12-15 late (lead, final-code full run, file real_test/plan_runs/lead_full3.txt): tables 213172 99.6, 201097 100, cdisc 100, sas10014 100 (12 figs all captioned), sam40008 96.7 (artefact), 205021 100. Heading recall: 201097 98.9, cdisc 100, sas10014 100, sam40008 96.8, 205021 94.0 (misses are not heading faults). Fixed: precedence bug `1 - T_ZONE * H` in find_running (every line counted as footer zone; removed table row labels + footnotes in short scans, and caused SAS figure/leftover noise); footnotes exempt from template rule; second plot inherits caption.
- Scan route (cdisc 45-58): per-page table tokens equal digital; overall compare 87% only because digital merges 3-page table, scan does not (section text between pages blocks merge_pages.only_notes). Scan heading 'Population:' stays text (no bold info).
- OPEN: corpus re-score (CORPUS thread, EPAR >=100 pages), scan multipage merge, 205021 heading misses, pipeline.py modular refactor, STATUS.md update, final report.
- 2026-12-15 figures: 201097 caption-only 24 -> 0 (KM charts were dropped as 'numeric' + table-in-chart rule; list-of-figures pages are text; sentence 'Figure 6.17. The trend is ...' not a caption). 213172 still 4 unnamed + 2 caption-only.

## RESUME HERE (saved 2026-12-16 by lead; user will resume in the morning)
STATE: tables on 6 real reports 100% (213172 99.6%, sam40008 96.7% = 1 reference artefact). Heading recall: 201097 98.9, cdisc 100, sas10014 100, sam40008 96.8, 205021 94.0 (misses not heading faults). Figures: 201097 17/17 ok; 213172 has 4 unnamed + 2 caption-only (source artefacts: p43 no graphic, p62 no caption). Doc-level code: tfl_generator/doc_extract.py (backups .lead1-.lead5, .v1-.v19, .tb1).
THIS SESSION FIXED: header-zone precedence bug (1 - T_ZONE * H) in find_running; footnotes exempt from template rule; regex in extract_tables matched '0.66' as 2 values; _same_words guard; false figures (backdrops, long rules, text frames); chart dropped as numeric (drawn_weight); table-inside-chart -> chart (needs figure caption above, no table caption); list-of-figures pages are text; sentence 'Figure n. The ... is' not caption; second panel inherits caption.
THREADS (all idle/finished unless noted): FORMATS done (DOCX 71/71, PPTX 6/6, XLSX 66/66); TABLES done (table_post.py, list_like, group rows); TEXT done (despace.py, leftovers.py, columns.py, numlabel.py); LAYOUT done (layout_check.py; 2nd vision model did not help); CORPUS (ad8b118f5e9726904) was asked to analyse real_test/plan_runs/corpus_run2.log + corpus/_out2 and route fixes: check corpus.md for its report.
OPEN, in order: (1) read CORPUS report, fix real failures per family (bookmark recall low on statr_213498 10.7, uab consent 12.5, riltrava/dupixent PI 28-33, ICH_E9R1 43.8); (2) figures: hand-checked figure test, axes/legend text as structured field, check corpus figure counts (labels 7-10, rutgers 11); (3) scan route: multipage table join (section text between pages blocks table_post.merge_pages only_notes), scan headings have no bold; (4) pipeline.py modular refactor of doc_extract.py; (5) update STATUS.md, memory; final simple-English report.
RULES: GPU never without telling user; CPU only so far. Run one test at a time. test: cd tfl_generator && ../venv_rocm64/bin/python test_doc.py <name> (names 213172 201097 cdisc sas10014 sam40008 205021); scan: scan_test.py + scan_compare.py.

## 2026-12-21 session (lead)
- Step 1 corpus: bookmark misses were mostly bookmark artefacts. Real fixes in doc_extract.py: bold heading line inside a block with plain lines (nlines now = bold run; UAB consent 12.5 -> 15/16), appendix numbers 'A.3.1.' bold smaller than body (E9R1 43.8 -> 100). Backup: tfl_generator/doc_extract.py.pre_next1. Six-report regression unchanged.
- Step 2 figures: figure_text.py -> item['labels'] {ticks,x_label,y_label,legend,other} (rule based; vector figures only).
- Step 3 scan: table_post.only_notes ignores 'Population: ...' subtitle lines (SUBTITLE); cdisc scan pages 45-58: 14 -> 12 tables. Backup table_post.py.pre_next3.
- Step 4/5: LIBRARY at docextract/ (pip -e; docextract.extract/configure/tune; CLI; docs/ OUTPUT, INTEGRATION, ARCHITECTURE, RULES, MODELS, QUALITY). Modules copied by docextract/scripts/sync_from_dev.py (relative imports, paths via _core/_paths.py, models via DOCEXTRACT_MODELS). Verified: same output as dev on SAS10014 p60-70, scan and DOCX routes run from other cwd.
- DONE 2026-12-21: pipeline.py (Job + 8 stages, STAGES list); doc_extract.run delegates (backup doc_extract.py.pre_pipeline); six-report scores unchanged; library output identical. Note 205021 now 27 tables (was 31) from the SUBTITLE merge rule: 4 plausible continuations (e.g. Table 7 pp27-28), value lines still 100%.
- OPEN: corpus rerun with --pages 100+, STATUS.md update, final report.
- 2026-12-21 NCT03471065 root cause (rules, no model): (1) my bold-run change made bold table labels ('Title','Objective') headings -> now only when the text lies below the heading, and dotted contents lines do not count as bold lines; (2) latent bug: two headings on different pages were joined as one 'wrapped heading' (y compared across pages) -> same page only. NCT03471065 recall 0 misses; six reports unchanged (cdisc 53->66 headings, recall 100%). Library re-synced.
