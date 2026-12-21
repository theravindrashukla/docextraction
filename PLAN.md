# Plan: any scientific document -> tables, figures, texts (offline, no LLM)   (started 2026-12-15)

Goal (user): input = PDF, or DOCX / PPTX / XLSX (converted to PDF first). Output JSON: tables (caption = key), figures (SVG text or image path), texts (heading = key, rest = value, formatting kept). Target 99% on tests. Standing rules: vision gives layout only, characters come from the PDF text layer or our OCR; fully offline; no LLM; clean files only; one GPU job at a time and none without telling the user (CPU only for now).

## Work packages (each has an owner thread; files are separate to avoid clashes)
1. FORMATS   convert_input.py (docx/pptx/xlsx/odf -> PDF with LibreOffice), office test files (docx with ruled/unruled/merged/nested/multipage tables, charts, images; pptx; xlsx), slide handling (slide title = heading), fix what breaks. Log: real_test/plan_runs/formats.md
2. TABLES    table_post.py (run at end of doc_extract.run): multipage tables joined (continued header removed, one item, caption = key), nested tables, duplicate removal, footnote linking (markers -> notes), merged-row/column checks. Score: cell exactness on gold sets. Log: plan_runs/tables.md
3. TEXT      formatting kept in values (bold/italic/lists/paragraphs), headings without numbering (bold/size), headers/footers by template (changing tokens), watermarks/signs/stamps (synthetic + real), two-column reading order. Log: plan_runs/text.md
4. LAYOUT    layout_check.py: compare detector (TATR detection + tfl-v2 structure), rule grid and drawn rules; find disagreements (two cells in one box, one cell in two), arbitrate with PDF text positions, confidence per table; test second layout model on CPU (granite-docling / other) if it adds signal. Log: plan_runs/layout.md
5. FIGURES + INTEGRATION (lead): figure types (chart, image, table-in-figure -> table route), accuracy harness over all gold sets, final report.

## Gates
Table value lines >= 99% on every real gold set; heading/caption recall >= 97%; header/footer leftovers 0 on real sets; figure caption match >= 95%; office files: tables >= 99% against their source data.

## Added 2026-12-15 (user, mid-run)
A. TEST SET must include clinical research and regulatory documents: protocols, SAPs, ICFs, CSRs, TFL outputs, FDA labels and reviews (digital), EMA EPAR/SmPC, ICH guidelines, CTD modules, journal papers (open access, incl. two-column), investigator brochures, plus office versions. Thread CORPUS collects clean public files and reports failures per family. Corpus folder: real_test/corpus/ (one subfolder per family, files + notes.md with source URL).
B. EVERYTHING MODULAR (important). Rules for all threads:
   - one module = one job, a pure function with plain dict/list input and output (no hidden globals, no cross-imports between stage modules; they talk only through the item/line dicts);
   - doc_extract.py only wires stages in order: pages -> lines -> running removal -> tables -> figures -> text -> post-processing; each stage can be switched off (--no-tables style flags) and replaced;
   - every module has a docstring with input/output shape, a small self-test (python module.py --selftest) and its own tests in real_test/plan_runs/;
   - settings (thresholds) live at the top of the module or in one config dict, not scattered.
   Lead will refactor doc_extract.py into a stage pipeline (pipeline.py) after the threads finish; until then new logic goes into the modules named in the work packages.
