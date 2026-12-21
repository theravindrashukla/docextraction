# Architecture

`api.extract()` → `_core/doc_extract.run()` wires the stages. Each stage is its own module with one job.

```
input ──convert_input (Office→PDF, kind detection)
      ──scan_layer (only scan: OCR text layer, words, per-page route)
pages ──running      repeated header/footer/page numbers  → removed[]
      ──junk         diagonal/light/picture watermark, signature, stamp, barcode
      ──leftovers    dotted contents lines, (continued)/link stamps
      ──despace/numlabel/columns   letter-spaced text, split numbers, two-column order
      ──tatr_extract + gap_model + digital_path   find tables, cell structure (vision = layout only), text from the PDF words
      ──layout_check second opinion on column layout (rules vs vision)
      ──find_figures + figure_vector + figure_text   figure box, SVG, axis/legend text
      ──build_text   headings (size, bold, caps, numbering 1.2.3 / A.3.1) → sections
post  ──table_post   join multipage tables, orphan captions, footnotes with cell links, duplicates, list-like false tables, axis false tables
      ──office_post  slide titles / sheet names as keys
```
Guidelines: a module never imports `doc_extract`; `doc_extract.py` only wires; thresholds live in `table_post.CONFIG` (and constants at the top of each module).
## pipeline.py (stage list)
`_core/pipeline.py` holds a `Job` (state) and one small function per stage, run in order from `pipeline.STAGES`:

`open_source → ocr_layer (scan only) → read_lines → mark_running → analyse_pages → assemble → post → result`

`doc_extract.run()` only calls `pipeline.run()`; the page-level helpers stay in `doc_extract.py`.
Add your own stage without editing the core:
```python
from docextract._core import pipeline
def my_stage(job):                      # job.items = sections/tables/figures, job.stats, job.doc (pymupdf)
    job.items = [i for i in job.items if i["type"] != "figure" or i.get("has_caption")]
pipeline.STAGES.insert(pipeline.STAGES.index(pipeline.result), my_stage)
```
Checked: the refactor gives identical output (SAS10014 p60-70 byte-equal items; six-report scores unchanged).
