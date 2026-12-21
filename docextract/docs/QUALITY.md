# Measured quality (development folder, 6 real clinical reports, 40-52 pages each)

| report | tables found exactly (value lines) | headings (bookmarks) |
|---|---|---|
| 213172 | 99.6 % | 19 found |
| 201097 | 100 % | 98.9 % |
| cdisc | 100 % | 100 % |
| sas10014 | 100 % (12 figures, all captioned) | 100 % |
| sam40008 | 96.7 % (1 reference artefact) | 96.8 % |
| 205021 | 100 % | 94.0 % (misses are not heading faults) |

Office files: DOCX tables 71/71, PPTX 6/6, XLSX 66/66.
Scan route: tables 99–100 % on scan copies; a table over several scan pages is joined when only a `Population:` subtitle lies between.
Corpus (45 clinical/regulatory PDFs): see `real_test/plan_runs/corpus.md`.

Known limits: image-only pages inside a digital PDF (EPAR, some SAPs), very poor old scans, carton-label images (no text), bookmark scores on files whose bookmarks are not headings (FDA statistical reviews).
Figures: axis/legend text is rule based and only for vector figures with a text layer; pictures give no ticks.
