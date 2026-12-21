"""Like test_pages.py but table areas come from the detector; every detected table is extracted.
  python test_detect.py file.pdf p1,p2,... out.json"""
import json, sys, pymupdf
from PIL import Image
import digital_path as d, tatr_extract as t
pdf, pages, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
cache = d.doc_features(pdf); d.doc_features = lambda _: cache
ex = t.Extractor("../models/tatr-tfl-v2", "cpu"); doc = pymupdf.open(pdf); res = []
for n in pages:
    rows = []; tabs = t.page_tables(doc[n-1], 150, False)
    for _, crop, words in tabs:
        h, r = ex.grid(crop, words); rows += ([h] if h else []) + r
    boxes = tabs
    res.append(dict(page=n, tables=len(boxes), rows=rows)); print(n, len(boxes), len(rows), flush=True)
json.dump(res, open(out, "w"), ensure_ascii=False)
