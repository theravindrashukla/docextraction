"""True-scan test: pages are rebuilt as image-only (hidden OCR layer dropped), run through page_tables(ocr=True),
and scored against the document's own hidden text layer (score_values.py).
  python test_true_scan.py src.pdf p1,p2,... out.json"""
import json, sys, time, pymupdf
import tatr_extract as t
src, pages, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], sys.argv[3]
doc = pymupdf.open(src); ex = t.Extractor("../models/tatr-tfl-v2", "cpu"); res = []
for n in pages:
    pix = doc[n-1].get_pixmap(dpi=200)
    one = pymupdf.open(); pg = one.new_page(width=doc[n-1].rect.width, height=doc[n-1].rect.height)
    pg.insert_image(pg.rect, pixmap=pix)
    assert not one[0].get_text().strip()
    start = time.time(); rows = []
    for _, crop, words in t.page_tables(one[0], 200, True):
        h, r = ex.grid(crop, words); rows += ([h] if h else []) + r
    res.append(dict(page=n, rows=rows)); print(n, len(rows), f"{time.time()-start:.1f}s", flush=True)
json.dump(res, open(out, "w"), ensure_ascii=False)
