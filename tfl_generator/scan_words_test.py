"""Word recall of the OCR text layer against the real text layer: python scan_words_test.py ocr.pdf digital.pdf first_page_digital(0-based)"""
import sys, re, collections, pymupdf
a, b, off = pymupdf.open(sys.argv[1]), pymupdf.open(sys.argv[2]), int(sys.argv[3])
tot = hit = ex = 0
for i in range(a.page_count):
    tk = lambda d: collections.Counter(re.findall(r"[A-Za-z0-9]+", d.get_text()))
    g, o = tk(b[off + i]), tk(a[i])
    tot += sum(g.values()); hit += sum(min(v, o[k]) for k, v in g.items()); ex += sum((o - g).values())
print(f"words in real text {tot}; read exactly {hit} = {100*hit/tot:.1f}%; extra/wrong words {ex}")
