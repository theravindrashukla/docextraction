import sys, pymupdf, tatr_extract as t
src, n = sys.argv[1], int(sys.argv[2]); doc = pymupdf.open(src)
pix = doc[n-1].get_pixmap(dpi=200); one = pymupdf.open(); pg = one.new_page(width=doc[n-1].rect.width, height=doc[n-1].rect.height); pg.insert_image(pg.rect, pixmap=pix)
ex = t.Extractor("../models/tatr-tfl-v2", "cpu")
for cap, crop, words in t.page_tables(one[0], 200, True):
    print("CROP", crop.size, "words", len(words))
    ws = sorted(words, key=lambda w: (round(w[2]/12), w[1]))
    for w in ws[:60]: print([w[0]] + [round(v) for v in w[1:]])
    heads = None
    h, r = ex.grid(crop, words); print(h); [print(x) for x in r[:6]]
