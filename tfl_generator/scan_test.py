"""Make an image-only copy of pages of a digital report, run the scan route, compare with the digital route.
python scan_test.py name first last   (name: 213172 201097 cdisc sas10014 sam40008 205021; pages are 1-based)"""
import sys, os, json, pymupdf
import doc_extract as d
name, lo, hi = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
pdf = {"213172": "gsk_213172_csr.pdf", "201097": "gsk_201097_csr.pdf", "cdisc": "cdisc_pilot_csr.pdf", "sas10014": "gsk_sas10014_csr.pdf",
       "sam40008": "gsk_sam40008_csr.pdf", "205021": "gsk_205021_csr.pdf"}[name]
S = "../real_test/scan_doc"
src = pymupdf.open("../real_test/public/" + pdf); out = pymupdf.open()
for p in range(lo - 1, hi):
    pg = src[p]
    pix = pg.get_pixmap(dpi=200)                              # a plain picture: no text layer, no drawings
    n = out.new_page(width=pg.rect.width, height=pg.rect.height)
    n.insert_image(n.rect, stream=pix.tobytes("png"))
img = f"{S}/img_{name}_{lo}_{hi}.pdf"; out.save(img)
dg = f"../real_test/doc_{name}.json"
res = d.run(img, None, f"{S}/figs_{name}", scan=True, log=lambda m: print(m, flush=True))
json.dump(res, open(f"{S}/img_{name}_{lo}_{hi}.json", "w"), indent=1, ensure_ascii=False)
print(res["stats"])
