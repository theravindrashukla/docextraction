"""Text-only run (no tables, no figures) over corpus PDFs: removed running lines, leftovers, headings, column pages.
python text_corpus.py file.pdf [pages]   or   python text_corpus.py family   (all pdfs in real_test/corpus/family)"""
import sys, os, re, glob, collections, json
import pymupdf
import doc_extract as d
import columns

C = "../real_test/corpus"


def one(pdf, n=30):
    doc = pymupdf.open(pdf)
    pages = list(range(min(n, doc.page_count)))
    colp = sum(bool(columns.gutters(d._page_lines(doc[p]), doc[p].rect.width)) for p in pages)
    res = d.run(pdf, pages, "/tmp/claude-1000/s/913613800340/scratchpad/corp", tables=False, figures=False)
    secs = [i for i in res["items"] if i["type"] == "section"]
    keys = [s["key"] for s in secs if s["key"]]
    allt = "\n".join((s.get("value") or "") for s in secs)
    lines = [re.sub(r"\d+", "#", l.strip().lower()) for l in allt.split("\n") if 4 <= len(l.strip()) < 70]
    rep = [(k, v) for k, v in collections.Counter(lines).most_common(6) if v >= max(4, len(pages) // 3)]
    long_keys = [k for k in keys if len(k) > 110]
    print(f"== {os.path.basename(pdf)}: {len(pages)}/{doc.page_count} pages, column pages {colp}, sections {len(secs)}, headings {len(keys)}, long keys {len(long_keys)}")
    print("   removed:", [(r["text"][:28], r["reason"].split(":")[-1], r["pages"]) for r in res["removed"]][:5])
    print("   leftover repeated lines:", rep)
    print("   headings:", [k[:40] for k in keys[:10]])


if __name__ == "__main__":
    a = sys.argv[1]
    if a.endswith(".pdf"):
        one(a, int(sys.argv[2]) if len(sys.argv) > 2 else 30)
    else:
        for f in sorted(glob.glob(f"{C}/{a}/*.pdf")):
            try:
                one(f)
            except Exception as e:
                print("== FAIL", f, repr(e)[:120])
