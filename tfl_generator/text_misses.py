"""Lists PDF bookmarks that doc_extract did not find as a key, with the page lines that look like them.
python text_misses.py 205021     (names as in test_doc.SETS)"""
import sys, re, json, tempfile, pymupdf
import doc_extract as d
from test_doc import SETS, PUB, match, alnum

name = sys.argv[1]
pdf, rng = SETS[name]
pages = [p - 1 for p in rng]
res = d.run(PUB + pdf, pages, tempfile.mkdtemp(prefix="m_"))
doc = pymupdf.open(PUB + pdf)
keys = [i["key"] for i in res["items"] if i.get("key")]
toc = [(l, t, pg) for l, t, pg in doc.get_toc() if pg - 1 in set(pages)]
miss = [(l, t, pg) for l, t, pg in toc if not any(match(t, k) for k in keys)]
print(name, "bookmarks", len(toc), "missed", len(miss))
for l, t, pg in miss:
    key = alnum(t)[:12]
    near = [x for x in d._page_lines(doc[pg - 1]) if key and alnum(x["text"]).startswith(key[:8])]
    info = [(round(x["size"], 1), x["bold"], round(x["bbox"][0]), x["text"][:50]) for x in near[:2]]
    print(f"  L{l} p{pg} {t[:70]!r} -> {info}")
json.dump([i for i in res["items"]], open(f"/tmp/claude-1000/s/913613800340/scratchpad/items_{name}.json", "w"), default=str)
