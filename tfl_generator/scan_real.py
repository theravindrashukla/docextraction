"""Run scan mode on a real scan and compare words with the scan's own hidden text layer. python scan_real.py file.pdf first last out.json"""
import sys, json, re, collections, pymupdf
import doc_extract as d
pdf, lo, hi, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
res = d.run(pdf, list(range(lo - 1, hi)), out.replace(".json", "_figs"), scan=True, log=lambda m: print(m, flush=True))
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
src = pymupdf.open(pdf)
tk = lambda s: collections.Counter(re.findall(r"[A-Za-z0-9]+", s))
ref = collections.Counter()
for p in range(lo - 1, hi):
    ref += tk(src[p].get_text())
got = collections.Counter()
for it in res["items"]:
    if it["type"] == "section":
        got += tk((it["key"] or "") + " " + (it.get("value") or ""))
    elif it["type"] == "table":
        got += tk(it["key"] + " " + " ".join(c for r in [it["header"]] + it["rows"] for c in r) + " " + " ".join(it.get("notes", [])))
    else:
        got += tk(it["key"] + " " + " ".join(it.get("words", [])))
hit = sum(min(v, got[k]) for k, v in ref.items())
print(f"words in the scan's own text layer {sum(ref.values())}; found in our output {hit} = {100*hit/sum(ref.values()):.1f}%  (extra {sum((got-ref).values())})")
print(res["stats"], "removed:", [(r["text"][:30], r["pages"]) for r in res["removed"]][:8])

import scan_layer
words = lambda c: [w for w in c.elements() if len(w) >= 4 and w.isalpha()]
rw, gw = [w for w in words(ref) if scan_layer.known(w)], [w for w in words(got)]
gk = [w for w in gw if scan_layer.known(w)]
rc, gc = collections.Counter(w.lower() for w in rw), collections.Counter(w.lower() for w in gw)
print(f"dictionary words (4+ letters) in the scan's own layer: {len(rw)}, found by us: {100*sum(min(v, gc[k]) for k, v in rc.items())/max(1,len(rw)):.1f}%")
print(f"our words (4+ letters): {len(gw)}, of them dictionary words: {100*len(gk)/max(1,len(gw)):.1f}%;  scan's own layer: {100*len([w for w in words(ref) if scan_layer.known(w)])/max(1,len(words(ref))):.1f}%")
