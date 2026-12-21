"""Scan route vs digital route on the same pages: python scan_compare.py scan.json digital.json first_page last_page"""
import sys, json, re, collections, difflib
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
lo, hi = int(sys.argv[3]), int(sys.argv[4])
off = lo - 1                                     # scan page n = digital page n + lo - 1
nz = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
tk = lambda s: re.findall(r"[A-Za-z0-9]+", s or "")
D = [i for i in b["items"] if lo <= i["page"] <= hi]
S = [dict(i, page=i["page"] + off) for i in a["items"]]
print("removed (scan):", [(r[0][:30] if isinstance(r, (list, tuple)) else r.get("text", "")[:30]) for r in a["removed"]][:8])
print("removed (digital):", [(r[0][:30] if isinstance(r, (list, tuple)) else r.get("text", "")[:30]) for r in b["removed"]][:8])
def ratio(x, y):
    return difflib.SequenceMatcher(None, nz(x), nz(y)).ratio()
# headings
for kind in ("section",):
    ds = [i for i in D if i["type"] == kind and not i.get("continued")]
    ss = [i for i in S if i["type"] == kind and not i.get("continued")]
    m = sum(any(ratio(d["key"], s["key"]) > 0.85 and abs(d["page"] - s["page"]) <= 0 for s in ss) for d in ds)
    print(f"headings: digital {len(ds)}, scan {len(ss)}, digital ones found in scan {m}")
    for d in ds:
        if not any(ratio(d["key"], s["key"]) > 0.85 for s in ss):
            print("   missed:", d["page"], d["key"][:70], "| scan has:", [s["key"][:30] for s in ss if s["page"] == d["page"]][:3])
    for s in ss:
        if not any(ratio(d["key"], s["key"]) > 0.85 for d in ds):
            print("   extra :", s["page"], s["key"][:70])
# section text
dt = collections.Counter(w for i in D if i["type"] == "section" for w in tk(i.get("value")))
st = collections.Counter(w for i in S if i["type"] == "section" for w in tk(i.get("value")))
print(f"text value words: digital {sum(dt.values())}, scan recall {100*sum(min(v, st[k]) for k, v in dt.items())/max(1,sum(dt.values())):.1f}%, extra {sum((st-dt).values())}")
# tables
dtab = [i for i in D if i["type"] == "table"]; stab = [i for i in S if i["type"] == "table"]
print(f"tables: digital {len(dtab)}, scan {len(stab)}")
def toks(t): return collections.Counter(w for r in [t["header"]] + t["rows"] for c in r for w in tk(c))
tot = hit = 0
for d in dtab:
    cand = [s for s in stab if s["page"] == d["page"]]
    best = max(cand, key=lambda s: sum((toks(d) & toks(s)).values()), default=None)
    n = sum(toks(d).values()); h = sum((toks(d) & toks(best)).values()) if best else 0
    tot += n; hit += h
    print(f"   p{d['page']} {d['key'][:40]!r}: tokens {h}/{n}  key match {ratio(d['key'], best['key']) if best else 0:.2f}  rows {len(d['rows'])} vs {len(best['rows']) if best else 0}")
print(f"table tokens recall {100*hit/max(1,tot):.1f}%")
# figures
df = [i for i in D if i["type"] == "figure"]; sf = [i for i in S if i["type"] == "figure"]
print(f"figures: digital {len(df)} (captioned {sum(bool(i['key']) for i in df)}), scan {len(sf)} (captioned {sum(bool(i['key']) for i in sf)})")
for d in df:
    print("   digital", d["page"], d["key"][:40], [round(v) for v in d["bbox"]], "| scan:", [(s["key"][:25], [round(v) for v in (s["bbox"] or [])]) for s in sf if s["page"] == d["page"]])
for s in sf:
    if not any(d["page"] == s["page"] for d in df):
        print("   scan only", s["page"], s["key"][:40], [round(v) for v in (s["bbox"] or [])])
