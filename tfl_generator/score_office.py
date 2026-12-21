"""Score the extractor on office-made files against the data they were made from.
python score_office.py [file ...]    (default: all in real_test/office_formats/sources.json)"""
import sys, os, json, re, difflib, collections
import doc_extract as d
O = "../real_test/office_formats"
truth = json.load(open(f"{O}/sources.json"))
nz = lambda s: re.sub(r"[^a-z0-9]", "", (s or "").lower())
cellnz = lambda s: " ".join((s or "").split())
sim = lambda a, b: difflib.SequenceMatcher(None, nz(a), nz(b)).ratio()


def rows_of(t):
    return [[cellnz(c) for c in r] for r in ([t["header"]] if t.get("header") else []) + t["rows"]]


def score(name, res, log):
    T = truth[name]
    items = res["items"]
    tabs = [i for i in items if i["type"] == "table"]
    figs = [i for i in items if i["type"] == "figure"]
    secs = [i for i in items if i["type"] == "section"]
    out = {}
    # tables: exact rows (cells compared one by one, empty cells ignored at the end)
    tot = hit = 0
    used = set()
    for tt in T["tables"]:
        want = [[c for c in r if c != ""] if False else r for r in rows_of(tt)]
        pool = [(k, t) for k, t in enumerate(tabs)]
        def tokscore(t):
            got = collections.Counter(c for r in rows_of(t) for c in r if c)
            w = collections.Counter(c for r in want for c in r if c)
            return sum((got & w).values()) + 3 * (sim(t["key"], tt["key"]) > 0.8)
        # a table may be split over pages: take every extracted table with the best key or enough shared cells
        cand = [t for k, t in pool if sim(t["key"], tt["key"]) > 0.8 or tokscore(t) >= 0.5 * sum(1 for r in want for c in r if c)]
        for t in cand:
            used.add(id(t))
        have = [tuple(r) for t in cand for r in rows_of(t)]
        hset = collections.Counter(tuple(c for c in r if c) for r in have)
        miss = []
        for r in want:
            k = tuple(c for c in r if c)
            tot += 1
            if hset[k] > 0:
                hit += 1; hset[k] -= 1
            else:
                miss.append(r)
        log(f"   table {tt['key'][:40]!r}: rows exact {len(want) - len(miss)}/{len(want)}; extracted pieces {len(cand)} ({[len(t['rows']) for t in cand]} rows); key {[t['key'][:30] for t in cand][:2]}")
        for r in miss[:3]:
            log(f"       missing {r}")
    out["table_rows"] = (hit, tot)
    extra = [t for t in tabs if id(t) not in used]
    out["extra_tables"] = len(extra)
    for t in extra:
        log(f"   unexpected table {t['key'][:40]!r} rows {len(t['rows'])}: {t['rows'][:2]}")
    # headings
    hk = [s["key"] for s in secs] + [t["key"] for t in tabs] + [f["key"] for f in figs]
    hh = [h for h in T["headings"] if any(sim(h, k) > 0.85 for k in hk)]
    out["headings"] = (len(hh), len(T["headings"]))
    for h in T["headings"]:
        if h not in hh:
            log(f"   heading not found: {h!r}")
    # figures
    fh = [c for c in T["figures"] if any(sim(c, f["key"]) > 0.8 for f in figs)]
    out["figures"] = (len(fh), len(T["figures"]), len(figs), sum(bool(f.get("svg")) for f in figs))
    # running header/footer left in text
    alltext = " ".join([s["key"] + " " + (s.get("value") or "") for s in secs] + [c for t in tabs for r in [t["header"]] + t["rows"] for c in r])
    left = [r for r in T["running"] if r.lower() in alltext.lower()]
    out["running_left"] = left
    return out


if __name__ == "__main__":
    names = sys.argv[1:] or list(truth)
    for n in names:
        res = d.run(f"{O}/{n}", None, f"{O}/figs_{n}")
        json.dump(res, open(f"{O}/out_{n}.json", "w"), indent=1, ensure_ascii=False)
        print(f"== {n}: {res['source_kind']}, {res['pages_total']} pages, stats {res['stats']}")
        o = score(n, res, print)
        print(f"   RESULT tables rows {o['table_rows'][0]}/{o['table_rows'][1]}, unexpected tables {o['extra_tables']}, headings {o['headings'][0]}/{o['headings'][1]}, "
              f"figures captions {o['figures'][0]}/{o['figures'][1]} (items {o['figures'][2]}, with svg {o['figures'][3]}), running text left {o['running_left']}")
