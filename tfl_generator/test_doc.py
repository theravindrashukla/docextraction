"""Checks for doc_extract.py on the public report PDFs (run from tfl_generator).
  python test_doc.py [name ...]      names: 213172 201097 cdisc sas10014 sam40008 205021"""
import json, re, subprocess, sys, tempfile, os, collections
import pymupdf
import doc_extract as d

PUB = "../real_test/public/"
SETS = {"213172": ("gsk_213172_csr.pdf", range(38, 90)), "201097": ("gsk_201097_csr.pdf", range(28, 80)),
        "cdisc": ("cdisc_pilot_csr.pdf", range(40, 80)), "sas10014": ("gsk_sas10014_csr.pdf", range(30, 80)),
        "sam40008": ("gsk_sam40008_csr.pdf", range(30, 80)), "205021": ("gsk_205021_csr.pdf", range(30, 80))}
alnum = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())


def match(a, b):
    a, b = alnum(a), alnum(b)
    return len(a) >= 6 and len(b) >= 6 and (a.startswith(b[:40]) or b.startswith(a[:40]))


def one(name):
    pdf, rng = SETS[name]
    pages = [p - 1 for p in rng]
    fig = tempfile.mkdtemp(prefix=f"figs_{name}_")
    res = d.run(PUB + pdf, pages, fig)
    doc = pymupdf.open(PUB + pdf)
    items = res["items"]
    print(f"\n===== {name}: {len(pages)} pages, stats {res['stats']}")
    # 1 running headers / footers / stamps
    print("removed (text, reason, pages):")
    for r in res["removed"][:8]:
        print(f"   {r['text'][:60]!r:64} {r['reason']:26} {r['pages']}")
    bad = [r for r in res["removed"] if d.CAPTION_ANY.match(r["text"]) or d.FIGURE_ANY.match(r["text"])]
    print(f"  removed lines that look like captions (should be 0): {len(bad)}")
    texts = " ".join(i["value"] for i in items if i["type"] == "section")
    lines = [l for i in items if i["type"] == "section" for l in i["value"].split("\n\n")]
    rep = collections.Counter(d.norm(l) for l in lines if len(l) > 3)
    leftovers = [k for k, v in rep.items() if v >= 4 and len(k) < 80]
    print(f"  short text lines still repeated 4+ times in the text (running header/footer left behind): {len(leftovers)} {leftovers[:3]}")
    # 2 headings against the PDF bookmarks
    toc = [(lvl, t, pg) for lvl, t, pg in doc.get_toc() if pg - 1 in set(pages)]
    keys = [i["key"] for i in items if i.get("key")]
    heads = [i["key"] for i in items if i["type"] == "section" and i["key"] and not i.get("continued")]
    if len(toc) >= 5:
        rec = sum(any(match(t, k) for k in keys) for _, t, _ in toc) / len(toc)
        prec = sum(any(match(t, h) for _, t, _ in toc) for h in heads) / max(len(heads), 1)
        print(f"  bookmarks in range {len(toc)}: found as heading/caption {100 * rec:.1f}%; headings that are bookmarks {100 * prec:.1f}% of {len(heads)}")
    else:
        print(f"  (no usable bookmarks: {len(toc)}) headings found: {len(heads)}; first: {heads[:4]}")
    # 3 figures
    caps = [l for p in pages for l in d.page_lines(doc[p]) if d.is_cap(l, "figure")]
    figs = [i for i in items if i["type"] == "figure"]
    withimg = [f for f in figs if f.get("image")]
    named = [f for f in figs if f["key"]]
    print(f"  figure caption lines in PDF {len(caps)}; figure items {len(figs)} (with image {len(withimg)}, with caption {len(named)}); "
          f"caption-only {len([f for f in figs if not f.get('image')])}; unnamed graphics {len([f for f in withimg if not f['key']])}")
    # 4 text that is really table rows
    mostly = lambda l: len(l.split()) >= 4 and sum(bool(d.NUMISH.fullmatch(w)) for w in l.split()) >= 0.6 * len(l.split())
    leak = [l for l in lines if mostly(l)]
    print(f"  text lines that are number rows (table leaked into text): {len(leak)}")
    # 5 table cells (same value-line check as before)
    recs = collections.defaultdict(list)
    for t in [i for i in items if i["type"] == "table"]:
        for pr in t.get("page_rows") or [dict(page=t["page"], rows=([t["header"]] if t["header"] else []) + t["rows"])]:
            recs[pr["page"]] += pr["rows"]
    out = tempfile.mktemp(suffix=".json")
    json.dump([dict(page=p, rows=r) for p, r in recs.items()], open(out, "w"))
    r = subprocess.run(["../venv_rocm64/bin/python", "../real_test/score_values.py", PUB + pdf, out], capture_output=True, text=True)
    print("  tables:", r.stdout.strip().splitlines()[0] if r.stdout else r.stderr[-200:], "|", len([i for i in items if i["type"] == "table"]), "tables")
    json.dump(res, open(f"../real_test/doc_{name}.json", "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    for n in (sys.argv[1:] or SETS):
        one(n)
