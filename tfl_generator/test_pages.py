"""Batch test on text-layer PDF pages: model grid vs the rules-based digital grid, plus an independent
line check (each predicted row must equal one `pdftotext -layout` line, ignoring spaces).
  python test_pages.py file.pdf first last out.json [skip,pages]
"""
import json, pickle, subprocess, sys, time

import numpy as np
import pymupdf

import digital_path as d
import tatr_extract as t

pdf, first, last, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
skip = {int(x) for x in sys.argv[5].split(",")} if len(sys.argv) > 5 else set()
cache = d.doc_features(pdf)
d.doc_features = lambda _: cache            # otherwise the whole document is re-read for every page
clf = pickle.load(open("digital_model.pkl", "rb"))
ex = t.Extractor("../models/tatr-tfl-v2", "cpu")
doc = pymupdf.open(pdf)
res = []
for n in range(first, last + 1):
    if n in skip:
        continue
    rec = dict(page=n)
    try:
        start = time.time()
        cap, img, words = t.page_words(doc[n - 1], 150, False)
        header, rows = ex.grid(img, words)
        rec.update(caption=cap, header=header, rows=rows, sec=time.time() - start)
        pg = cache[n - 1]
        pred = clf.predict(np.array([i["f"] for i in pg["items"]], float))
        by = {r: [i for i, p in zip(pg["items"], pred) if d.ROLES[p] == r] for r in d.ROLES}
        listing = None if by["caption"] else d.listing_roles(pg["items"], pg["W"])
        by = listing or by
        tbl = d.reconstruct_table(by["table"], pg["rules"], listing=bool(listing))
        gold = [r for r in t.md_rows(d.table_to_md(tbl)) if any(r)]
        right, ng, np_ = t.compare(gold, rows)
        rec.update(ref_rows=gold, right=right, ref_cells=ng, pred_cells=np_)
        txt = subprocess.run(["pdftotext", "-layout", "-f", str(n), "-l", str(n), pdf, "-"],
                             capture_output=True, text=True, check=True).stdout
        lines = {t.key(l) for l in txt.splitlines() if l.strip()}
        rec["rows_in_text"] = sum(t.key("".join(r)) in lines for r in rows)
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"
    res.append(rec)
    print(n, rec.get("error") or f"{rec['right']}/{rec['ref_cells']} pred={rec['pred_cells']} "
          f"lines={rec['rows_in_text']}/{len(rec['rows'])}", flush=True)
json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)

ok = [r for r in res if "error" not in r]
right, ng, np_ = (sum(r[k] for r in ok) for k in ("right", "ref_cells", "pred_cells"))
print(f"pages={len(res)} failed={len(res) - len(ok)} agree_recall={right / ng:.4f} agree_precision={right / np_:.4f} "
      f"pages_identical={sum(r['right'] == r['ref_cells'] == r['pred_cells'] for r in ok)} "
      f"rows_matching_a_text_line={sum(r['rows_in_text'] for r in ok)}/{sum(len(r['rows']) for r in ok)} "
      f"sec/page={np.mean([r['sec'] for r in ok]):.2f}")
