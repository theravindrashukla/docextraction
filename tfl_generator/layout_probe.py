"""Exploration: run the table extraction of doc_extract on a report slice, record what each layout source said for every table,
and which pages have wrong value lines. python layout_probe.py name [first last]  -> ../real_test/plan_runs/probe_<name>.json"""
import sys, json, re, subprocess, tempfile, collections
import pymupdf
import doc_extract as d, tatr_extract as t
from test_doc import SETS, PUB

name = sys.argv[1]
pdf, rng = SETS[name]
pages = [p - 1 for p in rng]
if len(sys.argv) > 3:
    pages = list(range(int(sys.argv[2]) - 1, int(sys.argv[3])))
rec = []
orig = t.Extractor.grid
def grid(self, img, words, exact=True):
    out = orig(self, img, words, exact)
    rec.append(dict(img=img, src=dict(self.sources) if hasattr(self, "sources") else None, header=out[0], rows=out[1], amb=list(self.ambiguous)))
    return out
t.Extractor.grid = grid
res = d.run(PUB + pdf, pages, tempfile.mkdtemp(), figures=False)
tabs = [i for i in res["items"] if i["type"] == "table"]
print(name, len(tabs), "tables;", len(rec), "grid calls")
json.dump(dict(items=res["items"]), open(f"../real_test/plan_runs/probe_{name}_items.json", "w"))
