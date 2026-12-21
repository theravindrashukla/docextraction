"""Second vision vote for the column layout: the pretrained Table Transformer structure model (models/tatr-structure), CPU.
python layout_model2.py name first last   -> prints, for each table, the gutters model / model2 / rule and the text verdict"""
import sys, os, tempfile
import tatr_extract as t, doc_extract as d, layout_check as lc
from test_doc import SETS, PUB
name, a, b = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
ex2 = t.Extractor("../models/tatr-structure", "cpu")
ex2.proc.size = {"shortest_edge": 1000, "longest_edge": 1000}     # the pretrained config only names longest_edge (newer transformers refuse that)
rec = []
orig = t.Extractor.grid
def grid(self, img, words, exact=True):
    out = orig(self, img, words, exact)
    if getattr(self, "sources", None) and self is not ex2:
        det = ex2.boxes(img)
        cols2 = t.nms([x for x in det if x[0] == t.COLUMN], 0)
        rec.append((dict(self.sources), [list(c) for c in cols2], words))
    return out
t.Extractor.grid = grid
res = d.run(PUB + SETS[name][0], list(range(a - 1, b)), tempfile.mkdtemp(), figures=False)
for src, c2, words in rec:
    s = dict(src); s["model2_cols"] = c2
    r1, r2 = lc.check({k: v for k, v in src.items() if k != "model2_cols"}, words), lc.check(s, words)
    print(f"cols final {len(src['cols'])} model {len(src['model_cols'])} model2 {len(c2)} | conf {r1['layout_conf']} -> {r2['layout_conf']} | add {[round(x) for x in r1['add_gutters']]} -> {[round(x) for x in r2['add_gutters']]} | conflicts {[(c['kind'][:4], c['x'], c['sources']) for c in r2['layout_conflicts']][:3]}")
