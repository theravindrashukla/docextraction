"""python layout_eval.py name [name...]: run the table extraction on the test slice, list per page the layout conflicts and the
wrong value lines (score_values.py), so conflicts can be compared with real errors. Writes ../real_test/plan_runs/eval_<name>.json"""
import sys, json, re, subprocess, tempfile, collections, ast
import doc_extract as d
from test_doc import SETS, PUB


def evaluate(name, tag="", quiet=False):
    import pickle, layout_check
    rec = []
    real = layout_check.annotate

    def wrap(sources, words, drawn_xs=None, cfg=None):          # keep the inputs, so the check can be tuned offline
        out = real(sources, words, drawn_xs, cfg)
        rec.append(dict(sources={k: v for k, v in (sources or {}).items() if k in ("model_cols", "rule_cols", "cols")}, words=words, drawn_xs=drawn_xs))
        out["layout_id"] = len(rec) - 1
        return out
    layout_check.annotate = wrap
    pdf, rng = SETS[name]
    pages = [p - 1 for p in rng]
    import os
    if os.environ.get("LAYOUT_PAGES"):                       # e.g. 74-80
        a, _, b = os.environ["LAYOUT_PAGES"].partition("-")
        pages = list(range(int(a) - 1, int(b or a)))
    res = d.run(PUB + pdf, pages, tempfile.mkdtemp(), figures=False)
    layout_check.annotate = real
    pickle.dump(rec, open(f"../real_test/plan_runs/layin_{name}{tag}.pkl", "wb"))
    tabs = [i for i in res["items"] if i["type"] == "table"]
    recs = collections.defaultdict(list)
    for t in tabs:                                   # a table joined over several pages keeps its rows per page in page_rows
        for pr in t.get("page_rows") or [dict(page=t["page"], rows=([t["header"]] if t["header"] else []) + t["rows"])]:
            recs[pr["page"]] += pr["rows"]
    out = tempfile.mktemp(suffix=".json")
    json.dump([dict(page=p, rows=r) for p, r in recs.items()], open(out, "w"))
    r = subprocess.run(["../venv_rocm64/bin/python", "../real_test/score_values.py", PUB + pdf, out], capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    miss = ast.literal_eval(lines[1].split("misses per page:")[1].strip()) if len(lines) > 1 else {}
    summary = lines[0] if lines else r.stderr[-200:]
    byp = collections.defaultdict(list)
    for t in tabs:
        byp[t["page"]].append(t)
    flagged_pages = {p for p, ts in byp.items() if any(c for t in ts for c in t.get("layout_conflicts") or [])}
    wrong = set(miss)
    if not quiet:
        print(f"== {name} {tag}: {summary}")
        print(f"   pages with conflicts {len(flagged_pages)} / {len(byp)}; pages with errors {len(wrong)}; both {len(flagged_pages & wrong)}")
        for p in sorted(wrong | flagged_pages):
            ts = byp.get(p, [])
            cf = [(c["kind"], c.get("x"), c.get("sources")) for t in ts for c in t.get("layout_conflicts") or []]
            print(f"   p{p}: misses {miss.get(p, 0)}  conf {[t.get('layout_conf') for t in ts]}  conflicts {cf[:4]}")
    json.dump(dict(summary=summary, miss=miss, items=res["items"]), open(f"../real_test/plan_runs/eval_{name}{tag}.json", "w"), ensure_ascii=False)
    return summary, miss


if __name__ == "__main__":
    for n in sys.argv[1:]:
        evaluate(n)
