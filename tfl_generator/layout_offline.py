"""Offline tuning of layout_check on the saved inputs: python layout_offline.py name [name...]
Reads ../real_test/plan_runs/layin_<name>.pkl and eval_<name>.json, runs layout_check.check again, prints conflicts per page next to the real errors."""
import sys, json, pickle, collections
import layout_check as lc

def run(name, cfg=None, show=True):
    rec = pickle.load(open(f"../real_test/plan_runs/layin_{name}.pkl", "rb"))
    ev = json.load(open(f"../real_test/plan_runs/eval_{name}.json"))
    miss = {int(k): v for k, v in ev["miss"].items()}
    byp = collections.defaultdict(list)
    for it in ev["items"]:
        if it["type"] == "table" and it.get("layout_id") is not None:
            r = rec[it["layout_id"]]
            out = lc.check(r["sources"], r["words"], r["drawn_xs"], cfg)
            byp[it["page"]].append((out, it))
    flagged = {p for p, ts in byp.items() if any(o["layout_conflicts"] for o, _ in ts)}
    if show:
        print(f"== {name}: pages {len(byp)}, flagged {len(flagged)}, with errors {len(miss)}, both {len(flagged & set(miss))}")
        for p in sorted(flagged | set(miss)):
            cf = [(c["kind"][:7], c["x"], c["sources"]) for o, _ in byp.get(p, []) for c in o["layout_conflicts"]]
            print(f"   p{p}: misses {miss.get(p, 0)} conf {[o['layout_conf'] for o, _ in byp.get(p, [])]} {cf[:4]}")
    return byp, miss

if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
