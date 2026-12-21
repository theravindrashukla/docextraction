"""Re-score saved layout_eval results (eval_<name><tag>.json) with the page_rows rule: python rescore.py name tag"""
import sys, json, subprocess, tempfile, collections
from test_doc import SETS, PUB
name, tag = sys.argv[1], sys.argv[2]
a = json.load(open(f"../real_test/plan_runs/eval_{name}{tag}.json"))
recs = collections.defaultdict(list)
for t in [i for i in a["items"] if i["type"] == "table"]:
    for pr in t.get("page_rows") or [dict(page=t["page"], rows=([t["header"]] if t["header"] else []) + t["rows"])]:
        recs[pr["page"]] += pr["rows"]
out = tempfile.mktemp(suffix=".json"); json.dump([dict(page=p, rows=r) for p, r in recs.items()], open(out, "w"))
r = subprocess.run(["../venv_rocm64/bin/python", "../real_test/score_values.py", PUB + SETS[name][0], out], capture_output=True, text=True)
print(name, tag, r.stdout.strip().replace("\n", " | ")[:200])
