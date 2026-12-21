"""List the table value lines that were not found, per page. usage: python corpus_misses.py file.pdf extraction.json [maxlines]
(module: reuses the line rules of ../real_test/score_values.py; read-only)"""
import json, re, subprocess, sys, collections
sys.path.insert(0, ".")
import tatr_extract as t
V = r"(?:-?\d[\d,]*\.?\d*(?:\s*\(\s*-?[\d.]+\s*%?\s*\))?|\(\s*-?[\d.]+\s*,\s*-?[\d.]+\s*\)|NA|ND|NC|NE)"
vre = re.compile(rf"^{V}$")


def misses(pdf, res):
    recs = collections.defaultdict(list)
    for tb in [i for i in res["items"] if i["type"] == "table"]:
        for pr in tb.get("page_rows") or [dict(page=tb["page"], rows=([tb["header"]] if tb.get("header") else []) + tb["rows"])]:
            recs[pr["page"]] += pr["rows"]
    out = []
    for n, rows in recs.items():
        pset = {tuple(t.key(c) for c in r if vre.match(c.strip())) for r in rows}
        txt = subprocess.run(["pdftotext", "-layout", "-f", str(n), "-l", str(n), pdf, "-"], capture_output=True, text=True).stdout
        for l in txt.splitlines():
            cs = [c for c in re.split(r"\s{2,}", l.strip()) if c]
            vals = []
            for c in reversed(cs):
                if vre.match(c): vals.append(c)
                else: break
            vals = tuple(t.key(c) for c in reversed(vals))
            if len(vals) >= 2 and not any(len(q) >= len(vals) and q[-len(vals):] == vals for q in pset):
                out.append((n, l.strip()[:110]))
    return out


if __name__ == "__main__":
    for n, l in misses(sys.argv[1], json.load(open(sys.argv[2])))[: int(sys.argv[3]) if len(sys.argv) > 3 else 25]:
        print(n, "|", l)
