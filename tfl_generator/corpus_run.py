"""Corpus runner: run doc_extract on every PDF of a folder and measure what needs no hand work.
Input : folder with PDFs (any depth).  Output: <out>/<name>.json (extraction) and <out>/summary.json + summary.md
Metrics per file (each is its own function, metrics_*(pdf, pages, result) -> dict):
  crash/time, items per type, bookmark recall/precision (needs >=5 bookmarks in range), repeated short lines left in the text,
  figure captions (caption lines in the PDF vs figures with a key), table value lines against `pdftotext -layout`, number rows leaked into text.
usage: python corpus_run.py FOLDER [--out DIR] [--pages 40] [--timeout 900] [--only substring]
       python corpus_run.py --selftest"""
import argparse, collections, glob, json, os, re, subprocess, sys, tempfile, time
import pymupdf

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "venv_rocm64", "bin", "python")
alnum = lambda s: re.sub(r"[^a-z0-9]", "", re.sub(r"^\s*(section\s+)?[\dA-Z]{1,2}(\.\d+)*\.?\s+", "", s, count=1).lower())   # '3.2 Attention' == 'Attention'


def match(a, b):
    a, b = alnum(a), alnum(b)
    return len(a) >= 6 and len(b) >= 6 and (a.startswith(b[:40]) or b.startswith(a[:40]))


def run_extract(pdf, out_json, pages, timeout, figdir):
    t0 = time.time()
    cmd = [PY, os.path.join(HERE, "doc_extract.py"), pdf, out_json, "--pages", f"1-{pages}", "--figdir", figdir]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=HERE)
        err = "" if r.returncode == 0 else (r.stderr.strip().splitlines() or ["exit %d" % r.returncode])[-1][:200]
    except subprocess.TimeoutExpired:
        err = f"timeout {timeout}s"
    return dict(seconds=round(time.time() - t0, 1), error=err)


def metrics_basic(pdf, pages, res):
    c = collections.Counter(i["type"] for i in res["items"])
    return dict(sections=c["section"], tables=c["table"], figures=c["figure"], removed=len(res.get("removed", [])))


def metrics_headings(pdf, pages, res):
    doc = pymupdf.open(pdf)
    flat = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
    page_flat = {}
    def on_page(t, p):                       # a real heading bookmark: its text is printed on the target page
        if p < 1 or p > doc.page_count or len(flat(t)) < 4:
            return False
        if p not in page_flat:
            page_flat[p] = flat(doc[p - 1].get_text())
        return flat(t)[:30] in page_flat[p]
    toc = [(l, t, p) for l, t, p in doc.get_toc() if p - 1 < pages and on_page(t, p)]
    keys = [i["key"] for i in res["items"] if i.get("key")]
    heads = [i["key"] for i in res["items"] if i["type"] == "section" and i["key"] and not i.get("continued")]
    out = dict(bookmarks=len(toc), headings=len(heads))
    if len(toc) >= 5:
        out["bm_recall"] = round(100 * sum(any(match(t, k) for k in keys) for _, t, _ in toc) / len(toc), 1)
        out["bm_precision"] = round(100 * sum(any(match(t, h) for _, t, _ in toc) for h in heads) / max(len(heads), 1), 1)
    return out


def metrics_running(pdf, pages, res):
    lines = [l for i in res["items"] if i["type"] == "section" for l in (i.get("value") or "").split("\n\n")]
    norm = lambda s: re.sub(r"\d+", "#", re.sub(r"\s+", " ", s.lower()).strip())
    rep = collections.Counter(norm(l) for l in lines if 3 < len(l) < 80)
    left = [k for k, v in rep.items() if v >= 4]
    return dict(repeated_left=len(left), repeated_examples=left[:3])


def metrics_figures(pdf, pages, res):
    import doc_extract as d
    doc = pymupdf.open(pdf)
    caps = [l["text"] for p in range(min(pages, doc.page_count)) for l in d.page_lines(doc[p]) if d.is_cap(l, "figure")]
    figs = [i for i in res["items"] if i["type"] == "figure"]
    return dict(fig_caption_lines=len(caps), fig_items=len(figs), fig_named=sum(bool(f["key"]) for f in figs),
                fig_unnamed=sum(not f["key"] for f in figs), fig_svg=sum(bool(f.get("svg")) for f in figs))


def metrics_tables(pdf, pages, res):
    recs = collections.defaultdict(list)
    for t in [i for i in res["items"] if i["type"] == "table"]:
        for pr in t.get("page_rows") or [dict(page=t["page"], rows=([t["header"]] if t.get("header") else []) + t["rows"])]:
            recs[pr["page"]] += pr["rows"]
    for p in range(1, pages + 1):            # pages without any table also count: a missed table is a miss
        recs.setdefault(p, [])
    tmp = tempfile.mktemp(suffix=".json")
    json.dump([dict(page=p, rows=r) for p, r in sorted(recs.items())], open(tmp, "w"))
    r = subprocess.run([PY, os.path.join(HERE, "..", "real_test", "score_values.py"), pdf, tmp], capture_output=True, text=True, cwd=HERE)
    line = (r.stdout.strip().splitlines() or [""])[0]
    m = re.search(r"lines with >=2 values: (\d+); found exactly: (\d+) = ([\d.]+)%", line)
    miss = re.search(r"misses per page: (\{.*\})", r.stdout)
    out = dict(value_lines=int(m.group(1)) if m else None, value_found=int(m.group(2)) if m else None,
               value_pct=float(m.group(3)) if m else None, tables_n=sum(i["type"] == "table" for i in res["items"]))
    if miss:
        out["miss_pages"] = miss.group(1)[:120]
    return out


def metrics_leak(pdf, pages, res):
    import doc_extract as d
    lines = [l for i in res["items"] if i["type"] == "section" for l in (i.get("value") or "").split("\n\n")]
    mostly = lambda l: len(l.split()) >= 4 and sum(bool(d.NUMISH.fullmatch(w)) for w in l.split()) >= 0.6 * len(l.split())
    return dict(leak_rows=sum(mostly(l) for l in lines))


METRICS = [metrics_basic, metrics_headings, metrics_running, metrics_figures, metrics_tables, metrics_leak]


def has_text(pdf, n=5):
    doc = pymupdf.open(pdf)
    return sum(len(doc[i].get_text().strip()) > 50 for i in range(min(n, doc.page_count))) >= max(1, min(n, doc.page_count) // 2)


def one(pdf, out, pages, timeout, reuse=False):
    name = os.path.splitext(os.path.basename(pdf))[0]
    doc = pymupdf.open(pdf)
    rec = dict(file=os.path.relpath(pdf), pages_total=doc.page_count, text_layer=has_text(pdf))
    if not rec["text_layer"]:
        rec["error"] = "no text layer (scan): skipped here"
        return rec
    n = min(pages, doc.page_count)
    rj = os.path.join(out, name + ".json")
    if reuse and os.path.exists(rj):
        rec.update(seconds=None, error="")
    else:
        rec.update(run_extract(pdf, rj, n, timeout, os.path.join(out, "figs_" + name)))
    if rec["error"] or not os.path.exists(rj):
        return rec
    res = json.load(open(rj))
    for f in METRICS:
        try:
            rec.update(f(pdf, n, res))
        except Exception as e:
            rec[f.__name__ + "_error"] = repr(e)[:150]
    return rec


def to_md(rows):
    cols = ["file", "pages_total", "seconds", "sections", "tables", "figures", "bm_recall", "bm_precision", "repeated_left",
            "fig_caption_lines", "fig_named", "fig_unnamed", "value_lines", "value_pct", "leak_rows", "error"]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        out.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(out)


def selftest():
    assert match("5.1. Study design", "5.1 Study design") and not match("abc", "abcdef")
    assert match("3.2 Attention", "Attention") and match("1 Introduction", "Introduction")
    print("corpus_run selftest ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", nargs="?"); ap.add_argument("--out"); ap.add_argument("--pages", type=int, default=40)
    ap.add_argument("--timeout", type=int, default=900); ap.add_argument("--only", default=""); ap.add_argument("--selftest", action="store_true"); ap.add_argument("--remetrics", action="store_true", help="reuse existing extraction JSONs, only recompute metrics"); ap.add_argument("--resume", action="store_true", help="skip files already in summary.json")
    a = ap.parse_args()
    if a.selftest:
        selftest(); sys.exit()
    out = a.out or os.path.join(a.folder, "_out"); os.makedirs(out, exist_ok=True)
    sj = os.path.join(out, "summary.json")
    done = {r["file"]: r for r in (json.load(open(sj)) if os.path.exists(sj) and a.resume else [])}
    rows = list(done.values())
    for pdf in sorted(glob.glob(os.path.join(a.folder, "**", "*.pdf"), recursive=True)):
        if "_out" in pdf or a.only not in pdf or os.path.relpath(pdf) in done:
            continue
        r = one(pdf, out, a.pages, a.timeout, a.remetrics); rows.append(r)
        print(json.dumps({k: r[k] for k in r if k in ("file", "seconds", "tables", "value_pct", "bm_recall", "error")}), flush=True)
        json.dump(rows, open(os.path.join(out, "summary.json"), "w"), indent=1)
    open(os.path.join(out, "summary.md"), "w").write(to_md(rows))
