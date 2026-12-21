"""MinerU on the same report pages, scored like our own pipeline. Run with the project's venv, offline.

  python mineru_eval.py prepare DIR     write one-page PDFs (as published, and as degraded scans)
  python mineru_eval.py score DIR       score the markdown MinerU wrote next to them (DIR/out/<name>.md)
"""
import json, random, re, sys, time
from html.parser import HTMLParser

import pymupdf
from PIL import Image

import tatr_extract as t

PUB = "../real_test/public"
SETS = {"cdisc": ("cdisc_pilot_csr.pdf", "gold_cdisc.json", 5), "gsk_tuned": ("gsk_sam40008_csr.pdf", "gold_sam40008.json", 1),
        "gsk_frozen": ("gsk_sam40008_csr.pdf", "gold_sam40008_blind.json", 1),
        "sas10014": ("gsk_sas10014_csr.pdf", "gold_sas10014.json", 1)}


def data(rows):
    return [r[1:] for r in rows if sum(bool(re.search(r"\d", c)) for c in r[1:]) >= 2]


def drop_empty_first(m):
    return [r[1:] for r in m] if m and all(not r[0] for r in m) else m


def pages():
    for name, (pdf, gold, step) in SETS.items():
        for g in json.load(open(f"../real_test/{gold}"))[::step]:
            yield name, pdf, g


def prepare(folder):
    import gap_ocr_data as o
    for name, pdf, g in pages():
        src = pymupdf.open(f"{PUB}/{pdf}")
        one = pymupdf.open()
        one.insert_pdf(src, from_page=g["page"] - 1, to_page=g["page"] - 1)
        one.save(f"{folder}/{name}_{g['page']}_text.pdf")
        pix = src[g["page"] - 1].get_pixmap(dpi=200)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        noisy, _ = o.degrade(img, random.Random(g["page"]))
        noisy.save(f"{folder}/{name}_{g['page']}_scan.pdf", resolution=200)
    print("prepared", sum(1 for _ in pages()), "pages, each as text and scan")


class Tables(HTMLParser):
    """Every <table> in the markdown as a grid; the positions a merged cell covers are left empty."""

    def __init__(self):
        super().__init__()
        self.tables, self.cell, self.spans = [], None, (1, 1)

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.tables.append([])
        elif tag == "tr" and self.tables:
            self.tables[-1].append([])
        elif tag in ("td", "th"):
            at = dict(attrs)
            self.cell, self.spans = "", (int(at.get("rowspan") or 1), int(at.get("colspan") or 1))

    def handle_data(self, text):
        if self.cell is not None:
            self.cell += text

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None and self.tables and self.tables[-1]:
            self.tables[-1][-1].append((" ".join(self.cell.split()), *self.spans))
            self.cell = None


def grid(rows):
    """[(text, rowspan, colspan)] per row -> rows of equal width."""
    cells = {}
    for i, row in enumerate(rows):
        j = 0
        for text, down, across in row:
            while (i, j) in cells:
                j += 1
            for a in range(down):
                for b in range(across):
                    cells[i + a, j + b] = text if a == b == 0 else ""
            j += across
    width = max((j for _, j in cells), default=-1) + 1
    return [[cells.get((i, j), "") for j in range(width)] for i in range(len(rows))]


def join_brackets(rows):
    """"4" | "(4%)" in two columns is one cell "4 (4%)": fold columns that hold only bracketed parts."""
    j = 1
    while rows and j < len(rows[0]):
        full = [r[j] for r in rows if r[j] and "N=" not in r[j]]
        if full and sum(c[0] in "([" for c in full) >= 0.8 * len(full):
            rows = [r[:j - 1] + [f"{r[j - 1]} {r[j]}".strip()] + r[j + 1:] for r in rows]
        else:
            j += 1
    return rows


def tables_of(md):
    p = Tables()
    p.feed(md)
    pipe = t.md_rows(md)
    return [grid(x) for x in p.tables] + ([pipe] if pipe else [])


def values(rows):
    """The data rows of one table in a common shape, applied alike to the answer and the prediction: no column
    headings, no columns empty throughout, bracketed parts joined to the cell before them."""
    heading = lambda r: any(re.search(r"N ?= ?\d", c) for c in r)
    rows = [r for r in rows if sum(bool(re.search(r"\d", c)) for c in r) >= 2 and not heading(r)]
    if not rows:
        return []
    keep = [j for j in range(len(rows[0])) if any(r[j] for r in rows)]
    return join_brackets([[r[j] for j in keep] for r in rows])


def judge(gold_grid, tables):
    """compare() on the value cells. Each predicted row keeps only as many cells from the right as the answer has,
    so extra or merged label columns cost nothing."""
    gold = values(data(drop_empty_first(gold_grid)))
    n = max((len(r) for r in gold), default=0)
    rows = [([""] * n + r)[-n:] for table in tables for r in values(table)]
    return t.compare(gold, [r for r in rows if sum(bool(re.search(r"\d", c)) for c in r) >= 2])


def score(folder, out="out"):
    total = {}
    for name, _, g in pages():
        for kind in ("text", "scan"):
            try:
                md = open(f"{folder}/{out}/{name}_{g['page']}_{kind}.md").read()
            except OSError:
                print("missing", name, g["page"], kind)
                continue
            c = judge(g["gold"], tables_of(md))
            s = total.setdefault((name, kind), [0, 0, 0, 0])
            s[0] += c[0]
            s[1] += c[1]
            s[2] += c[0] == c[1] == c[2]
            s[3] += 1
    for (name, kind), s in sorted(total.items()):
        print(f"{name:12} {kind:5} cells {100 * s[0] / max(s[1], 1):5.1f}%  exact {s[2]}/{s[3]}")


def ours(folder, splitter="rules", out=None):
    """Our pipeline on the very same one-page files: <name>_text.pdf by its text layer, <name>_scan.pdf by OCR."""
    import os
    out = out or f"ours_{splitter.replace('.pkl', '')}"
    os.makedirs(f"{folder}/{out}", exist_ok=True)
    ex = t.Extractor("../models/tatr-tfl-v2", "cpu")
    if splitter != "rules":
        ex.splitter = t.gap_model.load(splitter)
    secs, n = 0, 0
    for name, _, g in pages():
        for kind in ("text", "scan"):
            doc = pymupdf.open(f"{folder}/{name}_{g['page']}_{kind}.pdf")
            start, md = time.time(), ""
            try:
                drawn = [] if kind == "scan" else t.ruled_tables(doc[0])
                if drawn:
                    md = "\n\n".join(t.to_md(d["rows"][0], d["rows"][1:]) for d in drawn)
                else:
                    dpi = 200 if kind == "scan" else 150
                    if os.environ.get("DETECTOR"):
                        parts = []
                        for _, img, words in t.page_tables(doc[0], dpi, kind == "scan", hybrid=os.environ["DETECTOR"] != "pure"):
                            header, rows = ex.grid(img, words)
                            parts.append(t.to_md(header, rows))
                        md = "\n\n".join(parts)
                    else:
                        _, img, words = t.page_words(doc[0], dpi, kind == "scan")
                        header, rows = ex.grid(img, words)
                        md = t.to_md(header, rows)
            except Exception as e:
                print("failed", name, g["page"], kind, type(e).__name__, e)
            secs, n = secs + time.time() - start, n + 1
            open(f"{folder}/{out}/{name}_{g['page']}_{kind}.md", "w").write(md)
    print(f"{splitter}: {n} files, {secs / n:.2f} s/page")
    score(folder, out)


if __name__ == "__main__":
    {"prepare": prepare, "score": score, "ours": ours}[sys.argv[1]](*sys.argv[2:])
