"""Hand-written column rules vs the learned splitters, on the real reports (PDF text, and the same pages turned
into degraded scans) and on generated tables. Fully offline.   python eval_gap.py [--device cpu] [--skip-scan]
"""
import argparse, glob, json, os, random, re, time

import pymupdf
from PIL import Image

import digital_path as d
import gap_model
import gap_ocr_data as scan
import tatr_extract as t
from train_structure import load

PUB = "../real_test/public"
REAL = {"cdisc 104": ("cdisc_pilot_csr.pdf", "gold_cdisc.json"),
        "gsk tuned 12": ("gsk_sam40008_csr.pdf", "gold_sam40008.json"),
        "gsk frozen 12": ("gsk_sam40008_csr.pdf", "gold_sam40008_blind.json"),
        "sas10014 6": ("gsk_sas10014_csr.pdf", "gold_sas10014.json")}


def data(rows):
    return [r[1:] for r in rows if sum(bool(re.search(r"\d", c)) for c in r[1:]) >= 2]


def drop_empty_first(m):
    return [r[1:] for r in m] if m and all(not r[0] for r in m) else m


def run(ex, name, tag, method, items, exact_words=True):
    tot, exact, start = [0, 0, 0], 0, time.time()
    per = []
    for img, words, gold in items:
        _, rows = ex.grid(img, words, exact=exact_words)
        if not name.startswith("generated"):
            rows = data(drop_empty_first(rows))
        c = t.compare(gold, rows)
        if os.environ.get("PAGES") and c[0] < c[1] and method == "rules":
            wrong = [(g_, p_) for g_, p_ in zip(gold, rows) if g_ != p_]
            print(f"   item {len(per)} {c[0]}/{c[1]} read {c[2]}", wrong[:2], flush=True)
        per.append(c)
        tot = [x + y for x, y in zip(tot, c)]
        exact += c[0] == c[1] == c[2]
    print(f"{name:20} {tag:10} {method:26} cells {100 * tot[0] / tot[1]:5.1f}%  exact {exact:3}/{len(items)}"
          f"  {(time.time() - start) / len(items):.2f}s", flush=True)


ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--skip-scan", action="store_true")
ap.add_argument("--skip-text", action="store_true")
ap.add_argument("--reader", help="weights of our recogniser; default: the OCR engine's own")
ap.add_argument("--only", help="run only the real report sets whose name contains this")
a = ap.parse_args()
if a.only:
    REAL = {k: v for k, v in REAL.items() if a.only in k}
ex = t.Extractor("../models/tatr-tfl-v2", a.device)
methods = {"rules": None}
for f in sorted(glob.glob("gap_model*.pkl")):
    methods[f[len("gap_"):-len(".pkl")]] = gap_model.load(f)

whole = d.doc_features
digital, scanned = {}, {}
if not a.skip_scan:
    scan.start()
ours = None
if a.reader:
    import rec_infer
    ours = rec_infer.Reader(scan.engine, a.reader)
for name, (pdf, gold) in REAL.items():
    path = f"{PUB}/{pdf}"
    cache = whole(path)
    d.doc_features = lambda _: cache
    doc = pymupdf.open(path)
    key = json.load(open(f"../real_test/{gold}"))
    for reader in ("pymupdf", "pypdfium2"):
        digital.setdefault(name, {})[reader] = []
        for g in key:
            _, img, words = t.page_words(doc[g["page"] - 1], 150, False, reader)
            digital[name][reader].append((img, words, data(drop_empty_first(g["gold"]))))
    if not a.skip_scan:
        found, plain = [], []
        for g in key:
            _, img, _ = t.page_words(doc[g["page"] - 1], 200, False)
            pad = Image.new("RGB", (img.width + 40, img.height + 40), "white")
            pad.paste(img, (20, 20))
            noisy, _ = scan.degrade(pad, random.Random(g["page"]))
            words, skew = scan.ocr_words(ours or scan.engine, noisy)
            flat = noisy.rotate(skew, fillcolor=(255, 255, 255))
            words = [scan.turn_box(w, skew, noisy.width / 2, noisy.height / 2) for w in words]
            gold_rows = data(drop_empty_first(g["gold"]))
            found.append((flat, words, gold_rows))
            result, _ = scan.engine(__import__("numpy").array(noisy))          # earlier OCR path: whole segments
            plain.append((noisy, [[s, min(p[0] for p in b), min(p[1] for p in b), max(p[0] for p in b),
                                   max(p[1] for p in b)] for b, s, _ in result or []], gold_rows))
        scanned[name] = (found, plain)

for name, folder in (("generated plain", "../tfl_struct"), ("generated unruled", "../tfl_struct_v2")):
    digital[name] = {"pymupdf": [(Image.open(f"{folder}/{r['image']}").convert("RGB"), r["words"], r["grid"][1:])
                                 for r in load(folder)[1] if not r["scanned"] and r.get("style", "plain") == "plain"]}

print("== PDF text")
for name, readers in ({} if a.skip_text else digital).items():
    for reader, items in readers.items():
        for method, model in methods.items():
            if "_ocr" in method:
                continue
            ex.splitter = model
            run(ex, name, reader, method, items)
if scanned:
    print("== the same real pages as degraded scans")
    for name, (found, plain) in scanned.items():
        ex.splitter = None
        run(ex, name, "scan", "earlier OCR path", plain, exact_words=False)
        for method, model in methods.items():
            if method == "rules" or "_novision" in method:
                ex.splitter = model
                run(ex, name, "scan", method, found)
