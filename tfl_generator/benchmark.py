"""Accuracy and speed of pretrained vs fine-tuned Table Transformer, alone and inside the hybrid method.
Fully offline.   python benchmark.py [--device cuda]

generated sets: 500 held-out tables each, cells in the right row and column.
real sets: hand-set column keys in ../real_test/gold_*.json, value cells of rows with at least two numbers.
"""
import argparse, json, os, re, time

import pymupdf
import torch
from PIL import Image
from transformers import AutoImageProcessor

import digital_path as d
import tatr_extract as t
from train_structure import load

REAL = {"cdisc (104 pages)": ("cdisc_pilot_csr.pdf", "gold_cdisc.json"),
        "gsk sas (12 pages)": ("gsk_sam40008_csr.pdf", "gold_sam40008.json"),
        "gsk frozen (12 pages)": ("gsk_sam40008_csr.pdf", "gold_sam40008_blind.json")}


class Pretrained(t.Extractor):
    """Microsoft weights with their own preprocessing (longest side 800), no padding canvas."""

    def boxes(self, img, thr=0.5):
        px = self.proc(images=img, size={"shortest_edge": 800, "longest_edge": 800}, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self.model(**px)
        r = self.proc.post_process_object_detection(out, threshold=thr, target_sizes=[(img.height, img.width)])[0]
        return [(int(c), float(s), [float(v) for v in b]) for s, c, b in zip(r["scores"], r["labels"], r["boxes"])]


def data(rows):
    return [r[1:] for r in rows if sum(bool(re.search(r"\d", c)) for c in r[1:]) >= 2]


def score(ex, items, real):
    tot, exact, flags, secs = [0, 0, 0], 0, [], 0
    for img, words, gold, scan in items:
        start = time.time()
        _, rows = ex.grid(img, words)
        secs += time.time() - start
        g = gold
        if real:                  # an empty first column (no row names on the page) is dropped from key and output
            drop = lambda m: [r[1:] for r in m] if m and all(not r[0] for r in m) else m
            g, rows = data(drop(gold)), data(drop(rows))
        c = t.compare(g, rows)
        tot = [a + b for a, b in zip(tot, c)]
        ok = c[0] == c[1] == c[2]
        exact += ok
        flags.append((ex.review, ok))
    return 100 * tot[0] / tot[1], exact, len(items), flags, secs / len(items)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    sets = {}
    for name, folder in (("generated, no lines", "../tfl_struct"), ("generated, mixed styles", "../tfl_struct_v2")):
        sets[name] = ([(Image.open(f"{folder}/{r['image']}").convert("RGB"), r["words"], r["grid"][1:], r["scanned"])
                       for r in load(folder)[1]], False)
    whole = d.doc_features
    for name, (pdf, gold) in REAL.items():
        path = f"../real_test/public/{pdf}"
        cache = whole(path)
        d.doc_features = lambda _: cache
        doc = pymupdf.open(path)
        items = []
        for g in json.load(open(f"../real_test/{gold}")):
            _, img, words = t.page_words(doc[g["page"] - 1], 150, False)
            items.append((img, words, g["gold"], False))
        sets[name] = (items, True)

    models = {"pretrained": Pretrained("../models/tatr-structure", a.device)}
    for name, path in (("trained v1", "../models/tatr-tfl"), ("trained v2", "../models/tatr-tfl-v2")):
        if os.path.exists(f"{path}/model.safetensors"):
            models[name] = t.Extractor(path, a.device)
    for method, (lines, gaps) in {"model alone": (False, False), "hybrid": (True, True)}.items():
        for set_name, (items, real) in sets.items():
            for model, ex in models.items():
                ex.line_rows, ex.gap_cols = lines, gaps
                cells, exact, n, flags, sec = score(ex, items, real)
                note = ""
                if gaps:
                    bad = [f for f, ok in flags if not ok]
                    note = f" | review flag: {sum(f for f, _ in flags)} flagged, catches {sum(bad)}/{len(bad)} wrong"
                print(f"{method:12} {set_name:24} {model:11} cells {cells:5.1f}%  exact {exact:3}/{n}  "
                      f"{sec:.2f}s{note}", flush=True)
