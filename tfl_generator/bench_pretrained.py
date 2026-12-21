"""Pretrained (untouched) vs fine-tuned Table Transformer on identical inputs.
  python bench_pretrained.py csr.pdf scored.json      (scored.json holds the hand-set key per page)
"""
import json, re, sys

import pymupdf
import torch
from PIL import Image
from transformers import AutoImageProcessor, TableTransformerForObjectDetection

import digital_path as d
import tatr_extract as t
from train_structure import load

device = "cuda" if torch.cuda.is_available() else "cpu"
trained = t.Extractor("../models/tatr-tfl", device)
base = t.Extractor("../models/tatr-tfl", device)          # same preprocessing ...
base.model = TableTransformerForObjectDetection.from_pretrained("../models/tatr-structure").to(device).eval()  # ... other weights
MODES = {"model only": (False, False), "model columns + text-line rows": (True, False),
         "whitespace columns + text-line rows": (True, True)}


def run(ex, mode, img, words):
    ex.line_rows, ex.gap_cols = MODES[mode]
    return ex.grid(img, words)


def data(rows):
    return [r[1:] for r in rows if sum(bool(re.search(r"\d", c)) for c in r[1:]) >= 2]


_, test = load("../tfl_struct")
real = json.load(open(sys.argv[2]))
cache = d.doc_features(sys.argv[1]); d.doc_features = lambda _: cache
doc = pymupdf.open(sys.argv[1])
pages = [(t.page_words(doc[r["page"] - 1], 150, False), data(r["gold"])) for r in real]
tables = [(Image.open(f"../tfl_struct/{r['image']}").convert("RGB"), r["words"], r["grid"][1:]) for r in test]

for mode in MODES:
    for name, ex in (("pretrained", base), ("trained", trained)):
        out = []
        for label, items in (("generated", tables), ("real", [(p[0][1], p[0][2], p[1]) for p in pages])):
            tot, exact = [0, 0, 0], 0
            for img, words, gold in items:
                _, rows = run(ex, mode, img, words)
                c = t.compare(gold, data(rows) if label == "real" else rows)
                tot = [a + b for a, b in zip(tot, c)]
                exact += c[0] == c[1] == c[2]
            out.append(f"{label}: cells {100 * tot[0] / tot[1]:5.1f}% exact {exact}/{len(items)}")
        print(f"{mode:36} {name:10} | " + " | ".join(out), flush=True)
