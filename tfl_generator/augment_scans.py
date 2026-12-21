#!/usr/bin/env python
"""Turn ~20% of documents into 'scanned-looking' page images (skew, blur, noise, shadows, JPEG, gray paper).
Writes images_scan/<name>.jpg and dataset_pages.jsonl is rewritten with image paths + "scanned": bool.
Boxes in layout/*.json are NOT valid for scanned images after skew; use skew=0 for detection training.
usage: python augment_scans.py --data ../tfl_data --frac 0.2 --seed 1"""
import argparse, json, os, random
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance

def degrade(im, rng):
    im = im.convert("L")
    w, h = im.size
    im = im.rotate(rng.uniform(-1.8, 1.8), resample=Image.BICUBIC, expand=False, fillcolor=255)
    if rng.random() < .6:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(.4, 1.1)))
    im = ImageEnhance.Contrast(im).enhance(rng.uniform(.7, 1.1))
    a = np.asarray(im, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w]                      # uneven illumination / shadow
    ang = rng.uniform(0, 6.28)
    grad = (np.cos(ang) * xx / w + np.sin(ang) * yy / h)
    a = a * (1 - rng.uniform(0, .18) * (grad - grad.min()) / (np.ptp(grad) + 1e-6))
    a = a * rng.uniform(.9, 1.0) + np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, rng.uniform(3, 12), a.shape)
    nr = np.random.default_rng(rng.randint(0, 1 << 30))
    spk = nr.random(a.shape) < rng.uniform(0, .002)   # speckles
    a[spk] = 0
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../tfl_data"); ap.add_argument("--frac", type=float, default=.2); ap.add_argument("--seed", type=int, default=1)
a = ap.parse_args()
os.makedirs(os.path.join(a.data, "images_scan"), exist_ok=True)
rows = [json.loads(l) for l in open(os.path.join(a.data, "dataset_pages.jsonl"), encoding="utf-8")]
docs = sorted({r["doc"] for r in rows}); rr = random.Random(a.seed)
scan = set(rr.sample(docs, int(len(docs) * a.frac)))
for r in rows:
    r["scanned"] = r["doc"] in scan
    if r["scanned"] and r["image"]:
        rng = random.Random(r["id"])
        out = os.path.join("images_scan", r["id"] + ".jpg")
        degrade(Image.open(os.path.join(a.data, r["image"])), rng).save(os.path.join(a.data, out), quality=rng.randint(35, 80))
        r["image"] = out.replace("\\", "/")
with open(os.path.join(a.data, "dataset_pages.jsonl"), "w", encoding="utf-8") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(scan), "of", len(docs), "docs converted to scan-style;", sum(r["scanned"] for r in rows), "pages")
