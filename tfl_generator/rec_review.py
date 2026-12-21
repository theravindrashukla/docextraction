"""Two reviews of the recogniser's training crops before any training.

  python rec_review.py checks     review 1: mechanical checks on every crop and label
  python rec_review.py reader     review 2: an independent OCR engine reads a sample; disagreements are shown
  python rec_review.py drop       remove from the training lists what either review rejected
"""
import json, os, random, sys
from collections import Counter
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw

import rec_common as rc

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "../tfl_rec")
NAMES = ("scan_train", "scan_test", "pub_train", "pub_test")


def listed(name):
    return [tuple(l.rstrip("\n").split("\t", 1)) for l in open(f"{DATA}/{name}.tsv")]


def look(item):
    path, text = item
    try:
        a = np.asarray(Image.open(f"{DATA}/{path}"), np.float32)
    except OSError:
        return path, "unreadable image"
    h, w = a.shape
    shown = w * rc.HEIGHT / h
    if not text or rc.clean(text) != text:
        return path, "bad label"
    if h < 7 or w < 4:
        return path, "too small"
    if a.std() < 8:
        return path, "blank image"
    if shown > rc.MAX_WIDTH:
        return path, "too wide"
    per = shown / len(text)                          # pixels per character at height 32
    if len(text) >= 4 and (per < 6 or per > 45):
        return path, "label length does not fit the picture"
    if len(text) >= shown // 4:
        return path, "label too long for the network"
    return path, None


def checks():
    rejected = {}
    for name in NAMES:
        items = listed(name)
        with Pool(12) as pool:
            found = dict((p, why) for p, why in pool.map(look, items, chunksize=200) if why)
        dup = len(items) - len({p for p, _ in items})
        chars = Counter("".join(t for _, t in items))
        print(f"{name}: {len(items)} crops, {len(found)} rejected {dict(Counter(found.values()))}, {dup} repeated paths, "
              f"{len({t for _, t in items})} different texts, {chars['%']} percent signs, "
              f"{sum(1 for c in rc.CHARS if chars[c] == 0)} characters never seen")
        rejected.update(found)
    seeds = {n: {p.split("/")[1].split("_")[0] for p, _ in listed(n)} for n in ("scan_train", "scan_test")}
    print("scanned pages shared between train and test:", len(seeds["scan_train"] & seeds["scan_test"]))
    tables = {n: {p.split("/")[1].rsplit("_", 1)[0] for p, _ in listed(n)} for n in ("pub_train", "pub_test")}
    print("PubTables tables shared between train and test:", len(tables["pub_train"] & tables["pub_test"]))
    json.dump(rejected, open(f"{DATA}/rejected_checks.json", "w"))


def reader():
    from rapidocr_onnxruntime import RapidOCR
    from rec_train import edits
    engine = RapidOCR()
    bad = set(json.load(open(f"{DATA}/rejected_checks.json")))
    rejected = {}
    for name, n in (("scan_train", 6000), ("pub_train", 4000)):
        items = random.Random(1).sample([i for i in listed(name) if i[0] not in bad], n)
        worst, buckets = [], Counter()
        for path, text in items:
            got, _ = engine(np.array(Image.open(f"{DATA}/{path}").convert("RGB")), use_det=False, use_cls=False)
            read = got[0][0] if got else ""
            a, b = text.replace(" ", "").lower(), (rc.clean(read) or read).replace(" ", "").lower()
            d = edits(a, b) / max(len(a), 1)
            buckets["agree" if d == 0 else "close" if d <= 0.34 else "differ"] += 1
            if d > 0.6 and len(a) > 2:
                worst.append((path, text, read))
        print(f"{name}: independent reader on {n} crops: {dict(buckets)}; strongly different {len(worst)}")
        sheet = Image.new("RGB", (1600, 40 * 30), "white")
        d = ImageDraw.Draw(sheet)
        for k, (path, text, read) in enumerate(random.Random(2).sample(worst, min(30, len(worst)))):
            crop = Image.open(f"{DATA}/{path}").convert("RGB")
            crop = crop.resize((int(crop.width * 32 / crop.height), 32))
            crop.thumbnail((700, 32))
            sheet.paste(crop, (0, 40 * k + 4))
            d.text((720, 40 * k + 14), f"label: {text[:60]}", fill=(0, 0, 0))
            d.text((1180, 40 * k + 14), f"reader: {read[:55]}", fill=(180, 0, 0))
        sheet.save(f"{DATA}/review2_{name}.png")
        rejected.update({p: [t, r] for p, t, r in worst})
    json.dump(rejected, open(f"{DATA}/rejected_reader.json", "w"))


def drop(extra=()):
    bad = set(json.load(open(f"{DATA}/rejected_checks.json"))) | set(extra)
    for name in NAMES:
        items = listed(name)
        keep = [i for i in items if i[0] not in bad]
        if not os.path.exists(f"{DATA}/{name}.all.tsv"):
            os.replace(f"{DATA}/{name}.tsv", f"{DATA}/{name}.all.tsv")
        open(f"{DATA}/{name}.tsv", "w").writelines(f"{p}\t{t}\n" for p, t in keep)
        print(name, len(items), "->", len(keep))


if __name__ == "__main__":
    {"checks": checks, "reader": reader, "drop": drop}[sys.argv[1]]()
