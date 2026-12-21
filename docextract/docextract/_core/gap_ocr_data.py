"""Scanned version of the training tables, read by the real OCR engine. Offline.

Each page is degraded (known rotation, blur, noise, low resolution, JPEG), read with RapidOCR, straightened, and
every OCR word is matched to the true words under it. Writes ../tfl_gap_ocr/{train,test}.jsonl (same format as the
digital records, with owner=null where OCR invented text or ran two columns together), the page images, and
../tfl_gap_ocr/rec_{train,test}.txt: cell crops with their true text, for training an OCR recogniser later.
  python gap_ocr_data.py --num 3000 --workers 4
"""
import argparse, io, json, math, os, random, unicodedata
from multiprocessing import Pool

import numpy as np
import pymupdf
from PIL import Image, ImageEnhance, ImageFilter

from . import gap_model as g
OUT = os.path.join(g.HERE, "../tfl_gap_ocr")


def turn(x, y, deg, cx, cy):
    """Where a point goes when PIL rotates the image by deg (anticlockwise on screen) about (cx, cy)."""
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return cx + (x - cx) * c + (y - cy) * s, cy - (x - cx) * s + (y - cy) * c


def turn_box(w, deg, cx, cy):
    """[text, x0, y0, x1, y1]: move the centre, keep the size (the angles are under one degree)."""
    x, y = turn((w[1] + w[3]) / 2, (w[2] + w[4]) / 2, deg, cx, cy)
    hw, hh = (w[3] - w[1]) / 2, (w[4] - w[2]) / 2
    return [w[0], x - hw, y - hh, x + hw, y + hh]


def degrade(img, rng):
    deg = rng.uniform(-0.8, 0.8)
    img = img.rotate(deg, resample=Image.BICUBIC, fillcolor=(255, 255, 255))
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 0.9)))
    if rng.random() < 0.7:
        img = Image.blend(img, Image.effect_noise(img.size, rng.uniform(8, 30)).convert("RGB"), rng.uniform(0.03, 0.12))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.3))
    if rng.random() < 0.4:                                    # scanned at a lower resolution
        k = rng.uniform(0.65, 0.9)
        img = img.resize((int(img.width * k), int(img.height * k))).resize(img.size)
    buf = io.BytesIO()
    img.convert("L").save(buf, "JPEG", quality=rng.randint(35, 90))
    return Image.open(buf).convert("RGB"), deg


def skew_of(img):
    """Tilt in degrees (positive: lines slope down to the right), from the angle at which rows of ink are sharpest."""
    g = img.convert("L")
    k = min(1.0, 1000 / g.width)
    g = g.resize((int(g.width * k), int(g.height * k)))
    a = np.asarray(g, np.float32)
    ink = Image.fromarray(((a < np.median(a) - 50) * 255).astype(np.uint8))

    def sharp(deg):
        rows = np.asarray(ink.rotate(deg, resample=Image.BILINEAR), np.float32).sum(1)
        return float(((rows[1:] - rows[:-1]) ** 2).sum())

    best = max(np.arange(-1.5, 1.51, 0.1), key=sharp)
    return float(max(np.arange(best - 0.08, best + 0.081, 0.02), key=sharp))


def ocr_words(engine, img, gap=0.9):
    """OCR segments cut into words at spaces and at jumps wider than a character. -> words, skew in degrees"""
    result, _ = engine(np.array(img), return_word_box=True)
    words, strips = [], []
    for r in result or []:
        box, chars, boxes = r[0], r[4], r[3]
        width = box[1][0] - box[0][0]
        edge = img.width * 0.08          # stamps such as CONFIDENTIAL sit in the page margin; a tall box inside is a drawn rule
        in_margin = min(p[0] for p in box) < edge or max(p[0] for p in box) > img.width - edge
        if box[3][1] - box[0][1] > 2 * width and len(r[1]) > 3 and in_margin:
            strips.append((min(p[0] for p in box), max(p[0] for p in box)))
            continue                                             # sideways margin stamp such as CONFIDENTIAL
        pts = [(c, min(p[0] for p in b), min(p[1] for p in b), max(p[0] for p in b), max(p[1] for p in b))
               for c, b in zip(chars, boxes)]
        step = sorted(p[3] - p[1] for p in pts)[len(pts) // 2] if pts else 0
        cur = None
        for c, x0, y0, x1, y1 in pts:
            c = unicodedata.normalize("NFKC", c)                 # the engine emits full-width brackets
            if not c.strip():
                cur = None
                continue
            if cur and x0 - cur[3] <= gap * step:
                cur[0] += c
                cur[2], cur[3], cur[4] = min(cur[2], y0), max(cur[3], x1), max(cur[4], y1)
            else:
                cur = [c, x0, y0, x1, y1]
                words.append(cur)
    # the engine often reads parts of the same stamp as short pieces: drop whatever else sits in its strip
    words = [w for w in words if not any(a - 5 <= (w[1] + w[3]) / 2 <= b + 5 for a, b in strips)]
    return words, skew_of(img)


def match(found, truth, owner):
    """The true column of each OCR word: that of the true words under it, or None (nothing there / two columns)."""
    out, merged = [], 0
    for w in found:
        under = {o for t, o in zip(truth, owner)
                 if w[2] <= (t[2] + t[4]) / 2 <= w[4] and min(w[3], t[3]) - max(w[1], t[1]) > 0.5 * min(w[3] - w[1], t[3] - t[1])}
        merged += len(under) > 1
        out.append(under.pop() if len(under) == 1 else None)
    return out, merged


def start():
    global engine
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR(intra_op_num_threads=2)
    if os.environ.get("TFL_READER"):                 # our recogniser's weights, with the engine's box detector
        import torch
        from . import rec_infer
        torch.set_num_threads(2)
        engine = rec_infer.Reader(engine, os.environ["TFL_READER"])


def one(job):
    split, i, seed = job
    rng = random.Random(seed)
    page, words, owner, head_bottom, _ = g.render(rng)
    if len(words) < 6:
        return None
    z = min(rng.uniform(150, 220) / 72, 2600 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    px = [[w[0]] + [v * z for v in w[1:]] for w in words]
    box = (int(min(w[1] for w in px)) - 20, int(min(w[2] for w in px)) - 16,
           int(max(w[3] for w in px)) + 20, int(max(w[4] for w in px)) + 16)
    img = img.crop(box)
    truth = [[w[0], w[1] - box[0], w[2] - box[1], w[3] - box[0], w[4] - box[1]] for w in px]
    scan, deg = degrade(img, rng)
    cx, cy = img.width / 2, img.height / 2
    truth = [turn_box(w, deg, cx, cy) for w in truth]                 # truth where it now sits on the scan
    name = f"images/{split}_{i:05d}.jpg"
    scan.save(f"{OUT}/{name}", quality=92)
    # cell crops for a recogniser: neighbouring words of one column on one line
    cells = []
    for w, o in zip(truth, owner):
        last = cells[-1] if cells else None
        if last and last[1] == o and abs(last[0][2] - w[2]) < (w[4] - w[2]) * 0.7:
            c = last[0]
            last[0] = [c[0] + " " + w[0], min(c[1], w[1]), min(c[2], w[2]), max(c[3], w[3]), max(c[4], w[4])]
        else:
            cells.append([list(w), o])
    crops = []
    for k, (c, _) in enumerate(cells):
        crop = f"crops/{split}_{i:05d}_{k:03d}.jpg"
        scan.crop((int(c[1]) - 3, int(c[2]) - 2, int(c[3]) + 3, int(c[4]) + 2)).save(f"{OUT}/{crop}", quality=92)
        crops.append(f"{crop}\t{c[0]}")
    found, skew = ocr_words(engine, scan)
    fix = skew                                  # PIL's anticlockwise angle that levels a line sloping down by skew
    found = [turn_box(w, fix, cx, cy) for w in found]
    level = [turn_box(w, fix, cx, cy) for w in truth]
    who, merged = match(found, level, owner)
    head = turn(cx, head_bottom * z - box[1], deg + fix, cx, cy)[1]
    # how well did OCR read the cells?
    got = {}
    for w, o in zip(found, who):
        if o is not None:
            for k, (c, co) in enumerate(cells):
                lc = turn_box(c, fix, cx, cy)
                if co == o and lc[2] - 3 <= (w[2] + w[4]) / 2 <= lc[4] + 3 and min(w[3], lc[3]) > max(w[1], lc[1]):
                    got.setdefault(k, []).append(w)
                    break
    exact = sum("".join(w[0] for w in sorted(v, key=lambda w: w[1])) == cells[k][0][0].replace(" ", "")
                for k, v in got.items())
    rec = dict(words=[[w[0]] + [round(v, 1) for v in w[1:]] for w in found], owner=who, head_bottom=round(head, 1),
               edges=[], image=name, truth=[[w[0]] + [round(v, 1) for v in w[1:]] for w in level], truth_owner=owner,
               skew_true=round(-deg, 2), skew_found=round(skew, 2))
    stats = dict(cells=len(cells), found=len(got), exact=exact, ocr_words=len(found), merged=merged,
                 unmatched=sum(o is None for o in who) - merged, skew_err=abs(skew + deg))
    return split, rec, crops, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--num", type=int, default=3000)
    ap.add_argument("--test", type=int, default=300)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(f"{OUT}/images", exist_ok=True)
    os.makedirs(f"{OUT}/crops", exist_ok=True)
    jobs = [("train", i, 20_000_000 + i) for i in range(a.num)] + [("test", i, 30_000_000 + i) for i in range(a.test)]
    recs = {s: open(f"{OUT}/{s}.jsonl", "w") for s in ("train", "test")}
    rec_txt = {s: open(f"{OUT}/rec_{s}.txt", "w") for s in ("train", "test")}
    total, pages = {}, 0
    with Pool(a.workers, initializer=start) as pool:
        for done in pool.imap(one, jobs, chunksize=4):
            if not done:
                continue
            split, rec, crops, stats = done
            recs[split].write(json.dumps(rec) + "\n")
            rec_txt[split].write("\n".join(crops) + "\n")
            pages += 1
            for k, v in stats.items():
                total[k] = total.get(k, 0) + v
            if pages % 250 == 0:
                print(pages, "pages", flush=True)
    total["skew_err"] = round(total["skew_err"] / pages, 3)
    json.dump(dict(pages=pages, **total), open(f"{OUT}/quality.json", "w"), indent=1)
    print(json.dumps(dict(pages=pages, **total)))
