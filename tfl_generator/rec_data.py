"""Real-looking line crops with exact text, for training the recogniser. Offline apart from `pubfetch`.

  python rec_data.py scans --num 6000 --first 40000000 --split train
      synthetic TFL pages, degraded, boxes found by the OCR detector (the same crops inference will see)
  python -I rec_data.py pubfetch DIR --num 6000      download a slice of PubTables-1M table images and their words
  python rec_data.py pubcrops DIR --split train      line crops from that slice
Output: ../tfl_rec/<source>_<split>/*.png and ../tfl_rec/<source>_<split>.tsv (path, text)
"""
import argparse, json, os, random, sys, tarfile, urllib.request
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "../tfl_rec")
BASE = "https://huggingface.co/datasets/bsmock/pubtables-1m/resolve/main/PubTables-1M-Structure_"


def stream(name, keep, want, folder, suffix):
    """Read a .tar.gz from the web and save up to `want` members for which keep(key) is true, under safe names."""
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "research-client"})
    got = set()
    with urllib.request.urlopen(req, timeout=300) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
        for m in tar:
            base = os.path.basename(m.name)
            if not (m.isfile() and base.endswith(suffix)):
                continue
            key = base[:-len(suffix)]
            if keep(key) and all(c.isalnum() or c in "_-" for c in key):
                with open(os.path.join(folder, key + suffix), "wb") as f:
                    f.write(tar.extractfile(m).read())
                got.add(key)
                if len(got) >= want:
                    break
    return got


def pubfetch(folder, num):
    os.makedirs(folder, exist_ok=True)
    images = stream("Images_Train.tar.gz", lambda k: True, num, folder, ".jpg")
    print("images", len(images), flush=True)
    words = stream("Table_Words.tar.gz", images.__contains__, len(images), folder, "_words.json")
    print("word files for those images", len(words), flush=True)


def pub_one(job):
    folder, key, split = job
    import numpy as np
    from PIL import Image
    import rec_common as rc
    try:
        img = np.array(Image.open(f"{folder}/{key}.jpg").convert("RGB"))
        words = json.load(open(f"{folder}/{key}_words.json"))
    except OSError:
        return []
    rng = random.Random(key)
    boxes = [(w["bbox"], w["text"]) for w in words if w["text"].strip()]
    lines = []
    for b, t in sorted(boxes, key=lambda x: (x[0][1] + x[0][3]) / 2):
        c = (b[1] + b[3]) / 2
        if lines and c - lines[-1][0] < 0.35 * (b[3] - b[1]):
            lines[-1][1].append((b, t))
        else:
            lines.append([c, [(b, t)]])
    segments = []
    for _, l in lines:                       # words close together make one segment, as a detector would see them
        l.sort(key=lambda x: x[0][0])
        cur = [l[0]]
        for w in l[1:]:
            h = w[0][3] - w[0][1]
            if w[0][0] - cur[-1][0][2] < rng.choice([0.8, 1.2, 2.5]) * h:
                cur.append(w)
            else:
                segments.append(cur)
                cur = [w]
        segments.append(cur)
    out = []
    for k, s in enumerate(rng.sample(segments, min(len(segments), 12))):
        text = rc.clean(" ".join(t for _, t in s))
        x0, y0 = min(b[0] for b, _ in s), min(b[1] for b, _ in s)
        x1, y1 = max(b[2] for b, _ in s), max(b[3] for b, _ in s)
        h = y1 - y0
        if not text or h < 7 or h > 60:
            continue
        pad = lambda: rng.uniform(0.05, 0.3) * h
        crop = img[max(int(y0 - pad() / 2), 0):int(y1 + pad() / 2) + 1, max(int(x0 - pad()), 0):int(x1 + pad()) + 1]
        if crop.shape[0] < 8 or crop.shape[1] < 4:
            continue
        path = f"pub_{split}/{key}_{k}.png"
        Image.fromarray(crop).convert("L").save(f"{OUT}/{path}")
        out.append((path, text))
    return out


def start():
    global engine
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR(intra_op_num_threads=1)


def scan_one(job):
    """One synthetic page -> crops of the boxes the OCR detector finds, labelled with the true words inside."""
    seed, split = job
    import cv2, numpy as np, pymupdf
    from PIL import Image
    import gap_model as g
    import gap_ocr_data as o
    import rec_common as rc
    rng = random.Random(seed)
    page, words, owner, _, _ = g.render(rng)
    if len(words) < 6:
        return []
    z = min(rng.uniform(150, 220) / 72, 2600 / max(page.rect.width, page.rect.height))
    pix = page.get_pixmap(matrix=pymupdf.Matrix(z, z))
    img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
    px = [[w[0]] + [v * z for v in w[1:]] for w in words]
    box = (int(min(w[1] for w in px)) - 20, int(min(w[2] for w in px)) - 16,
           int(max(w[3] for w in px)) + 20, int(max(w[4] for w in px)) + 16)
    img = img.crop(box)
    truth = [[w[0], w[1] - box[0], w[2] - box[1], w[3] - box[0], w[4] - box[1]] for w in px]
    scan, deg = o.degrade(img, rng)
    truth = [o.turn_box(w, deg, img.width / 2, img.height / 2) for w in truth]
    arr = np.array(scan)
    found, _ = engine(arr, use_det=True, use_cls=False, use_rec=False)
    out = []
    for k, quad in enumerate(found or []):
        q = np.array(quad, np.float32)
        inside, doubtful = [], False
        x0, x1 = q[:, 0].min(), q[:, 0].max()
        for w in truth:
            centre = ((w[1] + w[3]) / 2, (w[2] + w[4]) / 2)
            if cv2.pointPolygonTest(q, (float(centre[0]), float(centre[1])), False) < 0:
                # a word that pokes into the box without belonging to it makes the label uncertain
                over = min(w[3], x1) - max(w[1], x0)
                if over > 0.3 * (w[3] - w[1]) and q[:, 1].min() < centre[1] < q[:, 1].max():
                    doubtful = True
                continue
            if min(w[3], x1) - max(w[1], x0) < 0.85 * (w[3] - w[1]):
                doubtful = True
            inside.append(w)
        if doubtful or not inside:
            continue
        text = rc.clean(" ".join(w[0] for w in sorted(inside, key=lambda w: w[1])))
        crop = rc.crop_quad(arr, quad)
        if text is None or crop is None or crop.shape[0] > 2 * crop.shape[1]:
            continue
        path = f"scan_{split}/{seed}_{k}.png"
        Image.fromarray(crop).convert("L").save(f"{OUT}/{path}")
        out.append((path, text))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["scans", "pubfetch", "pubcrops"])
    ap.add_argument("folder", nargs="?")
    ap.add_argument("--num", type=int, default=6000)
    ap.add_argument("--first", type=int, default=40_000_000)
    ap.add_argument("--split", default="train")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    if a.cmd == "pubfetch":
        pubfetch(a.folder, a.num)
        sys.exit()
    sys.path.insert(0, HERE)                     # also works under `python -I`
    source = "scan" if a.cmd == "scans" else "pub"
    os.makedirs(f"{OUT}/{source}_{a.split}", exist_ok=True)
    if a.cmd == "scans":
        jobs, fn, init = [(a.first + i, a.split) for i in range(a.num)], scan_one, start
    else:
        keys = sorted(f[:-4] for f in os.listdir(a.folder) if f.endswith(".jpg")
                      and os.path.exists(f"{a.folder}/{f[:-4]}_words.json"))
        cut = len(keys) // 20                    # last 5% of the tables are held out for testing
        keys = keys[:-cut] if a.split == "train" else keys[-cut:]
        jobs, fn, init = [(a.folder, k, a.split) for k in keys], pub_one, None
    n = 0
    with Pool(a.workers, initializer=init) as pool, open(f"{OUT}/{source}_{a.split}.tsv", "w") as f:
        for done in pool.imap(fn, jobs, chunksize=4):
            for path, text in done:
                f.write(f"{path}\t{text}\n")
                n += 1
    print(source, a.split, len(jobs), "pages ->", n, "crops", flush=True)
