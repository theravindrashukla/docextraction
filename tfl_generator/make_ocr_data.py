"""OCR text-line dataset from the scan-like generated tables: one crop per cell-sized run of words, with its
exact text, in PaddleOCR recognition format (path<TAB>text). Built offline from ../tfl_struct_v2.
  python make_ocr_data.py --data ../tfl_struct_v2 --out ../tfl_ocr
"""
import argparse, json, os

from PIL import Image


def runs(words):
    """Neighbouring words of one line (closer than one line height) make one crop, as a text detector would."""
    lines = []
    for w in sorted(words, key=lambda w: (w[2] + w[4], w[1])):
        h = w[4] - w[2]
        for run in lines:
            last = run[-1]
            if abs((last[2] + last[4]) - (w[2] + w[4])) < h and 0 <= w[1] - last[3] < 0.6 * h:
                run.append(w)
                break
        else:
            lines.append([w])
    return lines


ap = argparse.ArgumentParser()
ap.add_argument("--data", default="../tfl_struct_v2")
ap.add_argument("--out", default="../tfl_ocr")
a = ap.parse_args()
os.makedirs(f"{a.out}/crops", exist_ok=True)
rows = [json.loads(l) for l in open(f"{a.data}/data.jsonl")]
scans = [(i, r) for i, r in enumerate(rows) if r["scanned"]]
test_from = len(rows) - 500                     # same held-out samples as the structure model
count = dict(train=0, test=0)
files = {k: open(f"{a.out}/{k}.txt", "w") for k in count}
for i, r in scans:
    img = Image.open(f"{a.data}/{r['image']}").convert("RGB")
    split = "test" if i >= test_from else "train"
    for k, run in enumerate(runs(r["words"])):
        box = (min(w[1] for w in run) - 2, min(w[2] for w in run) - 1,
               max(w[3] for w in run) + 2, max(w[4] for w in run) + 1)
        name = f"crops/{i:05d}_{k:03d}.jpg"
        img.crop([int(v) for v in box]).save(f"{a.out}/{name}", quality=92)
        files[split].write(f"{name}\t{' '.join(w[0] for w in run)}\n")
        count[split] += 1
print(f"scan-like tables {len(scans)}, line crops: {count}")
