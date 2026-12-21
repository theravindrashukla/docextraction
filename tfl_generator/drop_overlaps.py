"""Remove pages where words of two columns overlap (their edges cannot be trusted) from the records.
  python drop_overlaps.py ../tfl_gap_ocr
"""
import json, sys


def overlaps(r):
    w, o = r["words"], r["owner"]
    for x, p in zip(w, o):
        for y, q in zip(w, o):
            if p is None or q is None or p >= q:
                continue
            cw = min((x[3] - x[1]) / max(len(x[0]), 1), (y[3] - y[1]) / max(len(y[0]), 1))
            if min(x[4], y[4]) - max(x[2], y[2]) > 0.5 * min(x[4] - x[2], y[4] - y[2]) and y[1] - x[3] < -0.3 * cw:
                return True
    return False


for split in ("train", "test"):
    path = f"{sys.argv[1]}/{split}.jsonl"
    lines = open(path).readlines()
    keep = [l for l in lines if not overlaps(json.loads(l))]
    open(path, "w").writelines(keep)
    print(f"{split}: dropped {len(lines) - len(keep)} of {len(lines)} pages with overlapping columns")
