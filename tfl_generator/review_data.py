"""Quality checks on the training records before anything is trained. Prints problems; exit status 1 on any failure.
  python review_data.py ../tfl_gap ../tfl_gap_ocr
"""
import json, os, sys
from collections import Counter

import gap_model as g

failed = []


def check(ok, text):
    print(("  ok    " if ok else "  FAIL  ") + text)
    if not ok:
        failed.append(text)


for folder in sys.argv[1:]:
    ocr = folder.rstrip("/").endswith("ocr")
    seen, pages = {}, Counter()
    for split in ("train", "test"):
        n = Counter()
        for line in open(f"{folder}/{split}.jsonl"):
            r = json.loads(line)
            words, owner = r["words"], r["owner"]
            n["pages"] += 1
            n["words"] += len(words)
            n["no_column"] += sum(o is None for o in owner)
            n["bad_length"] += len(words) != len(owner)
            n["bad_box"] += any(w[3] <= w[1] or w[4] <= w[2] or not w[0].strip() for w in words)
            if len(words) < 6:
                continue
            cw = g.char_width(words)
            who = {id(w): o for w, o in zip(words, owner)}
            overlap = order = 0
            for l in g.lines_of(words):
                for a, b in zip(l, l[1:]):
                    x, y = who[id(a)], who[id(b)]
                    if x is None or y is None:
                        continue
                    n["gaps"] += 1
                    n["same_cell"] += x == y
                    overlap += x != y and b[1] - a[3] < -0.3 * cw
                    order += x > y
            n["overlap_pages"] += bool(overlap)
            n["order_pages"] += bool(order)
            key = " ".join(w[0] for w in words)
            n["duplicate"] += key in seen
            seen[key] = split
        pages[split] = n["pages"]
        print(f"{folder} {split}: {n['pages']} pages, {n['words']} words, {n['gaps']} labelled gaps, "
              f"{100 * n['same_cell'] / n['gaps']:.0f}% same-cell, {100 * n['no_column'] / n['words']:.2f}% words without a column")
        check(n["bad_length"] == 0 and n["bad_box"] == 0, "every word has a box with area, text and a label")
        check(n["overlap_pages"] <= 0.01 * n["pages"], f"words of different columns on top of each other: {n['overlap_pages']} pages")
        check(n["order_pages"] <= 0.01 * n["pages"], f"columns out of left-to-right order: {n['order_pages']} pages")
        check(n["duplicate"] <= 0.01 * n["pages"], f"repeated pages (also across train/test): {n['duplicate']}")
        limit = 0.10 if folder.rstrip("/").endswith("_pt") else 0.05      # PubTables: spanning cells are left unlabelled
        check(n["no_column"] <= limit * n["words"], f"at most {limit:.0%} of words lack a column")
        check(0.2 <= n["same_cell"] / n["gaps"] <= 0.8, "both answers well represented")
    if ocr:
        q = json.load(open(f"{folder}/quality.json"))
        print(f"  OCR: {100 * q['found'] / q['cells']:.1f}% of true cells found, {100 * q['exact'] / q['cells']:.1f}% read exactly, "
              f"{100 * q['merged'] / q['ocr_words']:.1f}% of OCR words run two columns together, mean skew error {q['skew_err']} deg")
        check(q["found"] >= 0.9 * q["cells"], "OCR finds at least 90% of cells")
        check(q["skew_err"] <= 0.3, "pages are straightened to within 0.3 degrees")
        for split in ("train", "test"):
            lines = [l.rstrip("\n").split("\t") for l in open(f"{folder}/rec_{split}.txt") if l.strip()]
            missing = sum(not os.path.exists(f"{folder}/{p}") for p, _ in lines[::500])
            check(missing == 0 and all(t.strip() for _, t in lines), f"recogniser crops ({split}): {len(lines)}, files present, text not empty")

print("RESULT:", "data passes" if not failed else f"{len(failed)} checks failed")
sys.exit(bool(failed))
