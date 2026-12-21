"""A small slice of PubTables-1M (CDLA-Permissive-2.0) as column-splitter records. Real tables from papers.

  python -I pubtables_records.py <train_annotations.tar.gz> <val_annotations.tar.gz> <out_dir> [num_tables]
Word files are streamed from Hugging Face and the download stops after num_tables; nothing from the archives is
written to disk under its own name. Training records use the train split, test records the validation split.
"""
import json, os, sys, tarfile, urllib.request
import xml.etree.ElementTree as ET

WORDS = ("https://huggingface.co/datasets/bsmock/pubtables-1m/resolve/main/"
         "PubTables-1M-Structure_Table_Words.tar.gz")


def stream_words(num):
    found = {}
    req = urllib.request.Request(WORDS, headers={"User-Agent": "research-client"})
    with urllib.request.urlopen(req, timeout=120) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
        for m in tar:
            if m.isfile() and m.name.endswith("_words.json"):
                found[os.path.basename(m.name)[:-len("_words.json")]] = tar.extractfile(m).read()
                if len(found) >= num:
                    break
    return found


def record(words_json, xml):
    boxes = {}
    for o in ET.fromstring(xml).iter("object"):
        b = o.find("bndbox")
        boxes.setdefault(o.findtext("name"), []).append([float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")])
    cols = sorted(boxes.get("table column", []))
    if len(cols) < 2:
        return None
    heading = boxes.get("table column header", [])
    across = boxes.get("table spanning cell", []) + boxes.get("table projected row header", [])
    inside = lambda x, y, b: b[0] <= x <= b[2] and b[1] <= y <= b[3]
    words, owner = [], []
    for w in json.loads(words_json):
        x0, y0, x1, y1 = w["bbox"]
        text = w["text"].strip()
        if not text or x1 <= x0 or y1 <= y0:
            continue
        x, y = (x0 + x1) / 2, (y0 + y1) / 2
        hit = [k for k, c in enumerate(cols) if inside(x, y, c)]
        if not hit and not any(inside(x, y, b) for b in boxes.get("table", [])):
            continue                                           # caption or footnote around the table
        words.append([text, round(x0, 1), round(y0, 1), round(x1, 1), round(y1, 1)])
        owner.append(hit[0] if len(hit) == 1 and not any(inside(x, y, b) for b in across) else None)
    if len(words) < 6:
        return None
    return dict(words=words, owner=owner, head_bottom=max([b[3] for b in heading] or [0]), edges=[])


if __name__ == "__main__":
    train_ann, val_ann, out = sys.argv[1:4]
    words = stream_words(int(sys.argv[4]) if len(sys.argv) > 4 else 8000)
    print("word files", len(words), flush=True)
    os.makedirs(out, exist_ok=True)
    for split, archive in (("train", train_ann), ("test", val_ann)):
        n = 0
        with tarfile.open(archive, mode="r|gz") as tar, open(f"{out}/{split}.jsonl", "w") as f:
            for m in tar:
                key = os.path.basename(m.name)[:-len(".xml")]
                if m.isfile() and m.name.endswith(".xml") and key in words:
                    r = record(words[key], tar.extractfile(m).read())
                    if r:
                        r["source"] = key
                        f.write(json.dumps(r) + "\n")
                        n += 1
        print(split, n, "tables", flush=True)
