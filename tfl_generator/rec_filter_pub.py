"""PubTables labels come from the papers' own text layer, where some fonts map symbols wrongly (± as 6, ° as u) and
some crops cut a word. Keep a crop only when an independent reader sees the same digits and nearly the same text."""
import re
from multiprocessing import Pool

import numpy as np
from PIL import Image

import rec_common as rc
import rec_review as v


def start():
    global engine
    from rapidocr_onnxruntime import RapidOCR
    engine = RapidOCR(intra_op_num_threads=1)


def judge(item):
    from rec_train import edits
    path, text = item
    got, _ = engine(np.array(Image.open(f"{v.DATA}/{path}").convert("RGB")), use_det=False, use_cls=False)
    read = got[0][0] if got else ""
    a, b = text.replace(" ", ""), (rc.clean(read) or read).replace(" ", "")
    good = "•" not in a and re.sub(r"\D", "", a) == re.sub(r"\D", "", b) \
        and edits(a.lower(), b.lower()) <= 0.15 * len(a)
    return item, good


if __name__ == "__main__":
    for name in ("pub_train", "pub_test"):
        items = v.listed(name)
        with Pool(8, initializer=start) as pool:
            keep = [i for i, good in pool.map(judge, items, chunksize=50) if good]
        open(f"{v.DATA}/{name}.tsv", "w").writelines(f"{p}\t{t}\n" for p, t in keep)
        print(name, len(items), "->", len(keep), "kept;", sum("%" in t for _, t in keep), "with a percent sign", flush=True)
