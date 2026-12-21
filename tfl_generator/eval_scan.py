"""Evaluate the fine-tuned scanned-path model on held-out scanned pages (last 100 docs).

sg render -c "../venv_rocm64/bin/python eval_scan.py --n 40"
Reports per-page exact match and cell-level F1 of the markdown, caption accuracy, and seconds/page.
"""
import argparse, re, time
from collections import Counter

import torch
from PIL import Image
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

from train_scan import PROMPT, image_path, load_rows, make_target


def cells(md):
    out = []
    for ln in md.splitlines():
        if ln.startswith("|") and not re.match(r"^\|\s*:?-{3}", ln):
            out += [c.strip() for c in re.split(r"(?<!\\)\|", ln.strip("|"))]
    return Counter(c for c in out if c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../tfl_data")
    ap.add_argument("--model", default="../models/granite-docling-258M")
    ap.add_argument("--lora", default="../models/lora_scan")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--max-new", type=int, default=2600)
    a = ap.parse_args()
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16).to("cuda")
    model = PeftModel.from_pretrained(model, a.lora).merge_and_unload().eval()
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
    _, test = load_rows(a.data)
    test = [r for r in test if r["scanned"]][: a.n]
    em = cap_ok = tp = fp = fn = 0; secs = 0.0
    for r in test:
        img = Image.open(image_path(a.data, r)).convert("RGB")
        inp = proc(text=prompt, images=[img], return_tensors="pt").to("cuda")
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        t = time.time()
        with torch.no_grad():
            out = model.generate(**inp, max_new_tokens=a.max_new, do_sample=False, use_cache=True)
        secs += time.time() - t
        txt = proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
        gt = make_target(r)
        em += txt == gt
        cap_ok += txt.split("\n")[0] == r["caption"]
        g, p = cells(gt), cells(txt)
        i = sum((g & p).values()); tp += i; fp += sum(p.values()) - i; fn += sum(g.values()) - i
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    n = len(test)
    print(f"pages={n} exact={em / n:.3f} caption={cap_ok / n:.3f} cellP={P:.3f} cellR={R:.3f} "
          f"F1={2 * P * R / max(P + R, 1e-9):.3f} sec/page(GPU)={secs / n:.1f}")


if __name__ == "__main__":
    main()
