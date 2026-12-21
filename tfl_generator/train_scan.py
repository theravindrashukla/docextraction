"""LoRA fine-tune Granite-Docling-258M: page image -> "<caption>\\n<continued flag>\\n\\n<markdown+footnotes>".

Run with the ROCm venv:  sg render -c "../venv_rocm64/bin/python train_scan.py --epochs 1"
Train docs = all but the last 100 (same split as digital_path.py). Scan-style pages use images_scan/.
"""
import argparse, json, math, os, random, sys, time

if "--unsloth" in sys.argv:  # Unsloth has to be imported before transformers/peft to patch them
    from unsloth import FastVisionModel
import torch
from PIL import Image
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModelForImageTextToText, AutoProcessor

PROMPT = "Convert this page to markdown."


def make_target(r):
    return f"{r['caption']}\n{'CONTINUED' if r['continued'] else 'FIRST'}\n\n{r['target_markdown']}"


def load_rows(data, n_test=100, name="dataset_pages.jsonl"):
    rows = [json.loads(l) for l in open(f"{data}/{name}")]
    docs = sorted({r["doc"] for r in rows})
    test = set(docs[-n_test:])
    return [r for r in rows if r["doc"] not in test], [r for r in rows if r["doc"] in test]


def image_path(data, r):
    p = r["image"]
    return f"{data}/{p}"


class Encoder:
    def __init__(self, proc, max_len):
        self.proc, self.max_len = proc, max_len
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        self.prompt = proc.apply_chat_template(msgs, add_generation_prompt=True)
        self.eos = proc.tokenizer.eos_token

    def __call__(self, img, target):
        full = self.proc(text=self.prompt + target + self.eos, images=[img], return_tensors="pt")
        plen = self.proc(text=self.prompt, images=[img], return_tensors="pt")["input_ids"].shape[1]
        ids = full["input_ids"][0]
        if ids.shape[0] > self.max_len:
            return None
        labels = ids.clone(); labels[:plen] = -100
        full["labels"] = labels[None]
        return full


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../tfl_data")
    ap.add_argument("--model", default="../models/granite-docling-258M")
    ap.add_argument("--out", default="../models/lora_scan")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=0, help="optimizer steps cap (smoke test)")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=3800)
    ap.add_argument("--clean-frac", type=float, default=0.35, help="fraction of non-scanned pages to include")
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/state.pt")
    ap.add_argument("--stop-after", type=int, default=0, help="save and exit at this step, keeping the full schedule")
    ap.add_argument("--unsloth", action="store_true", help="load the model through Unsloth")
    ap.add_argument("--attn", default="", help="attention implementation, e.g. eager or sdpa")
    ap.add_argument("--sas", action="store_true", help="train on the SAS-style pages plus a sample of the old ones")
    a = ap.parse_args()

    random.seed(0); torch.manual_seed(0)
    proc = AutoProcessor.from_pretrained(a.model)
    kw = {"attn_implementation": a.attn} if a.attn else {}
    if a.unsloth:
        model, _ = FastVisionModel.from_pretrained(a.model, load_in_4bit=False, dtype=torch.bfloat16, **kw)
        model = model.to("cuda")
    else:
        model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, **kw).to("cuda")
    model.config.use_cache = False
    cfg = LoraConfig(r=a.rank, lora_alpha=2 * a.rank, lora_dropout=0.05,
                     target_modules=r".*text_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)|.*connector.*proj",
                     task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    train, _ = load_rows(a.data)
    scan = [r for r in train if r["scanned"]]
    clean = [r for r in train if not r["scanned"]]
    random.shuffle(clean)
    pool = scan + clean[: int(len(clean) * a.clean_frac)]
    if a.sas:  # new layout (all training docs) plus 500 old pages so the old layouts are not forgotten
        random.shuffle(pool)
        pool = load_rows(a.data, name="dataset_pages_sas.jsonl")[0] + pool[:500]
        scan = [r for r in pool if r["scanned"]]
    print(f"train pages: {len(scan)} scanned + {len(pool) - len(scan)} clean")
    enc = Encoder(proc, a.max_len)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    total_steps = a.max_steps or int(len(pool) * a.epochs / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 10) * (0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps)) * 0.95 + 0.05))
    model.train()
    step, micro, run, skipped, t0 = 0, 0, [], 0, time.time()
    order = []
    while len(order) < total_steps * a.accum:
        o = pool[:]; random.shuffle(o); order += o
    start = 0
    if a.resume and os.path.exists(f"{a.out}/state.pt"):
        st = torch.load(f"{a.out}/state.pt", map_location="cpu", weights_only=False)
        assert st["total_steps"] == total_steps and st["accum"] == a.accum, "resume with the same --epochs/--accum"
        set_peft_model_state_dict(model, st["lora"])
        opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step, start, skipped = st["step"], st["pos"], st["skipped"]
        micro = step * a.accum
        print(f"resumed at step {step}", flush=True)
    first_step = step

    def save(pos):
        model.save_pretrained(a.out)
        torch.save({"lora": get_peft_model_state_dict(model), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step, "pos": pos, "skipped": skipped, "total_steps": total_steps, "accum": a.accum},
                   f"{a.out}/state.tmp")
        os.replace(f"{a.out}/state.tmp", f"{a.out}/state.pt")
        print(f"checkpoint saved at step {step}", flush=True)

    for pos in range(start, len(order)):
        r = order[pos]
        if step >= total_steps:
            break
        img = Image.open(image_path(a.data, r)).convert("RGB")
        batch = enc(img, make_target(r))
        if batch is None:
            skipped += 1; continue
        batch = {k: v.to("cuda") for k, v in batch.items()}
        batch["pixel_values"] = batch["pixel_values"].to(torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        (loss / a.accum).backward()
        run.append(loss.item()); micro += 1
        if micro % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True); step += 1
            per = (time.time() - t0) / (step - first_step)
            print(f"step {step}/{total_steps} loss {sum(run[-a.accum:]) / a.accum:.4f} lr {sched.get_last_lr()[0]:.2e} "
                  f"{per:.1f}s/step eta {(total_steps - step) * per / 60:.0f}min skipped {skipped}", flush=True)
            if step % a.save_every == 0 or step in (total_steps, a.stop_after):
                save(pos + 1)
            if step in (total_steps, a.stop_after):
                break
    print("saved", a.out)


if __name__ == "__main__":
    main()
