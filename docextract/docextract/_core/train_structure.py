"""Fine-tune Table Transformer (structure recognition) on TFL table crops.

sg render -c "../venv_rocm64/bin/python train_structure.py --epochs 4"
The last 500 samples are held out. Checkpoint (resumable) every --save-every steps.
"""
from . import _paths
import argparse, json, math, os, random, time

import torch
from PIL import Image
from torch.utils.data import DataLoader
from transformers import AutoImageProcessor, TableTransformerForObjectDetection

N_TEST = 500


def load(data):
    rows = [json.loads(l) for l in open(f"{data}/data.jsonl")]
    return rows[:-N_TEST], rows[-N_TEST:]


class Set(torch.utils.data.Dataset):
    def __init__(self, data, rows, proc):
        self.data, self.rows, self.proc = data, rows, proc

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = Image.open(f"{self.data}/{r['image']}").convert("RGB")
        ann = [dict(category_id=c, bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]], area=(b[2] - b[0]) * (b[3] - b[1]),
                    iscrowd=0) for c, b in r["boxes"]]
        e = self.proc(images=img, annotations=dict(image_id=i, annotations=ann), return_tensors="pt")
        return e["pixel_values"][0], e["labels"][0]


def collate(batch):
    h = w = 1008  # one fixed shape: ROCm re-tunes convolutions for every new size
    px = torch.zeros(len(batch), 3, h, w); mask = torch.zeros(len(batch), h, w, dtype=torch.long)
    labels = []
    for i, (p, lab) in enumerate(batch):
        ph, pw = p.shape[1:]
        px[i, :, :ph, :pw] = p; mask[i, :ph, :pw] = 1
        # boxes are normalised to the unpadded image; renormalise to the padded batch size
        lab["boxes"] = lab["boxes"] * torch.tensor([pw / w, ph / h, pw / w, ph / h])
        labels.append(lab)
    return px, mask, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../tfl_struct")
    ap.add_argument("--model", default=_paths.model("tatr-structure"))
    ap.add_argument("--out", default="../models/tatr-tfl")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    random.seed(0); torch.manual_seed(0)
    proc = AutoImageProcessor.from_pretrained(a.model, size={"shortest_edge": 800, "longest_edge": 1000})
    train, _ = load(a.data)
    dl = DataLoader(Set(a.data, train, proc), batch_size=a.batch, shuffle=True, num_workers=6, collate_fn=collate,
                    drop_last=True, persistent_workers=True)
    model = TableTransformerForObjectDetection.from_pretrained(a.model).to("cuda").train()
    back = [p for n, p in model.named_parameters() if "backbone" in n]
    rest = [p for n, p in model.named_parameters() if "backbone" not in n]
    opt = torch.optim.AdamW([dict(params=back, lr=a.lr / 5), dict(params=rest, lr=a.lr)], weight_decay=1e-4)
    total = a.max_steps or len(dl) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 100) * (0.5 * (1 + math.cos(math.pi * min(s, total) / total)) * 0.95 + 0.05))
    step = 0
    if a.resume and os.path.exists(f"{a.out}/state.pt"):
        st = torch.load(f"{a.out}/state.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        step = st["step"]
        print(f"resumed at step {step}", flush=True)
    os.makedirs(a.out, exist_ok=True)

    def save():
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step),
                   f"{a.out}/state.tmp")
        os.replace(f"{a.out}/state.tmp", f"{a.out}/state.pt")
        model.save_pretrained(a.out); proc.save_pretrained(a.out)
        print(f"checkpoint saved at step {step}", flush=True)

    t0, first, run = time.time(), step, []
    while step < total:
        for px, mask, labels in dl:
            out = model(pixel_values=px.to("cuda"), pixel_mask=mask.to("cuda"),
                        labels=[{k: v.to("cuda") for k, v in lab.items()} for lab in labels])
            opt.zero_grad(); out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
            opt.step(); sched.step(); step += 1
            run.append(out.loss.item())
            if step % 50 == 0 or step <= 3:
                spd = (time.time() - t0) / (step - first)
                print(f"step {step}/{total} loss {sum(run) / len(run):.3f} {spd:.2f}s/step eta {spd * (total - step) / 60:.0f}min", flush=True)
                run = []
            if step % a.save_every == 0:
                save()
            if step >= total:
                break
    save()


if __name__ == "__main__":
    main()
