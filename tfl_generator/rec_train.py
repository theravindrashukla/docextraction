"""Train the line recogniser (CRNN + CTC) on scanned-page crops, PubTables-1M crops and lines rendered on the fly.

  python rec_train.py --steps 60000            resumes from ../models/tfl-rec/last.pt if present
  python rec_train.py --evaluate [--baseline]  scores on the held-out crops (and the current OCR engine)
"""
import argparse, difflib, glob, io, math, os, random, time

os.environ.setdefault("MIOPEN_FIND_MODE", "2")     # skip kernel tuning: it alone drove the card to its 110 C limit

import numpy as np
import pymupdf
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont
from torch.utils.data import DataLoader, IterableDataset

import gap_model as g
import rec_common as rc

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "../tfl_rec")
OUT = os.path.join(HERE, "../models/tfl-rec")


def fonts():
    """Base-14 fonts as PDF renderers draw them, plus the system's metric look-alikes."""
    found = [io.BytesIO(pymupdf.Font(n).buffer).getvalue() for n in ("cour", "cobo", "helv", "hebo", "tiro", "tibo")] * 3
    for pat in ("liberation/*.ttf", "dejavu/*.ttf", "freefont/Free*.ttf"):
        found += sorted(glob.glob(f"/usr/share/fonts/truetype/{pat}"))
    found += sorted(glob.glob("/usr/share/fonts/opentype/urw-base35/Nimbus*.otf"))
    return found


WORDS = sorted({w for s in g.TERMS + g.STATS + g.VISITS + g.GROUPS for w in s.split()} |
               set("Number of subjects Treatment Difference Median Adjusted Mean CI p-value ANCOVA Source Note Preferred "
                   "Term System Organ Class COI Frequency Distribution Hours Score ITT LOCF CONFIDENTIAL Page".split()))


def value(rng):
    n, d = rng.randint(0, 999), rng.choice([0, 1, 2, 3])
    x = lambda: f"{rng.uniform(-30, 200):.{d}f}"
    pct = rng.choice([str(rng.randint(0, 100)), f"{rng.uniform(0, 100):.1f}", "<1"])
    return rng.choice([
        str(n), x(), f"{rng.randint(0, 99)} ({pct}%)", f"{rng.randint(0, 99)} ({pct:>3}%)", f"({pct}%)", f"{pct}%",
        f"{x()} ({x()})", f"({x()}, {x()})", f"({x()};{x()})", f"<{rng.choice(['.0001', '0.001', '1'])}",
        f"{rng.random():.3f}{rng.choice(['', '*'])}", f"(N={n})", "n (%)", "n(%)", f"[{rng.randint(1, 40)}]",
        f"<={rng.randint(1, 100)}%", f">{rng.randint(1, 100)}%", f">{rng.randint(1, 50)}% - <={rng.randint(51, 100)}%",
        f"<={rng.randint(5, 90)}°", f"{x()} ± {x()}", f"{n}/{rng.randint(1, 999)}", f"{x()}-{x()}"])


def line_text(rng, corpus):
    r = rng.random()
    if r < 0.45:
        parts = [value(rng) for _ in range(rng.choice([1, 1, 1, 2, 3]))]
    elif r < 0.65:
        parts = [" ".join(rng.choice(WORDS) for _ in range(rng.choice([1, 2, 3, 4])))]
    elif r < 0.75 or not corpus:
        parts = [rng.choice(g.TERMS + g.ARMS + g.STATS), value(rng)]
    elif r < 0.9:
        parts = [rng.choice(corpus)]
    else:                                                          # every symbol gets practice
        parts = ["".join(rng.choice(rc.CHARS[1:]) for _ in range(rng.randint(1, 8))) for _ in range(rng.randint(1, 3))]
    return parts


def draw(rng, faces, corpus):
    parts = line_text(rng, corpus)
    face = rng.choice(faces)
    size = rng.randint(18, 40)
    font = ImageFont.truetype(io.BytesIO(face) if isinstance(face, bytes) else face, size)
    gaps = [" " * rng.choice([1, 1, 2, 3, 6]) for _ in parts[1:]]
    shown = parts[0] + "".join(s + p for s, p in zip(gaps, parts[1:]))
    text = rc.clean(shown)
    if text is None:
        return None
    w = int(font.getlength(shown)) + 2
    asc, desc = font.getmetrics()
    pad = lambda: rng.randint(0, int(size * 0.35))
    left, right, top, bottom = pad(), pad(), pad() // 2, pad() // 2
    if w + left + right > rc.MAX_WIDTH * (asc + desc) / rc.HEIGHT or w < 3:
        return None
    ink, paper = rng.randint(0, 90), rng.randint(215, 255)
    img = Image.new("L", (w + left + right, asc + desc + top + bottom), paper)
    d = ImageDraw.Draw(img)
    d.text((left, top), shown, font=font, fill=ink)
    if rng.random() < 0.1:                                          # a table rule close to the text
        y = rng.choice([top // 2, img.height - 1 - bottom // 2])
        d.line((0, y, img.width, y), fill=ink, width=1)
    box = img.point(lambda v: 255 if v < paper - 40 else 0).getbbox()
    if box:                                                         # tighten to the ink, as a detector does
        img = img.crop((max(box[0] - left, 0), max(box[1] - top - 1, 0), min(box[2] + right, img.width),
                        min(box[3] + bottom + 1, img.height)))
    return img, text


def spoil(img, rng, strong):
    """The damage a scan does: tilt, blur, noise, lost resolution, JPEG."""
    if strong:
        img = img.rotate(rng.uniform(-0.8, 0.8), resample=Image.BICUBIC, expand=True, fillcolor=240)
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.1)))
        if rng.random() < 0.5:
            k = rng.uniform(0.55, 0.9)
            img = img.resize((max(int(img.width * k), 4), max(int(img.height * k), 8)), Image.BILINEAR)
    a = np.asarray(img, np.float32)
    if rng.random() < (0.7 if strong else 0.3):
        a = a + np.random.normal(0, rng.uniform(2, 14 if strong else 7), a.shape)
    img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.7, 1.35))
    if rng.random() < (0.6 if strong else 0.2):
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=rng.randint(30, 90))
        img = Image.open(buf)
    return img


def listed(name):
    path = f"{DATA}/{name}.tsv"
    if not os.path.exists(path):
        return []
    return [tuple(l.rstrip("\n").split("\t", 1)) for l in open(path)]


class Lines(IterableDataset):
    """Whole batches of similar width. Mix: scanned-page crops 40%, PubTables 20%, freshly rendered 40%."""

    def __init__(self, batch):
        self.batch = batch
        self.scan, self.pub = listed("scan_train"), listed("pub_train")

    def sample(self, rng, faces, corpus):
        while True:
            r = rng.random()
            if r < 0.6:
                source = self.scan if r < 0.4 or not self.pub else self.pub
                path, text = rng.choice(source)
                img = spoil(Image.open(f"{DATA}/{path}"), rng, False)
            else:
                made = draw(rng, faces, corpus)
                if not made:
                    continue
                img, text = spoil(made[0], rng, True), made[1]
            a = rc.to_input(np.asarray(img))
            if len(text) * 2 + 2 <= a.shape[1] // 4 * 2 and len(text) < a.shape[1] // 4:       # CTC needs room
                return a, text

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        seed = (info.seed if info else 0) % 2 ** 32
        rng = random.Random(seed)
        np.random.seed(seed)
        faces, corpus = fonts(), [t for _, t in self.pub]
        while True:
            pool = sorted((self.sample(rng, faces, corpus) for _ in range(self.batch * 20)), key=lambda s: s[0].shape[1])
            batches = [pool[i:i + self.batch] for i in range(0, len(pool), self.batch)]
            rng.shuffle(batches)
            for b in batches:
                yield collate(b)


def collate(b):
    width = math.ceil(max(a.shape[1] for a, _ in b) / 128) * 128        # few distinct shapes
    x = torch.zeros(len(b), 1, rc.HEIGHT, width)
    for i, (a, _) in enumerate(b):
        x[i, 0, :, :a.shape[1]] = (torch.from_numpy(a.copy()).float() / 255 - 0.5) / 0.5
        x[i, 0, :, a.shape[1]:] = x[i, 0, :, a.shape[1] - 1:a.shape[1]]
    steps = torch.tensor([a.shape[1] // 4 for a, _ in b])
    target = torch.tensor([rc.INDEX[c] for _, t in b for c in t])
    return x, steps, target, torch.tensor([len(t) for _, t in b]), [t for _, t in b]


def greedy(logits, steps):
    best = logits.argmax(2).cpu().numpy()
    out = []
    for row, n in zip(best, steps):
        prev, s = 0, []
        for k in row[:n]:
            if k != prev and k:
                s.append(rc.CHARS[k - 1])
            prev = k
        out.append("".join(s))
    return out


def edits(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def score(pairs):
    """pairs: (truth, read). Spaces are ignored: cells are joined by position later."""
    sq = lambda s: s.replace(" ", "")
    exact = sum(sq(t) == sq(r) for t, r in pairs) / len(pairs)
    cer = sum(edits(sq(t), sq(r)) for t, r in pairs) / sum(len(sq(t)) for t, _ in pairs)
    pc = sum(t.count("%") for t, _ in pairs)
    kept = sum(min(t.count("%"), r.count("%")) for t, r in pairs) / max(pc, 1)
    return dict(lines=len(pairs), exact=round(exact, 4), cer=round(cer, 4), percent_signs_kept=round(kept, 4))


def evaluate(model, device, name, limit=None):
    items = listed(name)
    if limit:
        items = random.Random(0).sample(items, min(limit, len(items)))
    data = sorted(((rc.to_input(np.asarray(Image.open(f"{DATA}/{p}"))), t) for p, t in items), key=lambda s: s[0].shape[1])
    pairs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(data), 64):
            x, steps, _, _, texts = collate([(a, t) for a, t in data[i:i + 64]])
            pairs += zip(texts, greedy(model(x.to(device)), steps))
            cool()
    model.train()
    return score(pairs), pairs


SENSORS = glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/temp2_input")      # junction (hot spot)


def hot():
    return max((int(open(p).read()) // 1000 for p in SENSORS), default=0)


def cool(limit=85, resume=70):
    """The card has been seen at its 110 C limit under load: stop well before and wait. Returns seconds waited."""
    if hot() < limit:
        return 0.0
    t = time.time()
    while hot() > resume:
        time.sleep(2)
    return time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--rest", type=float, default=0.8, help="pause after each step, as a share of the step's time")
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--evaluate", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    device = "cuda"
    torch.manual_seed(0)
    model = rc.CRNN().to(device)
    if a.evaluate:
        model.load_state_dict(torch.load(f"{OUT}/best.pt", map_location=device)["model"])
        for name in ("scan_test", "pub_test"):
            print(name, "new recogniser", evaluate(model, device, name)[0], flush=True)
            if a.baseline:
                from rapidocr_onnxruntime import RapidOCR
                engine = RapidOCR()
                pairs = []
                for p, t in listed(name):
                    got, _ = engine(np.array(Image.open(f"{DATA}/{p}").convert("RGB")), use_det=False, use_cls=False)
                    pairs.append((t, rc.clean(got[0][0]) or got[0][0] if got else ""))
                print(name, "current engine", score(pairs), flush=True)
        return
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)
    start, best = 0, 1e9
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    if os.path.exists(f"{OUT}/last.pt"):
        ck = torch.load(f"{OUT}/last.pt", map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, best = ck["step"], ck["best"]
        print("resumed at step", start, flush=True)
    data = Lines(a.batch)
    print(f"scan crops {len(data.scan)}, PubTables crops {len(data.pub)}", flush=True)
    loader = DataLoader(data, batch_size=None, num_workers=a.workers, prefetch_factor=4)
    t0, total, waited = time.time(), 0.0, 0.0
    for step, (x, steps, target, lengths, _) in enumerate(loader, start + 1):
        began = time.time()
        with torch.autocast("cuda", dtype=torch.float16):       # twice as fast as float32 here
            logits = model(x.to(device, non_blocking=True))
        loss = F.ctc_loss(logits.float().log_softmax(2).permute(1, 0, 2).cpu(), target, steps, lengths, zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale() >= before:                # an overflowed step does not move the schedule
            sched.step()
        total += loss.item()
        waited += cool()
        time.sleep(a.rest * (time.time() - began))      # resting between steps keeps the card cool
        if step % 200 == 0:
            print(f"step {step} loss {total / 200:.4f} {200 / (time.time() - t0):.1f} steps/s, "
                  f"{hot()} C, paused {waited:.0f}s for heat", flush=True)
            t0, total, waited = time.time(), 0.0, 0.0
        if step % 2000 == 0 or step == a.steps:
            s, _ = evaluate(model, device, "scan_test", 4000)
            p = evaluate(model, device, "pub_test", 2000)[0] if listed("pub_test") else None
            print(f"== step {step} scan_test {s}\n== step {step} pub_test {p}", flush=True)
            better = s["cer"] + (p["cer"] if p else 0) * 0.3
            ck = dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step,
                      best=min(best, better))
            torch.save(ck, f"{OUT}/last.pt.tmp")
            os.replace(f"{OUT}/last.pt.tmp", f"{OUT}/last.pt")
            if better < best:
                best = better
                torch.save(dict(model=model.state_dict(), step=step), f"{OUT}/best.pt")
            t0 = time.time()
        if step >= a.steps:
            break


if __name__ == "__main__":
    main()
