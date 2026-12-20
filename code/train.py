"""Train one pipeline with CTC.  usage: python train.py <config> [seed] [epochs]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json, os, sys, time
import numpy as np
import torch, torch.nn as nn
import models

name = sys.argv[1]
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 0
epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 8
LR = float(sys.argv[4]) if len(sys.argv) > 4 else 3e-3
BS = int(sys.argv[5]) if len(sys.argv) > 5 else 32
TRAIN = sys.argv[6] if len(sys.argv) > 6 else "train"      # training split (e.g. train_v2)
TAG = sys.argv[7] if len(sys.argv) > 7 else ""              # suffix of the saved run, e.g. _v2
DATA, OUT = "../data", "../runs"
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(seed); np.random.seed(seed); torch.set_num_threads(2)
KEY = {"hc": "HC", "hc3": "HC3"}.get(models.INPUT_KIND.get(name, "rgb"), "X")


def load(split):
    d = np.load(f"{DATA}/{split}.npz")
    x = d[KEY]
    x = x[..., None] if x.ndim == 3 else x
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous(), d["Y"]


def encode(labels):
    tgt = torch.tensor([int(c) + 1 for s in labels for c in s], dtype=torch.long)
    return tgt, torch.tensor([len(s) for s in labels], dtype=torch.long)


@torch.no_grad()
def evaluate(model, x, y):
    model.eval()
    pred = []
    for i in range(0, len(x), 500):
        pred += models.ctc_greedy(model(x[i:i + 500].float() / 255))[0]
    return float(np.mean(np.array(pred) == y))


if __name__ == "__main__":
    xtr, ytr = load(TRAIN); xva, yva = load("val")
    model = models.build(name)
    steps = epochs * (len(xtr) // BS)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=0.15)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    hist, t0 = [], time.time()
    g = torch.Generator().manual_seed(seed)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(len(xtr), generator=g); tot = 0.0
        for it in range(len(xtr) // BS):
            idx = perm[it * BS:(it + 1) * BS]
            logit = model(xtr[idx].float() / 255)
            tgt, tl = encode(ytr[idx.numpy()])
            loss = ctc(logit.log_softmax(-1).transpose(0, 1), tgt,
                       torch.full((BS,), logit.shape[1], dtype=torch.long), tl)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); tot += loss.item()
        acc = evaluate(model, xva, yva)
        hist.append(dict(epoch=ep + 1, loss=tot / (len(xtr) // BS), val_acc=acc, time=time.time() - t0))
        print(name, seed, hist[-1], flush=True)
    torch.save(model.state_dict(), f"{OUT}/{name}{TAG}_s{seed}.pt")
    json.dump(hist, open(f"{OUT}/{name}{TAG}_s{seed}.json", "w"))
