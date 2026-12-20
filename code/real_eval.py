"""Real-footage case study, step 3: evaluate the recognisers on curated LED display crops.

(a) zero-shot: models trained on SynLED-Bus only;
(b) leave-one-display-out adaptation: each synthetic model is fine-tuned on the crops of the other
    displays (mixed 1:1 with synthetic samples) and tested on the held-out display;
(c) display-level decisions by majority and confidence-weighted voting over the frames of a display.
usage: python real_eval.py            (expects ../real/selected.json and ../runs/*.pt)"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json, os
import cv2
import numpy as np
import torch, torch.nn as nn
import models, enhance_classic as ec


def vote(preds, confs, weighted):
    """Majority or confidence-weighted vote over the non-empty readings (ties: most recent)."""
    sc = {}
    for j, (p, c) in enumerate(zip(preds, confs)):
        if p == "":
            continue
        s = sc.setdefault(p, [0.0, -1]); s[0] += float(c) if weighted else 1.0; s[1] = j
    return max(sc.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0] if sc else ""


REAL, RUNS, DATA, RES = "../real", "../runs", "../data", "../results"
torch.set_num_threads(2)
# indices into ../real/selected.json kept after visual inspection (crops in which the route number is visible)
KEEP = ([1, 2, 3, 4, 7, 9, 10, 12, 13, 17] + list(range(29, 54)) + list(range(56, 66)) + list(range(67, 102)) + [103, 104]
        + list(range(106, 146)) + list(range(156, 202)) + list(range(204, 218)) + list(range(220, 225)))
LABEL = {"s01_226_side": "226", "s02_62_front": "62", "s03_223_side_b": "223", "s05_579_front": "579",
         "s06_260_side": "260", "s07_620_side": "620", "s08_15_side": "15", "s09_7_front": "7", "s10_7_side": "7",
         "s11_12_side": "12"}
PIPES = ["crnn_raw", "crnn_hc", "proposed"]
TAG = _sys.argv[1] if len(_sys.argv) > 1 else ""          # "" = SynLED-Bus models, "_v2" = layout-randomised models
SEEDS = (0, 1, 2) if TAG == "" else (0,)
FT_STEPS, FT_BS, FT_LR = 300, 32, 3e-4


def load_real():
    sel = json.load(open(f"{REAL}/selected.json"))
    X, Y, D, F = [], [], [], []
    for i in KEEP:
        f = sel[i]; d = os.path.basename(os.path.dirname(f))
        img = cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB)
        X.append(cv2.resize(img, (192, 32), interpolation=cv2.INTER_AREA)); Y.append(LABEL[d]); D.append(d)
        F.append(int(os.path.basename(f)[1:6]))
    return np.stack(X), np.array(Y), np.array(D), np.array(F)


def to_input(name, X):
    if models.INPUT_KIND.get(name) == "hc":
        return torch.from_numpy(ec.batch(X, "select")[..., None]).permute(0, 3, 1, 2)
    return torch.from_numpy(X).permute(0, 3, 1, 2)


@torch.no_grad()
def predict(model, x):
    model.eval()
    p, c = models.ctc_greedy(model(x.float() / 255))
    return np.array(p), np.array(c)


def augment(x, g):
    """x: uint8 B x C x 32 x 192 -> float; random shift, gain and noise."""
    x = x.float() / 255
    b = x.shape[0]
    dx, dy = int(torch.randint(-8, 9, (1,), generator=g)), int(torch.randint(-3, 4, (1,), generator=g))
    x = torch.roll(x, (dy, dx), (2, 3))
    x = x * (0.6 + 0.8 * torch.rand(b, 1, 1, 1, generator=g)) + 0.03 * torch.randn(x.shape, generator=g)
    return x.clamp(0, 1)


def finetune(name, seed, xr, yr, xs, ys):
    model = models.build(name); model.load_state_dict(torch.load(f"{RUNS}/{name}{TAG}_s{seed}.pt"))
    opt = torch.optim.AdamW(model.parameters(), lr=FT_LR, weight_decay=1e-4)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for it in range(FT_STEPS):
        ir = torch.randint(0, len(xr), (FT_BS // 2,), generator=g); isy = torch.randint(0, len(xs), (FT_BS // 2,), generator=g)
        x = torch.cat([augment(xr[ir], g), xs[isy].float() / 255]); labs = list(yr[ir.numpy()]) + list(ys[isy.numpy()])
        logit = model(x)
        tgt = torch.tensor([int(c) + 1 for s in labs for c in s]); tl = torch.tensor([len(s) for s in labs])
        loss = ctc(logit.log_softmax(-1).transpose(0, 1), tgt, torch.full((len(labs),), logit.shape[1], dtype=torch.long), tl)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    return model


def summarise(P, C, Y, D, F):
    out = dict(frame_acc=float(np.mean(P == Y)), per_display={}, n=int(len(Y)))
    maj = wei = 0
    for d in sorted(set(D)):
        m = D == d; o = np.argsort(F[m])
        p, c, y = P[m][o], C[m][o], Y[m][0]
        vm, vw = vote(p, c, False), vote(p, c, True)
        out["per_display"][d] = dict(label=y, n=int(m.sum()), frame_acc=float(np.mean(p == y)), majority=vm, weighted=vw)
        maj += vm == y; wei += vw == y
    out["display_majority"], out["display_weighted"], out["n_displays"] = int(maj), int(wei), len(set(D))
    out["macro_frame_acc"] = float(np.mean([v["frame_acc"] for v in out["per_display"].values()]))
    return out


if __name__ == "__main__":
    X, Y, D, F = load_real()
    print("real crops", len(Y), {d: int((D == d).sum()) for d in sorted(set(D))}, flush=True)
    syn = np.load(f"{DATA}/train{TAG}.npz")
    res = dict(n=int(len(Y)), displays={d: dict(label=LABEL[d], n=int((D == d).sum())) for d in sorted(set(D))},
               zero_shot={}, adapted={}, preds={})
    for name in PIPES:
        xin = to_input(name, X)
        # (a) zero-shot, three seeds
        zs = []
        for seed in SEEDS:
            model = models.build(name); model.load_state_dict(torch.load(f"{RUNS}/{name}{TAG}_s{seed}.pt"))
            P, C = predict(model, xin)
            zs.append(summarise(P, C, Y, D, F))
            if seed == 0:
                res["preds"][name + "_zero"] = dict(pred=P.tolist(), conf=C.tolist())
        res["zero_shot"][name] = zs
        print(name, "zero-shot frame acc", [round(z["frame_acc"], 3) for z in zs], flush=True)
        # (b) leave-one-display-out adaptation, seed 0
        key = {"hc": "HC"}.get(models.INPUT_KIND.get(name, "rgb"), "X")
        xs = syn[key][:6000]; xs = torch.from_numpy(xs[..., None] if xs.ndim == 3 else xs).permute(0, 3, 1, 2); ys = syn["Y"][:6000]
        P = np.empty(len(Y), dtype=object); C = np.zeros(len(Y))
        for d in sorted(set(D)):
            tr, te = D != d, D == d
            model = finetune(name, 0, xin[torch.from_numpy(tr)], Y[tr], xs, ys)
            P[te], C[te] = predict(model, xin[torch.from_numpy(te)])
            print("  ", name, "held-out", d, "frame acc", round(float(np.mean(P[te] == Y[te])), 3), flush=True)
        P = P.astype(str)
        res["adapted"][name] = summarise(P, C, Y, D, F)
        res["preds"][name + "_adapted"] = dict(pred=P.tolist(), conf=C.tolist())
        print(name, "adapted frame acc", round(res["adapted"][name]["frame_acc"], 3), flush=True)
    res["labels"] = Y.tolist(); res["display_of"] = D.tolist(); res["frame"] = F.tolist()
    os.makedirs(RES, exist_ok=True)
    json.dump(res, open(f"{RES}/real_case{TAG}.json", "w"), indent=1)
