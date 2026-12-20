"""Run every trained pipeline on all test splits and store predictions + confidences.
usage: python evaluate.py            (all runs found in ../runs)"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import glob, os, re
import numpy as np
import torch
import models, synled
from make_data import SWEEP, LEVELS

DATA, RUNS = "../data", "../runs"
torch.set_num_threads(2)
SPLITS = [f"test_{c}" for c in synled.CONDITIONS] + [f"sweep_{c}_{j}" for c in SWEEP for j in range(len(LEVELS))] + ["seq"]
_cache = {}


def data(split):
    if split not in _cache:
        d = np.load(f"{DATA}/{split}.npz")
        _cache[split] = {k: d[k] for k in ("X", "HC", "HC3", "Y")}
    return _cache[split]


@torch.no_grad()
def predict(model, x):
    x = x[..., None] if x.ndim == 3 else x
    x = torch.from_numpy(x).permute(0, 3, 1, 2)
    P, C = [], []
    for i in range(0, len(x), 500):
        p, c = models.ctc_greedy(model(x[i:i + 500].float() / 255))
        P += p; C += c
    return np.array(P), np.array(C, np.float32)


if __name__ == "__main__":
    for pt in sorted(glob.glob(f"{RUNS}/*_s*.pt")):
        name, seed = re.match(r"(.+)_s(\d+)\.pt", os.path.basename(pt)).groups()
        out = f"{RUNS}/pred_{name}_s{seed}.npz"
        if os.path.exists(out):
            continue
        model = models.build(name); model.load_state_dict(torch.load(pt)); model.eval()
        key = {"hc": "HC", "hc3": "HC3"}.get(models.INPUT_KIND.get(name, "rgb"), "X")
        res = {}
        for sp in SPLITS:
            x = data(sp)[key]
            if sp == "seq":
                x = x.reshape(-1, *x.shape[2:])
            res[f"{sp}__pred"], res[f"{sp}__conf"] = predict(model, x)
        np.savez(out, **res)
        acc = np.mean([np.mean(res[f"test_{c}__pred"] == data(f"test_{c}")["Y"]) for c in synled.CONDITIONS])
        print(name, seed, "mean test acc", round(float(acc), 4), flush=True)
