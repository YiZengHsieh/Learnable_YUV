"""Confidence analysis of the proposed recogniser: is the decoding confidence usable to reject wrong readings?
Two confidences are compared, before and after temperature scaling (T fitted on the synthetic validation set):
  all   : geometric mean of the frame-wise maximum posterior over all T frames (used for voting in the paper)
  emit  : geometric mean over the frames that emit a digit (non-blank arg-max) only
Reported: accuracy, expected calibration error (10 bins) and AUROC for separating correct from wrong readings,
on the pooled SynLED-Bus test set (model `proposed`, seed 0) and on the real crops (model `proposed_v2`).
Writes ../results/calibration.json."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json
import numpy as np
import torch
import models, synled, real_eval

torch.set_num_threads(2)


@torch.no_grad()
def logits(model, x):
    model.eval()
    return torch.cat([model(x[i:i + 500].float() / 255) for i in range(0, len(x), 500)])


def decode(lg, T=1.0):
    p = (lg / T).softmax(-1); mx, idx = p.max(-1)
    pred, _ = models.ctc_greedy(lg)
    lm = mx.clamp_min(1e-6).log()
    c_all = lm.mean(1).exp().numpy()
    nb = (idx != 0).float()
    c_emit = torch.where(nb.sum(1) > 0, ((lm * nb).sum(1) / nb.sum(1).clamp_min(1)).exp(), torch.zeros(len(lg))).numpy()
    return np.array(pred), c_all, c_emit


def ece(conf, ok, bins=10):
    e = 0.0
    for a in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf > a) & (conf <= a + 1 / bins)
        if m.any():
            e += m.mean() * abs(ok[m].mean() - conf[m].mean())
    return float(e)


def auroc(conf, ok):
    pos, neg = conf[ok], conf[~ok]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def report(lg, y, T):
    out = {}
    for name, t in [("raw", 1.0), ("scaled", T)]:
        pred, ca, ce = decode(lg, t); ok = pred == y
        out[name] = dict(acc=float(ok.mean()), T=float(t))
        for k, c in [("all", ca), ("emit", ce)]:
            out[name][k] = dict(ece=ece(c, ok), auroc=auroc(c, ok), conf_correct=float(c[ok].mean()) if ok.any() else None,
                                conf_wrong=float(c[~ok].mean()) if (~ok).any() else None)
    pred, ca, ce = decode(lg, T); ok = pred == y
    out["selective"] = {f"{tau:.2f}": dict(coverage=float((ce >= tau).mean()),
                                            acc=float(ok[ce >= tau].mean()) if (ce >= tau).any() else None)
                        for tau in (0.80, 0.90, 0.95)}
    return out


def fit_T(lg, y):
    grid = np.linspace(0.5, 6.0, 56)
    return float(grid[int(np.argmin([ece(decode(lg, t)[2], decode(lg, t)[0] == y) for t in grid]))])


def to_t(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2)


if __name__ == "__main__":
    res = {}
    val = np.load("../data/val.npz")
    # synthetic: proposed, seed 0
    m = models.build("proposed"); m.load_state_dict(torch.load("../runs/proposed_s0.pt"))
    T = fit_T(logits(m, to_t(val["X"])), val["Y"])
    X = np.concatenate([np.load(f"../data/test_{c}.npz")["X"] for c in synled.CONDITIONS])
    Y = np.concatenate([np.load(f"../data/test_{c}.npz")["Y"] for c in synled.CONDITIONS])
    res["synthetic"] = report(logits(m, to_t(X)), Y, T)
    # real: proposed trained on the layout-randomised set
    m = models.build("proposed"); m.load_state_dict(torch.load("../runs/proposed_v2_s0.pt"))
    T2 = fit_T(logits(m, to_t(val["X"])), val["Y"])
    Xr, Yr, D, F = real_eval.load_real()
    res["real"] = report(logits(m, to_t(Xr)), Yr, T2)
    json.dump(res, open("../results/calibration.json", "w"), indent=1)
    print(json.dumps(res, indent=1))
