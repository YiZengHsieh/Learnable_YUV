"""Convergence check: evaluate the 18-epoch models (seed 0) on the eight SynLED-Bus test conditions and
compare them with the 6-epoch models of the same seed.  Writes ../results/convergence.json."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json
import numpy as np
import torch
import models, synled

KEY = {"hc": "HC", "hc3": "HC3"}


@torch.no_grad()
def run(name, tag):
    m = models.build(name); m.load_state_dict(torch.load(f"../runs/{name}{tag}_s0.pt")); m.eval()
    out = {}
    for c in synled.CONDITIONS:
        d = np.load(f"../data/test_{c}.npz")
        x = d[KEY.get(models.INPUT_KIND.get(name, "rgb"), "X")]
        x = torch.from_numpy(x[..., None] if x.ndim == 3 else x).permute(0, 3, 1, 2)
        p = []
        for i in range(0, len(x), 250):
            p += models.ctc_greedy(m(x[i:i + 250].float() / 255))[0]
        out[c] = (np.array(p) == d["Y"])
    return out


if __name__ == "__main__":
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    res, ok = {}, {}
    for name in ("crnn_raw", "crnn_hc", "proposed"):
        for tag, ep in (("", 6), ("_e18", 18)):
            o = run(name, tag); ok[name, ep] = np.concatenate([o[c] for c in synled.CONDITIONS])
            hist = json.load(open(f"../runs/{name}{tag}_s0.json"))
            res[f"{name}_{ep}"] = dict(mean=float(np.mean([o[c].mean() for c in synled.CONDITIONS])),
                                       per_condition={c: float(o[c].mean()) for c in synled.CONDITIONS},
                                       val_acc=[h["val_acc"] for h in hist])
            print(name, ep, round(res[f"{name}_{ep}"]["mean"] * 100, 2), flush=True)
    for a, b in (("proposed", "crnn_raw"), ("proposed", "crnn_hc")):          # paired bootstrap at 18 epochs
        d = ok[a, 18].astype(float) - ok[b, 18].astype(float)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        res[f"diff18_{a}_vs_{b}"] = dict(diff=float(d.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
        print(a, b, res[f"diff18_{a}_vs_{b}"])
    json.dump(res, open("../results/convergence.json", "w"), indent=1)
