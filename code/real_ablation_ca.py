"""Coordinate-attention ablation on the real crops: zero-shot accuracy of the layout-randomised (v2) models
with and without coordinate attention (seed 0).  Writes ../results/real_ablation_ca.json."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json
import numpy as np
import torch
import models, real_eval

if __name__ == "__main__":
    torch.set_num_threads(2)
    X, Y, D, F = real_eval.load_real()
    res = {}
    for name in ("proposed", "abl_noca"):
        m = models.build(name); m.load_state_dict(torch.load(f"../runs/{name}_v2_s0.pt"))
        p, c = real_eval.predict(m, real_eval.to_input(name, X))
        ok = p == Y
        res[name] = dict(frame_acc=float(ok.mean()), n_correct=int(ok.sum()), params=models.count_params(m),
                         per_display={d: float(ok[D == d].mean()) for d in sorted(set(D))},
                         display_vote_correct=int(sum(real_eval.vote(p[D == d], c[D == d], True) == Y[D == d][0] for d in sorted(set(D)))),
                         ok=ok.tolist())
        print(name, res[name]["frame_acc"], res[name]["n_correct"], res[name]["display_vote_correct"], flush=True)
    a, b = np.array(res["proposed"]["ok"]), np.array(res["abl_noca"]["ok"])
    res["discordant"] = dict(only_with_ca=int((a & ~b).sum()), only_without_ca=int((~a & b).sum()))
    print(res["discordant"])
    json.dump(res, open("../results/real_ablation_ca.json", "w"), indent=1)
