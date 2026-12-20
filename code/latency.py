"""Parameters, MACs and single-image CPU latency of every component (batch size 1)."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json, time
import numpy as np
import torch, torchvision
import models, enhance_classic as ec

torch.set_num_threads(2)
REP = 200


def timeit(f, rep=REP):
    for _ in range(10):
        f()
    t = []
    for _ in range(rep):
        t0 = time.perf_counter(); f(); t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t))


if __name__ == "__main__":
    out = {}
    x3, x1 = torch.rand(1, 3, 32, 192), torch.rand(1, 1, 32, 192)
    with torch.no_grad():
        for name, cfg in models.CONFIGS.items():
            m = models.build(name).eval()
            x = x1 if cfg.get("cin", 3) == 1 else x3
            out[name] = dict(params=models.count_params(m), macs=models.count_macs(m, x), ms=timeit(lambda: m(x)))
            if m.enh is not None:
                out[name]["enh_params"] = models.count_params(m.enh)
                out[name]["enh_ms"] = timeit(lambda: m.enh(x))
            print(name, out[name], flush=True)
        img = (np.random.rand(32, 192, 3) * 255).astype(np.uint8)
        out["hc_select_ms"] = timeit(lambda: ec.enhance_select(img))
        out["hc_stack_ms"] = timeit(lambda: ec.enhance_stack(img))
        # detection stages: architecture only (random weights; latency does not depend on the weights
        # except for the number of boxes entering NMS)
        det = torchvision.models.detection.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None,
                                                                          num_classes=91).eval()
        frame = [torch.rand(3, 720, 1280)]
        out["ssdlite_ms"] = timeit(lambda: det(frame), rep=30)
        out["ssdlite_params"] = models.count_params(det)
    out["threads"] = torch.get_num_threads()
    json.dump(out, open("../runs/latency.json", "w"), indent=1)
