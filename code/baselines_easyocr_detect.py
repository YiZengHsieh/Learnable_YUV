"""EasyOCR used as intended (CRAFT text detection + recognition, digit allow-list); detected boxes are read
left to right and their digits concatenated.  First 50 images of every SynLED-Bus test condition and all
curated real crops.  Writes ../runs/easyocr_detect.json."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json, re
import cv2
import numpy as np
import easyocr
import synled, real_eval

reader = easyocr.Reader(["en"], gpu=False, verbose=False)
N = 50


def read(rgb):
    big = cv2.resize(rgb, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    out = sorted(reader.readtext(big, allowlist="0123456789", detail=1), key=lambda o: min(p[0] for p in o[0]))
    return re.sub(r"\D", "", "".join(o[1] for o in out))


if __name__ == "__main__":
    res = dict(n=N, syn={}, real={})
    for c in synled.CONDITIONS:
        d = np.load(f"../data/test_{c}.npz")
        res["syn"][c] = float(np.mean(np.array([read(x) for x in d["X"][:N]]) == d["Y"][:N]))
        print(c, res["syn"][c], flush=True)
    X, Y, D, F = real_eval.load_real()
    p = np.array([read(x) for x in X])
    res["real"] = dict(frame_acc=float(np.mean(p == Y)), per_display={d: float(np.mean(p[D == d] == Y[D == d])) for d in sorted(set(D))}, pred=p.tolist())
    print("real", res["real"]["frame_acc"], flush=True)
    json.dump(res, open("../runs/easyocr_detect.json", "w"), indent=1)
