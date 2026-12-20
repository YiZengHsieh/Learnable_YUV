"""Extra off-the-shelf OCR references.
(1) EasyOCR (English recogniser, digit allow-list, recognition on the whole crop) on the first 200 images of every
    SynLED-Bus test condition;  (2) Tesseract and EasyOCR on the curated real display crops.
Writes ../runs/ocr_extra.json."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json, re
import cv2
import numpy as np
import easyocr
import synled, enhance_classic as ec
from baselines_tesseract import ocr as tess
import real_eval

reader = easyocr.Reader(["en"], gpu=False, verbose=False)


def easy(rgb):
    big = cv2.resize(rgb, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    out = reader.recognize(big, allowlist="0123456789", detail=0)
    return re.sub(r"\D", "", "".join(out))


if __name__ == "__main__":
    res = dict(syn={}, real={})
    for c in synled.CONDITIONS:
        d = np.load(f"../data/test_{c}.npz")
        p = [easy(x) for x in d["X"][:200]]
        res["syn"][c] = float(np.mean(np.array(p) == d["Y"][:200]))
        print("easyocr", c, res["syn"][c], flush=True)
    X, Y, D, F = real_eval.load_real()
    pe = np.array([easy(x) for x in X])
    pt = np.array([tess(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)) for x in X])
    hv = []
    for x in X:
        r3 = [t for t in (tess(v) for v in ec.views(x)) if t]
        hv.append(max(r3, key=r3.count) if r3 else "")
    hv = np.array(hv)
    for k, p in [("easyocr", pe), ("tesseract_raw", pt), ("tesseract_hc_vote", hv)]:
        res["real"][k] = dict(frame_acc=float(np.mean(p == Y)), per_display={d: float(np.mean(p[D == d] == Y[D == d])) for d in sorted(set(D))},
                              pred=p.tolist())
        print(k, "real", res["real"][k]["frame_acc"], flush=True)
    json.dump(res, open("../runs/ocr_extra.json", "w"), indent=1)
