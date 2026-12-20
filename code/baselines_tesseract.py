"""Off-the-shelf OCR reference: Tesseract (digits whitelist) on raw crops, on the selected
hand-crafted view, and on all three hand-crafted views with a majority vote over the non-empty
readings (the voting rule of the original prototype).  First N_PER images of every test condition."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json, subprocess, re
import cv2
import numpy as np
import synled

N_PER, DATA, OUT = 200, "../data", "../runs/tesseract.json"


def ocr(gray):
    big = cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".png", big)
    r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "7", "-c", "tessedit_char_whitelist=0123456789"],
                       input=buf.tobytes(), capture_output=True)
    return re.sub(r"\D", "", r.stdout.decode(errors="ignore"))


if __name__ == "__main__":
    res = {}
    for c in synled.CONDITIONS:
        d = np.load(f"{DATA}/test_{c}.npz")
        y = d["Y"][:N_PER]
        raw = [ocr(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)) for x in d["X"][:N_PER]]
        hc = [ocr(x) for x in d["HC"][:N_PER]]
        hcv = []
        for x in d["HC3"][:N_PER]:
            r3 = [t for t in (ocr(x[..., k]) for k in range(3)) if t]
            hcv.append(max(r3, key=r3.count) if r3 else "")
        res[c] = dict(n=int(N_PER), raw=float(np.mean(np.array(raw) == y)), hc=float(np.mean(np.array(hc) == y)),
                      hc_vote=float(np.mean(np.array(hcv) == y)))
        print(c, res[c], flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
