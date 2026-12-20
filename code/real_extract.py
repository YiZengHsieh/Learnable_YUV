"""Real-footage study, step 1: propose LED display tracks over the whole video for manual labelling.
Every 3rd frame: bright saturated LED-coloured pixels -> morphological closing -> candidate boxes that pass
a panel test (many small lit components on a dark background). Boxes are linked into tracks by centre distance.
One preview strip per track is written; the route number of each track is then labelled by hand
(real_labels.json) and unreadable or irrelevant tracks are discarded.
usage: python real_extract.py <video.mp4> <out_dir>"""
import json, os, shutil, sys
import cv2
import numpy as np

STEP, MINLEN, MAXGAP = 3, 5, 9
K_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 9))


def led_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((s > 90) & (v > 165) & ((h < 40) | (h > 140))).astype(np.uint8), v


def panel_ok(led, v):
    n, lab, st, _ = cv2.connectedComponentsWithStats(led, 8)
    areas = st[1:, cv2.CC_STAT_AREA]; areas = areas[areas >= 2]
    if len(areas) < 6 or led.sum() < 40:
        return False
    return (areas.max() / led.sum() < 0.5) and ((v < 100).mean() > 0.30)


def candidates(bgr):
    led, v = led_mask(bgr)
    led[:26] = 0; led[452:, :200] = 0                       # channel banner / watermark
    m = cv2.morphologyEx(led, cv2.MORPH_CLOSE, K_CLOSE)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if w < 34 or h < 9 or not (1.6 <= w / h <= 14):
            continue
        if panel_ok(led[y:y + h, x:x + w], v[y:y + h, x:x + w]):
            out.append((int(x), int(y), int(w), int(h)))
    return sorted(out, key=lambda b: -b[2] * b[3])[:4]


if __name__ == "__main__":
    video, out = sys.argv[1], sys.argv[2]
    for d in ("tracks", "tstrips"):
        shutil.rmtree(f"{out}/{d}", ignore_errors=True); os.makedirs(f"{out}/{d}")
    cap = cv2.VideoCapture(video)
    tracks, active, f = [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if f % STEP == 0:
            used = set()
            for b in candidates(frame):
                cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                best, bd = None, 1e9
                for t in active:
                    if id(t) in used:
                        continue
                    p = t["boxes"][-1]
                    d = np.hypot(cx - (p[0] + p[2] / 2), cy - (p[1] + p[3] / 2))
                    if d < bd and d < 45 + 0.5 * max(b[2], p[2]) and 0.5 < b[2] / p[2] < 2.0:
                        best, bd = t, d
                if best is None:
                    best = dict(frames=[], boxes=[], crops=[]); tracks.append(best); active.append(best)
                used.add(id(best))
                px, py = int(b[2] * 0.06) + 3, int(b[3] * 0.18) + 3
                best["frames"].append(f); best["boxes"].append(b)
                best["crops"].append(frame[max(b[1] - py, 0):b[1] + b[3] + py, max(b[0] - px, 0):b[0] + b[2] + px].copy())
            active = [t for t in active if f - t["frames"][-1] <= MAXGAP]
        f += 1
    keep = [t for t in tracks if len(t["frames"]) >= MINLEN]
    meta = []
    for k, t in enumerate(keep):
        os.makedirs(f"{out}/tracks/t{k:03d}")
        for fr, c in zip(t["frames"], t["crops"]):
            cv2.imwrite(f"{out}/tracks/t{k:03d}/f{fr:05d}.png", c)
        idx = np.linspace(0, len(t["crops"]) - 1, 6).astype(int)
        strip = np.concatenate([cv2.resize(t["crops"][i], (224, 56), interpolation=cv2.INTER_CUBIC) for i in idx], 1)
        cv2.rectangle(strip, (0, 0), (118, 13), (0, 0, 0), -1)
        cv2.putText(strip, f"t{k} {t['frames'][0] / 30:.0f}s n={len(t['frames'])} w={int(np.median([b[2] for b in t['boxes']]))}",
                    (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
        cv2.imwrite(f"{out}/tstrips/t{k:03d}.jpg", strip)
        meta.append(dict(track=k, frames=t["frames"], boxes=t["boxes"]))
    json.dump(meta, open(f"{out}/tracks.json", "w"))
    print("frames", f, "tracks", len(tracks), "kept", len(keep), "crops", sum(len(t["frames"]) for t in keep))
