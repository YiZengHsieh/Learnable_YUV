"""Real-footage case study, step 2: crop the LED display in hand-picked video segments.
Segments (time range, search window, route-number label) were chosen by inspecting the video;
inside each window the LED panel is localised on every 3rd frame by a colour heuristic
(bright saturated red/orange/amber/magenta pixels, morphological closing, largest component).
usage: python real_segments.py <video.mp4> <out_dir>"""
import json, os, sys
import cv2
import numpy as np

# name: (t_start, t_end, (x0, y0, x1, y1) search window, label, view)
SEGMENTS = {
    "s01_226_side":   (4.5, 14.0, (150, 100, 700, 340), "226", "side"),
    "s02_62_front":   (33.0, 49.5, (230, 100, 720, 235), "62", "front"),
    "s03_223_side_a": (289.0, 304.5, (100, 20, 620, 240), "223", "side"),
    "s03_223_side_b": (313.0, 317.5, (100, 20, 620, 240), "223", "side"),
    "s04_857_front":  (355.5, 363.5, (100, 70, 560, 180), "857", "front"),
    "s05_579_front":  (385.0, 389.5, (100, 20, 640, 140), "579", "front"),
    "s06_260_side":   (419.8, 422.0, (60, 10, 330, 150), "260", "side"),
    "s07_620_side":   (553.0, 576.0, (60, 150, 800, 330), "620", "side"),
    "s08_15_side":    (591.0, 612.5, (40, 60, 840, 330), "15", "side"),
    "s09_7_front":    (629.0, 642.5, (200, 10, 760, 140), "7", "front"),
    "s10_7_side":     (644.5, 648.5, (40, 40, 760, 200), "7", "side"),
    "s11_12_side":    (334.0, 339.5, (100, 120, 560, 260), "12", "side"),
}
# per-segment overrides of the panel filter: (min saturation, min dark fraction, min LED fill)
FILTER = {"s01_226_side": (90, 0.20, 0.03), "s03_223_side_a": (90, 0.10, 0.05), "s03_223_side_b": (90, 0.10, 0.05),
          "s04_857_front": (45, 0.20, 0.04)}
STEP = 3
K_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (45, 15))


def locate(bgr, win, smin=90, dmin=0.30, fmin=0.06):
    x0, y0, x1, y1 = win
    roi = bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    led = ((s > smin) & (v > 165) & ((h < 40) | (h > 140))).astype(np.uint8)
    m = cv2.morphologyEx(led, cv2.MORPH_CLOSE, K_CLOSE)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    best, score = None, 0
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        if w < 40 or hh < 10 or w / hh < 1.8:
            continue
        cnt = int(led[y:y + hh, x:x + w].sum())
        dark = float((v[y:y + hh, x:x + w] < 110).mean())
        fill = cnt / float(w * hh)
        if dark < dmin or fill < fmin or cnt < 120:   # LED panels: lit dots on a dark background
            continue
        if cnt > score:
            best, score = (int(x0 + x), int(y0 + y), int(w), int(hh)), cnt
    return best


if __name__ == "__main__":
    video, out = sys.argv[1], sys.argv[2]
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    meta = {k: dict(label=v[3], view=v[4], frames=[], boxes=[]) for k, v in SEGMENTS.items()}
    for k in SEGMENTS:
        os.makedirs(f"{out}/roi/{k}", exist_ok=True)
    f = 0
    last = max(v[1] for v in SEGMENTS.values())
    while True:
        ok, frame = cap.read()
        if not ok or f / fps > last + 1:
            break
        t = f / fps
        if f % STEP == 0:
            for k, (a, b, win, lab, view) in SEGMENTS.items():
                if a <= t <= b:
                    box = locate(frame, win, *FILTER.get(k, (90, 0.30, 0.06)))
                    if box is None:
                        continue
                    x, y, w, hh = box
                    px, py = int(w * 0.05) + 3, int(hh * 0.15) + 3
                    crop = frame[max(y - py, 0):y + hh + py, max(x - px, 0):x + w + px]
                    cv2.imwrite(f"{out}/roi/{k}/f{f:05d}.png", crop)
                    meta[k]["frames"].append(f); meta[k]["boxes"].append(box)
        f += 1
    json.dump(meta, open(f"{out}/segments.json", "w"), indent=1)
    for k, m in meta.items():
        print(k, m["label"], len(m["frames"]), "crops")
