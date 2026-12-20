"""SynLED-Bus: procedural generator of bus LED destination-sign crops.

Each sample imitates the ROI produced by the second stage of the pipeline
(the LED display crop): a dot-matrix panel showing
    [destination (CJK)] [route number (1-4 digits)] [destination (CJK)]
followed by a physically motivated degradation chain (exposure, blooming,
veiling glare, motion blur, PWM/rolling-shutter flicker bands, low resolution,
sensor noise and JPEG compression).  The label is the route number only.
"""
import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

H, W = 32, 192            # final crop size fed to the recogniser
R, C = 16, 96             # LED rows / columns of the panel
S = 4                     # hi-res pixels per LED used while rendering

_FD = "/usr/share/fonts/truetype"
NUM_FONTS = [f for f in [
    f"{_FD}/dejavu/DejaVuSans-Bold.ttf",
    f"{_FD}/dejavu/DejaVuSansCondensed-Bold.ttf",
    f"{_FD}/dejavu/DejaVuSansMono-Bold.ttf",
    f"{_FD}/liberation/LiberationSans-Bold.ttf",
    f"{_FD}/liberation/LiberationSansNarrow-Bold.ttf",
    f"{_FD}/liberation/LiberationMono-Bold.ttf",
] if os.path.exists(f)]
CJK_FONTS = [f for f in [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Black.ttc",
] if os.path.exists(f)]
CJK_POOL = ("站市府台北中南新光三越科博館公園大學醫院火車捷運路橋東西山海港區國小民生"
            "忠孝仁愛信義和平松江內湖士林天母板橋永安景美木柵動物總木文化體育場")
LED_COLOURS = np.array([   # RGB
    [255, 150, 20], [255, 200, 30], [255, 60, 30], [60, 255, 80], [255, 240, 210]], np.float32) / 255.
CONDITIONS = ["clean", "lowlight", "bloom", "glare", "motion", "flicker", "lowres", "mixed"]

_font_cache = {}


def _font(path, size):
    k = (path, size)
    if k not in _font_cache:
        _font_cache[k] = ImageFont.truetype(path, size)
    return _font_cache[k]


def _glyph_grid(text, path, size, rows, squeeze=1.0):
    """Rasterise text to a binary dot grid with `rows` rows."""
    f = _font(path, size)
    l, t, r, b = f.getbbox(text)
    im = Image.new("L", (max(r - l, 1) + 2, rows * 2), 0)
    ImageDraw.Draw(im).text((1 - l, 0), text, fill=255, font=f)
    a = np.asarray(im)
    ys = np.where(a.max(1) > 0)[0]
    if len(ys) == 0:
        return np.zeros((rows, 2), np.uint8)
    a = a[ys[0]:ys[-1] + 1]
    h = min(a.shape[0], rows)
    w = max(int(round(a.shape[1] * squeeze * h / a.shape[0])), 2)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA)
    g = np.zeros((rows, w), np.uint8)
    y0 = (rows - h) // 2
    g[y0:y0 + h] = (a > 96).astype(np.uint8)
    return g


def render_clean(rng, number=None):
    """Return (hi-res linear-radiance float image HxWx3 in [0,1], LED mask, number string)."""
    if number is None:
        n = rng.choice([1, 2, 3, 4], p=[0.1, 0.3, 0.45, 0.15])
        number = "".join(str(rng.integers(0, 10)) for _ in range(n))
        if len(number) > 1 and number[0] == "0":
            number = str(rng.integers(1, 10)) + number[1:]
    gn = _glyph_grid(number, NUM_FONTS[rng.integers(len(NUM_FONTS))], int(rng.integers(15, 20)),
                     R, squeeze=rng.uniform(0.8, 1.0))
    cjk_font = CJK_FONTS[rng.integers(len(CJK_FONTS))]
    free = C - gn.shape[1] - 6
    cw = int(rng.integers(11, 14))
    kmax = max(free // cw, 0)
    k = int(rng.integers(0, kmax + 1)) if rng.random() > 0.1 else 0
    kl = int(rng.integers(0, k + 1))
    kr = k - kl

    def cjk(n):
        if n == 0:
            return np.zeros((R, 0), np.uint8)
        gs = []
        for _ in range(n):
            ch = CJK_POOL[rng.integers(len(CJK_POOL))]
            g = _glyph_grid(ch, cjk_font, 16, R)
            gs.append(cv2.resize(g, (cw - 1, R), interpolation=cv2.INTER_NEAREST))
            gs.append(np.zeros((R, 1), np.uint8))
        return np.concatenate(gs, 1)

    gl, gr = cjk(kl), cjk(kr)
    gap = np.zeros((R, int(rng.integers(2, 4))), np.uint8)
    row = np.concatenate([gl, gap, gn, gap, gr], 1)[:, :C]
    grid = np.zeros((R, C), np.uint8)
    x0 = int(rng.integers(0, C - row.shape[1] + 1))
    grid[:, x0:x0 + row.shape[1]] = row
    nx0 = x0 + gl.shape[1] + gap.shape[1]
    region = np.zeros((R, C), np.uint8)          # 1 where the route number lives
    region[:, nx0:nx0 + gn.shape[1]] = 1

    c_num = LED_COLOURS[rng.integers(len(LED_COLOURS))]
    c_dst = c_num if rng.random() < 0.5 else LED_COLOURS[rng.integers(len(LED_COLOURS))]
    inten = grid.astype(np.float32) * rng.uniform(0.75, 1.0, (R, C)).astype(np.float32)
    inten += (1 - grid) * rng.uniform(0.02, 0.07)               # unlit LEDs
    col = np.where(region[..., None] == 1, c_num, c_dst).astype(np.float32)
    led = inten[..., None] * col                                # R x C x 3
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) - (S - 1) / 2
    disc = np.clip(1.25 - np.sqrt(yy ** 2 + xx ** 2) / (S * 0.42), 0, 1)
    hi = np.repeat(np.repeat(led, S, 0), S, 1) * np.tile(disc, (R, C))[..., None]
    mask = np.repeat(np.repeat(grid, S, 0), S, 1).astype(np.float32)

    # panel + bezel + surrounding bus body (the ROI detector never crops perfectly)
    pt, pb = rng.integers(3, 14, 2)
    pl, pr = rng.integers(4, 28, 2)
    ph, pw = R * S + pt + pb, C * S + pl + pr
    body = rng.uniform(0.15, 0.8, 3).astype(np.float32)
    grad = np.linspace(rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0), pw, dtype=np.float32)[None, :, None]
    canvas = np.ones((ph, pw, 3), np.float32) * body * grad
    bz = int(rng.integers(1, 4))
    canvas[pt - bz:pt + R * S + bz, pl - bz:pl + C * S + bz] = rng.uniform(0.01, 0.05)
    canvas[pt:pt + R * S, pl:pl + C * S] = np.maximum(hi, 0.015)
    m = np.zeros((ph, pw), np.float32)
    m[pt:pt + R * S, pl:pl + C * S] = 1.0                       # panel area (for flicker / bloom)
    # mild perspective jitter
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    dst = src + rng.uniform(-0.03, 0.03, (4, 2)).astype(np.float32) * np.float32([pw * 0.5, ph])
    M = cv2.getPerspectiveTransform(src, dst)
    canvas = cv2.warpPerspective(canvas, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpPerspective(m, M, (pw, ph), flags=cv2.INTER_LINEAR)
    canvas = cv2.resize(canvas, (W * 2, H * 2), interpolation=cv2.INTER_AREA)
    m = cv2.resize(m, (W * 2, H * 2), interpolation=cv2.INTER_AREA)
    return canvas, m, number


# --------------------------------------------------------------------------- degradations
def _lowlight(x, m, s, rng):
    gain = 0.45 * (0.08 ** s)                      # 0.45 -> 0.036
    return x * gain, dict(noise=2.0 + 7.0 * s)


def _bloom(x, m, s, rng):
    led = x * m[..., None]
    hdr = led * (1.0 + 5.0 * s)
    sig = 2.0 + 5.0 * s
    halo = cv2.GaussianBlur(hdr, (0, 0), sig) * (0.6 + 0.9 * s)
    bg = x * (1 - m[..., None]) * 0.15             # night scene: surroundings are dark
    return bg + hdr + halo, dict(noise=3.0)


def _glare(x, m, s, rng):
    h, w = x.shape[:2]
    a = 0.30 + 0.50 * s
    cx, cy = rng.uniform(0, w), rng.uniform(0, h)
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    spot = np.exp(-(((xx - cx) / (w * 0.5)) ** 2 + ((yy - cy) / (h * 1.2)) ** 2))
    th = rng.uniform(-0.6, 0.6)
    streak = np.exp(-((((xx - cx) * np.sin(th) + (yy - cy) * np.cos(th)) / (3 + 6 * rng.random())) ** 2))
    veil = np.clip(0.75 * spot + 0.5 * streak + 0.25, 0, 1.2)[..., None] * np.float32([1.0, 0.98, 0.92])
    return x * (1 - a) + a * veil, dict(noise=2.0)


def _motion(x, m, s, rng):
    L = int(round(3 + 16 * s))
    k = np.zeros((L, L), np.float32)
    ang = rng.uniform(-18, 18)
    c = (L - 1) / 2
    dx, dy = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
    for t in np.linspace(-c, c, 2 * L):
        k[int(round(c + t * dy)), int(round(c + t * dx))] = 1
    return cv2.filter2D(x, -1, k / k.sum(), borderType=cv2.BORDER_REPLICATE), dict(noise=2.0)


def _flicker(x, m, s, rng):
    h = x.shape[0]
    prof = np.ones(h, np.float32)
    for _ in range(int(rng.integers(1, 3))):
        bh = int(round((2 + 6 * s) * (h / (R + 6.0))))
        y0 = int(rng.integers(0, max(h - bh, 1)))
        prof[y0:y0 + bh] *= 0.30 * (1 - s) + 0.02
    prof = cv2.GaussianBlur(prof[:, None], (1, 5), 0)[:, 0]
    f = 1 - m * (1 - prof[:, None])
    return x * f[..., None], dict(noise=2.0)


def _lowres(x, m, s, rng):
    f = 1.5 + 2.6 * s
    h, w = x.shape[:2]
    y = cv2.resize(x, (max(int(w / f), 8), max(int(h / f), 4)), interpolation=cv2.INTER_AREA)
    y = cv2.resize(y, (w, h), interpolation=cv2.INTER_LINEAR)
    return y, dict(noise=3.0 + 6.0 * s, jpeg=int(60 - 40 * s))


_DEG = dict(lowlight=_lowlight, bloom=_bloom, glare=_glare, motion=_motion, flicker=_flicker, lowres=_lowres)
_ORDER = ["flicker", "bloom", "glare", "motion", "lowlight", "lowres"]


def degrade(x, m, cond, s, rng):
    """x: linear radiance HxWx3; cond: name or list of (name, severity)."""
    if cond == "clean":
        ops = []
    elif cond == "mixed":
        names = rng.choice(list(_DEG), size=int(rng.integers(2, 4)), replace=False)
        ops = [(n, float(rng.uniform(0.25, 0.85)) * (0.5 + 0.5 * s)) for n in names]
    elif isinstance(cond, str):
        ops = [(cond, s)]
    else:
        ops = list(cond)
    ops.sort(key=lambda o: _ORDER.index(o[0]))
    noise, jpeg = 1.5, None
    for n, sv in ops:
        x, meta = _DEG[n](x, m, sv, rng)
        noise = max(noise, meta.get("noise", 0))
        jpeg = meta.get("jpeg", jpeg)
    x = np.clip(x, 0, 1) ** (1 / 2.2)                               # camera gamma
    x = cv2.resize(x, (W, H), interpolation=cv2.INTER_AREA) * 255.0
    x = x + rng.normal(0, noise, x.shape).astype(np.float32)        # read noise
    x = np.clip(x, 0, 255).astype(np.uint8)
    if jpeg is None and rng.random() < 0.3:
        jpeg = int(rng.integers(50, 95))
    if jpeg is not None:
        ok, buf = cv2.imencode(".jpg", x[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(jpeg)])
        x = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].copy()
    return x


def sample(rng, cond="train", s=None, number=None):
    x, m, number = render_clean(rng, number)
    if cond == "train":
        if rng.random() < 0.12:
            img = degrade(x, m, "clean", 0, rng)
        else:
            names = rng.choice(list(_DEG), size=int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15])), replace=False)
            img = degrade(x, m, [(n, float(rng.uniform(0, 1))) for n in names], 0, rng)
    else:
        if s is None:
            s = float(rng.uniform(0.5, 1.0))
        img = degrade(x, m, cond, s, rng)
    return img, number


def make_set(n, cond, seed, s=None):
    rng = np.random.default_rng(seed)
    X = np.zeros((n, H, W, 3), np.uint8)
    Y = []
    for i in range(n):
        X[i], lab = sample(rng, cond, s)
        Y.append(lab)
    return X, np.array(Y)


def make_sequences(n, k, seed):
    """Approach sequences: the same sign observed in k consecutive frames while the bus
    approaches (resolution improves from far to near; each frame is independently degraded)."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, k, H, W, 3), np.uint8)
    Y = []
    for i in range(n):
        x, m, number = render_clean(rng)
        base = rng.choice(list(_DEG), size=int(rng.integers(1, 3)), replace=False)   # scene condition
        base = [b for b in base if b != "lowres"]
        sev = {b: float(rng.uniform(0.45, 0.95)) for b in base}
        for t in range(k):
            far = 1.0 - t / max(k - 1, 1)                       # 1 = far, 0 = near
            ops = [(b, float(np.clip(sev[b] + rng.normal(0, 0.12), 0, 1))) for b in base]
            ops.append(("lowres", float(np.clip(0.25 + 0.75 * far + rng.normal(0, 0.08), 0, 1))))
            if rng.random() < 0.35 and "motion" not in sev:
                ops.append(("motion", float(rng.uniform(0.2, 0.8))))
            X[i, t] = degrade(x, m, ops, 0, rng)
        Y.append(number)
    return X, np.array(Y)


# --------------------------------------------------------------------------- layout-randomised panels (v2)
# Added after inspecting real Taipei bus footage: real displays show the route number much larger than the
# destination text, at the left or right end, often next to two rows of small text or a colour prefix
# (e.g. a stacked CJK/Latin pair before the number), and the panels have aspect ratios of roughly 2.5:1 to 6:1.
PREFIX = ["紅", "藍", "綠", "棕", "橘", "小", "幹", "R", "BL", "G", "BR", "F"]
LATIN = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"


def _text_rows(rng, rows, width, font, latin=False):
    """One row of small destination text (CJK or Latin), `rows` LED rows high and `width` columns wide."""
    out = np.zeros((rows, width), np.uint8)
    x = int(rng.integers(0, 3))
    while x < width - 4:
        if latin:
            w = "".join(LATIN[rng.integers(len(LATIN))] for _ in range(int(rng.integers(3, 8))))
            g = _glyph_grid(w, NUM_FONTS[rng.integers(len(NUM_FONTS))], rows, rows, squeeze=0.8)
        else:
            g = _glyph_grid(CJK_POOL[rng.integers(len(CJK_POOL))], font, max(rows, 9), rows)
            g = cv2.resize(g, (max(int(rows * rng.uniform(0.85, 1.05)), 5), rows), interpolation=cv2.INTER_NEAREST)
        if x + g.shape[1] > width:
            break
        out[:, x:x + g.shape[1]] = g
        x += g.shape[1] + int(rng.integers(1, 4))
    return out


def render_clean_v2(rng, number=None):
    if rng.random() < 0.3:
        return render_clean(rng, number)
    if number is None:
        n = rng.choice([1, 2, 3, 4], p=[0.15, 0.3, 0.45, 0.10])
        number = "".join(str(rng.integers(0, 10)) for _ in range(n))
        if len(number) > 1 and number[0] == "0":
            number = str(rng.integers(1, 10)) + number[1:]
    rows = int(rng.choice([16, 20, 24, 32]))
    cols = int(rows * rng.uniform(2.6, 6.0))
    font = CJK_FONTS[rng.integers(len(CJK_FONTS))]
    # big route number spanning (almost) the full panel height
    nh = int(rows * rng.uniform(0.6, 1.0))
    gn = _glyph_grid(number, NUM_FONTS[rng.integers(len(NUM_FONTS))], nh + 4, nh, squeeze=rng.uniform(0.7, 1.0))
    if rng.random() < 0.4:
        gn = cv2.dilate(gn, np.ones((1, 2), np.uint8))
    num = np.zeros((rows, gn.shape[1]), np.uint8)
    y0 = int(rng.integers(0, rows - nh + 1)); num[y0:y0 + nh] = gn
    parts, region_start = [], 0
    if rng.random() < 0.3:                                        # colour / line prefix, single or stacked
        ph = rows // 2 if rng.random() < 0.6 else int(rows * 0.8)
        pre = np.zeros((rows, ph + 2), np.uint8)
        for r in range(rows // ph):
            ch = PREFIX[rng.integers(len(PREFIX))]
            g = _glyph_grid(ch, font if ord(ch[0]) > 255 else NUM_FONTS[rng.integers(len(NUM_FONTS))], max(ph, 9), ph)
            g = g[:, :ph + 2]
            pre[r * ph:r * ph + ph, :g.shape[1]] = g
        parts.append(pre)
    region_start = sum(p.shape[1] for p in parts)
    parts.append(num)
    rest = cols - sum(p.shape[1] for p in parts) - 3
    if rest > 12:
        k = int(rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20]))       # rows of destination text
        rh = rows // k
        txt = np.zeros((rows, rest), np.uint8)
        for r in range(k):
            hh = max(int(rh * rng.uniform(0.75, 0.95)), 6)
            txt[r * rh:r * rh + hh] = _text_rows(rng, hh, rest, font, latin=(rng.random() < 0.25))
        parts.append(np.zeros((rows, 3), np.uint8)); parts.append(txt)
    grid = np.concatenate(parts, 1)[:, :max(cols, num.shape[1] + region_start)]
    number_left = rng.random() < 0.75
    region = np.zeros_like(grid); region[:, region_start:region_start + num.shape[1]] = 1
    if not number_left:
        grid, region = grid[:, ::-1][:, ::-1], region                # keep reading order; move the block instead
        nb = grid[:, :region_start + num.shape[1]]; tb = grid[:, region_start + num.shape[1]:]
        grid = np.concatenate([tb, nb], 1); region = np.zeros_like(grid); region[:, tb.shape[1] + region_start:] = 1
    c_num = LED_COLOURS[rng.integers(len(LED_COLOURS))]
    c_dst = c_num if rng.random() < 0.5 else LED_COLOURS[rng.integers(len(LED_COLOURS))]
    inten = grid.astype(np.float32) * rng.uniform(0.75, 1.0, grid.shape).astype(np.float32) + (1 - grid) * rng.uniform(0.02, 0.07)
    led = inten[..., None] * np.where(region[..., None] == 1, c_num, c_dst).astype(np.float32)
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32) - (S - 1) / 2
    disc = np.clip(1.25 - np.sqrt(yy ** 2 + xx ** 2) / (S * 0.42), 0, 1)
    hi = np.repeat(np.repeat(led, S, 0), S, 1) * np.tile(disc, grid.shape)[..., None]
    hi = cv2.resize(hi, (C * S, R * S), interpolation=cv2.INTER_AREA)   # any panel aspect -> canonical panel size
    pt, pb = rng.integers(3, 14, 2); pl, pr = rng.integers(4, 28, 2)
    ph, pw = R * S + pt + pb, C * S + pl + pr
    body = rng.uniform(0.15, 0.8, 3).astype(np.float32)
    grad = np.linspace(rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.0), pw, dtype=np.float32)[None, :, None]
    canvas = np.ones((ph, pw, 3), np.float32) * body * grad
    bz = int(rng.integers(1, 4))
    canvas[pt - bz:pt + R * S + bz, pl - bz:pl + C * S + bz] = rng.uniform(0.01, 0.05)
    canvas[pt:pt + R * S, pl:pl + C * S] = np.maximum(hi, 0.015)
    m = np.zeros((ph, pw), np.float32); m[pt:pt + R * S, pl:pl + C * S] = 1.0
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    dst = src + rng.uniform(-0.03, 0.03, (4, 2)).astype(np.float32) * np.float32([pw * 0.5, ph])
    M = cv2.getPerspectiveTransform(src, dst)
    canvas = cv2.warpPerspective(canvas, M, (pw, ph), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpPerspective(m, M, (pw, ph), flags=cv2.INTER_LINEAR)
    return cv2.resize(canvas, (W * 2, H * 2), interpolation=cv2.INTER_AREA), cv2.resize(m, (W * 2, H * 2), interpolation=cv2.INTER_AREA), number


def make_set_v2(n, seed):
    """Training-style set (random degradations) with layout-randomised panels."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, H, W, 3), np.uint8); Y = []
    for i in range(n):
        x, m, lab = render_clean_v2(rng)
        if rng.random() < 0.15:
            X[i] = degrade(x, m, "clean", 0, rng)
        else:
            names = rng.choice(list(_DEG), size=int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15])), replace=False)
            X[i] = degrade(x, m, [(nm, float(rng.uniform(0, 0.8))) for nm in names], 0, rng)
        Y.append(lab)
    return X, np.array(Y)
