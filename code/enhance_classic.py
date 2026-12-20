"""Hand-crafted enhancement module of the original three-stage system:
three colour-space views (inverted blue channel, inverted HLS lightness, YUV luminance),
each followed by CLAHE and a 3x3 sharpening filter; the view with the highest
contrast/clarity score is selected automatically."""
import cv2
import numpy as np

_clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(2, 8))
_sharp = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)


def views(rgb):
    b_inv = 255 - rgb[..., 2]
    l_inv = 255 - cv2.cvtColor(rgb, cv2.COLOR_RGB2HLS)[..., 1]
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2YUV)[..., 0]
    return [cv2.filter2D(_clahe.apply(v), -1, _sharp) for v in (b_inv, l_inv, y)]


def score(g):
    """Contrast gain x character clarity (RMS contrast x Laplacian energy)."""
    return float(g.std()) * float(cv2.Laplacian(g, cv2.CV_32F).var()) ** 0.5


def enhance_select(rgb):
    vs = views(rgb)
    return vs[int(np.argmax([score(v) for v in vs]))]


def enhance_stack(rgb):
    return np.stack(views(rgb), -1)


def batch(X, mode="select"):
    f = enhance_select if mode == "select" else enhance_stack
    return np.stack([f(x) for x in X])
