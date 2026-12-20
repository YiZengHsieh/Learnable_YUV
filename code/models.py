"""Models: FCE-LED enhancement front-end, GS-CA-Former recogniser, CRNN baseline."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 11  # CTC blank + 10 digits


class ConvBNAct(nn.Sequential):
    def __init__(self, c1, c2, k=3, s=1, g=1, act=True):
        super().__init__(nn.Conv2d(c1, c2, k, s, k // 2, groups=g, bias=False), nn.BatchNorm2d(c2),
                         nn.Hardswish() if act else nn.Identity())


class GSConv(nn.Module):
    """Dense conv to c2/2 + depth-wise conv on the result, concatenation and channel shuffle."""

    def __init__(self, c1, c2, s=1):
        super().__init__()
        self.cv1 = ConvBNAct(c1, c2 // 2, 3, s)
        self.cv2 = ConvBNAct(c2 // 2, c2 // 2, 5, 1, g=c2 // 2)

    def forward(self, x):
        x1 = self.cv1(x)
        y = torch.cat([x1, self.cv2(x1)], 1)
        b, c, h, w = y.shape
        return y.view(b, 2, c // 2, h, w).transpose(1, 2).reshape(b, c, h, w)


class CoordAtt(nn.Module):
    """Coordinate attention: direction-aware pooling along H and W."""

    def __init__(self, c, r=8):
        super().__init__()
        m = max(8, c // r)
        self.cv = ConvBNAct(c, m, 1)
        self.fh, self.fw = nn.Conv2d(m, c, 1), nn.Conv2d(m, c, 1)

    def forward(self, x):
        h, w = x.shape[2:]
        y = self.cv(torch.cat([x.mean(3, keepdim=True), x.mean(2, keepdim=True).transpose(2, 3)], 2))
        yh, yw = y.split([h, w], 2)
        return x * torch.sigmoid(self.fh(yh)) * torch.sigmoid(self.fw(yw.transpose(2, 3)))


class FCEEnhance(nn.Module):
    """Frequency-Colour-Edge aware enhancement in the YUV space (task-driven, trained with CTC).

    frequency: Y = base + detail; adaptive gamma/gain on the base, spatially varying detail gain
    colour   : chroma-saliency map from (U, V, |UV|) that marks self-emissive LED pixels
    edge     : fixed Sobel responses of the corrected luminance refined by one 3x3 conv
    Output   : 3-channel tensor [enhanced luminance, chroma saliency, edge map].
    """

    def __init__(self, freq=True, colour=True, edge=True):
        super().__init__()
        self.freq, self.colour, self.edge = freq, colour, edge
        if freq:
            self.glob = nn.Sequential(nn.Linear(3 * 4 * 12 * 2, 32), nn.Hardswish(), nn.Linear(32, 3))
            self.det = nn.Sequential(nn.Conv2d(2, 8, 3, padding=1), nn.Hardswish(), nn.Conv2d(8, 1, 3, padding=1))
            nn.init.zeros_(self.glob[-1].weight); nn.init.zeros_(self.glob[-1].bias)
        if colour:
            self.chroma = nn.Sequential(nn.Conv2d(3, 8, 1), nn.Hardswish(), nn.Conv2d(8, 1, 3, padding=1))
            self.lam = nn.Parameter(torch.tensor(0.5))
        if edge:
            sob = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 4
            self.register_buffer("sobel", torch.stack([sob, sob.t()])[:, None])
            self.eref = nn.Conv2d(3, 1, 3, padding=1)
            self.mu = nn.Parameter(torch.tensor(0.2))

    def forward(self, rgb, return_parts=False):
        r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
        y = 0.299 * r + 0.587 * g + 0.114 * b
        u = -0.147 * r - 0.289 * g + 0.436 * b
        v = 0.615 * r - 0.515 * g - 0.100 * b
        if self.freq:
            base = F.avg_pool2d(F.pad(y, (4, 4, 4, 4), mode="replicate"), 9, 1)
            det = y - base
            yuv = torch.cat([y, u, v], 1)
            st = torch.cat([F.adaptive_avg_pool2d(yuv, (4, 12)), F.adaptive_max_pool2d(yuv, (4, 12))], 1)
            p = self.glob(st.flatten(1))
            gamma = torch.exp(1.2 * torch.tanh(p[:, 0])).view(-1, 1, 1, 1)      # 0.30 .. 3.3
            gain = torch.exp(2.5 * torch.tanh(p[:, 1])).view(-1, 1, 1, 1)       # 0.08 .. 12
            kd = F.softplus(p[:, 2]).view(-1, 1, 1, 1)
            alpha = 1 + kd * torch.tanh(self.det(torch.cat([det * gain, base], 1)))
            yf = gain * (base.clamp_min(1e-4) ** gamma + alpha * det)
        else:
            yf = y
        parts = [yf]
        sal = edge = torch.zeros_like(y)
        if self.colour:
            sal = torch.sigmoid(self.chroma(torch.cat([u, v, torch.sqrt(u * u + v * v + 1e-6)], 1) * 4))
        if self.edge:
            gxy = F.conv2d(F.pad(yf, (1, 1, 1, 1), mode="replicate"), self.sobel)
            mag = torch.sqrt((gxy ** 2).sum(1, keepdim=True) + 1e-6)
            edge = F.relu(self.eref(torch.cat([gxy, mag], 1)))
        yhat = yf * (1 + (self.lam * sal if self.colour else 0)) + (self.mu * edge if self.edge else 0)
        out = torch.cat([yhat, sal, edge], 1)
        return (out, dict(y=y, yf=yf, sal=sal, edge=edge, yhat=yhat)) if return_parts else out


class PosEnc(nn.Module):
    def __init__(self, d, n=64):
        super().__init__()
        self.pe = nn.Parameter(torch.zeros(1, n, d)); nn.init.trunc_normal_(self.pe, std=0.02)

    def forward(self, x):
        return x + self.pe[:, :x.shape[1]]


class Recogniser(nn.Module):
    """conv='gs' | 'std'; seq='mhsa' | 'gru' | 'none'; ca: coordinate attention on/off."""

    def __init__(self, cin=3, conv="gs", ca=True, seq="mhsa", d=128):
        super().__init__()
        blk = GSConv if conv == "gs" else (lambda a, b, s=1: ConvBNAct(a, b, 3, s))
        att = (lambda c: CoordAtt(c)) if ca else (lambda c: nn.Identity())
        self.stem = ConvBNAct(cin, 24, 3, 2)                                   # 16 x 96
        self.s1 = nn.Sequential(blk(24, 48, 2), blk(48, 48))                   # 8 x 48
        self.s2 = nn.Sequential(blk(48, 96, (2, 1)), blk(96, 96), att(96))     # 4 x 48
        self.s3 = nn.Sequential(blk(96, d, (2, 1)), att(d))                    # 2 x 48
        self.squeeze = nn.Sequential(nn.Conv2d(d, d, (2, 1), bias=False), nn.BatchNorm2d(d), nn.Hardswish())
        self.seq_type = seq
        if seq == "mhsa":
            self.pos = PosEnc(d)
            self.seq = nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
        elif seq == "gru":
            self.seq = nn.GRU(d, d // 2, batch_first=True, bidirectional=True)
        self.head = nn.Linear(d, NUM_CLASSES)

    def forward(self, x):
        f = self.squeeze(self.s3(self.s2(self.s1(self.stem(x))))).squeeze(2).transpose(1, 2)   # B x T x d
        if self.seq_type == "mhsa":
            f = self.seq(self.pos(f))
        elif self.seq_type == "gru":
            f = self.seq(f)[0]
        return self.head(f)                                                    # B x T x 11


class Pipeline(nn.Module):
    """enh: 'none' (raw RGB / pre-computed hand-crafted input) or 'fce' (learned)."""

    def __init__(self, enh="fce", cin=3, freq=True, colour=True, edge=True, conv="gs", ca=True, seq="mhsa"):
        super().__init__()
        self.enh = FCEEnhance(freq, colour, edge) if enh == "fce" else None
        self.norm = nn.BatchNorm2d(3 if enh == "fce" else cin)
        self.rec = Recogniser(3 if enh == "fce" else cin, conv, ca, seq)

    def forward(self, x):
        if self.enh is not None:
            x = self.enh(x)
        return self.rec(self.norm(x))


CONFIGS = {
    # compared pipelines (Experiment 1)
    "crnn_raw":   dict(enh="none", cin=3, conv="std", ca=False, seq="gru"),   # no enhancement
    "crnn_hc":    dict(enh="none", cin=1, conv="std", ca=False, seq="gru"),   # hand-crafted, selected view
    "crnn_hc3":   dict(enh="none", cin=3, conv="std", ca=False, seq="gru"),   # hand-crafted, 3 fused views
    "proposed":   dict(enh="fce"),
    # ablations (Experiment 2)
    "abl_noenh":  dict(enh="none", cin=3),
    "abl_nofreq": dict(enh="fce", freq=False),
    "abl_nocol":  dict(enh="fce", colour=False),
    "abl_noedge": dict(enh="fce", edge=False),
    "abl_noca":   dict(enh="fce", ca=False),
    "abl_gru":    dict(enh="fce", seq="gru"),
    "abl_std":    dict(enh="fce", conv="std"),
}
INPUT_KIND = {"crnn_hc": "hc", "crnn_hc3": "hc3"}       # everything else consumes raw RGB


def build(name):
    return Pipeline(**CONFIGS[name])


def count_params(m):
    return sum(p.numel() for p in m.parameters())


def count_macs(m, x):
    """Multiply-accumulate operations of conv / linear / attention layers for one forward pass."""
    macs = [0]

    def conv_hook(mod, i, o):
        macs[0] += o.numel() / o.shape[0] * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]

    def lin_hook(mod, i, o):
        macs[0] += o.numel() / o.shape[0] * mod.in_features

    def gru_hook(mod, i, o):
        t = o[0].shape[1]
        macs[0] += t * 2 * 3 * (mod.input_size * mod.hidden_size + mod.hidden_size ** 2)

    def att_hook(mod, i, o):
        t, d = i[0].shape[1], i[0].shape[2]
        macs[0] += 4 * t * d * d + 2 * t * t * d

    hs = []
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d): hs.append(mod.register_forward_hook(conv_hook))
        elif isinstance(mod, nn.Linear) and not isinstance(mod, nn.modules.linear.NonDynamicallyQuantizableLinear):
            hs.append(mod.register_forward_hook(lin_hook))
        elif isinstance(mod, nn.GRU): hs.append(mod.register_forward_hook(gru_hook))
        elif isinstance(mod, nn.MultiheadAttention): hs.append(mod.register_forward_hook(att_hook))
    m.eval()
    with torch.no_grad():
        m(x)
    for h in hs: h.remove()
    return macs[0]


def ctc_greedy(logits):
    """Greedy CTC decoding. Returns list of strings and per-sample confidence
    (geometric mean of the frame-wise maximum posteriors)."""
    p = logits.softmax(-1)
    mx, idx = p.max(-1)
    conf = mx.clamp_min(1e-6).log().mean(1).exp()
    out = []
    for row in idx.tolist():
        s, prev = [], 0
        for k in row:
            if k != prev and k != 0:
                s.append(str(k - 1))
            prev = k
        out.append("".join(s))
    return out, conf.tolist()
