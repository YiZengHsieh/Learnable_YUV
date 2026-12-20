"""Draw the ten result figures of the paper from ../results/metrics.json (plain matplotlib).
Each function returns (fig, filename).  Single journal column: 89 mm (3.5 in), smallest text 7 pt."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import models, synled, enhance_classic as ec

RES, DATA, RUNS = "../results", "../data", "../runs"
W1 = 3.5
COL = dict(proposed="#D55E00", crnn_hc="#0072B2", crnn_raw="#6B6B6B", tess="#8C6BB1")
MK = dict(proposed="o", crnn_hc="s", crnn_raw="^", tess="D")
LS = dict(proposed="-", crnn_hc="--", crnn_raw=":")
NAME = dict(proposed="FCE-LED + GS-CA (proposed)", crnn_hc="Hand-crafted enh. + CRNN", crnn_raw="CRNN, no enhancement",
            tess="Hand-crafted enh. + Tesseract (ref.)")
SHORT = dict(proposed="Proposed", crnn_hc="Hand-crafted + CRNN", crnn_raw="CRNN (raw)")
CLAB = dict(clean="Clean", lowlight="Low light", bloom="Bloom", glare="Glare", motion="Motion blur",
            flicker="Flicker bands", lowres="Low resolution", mixed="Mixed")


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "xtick.direction": "out", "ytick.direction": "out",
        "savefig.dpi": 400, "savefig.bbox": "standard", "figure.constrained_layout.use": True, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
        "axes.linewidth": 0.6, "lines.linewidth": 1.4, "lines.markersize": 4})


def M():
    return json.load(open(f"{RES}/metrics.json"))


def fig_samples():
    fig, axes = plt.subplots(4, 2, figsize=(W1, 1.75), layout="none")
    for ax, c in zip(axes.T.ravel(), ["clean", "lowlight", "bloom", "glare", "motion", "flicker", "lowres", "mixed"]):
        d = np.load(f"{DATA}/test_{c}.npz")
        ax.imshow(d["X"][3]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{CLAB[c]}  (label {d['Y'][3]})", fontsize=7, pad=1.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.42, left=0.005, right=0.995, top=0.935, bottom=0.005)
    return fig, "fig_samples"


def fig_training():
    m = M()["models"]
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    for n in ["crnn_raw", "crnn_hc", "proposed"]:
        v = 100 * np.array(m[n]["history"]["val_acc"])
        ep = np.arange(1, v.shape[1] + 1)
        for row in v:
            ax.plot(ep, row, color=COL[n], lw=0.5, alpha=0.35)
        ax.plot(ep, v.mean(0), color=COL[n], ls=LS[n], marker=MK[n], label=SHORT[n])
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation accuracy (%)")
    ax.set_ylim(-3, 103); ax.margins(x=0.04)
    ax.legend(loc="lower right")
    return fig, "fig_training"


def fig_conditions():
    mt = M(); m = mt["models"]; conds = mt["conditions"]
    fig, ax = plt.subplots(figsize=(W1, 2.45))
    y = np.arange(len(conds))[::-1]
    for n in ["crnn_raw", "crnn_hc", "proposed"]:
        ax.errorbar([100 * m[n]["cond"][c]["mean"] for c in conds], y, xerr=[100 * m[n]["cond"][c]["std"] for c in conds],
                    fmt=MK[n], color=COL[n], ms=4.5, elinewidth=0.8, label=NAME[n], zorder=3)
    for yy in y:
        ax.axhline(yy, color="0.9", lw=0.5, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels([CLAB[c] for c in conds])
    ax.set_xlabel("Route-number accuracy (%)"); ax.set_xlim(-3, 103); ax.set_ylim(-0.6, len(conds) - 0.4)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.33), handletextpad=0.2, borderaxespad=0.2)
    return fig, "fig_conditions"


def _sweep(cond, xlabel, fname):
    mt = M(); m = mt["models"]; lv = mt["levels"]
    fig, ax = plt.subplots(figsize=(W1, 1.9))
    for n in ["crnn_raw", "crnn_hc", "proposed"]:
        mu = 100 * np.array([d["mean"] for d in m[n]["sweep"][cond]]); sd = 100 * np.array([d["std"] for d in m[n]["sweep"][cond]])
        ax.fill_between(lv, mu - sd, mu + sd, color=COL[n], alpha=0.15, lw=0)
        ax.plot(lv, mu, color=COL[n], ls=LS[n], marker=MK[n], label=SHORT[n])
    ax.set_xlabel(xlabel); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(-3, 103); ax.set_xticks(lv); ax.margins(x=0.04)
    ax.legend(loc="lower left")
    return fig, fname


def fig_sweep_lowlight():
    return _sweep("lowlight", "Under-exposure severity $s$  (gain $0.45\\times0.08^{s}$)", "fig_sweep_lowlight")


def fig_sweep_motion():
    return _sweep("motion", "Motion-blur severity $s$  (kernel $3+16s$ px)", "fig_sweep_motion")


def fig_sweep_bloom():
    return _sweep("bloom", "Bloom severity $s$  (LED radiance $\\times(1+5s)$)", "fig_sweep_bloom")


@torch.no_grad()
def fig_enhance():
    model = models.build("proposed"); model.load_state_dict(torch.load(f"{RUNS}/proposed_s0.pt")); model.eval()
    picks = [("lowlight", 3), ("bloom", 5), ("glare", 2), ("mixed", 3)]
    fig, axes = plt.subplots(len(picks), 3, figsize=(W1, 2.05), layout="none")
    heads = ["Input ROI", "Hand-crafted", "FCE-LED output $\\hat{Y}$"]
    for r, (c, i) in enumerate(picks):
        x = np.load(f"{DATA}/test_{c}.npz")["X"][i]
        out, parts = model.enh(torch.from_numpy(x).permute(2, 0, 1)[None].float() / 255, return_parts=True)
        yh = parts["yhat"][0, 0].numpy(); yh = (yh - yh.min()) / (np.ptp(yh) + 1e-6)
        for k, im in enumerate([x, ec.enhance_select(x), yh]):
            ax = axes[r, k]
            ax.imshow(im, cmap=None if k == 0 else "gray", vmin=None if k == 0 else (0 if k > 1 else None),
                      vmax=None if k < 2 else 1, aspect="auto")
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if r == 0:
                ax.set_title(heads[k], fontsize=7, pad=2)
        axes[r, 0].set_ylabel(dict(lowlight='Low light', bloom='Bloom', glare='Glare', mixed='Mixed')[c], fontsize=7, rotation=90, labelpad=2)
    fig.subplots_adjust(wspace=0.03, hspace=0.1, left=0.065, right=0.995, top=0.92, bottom=0.005)
    return fig, "fig_enhance"


def fig_ablation():
    mt = M(); m = mt["models"]
    lab = dict(abl_nofreq="w/o frequency branch", abl_nocol="w/o colour branch", abl_noedge="w/o edge branch",
               abl_noenh="w/o FCE-LED (raw RGB)", abl_noca="w/o coordinate attention", abl_gru="self-attention → BiGRU",
               abl_std="GSConv → standard conv.")
    names = [a for a in lab if a in m]
    d = [100 * mt["paired"][a]["diff"] for a in names]
    lo = [100 * mt["paired"][a]["ci"][0] for a in names]; hi = [100 * mt["paired"][a]["ci"][1] for a in names]
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    y = np.arange(len(names))[::-1]
    ax.axvline(0, color="0.4", lw=0.6)
    ax.hlines(y, 0, d, color="0.6", lw=0.8)
    ax.errorbar(d, y, xerr=[np.array(d) - lo, np.array(hi) - d], fmt="o", color=COL["proposed"], ms=4.5, elinewidth=0.8)
    for yy, dd, h in zip(y, d, hi):
        ax.text(max(h, 0) + 0.12, yy, f"{dd:+.1f}", va="center", fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels([lab[a] for a in names])
    ax.set_xlabel("Full model − variant (accuracy, pp)")
    ax.set_ylim(-0.6, len(names) - 0.4); ax.margins(x=0.18)
    return fig, "fig_ablation"


def fig_tradeoff():
    mt = M(); m = mt["models"]; L = mt["latency"]
    lab = dict(proposed="Proposed", crnn_raw="CRNN (raw)", crnn_hc3="Hand-crafted (fused)\n+ CRNN", abl_noenh="w/o FCE-LED",
               abl_gru="BiGRU", abl_std="Standard conv.")
    off = dict(proposed=(7, 3), crnn_raw=(-7, -4), crnn_hc3=(-7, 7), abl_noenh=(7, -5), abl_gru=(-7, 3), abl_std=(-8, 0))
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    for n in lab:
        if n not in m:
            continue
        x = L[n]["macs"] / 1e6
        yv = 100 * m[n]["overall"]["per_seed"][0]
        ax.scatter(x, yv, s=L[n]["params"] / 5e3, color=COL.get(n, "#9A9A9A"), marker=MK.get(n, "o"), edgecolor="k",
                   linewidth=0.4, zorder=3)
        ax.annotate(lab[n], (x, yv), xytext=off[n], textcoords="offset points", fontsize=7,
                    ha="left" if off[n][0] > 0 else "right", va="center", color="k")
    ax.set_xlabel("Multiply-accumulate operations per ROI (M)"); ax.set_ylabel("Mean accuracy (%)")
    ax.margins(x=0.3, y=0.22)
    return fig, "fig_tradeoff"


def fig_voting():
    m = M()["models"]
    fig, ax = plt.subplots(figsize=(W1, 2.1))
    k = np.arange(1, len(m["proposed"]["vote"]["single"]) + 1)
    spec = [("single", "Latest frame only", ":", "^", "#6B6B6B"), ("majority", "Majority vote", "--", "s", "#0072B2"),
            ("weighted", "Confidence-weighted vote", "-", "o", "#D55E00")]
    for key, lab, ls, mk, c in spec:
        mu = 100 * np.array([d["mean"] for d in m["proposed"]["vote"][key]])
        sd = 100 * np.array([d["std"] for d in m["proposed"]["vote"][key]])
        ax.fill_between(k, mu - sd, mu + sd, color=c, alpha=0.15, lw=0)
        ax.plot(k, mu, color=c, ls=ls, marker=mk, label=lab)
    ax.set_xlabel("Frames observed $K$ (far → near)"); ax.set_ylabel("Sequence accuracy (%)")
    ax.set_xticks(k); ax.margins(x=0.04, y=0.08); ax.legend(loc="lower right")
    return fig, "fig_voting"


ALL = [fig_samples, fig_training, fig_conditions, fig_sweep_lowlight, fig_sweep_bloom, fig_sweep_motion,
       fig_enhance, fig_ablation, fig_tradeoff, fig_voting]

if __name__ == "__main__":
    style()
    out = "../paper/figs"
    _os.makedirs(out, exist_ok=True)
    for f in ALL:
        fig, name = f()
        fig.savefig(f"{out}/{name}.png")
        plt.close(fig)
        print("saved", name)
