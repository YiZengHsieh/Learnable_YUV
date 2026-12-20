"""Turn stored predictions into every number used in the paper.
Writes ../results/metrics.json, ../paper/numbers.tex and the generated LaTeX tables."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import glob, json, os, re
import numpy as np
import synled, models
from make_data import SWEEP, LEVELS, K_SEQ

DATA, RUNS, RES, PAPER = "../data", "../runs", "../results", "../paper"
os.makedirs(RES, exist_ok=True); os.makedirs(PAPER, exist_ok=True)
CONDS = synled.CONDITIONS
MAIN = ["crnn_raw", "crnn_hc", "proposed"]
ABL = ["abl_nofreq", "abl_nocol", "abl_noedge", "abl_noenh", "abl_noca", "abl_gru", "abl_std"]
rng = np.random.default_rng(0)


def lev(a, b):
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (ca != cb))
    return d[-1]


def cer(pred, y):
    return float(sum(lev(p, t) for p, t in zip(pred, y)) / sum(len(t) for t in y))


def boot_ci(v, n=2000):
    v = np.asarray(v, float)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def vote(preds, confs, weighted):
    """preds/confs: K strings / confidences in temporal order."""
    sc = {}
    for j, (p, c) in enumerate(zip(preds, confs)):
        if p == "":
            continue
        s = sc.setdefault(p, [0.0, -1])
        s[0] += float(c) if weighted else 1.0
        s[1] = j
    if not sc:
        return ""
    return max(sc.items(), key=lambda kv: (kv[1][0], kv[1][1]))[0]


Y = {sp: np.load(f"{DATA}/{sp}.npz")["Y"] for sp in
     [f"test_{c}" for c in CONDS] + [f"sweep_{c}_{j}" for c in SWEEP for j in range(len(LEVELS))] + ["seq"]}
runs = {}
for f in sorted(glob.glob(f"{RUNS}/pred_*_s*.npz")):
    name, seed = re.match(r"pred_(.+)_s(\d+)\.npz", os.path.basename(f)).groups()
    runs.setdefault(name, {})[int(seed)] = dict(np.load(f))

M = dict(conditions=CONDS, levels=LEVELS, n_test=int(len(Y["test_clean"])), models={})
for name, seeds in runs.items():
    r = dict(seeds=sorted(seeds), cond={}, sweep={})
    per_seed_mean = []
    for c in CONDS:
        accs = [float(np.mean(s[f"test_{c}__pred"] == Y[f"test_{c}"])) for s in seeds.values()]
        r["cond"][c] = dict(mean=float(np.mean(accs)), std=float(np.std(accs)), per_seed=accs)
    for sd, s in seeds.items():
        per_seed_mean.append(float(np.mean([np.mean(s[f"test_{c}__pred"] == Y[f"test_{c}"]) for c in CONDS])))
    r["overall"] = dict(mean=float(np.mean(per_seed_mean)), std=float(np.std(per_seed_mean)), per_seed=per_seed_mean)
    s0 = seeds[min(seeds)]
    pooled = np.concatenate([s0[f"test_{c}__pred"] == Y[f"test_{c}"] for c in CONDS])
    r["overall_seed0_ci"] = boot_ci(pooled)
    r["cer"] = float(np.mean([cer(np.concatenate([s[f"test_{c}__pred"] for c in CONDS]),
                                  np.concatenate([Y[f"test_{c}"] for c in CONDS])) for s in seeds.values()]))
    for c in SWEEP:
        r["sweep"][c] = [dict(mean=float(np.mean(a)), std=float(np.std(a))) for a in
                         [[float(np.mean(s[f"sweep_{c}_{j}__pred"] == Y[f"sweep_{c}_{j}"])) for s in seeds.values()]
                          for j in range(len(LEVELS))]]
    # temporal voting on approach sequences (frames ordered far -> near)
    tv = dict(single=[], majority=[], weighted=[])
    for k in range(1, K_SEQ + 1):
        acc = dict(single=[], majority=[], weighted=[])
        for s in seeds.values():
            P = s["seq__pred"].reshape(-1, K_SEQ); C = s["seq__conf"].reshape(-1, K_SEQ)
            acc["single"].append(np.mean(P[:, k - 1] == Y["seq"]))
            acc["majority"].append(np.mean([vote(p[:k], c[:k], False) == y for p, c, y in zip(P, C, Y["seq"])]))
            acc["weighted"].append(np.mean([vote(p[:k], c[:k], True) == y for p, c, y in zip(P, C, Y["seq"])]))
        for m in tv:
            tv[m].append(dict(mean=float(np.mean(acc[m])), std=float(np.std(acc[m]))))
    r["vote"] = tv
    hs = [json.load(open(f"{RUNS}/{name}_s{sd}.json")) for sd in sorted(seeds)]
    r["history"] = dict(val_acc=[[h["val_acc"] for h in hh] for hh in hs], loss=[[h["loss"] for h in hh] for hh in hs],
                        train_minutes=float(np.mean([hh[-1]["time"] for hh in hs]) / 60))
    M["models"][name] = r

# paired bootstrap of the accuracy difference proposed - baseline (seed 0, pooled 8,000 images)
if "proposed" in runs:
    M["paired"] = {}
    p0 = runs["proposed"][0]
    cp = np.concatenate([p0[f"test_{c}__pred"] == Y[f"test_{c}"] for c in CONDS]).astype(float)
    for b in [n for n in runs if n != "proposed"]:
        if 0 not in runs[b]:
            continue
        cb = np.concatenate([runs[b][0][f"test_{c}__pred"] == Y[f"test_{c}"] for c in CONDS]).astype(float)
        M["paired"][b] = dict(diff=float((cp - cb).mean()), ci=boot_ci(cp - cb))
for f, k in [("tesseract.json", "tesseract"), ("latency.json", "latency")]:
    if os.path.exists(f"{RUNS}/{f}"):
        M[k] = json.load(open(f"{RUNS}/{f}"))
json.dump(M, open(f"{RES}/metrics.json", "w"), indent=1)

# --------------------------------------------------------------------------- LaTeX output
pc = lambda v: f"{100 * v:.1f}"
ms = lambda d: f"{100 * d['mean']:.1f}{{\\tiny$\\pm${100 * d['std']:.1f}}}"
COND_HDR = dict(clean="Clean", lowlight="Low light", bloom="Bloom", glare="Glare", motion="Motion", flicker="Flicker",
                lowres="Low res.", mixed="Mixed")
LAB = dict(crnn_raw="CRNN-CTC \\cite{shi2017crnn}, raw", crnn_hc="HC (selected) + CRNN-CTC",
           proposed="FCE-LED + GS-CA (proposed)")
L = M.get("latency", {})
mm = M["models"]
num = {}
if all(n in mm for n in MAIN):
    rows = []
    if "tesseract" in M:
        t = M["tesseract"]
        for key, lab in [("raw", "Tesseract \\cite{smith2007tesseract}, raw$^{\\dagger}$"),
                         ("hc_vote", "HC (3-view vote) + Tesseract$^{\\dagger}$")]:
            rows.append(lab + " & " + " & ".join(pc(t[c][key]) for c in CONDS) + " & " +
                        pc(np.mean([t[c][key] for c in CONDS])) + " \\\\")
        rows.append("\\midrule")
    for n in MAIN:
        best = {c: max(MAIN, key=lambda k: mm[k]["cond"][c]["mean"]) for c in CONDS}
        cells = [("\\textbf{%s}" % ms(mm[n]["cond"][c])) if best[c] == n else ms(mm[n]["cond"][c]) for c in CONDS]
        ov = ms(mm[n]["overall"])
        if max(MAIN, key=lambda k: mm[k]["overall"]["mean"]) == n:
            ov = "\\textbf{%s}" % ov
        rows.append(LAB[n] + " & " + " & ".join(cells) + " & " + ov + " \\\\")
        if n == "crnn_hc" and "crnn_hc3" in mm:
            rows.append("HC (fused) + CRNN-CTC$^{\\ddagger}$ & " +
                        " & ".join(pc(mm["crnn_hc3"]["cond"][c]["mean"]) for c in CONDS) + " & " +
                        pc(mm["crnn_hc3"]["overall"]["mean"]) + " \\\\")
    open(f"{PAPER}/tab_exp1.tex", "w").write("\n".join(rows) + "\n")
    num.update(accProp=pc(mm["proposed"]["overall"]["mean"]), accRaw=pc(mm["crnn_raw"]["overall"]["mean"]),
               accHC=pc(mm["crnn_hc"]["overall"]["mean"]),
               cerProp=pc(mm["proposed"]["cer"]), cerRaw=pc(mm["crnn_raw"]["cer"]), cerHC=pc(mm["crnn_hc"]["cer"]),
               gainRaw=f"{100 * (mm['proposed']['overall']['mean'] - mm['crnn_raw']['overall']['mean']):.1f}",
               gainHC=f"{100 * (mm['proposed']['overall']['mean'] - mm['crnn_hc']['overall']['mean']):.1f}")
    if "crnn_hc3" in mm:
        num["accHCfused"] = pc(mm["crnn_hc3"]["overall"]["mean"])
    for c in CONDS:
        for n, k in [("proposed", "Prop"), ("crnn_hc", "HC"), ("crnn_raw", "Raw")]:
            num[f"c{c.capitalize()}{k}"] = pc(mm[n]["cond"][c]["mean"])
    if "tesseract" in M:
        num["tessRaw"] = pc(np.mean([M["tesseract"][c]["raw"] for c in CONDS]))
        num["tessHC"] = pc(np.mean([M["tesseract"][c]["hc_vote"] for c in CONDS]))
    for b, k in [("crnn_raw", "Raw"), ("crnn_hc", "HC")]:
        p = M["paired"][b]
        num[f"pair{k}"] = f"{100 * p['diff']:.1f}"
        num[f"pair{k}Lo"], num[f"pair{k}Hi"] = f"{100 * p['ci'][0]:.1f}", f"{100 * p['ci'][1]:.1f}"
    if "crnn_hc3" in M["paired"]:
        p = M["paired"]["crnn_hc3"]
        num["pairFused"], num["pairFusedLo"], num["pairFusedHi"] = (f"{100 * p['diff']:.1f}", f"{100 * p['ci'][0]:.1f}", f"{100 * p['ci'][1]:.1f}")
    for a, k in [("abl_noenh", "Noenh"), ("abl_gru", "Gru"), ("abl_std", "Std")]:
        if a in M["paired"]:
            num[f"ci{k}Lo"], num[f"ci{k}Hi"] = (f"{100 * abs(M['paired'][a]['ci'][0]):.1f}", f"{100 * abs(M['paired'][a]['ci'][1]):.1f}")
    v = mm["proposed"]["vote"]
    num.update(voteWTwo=pc(v["weighted"][1]["mean"]), voteMajTwo=pc(v["majority"][1]["mean"]),
               voteRawWLast=pc(mm["crnn_raw"]["vote"]["weighted"][-1]["mean"]))
    num.update(voteSingleOne=pc(v["single"][0]["mean"]), voteSingleLast=pc(v["single"][-1]["mean"]),
               voteMajLast=pc(v["majority"][-1]["mean"]), voteWLast=pc(v["weighted"][-1]["mean"]),
               voteWFour=pc(v["weighted"][3]["mean"]), voteMajFour=pc(v["majority"][3]["mean"]),
               voteHCWLast=pc(mm["crnn_hc"]["vote"]["weighted"][-1]["mean"]),
               voteHCMajLast=pc(mm["crnn_hc"]["vote"]["majority"][-1]["mean"]))
    for c in SWEEP:
        for n, k in [("proposed", "Prop"), ("crnn_hc", "HC"), ("crnn_raw", "Raw")]:
            num[f"sw{c.capitalize()}{k}Max"] = pc(mm[n]["sweep"][c][-1]["mean"])
            num[f"sw{c.capitalize()}{k}Mid"] = pc(mm[n]["sweep"][c][3]["mean"])
if "proposed" in mm and L:
    ALAB = dict(proposed="Full model", abl_nofreq="w/o frequency branch", abl_nocol="w/o colour branch",
                abl_noedge="w/o edge branch", abl_noenh="w/o FCE-LED (raw RGB input)",
                abl_noca="w/o coordinate attention", abl_gru="self-attention $\\rightarrow$ BiGRU",
                abl_std="GSConv $\\rightarrow$ standard conv.", crnn_raw="CRNN-CTC, no enhancement",
                crnn_hc="Hand-crafted enh.\\ + CRNN-CTC")
    rows = []
    full = mm["proposed"]["overall"]["per_seed"][0]
    for n in ["proposed"] + [a for a in ABL if a in mm] + ["crnn_raw", "crnn_hc"]:
        if n not in mm:
            continue
        a = mm[n]["overall"]["per_seed"][0]
        lat = L[n]["ms"] + (L["hc_select_ms"] if n == "crnn_hc" else 0)
        d = "--" if n == "proposed" else f"{100 * (a - full):+.1f}".replace("-", "$-$").replace("+", "$+$")
        if n == "crnn_raw":
            rows.append("\\midrule")
        rows.append(f"{ALAB[n]} & {pc(a)} & {d} & {pc(mm[n]['cond']['mixed']['per_seed'][0])} & "
                    f"{L[n]['params'] / 1e3:.0f} & {L[n]['macs'] / 1e6:.1f} & {lat:.1f} \\\\")
    open(f"{PAPER}/tab_exp2.tex", "w").write("\n".join(rows) + "\n")
    num.update(nParams=f"{L['proposed']['params'] / 1e3:.0f}k", nEnhParams=f"{L['proposed']['enh_params']:,}".replace(",", "{,}"),
               macsProp=f"{L['proposed']['macs'] / 1e6:.1f}", msProp=f"{L['proposed']['ms']:.1f}",
               msEnh=f"{L['proposed']['enh_ms']:.1f}", msHC=f"{L['hc_select_ms']:.1f}",
               msCRNN=f"{L['crnn_raw']['ms']:.1f}", msSSD=f"{L['ssdlite_ms']:.0f}",
               msTotal=f"{2 * L['ssdlite_ms'] + L['proposed']['ms']:.0f}",
               paramsCRNN=f"{L['crnn_raw']['params'] / 1e3:.0f}k", macsCRNN=f"{L['crnn_raw']['macs'] / 1e6:.1f}")
    for a in ABL:
        if a in mm:
            num["d" + a.replace("abl_", "").capitalize()] = f"{100 * abs(full - mm[a]['overall']['per_seed'][0]):.1f}"
with open(f"{PAPER}/numbers.tex", "w") as f:
    for k, v in num.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(json.dumps({n: round(mm[n]["overall"]["mean"], 4) for n in mm}, indent=1))
print(json.dumps(num, indent=1))
