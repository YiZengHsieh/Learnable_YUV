"""Collect the numbers of the revision experiments (extra OCR baselines, real-crop comparison, confidence
calibration, coordinate-attention ablation on real crops, 18-epoch convergence check) into LaTeX macros and
table rows for the manuscript.  usage: python revision_numbers.py <paper dir>"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import collections, json, sys
import numpy as np
import synled

OUT = sys.argv[1]
J = lambda p: json.load(open(p))
C = synled.CONDITIONS
M = {}
pc = lambda x, d=1: f"{100 * x:.{d}f}"

# ---- off-the-shelf OCR on SynLED-Bus
ex, ed = J("../runs/ocr_extra.json"), J("../runs/easyocr_detect.json")
row = " & ".join(pc(ed["syn"][c]) for c in C)
M["easyDetMean"] = pc(np.mean([ed["syn"][c] for c in C])); M["easyRecMean"] = pc(np.mean([ex["syn"][c] for c in C]))
tab = open(f"{OUT}/tab_exp1.tex").read().splitlines()
tab = [l for l in tab if not l.startswith("EasyOCR")]
tab.insert(2, f"EasyOCR \\cite{{easyocr}}, raw$^{{\\S}}$ & {row} & {M['easyDetMean']} \\\\")
open(f"{OUT}/tab_exp1.tex", "w").write("\n".join(tab) + "\n")

# ---- real crops
v2, v1 = J("../results/real_case_v2.json"), J("../results/real_case.json")
Y, D = np.array(v2["labels"]), np.array(v2["display_of"]); n = len(Y); disp = sorted(set(D))
M["realN"] = str(n); M["realDisp"] = str(len(disp))


def offshelf(pred):
    p = np.array(pred); dv = 0
    for d in disp:
        c = collections.Counter([x for x in p[D == d] if x])
        dv += int(bool(c) and c.most_common(1)[0][0] == Y[D == d][0])
    return int((p == Y).sum()), dv


rows = []
for lab, pred in (("Tesseract, raw", ex["real"]["tesseract_raw"]["pred"]), ("HC (3-view vote) + Tesseract", ex["real"]["tesseract_hc_vote"]["pred"]),
                  ("EasyOCR, raw", ed["real"]["pred"])):
    k, dv = offshelf(pred); rows.append(f"{lab} & --- & {k} & {pc(k / n)} & {dv} \\\\")
rows.append("\\midrule")
NAME = {"crnn_raw": "CRNN-CTC, raw", "crnn_hc": "HC (selected) + CRNN-CTC", "proposed": "FCE-LED + GS-CA (proposed)"}
for mode, lab in (("zero_shot", "synthetic only"), ("adapted", "+ real fine-tuning")):
    for k in NAME:
        e = v2[mode][k]; e = e[0] if isinstance(e, list) else e; kc = int(round(e["frame_acc"] * n))
        dv = sum(x["weighted"] == x["label"] for x in e["per_display"].values())
        rows.append(f"{NAME[k]} & {lab} & {kc} & {pc(e['frame_acc'])} & {dv} \\\\")
        M[f"real{'Z' if mode == 'zero_shot' else 'F'}{ {'crnn_raw': 'Raw', 'crnn_hc': 'HC', 'proposed': 'Prop'}[k]}"] = pc(e["frame_acc"])
    if mode == "zero_shot":
        rows.append("\\midrule")
open(f"{OUT}/tab_real.tex", "w").write("\n".join(rows) + "\n")
for k, s in (("crnn_raw", "Raw"), ("crnn_hc", "HC"), ("proposed", "Prop")):
    M[f"realOld{s}"] = pc(np.mean([e["frame_acc"] for e in v1["zero_shot"][k]]))
    M[f"convValLong{s}"] = pc(J("../results/convergence.json")[f"{k}_18"]["val_acc"][-1]); M[f"convValSix{s}"] = pc(J("../results/convergence.json")[f"{k}_6"]["val_acc"][-1])

# ---- calibration
c = J("../results/calibration.json")
for dom, s in (("synthetic", "Syn"), ("real", "Real")):
    M[f"calT{s}"] = f"{c[dom]['scaled']['T']:.1f}"
    M[f"eceAll{s}"] = f"{c[dom]['raw']['all']['ece']:.2f}"; M[f"eceEmit{s}"] = f"{c[dom]['raw']['emit']['ece']:.2f}"
    M[f"eceEmitT{s}"] = f"{c[dom]['scaled']['emit']['ece']:.2f}"
    M[f"aucAll{s}"] = f"{c[dom]['raw']['all']['auroc']:.2f}"; M[f"aucEmit{s}"] = f"{c[dom]['scaled']['emit']['auroc']:.2f}"
    M[f"confOkAll{s}"] = f"{c[dom]['raw']['all']['conf_correct']:.2f}"; M[f"confBadAll{s}"] = f"{c[dom]['raw']['all']['conf_wrong']:.2f}"
    M[f"confOkEmit{s}"] = f"{c[dom]['scaled']['emit']['conf_correct']:.2f}"; M[f"confBadEmit{s}"] = f"{c[dom]['scaled']['emit']['conf_wrong']:.2f}"
    sel = c[dom]["selective"]["0.80"]
    M[f"selCov{s}"] = pc(sel["coverage"]); M[f"selAcc{s}"] = pc(sel["acc"])
M["selKeptReal"] = str(int(round(c["real"]["selective"]["0.80"]["coverage"] * n)))
M["selOkReal"] = str(int(round(c["real"]["selective"]["0.80"]["coverage"] * n * c["real"]["selective"]["0.80"]["acc"])))

# ---- coordinate attention on real crops
a = J("../results/real_ablation_ca.json")
M["caRealWith"] = pc(a["proposed"]["frame_acc"]); M["caRealWithout"] = pc(a["abl_noca"]["frame_acc"])
M["caRealWithK"] = str(a["proposed"]["n_correct"]); M["caRealWithoutK"] = str(a["abl_noca"]["n_correct"])
M["caRealWithD"] = str(a["proposed"]["display_vote_correct"]); M["caRealWithoutD"] = str(a["abl_noca"]["display_vote_correct"])
M["caOnlyWith"] = str(a["discordant"]["only_with_ca"]); M["caOnlyWithout"] = str(a["discordant"]["only_without_ca"])
M["paramsNoca"] = f"{a['abl_noca']['params'] / 1000:.0f}k"

# ---- convergence check
g = J("../results/convergence.json")
for k, s in (("crnn_raw", "Raw"), ("crnn_hc", "HC"), ("proposed", "Prop")):
    M[f"convSix{s}"] = pc(g[f"{k}_6"]["mean"]); M[f"convLong{s}"] = pc(g[f"{k}_18"]["mean"])
    va = g[f"{k}_18"]["val_acc"]; M[f"convValGain{s}"] = pc(va[-1] - va[-4])        # change over the last three epochs
for k, s in (("diff18_proposed_vs_crnn_raw", "Raw"), ("diff18_proposed_vs_crnn_hc", "HC")):
    M[f"convDiff{s}"] = f"{100 * g[k]['diff']:+.1f}"; M[f"convDiff{s}Lo"] = f"{100 * g[k]['lo']:.1f}"; M[f"convDiff{s}Hi"] = f"{100 * g[k]['hi']:.1f}"
rows = [f"{NAME[k]} & {pc(g[k + '_6']['mean'])} & {pc(g[k + '_18']['mean'])} & " + " & ".join(pc(g[k + '_18']['per_condition'][c]) for c in C) + " \\\\" for k in NAME]
open(f"{OUT}/tab_conv.tex", "w").write("\n".join(rows) + "\n")

tex = lambda v: ("$-$" + v[1:]) if v.startswith("-") else v          # typeset a leading minus sign in math mode
open(f"{OUT}/numbers_rev.tex", "w").write("".join(f"\\newcommand{{\\{k}}}{{{tex(v)}}}\n" for k, v in M.items()))
for k, v in M.items():
    print(k, v)
