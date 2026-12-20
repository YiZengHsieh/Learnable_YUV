"""Real-footage case study, step 4: tables and numbers for the paper from ../results/real_case*.json."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import json
import numpy as np

RES, PAPER = "../results", _sys.argv[1] if len(_sys.argv) > 1 else "../paper"
v1 = json.load(open(f"{RES}/real_case.json")); v2 = json.load(open(f"{RES}/real_case_v2.json"))
NAME = dict(crnn_raw="CRNN-CTC, raw", crnn_hc="HC (selected) + CRNN-CTC", proposed="FCE-LED + GS-CA (proposed)")
VIEW = dict(s01_226_side="side", s02_62_front="front", s03_223_side_b="side", s05_579_front="front", s06_260_side="side",
            s07_620_side="side", s08_15_side="side", s09_7_front="front", s10_7_side="side", s11_12_side="side")
pc = lambda v: f"{100 * v:.1f}"
rows, num = [], {}
for n in ["crnn_raw", "crnn_hc", "proposed"]:
    z1 = v1["zero_shot"][n]; z2 = v2["zero_shot"][n][0]; a2 = v2["adapted"][n]
    nd = z2["n_displays"]
    rows.append(f"{NAME[n]} & {pc(np.mean([z['frame_acc'] for z in z1]))} & {z1[0]['display_weighted']}/{nd} & "
                f"{pc(z2['frame_acc'])} & {pc(z2['macro_frame_acc'])} & {z2['display_majority']}/{nd} & {z2['display_weighted']}/{nd} & "
                f"{pc(a2['frame_acc'])} & {pc(a2['macro_frame_acc'])} & {a2['display_majority']}/{nd} & {a2['display_weighted']}/{nd} \\\\")
    k = dict(crnn_raw="Raw", crnn_hc="HC", proposed="Prop")[n]
    num.update({f"real{k}ZeroOne": pc(np.mean([z['frame_acc'] for z in z1])), f"real{k}ZeroTwo": pc(z2["frame_acc"]),
                f"real{k}Adapt": pc(a2["frame_acc"]), f"real{k}AdaptMacro": pc(a2["macro_frame_acc"]),
                f"real{k}ZeroTwoMacro": pc(z2["macro_frame_acc"]),
                f"real{k}VoteZero": str(z2["display_weighted"]), f"real{k}VoteAdapt": str(a2["display_weighted"]),
                f"real{k}MajAdapt": str(a2["display_majority"])})
open(f"{PAPER}/tab_real.tex", "w").write("\n".join(rows) + "\n")
rows = []
for d, info in v2["adapted"]["proposed"]["per_display"].items():
    z = v2["zero_shot"]["proposed"][0]["per_display"][d]
    rows.append(f"{info['label']} & {VIEW[d]} & {info['n']} & {pc(z['frame_acc'])} & {z['weighted'] or '--'} & "
                f"{pc(info['frame_acc'])} & {info['weighted'] or '--'} \\\\")
open(f"{PAPER}/tab_real_disp.tex", "w").write("\n".join(rows) + "\n")
num.update(realN=str(v2["n"]), realDisp=str(v2["zero_shot"]["proposed"][0]["n_displays"]))
with open(f"{PAPER}/numbers_real.tex", "w") as f:
    for k, v in num.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
print(open(f"{PAPER}/tab_real.tex").read()); print(open(f"{PAPER}/tab_real_disp.tex").read()); print(num)
