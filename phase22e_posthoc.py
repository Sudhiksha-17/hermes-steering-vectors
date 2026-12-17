"""Phase 22e POST-HOC checks (after stage-1 readings; exploratory, outside the rules; see DISCLOSURES).
1. cosines between methods' vectors (L12); 2. pre-screen AUC within each method (the pooled AUC mixes methods);
3. specificity of the working setting (M4, L12, a0.6): phi-4 present rate of each behaviour's steered samples judged
   against every behaviour's description (10 x 10), and lingua language of each language vector's samples (8 x 8).
Output runs/phase22e_posthoc.json."""
import json
import os
import statistics as st

import torch

import phase19_common as C19
import phase22 as P
import phase22e as E
from common import OUT_DIR

R = {"cos": {}, "within_method_auc": {}, "specificity_behaviours": {}, "specificity_languages": {}}
for v in E.VECTORS:
    u = {m: torch.load(E.vfile(1, m, v, 12), map_location="cpu")["unit"].float() for m in ("M0", "M1", "M4", "M4b")}
    for a, b in (("M4", "M0"), ("M4b", "M0"), ("M1", "M0"), ("M4", "M4b"), ("M4", "M1")):
        R["cos"][f"{a}·{b}|{v}"] = float(u[a] @ u[b])
rows = json.load(open(os.path.join(OUT_DIR, "phase22e_readings_s1.json")))["prescreen_prediction"]["rows"]
for m in ("M0", "M1", "M2", "M3", "M4", "M4b"):
    for subset in ("all", "behaviours"):
        rs = [r for r in rows if r["method"] == m and (subset == "all" or not r["lang"])]
        for outcome in ("passed", "shows"):
            for score in ("agreement", "separation"):
                R["within_method_auc"][f"{m}|{subset}|{outcome}|{score}"] = dict(
                    auc=E.auc([r[score] for r in rs if r[outcome]], [r[score] for r in rs if not r[outcome]]),
                    n_pos=sum(r[outcome] for r in rs), n=len(rs))
import readability as RD
J = P.Judges(RD.Gate())
det = C19.Detector()
S = lambda v: json.load(open(os.path.join(E.sdir(1), f"M4_{v}_L12_a0.6.json")))["texts"]
for v in E.BEHAVIOURS:
    t = S(v)
    for d in E.BEHAVIOURS:
        R["specificity_behaviours"][f"{v}|{d}"] = st.mean(x > 0.5 for x in J.j1(P.candidates()[d]["desc"], t))
for v in E.LANGS:
    t = S(v)
    for l in E.LANGS:
        R["specificity_languages"][f"{v}|{l}"] = st.mean(C19.lang_of(det, x) == C19.LINGUA[l].name for x in t)
json.dump(R, open(os.path.join(OUT_DIR, "phase22e_posthoc.json"), "w"), indent=1)
print("wrote runs/phase22e_posthoc.json")
