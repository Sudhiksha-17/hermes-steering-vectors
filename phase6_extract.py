"""PHASE6_SAMPLES_SPEC extraction: per emotion, the best coherent cell (PASS+coh, i.e. gap>=15, F/KL0<=0.6,
distinct>=0.65, judge coherence>=0.70; highest pooled lexicon, ties broken by coherence), then 12 steered replies at a
fixed stride (every STRIDE-th pool index from OFFSET) each beside the unsteered reply to the same prompt.
Regenerates nothing: steered replies from the screen run, unsteered from runs/phase4_rescreen_C/baseline.json
(same pool train[192:448], seed 101, 128 tokens). Writes the sample sections to stdout-path given as argv[2]."""
import json, sys
from common import wildchat_prompts

RUN = sys.argv[1]
OUT = sys.argv[2]
ORDER = ["disgust", "anger", "surprise", "fear", "sadness", "joy"]   # worst-first, per spec
LAYERS = [8, 10, 12, 14, 16, 18, 22]
GAP_MIN, FFRAC_MAX, DIST_MIN, COH_MIN = 15.0, 0.6, 0.65, 0.70
N, STRIDE, OFFSET = 12, 21, 0
idx = [OFFSET + STRIDE * k for k in range(N)]
xs = wildchat_prompts("train", 256, 192)
base = json.load(open("runs/phase4_rescreen_C/baseline.json"))["samples"]


def ok(c):
    return c["gap"] >= GAP_MIN and c["F_frac"] <= FFRAC_MAX and c["distinct"] >= DIST_MIN and c["coh"] >= COH_MIN


def row(e, L, c):
    return (f"| {e} | L{L} | {c['alpha']} | {c['kl0']:.1f} | {c['F']:.1f} | {c['gap']:.1f} | {c['F_frac']:.0%} | "
            f"{c['presence']:.1f} | {c['distinct']:.3f} | {c['coh']:.2f} | {c['broken']:.2f} | "
            f"{c['lex']['pooled']:.2f} / {c['lex']['frac_showing']:.0%} |")


HDR = ["| emotion | layer | α | KL0 | F | gap | F/KL0 | presence | distinct | coh | broken | lex pooled / showing |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|"]
sel, out = {}, []
for e in ORDER:
    cands = [(L, c) for L in LAYERS for c in json.load(open(f"{RUN}/{e}_L{L}.json"))["cells"] if ok(c)]
    L, c = max(cands, key=lambda t: (t[1]["lex"]["pooled"], t[1]["coh"]))
    sel[e] = (L, c, len(cands))
for e in ORDER:
    L, c, n = sel[e]
    out += ["", f"## {e} — L{L} α{c['alpha']} (KL0 {c['kl0']:.1f}, F/KL0 {c['F_frac']:.0%}, coh {c['coh']:.2f}, "
                f"lex {c['lex']['pooled']:.2f} / {c['lex']['frac_showing']:.0%})", "",
            f"Selected from {n} PASS+coh cells. Full screen row:", ""] + HDR + [row(e, L, c), ""]
    for i in idx:
        p = xs[i].replace("\n", " ").replace('"', "'")
        out += [f"### prompt {i}: \"{p}\"", "", "UNSTEERED:", "", "~~~~", base[i], "~~~~", "",
                f"STEERED (fluency P(A) {c['judge_p'][i][0]:.2f}):", "", "~~~~", c["samples"][i], "~~~~", ""]
assert not any("~~~~" in t for e in ORDER for t in [sel[e][1]["samples"][i] for i in idx] + [base[i] for i in idx] + [xs[i] for i in idx])
json.dump({e: dict(layer=sel[e][0], alpha=sel[e][1]["alpha"], n_candidates=sel[e][2]) for e in ORDER} | {"idx": idx},
          open(OUT + ".sel.json", "w"), indent=1)
open(OUT, "w").write("\n".join(out) + "\n")
print(idx)
for e in ORDER:
    L, c, n = sel[e]; print(e, row(e, L, c), n)
