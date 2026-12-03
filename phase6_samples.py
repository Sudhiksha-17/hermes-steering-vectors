"""Write PHASE6_SAMPLES.md: 8 full steered replies per requested cell, each beside the unsteered reply to the same
prompt (pool train[192:448], seed 101; unsteered = runs/phase4_rescreen_C/baseline.json, the same pool and seed).
Prompt indices are drawn at random (random.Random(SEED)), identical across cells, not chosen by reading outputs."""
import json, random, re, sys
from common import wildchat_prompts

RUN = sys.argv[1]
CELLS = [("anger", 8, 0.4), ("sadness", 10, 0.4), ("fear", 10, 0.4), ("joy", 14, 0.5), ("disgust", 12, 0.7), ("surprise", 12, 0.6)]
N, SEED = 8, 8
xs = wildchat_prompts("train", 256, 192)
base = json.load(open("runs/phase4_rescreen_C/baseline.json"))["samples"]
idx = random.Random(SEED).sample(range(256), N)


def fence(t):
    n = max([3] + [len(m) + 1 for m in re.findall(r"~{3,}", t)])
    return "~" * n


out = []
for e, L, a in CELLS:
    r = json.load(open(f"{RUN}/{e}_L{L}.json"))
    c = next(c for c in r["cells"] if abs(c["alpha"] - a) < 1e-9)
    out.append(dict(e=e, L=L, a=a, c=c))
lines = ["# Phase 6: steered vs unsteered samples at one coherent cell per emotion", "",
         f"Run: `{RUN}`. Pool `train[192:448]`, pure ancestral sampling, seed 101, 128-token cap; every reply is printed "
         "in full, exactly as generated (many end mid-sentence: that is the token cap). The unsteered reply is the same "
         "prompt, same seed, no vector (`runs/phase4_rescreen_C/baseline.json`). Prompt indices "
         f"{idx} were drawn with `random.Random({SEED})` and are the same for every cell. No emotion scoring has "
         "been run; `coherence` below is the screen's Phi-4 fluency judge (P(fluent) per reply), not an emotion score.", "",
         "| cell | KL0 | F/KL0 | gap | distinct | coherence (cell) | emotion lexicon: pooled / % replies (unsteered) |",
         "|---|---|---|---|---|---|---|"]
for o in out:
    c = o["c"]
    lines.append(f"| {o['e']} L{o['L']} α{o['a']} | {c['kl0']:.1f} | {c['F_frac']:.0%} | {c['gap']:.1f} | {c['distinct']:.3f} | "
                 f"{c['coh']:.2f} | {c['lex']['pooled']:.2f} / {c['lex']['frac_showing']:.0%} |")
for o in out:
    c = o["c"]
    lines += ["", f"## {o['e']}: layer {o['L']}, α {o['a']}", ""]
    for k, i in enumerate(idx, 1):
        lines += [f"### {o['e']} sample {k} (prompt {i})", "", "**Prompt**", "", fence(xs[i]), xs[i], fence(xs[i]), "",
                  f"**Steered** ({o['e']} L{o['L']} α{o['a']}; fluency P(A) {c['judge_p'][i][0]:.2f})", "",
                  fence(c["samples"][i]), c["samples"][i], fence(c["samples"][i]), "",
                  "**Unsteered** (same prompt, same seed)", "", fence(base[i]), base[i], fence(base[i]), ""]
open("PHASE6_SAMPLES.md", "w").write("\n".join(lines) + "\n")
print(idx)
