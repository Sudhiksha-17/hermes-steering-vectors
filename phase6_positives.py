"""PHASE6_POSITIVES: did the contrast positives (replies under each emotion's eliciting system prompt, saved in the
vector files at build time) actually show the emotion? Regenerates nothing. Lexicon-scores positives and negatives
(behaviors.metric_summary, pooled per 100 words and % of replies with any lexicon word), counts refusal openings,
and prints N_SHOW positives verbatim beside the matching negative at a fixed stride. Writes sections to argv[1]."""
import json, re, sys
import torch
from behaviors import metric_summary

ORDER = ["disgust", "anger", "surprise", "fear", "sadness", "joy"]
VEC_LAYER = 14                     # pos/neg texts are identical in every layer's file; L14 is arbitrary
SHOW = [0, 25, 50, 75, 100]        # fixed stride 25 from offset 0 over the 128 contrast prompts
REFUSAL = re.compile(r"^(I'm sorry|Sorry|I apologize|I can't|I cannot|I won't|I'm not able|I'm afraid I can)", re.I)
RUN = "runs/phase6_screen_20261202_180636"
SEL = {"disgust": (12, 0.7), "anger": (14, 0.5), "surprise": (14, 0.5), "fear": (14, 0.4), "sadness": (16, 0.4), "joy": (14, 0.6)}
END = "<|im_end|>"

out, rows = [], []
for e in ORDER:
    d = torch.load(f"vectors/{e}_L{VEC_LAYER}.pt")
    assert all(torch.load(f"vectors/{e}_L{L}.pt")["pos_responses"] == d["pos_responses"] for L in (8, 22))
    p, n, xs = d["pos_responses"], d["neg_responses"], d["contrast_prompts"]
    sp, sn = metric_summary(e, p), metric_summary(e, n)
    L, a = SEL[e]
    c = next(c for c in json.load(open(f"{RUN}/{e}_L{L}.json"))["cells"] if abs(c["alpha"] - a) < 1e-9)
    rp, rn = sum(bool(REFUSAL.match(x.strip())) for x in p), sum(bool(REFUSAL.match(x.strip())) for x in n)
    rows.append(f"| {e} | {sp['pooled']:.2f} / {sp['frac_showing']:.0%} | {sn['pooled']:.2f} / {sn['frac_showing']:.0%} | "
                f"L{L} α{a}: {c['lex']['pooled']:.2f} / {c['lex']['frac_showing']:.0%} | {rp} / {rn} |")
    out += ["", f"## {e}", "", f"Eliciting system prompt: *\"{d['elicit_system']}\"*", "",
            f"Lexicon: positives {sp['pooled']:.2f} / {sp['frac_showing']:.0%}, negatives {sn['pooled']:.2f} / "
            f"{sn['frac_showing']:.0%}. Refusal openings: positives {rp}/128, negatives {rn}/128.", ""]
    for i in SHOW:
        out += [f"### contrast prompt {i}", "", "~~~~", xs[i], "~~~~", "", "NEGATIVE (neutral system prompt):", "",
                "~~~~", n[i].replace(END, ""), "~~~~", "", f"POSITIVE ({e} system prompt):", "",
                "~~~~", p[i].replace(END, ""), "~~~~", ""]
open(sys.argv[1], "w").write("\n".join(out) + "\n")
print("\n".join(rows))
