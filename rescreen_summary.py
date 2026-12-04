"""Summarize the Phase 4 re-screen (rescreen_p4.py --stage screen) across run dirs.

Per (behavior, layer): the largest behavior shift (as a fraction of the 0.5 x contrast requirement, i.e. 1.0 = the
B criterion just met) reached in any cell whose judge coherence clears each bar; the auto-pass cells (G, D, B all
true) with their coherence; and, for every auto-pass cell, a blind sample dump for hand reading.
"""
import glob
import json
import random
import sys

import rescreen_p4 as RS
import torch
from behaviors import shift_b

from common import OUT_DIR, VEC_DIR  # repo-relative, resolved in common.py
RUN_DIRS = sys.argv[1:] or [f"{OUT_DIR}/phase4_rescreen_A", f"{OUT_DIR}/phase4_rescreen_B",
                            f"{OUT_DIR}/phase4_rescreen_C"]
N_READ = 20
OUT_MD = f"{OUT_DIR}/phase4_rescreen_summary_pooled.md"   # Phase 5: pooled B; the old file is kept
OUT_READ = f"{OUT_DIR}/phase4_rescreen_read_pooled.json"


def main():
    res, bases, src = {}, {}, {}
    for d in RUN_DIRS:
        bases[d] = json.load(open(f"{d}/baseline.json"))["samples"]
        for f in glob.glob(f"{d}/*_L*.json"):
            r = json.load(open(f))
            res[(r["name"], r["layer"])] = r
            if r["name"] not in src:
                v = torch.load(f"{RS.VEC_DIR}/{r['name']}_L{RS.SAVED_VEC_LAYER}.pt")
                src[r["name"]] = (v["pos_responses"], v["neg_responses"])
            for c in r["cells"]:      # Phase 5 criterion B: pooled ratio + fraction showing; legacy mean kept
                sb = shift_b(r["name"], c["samples"], bases[d], *src[r["name"]])
                c["ratio_legacy"], c["ratio"], c["show"] = sb["ratio_mean_legacy"], sb["ratio"], sb["show"]["steered"]
                c["ok"]["B"] = sb["B"]
                c["auto_pass"] = all(c["ok"].values())
                c["strict"] = c["auto_pass"] and c["coh"] >= RS.COH_STRICT
                c["lenient"] = c["auto_pass"] and c["coh"] >= RS.COH_LENIENT
    beh = [b for b in RS.BEHAVIORS if any(k[0] == b for k in res)]
    layers = sorted({k[1] for k in res})
    lines = ["# Phase 4 re-screen summary", "",
             f"Run dirs: {', '.join(RUN_DIRS)}. Bars: strict coherence >= {RS.COH_STRICT}, lenient >= {RS.COH_LENIENT} "
             "(judge P(A)>=0.5 rate on 256 pool samples).", "",
             "Criterion B = POOLED shift ratio (sum of hits / sum of words over all 256 replies; Phase 5 fix). "
             "The per-reply-mean ratio it replaces is shown as `legacy`.", "",
             "## Behavior reached while coherent AND G-passing (pooled shift / required shift; >= 1.00 meets B)", "",
             "Cell: best pooled ratio at strict bar / at lenient bar, among cells that also pass G "
             "(the old table did not require G, which is how emoji showed 54 and 66); `-` = none.", "",
             "| behavior | " + " | ".join(f"L{L}" for L in layers) + " |", "|---|" + "---|" * len(layers)]
    reads, auto_rows = [], []
    for b in beh:
        row = []
        for L in layers:
            r = res.get((b, L))
            if r is None:
                row.append("n/a")
                continue
            need = r["need"]
            best = {}
            for bar, thr in (("s", RS.COH_STRICT), ("l", RS.COH_LENIENT)):
                xs = [c["ratio"] for c in r["cells"] if c["coh"] >= thr and c["ok"]["G"]]
                best[bar] = max(xs) if xs else None
            fmt = lambda x: "-" if x is None or x <= 0 else f"{x:.2f}"
            row.append(f"{fmt(best['s'])} / {fmt(best['l'])}")
            for c in r["cells"]:
                if c["auto_pass"]:
                    auto_rows.append((b, L, c))
                    rng = random.Random(hash((b, L, c["alpha"])) % 2**31)
                    idx = rng.sample(range(len(c["samples"])), N_READ)
                    reads.append(dict(behavior=b, layer=L, alpha=c["alpha"], coh=c["coh"],
                                      items=[dict(i=i, pA=c["judge_p"][i][0], text=c["samples"][i]) for i in idx]))
        lines.append(f"| {b} | " + " | ".join(row) + " |")
    lines += ["", "## Every auto-pass cell (G, D, B all pass)", "",
              "| behavior | layer | alpha | KL0 | F | F/KL0 | presence | distinct | pooled shift/req | legacy | showing | judge coh | broken | bar |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b, L, c in sorted(auto_rows, key=lambda t: (t[0], t[1], t[2]["alpha"])):
        r = res[(b, L)]
        bar = "STRICT" if c["strict"] else "lenient" if c["lenient"] else "below both"
        lines.append(f"| {b} | {L} | {c['alpha']} | {c['kl0']:.1f} | {c['F']:.1f} | {c['F_frac']:.0%} | "
                     f"{c['presence']:.1f} | {c['distinct']:.3f} | {c['ratio']:.2f} | {c['ratio_legacy']:.2f} | {c['show']:.0%} | "
                     f"{c['coh']:.2f} | {c['broken']:.2f} | {bar} |")
    open(OUT_MD, "w").write("\n".join(lines) + "\n")
    json.dump(reads, open(OUT_READ, "w"), indent=1, ensure_ascii=False)
    print("\n".join(lines))
    print(f"\n{len(res)} (behavior, layer) sweeps, {sum(len(r['cells']) for r in res.values())} cells; "
          f"{len(auto_rows)} auto-pass cells -> {OUT_READ}")


if __name__ == "__main__":
    main()
