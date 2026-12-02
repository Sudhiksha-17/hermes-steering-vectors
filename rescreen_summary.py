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

RUN_DIRS = sys.argv[1:] or ["/workspace/runs/phase4_rescreen_A", "/workspace/runs/phase4_rescreen_B",
                            "/workspace/runs/phase4_rescreen_C"]
N_READ = 20
OUT_MD = "/workspace/runs/phase4_rescreen_summary.md"
OUT_READ = "/workspace/runs/phase4_rescreen_read.json"


def main():
    res = {}
    for d in RUN_DIRS:
        for f in glob.glob(f"{d}/*_L*.json"):
            r = json.load(open(f))
            res[(r["name"], r["layer"])] = r
    beh = [b for b in RS.BEHAVIORS if any(k[0] == b for k in res)]
    layers = sorted({k[1] for k in res})
    lines = ["# Phase 4 re-screen summary", "",
             f"Run dirs: {', '.join(RUN_DIRS)}. Bars: strict coherence >= {RS.COH_STRICT}, lenient >= {RS.COH_LENIENT} "
             "(judge P(A)>=0.5 rate on 256 pool samples).", "",
             "## Behavior reached while coherent (shift / required shift; >= 1.00 meets the B criterion)", "",
             "Cell: best ratio at strict bar / at lenient bar; `-` = no cell clears the bar with any positive shift.", "",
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
                xs = [(c["metric"] - r["baseline_metric"]) / need for c in r["cells"] if c["coh"] >= thr]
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
              "| behavior | layer | alpha | KL0 | F | F/KL0 | presence | distinct | shift/req | judge coh | broken | bar |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for b, L, c in sorted(auto_rows, key=lambda t: (t[0], t[1], t[2]["alpha"])):
        r = res[(b, L)]
        bar = "STRICT" if c["strict"] else "lenient" if c["lenient"] else "below both"
        lines.append(f"| {b} | {L} | {c['alpha']} | {c['kl0']:.1f} | {c['F']:.1f} | {c['F_frac']:.0%} | "
                     f"{c['presence']:.1f} | {c['distinct']:.3f} | {(c['metric'] - r['baseline_metric']) / r['need']:.2f} | "
                     f"{c['coh']:.2f} | {c['broken']:.2f} | {bar} |")
    open(OUT_MD, "w").write("\n".join(lines) + "\n")
    json.dump(reads, open(OUT_READ, "w"), indent=1, ensure_ascii=False)
    print("\n".join(lines))
    print(f"\n{len(res)} (behavior, layer) sweeps, {sum(len(r['cells']) for r in res.values())} cells; "
          f"{len(auto_rows)} auto-pass cells -> {OUT_READ}")


if __name__ == "__main__":
    main()
