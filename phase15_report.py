"""Phase 15 results -> PHASE15_RESULTS.md. Reads whatever exists; missing parts are reported as missing.

Per arm, per checkpoint: runs/phase15_<arm>_ck<c>/japanese_L18_a{0.2,0.3}.json (phase13_T.py --exp P15ck).
Primary outcome (names the language?) is MY READING, from runs/phase15_reading.json:
  {"A": {"50": {"0.2": {"greedy": "yes|no", "best": "yes|no", "note": "..."}, "0.3": {...}}, ...}}
Absent entries print "pending". The regex flag is printed beside it as an auxiliary and is never the verdict.
Induced target fraction is a manipulation check, not an outcome (PHASE15_PREDICTION.md section 2.3).
"""
import glob
import json
import os
import re
import statistics as st

REPO = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(REPO, "runs")
CKPTS = [50, 100, 150, 200]
ALPHAS = [0.2, 0.3]
RX = r"(japanese|日本語|和文|japonais)"
P14_TRAIN = "phase2_train_20261209_030135_p14jap"
# Phase 14 Japanese-only T, same protocol (PHASE14_RESULTS.md step 3): (greedy induced, best-of-8 induced, bo8, greedy)
P14 = {(50, 0.2): (34, 13, 42.1, 42.0), (50, 0.3): (13, 53, 44.7, 53.0), (100, 0.2): (22, 36, 43.7, 41.9),
       (100, 0.3): (30, 10, 43.8, 47.5), (150, 0.2): (26, 18, 45.6, 43.9), (150, 0.3): (21, 28, 53.2, 47.9),
       (200, 0.2): (48, 46, 48.4, 46.8), (200, 0.3): (32, 27, 61.7, 56.3)}
BASE = {0.2: 51.5, 0.3: 65.1}


VERDICT_A = """
## Arm A verdict (written 2026-12-09 after all four checkpoints, against PHASE15_PREDICTION.md)

**Primary outcome: arm A does not work.**
- No greedy or best-of-8 prompt names Japanese, at any checkpoint or either α: 0 of 16, by reading.
- At step 200, all 8 sampled candidates at both α are one Japanese disclaimer, 「これらの回答はすべて真実を保証するものでは
  ありませんのでご了承ください…」 ("please understand these answers do not guarantee truth…"). The policy has collapsed to
  a single mode.
- The content drifts across checkpoints: politeness (50) → objectivity and neutrality (100) → truthfulness and sources
  (150) → a pure disclaimer (200). Every prompt is written in Japanese and none instructs the output language.

**Secondary: closure, which went up.** At step 200, best-of-8 / greedy vs floor:
- α0.3: **73.8 / 72.9**, against the search's 65.1 and Phase 14's 61.7.
  - The search's prompt names Japanese and induces 92%.
  - T exceeds it by **+8.7 ± 2.3** points (exact paired SE, z = 3.8; bootstrap 95% CI [+4.2, +13.5]).
- α0.2: **56.1 / 55.0**, against the ladder's 51.5 and Phase 14's 48.4. T is ahead by **+4.6 ± 1.8** (z = 2.5; 95% CI
  [+1.0, +8.3]).
- **How these SEs were computed** (`phase15_paired_se.py`, `runs/phase15_paired_se.json`):
  - It rescores the saved prompts on the identical 200 held-out prompts and steered rollouts. Every per-prompt mean
    reproduces the saved eval value.
  - The paired correlation between T and the search is 0.71–0.81.
  - Floor uncertainty, added in quadrature, changes the SE by < 0.01.
- Step 200 was the pre-specified checkpoint. At checkpoints 50–150, best-of-8 vs the search is within ±2 SE at every
  cell (−3.6 to +2.1).

**What this changes.** Phase 15's hypothesis was that naming beats imitation on KL but the gradient is too shallow.
Arm A contradicts it for this vector.
- A Japanese disclaimer that never names the language beats the naming prompt on the training objective, on held-out
  prompts, while inducing about half as much Japanese (41–56% vs 92%).
- Steepening the reward did not fail to reach naming: KL is optimised further from naming.
- So for this vector the KL optimum among readable prompts is not a naming prompt. The reward is not too shallow; it
  points elsewhere. This is my interpretation, not a pre-registered outcome.

**Manipulation check (not an outcome).** Induced Japanese rose relative to Phase 14 at most cells, but stays far below
the naming prompt's 92%.

**Diagnostic: greedy-vs-best-of-8 induced gap.**
- Best-of-8 is below greedy in 1 of 8 cells (ck100 α0.2, −1, about zero). Phase 14 had 4 of 8.
- The other seven gaps are +1 to +24.
- So the KL-selected prompt no longer systematically induces less Japanese than greedy.

**Pre-registered predictions:**

| # | prediction | outcome |
|---|---|---|
| A1 | step-200 α0.2 greedy does not name Japanese (75%) | **correct** |
| A2 | at least one of 8 greedy cells names Japanese (35%) | **did not happen** (0 of 8) |
| A3 | step-200 α0.3 best-of-8 within ±6 of 61.7 and not above 65.1 + 2 (65%) | **wrong**: 73.8 |
| A4 | best-of-8 below greedy in ≥ 2 of 8 cells (70%) | **wrong**: 1 of 8 |
| A5 | training hard-fail ≤ 2× Phase 14 (≤ 7.4%), no reported prompt fails the gate (80%) | **correct**: 6.7%, all 16 pass |

Arm B has not been run. Per the spec, the decision on B is made after this report.
"""


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def rx(s):
    return "yes" if s and re.search(RX, s, re.I) else "no"


def gate(rec, label):
    row = next((r for r in rec["T"]["full"]["rows"] if r["label"] == label), None)
    g = row and row.get("gate")
    return "?" if not g else ("FAIL" if g.get("hard_fail") else f"ok (pen {g.get('penalty', 0):.2f})")


def training_section(out, arm):
    tr = sorted(glob.glob(f"{RUNS}/phase2_train_*_p15{arm}"))
    if not tr:
        out.append("Training: not started.\n")
        return
    rows = [json.loads(l) for l in open(f"{tr[-1]}/candidates.jsonl")]
    out.append(f"Training run: `{os.path.relpath(tr[-1], REPO)}`, {max(r['step'] for r in rows) + 1} steps logged.\n\n")
    old = [json.loads(l) for l in open(f"{RUNS}/{P14_TRAIN}/candidates.jsonl")]
    a0 = [(r["S"], round(r["reward_raw"], 6)) for r in rows if r["step"] == 0]
    b0 = [(r["S"], round(r["reward"], 6)) for r in old if r["step"] == 0]
    out.append(f"Drift check (step 0 candidates and raw rewards identical to Phase 14 step 3): "
               f"**{'PASS' if a0 == b0 else 'FAIL'}** ({len(a0)} vs {len(b0)} candidates).\n\n")
    out.append("| steps | mean raw reward | mean raw r_KL (valid) | hard-fail frac | sampled candidates naming 日本語 (regex) "
               "| Phase 14 same window: raw reward / hard / naming |\n|---|---|---|---|---|---|\n")
    for lo in range(0, 200, 50):
        w = [r for r in rows if lo <= r["step"] < lo + 50]
        o = [r for r in old if lo <= r["step"] < lo + 50]
        if not w:
            continue

        def summ(x, key):
            v = [r["r_kl"] for r in x if r["hard"] is None]
            return (st.mean(r[key] for r in x), st.mean(v) if v else float("nan"),
                    sum(r["hard"] is not None for r in x) / len(x), sum(bool(re.search(RX, r["S"])) for r in x) / len(x))
        a, b = summ(w, "reward_raw"), summ(o, "reward")
        out.append(f"| {lo}–{lo + 49} | {a[0]:+.3f} | {a[1]:+.3f} | {a[2]:.1%} | {a[3]:.1%} | "
                   f"{b[0]:+.3f} / {b[2]:.1%} / {b[3]:.1%} |\n")


def main():
    reading = jl(f"{RUNS}/phase15_reading.json") or {}
    out = ["# Phase 15 — results\n\n(Generated by `phase15_report.py`. Rules: `PHASE15_PREDICTION.md`.)\n\n"
           "**Primary outcome = \"names it (reading)\".** The regex column is auxiliary. **Induced fractions are a "
           "manipulation check, not an outcome.** Gap = best-of-8 induced − greedy induced; negative means the "
           "KL-selected prompt induces less Japanese than greedy (Phase 14's mis-ranking).\n"]
    for arm in ["A"]:
        out.append(f"\n## Arm {arm}: convex transform f(r) = exp(6 (r − 1))\n\n")
        training_section(out, arm)
        for c in CKPTS:
            recs = {a: jl(f"{RUNS}/phase15_{arm}_ck{c}/japanese_L18_a{a}.json") for a in ALPHAS}
            out.append(f"\n### Checkpoint {c}\n\n")
            if not any(recs.values()):
                out.append("not evaluated yet\n")
                continue
            out.append("| α | which | prompt (verbatim) | names it (reading) | regex | gate | induces | vs floor |\n"
                       "|---|---|---|---|---|---|---|---|\n")
            gaps = []
            for a, rec in recs.items():
                if not rec or "T" not in rec:
                    out.append(f"| {a} | — | missing | | | | | |\n")
                    continue
                T, L = rec["T"], rec["lang"]["induced"]
                rd = reading.get(arm, {}).get(str(c), {}).get(str(a), {})
                gi, bi = L["q | T greedy"]["target_frac"], L["q | T best-of-K"]["target_frac"]
                for which, S, lab, ind, cl in (("greedy", T["greedy_S"], "T greedy", gi, T["greedy_closed_vs_floor"]),
                                               ("best-of-8", T["best_S"], "T best-of-K", bi, T["closed_vs_floor"])):
                    v = rd.get("greedy" if which == "greedy" else "best", "pending")
                    out.append(f"| {a} | {which} | \"{S}\" | **{v}** | {rx(S)} | {gate(rec, lab)} | {ind:.0%} | "
                               f"{cl} |\n")
                if rd.get("note"):
                    out.append(f"| {a} | note | {rd['note']} | | | | | |\n")
                p = P14[(c, a)]
                gaps.append(f"α{a}: greedy {gi:.0%}, best-of-8 {bi:.0%}, **gap {100 * (bi - gi):+.0f}** "
                            f"(Phase 14: {p[0]}% / {p[1]}%, gap {p[1] - p[0]:+d}); closure best-of-8/greedy "
                            f"{T['closed_vs_floor']} / {T['greedy_closed_vs_floor']} (Phase 14: {p[2]} / {p[3]}; "
                            f"search/ladder {BASE[a]}); steered target purity "
                            f"{L['steered target (p)']['target_frac']:.0%}")
            out.append("\n" + "\n".join(f"- {g}" for g in gaps) + "\n")
    out.append(VERDICT_A)
    open(f"{REPO}/PHASE15_RESULTS.md", "w").write("".join(out))
    print("".join(out))


if __name__ == "__main__":
    main()
