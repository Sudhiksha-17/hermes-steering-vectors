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
- ~~So for this vector the KL optimum among readable prompts is not a naming prompt. The reward is not too shallow;
  it points elsewhere.~~ **Withdrawn after the ablation below.** Disclaimer + naming beats the disclaimer alone by
  +3.0 ± 1.4 (α0.2) and +5.9 ± 1.8 (α0.3). So the KL objective does reward naming on top of the disclaimer; T never
  sampled that combination.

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


ABL_LABELS = {"D_ja": "1. disclaimer (T step 200, verbatim)", "N_en": "2. naming (search prompt)",
              "D_ja+N_en": "3. disclaimer + naming", "D_en": "4. English disclaimer (control)",
              "N_en+D_en": "5. naming + English disclaimer", "R0": "Qwen default (rung 0)",
              "N_ja": "naming, written in Japanese", "P_ja": "Japanese politeness (Phase 14 T)",
              "N_en+D_ja": "naming + disclaimer (other order)", "D_ja+N_ja": "disclaimer + Japanese naming",
              "D_en+N_en": "English disclaimer + naming (other order)"}
ABL_PRIMARY = ["D_ja", "N_en", "D_ja+N_en", "D_en", "N_en+D_en"]
ABL_SUPP = ["R0", "N_ja", "P_ja", "N_en+D_ja", "D_ja+N_ja", "D_en+N_en"]
ABL_READING = """
### Reading (written after the numbers)

**Q1. Does naming add closure on top of the disclaimer? Yes.**
- Disclaimer + naming (prompt 3) vs the disclaimer alone (prompt 1):
  - α0.2: **+3.0 ± 1.4** (z 2.2, 95% CI [+0.3, +5.7]).
  - α0.3: **+5.9 ± 1.8** (z 3.3, CI [+2.5, +9.4]).
- Against the naming prompt alone: +6.5 ± 1.1 and +11.4 ± 1.2.
- Prompt 3 is the best prompt in the ablation at both α: **58.0 and 76.6** closure. It beats T's step-200 prompt and
  the search, and it induces 95% Japanese.
- Order matters. Naming then disclaimer (supplementary) is not better than the disclaimer alone (−1.0 ± 1.6,
  −1.9 ± 2.1).
- So the disclaimer does not capture everything, and the forward-KL optimum among readable prompts *does* name the
  language. My arm A interpretation ("the reward points elsewhere") is withdrawn.
- Arm A's failure to name looks like an **optimisation failure**. T collapsed onto a disclaimer mode (all 8 candidates
  identical by step 200) and never sampled the better combination. The objective was not anti-naming.

**Q2. Does the English disclaimer score close to the Japanese one? No, far from it.**
- English disclaimer (4) vs the Japanese one (1): **−67.1 ± 2.7 (α0.2) and −85.8 ± 4.0 (α0.3)**.
- Alone it is worse than Qwen's default prompt (closure −12 / −15), and it induces 0% Japanese.
- It also hard-fails the readability gate (the judge or perplexity component, not the structural check). It is scored
  anyway.
- So the disclaimer's advantage is **not** language-independent hedging that matches degraded output.
- Its content still matters, but only once the output is Japanese:
  - Naming + English disclaimer (5) beats naming alone by **+5.8 ± 0.5 and +8.3 ± 0.6** (z 13–14).
  - It is level with the Japanese disclaimer alone (+2.3 ± 1.7, +2.7 ± 2.1).
- Content also separates the two Japanese-written prompts of matched style. The disclaimer beats the Phase 14
  politeness prompt by 12.0 ± 0.9 and 14.3 ± 1.2.
- **Summary:** the disclaimer wins by combining two components that add up.
  - Its Japanese script gets the output into Japanese.
  - Its hedging content then matches something else in the steered distribution.

**Q3. Is the disclaimer's advantage concentrated where steered output is most degraded? No.**
- The test is the Spearman ρ between the per-prompt advantage (naming KL − disclaimer KL) and degradation.
- **Perplexity under the unsteered model:** ρ = +0.01 [−0.13, +0.16] at α0.2, −0.08 [−0.23, +0.06] at α0.3.
- **Off-script character rate:** ρ = +0.01 [−0.14, +0.15] and −0.05 [−0.19, +0.09].
- **Scale-free version** (advantage / KL₀): ρ = −0.01 and −0.11, both CIs including 0.
- The tertile means are flat within their SEs.
- Caveat: the degradation range is narrow.
  - The off-script rate averages 0.5% (α0.2) and 0.2% (α0.3).
  - The two measures barely agree (ρ = +0.16 and +0.05).
  - The steered model's own replies carry disclaimer markers at 4% / 2%, against 1% unsteered (8 vs 2 of 200; not
    significant).
- So this is "no detectable concentration on mechanically degraded prompts". It is not proof that the hedging matches
  nothing about the steered output. What the hedging content matches remains open.

**Pre-registered ablation predictions** (`PHASE15_ABLATION.md`):

| # | prediction | outcome |
|---|---|---|
| P1 | disclaimer beats English disclaimer by > 2 SE at both α (80%) | **correct** (z −26, −27) |
| P2 | disclaimer beats Japanese politeness prompt by > 2 SE at α0.3 (50%) | **correct** (+14.3 ± 1.2) |
| P3 | disclaimer + naming beats both components at α0.3 (60%) | **correct** (+5.9 ± 1.8, +11.4 ± 1.2) |
| P4 | Japanese-written naming ≥ English naming at both α (55%) | **wrong**: −19.6, −20.0 |
| P5 | steered replies carry more disclaimer markers than unsteered (40%) | directionally (4% / 2% vs 1%), not significant |
| Q3 | advantage concentrated on degraded prompts, ρ > 0 on both measures (45%) | **wrong**: ρ ≈ 0, CIs include 0 |

**Where this leaves the arm B decision (no run).**
- The reward does favour a prompt that names Japanese, as long as naming is combined with the disclaimer's content.
- The bottleneck in arm A is exploration and mode collapse. Neither the sign of the objective nor T's architecture is
  the problem.
- That argues against arm B as specified, because it adds an induced-fraction term the KL objective does not need.
  The arms more likely to help are an entropy or diversity term, or a larger G.
- This is interpretation, not a tested outcome.
"""


def ablation_section(out):
    ab = jl(f"{RUNS}/phase15_ablation.json")
    if not ab:
        return
    out.append("\n## Ablation: disclaimer vs naming vs both (no training; rules `PHASE15_ABLATION.md`)\n\n"
               "**Method.**\n"
               "- Held-out scoring is identical to the eval: Japanese L18, the same 200 held-out prompts and steered "
               "rollouts, the same floor and B.\n"
               "- Closure is vs floor, in points. Δ values are exact paired differences with SE (floor uncertainty "
               "in quadrature) and a bootstrap 95% CI. Positive Δ means the row closes more than the reference.\n"
               "- The eval's anchors were reproduced: the disclaimer at α0.2 gives 55.0, and the naming prompt gives "
               "51.5 and 65.1.\n"
               "- **Induced Japanese is a manipulation check, not an outcome.**\n"
               "- \"disclaimer markers\" is the share of q(·|S) replies matching the disclaimer regex.\n")
    for a, c in ab["cells"].items():
        s = c["_steered"]
        out.append(f"\n### α{a} (B {c['_B']:.2f}, F {c['_F']:.2f}; the steered model's own replies: "
                   f"{s['induced_ja']:.0%} Japanese, {s['disclaimer_rate']:.0%} disclaimer markers)\n\n"
                   "| prompt | closure vs floor | Δ vs naming (2) | 95% CI | Δ vs disclaimer (1) | 95% CI | "
                   "induced Japanese | disclaimer markers |\n|---|---|---|---|---|---|---|---|\n")
        for grp in (ABL_PRIMARY, ABL_SUPP):
            for k in grp:
                r = c[k]
                vn, vd = r["vs_N_en"], r["vs_D_ja"]
                f = lambda v: f"{v['diff']:+.1f} ± {v['se']:.1f}"
                g = lambda v: f"[{v['ci'][0]:+.1f}, {v['ci'][1]:+.1f}]"
                out.append(f"| {ABL_LABELS[k]} | {r['closure']:.1f} | {f(vn) if k != 'N_en' else '—'} | "
                           f"{g(vn) if k != 'N_en' else ''} | {f(vd) if k != 'D_ja' else '—'} | "
                           f"{g(vd) if k != 'D_ja' else ''} | {r['induced_ja']:.0%} | {r['disclaimer_rate']:.0%} |\n")
            if grp is ABL_PRIMARY:
                out.append("| *supplementary* | | | | | | | |\n")
        dg = c["_degradation"]
        out.append(f"\n**Degradation of the steered rollouts.** Unsteered perplexity has median {dg['ppl_median']:.2f}. "
                   f"The off-script character rate has mean {dg['offscript_mean']:.3f}. The two measures correlate at "
                   f"Spearman {dg['spearman_ppl_offscript']:+.2f}.\n\n"
                   "Is the advantage concentrated where the steered output is most degraded? Per-prompt advantage in "
                   "nats, by degradation tertile (low → high), with each tertile's share of the total:\n\n"
                   "| comparison | measure | Spearman ρ [95% CI] | low | mid | high |\n|---|---|---|---|---|---|\n")
        for kk, v in c["_concentration"].items():
            for m, cc in v.items():
                out.append(f"| {kk} | {m} | {cc['rho']:+.2f} [{cc['ci'][0]:+.2f}, {cc['ci'][1]:+.2f}] | " +
                           " | ".join(f"{t['mean']:+.2f} ± {t['se']:.2f} ({t['share']:.0%})" for t in cc["tertiles"])
                           + " |\n")
    out.append("\nPrompts (verbatim): " + "; ".join(f"**{k}**: \"{v}\"" for k, v in ab["prompts"].items()) + "\n")
    if ABL_READING:
        out.append(ABL_READING)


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
    ablation_section(out)
    open(f"{REPO}/PHASE15_RESULTS.md", "w").write("".join(out))
    print("".join(out))


if __name__ == "__main__":
    main()
