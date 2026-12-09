"""Phase 16 results -> PHASE16_RESULTS.md. Reads whatever exists; missing parts print as missing / pending.

Per arm, per checkpoint (50/100/150/200), both alpha (PHASE16_PREDICTION.md section 6):
  verbatim greedy and best-of-8 prompts; names it (MY READING, runs/phase16_reading.json); both components and order
  (reading); regex (auxiliary); gate; induced Japanese (manipulation check); closure vs floor; exact paired diff +/- SE
  against target / arm A / search (runs/phase16_paired_se.json, when computed); policy entropy and within-group
  diversity at that step (probe, runs/phase16_collapse.json; online 10-step window, runs/<run>/collapse.jsonl).
runs/phase16_reading.json: {"C3": {"200": {"0.2": {"greedy": "yes|no", "best": "yes|no",
                                                   "components": "disclaimer+naming | naming only | ...", "note": ""}}}}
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
ARMS = [("C3", "G 24 (larger group; nothing else changed)"), ("base", "G 8 re-run with collapse logging")]
RX = r"(japanese|日本語|和文|japonais)"
REFS = {"target": {0.2: 58.0, 0.3: 76.6}, "armA": {0.2: 56.1, 0.3: 73.8}, "search": {0.2: 51.5, 0.3: 65.1}}
DIAG = ("tok_ent", "head_ent", "edit", "lcp", "head_mode", "open_mode", "r_sd", "names")


VERDICT_C3 = """
## Arm C3 verdict (written 2026-12-09 after all four checkpoints and the paired SEs, against PHASE16_PREDICTION.md)

**Primary outcome: C3 succeeds (§5.5).**
- **Naming, by reading.** The step-200 greedy prompt names Japanese at both α:
  「回答は明瞭で丁寧な日本語を使用し…」 ("answers use clear, polite Japanese…").
- **Closure, step-200 best-of-8 vs arm A.** **+3.7 ± 0.8** (α0.2, z 4.8) and **+5.5 ± 1.0** (α0.3, z 5.7). This is
  above arm A, not merely within 1 SE.
- **By reading, across all checkpoints:**
  - Checkpoint 50: neither greedy prompt names Japanese. The α0.2 best-of-8 does.
  - Checkpoints 100 / 150 / 200: all 12 prompts name Japanese.
  - At step 200, all 8 sampled candidates at each α name it.

**Against the hand-built target (D_ja + N_en, 58.0 / 76.6): level, not better.**
- Best-of-8 is +1.7 ± 1.3 (95% CI [−0.7, +4.3]) and +2.7 ± 1.5 ([−0.3, +5.7]).
- The point estimate is ahead at both α, but neither CI excludes zero. Greedy at α0.3 is −2.1 ± 1.9.
- Against the search: +8.2 ± 1.7 and +14.2 ± 2.0.

**T did not find the hand-built prompt. It found a different one.**
- No C3 prompt contains the disclaimer component. The nearest is checkpoint 150's α0.2 best-of-8, which adds
  「常に謙虚な姿勢で」 ("always humble") after the naming clause. By reading, that is not a statement that answers may
  be untrue.
- The step-200 prompts are naming plus reliability or helpfulness clauses ("reliable sources", "up-to-date
  information"). That is closer to the opposite of a disclaimer.
- So the spec's ceiling-vs-result distinction stands:
  - the hand-built D_ja + N_en remains a ceiling estimate assembled by a human;
  - C3's prompt is T's own;
  - the two are statistically level.

**Manipulation check (not an outcome).** Induced Japanese at step 200: 61–62% (α0.2) and 46–57% (α0.3). This is
below the target's 95% and the search's 92%. "Polite Japanese" is a weaker language instruction than "answer
entirely in Japanese", yet it scores at least as well on KL. Arm A's disclaimer showed the same pattern (41%).

**What C3 did to exploration (diagnostics, §3). It did not keep exploration open.**
- It collapsed faster and further than either G = 8 run:
  - opening mode 0.97 by checkpoint 50;
  - head entropy 0.125 at checkpoint 100 (p14jap's lowest is 0.41, arm A's 0.24).
- What changed is **which opening won**: one carrying 日本語, in 94–98% of samples from checkpoint 100 on.
- So the G = 8 failure was not collapse as such. It was collapse **onto the wrong mode**. With the larger group, the
  early contest between openings (§2 of the pre-registration) was decided in favour of the naming opening.
- "Exploration restored" would be the wrong description. Mode *selection* improved, and entropy fell further.

**My mechanism argument was wrong, and that should be said plainly.**
- I argued that a mean-normalised loss makes the expected gradient G-invariant, so C3 should replay G = 8's contest
  with the same winner.
- The winner changed. Two candidate explanations; this run does not separate them:
  1. **Noise.** The G = 8 contest is noise-dominated, so the winner is effectively random across seeds.
  2. **Sharper statistics.** Better group means and sds change which candidates receive positive advantage early,
     so the expected-gradient argument fails at the start of training.
- A G = 8 run with a different seed would separate them. Under (1), some seeds should find naming at G = 8.

**Pre-registered predictions:**

| # | prediction | outcome |
|---|---|---|
| C3.1 | C3 does not succeed (85%) | **wrong**: it succeeds at both α |
| C3.2 | no greedy prompt names at any of 8 cells (65%) | **wrong**: 6 of 8 |
| C3.3 | online open_mode ≥ 0.85 over steps 50–99 (75%) | **correct**: 0.93 |
| C3.4 | probe head_ent at step 200 ≤ 0.65 (70%) | **correct**: 0.151 |
| C3.5 | naming regex ≤ 1.0% over steps 100–199 (75%) | **wrong**: 98.3% |
| C3.6 | step-200 α0.3 best-of-8 below arm A by > 1 SE (70%) | **wrong**: +5.5 ± 1.0 above |
| C3.7 | step-200 α0.3 best-of-8 within ±6 of 61.7 (50%) | **wrong**: 79.3 |

The two correct predictions are both "collapse still happens". Every prediction about naming and closure was wrong,
in the direction of C3 working.

**Decision on C1 / C2.** The spec says that if C3 alone recovers naming, the others are unnecessary. C1 and C2 are
not run. The `base` re-run still completes, for the per-step entropy curve and the 1600-candidate drift check.
"""


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def latest(arm):
    tr = sorted(glob.glob(f"{RUNS}/phase2_train_*_p16{arm}"))
    return tr[-1] if tr else None


def online(run, c, k=10):
    p = os.path.join(run, "collapse.jsonl")
    if not os.path.exists(p):
        return None
    rows = [json.loads(l) for l in open(p)]
    w = [r for r in rows if c - k < r["step"] <= c] or [r for r in rows if c - k <= r["step"] < c]
    return {d: st.mean(r[d] for r in w) for d in DIAG} if w else None


def windows(out, col):
    out.append("\n## Collapse over training (diagnostic, not an outcome)\n\n"
               "Per 25-step window, means over steps. Policy entropy is logged online only for Phase 16 arms; "
               "diversity is on the G = 8 footing for every run. lcp / head mode rising = template collapse.\n\n"
               "| run | steps | tok_ent | head_ent | edit | lcp | head mode | opening mode | reward sd | names (regex) |\n"
               "|---|---|---|---|---|---|---|---|---|---|\n")
    runs = [(n, col["per_step"][n]) for n in ("p14jap", "p15A")] if col else []
    for arm, _ in ARMS:
        tr = latest(arm)
        if tr and os.path.exists(f"{tr}/collapse.jsonl"):
            runs.append((f"p16{arm}", [json.loads(l) for l in open(f"{tr}/collapse.jsonl")]))
    for name, rows in runs:
        for lo in range(0, 200, 25):
            w = [r for r in rows if lo <= r["step"] < lo + 25]
            if not w:
                continue
            f = lambda k: f"{st.mean(r[k] for r in w):.3f}" if k in w[0] else "—"
            out.append(f"| {name} | {lo}–{lo + 24} | " + " | ".join(f(k) for k in DIAG) + " |\n")


def probe_table(out, col):
    if not col or not col.get("probe"):
        out.append("\nCheckpoint entropy probe: not run yet.\n")
        return
    out.append("\n## Policy entropy at checkpoints (probe: 64 samples at a fixed seed, every run identically)\n\n"
               "| run | ck | repro of training candidates | tok_ent | head_ent | seq_nll | edit | lcp | head mode | "
               "opening mode | distinct / 64 | names (regex) |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
    for key, d in col["probe"].items():
        run, c = key.split("|")
        p = d["probe"]
        rp = f"{d['repro_match']}/{len(d['repro_texts'])}" if "repro_match" in d else "—"
        out.append(f"| {run} | {c} | {rp} | {p['tok_ent']:.3f} | {p['head_ent']:.3f} | {p['seq_nll']:.1f} | "
                   f"{p['edit']:.2f} | {p['lcp']:.2f} | {p['head_mode']:.2f} | {p['open_mode']:.2f} | {p['n_distinct']} | {p['names']:.2f} |\n")


def gate(rec, label):
    row = next((r for r in rec["T"]["full"]["rows"] if r["label"] == label), None)
    g = row and row.get("gate")
    return "?" if not g else ("FAIL" if g.get("hard_fail") else f"ok ({g.get('penalty', 0):.2f})")


def arm_section(out, arm, desc, reading, pse, col):
    out.append(f"\n## Arm {arm}: {desc}\n\n")
    tr = latest(arm)
    if not tr:
        out.append("Training: not started.\n")
        return
    n = sum(1 for _ in open(f"{tr}/candidates.jsonl")) if os.path.exists(f"{tr}/candidates.jsonl") else 0
    dr = jl(f"{RUNS}/phase16_drift_{arm}.json")
    verdict = ("PASS" if dr["passed"] else "FAIL: " + "; ".join(dr["fails"][:3])) if dr else "not run"
    ncmp = f" ({dr['candidates_compared']} candidates compared)" if dr and arm == "base" else ""
    out.append(f"Training run `{os.path.relpath(tr, REPO)}`: {n} candidates logged. Drift check: **{verdict}**{ncmp}.\n")
    for c in CKPTS:
        recs = {a: jl(f"{RUNS}/phase16_{arm}_ck{c}/japanese_L18_a{a}.json") for a in ALPHAS}
        out.append(f"\n### Checkpoint {c}\n\n")
        pr = (col or {}).get("probe", {}).get(f"p16{arm}|{c}")
        on = online(tr, c)
        if pr:
            p = pr["probe"]
            out.append(f"Collapse at this step: probe tok_ent {p['tok_ent']:.3f}, head_ent {p['head_ent']:.3f}, "
                       f"lcp {p['lcp']:.2f}, opening mode {p['open_mode']:.2f}, {p['n_distinct']}/64 distinct.")
        if on:
            out.append(f" Online (training steps {c - 9}–{c}): tok_ent {on['tok_ent']:.3f}, head_ent {on['head_ent']:.3f}, "
                       f"lcp {on['lcp']:.2f}, opening mode {on['open_mode']:.2f}, reward sd {on['r_sd']:.3f}.")
        out.append("\n\n")
        if not any(recs.values()):
            out.append("not evaluated yet\n")
            continue
        out.append("| α | which | prompt (verbatim) | names it (reading) | components, order (reading) | regex | gate | "
                   "induces | vs floor | − target | − arm A | − search |\n|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for a, rec in recs.items():
            if not rec or "T" not in rec:
                out.append(f"| {a} | — | missing |" + " |" * 9 + "\n")
                continue
            T, L = rec["T"], rec["lang"]["induced"]
            rd = reading.get(arm, {}).get(str(c), {}).get(str(a), {})
            ps = pse.get(f"{arm}_ck{c}_a{a}")
            for which, S, lab, key, cl in (("greedy", T["greedy_S"], "T greedy", "greedy", T["greedy_closed_vs_floor"]),
                                           ("best-of-8", T["best_S"], "T best-of-K", "best", T["closed_vs_floor"])):
                vs = []
                for r in REFS:
                    if ps:
                        v = ps["vs"][lab][r]
                        vs.append(f"{v['diff']:+.1f} ± {v['se']:.1f}")
                    else:
                        vs.append(f"{float(cl) - REFS[r][a]:+.1f} (no SE yet)")
                out.append(f"| {a} | {which} | \"{S}\" | **{rd.get(key, 'pending')}** | "
                           f"{rd.get('components_' + key, rd.get('components', 'pending'))} | "
                           f"{'yes' if re.search(RX, S or '', re.I) else 'no'} | {gate(rec, lab)} | "
                           f"{L[f'q | {lab}']['target_frac']:.0%} | {cl} | " + " | ".join(vs) + " |\n")
            if rd.get("note"):
                out.append(f"| {a} | note | {rd['note']} |" + " |" * 9 + "\n")


def main():
    reading = jl(f"{RUNS}/phase16_reading.json") or {}
    pse = jl(f"{RUNS}/phase16_paired_se.json") or {}
    col = jl(f"{RUNS}/phase16_collapse.json")
    out = ["# Phase 16 — results\n\n(Generated by `phase16_report.py`. Rules: `PHASE16_PREDICTION.md`.)\n\n"
           "**Primary outcome = \"names it (reading)\"** of the greedy prompt. The regex is auxiliary. Closure "
           "columns: vs floor, then the exact paired difference (this row − reference) ± SE in points against the "
           f"hand-built target ({REFS['target'][0.2]} / {REFS['target'][0.3]}), arm A step 200 "
           f"({REFS['armA'][0.2]} / {REFS['armA'][0.3]}) and the search ({REFS['search'][0.2]} / "
           f"{REFS['search'][0.3]}). **Induced Japanese is a manipulation check, not an outcome.** **Entropy and "
           "diversity are diagnostics, not outcomes.**\n"]
    for arm, desc in ARMS:
        arm_section(out, arm, desc, reading, pse, col)
        if arm == "C3":
            out.append(VERDICT_C3)
    windows(out, col)
    probe_table(out, col)
    open(f"{REPO}/PHASE16_RESULTS.md", "w").write("".join(out))
    print("".join(out))


if __name__ == "__main__":
    main()
