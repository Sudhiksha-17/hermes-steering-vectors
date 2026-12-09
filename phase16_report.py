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
    windows(out, col)
    probe_table(out, col)
    open(f"{REPO}/PHASE16_RESULTS.md", "w").write("".join(out))
    print("".join(out))


if __name__ == "__main__":
    main()
