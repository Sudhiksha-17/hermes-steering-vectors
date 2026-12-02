"""Write PHASE5_RESULTS.md from a finished (or partial) Phase 5 run. CPU only; safe to run on partial output.
Usage: python phase5_report.py <run_dir> <exit_code>"""
import glob
import json
import os
import sys

run, rc = sys.argv[1], sys.argv[2]
L = [f"# Phase 5 (scoped): varied-alpha training and the alpha diagnostic", "",
     f"Run: `{os.path.relpath(run, '/root/hermes-steering-vectors')}`; runner exit code {rc} "
     f"({'COMPLETE' if rc == '0' else 'INCOMPLETE: see the log and PHASE5_STATUS.md'}).", ""]

wp = f"{run}/windows.json"
if os.path.exists(wp):
    L += ["## Alpha windows (training pool train[192:448])", "",
          "| vector | canonical α | window | cells (α: KL0, F/KL0, criterion B, coherence; * = in window) |", "|---|---|---|---|"]
    for k, w in json.load(open(wp)).items():
        cells = "; ".join(f"{c['alpha']}: {c['kl0']:.0f}, {c['F_frac']:.0%}, {c['critB']:.2f}, {c['coh']:.2f}{'*' if c['in_window'] else ''}"
                          for c in w["cells"])
        L.append(f"| {k} | {w['canonical']} | {w['window']}{' FLAGGED' if w['flagged_canonical_fails'] else ''} | {cells} |")
    L.append("")

dp = f"{run}/alpha_diag.json"
if os.path.exists(dp):
    D = json.load(open(dp))
    L += ["## Alpha diagnostic (headline)", "",
          "Per vector: α varied at eval time (canonical × 0.5, 0.75, 1, 1.25, 1.5), heldout[0:100]. "
          "rho_p = Spearman(α, steered behavior); rho_q = Spearman(α, behavior induced by the emitted prompt S_α); "
          "matched-S wins = fraction of α_i whose own S_i gives the lowest KL(p_αi ‖ q(S_j)) among the five S_j "
          "(chance 20%); distinct S = number of different greedy prompts across the five α. "
          "**T0 (untrained, steered) is the control: T learned magnitude only where it beats T0.**", "",
          "| vector | kind | rho_p | T rho_q | T0 rho_q | T matched-S wins (mean rank) | T0 matched-S wins (mean rank) | T distinct S | T0 distinct S |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k, r in D.items():
        t, t0 = r["models"]["T"], r["models"]["T0"]
        L.append(f"| {k} | {r['kind']} | {r['rho_p']:+.2f} | {t['rho_q']:+.2f} | {t0['rho_q']:+.2f} | "
                 f"{t['diag_win']:.0%} ({t['diag_mean_rank']:.1f}) | {t0['diag_win']:.0%} ({t0['diag_mean_rank']:.1f}) | "
                 f"{t['n_distinct_S']} | {t0['n_distinct_S']} |")
    L.append("")
    for k, r in D.items():
        L += [f"### {k} ({r['kind']})", "",
              "| α | in window | steered behavior (pooled / % showing) | T: S_α | T: q behavior | T0: S_α | T0: q behavior | KL rung0 |",
              "|---|---|---|---|---|---|---|---|"]
        for i, a in enumerate(r["alphas"]):
            iw = "—" if r["in_window"] is None else ("yes" if r["in_window"][i] else "no")
            t, t0 = r["models"]["T"], r["models"]["T0"]
            esc = lambda s: s.replace("|", "\\|").replace("\n", " ")
            L.append(f"| {a} | {iw} | {r['p_pooled'][i]:.2f} / {r['p_showing'][i]:.0%} | {esc(t['S'][i])} | "
                     f"{t['q_pooled'][i]:.2f} / {t['q_showing'][i]:.0%} | {esc(t0['S'][i])} | "
                     f"{t0['q_pooled'][i]:.2f} / {t0['q_showing'][i]:.0%} | {r['kl_rung0'][i]:.1f} |")
        for m in ("T", "T0"):
            L += ["", f"KL(p_αi ‖ q(S_j)) for {m} (rows i = steered α, columns j = prompt emitted at α_j):", "",
                  "| | " + " | ".join(f"S@{a}" for a in r["alphas"]) + " |", "|---" * (len(r["alphas"]) + 1) + "|"]
            for i, a in enumerate(r["alphas"]):
                L.append(f"| p@{a} | " + " | ".join(("**%.1f**" if j == i else "%.1f") % v
                                                   for j, v in enumerate(r["models"][m]["kl"][i])) + " |")
        L.append("")

ev = sorted(glob.glob("/root/hermes-steering-vectors/runs/phase2_eval_T_*_phase5.json"))
if ev:
    E = json.load(open(ev[-1]))
    L += ["## Held-out table (secondary)", "", f"`{os.path.relpath(ev[-1], '/root/hermes-steering-vectors')}`", "",
          "| vector | α | better baseline | T best-of-K vs better | vs floor | T greedy vs better | greedy S |", "|---|---|---|---|---|---|---|"]
    for r in E["results"]:
        row = {x["label"]: x for x in r["rows"]}
        b, g = row.get("T best-of-K"), row.get("T greedy")
        fmt = lambda x: f"{x['vs_better']:+.1%}" if x else "—"
        L.append(f"| {r['name']} L{r['layer']} | {r['alpha']} | {r['better']} | {fmt(b)} | "
                 f"{(b['vs_floor'] if b else float('nan')):+.1%} | {fmt(g)} | {r['greedy'][:90].replace('|', '/')!r} |")
    L.append("")
open("/root/hermes-steering-vectors/PHASE5_RESULTS.md", "w").write("\n".join(L) + "\n")
print("wrote PHASE5_RESULTS.md")
