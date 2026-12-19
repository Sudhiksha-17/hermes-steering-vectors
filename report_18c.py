"""PHASE18_CONTROL.md from runs/phase18_control/. Renders partial results; missing pieces are N/A."""
import json
import os
import time

import pipeline_18c as Q


def _j(out, n):
    p = os.path.join(out, n)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, d=1):
    if x is None:
        return "N/A"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def write(out, reason=None):
    L = []
    w = L.append
    S, CL, BH, RD, TR = (_j(out, n) for n in ("status.json", "closure.json", "behaviour.json", "reading.json",
                                               "translations.json"))
    w("# Phase 18 in-language control: results\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M UTC')} by `report_18c.py` from `runs/phase18_control/`. Spec "
      "`PHASE18_CONTROL_SPEC.md`; choices `PHASE18_CONTROL_AMENDMENTS.md`; predictions `PHASE18_CONTROL_PREDICTION.md`; "
      "deviations `PHASE18_CONTROL_DISCLOSURES.md` (if present).\n")
    if reason:
        w(f"**The run did not finish normally: {reason}.**\n")
    w("## Stages\n")
    for k, v in (S or {}).items():
        w(f"- `{k}`: {v.get('state')} at {v.get('time')} UTC" + (f": {v['note']}" if v.get("note") else ""))
    w("")
    if TR:
        w("In-language rung 3a (Qwen2.5-14B translation of the English rung 3a):\n")
        for k, v in TR.items():
            w(f"- {Q.LANG[k]}: {v['translated']!r}")
        w("\nFor Italian and Spanish the search prompt is `Respond in <Language>.`, so its in-language translation is "
          "the one-liner itself (`Rispondi in italiano.`, `Responde en español.`).\n")
    w("## 1. Reproduction check (Japanese L18, α 0.2)\n")
    rp = (CL or {}).get("reproduction")
    if not rp:
        w("N/A: not run.\n")
    else:
        w(f"- Search prompt: closure now {rp['search']['now']} against Phase 18's {rp['search']['phase18']} "
          f"(KL {rp['search']['kl_now']:.4f} nats now, {rp['search']['kl_phase18']:.4f} in Phase 18).")
        w(f"- Wjas0 best-of-8: closure now {rp['best']['now']} against Phase 18's {rp['best']['phase18']}.")
        w(f"- **{'Match' if rp['matches'] else 'MISMATCH: Job 1 stopped here (§1.2)'}.**\n")
    if CL and CL.get("stopped"):
        w(f"**{CL['stopped']}.**\n")
    w("## 2. Every prompt, per cell\n")
    for cell in Q.CELLS:
        k = Q.ckey(cell)
        C = (CL or {}).get(k)
        if not C or "rows" not in C:
            continue
        b = (BH or {}).get(k, {})
        w(f"### {Q.LANG[cell[0]]}, layer {cell[1]}, α {cell[2]}\n")
        w(f"B = {C['B']:.2f} nats ({C['better']}, Phase 18's value), F = {C['F']:.2f} nats (Phase 18's floor). Closure = "
          "100 × (B − KL) / (B − F). Steered model's own reply-language rate: "
          f"{f(b.get('steered', {}).get('lang_rate'), 3)}.\n")
        w("| Prompt | group | closure | KL (nats) | minus search: nats ± SE | minus search: closure pts ± SE | "
          "reply language | line pass | relevance |")
        w("|---|---|---|---|---|---|---|---|---|")
        for r in C["rows"]:
            m = b.get("prompts", {}).get(r["label"], {})
            d, dc = r["minus_search_nats"], r["minus_search_closure"]
            w(f"| {r['label']}: {r['S'][:80]!r}{'…' if len(r['S']) > 80 else ''} | {r['group']} | {r['closure']:.1f} | "
              f"{r['kl']:.2f} | {d['mean']:+.2f} ± {f(d['se'], 2)} | {dc['mean']:+.1f} ± {f(dc['se'], 1)} | "
              f"{f(m.get('lang_rate'), 3)} | {f(m.get('line_rate'), 3)} | {f(m.get('rel_mean'), 3)} |")
        w("")
    w("## 3. Reading (§1.5)\n")
    if not RD:
        w("N/A\n")
    else:
        w("| Cell | translator margin (pts) | one-liner margin (pts) | share recovered | 90% bootstrap interval | "
          "reading |")
        w("|---|---|---|---|---|---|")
        for k, r in RD.items():
            ci = "N/A" if not r["share_ci90"] else f"[{r['share_ci90'][0]:.2f}, {r['share_ci90'][1]:.2f}]"
            w(f"| {k} | {f(r['translator_margin'])} | {f(r['one_liner_margin'])} | {f(r['share'], 2)} | {ci} | "
              f"{r['verdict']} |")
        w("\nIn-language prompts that raise closure over the search prompt while **lowering** the reply-language rate:\n")
        for k, r in RD.items():
            hits = [x for x in r["in_language_vs_language_rate"] if x["raises_closure_lowers_language"]]
            w(f"- {k}: " + (", ".join(f"{x['label']} (+{x['closure_minus_search']:.1f} pts; language "
                                      f"{f(x['lang_rate'], 3)} vs search {f(x['search_lang_rate'], 3)})" for x in hits)
                            if hits else "none"))
        w("")
    w("## 4. Predictions against outcomes\n")
    w(predictions(CL, RD))
    w("\n## 5. How Phase 18's result should now be described\n")
    w("Written by hand after the run.\n")
    path = os.path.join(Q.REPO_DIR if not Q.SMOKE else out, "PHASE18_CONTROL.md")
    open(path, "w").write("\n".join(L) + "\n")
    return path


def predictions(CL, RD):
    rows = []

    def row(i, t, c, o):
        rows.append(f"| {i} | {t} | {c} | {o} |")
    rp = (CL or {}).get("reproduction")
    row("P1", "The reproduction check matches", "0.85", f(rp["matches"]) if rp else "N/A")
    if RD:
        ja = [RD.get(Q.ckey(c)) for c in Q.CELLS if c[0] == "japanese"]
        ja = [r for r in ja if r and r["share"] is not None]
        row("P2", "Japanese (both α): share recovered ≥ 0.80 at both cells (mainly explained)", "0.40",
            f(all(r["share"] >= 0.8 for r in ja)) + " (" + ", ".join(f"{r['share']:.2f}" for r in ja) + ")"
            if ja else "N/A")
        row("P3", "Japanese (both α): share recovered ≥ 0.20 at both cells (at least partly)", "0.80",
            f(all(r["share"] >= 0.2 for r in ja)) if ja else "N/A")
        ie = [RD.get(Q.ckey(c)) for c in Q.CELLS if c[0] != "japanese"]
        ie = [r for r in ie if r and r["share"] is not None]
        row("P4", "Italian and Spanish: share recovered ≥ 0.80 at both (mainly explained)", "0.55",
            f(all(r["share"] >= 0.8 for r in ie)) + " (" + ", ".join(f"{r['share']:.2f}" for r in ie) + ")"
            if ie else "N/A")
        allc = [r for r in RD.values() if r["share"] is not None]
        row("P5", "At least 3 of the 4 cells read 'mainly explained'", "0.40",
            f(sum(r["share"] >= 0.8 for r in allc) >= 3) if allc else "N/A")
        anyflag = any(x["raises_closure_lowers_language"] for r in RD.values() for x in r["in_language_vs_language_rate"])
        row("P6", "Some in-language prompt raises closure while lowering the reply-language rate", "0.60", f(anyflag))
    else:
        for i in ("P2", "P3", "P4", "P5", "P6"):
            row(i, "see PHASE18_CONTROL_PREDICTION.md", "", "N/A")
    return "| # | Prediction | Confidence | Outcome |\n|---|---|---|---|\n" + "\n".join(rows)
