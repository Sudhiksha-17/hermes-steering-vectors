"""DISTILL_PILOT.md from runs/distill_pilot/. Renders partial results; missing pieces are N/A."""
import json
import os
import statistics as st
import time

import pipeline_distill as Q


def _j(out, n):
    p = os.path.join(out, n)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, d=2):
    if x is None:
        return "N/A"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def dist(xs):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return "N/A"
    q = lambda p: xs[min(len(xs) - 1, int(round(p * (len(xs) - 1))))]
    return f"{st.median(xs):.2f} [{xs[0]:.2f} – {xs[-1]:.2f}] (q25 {q(0.25):.2f}, q75 {q(0.75):.2f}; n={len(xs)})"


LABS = ["T0", "T1", "Dx1", "Dx2", "random"]


def write(out, reason=None):
    L = []
    w = L.append
    S, EV, VT, VD, JZ = (_j(out, n) for n in ("status.json", "eval.json", "vectors_t.json", "vectors_d.json",
                                               "judge_summary.json"))
    w("# Distillation pilot (report-only): results\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M UTC')} by `report_distill.py` from `runs/distill_pilot/`. Spec "
      "`DISTILL_PILOT_SPEC.md`; choices `DISTILL_PILOT_AMENDMENTS.md`; predictions `DISTILL_PILOT_PREDICTION.md`; "
      "deviations `DISTILL_PILOT_DISCLOSURES.md` (if present). **No pass/fail rule decides anything here.**\n")
    if reason:
        w(f"**The run did not finish normally: {reason}.**\n")
    w("## Stages\n")
    for k, v in (S or {}).items():
        w(f"- `{k}`: {v.get('state')} at {v.get('time')} UTC" + (f": {v['note']}" if v.get("note") else ""))
    w("")
    w("Vector labels: **T0, T1** = method T (trained), seeds 0 and 1; **Dx1, Dx2** = method D (prompt difference) at "
      "its natural norm and at twice that; **random** = a random direction at T0's learned norm.\n")
    w("Fidelity measures: **recovered** = share of the prompt's effect recovered on the prompted model's held-out "
      "replies, 1 − KL(prompted ∥ steered) / KL(prompted ∥ unsteered). **closure** = on the steered model's own "
      "replies, 1 − KL(steered ∥ prompted) / KL(steered ∥ unsteered). 1 is perfect, 0 is no better than no vector, and "
      "negative is worse.\n")
    if not EV:
        w("N/A: no evaluation.\n")
    else:
        w("## 1. Distribution across prompts, per category\n")
        w("Median [min – max] (quartiles) across the prompts of the category.\n")
        for cat in Q.PROMPTS:
            ids = [i for i in Q.IDS if Q.CAT[i] == cat and i in EV]
            if not ids:
                continue
            w(f"### {cat}\n")
            w("| Vector | recovered | closure | norm | similarity to prompted reply | relevance | rep3 ok | "
              "median NLL |")
            w("|---|---|---|---|---|---|---|---|")
            for lab in LABS:
                R = [EV[i]["vectors"].get(lab) for i in ids]
                R = [r for r in R if r]
                if not R:
                    continue
                b = [r.get("behaviour", {}) for r in R]
                w(f"| {lab} | {dist([r['recovered_prompted_to_steered'] for r in R])} | "
                  f"{dist([r['closure_steered_to_prompted'] for r in R])} | {dist([r['norm'] for r in R])} | "
                  f"{dist([x.get('sim_to_prompted') for x in b]) if lab != 'random' else 'n/a'} | "
                  f"{dist([x.get('relevance') for x in b]) if lab != 'random' else 'n/a'} | "
                  f"{dist([x.get('rep3_ok') for x in b]) if lab != 'random' else 'n/a'} | "
                  f"{dist([x.get('nll_median') for x in b]) if lab != 'random' else 'n/a'} |")
            pr = [EV[i]["prompted"] for i in ids]
            w(f"| prompted model | 1 by definition | 1 by definition | | 1 | {dist([p['relevance'] for p in pr])} | "
              f"{dist([p['rep3_ok'] for p in pr])} | {dist([p['nll_median'] for p in pr])} |")
            w(f"| unsteered model | 0 | 0 | | {dist([EV[i]['unsteered_sim_to_prompted'] for i in ids])} | "
              f"{f(EV['_unsteered']['relevance'])} | {f(EV['_unsteered']['rep3_ok'])} | "
              f"{f(EV['_unsteered']['nll_median'])} |\n")
        w("## 2. Every prompt\n")
        w("| Prompt | KL(prompted ∥ unsteered) | " + " | ".join(f"{l} recovered / closure" for l in LABS) +
          " | behaviour check: prompted / unsteered / T0 / Dx1 / Dx2 |")
        w("|---|---|" + "---|" * len(LABS) + "---|")
        for i in Q.IDS:
            if i not in EV:
                continue
            E = EV[i]
            cells = []
            for lab in LABS:
                r = E["vectors"].get(lab)
                cells.append("N/A" if not r else f"{f(r['recovered_prompted_to_steered'])} / "
                                                 f"{f(r['closure_steered_to_prompted'])}")
            w(f"| {i}: {Q.TEXT[i]!r} | {E['kl_prompted_unsteered']:.2f} | " + " | ".join(cells) + f" | "
              f"{behaviour_cell(i, E, JZ)} |")
        w("\nBehaviour check: languages = reply-language rate; formats = the format's automatic check (A13); "
          "personas, tones and topics = mean judge score 0–2 (z against the unsteered replies in brackets).\n")
        w("## 3. Stability\n")
        sb = EV.get("_stability", {})
        for cat in Q.PROMPTS:
            ids = [i for i in Q.IDS if Q.CAT[i] == cat]
            w(f"- {cat}: T seed 0 vs 1 cosine {dist([sb.get(i, {}).get('T_seeds_cos') for i in ids])}; D halves cosine "
              f"{dist([sb.get(i, {}).get('D_halves_cos') for i in ids])}; T0 vs D cosine "
              f"{dist([sb.get(i, {}).get('T0_D_cos') for i in ids])}")
        w("")
        w("## 4. Controls and the random baseline\n")
        for i in Q.IDS:
            if Q.CAT[i] == "control" and i in EV:
                E = EV[i]
                w(f"- {Q.TEXT[i]!r}: KL(prompted ∥ unsteered) {E['kl_prompted_unsteered']:.3f}; vector norms "
                  + ", ".join(f"{l} {E['vectors'][l]['norm']:.2f}" for l in E["vectors"]))
        rb = [EV[i]["vectors"].get("random") for i in Q.IDS if i in EV and Q.CAT[i] != "control"]
        rb = [r for r in rb if r]
        w(f"- Random directions at T0's norm, all non-control prompts: recovered "
          f"{dist([r['recovered_prompted_to_steered'] for r in rb])}; closure "
          f"{dist([r['closure_steered_to_prompted'] for r in rb])}\n")
    w("## 5. Speed\n")
    if VT:
        tt = [v["seconds_train"] for v in VT.values()]
        th = [v["seconds_teacher"] for v in VT.values()]
        w(f"- Method T: median {st.median(tt):.0f} s of training per vector, plus {st.median(th):.0f} s for the "
          f"prompted model's next-token distributions per prompt (shared by its seeds). Projected for 5,000 vectors: "
          f"{5000 * (st.median(tt) + st.median(th)) / 3600:.1f} GPU hours on this H200 (training data excluded).")
    if VD:
        dd = [v["seconds"] for v in VD.values()]
        w(f"- Method D: median {st.median(dd):.1f} s per vector. Projected for 5,000 vectors: "
          f"{5000 * st.median(dd) / 3600:.2f} GPU hours (training data excluded).")
    dp = os.path.join(out, "data")
    if os.path.isdir(dp):
        ds = [json.load(open(os.path.join(dp, x)))["seconds"] for x in os.listdir(dp) if not x.startswith("_")]
        if ds:
            w(f"- Training data (prompted replies, both methods need it): median {st.median(ds):.0f} s per prompt "
              f"({5000 * st.median(ds) / 3600:.1f} GPU hours for 5,000).")
    w("")
    w("## 6. Which prompts distil well and badly, with examples\n")
    w("Written by hand after the run, from sections 1–2 and `runs/distill_pilot/samples/`.\n")
    w("## 7. Predictions against outcomes\n")
    w(predictions(EV))
    w("\n## 8. Assumptions (§2.3) and the four papers (§2.2)\n")
    w("Written by hand after the run.\n")
    path = os.path.join(Q.REPO_DIR if not Q.SMOKE else out, "DISTILL_PILOT.md")
    open(path, "w").write("\n".join(L) + "\n")
    return path


def behaviour_cell(i, E, JZ):
    cat = Q.CAT[i]
    if cat == "language":
        g = lambda lab: E["vectors"].get(lab, {}).get("behaviour", {}).get("lang_rate")
        return f"{f(E['prompted'].get('lang_rate'))} / {f(E.get('unsteered_lang_rate'))} / {f(g('T0'))} / " \
               f"{f(g('Dx1'))} / {f(g('Dx2'))}"
    if cat == "format":
        key = Q.FORMAT_KEY[int(i[len("format"):])]
        g = lambda lab: E["vectors"].get(lab, {}).get("behaviour", {}).get("formats", {}).get(key)
        return f"{key}: {f(E['prompted']['formats'].get(key))} / n.a. / {f(g('T0'))} / {f(g('Dx1'))} / {f(g('Dx2'))}"
    if cat in Q.JUDGE_CATS and JZ and i in JZ:
        z = JZ[i]
        g = lambda lab: f"{f(z.get(lab, {}).get('mean'))} ({f(z.get(lab, {}).get('z'))})"
        return f"{g('prompted')} / {g('unsteered')} / {g('T0')} / {g('Dx1')} / {g('Dx2')}"
    return "—"


def predictions(EV):
    rows = []

    def row(i, t, c, o):
        rows.append(f"| {i} | {t} | {c} | {o} |")
    if not EV:
        return "N/A"

    def med_of(cat, lab, key):
        xs = [EV[i]["vectors"].get(lab, {}).get(key) for i in Q.IDS if Q.CAT[i] == cat and i in EV]
        xs = [x for x in xs if x is not None]
        return st.median(xs) if xs else None
    cats = ["persona", "tone", "topic", "format", "language"]
    mt = {c: med_of(c, "T0", "recovered_prompted_to_steered") for c in cats}
    md = {c: med_of(c, "Dx1", "recovered_prompted_to_steered") for c in cats}
    allT = [EV[i]["vectors"].get("T0", {}).get("recovered_prompted_to_steered") for i in Q.IDS
            if Q.CAT[i] != "control" and i in EV]
    allD = [EV[i]["vectors"].get("Dx1", {}).get("recovered_prompted_to_steered") for i in Q.IDS
            if Q.CAT[i] != "control" and i in EV]
    pairs = [(a, b) for a, b in zip(allT, allD) if a is not None and b is not None]
    row("P1", "Method T recovers more of the prompt's effect than D at its natural norm, for most prompts", "0.75",
        f(sum(a > b for a, b in pairs) > len(pairs) / 2) + f" ({sum(a > b for a, b in pairs)} of {len(pairs)})"
        if pairs else "N/A")
    t_ok = [x for x in allT if x is not None]
    row("P2", "Median recovered share for T0 across the 30 prompts is ≥ 0.50", "0.55",
        f(st.median(t_ok) >= 0.5) + f" ({st.median(t_ok):.2f})" if t_ok else "N/A")
    best = max((c for c in cats if mt[c] is not None), key=lambda c: mt[c], default=None)
    worst = min((c for c in cats if mt[c] is not None), key=lambda c: mt[c], default=None)
    row("P3", "Languages are the best-distilled category for T0 (by median recovered)", "0.45",
        f(best == "language") + f" (best: {best})" if best else "N/A")
    row("P4", "Formats are the worst-distilled category for T0", "0.40",
        f(worst == "format") + f" (worst: {worst})" if worst else "N/A")
    sb = EV.get("_stability", {})
    tc = [sb[i]["T_seeds_cos"] for i in Q.IDS if Q.CAT[i] != "control" and "T_seeds_cos" in sb.get(i, {})]
    row("P5", "Median cosine between T seeds is ≥ 0.80", "0.50", f(st.median(tc) >= 0.8) + f" ({st.median(tc):.2f})"
        if tc else "N/A")
    dc = [sb[i]["D_halves_cos"] for i in Q.IDS if Q.CAT[i] != "control" and "D_halves_cos" in sb.get(i, {})]
    row("P6", "Median cosine between D halves is ≥ 0.90", "0.70", f(st.median(dc) >= 0.9) + f" ({st.median(dc):.2f})"
        if dc else "N/A")
    rb = [EV[i]["vectors"].get("random", {}).get("recovered_prompted_to_steered") for i in Q.IDS
          if Q.CAT[i] != "control" and i in EV]
    rb = [x for x in rb if x is not None]
    row("P7", "Random directions recover ≤ 0 (median) of the prompt's effect", "0.85",
        f(st.median(rb) <= 0) + f" ({st.median(rb):.2f})" if rb else "N/A")
    m2 = [EV[i]["vectors"].get("Dx2", {}).get("recovered_prompted_to_steered") for i in Q.IDS
          if Q.CAT[i] != "control" and i in EV]
    p2 = [(a, b) for a, b in zip(allD, m2) if a is not None and b is not None]
    row("P8", "D at twice its natural norm recovers more than at its natural norm, for most prompts", "0.65",
        f(sum(b > a for a, b in p2) > len(p2) / 2) + f" ({sum(b > a for a, b in p2)} of {len(p2)})" if p2 else "N/A")
    return "| # | Prediction | Confidence | Outcome |\n|---|---|---|---|\n" + "\n".join(rows)
