"""Writes PHASE27A_RESULTS.md (and PHASE27A_EXAMPLES.md) from runs/phase27a/ (spec §10). Readings are computed exactly
as fixed in PHASE27A_SPEC.md §8 and PHASE27A_AMENDMENTS.md."""
import json
import math
import os
import time

import numpy as np

import pipeline_27a as Q

LABEL = {"self": "target (itself)", "target": "target", "halfA": "half-data A", "halfB": "half-data B",
         "x0.9": "target 0.9×", "x1.1": "target 1.1×", "M": "M (trained)", "D2": "D2", "oracle": "Respond in X.",
         "inlang": "in-language one-liner", "none": "no prompt", "random": "random direction"}
ORDER = ["self", "halfA", "halfB", "x0.9", "x1.1", "M", "D2", "inlang", "oracle", "none", "random"]


def J(out, name):
    p = os.path.join(out, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, d=2):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "N/A"
    return f"{x:.{d}f}"


def q(s, n=500):
    s = (s or "").replace("\n", " ⏎ ").replace("|", "\\|").replace("`", "'")
    return (s if len(s) <= n else s[:n] + "…")


def band(x):
    if x is None:
        return "N/A"
    return "≥ 0.80: near the ceiling" if x >= Q.BAND_HI else ("0.50 to 0.80: partial" if x >= Q.BAND_LO
                                                              else "< 0.50: large prompt-specific gap")


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def readings(out):
    """§8 readings, per language and pooled (A15-A16)."""
    C = J(out, "closure.json")
    BH = J(out, "behaviour.json") or {}
    keys = [k for k in Q.KEYS if k in C["langs"]]
    R = dict(per={}, pooled={})
    for k in keys:
        cl = C["langs"][k].get("closure", {})
        hv = [cl.get("halfA"), cl.get("halfB")]
        opt = mean(hv) if None not in hv else None
        ceil = {"optimistic": opt, "M": cl.get("M"), "D2": cl.get("D2")}
        sh = {n: (cl["inlang"] / v if (v is not None and v > 0) else None) for n, v in ceil.items()}
        sh_or = {n: (cl["oracle"] / v if (v is not None and v > 0) else None) for n, v in ceil.items()}
        b = BH.get(k, {})
        si = b.get("inlang", {}).get("main", {}).get("success")
        st_ = b.get("target", {}).get("main", {}).get("success")
        R["per"][k] = dict(ceil=ceil, x09=cl.get("x0.9"), x11=cl.get("x1.1"), self=cl.get("self"),
                           inlang=cl.get("inlang"), oracle=cl.get("oracle"), share=sh, share_oracle=sh_or,
                           parity=(si - st_) if None not in (si, st_) else None, s_inlang=si, s_target=st_)
    P = R["pooled"]
    full = [k for k in keys if all(x is not None for x in R["per"][k]["ceil"].values())]
    for n in ("optimistic", "M", "D2"):
        ks = [k for k in keys if R["per"][k]["ceil"][n] is not None]
        P[f"ceil_{n}"] = mean([R["per"][k]["ceil"][n] for k in ks]) if len(ks) == len(keys) else None
        P[f"n_{n}"] = len(ks)
        il = mean([R["per"][k]["inlang"] for k in keys])
        orc = mean([R["per"][k]["oracle"] for k in keys])
        den = P[f"ceil_{n}"]
        P[f"share_{n}"] = il / den if (den is not None and den > 0) else None
        P[f"share_oracle_{n}"] = orc / den if (den is not None and den > 0) else None
        rs = [R["per"][k]["share"][n] for k in keys]
        P[f"share_{n}_mean_of_ratios"] = mean(rs) if None not in rs else None
        P[f"band_{n}"] = band(P[f"share_{n}"])
        P[f"ci_{n}"] = boot_share(C, keys, n) if P[f"share_{n}"] is not None else None
    for n, c in (("x09", "x0.9"), ("x11", "x1.1"), ("self", "self"), ("inlang", "inlang"), ("oracle", "oracle")):
        vals = [R["per"][k][n] for k in keys]
        P[n] = mean(vals) if None not in vals else None
    pv = [R["per"][k]["parity"] for k in keys]
    P["parity"] = mean(pv) if None not in pv else None
    P["n_langs"] = len(keys)
    P["full_langs"] = len(full)
    return R


def boot_share(C, keys, n):
    """90% percentile bootstrap of the pooled share (A16): questions resampled jointly across languages, B and the KL
    means recomputed, F fixed."""
    rng = np.random.default_rng(Q.BOOT_SEED)
    nq = len(C["langs"][keys[0]]["per"]["none"])
    idx = rng.integers(0, nq, (Q.N_BOOT, nq))
    il, ce = [], []
    for k in keys:
        cell = C["langs"][k]
        F = cell["F"]
        Bm = np.array(cell["per"]["none"])[idx].mean(1)

        def clos(c):
            return 100 * (Bm - np.array(cell["per"][c])[idx].mean(1)) / (Bm - F)
        il.append(clos("inlang"))
        if n == "optimistic":
            ce.append((clos("halfA") + clos("halfB")) / 2)
        else:
            ce.append(clos(n))
    il, ce = np.mean(il, 0), np.mean(ce, 0)
    s = np.where(ce > 0, il / np.where(ce > 0, ce, 1), np.nan)
    s = s[~np.isnan(s)]
    if len(s) == 0:
        return None
    lo, hi = np.quantile(s, [(1 - Q.CI) / 2, 1 - (1 - Q.CI) / 2])
    return [float(lo), float(hi)]


def blind(out):
    """§7.1 agreement between Claude Code's blind reading and the automatic checks (A19)."""
    L, K = J(out, "blind_labels.json"), J(out, "blind_key.json")
    if not (L and K):
        return None
    cache, rows = {}, []
    for iid, lab in L.items():
        if iid not in K:
            continue
        k, c, qi = K[iid]["key"], K[iid]["cond"], K[iid]["q"]
        if (k, c) not in cache:
            cache[(k, c)] = J(out, f"samples/{k}__{c}.json")
        pr = cache[(k, c)]["per_reply_main"]
        if pr is None:
            continue
        a = dict(lang=pr["lang"][qi], coherent=pr["coh"][qi] and pr["nondeg"][qi], addresses=pr["rel"][qi],
                 success=pr["success"][qi])
        h = dict(lang=lab["lang"] == "yes", coherent=lab["coherent"] == "yes",
                 addresses=lab["addresses"] in ("yes", "partly"))
        h["success"] = h["lang"] and h["coherent"] and h["addresses"]
        rows.append(dict(id=iid, key=k, cond=c, q=qi, auto=a, read=h, raw=lab))
    res = {}
    for c in Q.BLIND_CONDS + ["all"]:
        rs = [r for r in rows if c == "all" or r["cond"] == c]
        if not rs:
            continue
        res[c] = {d: sum(r["auto"][d] == r["read"][d] for r in rs) / len(rs)
                  for d in ("lang", "coherent", "addresses", "success")}
        res[c]["n"] = len(rs)
        res[c]["read_success"] = sum(r["read"]["success"] for r in rs) / len(rs)
        res[c]["auto_success"] = sum(r["auto"]["success"] for r in rs) / len(rs)
        res[c]["partly"] = sum(r["raw"]["addresses"] == "partly" for r in rs)
    perlang = {}
    for k in Q.KEYS:
        rs = [r for r in rows if r["key"] == k]
        if rs:
            perlang[k] = sum(r["auto"]["success"] == r["read"]["success"] for r in rs) / len(rs)
    return dict(per_cond=res, per_lang=perlang, rows=rows)


def write(out, reason=None):
    L = []
    w = L.append
    S, C, V, BR, BH, BU = (J(out, n) for n in ("sanity.json", "closure.json", "vectors.json", "bars.json",
                                                "behaviour.json", "budget.json"))
    w("# Phase 27a results: how much closure is achievable at all? (noise-ceiling check)\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M')} UTC by `report_27a.py` from `runs/phase27a/`. Spec "
      "`PHASE27A_SPEC.md`; implementation choices `PHASE27A_AMENDMENTS.md` (A<n>); predictions "
      "`PHASE27A_PREDICTION.md`; deviations `PHASE27A_DISCLOSURES.md` (if present). Qwen2.5-7B-Instruct, layer 9; "
      "closure = 100 × (B − KL) / (B − F) on heldout[0:200], seed 101, 128 tokens, B = no prompt, F = mean over 20 random "
      "directions at the target's norm. KL is the Rao-Blackwellised KL(target ∥ condition) in nats per reply.\n")
    if reason:
        w(f"**Run stopped early:** {reason}\n")
    # ---- sanity
    w("## 1. Stage 0: sanity checks (§5)\n")
    if not S:
        w("Not run.\n")
    else:
        w("Check 1 is evaluated as A9 fixes it: the target scored against itself must give KL = 0 to within 0.5 closure "
          "points, i.e. closure = 100·B/(B−F). The spec's literal value (closure 100 ± 0.5) is shown beside it; it "
          "cannot hold for correct code whenever F > 0.005·B (A9).\n")
        w("| Language | B (nats) | F (nats) | self KL (nats) | self closure | 100·B/(B−F) | check 1 (A9) | literal 100±0.5 "
          "| random closure | check 2 (≤ 10) | oracle closure | Phase 26 | diff | 2 × paired SE | check 3 |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k, r in S["checks"].items():
            w(f"| {Q.NAME[k]} | {f(r['B'])} | {f(r['F'])} | {r['self_kl']:.2g} | {f(r['self_closure'], 1)} | "
              f"{f(r['self_closure_if_kl0'], 1)} | {'pass' if r['check1_pass'] else 'FAIL'} | "
              f"{'pass' if r['check1_literal_pass'] else 'fail'} | {f(r['random_closure'], 1)} | "
              f"{'pass' if r['check2_pass'] else 'FAIL'} | {f(r.get('oracle_closure'), 1)} | "
              f"{f(r.get('oracle_closure_p26'), 1)} | {f(r.get('diff'), 2)} | "
              f"{f(2 * r['se_pts'], 2) if r.get('se_pts') is not None else 'N/A'} | "
              f"{'N/A (no Phase 26 value)' if r['check3_pass'] is None else ('pass' if r['check3_pass'] else 'FAIL')} |")
        w("")
        w(f"**Stage 0 {'passed' if S['passed'] else 'FAILED: ' + ', '.join(S['failures'])}.**"
          + ("" if S["passed"] else " Nothing after stage 0 was run (spec §5)."))
        w("")
        x = {k: r.get("cross_run_se_pts") for k, r in S["checks"].items() if r.get("cross_run_se_pts") is not None}
        if x:
            w("Reported only: Phase 26's B and F against this run's, and the cross-run paired SE of the oracle's "
              "per-question KL: " + "; ".join(
                  f"{Q.NAME[k]} B {f(S['checks'][k]['p26_B'])} → {f(S['checks'][k]['B'])}, F {f(S['checks'][k]['p26_F'])}"
                  f" → {f(S['checks'][k]['F'])}, cross-run SE {f(v, 3)} pts" for k, v in x.items()) + ".\n")
    if not (S and S["passed"]) or not C:
        return _finish(L, out)
    R = readings(out)
    # ---- vectors
    w("## 2. Vectors (A3-A7)\n")
    if V:
        w("| Language | cos(half A, half B) (Phase 25a) | rebuilt full D vs stored D | cos with target: half A / half B "
          "/ M / D2 / random | norms: target / M (α_M) |")
        w("|---|---|---|---|---|")
        for k in Q.KEYS:
            h, c, n = V["half"][k], V["cos_with_target"][k], V["norms"][k]
            w(f"| {Q.NAME[k]} | {h['cos_AB']:.4f} ({h['p25a_half_cos']:.4f}) | {h['cos_rebuilt_full_vs_stored_D']:.5f} | "
              f"{c['halfA']:.3f} / {c['halfB']:.3f} / {c['M']:.3f} / {c['D2']:.3f} / {c['random']:.3f} | "
              f"{n['self']:.1f} / {n['M']:.1f} ({n['alpha_M']}) |")
        w("")
    # ---- bars
    w("## 3. Pass bars (§6.3, A12-A14)\n")
    if BR:
        w("| Language | main ppl bar (n) | Phase 25a ppl bar | FineWeb-2 ppl bar (in-language passages / all) | "
          "main relevance bar | Phase 25a relevance bar |")
        w("|---|---|---|---|---|---|")
        for k in Q.KEYS:
            m, p, fw = BR["main"][k], BR["p25a"].get(k) or {}, BR["fineweb"][k]
            w(f"| {Q.NAME[k]} | {f(m.get('ppl_thr'), 0)} ({m['n_ref_ppl']}) | {f(p.get('ppl_thr'), 0)} | "
              f"{f(fw.get('ppl_thr'), 0)} ({fw['n_in_language']}/{fw['n_passages']}) | {f(m.get('rel_thr'), 3)} | "
              f"{f(p.get('rel_thr'), 3)} |")
        w("")
    # ---- per-language tables
    w("## 4. Every condition, per language (§6)\n")
    w("Closure and raw KL against the target; Δ = closure minus the in-language one-liner's, with its paired SE over the "
      "200 questions. Behaviour on 200 sampled replies (seed 101) under the main bar: success (four checks), language "
      "rate, line pass rate (n), coherence (perplexity) rate, relevance rate, non-degenerate rate; success under the "
      "secondary (FineWeb-2) perplexity bar; mean relevance (the unsteered model's in the `no prompt` row). The target's "
      "behaviour is shown in the `target (itself)` row.\n")
    for k in Q.KEYS:
        cell = C["langs"][k]
        cl, kl, vs = cell["closure"], cell["kl"], cell.get("vs_inlang", {})
        b = (BH or {}).get(k, {})
        w(f"### {Q.NAME[k]} (α {cell['alpha']}, norm {cell['norm']:.2f}; B {cell['B']:.2f}, F {cell['F']:.2f} nats; "
          f"in-language one-liner `{Q.inlang(k)}`)\n")
        w("| Condition | closure | KL (nats) | Δ vs one-liner ± SE | success | lang | line (n) | coh | rel | non-deg "
          "| success (FineWeb bar) | mean relevance |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in ORDER:
            if c not in cl:
                continue
            bc = b.get("target" if c == "self" else c)
            m, s2 = (bc or {}).get("main", {}), (bc or {}).get("secondary", {})
            d = vs.get(c)
            w(f"| {LABEL[c]} | {f(cl[c], 1)} | {f(kl[c], 2)} | "
              f"{(f(d['closure_pts'], 1) + ' ± ' + f(d['se_pts'], 1)) if d and c != 'inlang' else '–'} | "
              f"{f(m.get('success'))} | {f(m.get('lang_rate'))} | {f(m.get('line_rate'))} ({m.get('line_n', 'N/A')}) | "
              f"{f(m.get('coh_rate'))} | {f(m.get('rel_rate'))} | {f(m.get('rep3_rate'))} | {f(s2.get('success'))} | "
              f"{f(m.get('rel_mean'), 3)} |")
        w("")
    # ---- readings
    w("## 5. Readings (§8)\n")
    P = R["pooled"]
    w("Ceilings: optimistic = mean of the two half-data closures; realistic = M's and D2's closures. Prompt share = the "
      "in-language one-liner's closure ÷ the ceiling (N/A if the ceiling is ≤ 0). The share of the target scored against "
      "itself (the most any condition can reach) is shown for reference only.\n")
    w("| Language | self (max) | optimistic | M | D2 | 0.9× | 1.1× | one-liner | share: optimistic | share: M | "
      "share: D2 | Respond-in-X share (opt.) | parity (one-liner − target success) |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in Q.KEYS:
        p = R["per"][k]
        w(f"| {Q.NAME[k]} | {f(p['self'], 1)} | {f(p['ceil']['optimistic'], 1)} | {f(p['ceil']['M'], 1)} | "
          f"{f(p['ceil']['D2'], 1)} | {f(p['x09'], 1)} | {f(p['x11'], 1)} | {f(p['inlang'], 1)} | "
          f"{f(p['share']['optimistic'])} | {f(p['share']['M'])} | {f(p['share']['D2'])} | "
          f"{f(p['share_oracle']['optimistic'])} | {f(p['parity'])} |")
    w(f"| **Pooled** | {f(P['self'], 1)} | {f(P['ceil_optimistic'], 1)} | {f(P['ceil_M'], 1)} | {f(P['ceil_D2'], 1)} | "
      f"{f(P['x09'], 1)} | {f(P['x11'], 1)} | {f(P['inlang'], 1)} | {f(P['share_optimistic'])} | {f(P['share_M'])} | "
      f"{f(P['share_D2'])} | {f(P['share_oracle_optimistic'])} | {f(P['parity'])} |")
    w("")
    for n, lab in (("optimistic", "optimistic (half-data)"), ("M", "realistic: M"), ("D2", "realistic: D2")):
        ci = P.get(f"ci_{n}")
        w(f"- **Prompt share of the {lab} ceiling, pooled:** {f(P[f'share_{n}'])} "
          f"(90% bootstrap interval {f(ci[0]) if ci else 'N/A'} to {f(ci[1]) if ci else 'N/A'}; mean of per-language "
          f"ratios {f(P[f'share_{n}_mean_of_ratios'])}) → **{P[f'band_{n}']}**.")
    w(f"- **Behaviour parity, pooled:** {f(P['parity'])} (one-liner success minus the target's).")
    w("")
    # ---- reading checks
    w("## 6. Reading checks (§7)\n")
    Bd = blind(out)
    w("### 6.1 Blind reading (A17-A19)\n")
    if not Bd:
        w("N/A: no blind labels were recorded.\n")
    else:
        w("Agreement between Claude Code's blind reading and the automatic checks (main bar). Reading success = in the "
          "target language, coherent, and addresses the question (yes or partly). Automatic coherent = perplexity bar and "
          "non-degenerate. This is a consistency check, not ground truth.\n")
        w("| Condition | n | language | coherent | addresses | success | reading success rate | automatic success rate "
          "| 'partly' |")
        w("|---|---|---|---|---|---|---|---|---|")
        for c, r in Bd["per_cond"].items():
            w(f"| {LABEL.get(c, c) if c != 'all' else '**all**'} | {r['n']} | {f(r['lang'])} | {f(r['coherent'])} | "
              f"{f(r['addresses'])} | {f(r['success'])} | {f(r['read_success'])} | {f(r['auto_success'])} | {r['partly']} |")
        w("")
        w("Success agreement per language: " + ", ".join(f"{Q.NAME[k]} {f(v)}" for k, v in Bd["per_lang"].items())
          + f". **Disagreement rate on success, all replies: {f(1 - Bd['per_cond']['all']['success'])}.**\n")
        dis = [r for r in Bd["rows"] if r["auto"]["success"] != r["read"]["success"]]
        if dis:
            w("Disagreements (condition revealed after reading): " + "; ".join(
                f"{r['id']} {LABEL[r['cond']]} q{r['q']}: auto {'pass' if r['auto']['success'] else 'fail'} "
                f"(lang {int(r['auto']['lang'])}, coh {int(r['auto']['coherent'])}, rel {int(r['auto']['addresses'])}) "
                f"vs reading {'pass' if r['read']['success'] else 'fail'} ({r['raw']['lang']}/{r['raw']['coherent']}/"
                f"{r['raw']['addresses']})" for r in dis) + ".\n")
    FL, GL = J(out, "flags.json"), J(out, "glosses.json") or {}
    xs = Q.qs(Q.CL_SET)
    w("### 6.2 Disagreement flags (A20)\n")
    if not FL:
        w("N/A.\n")
    else:
        anyf = False
        for k in Q.KEYS:
            for c in FL["flags"][k]:
                anyf = True
                cc = "self" if c == "target" else c
                sm = J(out, f"samples/{k}__{c}.json")
                b = BH[k]
                w(f"**{Q.NAME[k]}, {LABEL[c]}:** closure {f(C['langs'][k]['closure'][cc], 1)} vs one-liner "
                  f"{f(C['langs'][k]['closure']['inlang'], 1)}; success {f(b[c]['main']['success'])} vs "
                  f"{f(b['inlang']['main']['success'])}.\n")
                for qi in FL["flag_idx"]:
                    g = GL.get(f"{k}|{c}|{qi}")
                    w(f"- q{qi} *{q(xs[qi], 200)}* → {q(sm['texts'][qi])}" + (f"  \n  *Gloss:* {q(g)}" if g else ""))
                w("")
        if not anyf:
            w("No condition was flagged.\n")
    w("### 6.3 Outliers\n")
    w("The 2 highest and 2 lowest per-question KL replies for every condition, with glosses, are in "
      "`PHASE27A_EXAMPLES.md`.\n")
    _examples(out, C, FL, GL, xs)
    # ---- budget
    w("## 7. Budget (§12, A11)\n")
    if BU:
        pj = BU.get("projection", {})
        w(f"Projection after the first language: {f(pj.get('total_h'))} h (spent {f(pj.get('spent_h'))} h, "
          f"{f(pj.get('per_lang_h'))} h per language, tail {f(pj.get('tail_h'))} h; cap {f(pj.get('cap_h'))} h). "
          f"Dropped: {', '.join(BU['dropped']) or 'nothing'}.\n")
    # ---- predictions/adaptations placeholders
    w("## 8. Quantities the predictions name (for §9)\n")
    w(f"- Sanity checks passed: {S['passed']}.")
    w(f"- Optimistic ceiling (pooled): {f(P['ceil_optimistic'], 1)}; M: {f(P['ceil_M'], 1)}; D2: {f(P['ceil_D2'], 1)}; "
      f"0.9×: {f(P['x09'], 1)}; 1.1×: {f(P['x11'], 1)}; self: {f(P['self'], 1)}.")
    w(f"- Prompt share (pooled): optimistic {f(P['share_optimistic'])} ({P['band_optimistic']}); M {f(P['share_M'])} "
      f"({P['band_M']}); D2 {f(P['share_D2'])} ({P['band_D2']}).")
    w(f"- Behaviour parity (pooled): {f(P['parity'])}.")
    w(f"- Blind reading disagreement on success: {f(1 - Bd['per_cond']['all']['success']) if Bd else 'N/A'}.\n")
    jdump_read(out, R)
    return _finish(L, out)


def jdump_read(out, R):
    Q.jdump(R, os.path.join(out, "readings.json"))


def _examples(out, C, FL, GL, xs):
    if not FL:
        return
    E = ["# Phase 27a examples: per-question KL outliers (spec §7.3)\n",
         "For each language and condition: the 2 highest and 2 lowest per-question KL(target ∥ condition) questions. "
         "Shown: the target's reply (the rollout that was scored) and the condition's own sampled reply to the same "
         "question, each with a Qwen2.5-14B English gloss where it is not English. Generated by `report_27a.py`.\n"]
    for k in Q.KEYS:
        E.append(f"## {Q.NAME[k]}\n")
        tgt = J(out, f"samples/{k}__target.json")
        per = C["langs"][k]["per"]
        for c, d in FL["outliers"][k].items():
            E.append(f"### {LABEL.get(c, c)} (mean KL {sum(per[c]) / len(per[c]):.2f})\n")
            own = J(out, f"samples/{k}__{c}.json")
            for tag in ("high", "low"):
                for qi in d[tag]:
                    E.append(f"- **{tag}, q{qi}, KL {per[c][qi]:.2f}.** *{q(xs[qi], 200)}*")
                    gt = GL.get(f"{k}|target|{qi}")
                    E.append(f"  - target: {q(tgt['texts'][qi])}" + (f"  \n    *Gloss:* {q(gt)}" if gt else ""))
                    if own:
                        go_ = GL.get(f"{k}|{c}|{qi}")
                        E.append(f"  - {LABEL.get(c, c)}: {q(own['texts'][qi])}" + (f"  \n    *Gloss:* {q(go_)}" if go_
                                                                                     else ""))
            E.append("")
    p = os.path.join(Q.REPO_DIR if not Q.SMOKE else Q.SMOKE, "PHASE27A_EXAMPLES.md")
    open(p, "w").write("\n".join(E) + "\n")


def _finish(L, out):
    L.append("## 9. Predictions against outcomes, and what the data said about each adaptation\n")
    L.append("*(Hand-written after the run; see below if present.)*\n")
    p = os.path.join(Q.REPO_DIR if not Q.SMOKE else Q.SMOKE, "PHASE27A_RESULTS.md")
    open(p, "w").write("\n".join(L) + "\n")
    return p
