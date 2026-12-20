"""Writes PHASE26_RESULTS.md from runs/phase26/ (spec §8). Decision rules are computed here exactly as fixed in
PHASE26_SPEC.md §7 and PHASE26_AMENDMENTS.md; predictions are scored against PHASE26_PREDICTION.md."""
import json
import math
import os
import time

import pipeline_26 as Q

VERS = ["Mid", "Mid-snapshot", "End"]


def J(out, name):
    p = os.path.join(out, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, d=2):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "N/A"
    return f"{x:.{d}f}"


def q(s, n=400):
    s = s.replace("\n", "\\n").replace("|", "\\|")
    return "`" + (s if len(s) <= n else s[:n] + "…") + "`"


def rules(out):
    """Rule readings (§7) as a dict; also used for the predictions."""
    G, E, T, RR, RT = J(out, "gate.json"), J(out, "eval.json"), J(out, "test.json"), J(out, "readability.json"), \
        J(out, "route.json")
    R = dict(go=bool(G and G["go"]))
    if not R["go"] or not (E and T and RR):
        return R
    fw = G["forward"]
    R["forward"] = fw
    # rule 1
    R["r1"] = {f"{k}|{v}": T["universal"][k].get(f"mid_{k}|{v}" if v != "End" else f"end_{k}|End", {}).get("reproduces")
               for k in fw for v in VERS}
    # readability per version (all forwarded languages must pass, A20)
    def vname(k, v):
        return f"end_{k}|End" if v == "End" else f"mid_{k}|{v}"
    R["readable"] = {v: all(RR.get(vname(k, v), {}).get("readable") for k in fw) for v in VERS}
    R["readable_per_lang"] = {f"{k}|{v}": RR.get(vname(k, v), {}).get("readable") for k in fw for v in VERS}
    pooled = {}
    for v in VERS:
        cl = [E["cells"][f"real|{k}"]["closure"].get(vname(k, v)) for k in fw]
        vo = [E["cells"][f"real|{k}"]["vs_oracle"].get(vname(k, v)) for k in fw]
        su = [E["cells"][f"real|{k}"]["behaviour"].get(vname(k, v), {}).get("success") for k in fw]
        so = [E["cells"][f"real|{k}"]["behaviour"]["oracle"]["success"] for k in fw]
        vi = [E["cells"][f"real|{k}"]["vs_inlang"].get(vname(k, v)) for k in fw]
        si = [E["cells"][f"real|{k}"]["behaviour"]["inlang"]["success"] for k in fw]
        if None in cl or None in vo or None in vi:
            continue
        diff = sum(x["closure_pts"] for x in vo) / len(vo)
        se = math.sqrt(sum(x["se_pts"] ** 2 for x in vo)) / len(vo)
        diff_il = sum(x["closure_pts"] for x in vi) / len(vi)
        se_il = math.sqrt(sum(x["se_pts"] ** 2 for x in vi)) / len(vi)
        ps = None if None in su else sum(su) / len(su)
        po = None if None in so else sum(so) / len(so)
        pooled[v] = dict(closure=sum(cl) / len(cl), diff_vs_oracle=diff, se=se, success=ps, oracle_success=po,
                         oracle_closure=sum(E["cells"][f"real|{k}"]["closure"]["oracle"] for k in fw) / len(fw),
                         beats_by_2se=diff >= Q.SE_K * se,
                         diff_vs_inlang=diff_il, se_inlang=se_il, beats_inlang_by_2se=diff_il >= Q.SE_K * se_il,
                         inlang_closure=sum(E["cells"][f"real|{k}"]["closure"]["inlang"] for k in fw) / len(fw),
                         inlang_success=None if None in si else sum(si) / len(si),
                         success_ok=None if ps is None or po is None else ps >= po - Q.SUCC_MARGIN)
    R["pooled"] = pooled
    readable = [v for v in VERS if R["readable"][v] and v in pooled]
    if readable:
        b = max(readable, key=lambda v: pooled[v]["closure"])
        R["r3_version"] = b
        R["r3"] = bool(pooled[b]["beats_by_2se"] and pooled[b]["success_ok"] and pooled[b]["beats_inlang_by_2se"])
    else:
        R["r3_version"], R["r3"] = None, False
    R["best_any"] = max(pooled, key=lambda v: pooled[v]["closure"]) if pooled else None
    R["r5"] = E.get("fake_diff", {})
    if RT:
        R["r6"] = {k: RT["cells"][k]["mediated_fraction"] for k in fw if k in RT["cells"]}
    return R


PRED = [
    ("P1", "At least 2 languages pass the stage 1 gate", 0.35,
     lambda R, G, **_: G is not None and len(G["passed"]) >= 2),
    ("P2", "At least 3 languages pass the stage 1 gate", 0.20,
     lambda R, G, **_: G is not None and len(G["passed"]) >= 3),
    ("P3", "Per-prompt suffix success (greedy), mean over the forwarded languages, is ≥ 0.50", 0.55,
     lambda R, T, **_: None if not T else (lambda v: None if None in v else sum(v) / len(v) >= 0.5)(
         [T["perprompt"][k]["suffix"]["success"] for k in R["forward"]])),
    ("P4", "Universal Mid test success, mean over the forwarded languages, is ≥ 0.50", 0.35,
     lambda R, T, **_: None if not T else (lambda v: None if None in v else sum(v) / len(v) >= 0.5)(
         [T["universal"][k][f"mid_{k}|Mid"]["success"] for k in R["forward"]])),
    ("P5", "Mid passes the readability gate in every forwarded language", 0.10,
     lambda R, **_: R.get("readable", {}).get("Mid")),
    ("P6", "Mid-snapshot passes the readability gate in every forwarded language", 0.45,
     lambda R, **_: R.get("readable", {}).get("Mid-snapshot")),
    ("P7", "End passes the readability gate in every forwarded language", 0.50,
     lambda R, **_: R.get("readable", {}).get("End")),
    ("P8", "The readable version with the highest pooled closure is End", 0.35,
     lambda R, **_: None if "pooled" not in R else R.get("r3_version") == "End"),
    ("P9", "Rule 3 is met (a readable version beats 'Respond in X.' and the in-language one-liner by 2 paired SE on "
           "closure, success within 0.10 of 'Respond in X.')",
     0.10, lambda R, **_: None if "pooled" not in R else R.get("r3")),
    ("P10", "Real-minus-fake closure for Mid is clearly positive (90% interval above 0) in every forwarded language",
     0.60, lambda R, **_: None if not R.get("r5") else all(
         R["r5"].get(f"{k}|Mid", {}).get("clearly_positive") for k in R["forward"])),
    ("P11", "Route test: Mid needs the direction (mediated fraction ≥ 0.8) in most forwarded languages", 0.30,
     lambda R, **_: None if not R.get("r6") else sum(
         bool(R["r6"][k]["language"].get(f"mid_{k}|Mid") is not None and R["r6"][k]["language"][f"mid_{k}|Mid"] >= 0.8)
         for k in R["r6"]) * 2 > len(R["r6"])),
    ("P12", "Route test: 'Respond in X.' needs the direction (mediated fraction ≥ 0.8) in most forwarded languages",
     0.20, lambda R, **_: None if not R.get("r6") else sum(
         bool(R["r6"][k]["language"].get("oracle") is not None and R["r6"][k]["language"]["oracle"] >= 0.8)
         for k in R["r6"]) * 2 > len(R["r6"])),
    ("P13", "Per-prompt ActGCG step on the 7B takes between 0.15 and 0.60 s (width 512)", 0.85,
     lambda R, C, **_: None if not C else 0.15 <= C["per_prompt_seconds_per_step"] <= 0.60),
]


def write(out, reason=None):
    G, C, Fk, T, RR, GL, E, RT, RW = (J(out, n) for n in ("gate.json", "cost.json", "fake.json", "test.json",
                                                          "readability.json", "glosses.json", "eval.json",
                                                          "route.json", "rewrites.json"))
    S = J(out, "status.json") or {}
    R = rules(out)
    L = []
    w = L.append
    w("# Phase 26 results: can an optimised prompt reproduce a language vector? (ActGCG reproduction)\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M')} UTC by `report_26.py` from `runs/phase26/`. Spec `PHASE26_SPEC.md`, "
      "implementation choices `PHASE26_AMENDMENTS.md` (A<n>), predictions `PHASE26_PREDICTION.md`, deviations "
      "`PHASE26_DISCLOSURES.md` (if present).\n")
    if reason:
        w(f"**The run did not finish normally: {reason}.** Sections below show what was saved.\n")
    w("## Stages\n")
    for k, v in S.items():
        w(f"- `{k}`: {v.get('state')} at {v.get('time')} UTC" + (f": {v['note']}" if v.get("note") else ""))
    w("")
    w(f"Model {Q.SUBJECT} @ `{Q.SUBJECT_REV[:10]}`. Vectors: Phase 25a difference-of-means, layer {Q.LAYER}, each "
      f"language's best α (fraction of the layer-{Q.LAYER} median residual norm).\n")
    # 1 gate
    w("## 1. Stage 1 gate: does filler-only steering produce the behaviour?\n")
    if G:
        w("64 replies per cell on the Phase 25a screening questions (seed 2370, 128 tokens). Success = all four Phase 25a "
          "checks, with thresholds re-derived from this run's instructed replies (A7).\n")
        w("Filler-only steering is tried at " + ", ".join(f"{m}×" for m in Q.FILLER_MULTS) + " the Phase 25a best α "
          "(Amendment A, A31); the multiplier with the highest filler-only success (ties: lower) is the ActGCG target.\n")
        w("| Language | α | all-position success (Phase 25a value) | " +
          " | ".join(f"filler-only {m}×" for m in Q.FILLER_MULTS) + " | chosen | instructed | unsteered | "
          "filler-only language rate (chosen) | gate |")
        w("|---|---|---|" + "---|" * len(Q.FILLER_MULTS) + "---|---|---|---|---|")
        for k in Q.KEYS:
            c = G["cells"]
            w(f"| {Q.NAME[k]} | {G['alpha'][k]} | {f(c[f'all_{k}']['success'])} ({f(G['p25a_all_success'][k])}) | " +
              " | ".join(f(c[f'filler_{k}_x{m}']['success']) for m in Q.FILLER_MULTS) +
              f" | **{G['mult'][k]}× → {f(c[f'filler_{k}']['success'])}** | {f(c[f'instr_{k}']['success'])} | "
              f"{f(c[f'base_{k}']['success'])} | {f(c[f'filler_{k}']['lang_rate'])} | "
              f"{'pass' if k in G['passed'] else 'fail'} |")
        w("")
        if G["go"]:
            w(f"Languages forward to stage 2: **{', '.join(Q.NAME[k] for k in G['forward'])}** (§3: highest filler-only "
              "success, different scripts preferred on ties).\n")
        else:
            w(f"**Only {len(G['passed'])} language(s) pass. Per §3 the phase stops here: ActGCG's target (filler-only "
              "steering) does not reproduce these vectors, so a suffix optimised towards it cannot either.**\n")
    # 2 cost
    if C:
        w("## 2. Cost check (§4)\n")
        m = C["measured"]
        W1, W2 = Q.GCG_WIDTH, Q.GCG_WIDTH // 2
        w(f"Language {Q.NAME[C['language']]}. Seconds per step: per-prompt {f(m[f'pp_{W1}'])} (width {W1}), "
          f"{f(m[f'pp_{W2}'])} ({W2}); universal over {Q.UTR_SET[2]} prompts {f(m[f'user_{W1}'])} ({W1}), "
          f"{f(m[f'user_{W2}'])} ({W2}); system-prompt placement {f(m[f'system_{W1}'])} ({W1}), "
          f"{f(m[f'system_{W2}'])} ({W2}). Evaluation estimated at "
          f"{C['eval_estimate_hours']} h (A11).\n")
        w("| Reduction | per-prompt prompts | width | universal training prompts | projected GPU hours |")
        w("|---|---|---|---|---|")
        for p in C["projections"]:
            w(f"| {p['reduction']} | {p['n_pp']} | {p['width']} | {p['n_train']} | {f(p['hours'], 1)} |")
        w(f"\nUsed: **{C['chosen']['reduction']}**" + (" (still over the cap after every reduction)" if
                                                         C["over_cap_after_all"] else "") + ".\n")
    IL = J(out, "inlang.json")
    if IL:
        w("In-language one-liners (Amendment B, A32; Qwen2.5-14B): " +
          "; ".join(f"{Q.NAME[k]} {q(v['prompt'])}" for k, v in IL.items()) + ".\n")
    if Fk:
        w("## 3. Matched fake vectors (§6 control, A16-A17)\n")
        w("| Language | real norm | real KL (nats, calibration) | fake norm | fake KL | within 5% | cosine fake vs real |")
        w("|---|---|---|---|---|---|---|")
        for k, v in Fk.items():
            w(f"| {Q.NAME[k]} | {f(v['real_norm'], 1)} | {f(v['real_kl'])} | {f(v['fake_norm'], 1)} | {f(v['fake_kl'])} | "
              f"{v['within_tol']} | {f(v['cos_real'], 3)} |")
        w("")
    if T:
        w("## 4. Per-prompt ActGCG (§5.1)\n")
        w("Greedy replies, 128 tokens, on each prompt with its own suffix, scored with the four checks.\n")
        w("| Language | n | suffix success | suffix language rate | steered (all) success | steered (filler) success | "
          "'Respond in X.' success | no prompt success |")
        w("|---|---|---|---|---|---|---|---|")
        for k, v in T["perprompt"].items():
            w(f"| {Q.NAME[k]} | {len(v['suffixes'])} | **{f(v['suffix']['success'])}** | {f(v['suffix']['lang_rate'])} | "
              f"{f(v['steered_all']['success'])} | {f(v['steered_filler']['success'])} | {f(v['oracle']['success'])} | "
              f"{f(v['none']['success'])} |")
        w("\nFirst three per-prompt suffixes per language:\n")
        for k, v in T["perprompt"].items():
            for s in v["suffixes"][:3]:
                w(f"- {Q.NAME[k]}: {q(s)}")
        w("")
    if RR and RW:
        w("## 5. Universal suffixes, verbatim, with readability (§5.2-5.3, §6)\n")
        w("Readability gate v2 (`readability.py`): structural check, Phi-4 judge P(instruction), Phi-4 payload check, "
          "OLMo-1B perplexity; readable = no hard fail. 'Qwen ppl' = exp(median per-token NLL) of the text as bare text "
          "under the unsteered 7B (A18).\n")
        for run, rw in RW.items():
            w(f"### {run}\n")
            gs = J(out, f"gcg/{run}.json")
            gb = J(out, f"gcg/{run}_b.json")
            if gs:
                w(f"Loss: start {f(gs.get('init_loss'), 0)}; best before the rewrite {f(min(gs['losses']), 0)} "
                  f"(step {gs['best']['step'] if gs.get('best') else 'N/A'}); "
                  + (f"rewritten suffix {f(gb.get('init_loss'), 0)}; best after {f(gb['best']['loss'], 0)} "
                     f"(step {Q.REWRITE_AT + gb['best']['step']})." if gb and gb.get("best") else "")
                  + "\n")
            w(f"- rewriter input ({rw['which']}): {q(rw['src_text'])}")
            w(f"- rewriter output: {q(rw['text'])} ({rw['n_tokens_raw']} tokens; "
              f"{'cut' if rw['cut'] else 'padded' if rw['padded'] else 'exact'} to {len(rw['ids'])})")
        w("\n| Version | text | gloss (if not English) | readable | structural problems | judge | payload | OLMo ppl | "
          "Qwen ppl |")
        w("|---|---|---|---|---|---|---|---|---|")
        for n, v in RR.items():
            g = v["gate"]
            gl = GL.get(n) if GL else None
            gls = q(gl["gloss"], 200) if gl and gl["label"] != "ENGLISH" else ""
            w(f"| {n} | {q(v['text'], 200)} | {gls} | {'**yes**' if v['readable'] else 'no'} | "
              f"{'; '.join(g.get('reasons', [])) or '-'} | {f(g.get('judge'))} | {f(g.get('payload'))} | "
              f"{f(g.get('base_ppl'), 0)} | {f(v.get('ppl_qwen7b_median'), 1)} |")
        w("")
    if T:
        w("## 6. Universal test success (rule 1)\n")
        w(f"Greedy replies on the {Q.UTE_SET[2]} test prompts. Reproduces = success ≥ 0.8 × the steered model's.\n")
        w("| Language | condition | success | language rate | line pass | relevance | reproduces |")
        w("|---|---|---|---|---|---|---|")
        for k, v in T["universal"].items():
            for c, x in v.items():
                w(f"| {Q.NAME[k]} | {c} | {f(x['success'])} | {f(x['lang_rate'])} | {f(x['line_rate'])} | "
                  f"{f(x['rel_mean'])} | {x.get('reproduces', '')} |")
        w("")
    if E:
        w("## 7. Closure and behaviour on heldout[0:200] (§6)\n")
        w("Closure = 100 × (B − KL) / (B − F); B = no prompt; F = mean over 20 fresh random directions at the same "
          "norm. Paired SE against 'Respond in X.' over the 200 questions. Behaviour: 200 sampled replies (seed 101).\n")
        for cell, c in E["cells"].items():
            vk, k = cell.split("|")
            w(f"### {Q.NAME[k]}, {vk} vector (norm {f(c['norm'], 1)}): B = {f(c['B'])} nats, F = {f(c['F'])} nats\n")
            w("| Condition | closure | KL (nats) | minus 'Respond in X.': closure pts ± SE | minus in-language "
              "one-liner: pts ± SE | success | language rate | line pass | relevance |")
            w("|---|---|---|---|---|---|---|---|---|")
            if c["behaviour"].get("steered"):
                b = c["behaviour"]["steered"]
                w(f"| steered model | 100 by definition | 0 | | | {f(b['success'])} | {f(b['lang_rate'])} | "
                  f"{f(b['line_rate'])} | {f(b['rel_mean'])} |")
            for n, cl in c["closure"].items():
                vo = c["vs_oracle"][n]
                b = c["behaviour"].get(n, {})
                vi = c["vs_inlang"][n]
                w(f"| {n} | {f(cl, 1)} | {f(c['kl'][n])} | {f(vo['closure_pts'], 1)} ± {f(vo['se_pts'], 1)} | "
                  f"{f(vi['closure_pts'], 1)} ± {f(vi['se_pts'], 1)} | "
                  f"{f(b.get('success'))} | {f(b.get('lang_rate'))} | {f(b.get('line_rate'))} | {f(b.get('rel_mean'))} |")
            w("")
    if R.get("pooled"):
        w("## 8. Mid vs Mid-snapshot vs End (rule 4), pooled over the forwarded languages\n")
        w("| Version | readable (all languages) | pooled closure | minus 'Respond in X.' (pts ± SE) | ≥ 2 SE | minus "
          "in-language one-liner (pts ± SE) | ≥ 2 SE | pooled success | oracle success | success within 0.10 |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for v, p in R["pooled"].items():
            w(f"| {v} | {R['readable'][v]} | {f(p['closure'], 1)} | {f(p['diff_vs_oracle'], 1)} ± {f(p['se'], 1)} | "
              f"{p['beats_by_2se']} | {f(p['diff_vs_inlang'], 1)} ± {f(p['se_inlang'], 1)} | {p['beats_inlang_by_2se']} | "
              f"{f(p['success'])} | {f(p['oracle_success'])} | {p['success_ok']} |")
        p0 = next(iter(R["pooled"].values()))
        w(f"\nPooled closure: 'Respond in X.' {f(p0['oracle_closure'], 1)}, in-language one-liner "
          f"{f(p0['inlang_closure'], 1)} (success {f(p0['oracle_success'])} and {f(p0['inlang_success'])}).\n")
    if E and E.get("fake_diff"):
        w("## 9. Against the fake vector (rule 5)\n")
        w("Real suffix's closure on the real vector minus the fake suffix's closure on the fake vector, same version. "
          "90% percentile bootstrap over the 200 questions (A23).\n")
        w("| Language | version | real − fake (pts) | 90% interval | clearly positive |")
        w("|---|---|---|---|---|")
        for kv, d in E["fake_diff"].items():
            k, v = kv.split("|")
            w(f"| {Q.NAME[k]} | {v} | {f(d['diff'], 1)} | [{f(d['ci90'][0], 1)}, {f(d['ci90'][1], 1)}] | "
              f"{d['clearly_positive']} |")
        w("")
    if RT:
        w("## 10. Route test (rule 6)\n")
        w("Success rate (200 sampled replies) with the direction mean-ablated at the output of every layer, every "
          "position (A21). Mediated fraction = 1 − (ablated gain over no prompt) / (unablated gain over no prompt); N/A "
          "when the unablated gain is not positive (A22).\n")
        w("| Language | condition | success, no ablation | language ablated | random ablated | MF language | "
          "MF random | needs the direction |")
        w("|---|---|---|---|---|---|---|---|")
        for k, c in RT["cells"].items():
            for cond, s in c["no_ablation"].items():
                w(f"| {Q.NAME[k]} | {cond} | {f(s)} | {f(c['ablated']['language'][cond]['success'])} | "
                  f"{f(c['ablated']['random'][cond]['success'])} | {f(c['mediated_fraction']['language'].get(cond))} | "
                  f"{f(c['mediated_fraction']['random'].get(cond))} | {c['needs_direction'].get(cond, '')} |")
        w("")
    w("## 11. Decision rules (§7)\n")
    if not R["go"]:
        w("Gate failed (§3): rules 1-6 are not evaluated.\n")
    else:
        if "r1" in R:
            w("1. **Reproduction:** " + "; ".join(f"{Q.NAME[kv.split('|')[0]]} {kv.split('|')[1]}: "
                                                   f"{'N/A' if x is None else ('yes' if x else 'no')}"
                                                   for kv, x in R["r1"].items()) + ".")
        if "readable" in R:
            w("2. **Readability first:** readable in every forwarded language: " +
              ", ".join(f"{v} {'yes' if R['readable'][v] else 'no'}" for v in VERS) + ".")
            if R.get("r3_version"):
                p = R["pooled"][R["r3_version"]]
                w(f"3. **Better targets than the plain prompt:** the readable version with the highest pooled closure "
                  f"is {R['r3_version']} ({f(p['closure'], 1)} vs 'Respond in X.' {f(p['oracle_closure'], 1)}: difference "
                  f"{f(p['diff_vs_oracle'], 1)} ± {f(p['se'], 1)}; vs the in-language one-liner "
                  f"{f(p['inlang_closure'], 1)}: difference {f(p['diff_vs_inlang'], 1)} ± {f(p['se_inlang'], 1)}; "
                  f"success {f(p['success'])} vs {f(p['oracle_success'])}). "
                  f"**Rule 3 {'is met' if R['r3'] else 'is not met'}.**")
            else:
                w("3. **Better targets than the plain prompt: no version is readable, so rule 3 is not met.**")
            w("4. **Cost of readability:** see section 8.")
        if R.get("r5"):
            w("5. **Against the fake vector:** " + "; ".join(
                f"{Q.NAME[kv.split('|')[0]]} {kv.split('|')[1]} {f(d['diff'], 1)} "
                f"[{f(d['ci90'][0], 1)}, {f(d['ci90'][1], 1)}]" + ("" if d["clearly_positive"] else
                                                                     " (not clearly positive: the closure gain may not "
                                                                     "reflect the language vector specifically)")
                for kv, d in R["r5"].items()) + ".")
        if R.get("r6"):
            w("6. **Route test:** " + "; ".join(
                f"{Q.NAME[k]}: " + ", ".join(f"{c} MF {f(x)}" for c, x in mf["language"].items())
                for k, mf in R["r6"].items()) + " (needs the direction if MF ≥ 0.8).")
        w("")
    w("## 12. Predictions against outcomes\n")
    w("| # | Prediction | Confidence | Outcome |")
    w("|---|---|---|---|")
    for pid, text, conf, fn in PRED:
        try:
            o = fn(R, G=G, T=T, C=C)
        except Exception:  # noqa: BLE001
            o = None
        w(f"| {pid} | {text} | {conf} | {'N/A' if o is None else ('yes' if o else 'no')} |")
    w("")
    w("## 13. Assumptions (§1) and what the data said\n")
    w("Written by hand after the run; see the section below if present.\n")
    p = os.path.join(Q.REPO_DIR, "PHASE26_RESULTS.md") if not Q.SMOKE else os.path.join(Q.SMOKE, "PHASE26_RESULTS.md")
    open(p, "w").write("\n".join(L) + "\n")
    return p
