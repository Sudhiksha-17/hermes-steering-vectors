"""Writes PHASE27D_RESULTS.md and PHASE27D_SPOTCHECK.md from runs/phase27d/ (spec §8). Readings as fixed in
PHASE27D_SPEC.md §5 and PHASE27D_AMENDMENTS.md."""
import json
import os
import time

import pipeline_27d as Q

CL = {"oracle": "Respond in X.", "inlang": "in-language one-liner", "none": "unsteered", "target": "target",
      "halfA": "half-data A", "M": "M (trained)", "best α": "best α"}
COMP = ["lang", "script", "turns", "garbage", "code", "cjk", "fluency", "relevance", "nondeg"]
WN = {"rules": "rules alone", "judge": "judge alone", "combined": "combined (rules AND judge)"}


def J(out, name):
    p = os.path.join(out, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, d=2):
    return "N/A" if x is None else f"{x:.{d}f}"


def q(s, n=400):
    s = (s or "").replace("\n", " ⏎ ").replace("|", "\\|").replace("`", "'")
    return s if len(s) <= n else s[:n] + "…"


def lab(l):
    return f"lang {l['lang']}, coherent {l['coherent']}, addresses {l['addresses']}" + (
        f"; note: {q(l.get('note'), 160)}" if l.get("note") else "")


def agree_table(w, A, title):
    w(f"**{title}**\n")
    w("| | n | agreement | false pass (check passes, reading fails) | false fail (check fails, reading passes) | "
      "check pass rate | reading pass rate |")
    w("|---|---|---|---|---|---|---|")
    for l, v in list(A["per_lang"].items()) + [("**all**", A["all"])]:
        w(f"| {l} | {v['n']} | {f(v['agree'], 3)} | {v['n_false_pass']} ({f(v['false_pass'], 3)}) | "
          f"{v['n_false_fail']} ({f(v['false_fail'], 3)}) | {f(v.get('check_rate'), 3)} | {f(v.get('read_rate'), 3)} |")
    w("")


def three_way(w, AA, by="per_lang"):
    w(f"| {'Language' if by == 'per_lang' else 'Condition'} | rules alone | judge alone | **combined** | n |")
    w("|---|---|---|---|---|")
    for k in AA["combined"][by]:
        w(f"| {CL.get(k, k)} | " + " | ".join(f(AA[x][by].get(k, {}).get("agree"), 3) for x in ("rules", "judge"))
          + f" | **{f(AA['combined'][by][k]['agree'], 3)}** | {AA['combined'][by][k]['n']} |")
    if by == "per_lang":
        w("| **all** | " + " | ".join(f(AA[x]["all"]["agree"], 3) for x in ("rules", "judge"))
          + f" | **{f(AA['combined']['all']['agree'], 3)}** | {AA['combined']['all']['n']} |")
    w("")


def sanity_block(w, S):
    R, Ro, Jo = S, S.get("rules_only", {}), S.get("judge_only", {})
    w("| Part | Set | n | requirement | combined | rules alone | judge alone | result |")
    w("|---|---|---|---|---|---|---|---|")
    w(f"| 1 (reported) | Successes of the corrected reference | {R['good']['n']} | none (pass rate reported) | "
      f"{f(R['good']['pass_rate'], 3)} | {f(Ro.get('good', {}).get('pass_rate'), 3)} | "
      f"{f(Jo.get('good', {}).get('pass_rate'), 3)} | reported |")
    w(f"| 2 (gate) | Known bad: script switching, chat turns, garbage (Phase 27b causes) | {R['bad27a']['n']} | "
      f"fails ≥ 0.90 | {f(R['bad27a']['fail_rate'], 3)} | {f(Ro.get('bad27a', {}).get('fail_rate'), 3)} | "
      f"{f(Jo.get('bad27a', {}).get('fail_rate'), 3)} | {'pass' if R['bad27a']['passed'] else '**FAIL**'} |")
    w(f"| 3 (gate) | Phase 22d α1.5 word salad | {R['salad']['n']} | fails ≥ 0.90 | {f(R['salad']['fail_rate'], 3)} | "
      f"{f(Ro.get('salad', {}).get('fail_rate'), 3)} | {f(Jo.get('salad', {}).get('fail_rate'), 3)} | "
      f"{'pass' if R['salad']['passed'] else '**FAIL**'} |")
    w(f"\n**Sanity {'passed' if R['passed'] else 'FAILED'}** (parts 2 and 3 are the gates; spec §2.2).\n")
    w("Component pass rates per set:\n")
    w("| Set | " + " | ".join(COMP) + " | rules | judge | combined |")
    w("|---|" + "---|" * (len(COMP) + 3))
    for n, s in R["components"].items():
        w(f"| {n} | " + " | ".join(f(s.get(c)) for c in COMP + ["rules", "judge", "success"]) + " |")
    w(f"\nCorrected-reference successes the combined check failed ({len(R['good_failed'])}): "
      f"{', '.join(R['good_failed']) or 'none'}. Known-bad replies it passed: {', '.join(R['bad_passed']) or 'none'}. "
      f"Word-salad replies it passed: {len(R['salad_passed'])}.\n")


def bias_line(b, name):
    return (f"| {name} | {f(b.get('steered_check'), 3)} | {f(b.get('steered_read'), 3)} | "
            f"{f(b.get('steered_diff'), 3)} | {f(b.get('prompted_check'), 3)} | {f(b.get('prompted_read'), 3)} | "
            f"{f(b.get('prompted_diff'), 3)} | **{f(b['point'], 3)}** | [{f(b['lo'], 3)}, {f(b['hi'], 3)}] | "
            f"{'N/A' if b['flagged'] is None else ('**yes**' if b['flagged'] else 'no')} |")


def write(out, reason=None):
    L = []
    w = L.append
    D, S, T, RR = J(out, "dev_final.json"), J(out, "sanity.json"), J(out, "test.json"), \
        J(out, "reread.json")
    SC, SB, GL, SP, GPU, DJ = J(out, "screen.json"), J(out, "screen_blind.json"), J(out, "glosses.json") or {}, \
        J(out, "spot.json"), J(out, "gpu_time.json") or {}, J(out, "test_disjointness.json")
    w("# Phase 27d results: one written standard, a corrected reference, validation, the bias check and the "
      "re-screen\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M')} UTC by `report_27d.py` from `runs/phase27d/`. Spec "
      "`PHASE27D_SPEC.md`; implementation choices `PHASE27D_AMENDMENTS.md` (E items); predictions "
      "`PHASE27D_PREDICTION.md`; deviations `PHASE27D_DISCLOSURES.md` (if present). The check is Phase 27c's, "
      f"unchanged and verified by hash before every stage: rules `check_v3.py` (`{Q.FROZEN['check_v3.py'][:12]}`) AND "
      f"the judge `judge_v3.py` (Qwen2.5-32B-Instruct, prompt `{Q.PROMPT_SHA[:12]}`). Every reader is a fresh Claude "
      "Code subagent, not a human: each agreement number below compares two automatic judges. Neither is ground "
      "truth.\n")
    if reason:
        w(f"**The run stopped early: {reason}.** Sections that depend on later stages are N/A.\n")
    valid = bool(T and T.get("validated"))
    status = "N/A" if not T else ("validated" if valid else "partially validated")
    bias = (T or {}).get("bias", {}).get("combined") or {}
    flagged = bool(bias.get("flagged"))

    w("## 1. The written standard (spec §1, given verbatim to every reader)\n")
    w(Q.STANDARD + "\n")
    w("Each reader recorded `lang`, `coherent` and `addresses`. A reply passes with lang yes, coherent yes and "
      "addresses yes or partly (E4).\n")

    w("## 2. Stage 1: the development set re-read under the standard\n")
    if RR:
        w(f"{RR['n']} Phase 27a development replies, re-read blind by six fresh subagents (one per language). "
          f"Successes: **{RR['new_success']}** under the standard, against {RR['old_success']} in Phase 27a. "
          f"**{len(RR['pass_to_fail'])} changed from pass to fail, {len(RR['fail_to_pass'])} from fail to pass.**\n")
        w("| Language | successes (27d) | successes (27a) | pass → fail | fail → pass |")
        w("|---|---|---|---|---|")
        for l, v in RR["per_lang"].items():
            w(f"| {l} | {v['new']} | {v['old']} | {v['p2f']} | {v['f2p']} |")
        w("\nLabels changed: " + ", ".join(f"{k} {v}" for k, v in RR["label_changes"].items()) + ".\n")
        sheet = {s["id"]: s for s in J(out, "dev_sheet.json") or []}
        for title, rows in (("pass → fail", RR["pass_to_fail"]), ("fail → pass", RR["fail_to_pass"])):
            if rows:
                w(f"Examples, {title} (up to 8):\n")
                for r in rows[:8]:
                    w(f"- `{r['new_id']}` (27a `{r['old_id']}`, {r['lang']}, {CL.get(r['cond'], r['cond'])}): 27d "
                      f"{lab(r['new_label'])}; 27a {lab(r['old_label'])} → "
                      f"{q(sheet.get(r['new_id'], {}).get('reply'), 260)}")
                w("")
    if D:
        w("Development agreement of the frozen check with the corrected reference (and with Phase 27a's labels):\n")
        three_way(w, D["agreement"])
        w(f"With Phase 27a's labels: combined {f(D['agreement_27a']['combined']['all']['agree'], 3)}, rules "
          f"{f(D['agreement_27a']['rules']['all']['agree'], 3)}, judge "
          f"{f(D['agreement_27a']['judge']['all']['agree'], 3)}.\n")

    w("## 3. Stage 2: sanity against the corrected reference\n")
    if S:
        sanity_block(w, S)

    w("## 4. Stages 3 and 4: the test set and validation\n")
    if DJ:
        w(f"**Question disjointness (checked mechanically):** {len(DJ['test_questions'])} test questions, "
          f"{len(DJ['dev_questions'])} development questions; index overlap {DJ['index_overlap'] or 'none'}; same "
          f"normalised text {DJ['text_overlap'] or 'none'}; highest character 5-gram Jaccard similarity of a test "
          f"question to a development question {f(DJ['max_jaccard_test_vs_dev'], 3)} (rule: < 0.5); "
          f"{len(DJ['excluded'])} questions excluded as near-duplicates. Disjoint: **{DJ['disjoint']}**.\n")
    if T:
        AA = T["agreement"]
        C = AA["combined"]["all"]
        w(f"**Stopping rule (spec §5):** combined test agreement ≥ 0.85 overall. Result: combined agreement "
          f"**{f(C['agree'], 3)}**, so the check is **{status}**. Its test error rates: false pass "
          f"{f(C['false_pass'], 3)}, false fail {f(C['false_fail'], 3)}.\n")
        three_way(w, AA)
        for x in ("combined", "rules", "judge"):
            agree_table(w, AA[x], WN[x])
        w("Per condition (agreement):\n")
        three_way(w, AA, by="per_cond")
        for x in ("combined", "rules", "judge"):
            A = AA[x]
            w(f"- **{WN[x]}**: false fails by cause {A['attr_false_fail'] or 'none'}; false passes by the reading's "
              f"failing label {A['attr_false_pass'] or 'none'}.")
        jl = AA["judge"].get("judge_label_agreement") or {}
        w("\nJudge label agreement with the reading's labels: " + ", ".join(f"{k} {f(v, 3)}" for k, v in jl.items())
          + ".\n")
        if SP:
            sheet = {s["id"]: s for s in J(out, "test_sheet.json")}
            labs = J(out, "test_labels.json")
            for x in ("combined", "rules", "judge"):
                w(f"Examples of each error type, {WN[x]} (up to 3 per language and type):\n")
                for l, ex in SP["examples"].get(x, {}).items():
                    for typ, ids in ex.items():
                        for i in ids:
                            v = T["verdicts"][i]
                            w(f"- **{l}, {typ.replace('_', ' ')}** `{i}`: rules failed "
                              f"{', '.join(v.get('failed') or []) or 'nothing'}; judge {v.get('judge_labels')}; "
                              f"reading {lab(labs[i])} → {q(sheet[i]['reply'], 280)}"
                              + (f"  \n  *Gloss:* {q(GL[i], 280)}" if i in GL else ""))
                w("")

        w("## 5. The bias check (spec §5)\n")
        w("Difference = check pass rate − reading pass rate, for steered replies (target, half-data A, M; 180) and "
          "prompted replies (the two one-liners; 120). Bias = steered difference − prompted difference; 90% interval "
          f"from {Q.BOOT_N} bootstrap resamples of replies within each group (seed {Q.BOOT_SEED}). Flag: |bias| > "
          f"{Q.BIAS_MAX}.\n")
        w("| Check | steered: check | steered: reading | steered diff | prompted: check | prompted: reading | "
          "prompted diff | **bias** | 90% interval | flagged |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for x in ("combined", "rules", "judge"):
            w(bias_line(T["bias"][x], WN[x]))
        if bias.get("point") is not None:
            w("")
            if flagged:
                w(f"**The combined check's bias is {f(bias['point'], 3)}, beyond ±0.10.** Comparisons between prompts "
                  "and vectors made with this check may favour "
                  f"{'steered replies (vectors)' if bias['point'] > 0 else 'prompted replies (prompts)'}. Below, "
                  "the re-screen gives the blind reading's rates next to the check's wherever readings exist."
                  + (" The 90% interval reaches past 0.10 in the same direction." if bias.get("ci_beyond") else
                     " The 90% interval does not exclude a bias within ±0.10."))
            else:
                w(f"The combined check's bias is {f(bias['point'], 3)}, within ±0.10 (90% interval "
                  f"[{f(bias['lo'], 3)}, {f(bias['hi'], 3)}]"
                  + ("; the interval reaches past ±0.10" if (bias["lo"] < -Q.BIAS_MAX or bias["hi"] > Q.BIAS_MAX)
                     else "") + ").")
            w("")

    w(f"## 6. Stage 5: re-screen of the six language vectors (check: {status})\n")
    if SC:
        if T and not valid:
            C = T["agreement"]["combined"]["all"]
            w(f"**Partially validated check.** Its test error rates: agreement {f(C['agree'], 3)}, false pass "
              f"{f(C['false_pass'], 3)}, false fail {f(C['false_fail'], 3)}. Read every number below with these "
              "rates; comparisons between conditions are more reliable than absolute levels.\n")
        w("Phase 25a difference-of-means vector, layer 9, heldout[328:392], seed 2370, 128 tokens, 64 replies per "
          "condition. Rules components, rules, judge, and **combined** success (rules AND judge). `25a same` = share "
          "of replies identical to Phase 25a's sample of the same condition.\n")
        for k, cell in SC["langs"].items():
            r = cell["readings"]
            w(f"### {Q.NAME.get(k, k)}\n")
            w("| Condition | " + " | ".join(COMP) + " | rules | judge | **combined** | judge: lang / coherent / "
              "addresses | 25a same |")
            w("|---|" + "---|" * (len(COMP) + 5))
            for c, s in cell["conds"].items():
                nm = f"α {s['alpha']}" if s.get("alpha") is not None else CL.get(c, c)
                if s.get("skipped"):
                    nm += f" (skipped: {s['usable']} usable)"
                w(f"| {nm} | " + " | ".join(f(s.get(x)) for x in COMP) + f" | {f(s.get('rules'))} | "
                  f"{f(s.get('judge'))} | **{f(s.get('success'))}** | {f(s.get('judge_lang'))} / "
                  f"{f(s.get('judge_coherent'))} / {f(s.get('judge_addresses'))} | {f(s.get('p25a_identical'))} |")
            w(f"\nCombined: recommended α **{r['best_alpha']}** (success {f(r['best_success'])}; Phase 25a best α "
              f"{r.get('p25a_best_alpha')}, {'lower' if r.get('falls') else 'not lower'}); vector works (≥ 0.70 at "
              f"some α): **{'yes' if r['works'] else 'no'}**; best prompt "
              f"**{CL.get(r['best_prompt'], r['best_prompt'])}**. Rules alone: best α {r['rules_best_alpha']} "
              f"({f(r['rules_best_success'])}), works {r['rules_works']}. Judge alone: best α {r['judge_best_alpha']} "
              f"({f(r['judge_best_success'])}), works {r['judge_works']}.\n")
        if SC.get("skipped"):
            w(f"Skipped for the GPU cap: {SC['skipped']}.\n")
    if SB:
        AA = SB["agreement"]
        w("### Blind reading at the recommended α and the two prompts\n")
        w(f"Read by fresh subagents under the standard before they saw any verdict; 8 replies per condition and "
          f"language. Agreement over {AA['combined']['all']['n']} replies:\n")
        three_way(w, AA)
        three_way(w, AA, by="per_cond")
        w("Check and reading pass rates per condition (combined check)" +
          (" — given because the bias check flagged" if flagged else "") + ":\n")
        w("| Condition | combined check | reading | n |")
        w("|---|---|---|---|")
        for c, v in AA["combined"]["per_cond"].items():
            w(f"| {CL.get(c, c)} | {f(v['check_rate'], 3)} | {f(v['read_rate'], 3)} | {v['n']} |")
        w(f"\nCombined false fails by cause {AA['combined']['attr_false_fail'] or 'none'}; false passes "
          f"{AA['combined']['attr_false_pass'] or 'none'}.\n")
    if SC:
        w("### Readings (spec §5)\n")
        works = [Q.NAME.get(k, k) for k, c in SC["langs"].items() if c["readings"]["works"]]
        tag = "" if valid else " (partially validated check)"
        w(f"- Check: **{status}**.")
        w(f"- Vectors that work{tag}: **{len(works)} of {len(Q.KEYS)}** ({', '.join(works) or 'none'})"
          + (". **Fewer than 4 of 6 work.**" if len(works) < 4 else "."))
        w(f"- Recommended α{tag}: " + ", ".join(f"{Q.NAME.get(k, k)} {c['readings']['best_alpha']}"
                                                for k, c in SC["langs"].items()) + ".")
        w(f"- Best prompt{tag}: " + ", ".join(
            f"{Q.NAME.get(k, k)} {CL.get(c['readings']['best_prompt'], c['readings']['best_prompt'])}"
            for k, c in SC["langs"].items()) + ".")
        w(f"- Languages carried forward{tag}: " + (", ".join(works) or "none") + ".\n")

    w("## 7. GPU time (spec §10)\n")
    w((", ".join(f"{k} {v / 60:.1f} min" for k, v in GPU.items()) or "none") +
      f"; total {sum(GPU.values()) / 3600:.2f} h (cap {Q.GPU_CAP_H} h).\n")
    w("## 8. Predictions against outcomes, and what the data said about each adaptation\n")
    w("*To be hand-written by Claude Code after the report stage, from the numbers above.*\n")
    path = os.path.join(Q.REPO_DIR if not Q.SMOKE else Q.SMOKE, "PHASE27D_RESULTS.md")
    open(path, "w").write("\n".join(L) + "\n")

    sp = os.path.join(Q.REPO_DIR if not Q.SMOKE else Q.SMOKE, "PHASE27D_SPOTCHECK.md")
    M = ["# Phase 27d spot-check: 10 test disagreements for an optional human skim (never a gate)\n",
         f"Drawn with `random.Random({Q.SPOT_SEED})` from all disagreements between the combined check and the blind "
         "reading on the test set. Gloss: Qwen2.5-14B-Instruct.\n"]
    if SP and T:
        sheet = {s["id"]: s for s in J(out, "test_sheet.json")}
        labs = J(out, "test_labels.json")
        for i in SP["spot"]:
            v = T["verdicts"][i]
            M.append(f"## {i} ({sheet[i]['language']})\n\n**Question:** {q(sheet[i]['question'], 300)}\n\n"
                     f"**Reply:**\n\n```\n{sheet[i]['reply']}\n```\n\n"
                     f"**Gloss:** {GL.get(i, '(English or empty: no gloss)')}\n\n"
                     f"**Combined check:** {'pass' if v['success'] else 'fail'} (rules {'pass' if v['rules'] else 'fail'}"
                     f", failed: {', '.join(v.get('failed') or []) or 'none'}; judge {v.get('judge_labels')})"
                     f"  \n**Reading:** {'pass' if Q.read_ok(labs[i]) else 'fail'} ({lab(labs[i])})\n")
    else:
        M.append("N/A: the test set was not scored.\n")
    open(sp, "w").write("\n".join(M) + "\n")
    return [path, sp]
