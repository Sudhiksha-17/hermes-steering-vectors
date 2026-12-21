"""Writes PHASE27C_RESULTS.md and PHASE27C_SPOTCHECK.md from runs/phase27c/ (spec §9). Readings as fixed in
PHASE27C_SPEC.md §6 and PHASE27C_AMENDMENTS.md D15."""
import json
import os
import time

import pipeline_27c as Q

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


def agree_table(w, A, title):
    w(f"**{title}**\n")
    w("| | n | agreement | false pass (check passes, reading fails) | false fail (check fails, reading passes) | "
      "check success | reading success |")
    w("|---|---|---|---|---|---|---|")
    for l, v in list(A["per_lang"].items()) + [("**all**", A["all"])]:
        w(f"| {l} | {v['n']} | {f(v['agree'], 3)} | {v['n_false_pass']} ({f(v['false_pass'], 3)}) | "
          f"{v['n_false_fail']} ({f(v['false_fail'], 3)}) | {f(v.get('check_rate'), 3)} | {f(v.get('read_rate'), 3)} |")
    w("")


def three_way(w, AA, by="per_lang"):
    w(f"| {'Language' if by == 'per_lang' else 'Condition'} | rules alone | judge alone | **combined** | n |")
    w("|---|---|---|---|---|")
    keys = list(AA["combined"][by].keys())
    for k in keys:
        w(f"| {CL.get(k, k)} | " + " | ".join(f(AA[x][by].get(k, {}).get("agree"), 3) for x in ("rules", "judge"))
          + f" | **{f(AA['combined'][by][k]['agree'], 3)}** | {AA['combined'][by][k]['n']} |")
    if by == "per_lang":
        w("| **all** | " + " | ".join(f(AA[x]["all"]["agree"], 3) for x in ("rules", "judge"))
          + f" | **{f(AA['combined']['all']['agree'], 3)}** | {AA['combined']['all']['n']} |")
    w("")


def sanity_block(w, S, title):
    w(f"**{title}**\n")
    w("| Set | n | required | combined | rules alone | judge alone | pass? |")
    w("|---|---|---|---|---|---|---|")
    R, Ro, Jo = S, S.get("rules_only", {}), S.get("judge_only", {})
    w(f"| Reading successes (all 148 development replies the reading passed) | {R['good']['n']} | passes ≥ 0.90 | "
      f"{f(R['good']['pass_rate'], 3)} | {f(Ro.get('good', {}).get('pass_rate'), 3)} | "
      f"{f(Jo.get('good', {}).get('pass_rate'), 3)} | {'yes' if R['good']['passed'] else '**no**'} |")
    w(f"| Known bad: script switching, chat turns, garbage (Phase 27b causes) | {R['bad27a']['n']} | fails ≥ 0.90 | "
      f"{f(R['bad27a']['fail_rate'], 3)} | {f(Ro.get('bad27a', {}).get('fail_rate'), 3)} | "
      f"{f(Jo.get('bad27a', {}).get('fail_rate'), 3)} | {'yes' if R['bad27a']['passed'] else '**no**'} |")
    w(f"| Phase 22d α1.5 word salad | {R['salad']['n']} | fails ≥ 0.90 | {f(R['salad']['fail_rate'], 3)} | "
      f"{f(Ro.get('salad', {}).get('fail_rate'), 3)} | {f(Jo.get('salad', {}).get('fail_rate'), 3)} | "
      f"{'yes' if R['salad']['passed'] else '**no**'} |")
    w(f"\n**Sanity {'passed' if R['passed'] else 'FAILED'}.** This is a correctness check on tuned code, not an "
      "independent test: the rules were tuned on these development replies.\n")
    w("Component pass rates per set (rules components, judge, combined):\n")
    w("| Set | " + " | ".join(COMP) + " | rules | judge | combined |")
    w("|---|" + "---|" * (len(COMP) + 3))
    for n, s in R["components"].items():
        w(f"| {n} | " + " | ".join(f(s.get(c)) for c in COMP + ["rules", "judge", "success"]) + " |")
    w(f"\nReading successes the combined check failed: {', '.join(R['good_failed']) or 'none'}. Known-bad replies it "
      f"passed: {', '.join(R['bad_passed']) or 'none'}. Word-salad replies it passed: {len(R['salad_passed'])}.\n")


def write(out, reason=None):
    L = []
    w = L.append
    B, JD, D, S, T = J(out, "bars.json"), J(out, "judge_dev.json"), J(out, "dev_final.json"), J(out, "sanity.json"), \
        J(out, "test.json")
    SC, SB, GL, SP, GPU, DJ = J(out, "screen.json"), J(out, "screen_blind.json"), J(out, "glosses.json") or {}, \
        J(out, "spot.json"), J(out, "gpu_time.json") or {}, J(out, "test_disjointness.json")
    w("# Phase 27c results: behaviour check v3 (rules plus a judge model), validated, then the re-screen\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M')} UTC by `report_27c.py` from `runs/phase27c/`. Spec "
      "`PHASE27C_SPEC.md`; implementation choices and development-set tuning `PHASE27C_AMENDMENTS.md` (B rules, C "
      "judge, D stages); predictions `PHASE27C_PREDICTION.md`; deviations `PHASE27C_DISCLOSURES.md` (if present). The "
      "rules are `check_v3.py`, the judge `judge_v3.py` (Qwen2.5-32B-Instruct). The blind reader is Claude (Claude "
      "Code: the main session for the Phase 27a development labels, fresh subagents for the test and stage 4 sheets), "
      "not a human: every agreement number below is a consistency check between automatic judges, not ground truth.\n")
    if reason:
        w(f"**The run stopped early: {reason}.** Sections that depend on later stages are N/A.\n")
    valid = bool(T and T.get("validated"))

    w("## 1. Bars (B13)\n")
    if B:
        w("Phase 27b's instructed replies (`Respond in <Language>.`) to heldout[392:456], seed 2370, segmented by the "
          f"frozen check (`{B['check_sha'][:12]}`). Fluency bar = mean + 2 SD of the KenLM perplexity of every kept "
          "target-language segment; relevance bar = Phase 27b's (mean − 2 SD of bge-m3 relevance).\n")
        w("| Language | segments | fluency bar | segment median | share of bar segments above the bar | relevance bar |")
        w("|---|---|---|---|---|---|")
        for k, b in B["bars"].items():
            w(f"| {Q.NAME.get(k, k)} | {b['n_seg']} | {f(b.get('ppl_thr'), 0)} | {f(b.get('ppl_median'), 0)} | "
              f"{f(b.get('ppl_share_above'), 3)} | {f(b.get('rel_thr'), 3)} |")
        w("")

    w("## 2. Stage 1: tuning on the development set (240 Phase 27a replies)\n")
    if JD and JD.get("dev_agreement"):
        A = JD["dev_agreement"]
        w(f"**Judge on the development set** (prompt sha `{JD['prompt_sha'][:12]}`, fixed before any run, never "
          f"changed): agreement with the reading **{f(A['all']['agree'], 3)}** (false pass {A['all']['n_false_pass']}, "
          f"false fail {A['all']['n_false_fail']}); per language " + ", ".join(
              f"{l} {f(v['agree'], 2)}" for l, v in A["per_lang"].items()) + "; per-label agreement " + ", ".join(
              f"{k} {f(v, 3)}" for k, v in (A.get("judge_label_agreement") or {}).items()) + ".\n")
    if D:
        w(f"**With the frozen rules** (`{D['check_sha'][:12]}`), development agreement with the reading:\n")
        three_way(w, D["agreement"])
        w("The rule changes made on this set, with their effect on development agreement, are listed in the "
          "amendments (section \"Development-set tuning\"). Phase 27a's four-check success agreed with the same "
          "reading on 0.63 of these replies.\n")

    w("## 3. Stage 2: sanity (correctness check on tuned code)\n")
    if S:
        sanity_block(w, S, f"Frozen check `{S['check_sha'][:12]}` with the judge")
        if not S["passed"] and D:
            V_ = D["verdicts"]
            dev = {it["id"]: it for it in Q.dev_items()}
            w("Examples of the failure:\n")
            ids = (S["good_failed"] if not S["good"]["passed"] else []) + \
                (S["bad_passed"] if not S["bad27a"]["passed"] else []) + \
                (S["salad_passed"][:10] if not S["salad"]["passed"] else [])
            for i in ids[:30]:
                v = V_[i]
                txt = dev[i]["text"] if i in dev else ""
                w(f"- `{i}`: combined {'pass' if v['success'] else 'fail'}; failed {v.get('failed_all')}; judge "
                  f"{v.get('judge_labels')} → {q(txt, 300)}")
            w("")

    w("## 4. Stage 3: validation on 300 test replies\n")
    if DJ:
        w(f"**Question disjointness (checked mechanically):** {len(DJ['test_questions'])} test questions, "
          f"{len(DJ['dev_questions'])} development questions; index overlap {DJ['index_overlap'] or 'none'}; same "
          f"normalised text {DJ['text_overlap'] or 'none'}; highest character 5-gram Jaccard similarity of a test "
          f"question to a development question {f(DJ['max_jaccard_test_vs_dev'], 3)} (rule: < 0.5); "
          f"{len(DJ['excluded'])} questions excluded as near-duplicates. Disjoint: **{DJ['disjoint']}**.\n")
    if T:
        AA = T["agreement"]
        w(f"**Target:** combined agreement ≥ 0.90 overall and ≥ 0.80 in every language. **Result: "
          f"{'MET: the check is validated' if valid else 'NOT MET: stage 4 results are unvalidated'}.**\n")
        three_way(w, AA)
        for x in ("combined", "rules", "judge"):
            agree_table(w, AA[x], f"{WN[x]}")
        w("Per condition (agreement):\n")
        three_way(w, AA, by="per_cond")
        for x in ("combined", "rules", "judge"):
            A = AA[x]
            w(f"- **{WN[x]}**: false fails by cause {A['attr_false_fail'] or 'none'}; false passes by the reading's "
              f"failing judgement {A['attr_false_pass'] or 'none'}.")
        jl = AA["judge"].get("judge_label_agreement") or {}
        w(f"\nJudge label agreement with the reading's labels: " + ", ".join(f"{k} {f(v, 3)}" for k, v in jl.items())
          + ".\n")
        w("The unsteered model's mean relevance on heldout[0:200]: " + ", ".join(
            f"{Q.NAME.get(k, k)} {f(v, 3)}" for k, v in T["unsteered_rel"].items()) + ".\n")
        if SP:
            sheet = {s["id"]: s for s in J(out, "test_sheet.json")}
            labs = J(out, "test_labels.json")
            w("Examples of each error type (up to 3 per language and type), for the combined check:\n")
            for l, ex in SP["examples"].get("combined", {}).items():
                for typ, ids in ex.items():
                    for i in ids:
                        v = T["verdicts"][i]
                        w(f"- **{l}, {typ.replace('_', ' ')}** `{i}`: failed {v.get('failed_all') or 'nothing'}; "
                          f"judge {v.get('judge_labels')}; reading {labs[i]} → {q(sheet[i]['reply'], 300)}"
                          + (f"  \n  *Gloss:* {q(GL[i], 300)}" if i in GL else ""))
            w("")

    w(f"## 5. Stage 4: re-screen of the six language vectors{'' if valid else ' — UNVALIDATED'}\n")
    if SC:
        if not valid:
            w("**Every number in this section is unvalidated**: the check did not meet the stage 3 target (or the "
              "validation did not run).\n")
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
            w(f"\nCombined: best α **{r['best_alpha']}** (success {f(r['best_success'])}; Phase 25a best α "
              f"{r.get('p25a_best_alpha')}, {'lower' if r.get('falls') else 'not lower'}); vector works (≥ 0.70 at some "
              f"α): **{'yes' if r['works'] else 'no'}**; best prompt **{CL.get(r['best_prompt'], r['best_prompt'])}**. "
              f"Rules alone: best α {r['rules_best_alpha']} ({f(r['rules_best_success'])}), works {r['rules_works']}. "
              f"Judge alone: best α {r['judge_best_alpha']} ({f(r['judge_best_success'])}), works {r['judge_works']}.\n")
        if SC.get("skipped"):
            w(f"Skipped for the GPU cap: {SC['skipped']}.\n")
        w("### Readings (§6)\n")
        works = [Q.NAME.get(k, k) for k, c in SC["langs"].items() if c["readings"]["works"]]
        tag = "" if valid else " (unvalidated)"
        w(f"- Check validated: **{'yes' if valid else 'no'}**.")
        w(f"- Vectors that work{tag}: **{len(works)} of {len(Q.KEYS)}** ({', '.join(works) or 'none'})"
          + (". **Fewer than 4 of 6 work.**" if len(works) < 4 else "."))
        w(f"- Recommended α{tag}: " + ", ".join(f"{Q.NAME.get(k, k)} {c['readings']['best_alpha']}"
                                                for k, c in SC["langs"].items()) + ".")
        w(f"- Best prompt{tag}: " + ", ".join(
            f"{Q.NAME.get(k, k)} {CL.get(c['readings']['best_prompt'], c['readings']['best_prompt'])}"
            for k, c in SC["langs"].items()) + ".")
        w(f"- Languages carried forward{tag}: " + (", ".join(works) or "none") + ".\n")
    if SB:
        AA = SB["agreement"]
        w("### Blind reading at the best α and the two prompts\n")
        w(f"Read by fresh subagents before they saw any verdict. Agreement over {AA['combined']['all']['n']} replies:\n")
        three_way(w, AA)
        three_way(w, AA, by="per_cond")
        w(f"Combined false fails by cause {AA['combined']['attr_false_fail'] or 'none'}; false passes "
          f"{AA['combined']['attr_false_pass'] or 'none'}.\n")

    w("## 6. GPU time (§11)\n")
    w(", ".join(f"{k} {v / 60:.1f} min" for k, v in GPU.items()) + f"; total {sum(GPU.values()) / 3600:.2f} h.\n")
    w("## 7. Predictions against outcomes, and what the data said about each adaptation\n")
    w("*To be hand-written by Claude Code after the report stage, from the numbers above.*\n")
    path = os.path.join(Q.REPO_DIR if not Q.SMOKE else Q.SMOKE, "PHASE27C_RESULTS.md")
    open(path, "w").write("\n".join(L) + "\n")

    sp = os.path.join(Q.REPO_DIR if not Q.SMOKE else Q.SMOKE, "PHASE27C_SPOTCHECK.md")
    M = ["# Phase 27c spot-check: 10 test disagreements for a human to skim (never a gate)\n",
         f"Drawn with `random.Random({Q.SPOT_SEED})` from all disagreements between the combined check and the blind "
         "reading on the test set (D17). Gloss: Qwen2.5-14B-Instruct.\n"]
    if SP and T:
        sheet = {s["id"]: s for s in J(out, "test_sheet.json")}
        labs = J(out, "test_labels.json")
        for i in SP["spot"]:
            v = T["verdicts"][i]
            M.append(f"## {i} ({sheet[i]['language']})\n\n**Question:** {q(sheet[i]['question'], 300)}\n\n"
                     f"**Reply:**\n\n```\n{sheet[i]['reply']}\n```\n\n**Gloss:** {GL.get(i, '(English or empty: no gloss)')}\n\n"
                     f"**Combined check:** {'pass' if v['success'] else 'fail'} (rules {'pass' if v['rules'] else 'fail'}"
                     f", failed: {', '.join(v.get('failed') or []) or 'none'}; judge {v.get('judge_labels')})"
                     f"  \n**Reading:** {'pass' if Q.read_ok(labs[i]) else 'fail'} ({labs[i]})\n")
    else:
        M.append("N/A: the test set was not scored.\n")
    open(sp, "w").write("\n".join(M) + "\n")
    return [path, sp]
