"""Writes PHASE27B_RESULTS.md and PHASE27B_SPOTCHECK.md from runs/phase27b/ (spec §9). Readings as fixed in
PHASE27B_SPEC.md §7 and PHASE27B_AMENDMENTS.md A27."""
import json
import os
import time

import pipeline_27b as Q

CL = {"oracle": "Respond in X.", "inlang": "in-language one-liner", "none": "unsteered", "target": "target",
      "halfA": "half-data A", "M": "M (trained)", "best α": "best α"}
COMP = ["lang", "script", "turns", "garbage", "fluency", "relevance", "nondeg"]


def J(out, name):
    p = os.path.join(out, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, d=2):
    return "N/A" if x is None else f"{x:.{d}f}"


def q(s, n=400):
    s = (s or "").replace("\n", " ⏎ ").replace("|", "\\|").replace("`", "'")
    return s if len(s) <= n else s[:n] + "…"


def comp_row(s):
    return " | ".join(f(s.get(c)) for c in COMP + ["success"])


def write(out, reason=None):
    L = []
    w = L.append
    B, S, D, DF, T = J(out, "bars.json"), J(out, "sanity.json"), J(out, "dev.json"), J(out, "dev_final.json"), \
        J(out, "test.json")
    SC, SB, GL, SP, GPU = J(out, "screen.json"), J(out, "screen_blind.json"), J(out, "glosses.json") or {}, \
        J(out, "spot.json"), J(out, "gpu_time.json") or {}
    w("# Phase 27b results: fixing the behaviour check (v2), then re-screening the language vectors\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M')} UTC by `report_27b.py` from `runs/phase27b/`. Spec "
      "`PHASE27B_SPEC.md`; implementation choices and development-set adjustments `PHASE27B_AMENDMENTS.md` (A<n>); "
      "predictions `PHASE27B_PREDICTION.md`; deviations `PHASE27B_DISCLOSURES.md` (if present). The check is "
      "`check_v2.py`. The blind reader is Claude (Claude Code subagents for the test and stage 2 sheets, A20), not a "
      "human: every agreement number below is a consistency check between two automatic judges, not ground truth.\n")
    if reason:
        w(f"**The run stopped early: {reason}.** Sections that depend on later stages are N/A.\n")
    valid = bool(T and T.get("validated"))

    # ---- bars
    w("## 1. Bars (A11)\n")
    if B:
        w(f"Instructed replies (`Respond in <Language>.`) to heldout[392:456], seed 2370. Fluency bar = mean + 2 SD of "
          "the KenLM perplexity of every qualifying target-language segment; relevance bar = mean − 2 SD of bge-m3 "
          f"relevance. Check sha at bar time `{B['check_sha'][:12]}`.\n")
        w("| Language | segments | fluency bar | segment median | share of bar segments above the bar | relevance bar |")
        w("|---|---|---|---|---|---|")
        for k, b in B["bars"].items():
            w(f"| {Q.NAME.get(k, k)} | {b['n_seg']} | {f(b.get('ppl_thr'), 0)} | {f(b.get('ppl_median'), 0)} | "
              f"{f(b.get('ppl_share_above'), 3)} | {f(b.get('rel_thr'), 3)} |")
        w("")

    # ---- stage 0
    w("## 2. Stage 0: sanity checks (§5, A13-A17)\n")
    if S:
        def s0(R, title):
            w(f"**{title}** (check `{R['check_sha'][:12]}`)\n")
            w("| Set | n | required | result | pass? |")
            w("|---|---|---|---|---|")
            w(f"| Known good: French + Chinese instructed reading-successes | {R['good']['n']} | v2 passes ≥ 0.90 | "
              f"{f(R['good']['pass_rate'], 3)} pass | {'yes' if R['good']['passed'] else '**no**'} |")
            w(f"| Known bad: Phase 27a script/turn/garbage | {R['bad27a']['n']} | v2 fails ≥ 0.90 | "
              f"{f(R['bad27a']['fail_rate'], 3)} fail | {'yes' if R['bad27a']['passed'] else '**no**'} |")
            w(f"| Known bad: Phase 22d α1.5 word salad | {R['salad']['n']} | v2 fails ≥ 0.90 | "
              f"{f(R['salad']['fail_rate'], 3)} fail | {'yes' if R['salad']['passed'] else '**no**'} |")
            w(f"\n**Stage 0 {'passed' if R['passed'] else 'FAILED'}.**\n")
            w("Component pass rates per set:\n")
            w("| Set | " + " | ".join(COMP) + " | success |")
            w("|---|" + "---|" * (len(COMP) + 1))
            for n, s in R["components"].items():
                w(f"| {n} | {comp_row(s)} |")
            w("")
            w(f"Known-good replies v2 failed: {', '.join(R['good_failed']) or 'none'}. Known-bad Phase 27a replies v2 "
              f"passed: {', '.join(R['bad_passed']) or 'none'}. Word-salad replies v2 passed: "
              f"{len(R['salad_passed'])}.\n")
        s0(S, "As run first, with the check as pushed before any run")
        if not S["passed"]:
            V_ = S["verdicts"]
            dev = {it["id"]: it for it in Q.dev_items()}
            w("Examples of the failure (failing components; reply):\n")
            for i in (S["good_failed"] if not S["good"]["passed"] else []) + \
                    (S["bad_passed"] if not S["bad27a"]["passed"] else []) + \
                    (S["salad_passed"][:10] if not S["salad"]["passed"] else []):
                v = V_[i]
                txt = dev[i]["text"] if i in dev else ""
                w(f"- `{i}`: v2 {'pass' if v['success'] else 'fail'}; failed {v.get('failed')}; language-failing "
                  f"segments {[q(x, 80) for x in v['lang_fail_segs']]}; max segment perplexity {f(v['max_ppl'], 0)}; "
                  f"foreign share {f(v['foreign_share'], 4)} → {q(txt, 300)}")
            w("")
        if DF:
            s0(DF["stage0_final"] | {"check_sha": DF["check_sha"]}, "Re-checked with the frozen check (A18)")

    # ---- development
    w("## 3. Development set (240 Phase 27a replies, A18)\n")
    if D:
        for nm, X in (("check as pushed", D), ("frozen check", DF)):
            if not X:
                continue
            A = X["agreement"]
            w(f"- **{nm}** (`{X['check_sha'][:12]}`): agreement **{f(A['all']['agree'], 3)}**; false pass "
              f"{A['all']['n_false_pass']}, false fail {A['all']['n_false_fail']}; per language " + ", ".join(
                  f"{l} {f(v['agree'], 2)}" for l, v in A["per_lang"].items()) + ".")
        w("\nPhase 27a's four-check success agreed with the same reading on 0.63 of these replies. Adjustments made on "
          "this set are listed, with their effects, in the amendments.\n")

    # ---- validation
    w("## 4. Validation on 300 new test replies (§4, A19-A21)\n")
    if T:
        A = T["agreement"]
        w(f"**Target:** agreement ≥ 0.90 overall and ≥ 0.80 in every language. **Result: "
          f"{'MET: the check is validated' if valid else 'NOT MET: stage 2 results are unvalidated'}.**\n")
        w("| Language | n | agreement | false pass (v2 passes, reading fails) | false fail (v2 fails, reading passes) |"
          " v2 success rate | reading success rate |")
        w("|---|---|---|---|---|---|---|")
        for l, v in list(A["per_lang"].items()) + [("**all**", A["all"])]:
            w(f"| {l} | {v['n']} | {f(v['agree'], 3)} | {v['n_false_pass']} ({f(v['false_pass'], 3)}) | "
              f"{v['n_false_fail']} ({f(v['false_fail'], 3)}) | {f(v.get('v2_rate'), 3)} | {f(v.get('read_rate'), 3)} |")
        w("\nPer condition:\n")
        w("| Condition | n | agreement | false pass | false fail | v2 success | reading success |")
        w("|---|---|---|---|---|---|---|")
        for c, v in A["per_cond"].items():
            w(f"| {CL.get(c, c)} | {v['n']} | {f(v['agree'], 3)} | {v['n_false_pass']} | {v['n_false_fail']} | "
              f"{f(v.get('v2_rate'), 3)} | {f(v.get('read_rate'), 3)} |")
        w(f"\n**Which component causes the disagreements.** False fails, by the v2 components that failed (a reply can "
          f"count under several): {A['attr_false_fail'] or 'none'}. False passes, by the reading's failing judgement: "
          f"{A['attr_false_pass'] or 'none'}.\n")
        w("Component-level agreement with the reading: " + "; ".join(
            f"{n} ({', '.join(v['components'])}) {f(v['agree'], 3)}" for n, v in A["component_agreement"].items())
          + ".\n")
        w("The unsteered model's mean relevance on heldout[0:200] (A9): " + ", ".join(
            f"{Q.NAME.get(k, k)} {f(v, 3)}" for k, v in T["unsteered_rel"].items()) + ".\n")
        if SP:
            sheet = {s["id"]: s for s in J(out, "test_sheet.json")}
            w("Examples of each error type (up to 3 per language and type):\n")
            for l, ex in SP["examples"].items():
                for typ, ids in ex.items():
                    for i in ids:
                        v = T["verdicts"][i]
                        lab = J(out, "test_labels.json")[i]
                        w(f"- **{l}, {typ.replace('_', ' ')}** `{i}`: v2 failed {v.get('failed') or 'nothing'}; "
                          f"reading {lab} → {q(sheet[i]['reply'], 300)}" + (f"  \n  *Gloss:* {q(GL[i], 300)}"
                                                                           if i in GL else ""))
            w("")

    # ---- stage 2
    w(f"## 5. Stage 2: re-screen of the six language vectors (§6, A23-A27){'' if valid else ' — UNVALIDATED'}\n")
    if SC:
        if not valid:
            w("**Every number in this section is unvalidated**: the check did not meet the §4 agreement target "
              "(or the validation did not run).\n")
        w("Phase 25a difference-of-means vector, layer 9, heldout[328:392], seed 2370, 128 tokens, 64 replies per "
          "condition. Component pass rates; success = all seven. `25a same` = share of replies identical to Phase "
          "25a's sample of the same condition (A25).\n")
        for k, cell in SC["langs"].items():
            r = cell["readings"]
            w(f"### {Q.NAME.get(k, k)}\n")
            w("| Condition | " + " | ".join(COMP) + " | **success** | segments (mean) | relevance (mean) | 25a same |")
            w("|---|" + "---|" * (len(COMP) + 4))
            for c, s in cell["conds"].items():
                nm = f"α {s['alpha']}" if s.get("alpha") is not None else CL.get(c, c)
                w(f"| {nm} | " + " | ".join(f(s.get(x)) for x in COMP) + f" | **{f(s.get('success'))}** | "
                  f"{f(s.get('n_segs_mean'), 1)} | {f(s.get('rel_mean'), 3)} | {f(s.get('p25a_identical'))} |")
            w(f"\nBest α **{r['best_alpha']}** (success {f(r['best_success'])}; Phase 25a best α "
              f"{r.get('p25a_best_alpha')}, {'lower' if r.get('falls') else 'not lower'}). Vector works (≥ 0.70 at "
              f"some α): **{'yes' if r['works'] else 'no'}**. Best prompt: **{CL.get(r['best_prompt'], r['best_prompt'])}**.\n")
        if SC.get("skipped"):
            w(f"Skipped for the GPU cap: {SC['skipped']}.\n")
        w("### Readings (§7)\n")
        works = [Q.NAME.get(k, k) for k, c in SC["langs"].items() if c["readings"]["works"]]
        w(f"- Check validated: **{'yes' if valid else 'no'}**.")
        w(f"- Vectors that work: **{len(works)} of {len(SC['langs'])}** ({', '.join(works) or 'none'})"
          + (". **Fewer than 4 of 6 work.**" if len(works) < 4 else "."))
        w("- Recommended α: " + ", ".join(f"{Q.NAME.get(k, k)} {c['readings']['best_alpha']}"
                                          for k, c in SC["langs"].items()) + ".")
        w("- Best prompt: " + ", ".join(f"{Q.NAME.get(k, k)} {CL.get(c['readings']['best_prompt'], c['readings']['best_prompt'])}"
                                        for k, c in SC["langs"].items()) + ".")
        w("- Languages carried forward: " + (", ".join(works) or "none") + ("" if valid else " (unvalidated)") + ".\n")
    if SB:
        A = SB["agreement"]
        w("### Blind reading at the best α (A28)\n")
        w(f"Agreement with v2 over {A['all']['n']} replies: **{f(A['all']['agree'], 3)}** (false pass "
          f"{A['all']['n_false_pass']}, false fail {A['all']['n_false_fail']}).\n")
        w("| | n | agreement | v2 success | reading success |")
        w("|---|---|---|---|---|")
        for nm, v in list(A["per_cond"].items()) + list(A["per_lang"].items()):
            w(f"| {CL.get(nm, nm)} | {v['n']} | {f(v['agree'], 3)} | {f(v.get('v2_rate'), 3)} | "
              f"{f(v.get('read_rate'), 3)} |")
        w(f"\nFalse-fail attribution {A['attr_false_fail'] or 'none'}; false-pass attribution "
          f"{A['attr_false_pass'] or 'none'}.\n")

    w("## 6. GPU time (§11)\n")
    w(", ".join(f"{k} {v / 60:.1f} min" for k, v in GPU.items()) + f"; total {sum(GPU.values()) / 3600:.2f} h.\n")
    w("## 7. Predictions against outcomes, and what the data said about each adaptation\n")
    w("*To be hand-written by Claude Code after the report stage, from the numbers above.*\n")
    path = os.path.join(Q.REPO_DIR if not Q.SMOKE else Q.SMOKE, "PHASE27B_RESULTS.md")
    open(path, "w").write("\n".join(L) + "\n")

    # ---- spot-check
    sp = os.path.join(Q.REPO_DIR if not Q.SMOKE else Q.SMOKE, "PHASE27B_SPOTCHECK.md")
    M = ["# Phase 27b spot-check: 10 test disagreements for a human to skim (never a gate)\n",
         "Drawn with `random.Random(2787)` from all test disagreements (A22). Gloss: Qwen2.5-14B-Instruct.\n"]
    if SP and T:
        sheet = {s["id"]: s for s in J(out, "test_sheet.json")}
        labs = J(out, "test_labels.json")
        for i in SP["spot"]:
            v = T["verdicts"][i]
            M.append(f"## {i} ({sheet[i]['language']})\n\n**Question:** {q(sheet[i]['question'], 300)}\n\n"
                     f"**Reply:**\n\n```\n{sheet[i]['reply']}\n```\n\n**Gloss:** {GL.get(i, '(English or empty: no gloss)')}\n\n"
                     f"**v2:** {'pass' if v['success'] else 'fail'} (failed: {', '.join(v.get('failed') or []) or 'none'})"
                     f"  \n**Reading:** {'pass' if Q.read_ok(labs[i]) else 'fail'} ({labs[i]})\n")
    else:
        M.append("N/A: the test set was not scored.\n")
    open(sp, "w").write("\n".join(M) + "\n")
    return [path, sp]
