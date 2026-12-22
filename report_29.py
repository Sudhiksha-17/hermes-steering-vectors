"""Phase 29 results file (PHASE29_SPEC.md §12). Reads runs/phase29/*.json and PHASE29_PREDICTION.md's JSON block.
Readings follow §9 with the operational definitions of PHASE29_AMENDMENTS.md (G<n>). Every missing input prints N/A."""
import json
import os
import re
import time

REPO = os.path.dirname(os.path.abspath(__file__))
REPS = ["emb", "char", "comb"]
RNAME = {"emb": "bge-m3", "char": "char n-grams", "comb": "combined"}
LANGS = {"french": "French", "chinese": "Chinese", "spanish": "Spanish", "german": "German", "italian": "Italian",
         "portuguese": "Portuguese", "russian": "Russian", "japanese": "Japanese"}
FMTS = {"lower": "Lowercase", "bullets": "Bulleted list", "numbered": "Numbered list", "certainly": "Opens with 'Certainly'",
        "under50": "Under 50 words"}
DNAME = dict(LANGS, **FMTS)
NEW_LANGS = ["spanish", "german", "italian", "portuguese"]
ORDER_L = ["TB", "HA", "HB", "T11", "M", "PE", "PI", "U", "R"]
ORDER_F = ["SB", "S1", "P", "U", "R"]
PROMPTS_L, PROMPTS_F = ["PE", "PI"], ["P"]
HARD_NORM_MAX = 0.15                                     # §9.2
DEFERRED = ["a fine-tuned classifier with seeds", "a second embedding model", "512-token comparisons",
            "multiplicity adjustments"]


def J(out, f):
    p = os.path.join(out, f)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, nd=3):
    if x is None:
        return "N/A"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, float)):
        return f"{x:.{nd}f}"
    return str(x)


def ci(c, nd=3):
    return "N/A" if not c or c[0] is None else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def predictions():
    p = os.path.join(REPO, "PHASE29_PREDICTION.md")
    if not os.path.exists(p):
        return []
    m = re.search(r"```json\n(.*?)\n```", open(p).read(), re.S)
    return json.loads(m.group(1))["predictions"] if m else []


def hard(rows, d, c):
    """§9.2 operational definition (G19): combined normalised point <= 0.15 and, for languages, the combined ΔM 90%
    interval entirely below 0. None when an input is missing."""
    r = rows.get(f"{d}|{c}|comb")
    if not r or r.get("norm") is None:
        return None
    if d in LANGS:
        hi = (r.get("dM_ci90") or [None, None])[1]
        if hi is None:
            return None if r["norm"] <= HARD_NORM_MAX else False
        return r["norm"] <= HARD_NORM_MAX and hi < 0
    return r["norm"] <= HARD_NORM_MAX


def outcome(pid, G, C, R, S):
    rows = (C or {}).get("rows", {})
    p = pid.split("|")
    try:
        if p[0] == "gate":
            if p[1] in (G or {}).get("gates", {}):
                return G["gates"][p[1]]["passed"]
            return False if G and (p[1] in G.get("not_generated", [])) else None
        if p[0] == "alpha":
            return S["selected"][f"{p[1]}|{p[2]}"]
        if p[0] == "norm":
            return rows[f"{p[1]}|{p[2]}|{p[3]}"]["norm"]
        if p[0] == "dM":
            return rows[f"{p[1]}|{p[2]}|{p[3]}"]["dM"]
        if p[0] == "dM_below0":
            hi = rows[f"{p[1]}|{p[2]}|{p[3]}"]["dM_ci90"][1]
            return None if hi is None else hi < 0
        if p[0] == "hard":
            return hard(rows, p[1], p[2])
        if p[0] == "drep":
            return R["rows"][f"{p[1]}|{p[2]}|{p[3]}"]["drep"]
        if p[0] == "drep_tol":
            return "within practical tolerance" in R["rows"][f"{p[1]}|{p[2]}|{p[3]}"]["labels"]
        if p[0] == "drep_eq":
            return "equivalent within ±0.10" in R["rows"][f"{p[1]}|{p[2]}|{p[3]}"]["labels"]
        if p[0] == "same_auc":
            return G["gates"][p[1]]["same"][p[2]]["auc"]
    except (KeyError, TypeError, IndexError):
        return None
    return None


def held(pr, o):
    if o is None:
        return None
    t = pr["type"]
    if t == "bool":
        return bool(o) == bool(pr["expect"])
    if t == "range":
        return pr["expect"][0] <= o <= pr["expect"][1]
    if t == "value":
        return o == pr["expect"]
    return None


def write(out, reason=None):
    St, Q, V, MV, FV, IL, S, GN = (J(out, x) for x in ("status.json", "questions.json", "vectors.json", "m_vectors.json",
                                                         "format_vectors.json", "inlang.json", "screening.json",
                                                         "generation.json"))
    G, MG, C, R, D = (J(out, x) for x in ("gates.json", "margins.json", "comparisons.json", "replication.json",
                                          "descriptors.json"))
    St = St or {}
    rows = (C or {}).get("rows", {})
    desc = (D or {}).get("main", {})
    L = []
    w = L.append
    w("# Phase 29 (slim): replicating the matching measure and widening it to more vectors: results\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC by `report_29.py` from `runs/phase29/`. Spec "
      "`PHASE29_SPEC.md`; choices `PHASE29_AMENDMENTS.md` (G<n>); predictions `PHASE29_PREDICTION.md`; deviations "
      "`PHASE29_DISCLOSURES.md` (if present).\n")
    if reason:
        w(f"**The run ended early: {reason}.** Everything below is what had been computed by then.\n")
    w("**What this measures.** Whether a logistic-regression classifier can tell one condition's replies from the "
      "reference condition's replies (the target vector, sample A) to the same 600 questions. Every result below is "
      "**distributional distinguishability under these representations and sample sizes**, not behavioural "
      "equivalence. A classifier that fails to separate two conditions does not show that they are identical. ΔM "
      "compares two AUCs. AUC is not a distance, so ΔM says nothing about behavioural closeness.\n")
    w("**Nothing in this phase is human-validated.** No person read any reply to check any number here.\n")
    w("**Deferred to a single robustness phase before write-up (not run here):** " + "; ".join(DEFERRED) + ". p-values "
      "are raw. With this many comparisons, the text below avoids blanket claims and lists the exceptions.\n")

    w("## Stages\n")
    for k, v in St.items():
        w(f"- `{k}`: {v.get('state')} at {v.get('time')} UTC" + (f": {v['note']}" if v.get("note") else ""))
    w("")

    # ---------------- questions
    w("## Questions\n")
    if Q:
        dj = Q["disjointness"]
        w(f"- {len(Q['questions'])} evaluation and {len(Q['screening'])} screening questions, taken in order from the "
          f"shuffled WildChat pool from index {Q['start']} (pool of {Q['pool_size']}; the rebuilt pool reproduces the "
          f"cached split: {f(Q['pool_reproduces_cached_split'])}).")
        for nm, k in (("Evaluation", "evaluation"), ("Screening", "screening")):
            c = dj[k]
            w(f"- {nm}: exact overlap with earlier questions (the cached split and Phase 28's 600) "
              f"{c['exact_overlap_earlier']}; exact overlap with any string in {dj['run_json_files']} run-data files of "
              f"{', '.join(dj['run_dirs_checked'])}: {c['exact_overlap_run_data']}; highest word 5-gram Jaccard with an "
              f"earlier question {c['max_5gram_jaccard_vs_earlier']:.2f} (excluded at ≥ {dj['near_dup_threshold']}).")
        x = dj["evaluation_vs_screening"]
        w(f"- Evaluation against screening: exact overlap {x['exact_overlap']}, highest 5-gram Jaccard "
          f"{x['max_5gram_jaccard']:.2f}. Excluded on the way: " + ", ".join(f"{k} {v}" for k, v in Q["exclusions"].items()) + ".")
    else:
        w("N/A")
    w("")

    # ---------------- stage 1
    w("## Stage 1: vectors and screening\n")
    if V:
        w("**Difference-of-means vectors (layer 9) for the new languages** (FineWeb-2 windows minus English windows; "
          "half-data vectors from disjoint halves):\n")
        w("| Language | raw norm | windows | cos(half A, half B) | cos(full, half A) | cos(full, half B) |")
        w("|---|---|---|---|---|---|")
        for k, v in V["langs"].items():
            if not v.get("check_only"):
                w(f"| {LANGS[k[5:]]} | {f(v['raw_norm'], 2)} | {v['n_windows']} | {f(v['half_cos'], 4)} | "
                  f"{f(v['cos_full_halfA'], 4)} | {f(v['cos_full_halfB'], 4)} |")
        fr = V["langs"].get("lang_french", {})
        w(f"\nCode check: French rebuilt with the same code has cosine {f(fr.get('cos_rebuilt_vs_stored_p25a'), 6)} with "
          f"its stored Phase 25a vector, and half cosine {f(fr.get('half_cos'), 4)} (Phase 25a "
          f"{f(fr.get('p25a_half_cos'), 4)}). It reproduces: {f(fr.get('reproduces'))}.\n")
    if MV:
        w("**M vectors for the new languages** (method M, seed 0, layer 9, Phase 23a 14B texts), retrained and checked "
          "against Phase 24's stored vector of the same recipe (tolerance: norm 5%, final loss 10%):\n")
        w("| Language | texts kept | subset | learned norm | Phase 24 norm | final loss | Phase 24 loss | cosine with Phase 24 | same subset | within tolerance |")
        w("|---|---|---|---|---|---|---|---|---|---|")
        for k, v in MV.items():
            w(f"| {LANGS[k[5:]]} | {v['n_kept']} | {v['n_sub']} | {f(v['learned_norm'], 2)} | {f(v['p24_learned_norm'], 2)} | "
              f"{f(v['loss_last'])} | {f(v.get('p24_loss_last'))} | {f(v['cos_vs_p24'], 4)} | {f(v['p24_subset_identical'])} | "
              f"{f(v['matches'])} |")
        w("")
    if FV:
        w("**Format vectors** (method T, layer 20), rebuilt with the pilot's code and checked against the pilot's "
          "recorded numbers (tolerance: norm 5%, final loss 10%). Lowercase reuses Phase 28's rebuild:\n")
        w("| Format | prompt | seed | norm | pilot norm | final loss | pilot loss | within tolerance | cos(seed 0, seed 1) |")
        w("|---|---|---|---|---|---|---|---|---|")
        for d in FMTS:
            r = FV.get(d)
            if not r:
                continue
            for s in ("0", "1"):
                x = r["seeds"][s]
                w(f"| {FMTS[d]} | {r['prompt']!r} | {s} | {f(x['learned_norm'], 2)} | {f(x['pilot_learned_norm'], 2)} | "
                  f"{f(x['loss_last'])} | {f(x['pilot_loss_last'])} | {f(x.get('matches'))} | {f(r['cosine_T0_T1'], 3)} |")
        w("")
    if IL:
        w("**In-language one-liners (PI):** " + "; ".join(f"{LANGS[k[5:]]} {v['prompt']!r}" + (" (reused, Phase 27a)" if v.get("reused_from") else " (written by Qwen2.5-14B)")
                                                           for k, v in IL.items()) + ".\n")
    if S:
        w(f"**Strength rule** ({S['rule']}). Repetition (rep3 = share of repeated token trigrams; 'degenerate' = "
          "rep3 ≥ 0.5) is a descriptor only:\n")
        w("| Language | vector | α | norm | target share | English share | rep3 mean | degenerate share | hit 128 |")
        w("|---|---|---|---|---|---|---|---|---|")
        for k, v in S["runs"].items():
            d, m, a = k.split("|")
            w(f"| {LANGS[d]} | {m} | {a} | {f(v['vec_norm'], 2)} | {f(v['target_share'], 2)} | {f(v['english_share'], 2)} | "
              f"{f(v['rep3_mean'], 3)} | {f(v['rep3_bad_share'], 2)} | {f(v['hit_limit'], 2)} |")
        w("\nChosen α: " + "; ".join(f"{LANGS[k.split('|')[0]]} {k.split('|')[1]} {f(v, 1)}" for k, v in S["selected"].items())
          + ". Reused from Phase 25a: " + "; ".join(f"{LANGS[d]} D {a['D']}, M {a['M']}" for d, a in S["reused_alphas"].items())
          + f". Languages excluded (no α qualifies): {', '.join(LANGS[d] for d in S['excluded_languages']) or 'none'}. "
          f"Languages whose M has no qualifying α (M not generated; ΔM N/A): "
          f"{', '.join(LANGS[d] for d in S['m_not_calibrated']) or 'none'}.\n")
        w("These vectors are **calibrated to the same target-language-share criterion**. That does not make them "
          "equally strong interventions. The descriptors below show how they differ.\n")

    # ---------------- generation
    w("## Stage 2: generation\n")
    if GN:
        w("| Condition | seed | system prompt | layer | vector norm | replies | empty |")
        w("|---|---|---|---|---|---|---|")
        for k, v in GN["conds"].items():
            w(f"| {k} | {v['seed']} | {v['system']!r} | {v['layer'] if v['layer'] is not None else '-'} | "
              f"{f(v['vec_norm'], 2)} | {v['n']} | {v['n_empty']} |")
        inc = [d for d, v in GN.get("count_check", {}).items() if not v["complete"]]
        w(f"\nCount check: complete domains {len(GN.get('domains_complete', []))}; incomplete (excluded): "
          f"{', '.join(inc) or 'none'}; skipped for the GPU cap: {', '.join(GN.get('skipped', [])) or 'none'}.\n")
    else:
        w("N/A\n")

    # ---------------- gates
    w("## Stage 3: gates and margins, per domain\n")
    if G:
        w("Gates: same-vector AUC ≤ 0.60 with permutation p ≥ 0.05 in every representation; AUC against no steering "
          "(U) and against a random direction (R) ≥ 0.90 on the combined representation (lowercase: on character "
          "n-grams as well). Sensitivity in ungated representations is shown for information.\n")
        w("| Domain | Representation | same-vector AUC | p (perm) | passed | AUC vs U | AUC vs R | gated | passed |")
        w("|---|---|---|---|---|---|---|---|---|")
        for d, g in G["gates"].items():
            for rep in REPS:
                s, x = g["same"][rep], g["sens"][rep]
                w(f"| {DNAME[d]} | {RNAME[rep]} | {f(s['auc'])} | {f(s['p_perm'])} | {f(s['passed'])} | {f(x['auc_none'])} | "
                  f"{f(x['auc_rand'])} | {f(x['gated'])} | {f(x['passed']) if x['gated'] else '-'} |")
        w(f"\n**Passing domains:** {', '.join(DNAME[d] for d in G['passing']) or 'none'}. **Failed (excluded):** "
          f"{', '.join(DNAME[d] for d in G['failed']) or 'none'}. **Not generated:** "
          f"{', '.join(DNAME[d] for d in G['not_generated']) or 'none'}.\n")
    if MG:
        w("Margins δ (upper end of the 95% cluster-bootstrap interval of the same-vector AUC). They were pushed before "
          "any prompt comparison:\n")
        w("| Domain | bge-m3 | char n-grams | combined |")
        w("|---|---|---|---|")
        for d, m in MG["margins"].items():
            w(f"| {DNAME[d]} | " + " | ".join(f(m[r]["delta"]) for r in REPS) + " |")
        w("")

    # ---------------- replication
    w("## Replication of Phase 28 (French, Chinese, lowercase)\n")
    if R and R.get("rows"):
        w("Δrep = normalised score in Phase 29 − normalised score in Phase 28. Phase 28's scores were recomputed from its "
          "saved replies with Phase 29's frozen pipeline. The 90% interval comes from independent cluster bootstraps of "
          "the two phases. Labels: **within practical tolerance** if |Δrep| ≤ 0.05; **equivalent within ±0.10** if the "
          "whole interval lies in [−0.10, +0.10]. Both can apply. Otherwise the label is **not replicated within "
          "tolerance**, with its direction. Neither label is statistical replication on its own.\n")
        w(f"Phase 28 recompute: embeddings {R['embeddings']}; largest |recomputed − reported| Phase 28 AUC per "
          "representation: " + ", ".join(f"{RNAME[k]} {f(v, 6)}" for k, v in R["p28_auc_max_abs_diff"].items())
          + ". The combined representation differs by construction, because Phase 29 balances its two blocks (G8).\n")
        for title, prim in (("Prompt comparisons (the primary reading)", True), ("Other comparisons (secondary)", False)):
            w(f"**{title}**\n")
            w("| Domain | Condition | Representation | S(29) | S(28) recomputed | S(28) reported | Δrep | 90% CI | labels |")
            w("|---|---|---|---|---|---|---|---|---|")
            for k, v in R["rows"].items():
                if v["primary"] == prim:
                    w(f"| {DNAME[v['dom']]} | {v['cond']} | {RNAME[v['rep']]} | {f(v['s29'], 2)} | {f(v['s28'], 2)} | "
                      f"{f(v['s28_reported'], 2)} | {f(v['drep'], 3)} | {ci(v['drep_ci90'])} | {'; '.join(v['labels'])} |")
            w("")
        n = R.get("n_primary") or 0
        w("Share of each label among the " + str(n) + " primary comparisons: " + (", ".join(
            f"{k} {v}/{n} ({v / n:.0%})" for k, v in R.get("label_counts_primary", {}).items()) if n else "N/A") + ".\n")
    else:
        w("N/A " + ((R or {}).get("note", "")) + "\n")

    # ---------------- comparisons
    w("## Stage 4: every condition against the target, per domain\n")
    w("AUC = out-of-fold AUC (0.5 = indistinguishable). 90% CI = cluster bootstrap over questions. p = one-sided "
      "within-question label-swap permutation p-value (500 permutations, raw). normalised = (AUC − same-vector AUC) ÷ "
      "(AUC vs U − same-vector AUC). within = the 90% CI's upper end is at most δ. distinguishable = p < 0.05 and not "
      "within the margin. ΔM = AUC(X) − AUC(M), with a paired 90% CI. ratio = (AUC(X) − AUC(same)) ÷ (AUC(M) − "
      "AUC(same)), descriptive only, N/A when the denominator is below 0.10.\n")
    for d in (G or {}).get("passing", []):
        lang = d in LANGS
        w(f"### {DNAME[d]} (reference {'TA' if lang else 'SA'})\n")
        hdr = "| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | distinguishable |"
        if lang:
            hdr += " ΔM | ΔM 90% CI | ratio |"
        w(hdr)
        w("|" + "---|" * (12 if lang else 9))
        for c in (ORDER_L if lang else ORDER_F):
            for rep in REPS:
                r = rows.get(f"{d}|{c}|{rep}")
                if not r:
                    continue
                line = (f"| {c} | {RNAME[rep]} | {f(r['auc'])} | {ci(r['ci90'])} | {f(r['p_perm'])} | {f(r['norm'], 2)} | "
                        f"{ci(r['norm_ci90'], 2)} | {f(r['within'])} | {f(r['distinguishable'])} |")
                if lang:
                    line += f" {f(r.get('dM'))} | {ci(r.get('dM_ci90'))} | {f(r.get('ratio'), 2)} |"
                w(line)
        w("")

    # ---------------- map
    w("## The map: where prompts are hard to distinguish from the vector\n")
    w("A prompt is **hard to distinguish from the vector** if its combined normalised score is at most 0.15 and, for "
      "languages, its combined ΔM interval lies entirely below 0 (§9.2, G19). This is never 'matches' or 'equivalent'.\n")
    w("| Domain | Prompt | system prompt | normalised (bge-m3 / char / combined) | combined 90% CI | combined ΔM | ΔM 90% CI | hard to distinguish |")
    w("|---|---|---|---|---|---|---|---|")
    hard_list = []
    for d in (G or {}).get("passing", []):
        for c in (PROMPTS_L if d in LANGS else PROMPTS_F):
            r = rows.get(f"{d}|{c}|comb")
            if not r:
                continue
            h = hard(rows, d, c)
            if h:
                hard_list.append(f"{DNAME[d]} {c}")
            sysp = (GN or {}).get("conds", {}).get(f"{d}|{c}", {}).get("system")
            w(f"| {DNAME[d]} | {c} | {sysp!r} | " + " / ".join(f(rows.get(f'{d}|{c}|{rep}', {}).get('norm'), 2) for rep in REPS)
              + f" | {ci(r['norm_ci90'], 2)} | {f(r.get('dM')) if d in LANGS else '-'} | "
              f"{ci(r.get('dM_ci90')) if d in LANGS else '-'} | {f(h)} |")
    w(f"\nHard to distinguish from the vector: {', '.join(hard_list) or 'none'}. (N/A in the last column: the score is "
      "at most 0.15 but ΔM is unavailable because M had no qualifying α, so the prompt is not labelled, G19.)\n")
    w("**What differs (descriptors, vector sample A beside each prompt):**\n")
    for d in (G or {}).get("passing", []):
        ref = "TA" if d in LANGS else "SA"
        a = desc.get(f"{d}|{ref}")
        if not a:
            continue
        for c in (PROMPTS_L if d in LANGS else PROMPTS_F):
            b = desc.get(f"{d}|{c}")
            if not b:
                continue
            if d in LANGS:
                w(f"- {DNAME[d]} {c}: target share {f(b['target_lang_share'], 2)} (vector {f(a['target_lang_share'], 2)}); "
                  f"English {f(b['english_label_share'], 2)} ({f(a['english_label_share'], 2)}); another-language segment "
                  f"{f(b['any_other_lang_segment'], 2)} ({f(a['any_other_lang_segment'], 2)}); foreign script "
                  f"{f(b['foreign_script_share_mean'], 3)} ({f(a['foreign_script_share_mean'], 3)}); median length "
                  f"{f(b['len_median'], 0)} ({f(a['len_median'], 0)}) tokens; hit 128 {f(b['hit_limit'], 2)} ({f(a['hit_limit'], 2)}).")
            else:
                w(f"- {DNAME[d]} {c}: exact check ({b['own_check']}) {f(b['own_rate'], 2)} (vector {f(a['own_rate'], 2)}); "
                  f"median length {f(b['len_median'], 0)} ({f(a['len_median'], 0)}) tokens; hit 128 {f(b['hit_limit'], 2)} "
                  f"({f(a['hit_limit'], 2)}); median words {f(b['checks']['words_median'], 0)} ({f(a['checks']['words_median'], 0)}).")
    w("")

    # ---------------- vectors for Phase 30
    w("## Vectors available for Phase 30\n")
    w("Every domain that passed its gates. The best prompt is the one with the lowest combined normalised score.\n")
    w("| Domain | vector | layer | α | norm | best prompt | its combined normalised score | hard to distinguish |")
    w("|---|---|---|---|---|---|---|---|")
    for d in (G or {}).get("passing", []):
        lang = d in LANGS
        cands = [(rows[f"{d}|{c}|comb"]["norm"], c) for c in (PROMPTS_L if lang else PROMPTS_F)
                 if rows.get(f"{d}|{c}|comb") and rows[f"{d}|{c}|comb"]["norm"] is not None]
        best = min(cands) if cands else (None, None)
        g = (GN or {}).get("conds", {}).get(f"{d}|{'TA' if lang else 'SA'}", {})
        if lang:
            src = "Phase 29 difference-of-means" if d in NEW_LANGS else "Phase 25a difference-of-means (method D)"
            a = (S or {}).get("selected", {}).get(f"{d}|D") if d in NEW_LANGS else (S or {}).get("reused_alphas", {}).get(d, {}).get("D")
        else:
            src = "distillation-pilot method T, seed 0" + (" (Phase 28 rebuild)" if d == "lower" else " (Phase 29 rebuild)")
            a = None
        sysp = (GN or {}).get("conds", {}).get(f"{d}|{best[1]}", {}).get("system") if best[1] else None
        w(f"| {DNAME[d]} | {src} | {9 if lang else 20} | {f(a, 1) if a is not None else '-'} | {f(g.get('vec_norm'), 2)} | "
          f"{best[1] or 'N/A'} {sysp!r} | {f(best[0], 2)} | {f(hard(rows, d, best[1])) if best[1] else 'N/A'} |")
    w("")

    # ---------------- descriptors
    w("## Descriptors (numbers, never pass/fail)\n")
    if desc:
        w("Languages: target share = lingua labels the whole reply as the target language; switching = at least one "
          "kept segment in another language (check_v3); lang-check fail = check_v3's language component fails; foreign "
          "script = mean share of characters outside the target's scripts; English = lingua labels the reply English.\n")
        w("| Domain | Condition | target share | switching | lang-check fail | foreign script | English | median length | IQR | hit 128 | empty |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for k, v in desc.items():
            d, c = k.split("|")
            if d in LANGS:
                w(f"| {LANGS[d]} | {c} | {f(v['target_lang_share'], 2)} | {f(v['any_other_lang_segment'], 2)} | "
                  f"{f(v['lang_component_fail'], 2)} | {f(v['foreign_script_share_mean'], 3)} | {f(v['english_label_share'], 2)} | "
                  f"{f(v['len_median'], 0)} | {f(v['len_q25'], 0)}-{f(v['len_q75'], 0)} | {f(v['hit_limit'], 2)} | {v['n_empty']} |")
        w("\nFormats: the exact check is the pilot's A13 definition for that format. All five checks are shown for every "
          "reply set.\n")
        w("| Domain | Condition | exact check | rate | bullets | numbered | 'Certainly' | under 50 words | lowercase (pilot) | lowercase outside code | median words | median length | hit 128 |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for k, v in desc.items():
            d, c = k.split("|")
            if d in FMTS:
                x = v["checks"]
                w(f"| {FMTS[d]} | {c} | {v['own_check']} | {f(v['own_rate'], 2)} | {f(x['bullets'], 2)} | {f(x['numbered'], 2)} | "
                  f"{f(x['certainly'], 2)} | {f(x['under50'], 2)} | {f(x['lowercase'], 2)} | {f(x['lowercase_outside_code'], 2)} | "
                  f"{f(x['words_median'], 0)} | {f(v['len_median'], 0)} | {f(v['hit_limit'], 2)} |")
        w("")
    else:
        w("N/A\n")

    # ---------------- predictions
    w("## Predictions against outcomes\n")
    P = predictions()
    if P:
        w("| id | prediction | confidence | outcome | held |")
        w("|---|---|---|---|---|")
        nh = nt = 0
        for p in P:
            o = outcome(p["id"], G, C, R, S)
            h = held(p, o)
            if h is not None:
                nt += 1
                nh += int(h)
            ov = f(o, 3) if isinstance(o, float) else (f(o) if isinstance(o, bool) else ("N/A" if o is None else str(o)))
            w(f"| {p['id']} | {p['claim']} | {p['confidence']:.2f} | {ov} | {f(h)} |")
        w(f"\nHeld: {nh} of {nt} with an outcome ({len(P) - nt} without one).\n")
    else:
        w("N/A\n")

    # ---------------- adaptations
    w("## The untested adaptations (spec §1) and what the data said\n")
    if S:
        q = [d for d in NEW_LANGS if S["selected"].get(f"{d}|D") is not None]
        w(f"1. **Strength rule.** {len(q)} of 4 new languages qualified, at α "
          + ", ".join(f"{LANGS[d]} {S['selected'][f'{d}|D']}" for d in q)
          + ". The rule equalises only the target-language share. The screening and evaluation descriptors show the "
            "other differences (repetition, English share, length).")
    else:
        w("1. **Strength rule.** N/A.")
    if MV and S:
        w("2. **New M vectors.** Retrained vectors against Phase 24's stored ones (cosine): " + ", ".join(
            f"{LANGS[k[5:]]} {f(v['cos_vs_p24'], 4)}" for k, v in MV.items()) + ". α by the same rule: " + ", ".join(
            f"{LANGS[d]} {f(S['selected'].get(f'{d}|M'), 1)}" for d in NEW_LANGS) + ".")
    else:
        w("2. **New M vectors.** N/A.")
    if FV:
        w("3. **Format vectors.** Rebuild within tolerance: " + ", ".join(f"{FMTS[d]} {f(FV[d]['all_match'])}" for d in FMTS if d in FV)
          + ". Gates passed: " + ", ".join(f"{FMTS[d]} {f((G or {}).get('gates', {}).get(d, {}).get('passed'))}" for d in FMTS) + ".")
    else:
        w("3. **Format vectors.** N/A.")
    nb = [f"{DNAME[d]} {c}" for d in (G or {}).get("passing", []) if d in LANGS for c in PROMPTS_L
          if (rows.get(f"{d}|{c}|comb") or {}).get("dM_ci90", [None, None])[1] is not None
          and rows[f"{d}|{c}|comb"]["dM_ci90"][1] < 0]
    w(f"4. **ΔM against M.** Prompts whose combined ΔM interval lies entirely below 0: {', '.join(nb) or 'none'}. The "
      "ratio is descriptive only.")
    w(f"5. **Per-domain gating.** Failed: {', '.join(DNAME[d] for d in (G or {}).get('failed', [])) or 'none'}; not "
      f"generated: {', '.join(DNAME[d] for d in (G or {}).get('not_generated', [])) or 'none'}. The run continued for "
      "the others.")
    w("6. **Replication as a difference with uncertainty.** " + ((
        ", ".join(f"{k} {v}/{R['n_primary']}" for k, v in R.get("label_counts_primary", {}).items()) + " of the primary "
        "comparisons.") if R and R.get("n_primary") else "N/A."))
    w("")
    w("## Not human-validated\n")
    w("Nothing in this phase is human-validated. Every number comes from automatic measures: classifiers on "
      "embeddings and character n-grams, a language identifier, and pattern checks. No person read the replies to "
      "confirm any of them.\n")
    txt = "\n".join(L) + "\n"
    p = os.path.join(REPO, "PHASE29_RESULTS.md") if not os.environ.get("P29_SMOKE") else os.path.join(out, "RESULTS.md")
    open(p, "w").write(txt)
    return [p]
