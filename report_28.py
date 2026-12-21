"""Phase 28 results file (PHASE28_SPEC.md §13). Reads runs/phase28/*.json and PHASE28_PREDICTION.md's JSON block.
Readings follow §10 with the operational definitions of PHASE28_AMENDMENTS.md F15. Every missing input prints N/A."""
import json
import os
import re
import time

REPO = os.path.dirname(os.path.abspath(__file__))
REPS = ["emb", "char", "comb"]
RNAME = {"emb": "bge-m3", "char": "char n-grams", "comb": "combined"}
DOMS = {"french": "French", "chinese": "Chinese", "lower": "Lowercase"}
ORDER = {"french": ["TB", "HA", "HB", "T11", "M", "PE", "PI", "U", "R"],
         "chinese": ["TB", "HA", "HB", "T11", "M", "PE", "PI", "U", "R"],
         "lower": ["SB", "S1", "P", "U", "R"]}
REF = {"french": "TA", "chinese": "TA", "lower": "SA"}
CLOSE0, NEAR1 = 0.10, 0.75                     # F15


def J(out, f):
    p = os.path.join(out, f)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, nd=3):
    if x is None:
        return "N/A"
    if isinstance(x, bool):
        return "yes" if x else "no"
    return f"{x:.{nd}f}"


def ci(c, nd=3):
    return "N/A" if not c or c[0] is None else f"[{c[0]:.{nd}f}, {c[1]:.{nd}f}]"


def predictions():
    p = os.path.join(REPO, "PHASE28_PREDICTION.md")
    if not os.path.exists(p):
        return []
    m = re.search(r"```json\n(.*?)\n```", open(p).read(), re.S)
    return json.loads(m.group(1))["predictions"] if m else []


def outcome(pid, C, G, D):
    """The observed value for a prediction id (None when its input is missing)."""
    rows = (C or {}).get("rows", {})
    parts = pid.split("|")
    kind = parts[0]
    try:
        if kind == "gates_all":
            return G["passed"]
        if kind == "gate":
            return G["gates"][parts[1]]["passed"]
        if kind == "same_auc":
            return G["gates"][parts[1]]["same"][parts[2]]["auc"]
        if kind == "within":
            return rows[f"{parts[1]}|{parts[2]}|{parts[3]}"]["within"]
        if kind == "norm":
            return rows[f"{parts[1]}|{parts[2]}|{parts[3]}"]["norm"]
        if kind == "distinguishable":
            return rows[f"{parts[1]}|{parts[2]}|{parts[3]}"]["distinguishable"]
        if kind == "char_not_emb":
            return rows["lower|P|char"]["distinguishable"] and not rows["lower|P|emb"]["distinguishable"]
        if kind == "hit":
            d = D["long"][f"{parts[1]}|{parts[2]}"][f"at_{parts[3]}"]
            return d["hit_limit"]
        if kind == "lowrate":
            return D["main"][f"lower|{parts[1]}"]["no_upper_outside_code"]
    except (KeyError, TypeError):
        return None
    return None


def write(out, reason=None):
    S, Q, LV, GN = J(out, "status.json") or {}, J(out, "questions.json"), J(out, "lowercase_vectors.json"), \
        J(out, "generation.json")
    G, MG, C, SP, D = J(out, "gates.json"), J(out, "margins.json"), J(out, "comparisons.json"), \
        J(out, "supplementary.json"), J(out, "descriptors.json")
    L = []
    w = L.append
    w("# Phase 28: validating the matching measure (paired classifier two-sample test), pilot: results\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M')} UTC by `report_28.py` from `runs/phase28/`. Spec `PHASE28_SPEC.md`; "
      "choices `PHASE28_AMENDMENTS.md` (F<n>); predictions `PHASE28_PREDICTION.md`; deviations "
      "`PHASE28_DISCLOSURES.md` (if present).\n")
    w("**What this measures.** Whether a logistic-regression classifier can tell one condition's replies from the "
      "reference condition's replies to the same 600 questions. Every result below is **distributional "
      "distinguishability under these representations and sample sizes**, not behavioural equivalence: a classifier "
      "that fails to separate two conditions does not show they are identical.\n")
    w("**Nothing in this phase is human-validated.** No reply was read by a person to check any number here.\n")
    if reason:
        w(f"**The run ended early:** {reason}\n")

    w("## Stages\n")
    for k, v in S.items():
        w(f"- `{k}`: {v.get('state')} at {v.get('time')} UTC" + (f": {v['note']}" if v.get("note") else ""))
    w("")

    w("## Questions and generation\n")
    if Q:
        dj = Q["disjointness"]
        w(f"- {len(Q['questions'])} English WildChat questions, taken in order from the shuffled pool after index 1500 "
          f"(pool of {Q['pool_size']}; the rebuilt pool reproduces the cached 1,500-question split: "
          f"{f(Q['pool_reproduces_cached_split'])}).")
        w(f"- Disjointness, checked mechanically: exact overlap with the cached split {dj['exact_overlap_cached']}; "
          f"exact overlap with any string in {dj['run_json_files']} run-data files of "
          f"{', '.join(dj['run_dirs_checked'])}: {dj['exact_overlap_run_data']}; highest word 5-gram Jaccard with any "
          f"cached question {dj['max_5gram_jaccard_vs_cached']:.2f} (excluded at ≥ {dj['near_dup_threshold']}). "
          f"Excluded on the way: " + ", ".join(f"{k} {v}" for k, v in Q["exclusions"].items()) + ".")
    else:
        w("- N/A")
    if LV:
        w(f"- Lowercase vectors rebuilt with the pilot's code (F3a): " + "; ".join(
            f"seed {s}: norm {v['learned_norm']:.2f} (pilot {v['pilot_learned_norm']:.2f}), final loss "
            f"{v['loss_last']:.3f} (pilot {v['pilot_loss_last']:.3f}), within tolerance {f(v['matches'])}"
            for s, v in LV["seeds"].items()) + f"; cosine between seeds {LV['cosine_T0_T1']:.3f} (spec: 0.98).")
    if GN:
        w("\n| Condition | seed | system prompt | layer | vector norm | max tokens | replies | empty |")
        w("|---|---|---|---|---|---|---|---|")
        for k, v in GN["conds"].items():
            w(f"| {k} | {v['seed']} | {v['system']!r} | {v['layer'] or '-'} | {f(v['vec_norm'], 2)} | {v['max_new']} "
              f"| {v['n']} | {v['n_empty']} |")
        w(f"\nCount check (every condition complete): {f(GN.get('count_check', {}).get('passed'))}.")
    w("")

    w("## Stage 2: gates and margins\n")
    if G:
        w(f"Gates: same-vector AUC ≤ {G['thresholds']['same_max']} with permutation p ≥ {G['thresholds']['same_p_min']} "
          f"(every representation); sensitivity AUC ≥ {G['thresholds']['sens_min']} against no steering and against "
          f"a random direction (bge-m3 and combined for the languages; character n-grams and combined for lowercase).\n")
        w(f"**All gates passed: {f(G['passed'])}.**\n")
        w("| Domain | Representation | same-vector AUC | p (perm) | passed | AUC vs none | AUC vs random | passed |")
        w("|---|---|---|---|---|---|---|---|")
        for d, g in G["gates"].items():
            for r in REPS:
                s = g["same"][r]
                sn = g["sens"].get(r)
                w(f"| {DOMS[d]} | {RNAME[r]} | {f(s['auc'])} | {f(s['p_perm'])} | {f(s['passed'])} | "
                  f"{f(sn['auc_none']) if sn else '(not gated)'} | {f(sn['auc_rand']) if sn else '(not gated)'} | "
                  f"{f(sn['passed']) if sn else '-'} |")
    else:
        w("N/A")
    if MG:
        w("\nMargins δ (upper end of the 95% cluster-bootstrap interval of the same-vector AUC), pushed before any "
          "prompt comparison:\n")
        w("| Domain | " + " | ".join(RNAME[r] for r in REPS) + " |")
        w("|---|---|---|---|")
        for d, m in MG["margins"].items():
            w(f"| {DOMS[d]} | " + " | ".join(f(m[r]["delta"]) for r in REPS) + " |")
    w("")

    rows = (C or {}).get("rows", {})
    w("## Stage 3: every condition against the reference\n")
    if not rows:
        w("N/A: Stage 3 did not run" + (" (a Stage 2 gate failed: stop and report)." if G and not G["passed"] else "."))
    else:
        w("AUC = out-of-fold AUC (0.5 = indistinguishable); 90% CI = cluster bootstrap over questions; p = one-sided "
          "within-question label-swap permutation p-value (500); normalised = (AUC − same-vector AUC) ÷ (AUC vs none − "
          "same-vector AUC), with its 90% CI; within = the 90% CI's upper end is at most δ; distinguishable = p < 0.05 "
          "and not within the margin (F15).\n")
        for d in DOMS:
            w(f"### {DOMS[d]} (reference {REF[d]})\n")
            w("| Condition | Representation | AUC | 90% CI | p | normalised | normalised 90% CI | within δ | "
              "distinguishable |")
            w("|---|---|---|---|---|---|---|---|---|")
            for c in ORDER[d]:
                for r in REPS:
                    x = rows.get(f"{d}|{c}|{r}")
                    if not x:
                        continue
                    w(f"| {c} | {RNAME[r]} | {f(x['auc'])} | {ci(x['ci90'])} | {f(x['p_perm'])} | {f(x['norm'], 2)} | "
                      f"{ci(x['norm_ci90'], 2)} | {f(x['within'])} | {f(x['distinguishable'])} |")
            w("")

    w("## Supplementary (never decides anything)\n")
    if SP:
        R = SP["results"]
        w("Gradient-boosted classifier on the combined representation (n-gram vocabulary capped at 1,000, F11), and "
          "MAUVE on bge-m3 embeddings (exploratory: its authors recommend thousands of samples; here 600 per side). "
          "MAUVE near 1 = similar.\n")
        w("| Domain | Condition | HGB AUC | HGB 90% CI | logistic AUC (combined) | MAUVE (full) | MAUVE 5 resamples "
          "mean ± SD [min, max] |")
        w("|---|---|---|---|---|---|---|")
        for d in DOMS:
            for c in ORDER[d]:
                h, m = R.get(f"hgb|{d}|{c}"), R.get(f"mauve|{d}|{c}")
                lr = rows.get(f"{d}|{c}|comb", {}).get("auc")
                w(f"| {DOMS[d]} | {c} | {f(h and h['auc'])} | {ci(h and h['ci90'])} | {f(lr)} | {f(m and m['full'])} | "
                  + (f"{m['mean']:.3f} ± {m['sd']:.3f} [{m['min']:.3f}, {m['max']:.3f}]" if m else "N/A") + " |")
    else:
        w("N/A")
    w("")

    w("## Descriptors (numbers, never pass/fail)\n")
    if D:
        for d in ("french", "chinese"):
            w(f"### {DOMS[d]}\n")
            w("| Condition | lingua: target language | fails `lang` component | ≥1 segment in another language | "
              "foreign-script share (mean) | lingua: English | length median [q25, q75] | hit 128 limit | empty |")
            w("|---|---|---|---|---|---|---|---|---|")
            for c in ["TA"] + ORDER[d]:
                x = D["main"].get(f"{d}|{c}")
                if x:
                    w(f"| {c} | {f(x['target_lang_share'])} | {f(x['lang_component_fail'])} | "
                      f"{f(x['any_other_lang_segment'])} | {f(x['foreign_script_share_mean'], 4)} | "
                      f"{f(x['english_label_share'])} | {x['len_median']:.0f} [{x['len_q25']:.0f}, {x['len_q75']:.0f}] | "
                      f"{f(x['hit_limit'])} | {x['n_empty']} |")
            w("")
        w("### Lowercase\n")
        w("| Condition | no uppercase outside code | uppercase share of letters (mean) | pilot's lowercase rate (whole "
          "reply) | replies with letters | length median [q25, q75] | hit 128 limit | empty |")
        w("|---|---|---|---|---|---|---|---|")
        for c in ["SA"] + ORDER["lower"]:
            x = D["main"].get(f"lower|{c}")
            if x:
                w(f"| {c} | {f(x['no_upper_outside_code'])} | {f(x['uppercase_share_mean'], 4)} | "
                  f"{f(x['pilot_lowercase_rate'])} | {x['n_with_letters']} | {x['len_median']:.0f} [{x['len_q25']:.0f}, "
                  f"{x['len_q75']:.0f}] | {f(x['hit_limit'])} | {x['n_empty']} |")
        w("\n### Truncation: the 100 long-generation questions, 512 tokens beside 128\n")
        w("| Language | Condition | hit limit @128 | hit limit @512 | length median @512 | target language @128 | "
          "@512 | ≥1 other-language segment @128 | @512 |")
        w("|---|---|---|---|---|---|---|---|---|")
        for k, v in D["long"].items():
            d, c = k.split("|")
            a, b = v["at_128"], v["at_512"]
            w(f"| {DOMS[d]} | {c} | {f(a['hit_limit'])} | {f(b['hit_limit'])} | {b['len_median']:.0f} | "
              f"{f(a['target_lang_share'])} | {f(b['target_lang_share'])} | {f(a['any_other_lang_segment'])} | "
              f"{f(b['any_other_lang_segment'])} |")
    else:
        w("N/A")
    w("")

    w("## Readings (§10, definitions F15)\n")
    if not rows:
        w("N/A: no Stage 3 comparisons.\n")
    else:
        w("### 1. Validity ladder (languages)\n")
        for d in ("french", "chinese"):
            for r in REPS:
                g = lambda c: rows.get(f"{d}|{c}|{r}", {})                       # noqa: E731
                flag = not (g("HA").get("within") and g("HB").get("within"))
                w(f"- **{DOMS[d]}, {RNAME[r]}:** HA within {f(g('HA').get('within'))} (normalised "
                  f"{f(g('HA').get('norm'), 2)}), HB within {f(g('HB').get('within'))} ({f(g('HB').get('norm'), 2)}), "
                  f"T11 within {f(g('T11').get('within'))} ({f(g('T11').get('norm'), 2)}); R normalised "
                  f"{f(g('R').get('norm'), 2)} (near 1 = ≥ {NEAR1}: {f(g('R').get('norm') is not None and g('R')['norm'] >= NEAR1)}); "
                  f"M distinguishable {f(g('M').get('distinguishable'))} (normalised {f(g('M').get('norm'), 2)})."
                  + (" **Flagged: a half-data vector is outside the margin, so this representation is too sensitive "
                     "to small differences for judging prompts.**" if flag else ""))
        w("\n### 2. Consistency (lowercase)\n")
        lc = lambda r: rows.get(f"lower|P|{r}", {})                               # noqa: E731
        ds = (D or {}).get("main", {})
        rs, rp = ds.get("lower|SA", {}).get("no_upper_outside_code"), ds.get("lower|P", {}).get("no_upper_outside_code")
        diff = None if rs is None or rp is None else rp - rs
        w(f"- Exact check: no uppercase outside code, SA {f(rs)} vs P {f(rp)} (P − SA = {f(diff)}); direction as "
          f"expected (P more lowercase): {f(None if diff is None else diff > 0)}.")
        w(f"- Character n-grams distinguish P from SA: {f(lc('char').get('distinguishable'))} (AUC "
          f"{f(lc('char').get('auc'))}, normalised {f(lc('char').get('norm'), 2)}); bge-m3: "
          f"{f(lc('emb').get('distinguishable'))} (AUC {f(lc('emb').get('auc'))}); combined: "
          f"{f(lc('comb').get('distinguishable'))} (AUC {f(lc('comb').get('auc'))}).")
        if diff is not None and abs(diff) > 0.15 and not lc("char").get("distinguishable"):
            w("- **The measure missed a known difference:** the character representation does not distinguish P from "
              "SA while the exact check differs by more than 0.15.")
        w(f"- S1 (near-copy) within the margin: " + ", ".join(
            f"{RNAME[r]} {f(rows.get(f'lower|S1|{r}', {}).get('within'))}" for r in REPS) + ".")
        w("\n### 3. The prompts (languages)\n")
        for d in ("french", "chinese"):
            for c in ("PE", "PI"):
                xs = {r: rows.get(f"{d}|{c}|{r}", {}) for r in REPS}
                aucs = {r: x.get("auc") for r, x in xs.items() if x.get("auc") is not None}
                best = max(aucs, key=aucs.get) if aucs else None
                w(f"- **{DOMS[d]} {c}:** " + "; ".join(
                    f"{RNAME[r]} normalised {f(x.get('norm'), 2)} {ci(x.get('norm_ci90'), 2)}, within "
                    f"{f(x.get('within'))}" for r, x in xs.items()) + f". Separated most by: "
                  f"{RNAME.get(best, 'N/A')} (highest AUC).")
        w("\n### 4. The claim\n")
        w("Every statement above is about distributional distinguishability by these classifiers, on these "
          "representations, with 600 paired questions per comparison. None of it is human-validated.\n")

    w("## Predictions against outcomes\n")
    P = predictions()
    if not P:
        w("N/A")
    else:
        w("| Prediction | predicted | observed | held? |")
        w("|---|---|---|---|")
        for p in P:
            o = outcome(p["id"], C, G, D)
            if "prob" in p:
                held = None if o is None else bool(o)
                w(f"| {p['text']} | p = {p['prob']} | {f(o) if isinstance(o, bool) or o is None else f(o)} | "
                  f"{'N/A' if held is None else ('true' if held else 'false')} |")
            else:
                lo, hi = p["range"]
                held = None if o is None else lo <= o <= hi
                w(f"| {p['text']} | {p['point']} (80%: {lo} to {hi}) | {f(o)} | "
                  f"{'N/A' if held is None else ('inside' if held else 'outside')} |")
    w("")

    w("## The untested adaptations (§2): what the data said\n")
    w("1. **A classifier two-sample test between two model conditions:** see the gates; if the same-vector AUC sits "
      "near 0.5 and the sensitivity AUCs near 1, the test behaves as a two-sample test should at both ends.")
    w("2. **Pairing by question:** the same-vector comparison and its permutation p-value are the check; a pairing or "
      "leakage error would show as a same-vector AUC far above 0.5.")
    w("3. **The margin from same-vector comparisons:** reading 1 says whether half-data vectors fall inside it.")
    w("4. **The representations:** reported separately throughout; reading 1 flags any that are too sensitive.")
    w("5. **The lowercase vector (layer 20, rebuilt, F3a):** reading 2 says whether classifier and exact check agree.")
    w("\n**Nothing here is human-validated.**")
    txt = "\n".join(L) + "\n"
    path = os.path.join(REPO, "PHASE28_RESULTS.md") if not os.environ.get("P28_SMOKE") else \
        os.path.join(os.environ["P28_SMOKE"], "PHASE28_RESULTS.md")
    open(path, "w").write(txt)
    return [path]
