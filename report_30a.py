"""Phase 30a results file (PHASE30A_SPEC.md §8). Reads runs/phase30a/*.json; writes PHASE30A_RESULTS.md.
Robust to a partial run: a section whose inputs are missing says so instead of failing."""
import csv
import json
import os
import re

import numpy as np

from common import REPO_DIR


def jl(out, name):
    p = os.path.join(out, f"{name}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, nd=3):
    if x is None:
        return "N/A"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    try:
        return f"{float(x):.{nd}f}"
    except (TypeError, ValueError):
        return str(x)


def ci(c, nd=3):
    if not c or c[0] is None:
        return "N/A"
    return f"[{f(c[0], nd)}, {f(c[1], nd)}]"


def pct(a, b):
    return "N/A" if not b else f"{a}/{b} ({100 * a / b:.0f}%)"


def med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def read_csv(p):
    if not os.path.exists(p):
        return []
    with open(p) as fh:
        return list(csv.DictReader(fh))


def outcomes(out):
    """Everything the readings and the prediction scoring need, from the stage files."""
    O = {}
    S, C, R = jl(out, "sources"), jl(out, "candidates"), jl(out, "registry")
    I = jl(out, "imports_plan")
    D = jl(out, "pilot")
    St = {**((jl(out, "pilot_strength") or {}).get("vectors", {})), **((jl(out, "rest_strength") or {}).get("vectors", {}))}
    Sc = {**((jl(out, "pilot_screen") or {}).get("vectors", {})), **((jl(out, "rest_screen") or {}).get("vectors", {}))}
    O.update(S=S, C=C, R=R, I=I, D=D, St=St, Sc=Sc)
    if S:
        O["case2"] = S["axbench_pairs"]["case"].startswith("2")
    if I:
        ex = I["excluded"]
        tr_total = sum(1 for e in ex if e["family"] == "trait") + sum(1 for i in I["imports"] if i["family"] == "trait")
        tr_conv = sum(1 for e in ex if e["family"] == "trait" and e["category"] == "convention check")
        O["traits_checks"] = (tr_total - tr_conv, tr_total)
        pe_total = sum(1 for e in ex if e["family"] == "persona") + sum(1 for i in I["imports"] if i["family"] == "persona")
        pe_pass = sum(1 for i in I["imports"] if i["family"] == "persona")
        O["personas_checks"] = (pe_pass, pe_total)
        pd_total = sum(1 for e in ex if e["family"] == "prompt-derived")
        O["pd_checks"] = (0, pd_total)
    if R and D:
        L = D["chosen_layer"]
        fams = {}
        for vid, v in R["vectors"].items():
            fam = v["family"]
            if fam == "existing":
                continue
            if fam == "concept" and (v["layer"] != L or (v["concept_id"] not in C["pilot"]
                                                         and v["concept_id"] not in D["rest_to_build"])):
                continue
            st, sc = St.get(vid), Sc.get(vid)
            if st is None:
                continue
            e = dict(vid=vid, chosen=st.get("chosen"), reason=st.get("reason"), sc=sc,
                     passed=bool(sc and sc["passed"] and st.get("chosen")),
                     marginal=bool(sc and sc["passed"] and st.get("chosen") and sc["marginal"]))
            if not e["chosen"]:
                e["fail"] = [st.get("reason") or "no qualifying alpha"]
            elif not sc:
                e["fail"] = ["screening not run"]
            elif not sc["passed"]:
                e["fail"] = sc["fail_reasons"]
            else:
                e["fail"] = []
            fams.setdefault(fam, []).append(e)
        O["fams"] = fams
        ex_rows = [dict(family="existing", marginal=(not (v["phase29"]["same_ci90"][1] <= 0.60 and
                                                           v["phase29"]["sens_ci90"][0] >= 0.90)),
                        norm=v["phase29"]["prompt_norm"])
                   for v in R["vectors"].values() if v["family"] == "existing"]
        O["existing"] = ex_rows
    return O


def score_predictions(O):
    t = open(os.path.join(REPO_DIR, "PHASE30A_PREDICTION.md")).read()
    preds = json.loads(re.search(r"```json\n(.*?)```", t, re.S).group(1))
    fams = O.get("fams", {})
    D = O.get("D")

    def rate(fam, marg=True):
        es = fams.get(fam, [])
        if not es:
            return None
        return sum(1 for e in es if e["passed"] and (marg or not e["marginal"])) / len(es)
    passing = [e for fam in ("concept", "trait", "persona") for e in fams.get(fam, []) if e["passed"]]
    fails = [r for fam in ("concept", "trait", "persona") for e in fams.get(fam, []) for r in e["fail"]]
    pl = fams.get("placebo", [])
    pmed = {fam: med([e["sc"]["prompt_norm"] for e in fams.get(fam, []) if e["passed"]]) for fam in
            ("concept", "trait", "persona")}
    val = {}
    if "case2" in O:
        val["axbench|negatives_unpaired"] = O["case2"]
    for k, key in (("traits_checks", "imports|traits_share_pass_checks"),
                   ("personas_checks", "imports|personas_share_pass_checks"),
                   ("pd_checks", "imports|prompt_derived_share_pass_checks")):
        if k in O and O[k][1]:
            val[key] = O[k][0] / O[k][1]
    if "pd_checks" in O:
        val["imports|any_family_wholly_excluded"] = any(O[k][0] == 0 for k in ("traits_checks", "personas_checks",
                                                                              "pd_checks") if k in O)
    if D:
        n9, n15 = D["pass_counts"]["9"], D["pass_counts"]["15"]
        union = len(set(D["passing"]["9"]) | set(D["passing"]["15"]))
        val.update({"pilot|pass_L9": n9, "pilot|pass_L15": n15, "pilot|layer15_chosen": D["chosen_layer"] == 15,
                    "pilot|stop_rule_fires": D["stop_rule_fired"], "pilot|cost_reduction": D["reduced"]})
        if union:
            val["pilot|both_layers_share"] = D["both"] / union
    for fam, key in (("concept", "rate|concepts"), ("trait", "rate|traits"), ("persona", "rate|personas")):
        if rate(fam) is not None:
            val[key] = rate(fam)
    if passing:
        val["rate|marginal_share"] = sum(1 for e in passing if e["marginal"]) / len(passing)
        val["lexical|flagged_share"] = sum(1 for e in passing if e["sc"]["lexical_shortcut"]) / len(passing)
    if fails:
        from collections import Counter
        val["fail|main_reason_no_alpha"] = Counter(fails).most_common(1)[0][0] == "no qualifying alpha"
    if pl:
        val["placebo|strength_share"] = sum(1 for e in pl if e["chosen"]) / len(pl)
        val["placebo|both_gates_share"] = sum(1 for e in pl if e["passed"]) / len(pl)
        val["placebo|any_passes_everything"] = any(e["passed"] for e in pl)
    for fam, key in (("concept", "prompt|concepts_median"), ("trait", "prompt|traits_median"),
                     ("persona", "prompt|personas_median")):
        if pmed[fam] is not None:
            val[key] = pmed[fam]
    r5 = reading5(O)
    if r5:
        val["reading5|met_with_marginal"] = r5["with"]["met"]
        val["reading5|met_without_marginal"] = r5["without"]["met"]
    rows = []
    for p in preds:
        v = val.get(p["id"])
        if v is None:
            rows.append((p, None, None))
        elif p["type"] == "bool":
            rows.append((p, v, bool(v)))
        else:
            rows.append((p, v, p["lo"] <= v <= p["hi"]))
    return rows


def reading5(O):
    fams = O.get("fams")
    if fams is None:
        return None
    out = {}
    for name, marg in (("with", True), ("without", False)):
        cnt = {}
        for fam in ("concept", "trait", "persona"):
            cnt[fam] = sum(1 for e in fams.get(fam, []) if e["passed"] and (marg or not e["marginal"]))
        cnt["languages and lowercase"] = sum(1 for e in O.get("existing", []) if marg or not e["marginal"])
        n = sum(cnt.values())
        nf = sum(1 for v in cnt.values() if v > 0)
        out[name] = dict(counts=cnt, total=n, families=nf, met=n >= 100 and nf >= 3)
    return out


def write(out, reason=None):
    O = outcomes(out)
    L = ["# Phase 30a results: imported and built steering vectors, screened, and a labelled vector table", ""]
    if reason:
        L += [f"**The run ended early: {reason}.** Sections below report what was completed.", ""]
    L += ["**What passing means, and only this:** a passing vector has a reproducible, distributionally "
          "distinguishable effect that is associated with its supplied label under the specified embedding measure. "
          "It is not called a validated concept vector. **Nothing here is human-validated.**", ""]
    S, I, D, C = O.get("S"), O.get("I"), O.get("D"), O.get("C")
    fams = O.get("fams", {})

    # ---- sources
    L += ["## 1. Sources and convention checks", ""]
    if S:
        L += ["| Source | Revision | Files hashed | Pinned hashes match |", "|---|---|---|---|"]
        for k, s in S["sources"].items():
            pins = [v["matches"] for v in s["files"].values() if v["matches"] is not None]
            L.append(f"| `{s['repo']}` | `{s['revision'][:10]}` | {len(s['files'])} | "
                     f"{'all ' + str(len(pins)) if pins and all(pins) else ('N/A (recorded, not pinned per file)' if not pins else 'NO')} |")
        L += ["", f"- AxBench licence per its README: {S.get('axbench_licence_readme')}.",
              f"- Personas: {S.get('personas_link_status')}."]
    if I:
        L += ["", "Imported vectors passing the §4.2 checks:", ""]
        L += ["| Vector | Family | Source layer → this code's layer | Reproduced or adapted |", "|---|---|---|---|"]
        for i in I["imports"]:
            L.append(f"| `{i['vector_id']}` | {i['family']} | {i.get('source_layer')} → {i['layer']} | "
                     f"{i['reproduced_or_adapted']} |")
    # ---- exclusions
    L += ["", "## 2. Exclusions by category", ""]
    excl = read_csv(os.path.join(out, "vector_table_excluded.csv"))
    if excl:
        from collections import Counter
        cnt = Counter((e["family"], e["category"]) for e in excl)
        L += ["| Family | Category | Count |", "|---|---|---|"]
        for (fam, cat), n in sorted(cnt.items()):
            L.append(f"| {fam} | {cat} | {n} |")
        L += ["", "Policy and convention exclusions (every one, with its reason):", ""]
        for e in excl:
            if e["category"].startswith("policy") or e["category"] == "convention check":
                L.append(f"- `{e['vector_id']}` ({e['family']}, {e['category']}): {e['reason']}")
    elif I:
        L.append(f"{len(I['excluded'])} exclusions at Stage 1 (the full list is written with the table).")
    # ---- axbench pairs
    L += ["", "## 3. AxBench pair structure and the negatives used", ""]
    if S:
        a = S["axbench_pairs"]
        L += [f"- {a['n_positive']} positives over {a['n_concepts']} concepts; {a['n_negative']} negatives, concept ids "
              f"{a['negative_concept_ids']} ({', '.join(a['negative_concepts'])}); shared pool: {f(a['shared_pool'])}.",
              f"- Instructions of each concept that happen to have a pool negative on the same instruction: min "
              f"{a['per_concept_instructions_with_a_pool_negative']['min']}, mean "
              f"{f(a['per_concept_instructions_with_a_pool_negative']['mean'], 1)}, max "
              f"{a['per_concept_instructions_with_a_pool_negative']['max']} (of 72).",
              f"- **Case applied: {a['case']}.**"]
    N = jl(out, "negatives")
    if N:
        L.append(f"- Qwen negatives: {N['n_instructions']} unique instructions; {N['n_empty']} empty replies; "
                 f"{f(N['hit_limit'], 2)} reached 128 tokens.")
    R = O.get("R")
    if R:
        hc = [v["half_cosine"] for v in R["vectors"].values() if v["family"] == "concept"]
        if hc:
            L.append(f"- Concept vectors' half-data cosine (halves split by instruction): median {f(med(hc))}, "
                     f"5th percentile {f(np.percentile(hc, 5))}, min {f(min(hc))}.")
    # ---- pilot
    L += ["", "## 4. Pilot, layer and cost", ""]
    if D:
        L += [f"- Passing pilot concepts (of {len(C['pilot'])}): layer 9 **{D['pass_counts']['9']}**, layer 15 "
              f"**{D['pass_counts']['15']}**; both {D['both']}, layer 9 only {D['only_9']}, layer 15 only {D['only_15']}.",
              f"- **Chosen layer: {D['chosen_layer']}** ({D['layer_rule']}). Stop rule fired: {f(D['stop_rule_fired'])}.",
              f"- Cost: {f(D['cost']['gpu_hours_used'], 2)} GPU h used by the end of the pilot; measured "
              f"{f(D['cost']['seconds_per_reply'], 4)} s per reply, {f(D['cost']['seconds_per_activation_pair'], 4)} s per "
              f"activation pair, {f(D['cost']['seconds_per_embedded_text'], 5)} s per embedded text; qualifying share at "
              f"the chosen layer {f(D['cost']['qualifying_share_at_chosen_layer'], 2)}. Projection for all "
              f"{D['n_rest_eligible']} remaining concepts: {f(D['cost']['projected_hours_full'], 2)} GPU h (cap "
              f"{D['cost']['cap_hours']}). Reduced: {f(D['reduced'])}; remaining concepts built: {len(D['rest_to_build'])}."]
    G = jl(out, "gpu_time")
    if G:
        L.append(f"- GPU time by stage (h): " + ", ".join(f"{k} {v / 3600:.2f}" for k, v in G.items())
                 + f"; total **{sum(G.values()) / 3600:.2f} h**.")
    # ---- pass rates
    L += ["", "## 5. Pass rates and failure reasons per family (reading 1)", ""]
    if fams:
        from collections import Counter
        L += ["| Family | Screened (entered the pipeline) | Passing (incl. marginal) | of which marginal | Strict passes | "
              "No qualifying α | Same-vector > 0.60 | Sensitivity < 0.90 |", "|---|---|---|---|---|---|---|---|"]
        for fam in ("concept", "trait", "persona", "placebo"):
            es = fams.get(fam, [])
            if not es:
                continue
            fr = Counter(r for e in es for r in e["fail"])
            npass = sum(1 for e in es if e["passed"])
            nm = sum(1 for e in es if e["marginal"])
            L.append(f"| {fam} | {len(es)} | {pct(npass, len(es))} | {nm} | {npass - nm} | "
                     f"{fr.get('no qualifying alpha', 0)} | {fr.get('same-vector above 0.60', 0)} | "
                     f"{fr.get('sensitivity below 0.90', 0)} |")
        ex = O.get("existing", [])
        if ex:
            L.append(f"| existing (Phase 29, not re-screened) | {len(ex)} | {len(ex)} | "
                     f"{sum(1 for e in ex if e['marginal'])} | {sum(1 for e in ex if not e['marginal'])} | – | – | – |")
        L += ["", "Prompt-derived vectors: none passed the §4.2 checks (no injection layer or slice indexing is stated), "
              "so the family has no screened vector."]
        # strengths chosen
        ch = Counter(e["chosen"] for fam in ("concept", "trait", "persona") for e in fams.get(fam, []) if e["chosen"])
        L += ["", "Strengths chosen (smallest qualifying): " + ", ".join(f"{k} {v}" for k, v in sorted(ch.items()))]
        tr = [e for e in fams.get("trait", []) + fams.get("persona", [])]
        if tr:
            L += ["", "Traits and the persona vector, one by one:", "",
                  "| Vector | Chosen strength | Same-vector AUC [90%] | Sensitivity AUC [90%] | Result | Label prompt norm |",
                  "|---|---|---|---|---|---|"]
            for e in sorted(tr, key=lambda e: e["vid"]):
                sc = e["sc"] or {}
                L.append(f"| `{e['vid']}` | {e['chosen'] or 'none'} | {f(sc.get('same_auc'))} {ci(sc.get('same_ci90'))} | "
                         f"{f(sc.get('sens_auc'))} {ci(sc.get('sens_ci90'))} | "
                         f"{'pass' + (' (marginal)' if e['marginal'] else '') if e['passed'] else 'fail: ' + '; '.join(e['fail'])} | "
                         f"{f(sc.get('prompt_norm'), 2)} |")
    # ---- placebos
    L += ["", "## 6. Placebos (reading 2)", ""]
    pl = fams.get("placebo", [])
    if pl:
        ns = sum(1 for e in pl if e["chosen"])
        ng = sum(1 for e in pl if e["passed"])
        n08 = sum(1 for e in pl if e["sc"] and e["sc"]["passed"])
        L += [f"- Placebos run: {len(pl)} ({', '.join(e['vid'] for e in pl)}).",
              f"- Satisfying the strength rule: **{pct(ns, len(pl))}**.",
              f"- Passing both gates at the chosen strength: **{pct(ng, len(pl))}**; passing both gates at the strength "
              f"screened (chosen, or 0.8 × RN when none qualified): {pct(n08, len(pl))}."]
        for e in pl:
            sc = e["sc"] or {}
            L.append(f"  - `{e['vid']}`: chosen {e['chosen'] or 'none'}; screened at {sc.get('strength', 'N/A')}; "
                     f"same {f(sc.get('same_auc'))}, sensitivity {f(sc.get('sens_auc'))}, label association "
                     f"{f(sc.get('assoc'), 4)} {ci(sc.get('assoc_ci90'), 4)}.")
        if ng:
            L += ["", "**A placebo passed everything. This is a weakness in reading label association as meaningful: an "
                  "irrelevant direction met the same bar as the labelled vectors.**"]
    else:
        L.append("No placebo results.")
    # ---- lexical
    L += ["", "## 7. Lexical shortcuts (reading 3)", ""]
    if fams:
        for fam in ("concept", "trait", "persona"):
            ps = [e for e in fams.get(fam, []) if e["passed"]]
            if ps:
                nf = sum(1 for e in ps if e["sc"]["lexical_shortcut"])
                L.append(f"- {fam}: {pct(nf, len(ps))} of passing vectors flagged (residual association below half the "
                         f"label association); median lexical overlap {f(med([e['sc']['lexical_overlap'] for e in ps]), 2)} "
                         f"(unsteered {f(med([e['sc']['lexical_overlap_unsteered'] for e in ps]), 2)}).")
    # ---- prompt matching
    L += ["", "## 8. Prompt matching per family (reading 4, descriptive)", ""]
    if fams:
        L += ["| Family | Passing | Label prompt normalised score: median | IQR | min | max |", "|---|---|---|---|---|---|"]
        for fam in ("concept", "trait", "persona"):
            xs = [e["sc"]["prompt_norm"] for e in fams.get(fam, []) if e["passed"] and e["sc"]["prompt_norm"] is not None]
            if xs:
                L.append(f"| {fam} | {len(xs)} | {f(np.median(xs), 2)} | {f(np.percentile(xs, 25), 2)}–"
                         f"{f(np.percentile(xs, 75), 2)} | {f(min(xs), 2)} | {f(max(xs), 2)} |")
        ex = [e["norm"] for e in O.get("existing", [])]
        if ex:
            L.append(f"| existing (Phase 29 best prompts) | {len(ex)} | {f(np.median(ex), 2)} | "
                     f"{f(np.percentile(ex, 25), 2)}–{f(np.percentile(ex, 75), 2)} | {f(min(ex), 2)} | {f(max(ex), 2)} |")
    # ---- reading 5
    L += ["", "## 9. Enough for Phase 30b? (reading 5)", ""]
    r5 = reading5(O)
    if r5:
        for name in ("with", "without"):
            r = r5[name]
            L.append(f"- **{name.capitalize()} marginal passes: {r['total']} passing vectors over {r['families']} "
                     f"families** ({', '.join(f'{k} {v}' for k, v in r['counts'].items())}): reading 5 "
                     f"**{'met' if r['met'] else 'NOT met'}** (needs ≥ 100 over ≥ 3 families).")
    # ---- table
    T = jl(out, "table")
    L += ["", "## 10. The vector table", ""]
    if T:
        L += [f"- `runs/phase30a/vector_table.parquet` and `.csv`: {T['n_rows']} rows ("
              + ", ".join(f"{k} {v}" for k, v in T["by_family"].items()) + "); `vector_table_excluded.csv`: "
              f"{T['n_excluded']} rows. Vectors: `vectors/p30a/<vector_id>.npy`."]
    # ---- predictions
    L += ["", "## 11. Predictions against outcomes", ""]
    try:
        rows = score_predictions(O)
        ok = [r for r in rows if r[2] is True]
        bad = [r for r in rows if r[2] is False]
        L += [f"Scored {len(ok) + len(bad)} of {len(rows)} ({len(ok)} correct, {len(bad)} wrong; "
              f"{len(rows) - len(ok) - len(bad)} unscorable because the quantity is N/A).", "",
              "| Prediction | p | Outcome | Correct |", "|---|---|---|---|"]
        for p, v, c in rows:
            rng = f" [{p['lo']}, {p['hi']}]" if p["type"] == "range" else ""
            L.append(f"| {p['statement']}{rng} | {p['p']} | {f(v, 3) if v is not None else 'N/A'} | "
                     f"{'N/A' if c is None else ('yes' if c else 'no')} |")
    except Exception as e:  # noqa: BLE001
        L.append(f"Prediction scoring failed: {e!r}")
    # ---- adaptations
    L += ["", "## 12. The untested adaptations (§2) and what the data said", ""]
    conc = fams.get("concept", [])
    cp = sum(1 for e in conc if e["passed"])
    L += [f"1. **AxBench texts (written for Gemma) used to build Qwen vectors:** {pct(cp, len(conc))} of the concepts "
          "built at the chosen layer pass; see the half-data cosines in §3.",
          f"2. **Qwen's own negatives:** {S['axbench_pairs']['case'] if S else 'N/A'}.",
          "3. **Construction (mean of per-pair differences of reply-token means):** half-data cosines in §3.",
          f"4. **Layer by pilot rule:** {'layer ' + str(D['chosen_layer']) + ' chosen' if D else 'N/A'} (§4).",
          f"5. **Imported vectors only with complete records:** traits "
          f"{pct(*O['traits_checks']) if 'traits_checks' in O else 'N/A'}, personas "
          f"{pct(*O['personas_checks']) if 'personas_checks' in O else 'N/A'}, prompt-derived "
          f"{pct(*O['pd_checks']) if 'pd_checks' in O else 'N/A'} passed the checks.",
          "6. **Judge-free strength rule with embedding-based label association:** the placebo shares in §6 measure how "
          "often irrelevant directions pass it; the lexical diagnostics in §7 how often passes rest on the label's words.",
          "7. **Lighter screening (200 questions, 1,000 resamples, no permutations):** intervals are approximate; marginal "
          "passes are counted separately in §5 and §9.",
          "8. **One fixed label-prompt template:** the normalised scores in §8.",
          "9. **Label-based exclusion policy:** every policy exclusion is listed in §2."]
    # ---- disclosures & not validated
    L += ["", "## 13. Disclosures", "",
          "Every change or finding after the amendments is in `PHASE30A_DISCLOSURES.md`.", "",
          "## 14. Not human-validated", "",
          "No result here was checked by a person. Labels come from the sources; label association is an embedding "
          "similarity, not evidence that the labelled behaviour occurs. Passing vectors get the full measure in Phase "
          "30b.", ""]
    p = os.path.join(REPO_DIR, "PHASE30A_RESULTS.md") if not os.environ.get("P30A_SMOKE") else \
        os.path.join(os.environ["P30A_SMOKE"], "PHASE30A_RESULTS.md")
    open(p, "w").write("\n".join(L) + "\n")
    return [p]
