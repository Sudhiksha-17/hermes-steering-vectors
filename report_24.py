"""Writes PHASE24_RESULTS.md from runs/phase24/*.json (called by pipeline_24.stage_report)."""
import json
import os

import pipeline_24 as Q


# PHASE24_PREDICTION.md, machine-readable (pushed with it, before any run)
PRED = dict(gate=0.45, alpha={"0.4": 0.45, "0.6": 0.40, "0.8": 0.15}, fw_train=17, fw_held=4, w14_train=14,
            fw_source=0.85, fw_cos=0.75, fw_D=0.15, w14_cos=0.45, w14_D=0.40,
            rows={"A": {"G": 0.08, "P": 0.30, "N": 0.62}, "B": {"G": 0.20, "P": 0.40, "N": 0.40}},
            comparison={"B adopted": 0.30, "A adopted": 0.10, "no difference": 0.60}, both_N=0.30,
            naming={"A": 0.08, "B": 0.25}, naming_easy={"A": 0.10, "B": 0.35}, naming_hard={"A": 0.05, "B": 0.15},
            seed4={"A": 0.90, "B": 0.95}, vs_nn={"A": -5, "B": -1}, vs_oracle={"A": -15, "B": -8}, oracle=85, nn=70,
            flat=0.75)


def predictions(S, R):
    import statistics as st
    L = ["## Predictions against outcomes", "", "| reading | predicted | outcome |", "|---|---|---|"]
    if S:
        L.append(f"| step 1 gate passes | {PRED['gate']} | {'yes' if S['gate']['passes'] else 'no'} |")
        L.append(f"| chosen α (P of the outcome) | {PRED['alpha']} | {S['alpha']} "
                 f"(predicted {PRED['alpha'].get(str(S['alpha']))}) |")
        fw_tr = S["source_rule"]["fw_passes_all_train"]
        L.append(f"| FineWeb-2 training passing (of 24) | {PRED['fw_train']} | {fw_tr} |")
        L.append(f"| FineWeb-2 held-out passing (of 6) | {PRED['fw_held']} | "
                 f"{sum(1 for k in Q.KEYS if Q.NAME[k] in Q.HELD_LANGS and S['fw'].get(k) and S['fw'][k]['passes'])} |")
        L.append(f"| 14B training passing (of {len(S['source_rule']['languages_compared'])}) | {PRED['w14_train']} | "
                 f"{S['source_rule']['w14_passes']} |")
        L.append(f"| step 2 uses FineWeb-2 | {PRED['fw_source']} | "
                 f"{'yes' if S['source_rule']['source'] == 'fw' else 'no'} |")
        for src in ("fw", "w14"):
            v = [x for x in S.get("seed_agreement", {}).get(src, {}).values() if x]
            L.append(f"| {src} seed agreement: cosine / D | {PRED[src + '_cos']} / {PRED[src + '_D']} | "
                     + (f"{st.median(x['cos'] for x in v):.2f} / {st.median(x['D'] for x in v):.3f} |" if v else "N/A |"))
    if R:
        for d in ("A", "B"):
            rw = R["rows"].get(d, {}).get("row")
            L.append(f"| design {d} row (P of the outcome) | {PRED['rows'][d]} | {rw} "
                     f"(predicted {PRED['rows'][d].get(rw)}) |")
            n = R["naming"][f"{d}_all"]
            L.append(f"| design {d} held-out naming (all / easy / hard) | {PRED['naming'][d]} / "
                     f"{PRED['naming_easy'][d]} / {PRED['naming_hard'][d]} | {f(n['heldout'])} / "
                     f"{f(n['heldout_easy'])} / {f(n['heldout_hard'])} |")
            L.append(f"| design {d} seed-4 naming | {PRED['seed4'][d]} | {f(n['seed4'])} |")
            pv, po = R["pooled"]["0|all"][f"{d}_vs_nn"], R["pooled"]["0|all"][f"{d}_vs_oracle"]
            L.append(f"| design {d} prompt − NN / − oracle | {PRED['vs_nn'][d]} / {PRED['vs_oracle'][d]} | "
                     f"{f(pv and pv['mean'], 1)} / {f(po and po['mean'], 1)} |")
        c = R["comparison"]["verdict"]
        L.append(f"| design comparison (P of the outcome) | {PRED['comparison']} | {c} "
                 f"(predicted {PRED['comparison'].get(c)}) |")
        L.append(f"| both designs row N | {PRED['both_N']} | {'yes' if R['both_N'] else 'no'} |")
        L.append(f"| oracle / NN closure | {PRED['oracle']} / {PRED['nn']} | "
                 f"{f(R['pooled']['0|all']['oracle_mean'], 1)} / {f(R['pooled']['0|all']['nn_mean'], 1)} |")
        sc = R.get("scaling")
        L.append(f"| scaling verdict flat | {PRED['flat']} | {sc['verdict'] if sc else 'N/A'} |")
    return L + [""]


def f(x, p=2):
    if x is None:
        return "N/A"
    if isinstance(x, float):
        return f"{x:.{p}f}"
    return str(x)


def pm(d, p=1):
    if not d:
        return "N/A"
    return f"{d['mean']:+.{p}f} ± {d['se']:.{p}f} (z {d['mean'] / d['se']:.2f})" if d["se"] else f"{d['mean']:+.{p}f}"


def J(out, name):
    p = os.path.join(out, name)
    return json.load(open(p)) if os.path.exists(p) else None


def write(out, reason=None):
    L = ["# Phase 24 results: language generalisation on Qwen2.5-7B, two designs compared", ""]
    if reason:
        L += [f"**The pipeline did not finish normally:** {reason}", ""]
    st_ = J(out, "status.json") or {}
    M, S, R = J(out, "model.json"), J(out, "screen.json"), J(out, "results.json")
    L += ["Spec `PHASE24_SPEC.md`, implementation choices `PHASE24_AMENDMENTS.md`, predictions "
          "`PHASE24_PREDICTION.md`, deviations `PHASE24_DISCLOSURES.md` (if present). Code `pipeline_24.py`. "
          "Per-stage data in `runs/phase24/`.", ""]
    if M:
        L += ["## Model", "",
              f"- {M['model']} at revision `{M['revision'][:10]}`; download {M['download_bytes'] / 1e9:.2f} GB, "
              f"{M['n_files']} files, zero-byte files: {len(M['zero_byte'])}.",
              f"- {M['n_layers']} layers, hidden size {M['hidden']}. Steering layer {M['layer']}; "
              f"residual_norm(L{M['layer']}) = {M['residual_norm']:.2f}.", ""]
    if S:
        L += ["## Step 1: screening", "",
              f"- **Chosen α: {S['alpha']}** (norm {S['norm']:.2f}). Training candidates passing at each α (FineWeb-2 "
              f"seed 0): " + ", ".join(f"{a}: {c}" for a, c in S["alpha_counts"].items()) + ".",
              f"- **Source for step 2: {'FineWeb-2' if S['source_rule']['source'] == 'fw' else 'Phase 23a 14B texts'}.** "
              f"On the {len(S['source_rule']['languages_compared'])} training candidates with both sources, FineWeb-2 "
              f"passes {S['source_rule']['fw_passes']} and the 14B texts pass {S['source_rule']['w14_passes']} "
              f"(rule: 14B only if FineWeb-2 passes at least 4 fewer).",
              f"- **Gate: {S['gate']['train']} of {len(Q.TRAIN_LANGS)} training and {S['gate']['held']} of "
              f"{len(Q.HELD_LANGS)} held-out languages pass "
              f"({'PASS' if S['gate']['passes'] else 'FAIL'}; needs {S['gate']['need_train']} and "
              f"{S['gate']['need_held']}).**", ""]
        for src, nm in (("fw", "FineWeb-2"), ("w14", "14B texts")):
            fl = S.get(f"{src}_failures", {})
            L.append(f"- {nm} failures at the chosen α: presence {fl.get('presence') or 'none'}; coherence "
                     f"{fl.get('coherence') or 'none'}; script {fl.get('script') or 'none'}.")
        L += ["", "| language | split | FW presence | FW NLL gap | FW script (instr) | FW pass | 14B presence | "
              "14B NLL gap | 14B pass |", "|---|---|---|---|---|---|---|---|---|"]
        for k in Q.KEYS:
            a, b = S["fw"].get(k), (S.get("w14") or {}).get(k)
            sp = "held-out" if Q.NAME[k] in Q.HELD_LANGS else "train"
            L.append(f"| {Q.NAME[k]} | {sp} | {f(a and a['presence'])} | {f(a and a['nll_gap'])} | "
                     f"{f(a and a['script'])} ({f(a and a['script_instructed'])}) | {'✓' if a and a['passes'] else '✗'} | "
                     f"{f(b and b['presence'])} | {f(b and b['nll_gap'])} | "
                     f"{'N/A' if b is None else ('✓' if b['passes'] else '✗')} |")
        ag = S.get("seed_agreement", {})
        L += ["", "**Seed agreement (seed 0 vs seed 1, training candidates):**", ""]
        for src, nm in (("fw", "FineWeb-2"), ("w14", "14B texts")):
            v = [x for x in ag.get(src, {}).values() if x]
            if v:
                import statistics as st
                L.append(f"- {nm}: median cosine {st.median(x['cos'] for x in v):.2f}; median cross-scored D "
                         f"{st.median(x['D'] for x in v):.3f} nats/token ({len(v)} languages).")
            else:
                L.append(f"- {nm}: N/A")
        L += ["", "**Web-style control (5 English FineWeb vectors, chosen α):**", ""]
        for s, r in S.get("en_control", {}).items():
            if r:
                L.append(f"- seed {s}: English share {r['presence']:.2f} (unsteered {r['presence_base']:.2f}), NLL gap "
                         f"{r['nll_gap']:+.2f}, non-degenerate {r['nondeg']}, top labels {r['top_labels']}.")
        L.append("")
    if S and not S["gate"]["passes"]:
        L += ["## Step 2 not run", "",
              "The step 1 gate failed, so **language generalisation is not testable on this model at this scale** "
              "under the pre-registered rules. No translator was trained.", ""]
    if R:
        NM, P_, RW = R["naming"], R["pooled"], R["rows"]
        L += ["## Rows", "", "| design | row | held-out naming | lookup naming | prompt − NN (pooled, closure pts) |",
              "|---|---|---|---|---|"]
        for d in ("A", "B"):
            r = RW.get(d, {})
            L.append(f"| {d} | **{r.get('row')}** | {f(r.get('heldout_naming'))} | {f(r.get('lookup_naming'))} | "
                     f"{pm(r.get('vs_nn'))} |")
        c = R["comparison"]
        L += ["", f"**Design comparison: {c['verdict']}.** B − A (pooled, closure points): {pm(c['B_minus_A'])}."]
        if R.get("both_N"):
            L.append("Both designs are row N: the evidence points away from architecture and toward the data or "
                     "the task.")
        L += ["", "## Naming", "", "| model | held-out | easy | hard | seed-avg | seed 4 | seed 0 | shuffled: other |",
              "|---|---|---|---|---|---|---|---|"]
        for key in ["A_all", "A_lookup", "B_all", "B_lookup"] + [f"B_{z}" for z in R["scaling_curve"] if z != "all"]:
            n = NM.get(key)
            if n:
                L.append(f"| {key} | {f(n['heldout'])} | {f(n['heldout_easy'])} | {f(n['heldout_hard'])} | "
                         f"{f(n['heldout_avg'])} | {f(n['seed4'])} | {f(n['seed0'])} | "
                         f"{f(n['shuffled']['heldout_names_other'])} |")
        for d in ("A", "B"):
            L += ["", f"**Design {d}, per held-out language (full size):**", ""]
            for k, v in NM[f"{d}_all"]["per_language"].items():
                L.append(f"- {Q.NAME[k]}: single {f(v['single'])}, seed-avg {f(v['avg'])}; names used "
                         f"{v['named'] or 'none'}; e.g. {v['examples'][:1]}")
            z = NM[f"{d}_zero"]
            L.append(f"- Zero vector: " + "; ".join(f"seed {s}: names {v['names'] or 'nothing'}" for s, v in z.items()))
            en = NM[f"{d}_en_control"]
            L.append(f"- English web-style vectors as input: " + "; ".join(
                f"seed {s}: {[x['names'] for x in v]}" for s, v in en.items()))
        L += ["", "## Closure", "", "| cells | vector | oracle | NN | A | B | A − NN | B − NN | A − oracle | B − oracle |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for g, v in P_.items():
            L.append(f"| {g.split('|')[1]} ({v['n_cells']}) | {g.split('|')[0]} | {f(v['oracle_mean'], 1)} | "
                     f"{f(v['nn_mean'], 1)} | {f(v['A_mean'], 1)} | {f(v['B_mean'], 1)} | {pm(v['A_vs_nn'])} | "
                     f"{pm(v['B_vs_nn'])} | {pm(v['A_vs_oracle'])} | {pm(v['B_vs_oracle'])} |")
        CL = J(out, "closure.json") or {}
        L += ["", "Per cell (closure, %):", ""]
        for c, v in CL.items():
            L.append(f"- {v['name']} ({v['group']}, vector {v['vec']}): B {v['B']:.1f} ({v['B_rung']}), F {v['F']:.1f}; "
                     f"oracle {v['oracle']['closure']:.1f}; NN {v['nn']['all']['key']} {v['nn']['all']['closure']:.1f}; "
                     + ", ".join(f"{l} {p['closure']:.1f}" for l, p in v["prompts"].items()))
        L += ["", "## Scaling (design B)", "", "| size | languages | held-out naming | easy | hard | closure (seed 0) | "
              "B − NN (seed 0) |", "|---|---|---|---|---|---|---|"]
        for z, v in R["scaling_curve"].items():
            L.append(f"| {z} | {v['n_langs']} | {f(v['naming'])} | {f(v['naming_easy'])} | {f(v['naming_hard'])} | "
                     f"{f(v['closure_seed0'], 1)} | {pm(v['vs_nn_seed0'])} |")
        sc = R.get("scaling")
        L += ["", f"**Scaling verdict: {sc['verdict'] if sc else 'N/A'}.**" + (
            f" Full − {sc['small']} languages (prompt − NN, seed 0): {sc['mean']:+.1f} ± {sc['se']:.1f}; raw closure "
            f"gain {sc['raw_closure_gain']:+.1f}." if sc else "")]
        if sc and sc["verdict"] == "flat":
            L.append("More languages alone are unlikely to fix generalisation at this scale.")
        L += ["", "## Seed averaging", "", f"- Naming, single seed vs seed-averaged: A {f(NM['A_all']['heldout'])} vs "
              f"{f(NM['A_all']['heldout_avg'])}; B {f(NM['B_all']['heldout'])} vs {f(NM['B_all']['heldout_avg'])}.",
              f"- Closure, seed-0 vs seed-averaged cells: A {f(P_['0|all']['A_mean'], 1)} vs "
              f"{f(P_['avg|all']['A_mean'], 1)}; B {f(P_['0|all']['B_mean'], 1)} vs {f(P_['avg|all']['B_mean'], 1)}; "
              f"oracle {f(P_['0|all']['oracle_mean'], 1)} vs {f(P_['avg|all']['oracle_mean'], 1)}.", ""]
    L += predictions(S, R)
    L += ["## Stages", "", "| stage | state | time | note |", "|---|---|---|---|"]
    for k, v in st_.items():
        L.append(f"| {k} | {v.get('state')} | {v.get('time')} | {v.get('note', '')} |")
    L += ["", "Predictions against outcomes, surprises and limitations: see the addendum below if present, and "
          "`PHASE24_PREDICTION.md` (§13 of the spec lists the limitations).", ""]
    path = os.path.join(Q.REPO_DIR, "PHASE24_RESULTS.md")
    open(path, "w").write("\n".join(L))
    return path
