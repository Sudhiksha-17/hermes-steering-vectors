"""Writes PHASE23A_RESULTS.md from runs/phase23a/*.json. Robust to missing stages: anything without input is N/A."""
import json
import os
import statistics as st

from common import REPO_DIR


def _j(out, name):
    p = os.path.join(out, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, p=2):
    if x is None:
        return "N/A"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, (int,)):
        return str(x)
    return f"{x:.{p}f}"


def pm(d, p=1):
    if not d:
        return "N/A"
    return f"{d['mean']:+.{p}f} ± {d['se']:.{p}f} (z {d['z']:+.2f}; {d['n_cells']} cells)"


def write(out, reason=None):
    S = _j(out, "status.json") or {}
    Bh = _j(out, "behaviours.json")
    SC = _j(out, "screen.json")
    TG = _j(out, "targets.json")
    NM = _j(out, "naming.json")
    RS = _j(out, "results.json")
    L = ["# Phase 23a results: within-family translators for languages and topics", ""]
    L += ["Spec: `PHASE23A_SPEC.md`. Implementation choices: `PHASE23A_AMENDMENTS.md`. Predictions: "
          "`PHASE23A_PREDICTION.md`. Everything below was written by the pipeline (`pipeline_23a.py`, "
          "`report_23a.py`) from the files in `runs/phase23a/`.", ""]
    if reason:
        L += [f"**The pipeline stopped early: {reason}.** Every stage that ran is reported; the rest are N/A.", ""]
    hard = SC["hard_stop"] if SC else None
    if hard:
        L += [f"**§5 hard stop triggered:** {', '.join(hard)} below the minimum. Targets, encoders, controls and "
              "evaluation were skipped, as the spec requires.", ""]
    # rows
    L += ["## The answer, per family", ""]
    if RS:
        L += ["| family | row | held-out naming | lookup control | encoder − nearest neighbour (closure points) |",
              "|---|---|---|---|---|"]
        for fam, r in RS["rows"].items():
            L.append(f"| {fam} | **{r['row']}** | {f(r.get('heldout_naming'))} | {f(r.get('lookup_naming'))} | "
                     f"{pm(r.get('enc_minus_nn'))} |")
        L += ["", "Rows (spec §9): **G** = held-out naming ≥ 0.50 and encoder − nearest neighbour ≥ +2 SE; **P** = "
              "naming above the lookup control but no closure win; **N** = naming not above the lookup control.", ""]
    else:
        L += ["N/A: the evaluation did not run.", ""]
    # screening
    L += ["## Screening (spec §5)", ""]
    if SC:
        c = SC["counts"]
        L += ["| set | passed | minimum |", "|---|---|---|",
              f"| training languages | {c['train_lang']} of 24 | 18 |", f"| held-out languages | {c['held_lang']} of 6 | 4 |",
              f"| training topics | {c['train_topic']} of 160 | 100 |", f"| held-out topics | {c['held_topic']} of 40 | 24 |",
              "", f"Failures: coherence {SC['fails']['coherence']}, presence {SC['fails']['presence']} (a behaviour "
              "can fail both).", ""]
        bad = {k: v for k, v in SC["behaviours"].items() if not v["passes"]}
        if bad:
            L += ["Behaviours that failed screening:", ""]
            for k, v in sorted(bad.items()):
                why = [n for n, ok in (("coherence", v["coherence_ok"]), ("presence", v["presence_ok"])) if not ok]
                L.append(f"- {k} ({v['split']}): {', '.join(why)}; NLL gap {v['nll_gap']:+.2f}, presence "
                         f"{v['presence']:.2f}")
            L.append("")
        tp = [v for v in SC["behaviours"].values() if v["family"] == "topic" and "phi4_present" in v]
        if tp:
            L += [f"phi-4 purity (reported only), topics: mean present rate {st.mean(v['phi4_present'] for v in tp):.2f} "
                  f"steered, {st.mean(v['phi4_present_base'] for v in tp):.2f} unsteered.", ""]
    else:
        L += ["N/A", ""]
    if Bh:
        L += [f"Held-out topics: {', '.join(t for hs in Bh['held_topics'].values() for t in hs if t)}. Closure subset: "
              f"{', '.join(Bh['closure_topics'])}. Near-synonym redraws: {len(Bh['redraws'])}"
              + (" (" + "; ".join(f"{r['slot_was']} → {r['new']} (cos {r['cos']:.2f} to {r['nearest_train']})"
                                   for r in Bh['redraws']) + ")" if Bh['redraws'] else "") + ".", ""]
    # naming
    L += ["## Naming (spec §8)", ""]
    if NM:
        n = NM["naming"]
        L += ["| family | held-out | held-out exact | invariance (seed 4) | in-distribution (seed 0) | lookup held-out | "
              "lookup seed 0 |", "|---|---|---|---|---|---|---|"]
        for fam, v in n.items():
            L.append(f"| {fam} | {f(v['heldout'])} | {f(v['heldout_exact'])} | {f(v['seed4'])} | {f(v['seed0'])} | "
                     f"{f(v['lookup']['heldout'])} | {f(v['lookup']['seed0'])} |")
        if "language" in n:
            L += ["", f"Languages, easy held-out (Portuguese, Dutch, Ukrainian): {f(n['language'].get('heldout_easy'))}; "
                  f"hard (Hungarian, Thai, Hebrew): {f(n['language'].get('heldout_hard'))}."]
        L += ["", "Held-out naming per behaviour, with example greedy prompts:", ""]
        for fam, v in n.items():
            for k, pb in v["per_behaviour"].items():
                ex = "; ".join(repr(p[:100]) for p in pb["prompts"][:2])
                L.append(f"- {k}: {f(pb['heldout'])} — {ex}")
        L += ["", "### Controls", ""]
        for fam, v in n.items():
            z = "; ".join(f"seed {s}: {d['S'][:90]!r} (names {', '.join(d['names']) or 'nothing'})"
                          for s, d in v["zero"].items())
            L += [f"- **{fam}, zero vector:** {z}",
                  f"- **{fam}, shuffled:** held-out prompts name a deranged label {f(v['shuffled']['heldout_names_other'])} "
                  f"of the time, against {f(v['shuffled']['heldout_names_true'])} for the true label "
                  f"(seed 0: {f(v['shuffled']['seed0_names_other'])} deranged).",
                  f"- **{fam}, lookup:** held-out {f(v['lookup']['heldout'])}, seed 4 {f(v['lookup']['seed4'])}, "
                  f"seed 0 {f(v['lookup']['seed0'])}."]
            if v["seed4"] is not None and v["seed0"] is not None:
                far = v["seed0"] - v["seed4"] > 0.20
                L.append(f"- **{fam}, invariance:** seed-4 naming {f(v['seed4'])} against seed-0 {f(v['seed0'])}"
                         + (" — far below: the encoder is not invariant to training noise." if far else "."))
        L.append("")
    else:
        L += ["N/A", ""]
    # closure
    L += ["## Closure (spec §8)", ""]
    if RS and RS["closure"]:
        L += ["| cell | group | oracle (rung 2) | nearest neighbour | encoder seeds 0/1/2 | B rung |",
              "|---|---|---|---|---|---|"]
        for k, c in RS["closure"].items():
            L.append(f"| {c['name']} | {c['group'] or c['family']} | {c['oracle']['closure']:.1f} | "
                     f"{c['nn']['closure']:.1f} ({c['nn']['key'].split('_', 1)[1]}, cos {c['nn']['cos']:.2f}) | "
                     + " / ".join(f"{v['closure']:.1f}" for v in c["seeds"].values()) + f" | {c['B_rung']} |")
        L += ["", "Pooled differences (closure points; SE = prompt and seed variance combined, amendment 25):", "",
              "| family | group | encoder − NN | encoder − oracle | mean oracle | mean NN | mean encoder |",
              "|---|---|---|---|---|---|---|"]
        for fam, gs in RS["pooled"].items():
            for g, d in gs.items():
                L.append(f"| {fam} | {g} | {pm(d['vs_nn'])} | {pm(d['vs_oracle'])} | {f(d['oracle_mean'], 1)} | "
                         f"{f(d['nn_mean'], 1)} | {f(d['encoder_mean'], 1)} |")
        L += ["", "Encoder greedy prompts at the closure cells (seed 0):", ""]
        for k, c in RS["closure"].items():
            L.append(f"- {c['name']}: {c['seeds']['0']['S']!r}")
        L.append("")
    else:
        L += ["N/A", ""]
    # paraphrase check + targets
    L += ["## Targets and the paraphrase check (spec §6)", ""]
    if TG:
        L += [f"Share of behaviours that kept all 7 paraphrases: languages {f(TG['share_full_7'].get('language'))}, "
              f"topics {f(TG['share_full_7'].get('topic'))}.", ""]
        for fam, v in TG["paraphrase_check_summary"].items():
            L.append(f"- {fam}: share of paraphrases with train KL worse than rung 2: {f(v['share_worse'])}; mean "
                     f"paraphrase − rung 2: {f(v['mean_diff'])} nats.")
        L.append("")
    else:
        L += ["N/A", ""]
    # predictions
    L += ["## Predictions against outcomes", ""]
    pred = {"language": dict(row="N (0.42)", naming="0.25", lookup="0.00", nn="+2", oracle="−15"),
            "topic": dict(row="P (0.40)", naming="0.30", lookup="0.04", nn="+3", oracle="−12")}
    L += ["| family | reading | predicted | observed |", "|---|---|---|---|"]
    for fam, p in pred.items():
        r = (RS or {}).get("rows", {}).get(fam, {})
        nmf = (NM or {}).get("naming", {}).get(fam, {})
        pl = (RS or {}).get("pooled", {}).get(fam, {}).get("all", {})
        L += [f"| {fam} | row (most likely) | {p['row']} | {r.get('row', 'N/A')} |",
              f"| {fam} | held-out naming | {p['naming']} | {f(nmf.get('heldout'))} |",
              f"| {fam} | lookup held-out naming | {p['lookup']} | {f((nmf.get('lookup') or {}).get('heldout'))} |",
              f"| {fam} | encoder − NN | {p['nn']} | {f((pl.get('vs_nn') or {}).get('mean'), 1)} |",
              f"| {fam} | encoder − oracle | {p['oracle']} | {f((pl.get('vs_oracle') or {}).get('mean'), 1)} |"]
    if SC:
        c = SC["counts"]
        L += [f"| both | screening (train lang / held lang / train topic / held topic) | 22 / 6 / 125 / 31 | "
              f"{c['train_lang']} / {c['held_lang']} / {c['train_topic']} / {c['held_topic']} |"]
    L += ["", "## Stage log", "", "| stage | state | time (UTC) | note |", "|---|---|---|---|"]
    for k, v in S.items():
        L.append(f"| {k} | {v.get('state')} | {v.get('time')} | {v.get('note', '')} |")
    L += ["", "## Limitations (spec §14)", "",
          "- Within-family generalisation only; this does not test a new family.",
          "- One model (Qwen2.5-3B-Instruct), one layer (12), one scale (35.59).",
          "- Topic presence is a bge-similarity proxy; phi-4 purity is reported alongside.",
          "- Targets are rung 2 and plain paraphrases, not search results, so the translator's ceiling is roughly the "
          "oracle's closure.", ""]
    path = os.path.join(REPO_DIR, "PHASE23A_RESULTS.md")
    open(path, "w").write("\n".join(L))
    return path
