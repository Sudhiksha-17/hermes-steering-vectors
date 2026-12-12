"""Phase 20: PHASE20_RESULTS.md from runs/phase20_e1.json, runs/phase20_e2.json, runs/phase20_e3_calib.json (whatever
exists). Rules: PHASE20_SPEC.md + PHASE20_PREDICTION.md + PHASE20_AMENDMENTS.md (the amendments govern)."""
import json
import math
import os

from common import OUT_DIR, REPO_DIR

E1, E2, E3 = (f"{OUT_DIR}/phase20_e1.json", f"{OUT_DIR}/phase20_e2.json", f"{OUT_DIR}/phase20_e3_calib.json")
OUT = f"{REPO_DIR}/PHASE20_RESULTS.md"


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, d=2, sign=False):
    if x is None:
        return "n/a"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


GROUPS = {"ja↔it": {"ja->it", "it->ja"}, "ja↔es": {"ja->es", "es->ja"}, "it↔es": {"it->es", "es->it"}}


def pairing_groups(d, lab="best-of-8"):
    """Per unordered pairing: mean over its pairs of the best-of-8 paired difference from the search (a Japanese-
    vector pair = mean of its two alphas) and of the transfer ratio."""
    per = {}
    for cell in d["cells"]:
        c = load(f"{OUT_DIR}/phase20_e1_{cell}.json")
        for run, pr in c["pairs"].items():
            vs = pr[lab].get("vs_search")
            per.setdefault((run, pr["pair"]), []).append((vs["diff"], vs["se"]) if vs else (0.0, 0.0))
    ratios = d["pooled"]["pooled_bo8" if lab == "best-of-8" else "pooled_greedy"]["per_pair"]
    out = {}
    for k, members in GROUPS.items():
        ds = [(sum(x for x, _ in v) / len(v), math.sqrt(sum(s * s for _, s in v)) / len(v))
              for (run, p), v in per.items() if p in members]
        rs = [v["ratio"] for pid, v in ratios.items()
              if pid.split("->")[0][1:3] + "->" + pid.split("->")[1] in members and v["ratio"] is not None]
        out[k] = dict(n=len(ds), diff=sum(x for x, _ in ds) / len(ds) if ds else None,
                      se=math.sqrt(sum(s * s for _, s in ds)) / len(ds) if ds else None,
                      ratio=sum(rs) / len(rs) if rs else None)
    return out


def headline(row, grp):
    """Fixed before the E1 results were read (PHASE20_AMENDMENTS_2.md section 3)."""
    ja_neg = [k for k in ("ja↔it", "ja↔es") if grp[k]["diff"] is not None and grp[k]["diff"] < 0]
    if row in (1, 2) and len(ja_neg) == 2:
        return ("transfer between closely related vectors only. The pooled row is carried by it↔es; both Japanese "
                "pairings are negative against the search. This is not held-out transfer.")
    if row in (1, 2) and len(ja_neg) == 1:
        return (f"{'held-out' if row == 1 else 'partial'} transfer by the pooled rule, but {ja_neg[0]} is negative "
                "against the search: the transfer does not hold across every pairing.")
    return {1: "held-out transfer, carried by every pairing (see the table below).",
            2: "partial transfer (see the table below for which pairings carry it).",
            3: "naming without function.", 4: "the cross-vector prompts are worse than the search."}[row]


def headline_amended(row, grp):
    """The headline SENTENCE, amended by the user on 2026-12-12 AFTER seeing the E1 data (PHASE20_DISCLOSURES.md):
    on row 3 with both Japanese pairings negative and it<->es positive, the pre-registered "naming without function"
    misdescribes the result, because the it<->es prompts do function. The row, the rule and the consequence are
    unchanged; headline() above keeps the pre-registered wording."""
    ja_neg = [k for k in ("ja↔it", "ja↔es") if grp[k]["diff"] is not None and grp[k]["diff"] < 0]
    if row == 3 and len(ja_neg) == 2 and (grp["it↔es"]["diff"] or 0) > 0:
        return ("Transfer between closely related vectors only. Both held-out Japanese pairings are worse than the "
                "search.")
    return headline(row, grp)


CONSEQUENCE = {1: "the next phase is a proper multi-language T with a held-out language, on the Phase 18 recipe",
               2: "the next phase is a proper multi-language T with a held-out language, on the Phase 18 recipe",
               3: "the encoder redesign (vector to soft prefix, T unsteered) is the next build",
               4: "the encoder redesign (vector to soft prefix, T unsteered) is the next build"}


def names_by(fname, fallback):
    """The manual reading, when recorded (runs/<fname>), else the proxy label."""
    r = load(f"{OUT_DIR}/{fname}")
    if not r:
        return fallback
    m = r["_meta"]
    dis = f"; disagreements: {', '.join(m['disagreements'])}" if m["disagreements"] else ""
    return f"regex proxy, checked by manual reading (`runs/{fname}`): agreement {m['agreement']}{dis}"


def e1_section(d):
    L = ["## E1: do cross-vector prompts work? (spec 2; amendments 1-2)", ""]
    if d is None:
        cells = sorted(p for p in os.listdir(OUT_DIR) if p.startswith("phase20_e1_") and p.endswith(".json")
                       and p not in ("phase20_e1_greedy.json",))
        return L + [f"**Not completed.** Cell files present: {', '.join(cells) or 'none'}.", ""]
    b, g = d["pooled"]["pooled_bo8"], d["pooled"]["pooled_greedy"]
    grp = pairing_groups(d)
    row = d["decision"]["row"]
    gap_rec = b["diff_cross_minus_search"] - g["diff_cross_minus_search"]
    L += [f"**Headline: {headline_amended(row, grp)}**", "",
          f"**Row {row}: {d['decision']['reading']}** (rule and row as pre-registered, spec 2.4). **Consequence, fixed in "
          f"advance: {CONSEQUENCE[row]}.** The pre-registered headline wording was \"{headline(row, grp)}\"; the "
          "sentence above replaced it after the data were seen (DISCLOSURES).", "",
          f"**The single prompt T writes for an unseen vector (greedy, no selection) is much worse than the search:** "
          f"pooled cross − search {f(g['diff_cross_minus_search'], sign=True)} ± {f(g['se'])} closure points "
          f"(z {f(g['z'])}), transfer ratio {f(g['ratio'])}.", "",
          f"**Best-of-8 over the training pool rescues most of that gap:** pooled cross − search "
          f"{f(b['diff_cross_minus_search'], sign=True)} ± {f(b['se'])} (z {f(b['z'])}), ratio {f(b['ratio'])} over "
          f"{b['n_pairs_in_ratio']} pairs. Selection recovers {f(gap_rec, 2)} closure points"
          + (f", {f(100 * gap_rec / -g['diff_cross_minus_search'], 0)}% of greedy's deficit" if g['diff_cross_minus_search'] < 0 else "")
          + ". Good cross-vector prompts exist in T's sample; T does not reliably produce them. The row is decided on "
          "best-of-8, the favourable estimate, so greedy makes row 3 more robust, not less.", "",
          f"Naming judged by {names_by('phase20_e1_reading.json', d['decision']['names_by'])}.", "",
          "Best-of-8 here is Phase 18's rule: the 8 candidates (the first 8 Control C samples) are selected by forward "
          "KL on train[64:192], gate-v2 hard-fails dropped, and only the winner is scored on held-out heldout[0:200]. "
          "It does **not** select on the evaluation (spec 2.2 said it did; amendments 1.2).", "",
          "**Drag is still the channel.** A positive result does not show T computed anything about the vector. It "
          "shows that whatever T produces under an unseen vector is a functioning prompt for that vector. That is "
          "weaker than a learned mapping and stronger than nothing.", "",
          "**Which pairings carry the row** (amendments 2, section 3). Italian and Spanish share most of their vector "
          "mass (Phase 11: 65–79% of each language vector's squared norm is a shared non-English component), so the "
          "it↔es pairs are close to a positive control. The ja↔it and ja↔es pairings are the held-out test.", "",
          "| pairing | pairs | mean greedy − search | mean best-of-8 − search | approx. SE (bo8) | mean ratio (bo8) |",
          "|---|---|---|---|---|---|"]
    ggrp = pairing_groups(d, lab="greedy")
    for k in ("ja↔it", "ja↔es", "it↔es"):
        v = grp[k]
        L.append(f"| {k} | {v['n']} | {f(ggrp[k]['diff'], 2, True)} | {f(v['diff'], 2, True)} | {f(v['se'])} | {f(v['ratio'])} |")
    L += ["", "Approx. SE = sqrt(sum of pair SE²) / n, treating pairs as independent. Pairs share rollouts within a "
          "cell, so this understates the SE; the pooled row above uses the exact per-prompt SE.", "",
          "| cell | B | F | search | native W (mean bo8) | ratio defined |", "|---|---|---|---|---|---|"]
    for k, c in d["cells"].items():
        L.append(f"| {k} | {f(c['B'])} | {f(c['F'])} | {f(c['closure_search'], 1)} | {f(c['closure_native'], 1)} | "
                 f"{c['ratio_defined']} |")
    L += ["", "Per language pair (mean transfer ratio, best-of-8 / greedy): "
          + "; ".join(f"{k} {f(v)} / {f(g['by_language_pair'].get(k))}" for k, v in b["by_language_pair"].items()),
          "", f"ja-involved pairs {f(b['ja_involved'])}; it↔es pairs {f(b['it_es'])} (Italian and Spanish are close; "
          "the ja pairs are the informative ones).", ""]
    L += ["| pair | checkpoint | cell | best-of-8 closure | − search | ratio | names vector | reply target | greedy closure |",
          "|---|---|---|---|---|---|---|---|---|"]
    for cell in d["cells"]:
        c = load(f"{OUT_DIR}/phase20_e1_{cell}.json")
        for run, pr in c["pairs"].items():
            bo, gr = pr["best-of-8"], pr["greedy"]
            vs = bo.get("vs_search")
            L.append(f"| {pr['pair']} | {run} | {cell} | {f(bo['closure'], 1)} | "
                     + (f"{f(vs['diff'], 1, True)} ± {f(vs['se'], 1)}" if vs else "n/a") + f" | {f(bo.get('ratio'))} | "
                     f"{bo.get('names_vector', 'n/a')} | {f(bo.get('reply_target'))} | {f(gr['closure'], 1)} |")
    L += ["", "Wjas2 (the weak Control C checkpoint) is included and its pairs are listed individually above.", "",
          "Verbatim best-of-8 prompts:", ""]
    for cell in d["cells"]:
        c = load(f"{OUT_DIR}/phase20_e1_{cell}.json")
        for run, pr in c["pairs"].items():
            L.append(f"- {pr['pair']} {run} @ {cell}: {json.dumps(pr['best-of-8'].get('S'), ensure_ascii=False)}")
    L += ["", "### Phase 18 addition: paired Japanese W − search (amendments 2.4)", "",
          "The Japanese search baseline is the rung-4 best from Phase 14 (`P14J`: 48 proposals + 4 ladder rungs; the "
          "rung-3a prompt won on train at both alphas). These are exact paired differences on the same rollouts.", "",
          "| run | cell | W best-of-8 closure | − search | W greedy − search |", "|---|---|---|---|---|"]
    for cell, runs in d["phase18_japanese_vs_search"].items():
        for r, v in runs.items():
            bo, gr = v["T best-of-K"], v["T greedy"]
            L.append(f"| {r} | {cell} | {f(bo['closure'], 1)} | {f(bo['vs_search']['diff'], 1, True)} ± "
                     f"{f(bo['vs_search']['se'], 1)} | {f(gr['vs_search']['diff'], 1, True)} ± {f(gr['vs_search']['se'], 1)} |")
    return L + [""]


def e2_section(d):
    L = ["## E2: how much is the adapter doing? (spec 3; amendments 3)", ""]
    if d is None:
        return L + ["**Not completed.**", ""]
    dd = d["decision"]
    L += [f"**Row {dd['row']}: {dd['reading']}.** Base-model naming, mean over the three languages: "
          f"{f(dd['base_naming_mean'], 3)} ({names_by('phase20_e2_reading.json', 'regex proxy (reading pending)')}). This replicates Phase 18's pre-SFT probe "
          f"(mean {f(dd['prior_mean'], 3)}, same model, vectors, cells and framing, seed 18000).", "",
          "| language | cell | base naming (E2, seed 0) | Phase 18 pre-SFT (seed 18000) | own text in language | gate-v2 hard-fail |",
          "|---|---|---|---|---|---|"]
    for lang, s in d["steered"].items():
        L.append(f"| {lang} | L{s['layer']} a{s['alpha']} | {f(s['names'], 3)} | {f(s['prior_phase18_pre_sft'], 3)} | "
                 f"{f(s['own_lang_target'])} | {f(s['gate_hard_fail'])} |")
    L += ["", f"Unsteered probe ({d['unsteered']['n']} samples): naming {d['unsteered']['names']}.", "",
          "The 2x2: W adapter + vector 0.12–1.00 (Control C) and 1.00 (own vector); W adapter, no vector 0.00–0.01 "
          "(S1 at alpha_T = 0); base + vector as above; base, no vector as the probe.", ""]
    if dd["row"] == "B":
        L += ["**Row B: the closure eval of the base model's prompts (spec 3.3) was not run in this chain; it is owed.**", ""]
    return L


def e3_section(d):
    L = ["## E3: coherence anchors, rebuilt (spec 4 as amended; diagnostic only)", ""]
    if d is None:
        return L + ["**Not completed.**", ""]
    lc = d.get("language_confound", {})
    L += [f"**Language confound: {lc.get('reading', 'n/a')}.** Target-language share of the broken replies, pooled "
          f"over languages: " + ", ".join(f"{n} {f(v)}" for n, v in lc.get("pooled_target_share", {}).items())
          + ". Fixed reading (amendments 2, section 2): B1 and B2 both ≥ 0.80 → the language confound is small and a "
          "separation means what it claims; either < 0.50 → any instrument that passes is flagged confounded and not "
          "accepted; otherwise the share is attached as a flag."
          + (f" Instruments that passed before this rule and were rejected by it: {', '.join(lc['passing_before_confound_rule'])}."
             if lc.get("reading") == "confounded" and lc.get("passing_before_confound_rule") else ""), ""]
    L += [f"**Accepted: {', '.join(d['accepted']) or 'none'}.** Chosen: {d['chosen'] or 'none'}. Partial (strict "
          f"against B2 only): {', '.join(d['partial']) or 'none'}. Acceptance = strict separation from B1 (pooled over "
          "8 languages, per reply), monotone tier means, B1 gap ≥ 0.05. Lower NLL ratio = more fluent.", "",
          "| instrument | B1 gap | B2 gap | cond 1 | cond 2 | cond 4 | AUC coh vs B1 | vs B2 | vs B3 | vs B4 | hand AUC (all 9 / excl. formal) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, r in d["instruments"].items():
        L.append(f"| {i} ({r['nll']}, {r['reference']} ref) | {f(r['gaps']['B1'], 3, True)} | {f(r['gaps']['B2'], 3, True)} | "
                 f"{r['cond1_strict_B1']} | {r['cond2_monotone']} | {r['cond4_gap']} | "
                 + " | ".join(f(r["auc"][n], 3) for n in ["B1", "B2", "B3", "B4"])
                 + f" | {f(r['hand_auc']['all9'], 3)} / {f(r['hand_auc']['excl_formal'], 3)} |")
    L += ["", "Tier means (ratio): " + "; ".join(
        f"{i}: " + ", ".join(f"{k} {f(v, 3)}" for k, v in r["means"].items()) for i, r in d["instruments"].items()), "",
        "Broken tiers by matched KL (K = the language vector's KL at its cell; m = norm multiple of |w|):", "",
        "Each cell is m / KL / target-language share (lingua; kana share ≥ 0.20 for Japanese). Every broken anchor "
        "starts from the same in-language plain prompt as the coherent anchors, with the random direction added on top.", "",
        "| language | layer | K | coherent share | B1 | B2 | B3 | B4 | flags |", "|---|---|---|---|---|---|---|---|---|"]
    for lang, t in d["tiers"].items():
        fl = [f"{n} unreachable" for n, x in t["tiers"].items() if x["unreachable"]] + \
             [f"{n} degenerate" for n, x in t["tiers"].items() if x["degenerate"]] + \
             ([f"coherent kept {f(t['coherent_kept'])} < 0.95"] if t["coherent_flag"] else [])
        L.append(f"| {lang} | L{t['layer']} | {f(t['K'], 1)} | {f(t.get('coherent_target_share'))} | "
                 + " | ".join(f"{f(x['m'], 2)} / {f(x['kl'], 1)} / {f(x.get('target_share'))}" for x in t["tiers"].values())
                 + f" | {'; '.join(fl) or '—'} |")
    L += ["", "Repetition checks (scored separately): " + "; ".join(
        f"{n}: rep3 {f(v['rep3_mean'], 3)}, lcp {f(v['lcp_mean'], 1)}, open {f(v['open_mode_mean'], 2)}"
        for n, v in d["repetition_checks"].items()), "",
        "**Amendment 3, stated plainly.** Phase 18 picked its cells without any coherence instrument and produced the "
        "project's best results. A training cell needs the target behavior present and the text not degenerate; both "
        "are measurable now. The 0.70 coherence bar came from Phase 12's purity-coherence framing, and nothing since has "
        "shown it gates anything. E3 is a diagnostic. Cell selection for the next phase is to be pre-registered on "
        "**purity plus an explicit non-degeneracy filter**, labelled as exactly that, not as coherence.", "",
        "E3 selected no cells, wrote no `data/phase19_cells.json`, and scored no grid cell (spec 4.4).", ""]
    return L


def main():
    d1, d2, d3 = load(E1), load(E2), load(E3)
    L = ["# Phase 20 — results (generated by `phase20_report.py`)", "",
         "Rules: `PHASE20_SPEC.md`, `PHASE20_PREDICTION.md`, `PHASE20_AMENDMENTS.md` (the amendments govern). "
         "Predictions with confidences: prediction 5 and amendments 6.", ""]
    L += e1_section(d1) + e2_section(d2) + e3_section(d3)
    disc = f"{REPO_DIR}/PHASE20_DISCLOSURES.md"
    L += ["## DISCLOSURES", ""]
    L += [open(disc).read().strip(), ""] if os.path.exists(disc) else ["(see `PHASE20_AMENDMENTS.md`, DISCLOSURES)", ""]
    open(OUT, "w").write("\n".join(L) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
