"""Phase 25a results file (PHASE25A_RESULTS.md). Renders whatever exists: every missing piece is reported as N/A."""
import json
import os
import time

import pipeline_25a as Q


def _j(out, name):
    p = os.path.join(out, name)
    return json.load(open(p)) if os.path.exists(p) else None


def f(x, d=2):
    if x is None:
        return "N/A"
    if isinstance(x, bool):
        return "yes" if x else "no"
    if isinstance(x, float):
        return f"{x:.{d}f}"
    return str(x)


def ci(c):
    return "N/A" if not c else f"[{c[0]:+.2f}, {c[1]:+.2f}]"


def write(out, reason=None):
    L = []
    w = L.append
    st_ = _j(out, "status.json") or {}
    M, K, VEC = _j(out, "model.json"), _j(out, "kenlm.json"), _j(out, "vectors.json")
    G, SEC, JS, RD = _j(out, "grid.json"), _j(out, "secondary.json"), _j(out, "judge_summary.json"), _j(out, "reading.json")
    C, V, CL = _j(out, "correct.json"), _j(out, "verbal.json"), _j(out, "closure.json")
    w("# Phase 25a results: pilot on 6 languages (vector method x layer), then the verbalizer baseline\n")
    w(f"Generated {time.strftime('%Y-%m-%d %H:%M UTC')} by `report_25a.py` from `runs/phase25a/`. Spec "
      "`PHASE25A_SPEC.md`, implementation choices `PHASE25A_AMENDMENTS.md`, predictions `PHASE25A_PREDICTION.md`, "
      "deviations `PHASE25A_DISCLOSURES.md` (if present).\n")
    if reason:
        w(f"**The run did not finish normally: {reason}.** Everything below is what was saved before that.\n")
    w("## Stages\n")
    for k, v in st_.items():
        w(f"- `{k}`: {v.get('state')} at {v.get('time')} UTC" + (f": {v['note']}" if v.get("note") else ""))
    w("")
    if M:
        w(f"Model {M['model']} @ `{M['revision'][:10]}`. Steering strength α is a fraction of the median residual "
          f"norm: layer 9 {M['residual_norm']['9']:.2f}, layer 20 {M['residual_norm']['20']:.2f}.\n")
    if K:
        w("KenLM models for the coherence check: " + "; ".join(f"{l}: {v['source']}" for l, v in K.items()) + "\n")

    # ------------------------------------------------------------ grid
    w("## 1. The grid\n")
    if not G:
        w("N/A: the grid was not computed.\n")
    else:
        w("Success = passes all four checks (language, coherence, relevance, non-degeneracy). 64 replies per cell. "
          "Cells: success rate, then the pass rates of language / coherence / relevance / non-degeneracy.\n")
        w("### Thresholds per language (from the instructed replies)\n")
        w("| Language | instructed in language | perplexity threshold | relevance threshold | instructed success |")
        w("|---|---|---|---|---|")
        for k in Q.KEYS:
            T = G["thresholds"][k]
            I = G["cells"].get(f"instr_{k}") or {}
            w(f"| {Q.NAME[k]} | {f(I.get('lang_rate'))} | {f(T.get('ppl_thr'), 1)} (n={T['n_ref_ppl']}) | "
              f"{f(T.get('rel_thr'))} | {f(I.get('success'))} |")
        w("")
        for m, Ly in Q.SETTINGS:
            sk = f"{m}_L{Ly}"
            w(f"### Method {m}, layer {Ly}\n")
            w("| Language | " + " | ".join(f"α {a}" for a in Q.ALPHAS) + " | best α | best success |")
            w("|---|" + "---|" * (len(Q.ALPHAS) + 2))
            for k in Q.KEYS:
                row = []
                for a in Q.ALPHAS:
                    c = G["cells"].get(f"{sk}_{k}_a{a}")
                    if not c:
                        row.append("N/A")
                    else:
                        row.append(f"**{f(c['success'])}** ({f(c['lang_rate'])}/{f(c['coh_rate'])}/"
                                   f"{f(c['rel_rate'])}/{f(c['rep3_rate'])})")
                b = G["best"][sk][k]
                w(f"| {Q.NAME[k]} | " + " | ".join(row) + f" | {f(b['alpha'])}{' (edge)' if b.get('at_edge') else ''}"
                  f" | {f(b['success'])} |")
            s = G["settings"][sk]
            w(f"\n{s['n_languages_ok']} of 6 languages reach success ≥ 0.50 at their best α; mean best success "
              f"{s['mean_success']:.2f}; **{'works' if s['works'] else 'does not work'}** (§6.1).\n")
        w("### Other per-cell measures at the best α (reported only)\n")
        w("| Setting | Language | line pass | median NLL (unsteered 7B) | median perplexity | mean relevance | "
          "judge z |")
        w("|---|---|---|---|---|---|---|")
        for m, Ly in Q.SETTINGS:
            sk = f"{m}_L{Ly}"
            for k in Q.KEYS:
                a = G["best"][sk][k]["alpha"]
                c = G["cells"].get(f"{sk}_{k}_a{a}") if a is not None else None
                if not c:
                    continue
                jz = (JS or {}).get(f"{sk}_{k}_a{a}", {}).get("z")
                w(f"| {sk} | {Q.NAME[k]} | {f(c['line_rate'])} (n={c['line_n']}) | {f(c['nll_median'])} | "
                  f"{f(c['ppl_median'], 0)} | {f(c['rel_mean'])} | {f(jz)} |")
        for k in Q.KEYS:
            c = G["cells"].get(f"instr_{k}")
            w(f"| instructed | {Q.NAME[k]} | {f(c['line_rate'])} | {f(c['nll_median'])} | {f(c['ppl_median'], 0)} | "
              f"{f(c['rel_mean'])} | 0 by construction |")
        b = G["cells"].get("base", {})
        w(f"\nUnsteered model, no system prompt: mean relevance {f(b.get('rel_mean'))}; labels {b.get('labels')}.\n")

        w("## 2. Decision rules (§6)\n")
        rec = G["recommendation"]
        if rec.get("setting"):
            w(f"**Recommended setting: {rec['setting']}** ({rec['rule']}).\n")
        else:
            w(f"**No setting works.** {rec['rule']}. The best setting by mean success is {rec['best_setting']}.\n")
        w("| Effect | difference in success rate | 90% bootstrap interval | languages |")
        w("|---|---|---|---|")
        for k, e in G["effects"].items():
            if e is None:
                w(f"| {k} | N/A | N/A | 0 |")
            else:
                w(f"| {k}: {e['first']} minus {e['second']} | {e['diff']:+.3f} | {ci(e['ci90'])} | {e['n_languages']} |")
        w("\nEach setting's own best α per language is used; the bootstrap resamples the 64 questions (shared by "
          "every language), with the best α held fixed.\n")
    # ------------------------------------------------------------ seed agreement, secondary
    w("## 3. Seed agreement and the secondary D variant\n")
    if VEC:
        w("| Layer | Language | D: cosine of half-window vectors | M: cosine seed 0 vs 1 | cosine D vs M | "
          "cosine D vs D2 |")
        w("|---|---|---|---|---|---|")
        for Ly in Q.LAYERS:
            for k in Q.KEYS:
                d = VEC.get("D", {}).get(f"L{Ly}|{k}", {})
                w(f"| {Ly} | {Q.NAME[k]} | {f(d.get('half_cos'), 3)} | {f(VEC.get('M', {}).get(f'L{Ly}|{k}|seed_cos'), 3)}"
                  f" | {f(VEC.get('cross', {}).get(f'L{Ly}|{k}'), 3)} | {f(d.get('cos_full_D2'), 3)} |")
        w("")
    if SEC:
        w("Secondary D variant (language mean minus the mean of all 6 pilot languages and English), at the primary D's "
          "best α:\n")
        w("| Cell | success | primary D success | language | coherence | relevance |")
        w("|---|---|---|---|---|---|")
        for n, r in SEC.items():
            w(f"| {n} | {f(r['success'])} | {f(r['primary'])} | {f(r['lang_rate'])} | {f(r['coh_rate'])} | "
              f"{f(r['rel_rate'])} |")
        w("")
    # ------------------------------------------------------------ correctness
    w("## 4. Correctness (MGSM English, 40 questions, greedy; reported only)\n")
    if not C:
        w("N/A\n")
    else:
        w(f"Unsteered: {f(C['cond']['unsteered']['acc'])}.\n")
        w("| Language | instructed | " + " | ".join(f"{m} L{Ly}" for m, Ly in Q.SETTINGS) + " |")
        w("|---|---|" + "---|" * len(Q.SETTINGS))
        for k in Q.KEYS:
            row = [f(C["cond"].get(f"instr_{k}", {}).get("acc"))]
            for m, Ly in Q.SETTINGS:
                hit = [v for n, v in C["cond"].items() if n.startswith(f"{m}_L{Ly}_{k}_a")]
                row.append(f(hit[0]["acc"]) if hit else "N/A")
            w(f"| {Q.NAME[k]} | " + " | ".join(row) + " |")
        w("\nNumbers are read as the last number in the reply (Unicode digits converted); Chinese numerals are not "
          "parsed (A22).\n")
    # ------------------------------------------------------------ reading
    w("## 5. Sample replies (3 per language per setting, random.Random(0)), with 14B glosses\n")
    if not RD:
        w("N/A\n")
    else:
        for n, items in RD.items():
            w(f"**{n}**\n")
            for it in items:
                w(f"- Q{it['i']}: {it['question'][:200]!r}")
                w(f"  - reply: {it['reply'][:400]!r}")
                w(f"  - gloss: {it['gloss'][:400]!r}")
            w("")
    # ------------------------------------------------------------ verbalizer
    w("## 6. Verbalizer baseline (§7)\n")
    if not V:
        w("N/A: not run.\n")
    else:
        w(f"Setting used: {V['setting']}. {V['note']}.\n")
        if V.get("av"):
            w(f"Verbalizer {Q.AV} @ `{Q.AV_REV[:10]}`; injection at prompt position {V['av']['injection_pos']}, "
              f"every vector rescaled to L2 norm {V['av']['scale']} (the released recipe's fixed injection scale).\n")
        if V.get("sanity_summary"):
            s = V["sanity_summary"]
            w(f"**Sanity check** (real layer-20 activations, 10 FineWeb-2 sentences per language): right language "
              f"named in {s['right_of_10']} of 10; {s['n_lang_pass']} languages reach 5 of 10; "
              f"**{'passes' if s['passes'] else 'fails'}**.\n")
            for k, v in V["sanity"].items():
                w(f"- {Q.NAME[k]}, first two: " + " | ".join(repr(x['explanation'][:200]) for x in v[:2]))
            w("")
        if V.get("stopped"):
            w(f"**Stopped:** {V['stopped']}\n")
        if V.get("desc_summary"):
            s = V["desc_summary"]
            w(f"Descriptions of the steering vectors name the right language: pooled {f(s['right_rate_all'])}; "
              f"per language {s['right_rate']}. Controls: zero vector names some pilot language in "
              f"{f(s['any_pilot_name_zero'])} of descriptions; random directions in {f(s['any_pilot_name_random'])}.\n")
            for k, v in V["desc"].items():
                w(f"- {Q.NAME[k]}: " + " | ".join(repr(x['explanation'][:160]) for x in v[:3]))
            w(f"- zero vector: " + " | ".join(repr(x['explanation'][:160]) for x in V["zero"][:2]))
            w(f"- random direction 0: " + " | ".join(repr(x['explanation'][:160]) for x in V["random"][:2]))
            w("")
        if V.get("prompts"):
            w("System prompts written by Qwen2.5-14B from the descriptions:\n")
            for k, v in V["prompts"].items():
                w(f"- {Q.NAME[k]}: " + " | ".join(repr(x) for x in v))
            w("")
    if CL and CL.get("cells"):
        w("### Closure on held-out questions (heldout[0:200], 128 tokens, SEED_P 101)\n")
        w("| Language | α | B (nats) | F | verbalizer prompt (best of 5 on training questions) | closure: verbalizer"
          " | oracle | no prompt | verbalizer − oracle (nats, ± SE) | reply language: steered / verbalizer / oracle /"
          " none | relevance: steered / verbalizer / oracle / none |")
        w("|---|---|---|---|---|---|---|---|---|---|---|")
        for k, c in CL["cells"].items():
            if "skipped" in c:
                w(f"| {Q.NAME[k]} | N/A | | | {c['skipped']} | | | | | | |")
                continue
            b = c["behaviour"]
            d = c["verbalizer_minus_oracle_nats"]
            w(f"| {Q.NAME[k]} | {c['alpha']} | {c['B']:.2f} | {c['F']:.2f} | {c['prompt']!r} | "
              f"{c['closure']['verbalizer']:.1f} | {c['closure']['oracle']:.1f} | {c['closure']['none']:.1f} | "
              f"{d['mean']:+.2f} ± {d['se']:.2f} | {f(b['steered']['lang_rate'])} / {f(b['verbalizer']['lang_rate'])} / "
              f"{f(b['oracle']['lang_rate'])} / {f(b['none']['lang_rate'])} | {f(b['steered']['rel_mean'])} / "
              f"{f(b['verbalizer']['rel_mean'])} / {f(b['oracle']['rel_mean'])} / {f(b['none']['rel_mean'])} |")
        w("")
    # ------------------------------------------------------------ predictions
    w("## 7. Predictions against outcomes\n")
    w(predictions(G, VEC, V, CL))
    w("\n## 8. Assumptions (§1) and what the data said\n")
    w("Written by hand after the run; see the section below if present.\n")
    path = os.path.join(Q.REPO_DIR if not Q.SMOKE else out, "PHASE25A_RESULTS.md")
    open(path, "w").write("\n".join(L) + "\n")
    return path


def predictions(G, VEC, V, CL):
    rows = []

    def row(pid, text, conf, outcome):
        rows.append(f"| {pid} | {text} | {conf} | {outcome} |")
    rec = (G or {}).get("recommendation", {})
    row("P1", "Recommended setting is D at layer 20", "0.40", f(rec.get("setting") == "D_L20") if G else "N/A")
    row("P2", "At least one setting works (§6.1)", "0.70", f(bool(rec.get("setting"))) if G else "N/A")
    e = (G or {}).get("effects", {})

    def pos(k):
        return f(e[k]["diff"] > 0) + f" ({e[k]['diff']:+.3f})" if e.get(k) else "N/A"

    def excl(k):
        return f(e[k]["ci90"][0] > 0) if e.get(k) and e[k]["ci90"] else "N/A"
    row("P3", "Method effect at layer 20 (D minus M) is positive", "0.60", pos("method_L20"))
    row("P4", "... and its 90% interval excludes zero in D's favour", "0.35", excl("method_L20"))
    row("P5", "Layer effect for D (20 minus 9) is positive", "0.70", pos("layer_D"))
    row("P6", "Layer effect for M (20 minus 9) is positive", "0.55", pos("layer_M"))
    if VEC and VEC.get("D"):
        hc = [v["half_cos"] for v in VEC["D"].values()]
        row("P7", "D half-window cosine ≥ 0.95 for every language at both layers", "0.80",
            f(min(hc) >= 0.95) + f" (min {min(hc):.3f})")
    else:
        row("P7", "D half-window cosine ≥ 0.95 for every language at both layers", "0.80", "N/A")
    if G:
        edge = any(b.get("at_edge") for s in G["best"].values() for b in s.values())
        row("P8", "Some setting's best α is at the edge of the grid for some language", "0.60", f(edge))
    else:
        row("P8", "Some setting's best α is at the edge of the grid for some language", "0.60", "N/A")
    ss = (V or {}).get("sanity_summary")
    row("P9", "Verbalizer passes its sanity check", "0.65", f(ss["passes"]) if ss else "N/A")
    ds = (V or {}).get("desc_summary")
    row("P10", "Descriptions of steering vectors name the right language in ≥ 50% (pooled)", "0.40",
        f(ds["right_rate_all"] >= 0.5) + f" ({ds['right_rate_all']:.2f})" if ds and ds["right_rate_all"] is not None
        else "N/A")
    cells = [c for c in ((CL or {}).get("cells") or {}).values() if "closure" in c]
    if cells:
        n = sum(c["closure"]["verbalizer"] >= c["closure"]["oracle"] - 10 for c in cells)
        row("P11", "Verbalizer prompt closure within 10 points of the oracle in ≥ 4 of 6 languages", "0.35",
            f(n >= 4) + f" ({n} of {len(cells)})")
    else:
        row("P11", "Verbalizer prompt closure within 10 points of the oracle in ≥ 4 of 6 languages", "0.35", "N/A")
    return "| # | Prediction | Confidence | Outcome |\n|---|---|---|---|\n" + "\n".join(rows)
